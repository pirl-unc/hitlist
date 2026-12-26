# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Source-qualified Kim et al. 2014 public MHC-I binding affinity ingestion (#1167).

Qualifies the published Kim et al. 2014 public training benchmark
``bdata.20130222.mhci.public.1.txt`` (PMID 25017736 / PMC4111843; 179,692
quantitative nM binding measurements across 161 reported MHC strings with
explicit ``=``, ``>``, and ``<`` censoring operators) for Hitlist's shared
``binding.parquet`` and ``observation_contributors.parquet`` tables:

- Acquires ``bdata.20130222.mhci.public.1.txt`` on demand via ``datacache``
  with pinned SHA-256 and byte-size verification; keeps the separate blind test
  set strictly excluded.
- Preserves raw source columns (``species``, ``mhc``, ``sequence``,
  ``peptide_length``, ``cv``, ``meas``, ``inequality``), 1-based physical line
  locator, source URL/SHA-256, and explicit ``benchmark_partition``
  (``"kim2014_public_training"``) so downstream evaluations can exclude Kim
  2014 partitions cleanly.
- Preserves exact censoring bounds (``=``, ``>``, ``<``) and nM measurements
  without turning censored bounds into exact values or fabricating qualitative
  calls, and honestly labels endpoint specificity as
  ``"molar binding affinity (mixed IC50/EC50/KD)"``.
- Resolves alleles via ``mhcgnomes`` across all species, preserving Class II
  (``RT1-Bl`` -> ``RT1-Ba*l/Bb*l``), non-classical (``HLA-E*01:01`` /
  ``HLA-E*01:03``), and unresolved strings (``HLA-A3/11``) honestly.
- Reconciles against IEDB/CEDAR nM binding records by canonical allele,
  peptide, value, units, and normalized operator: drops only verified exact or
  rounding-matched duplicates (redirecting contributor provenance onto the
  matching IEDB record so no contributor is lost) while retaining all distinct
  measurements on shared pMHC pairs and all novel pMHC pairs.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import mhcgnomes
import numpy as np
import pandas as pd

from .assays import assay_annotations
from .curation import (
    classify_allele_resolution,
    classify_ms_row,
    expand_allele_set,
    is_non_peptide_ligand,
    resolve_allele_identity,
    resolve_mhc_annotation,
    restriction_evidence_for_row,
)
from .ligand_types import single_chain_exclusion_mask
from .managed_assets import check_cache_path
from .peptide_modifications import parse_peptide_modifications
from .provenance import file_digest

REVISION = "kim2014_mhci_public_binding_v2"
DATASET_NAME = "kim2014"
BENCHMARK_PARTITION = "kim2014_public_training"
CONTRACT_PATH = Path(__file__).parent / "data" / "evidence_revisions" / "kim2014_binding.json"
_MIN_FREE_BYTES = 1024**3
_PLAIN_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_VALID_OPERATORS: frozenset[str] = frozenset({"=", ">", "<", ">=", "<="})

_SPECIES_FALLBACK_MAP: dict[str, str] = {
    "human": "Homo sapiens",
    "mouse": "Mus musculus",
    "macaque": "Macaca mulatta",
    "chimpanzee": "Pan troglodytes",
    "gorilla": "Gorilla gorilla",
    "cow": "Bos taurus",
    "rat": "Rattus norvegicus",
    "horse": "Equus caballus",
}

KIM2014_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "source_url",
    "source_sha256",
    "pinned_source_verified",
    "source_line_number",
    "source_record_id",
    "reported_mhc_construct",
    "construct_resolution_status",
    "is_mutant_mhc",
    "kim2014_raw_species",
    "kim2014_raw_peptide_length",
    "kim2014_cv",
    "kim2014_raw_meas",
    "kim2014_raw_inequality",
    "raw_qualifier",
    "qualifier_provenance",
    "measurement_origin_status",
    "censoring_evidence_status",
    "benchmark_partition",
    "kim2014_overlap_status",
    "kim2014_source_lines",
    "iedb_overlap_basis",
    "iedb_overlap_status",
    "iedb_overlap_assay_iris",
    "iedb_overlap_reference_iris",
)

KIM2014_IEDB_OVERLAP_STATUSES: tuple[str, ...] = (
    "not_checked",
    "no_iedb_nm_overlap",
    "confirmed_iedb_exact_match",
    "confirmed_iedb_rounded_match",
    "iedb_pmhc_different_value_or_operator",
    "iedb_operator_unresolved",
    "iedb_multiple_candidates",
    "iedb_provenance_unresolved",
    "incompatible_kim_unit",
    "unresolved_construct_not_matched",
)


def kim2014_source_contract() -> dict[str, Any]:
    """Return a fresh, validated copy of the Kim 2014 public binding source contract."""
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if contract.get("schema_version") != 1 or contract.get("revision") != REVISION:
        raise ValueError("Unsupported Kim 2014 binding contract revision")
    source = contract.get("source", {})
    if (
        source.get("dataset") != DATASET_NAME
        or not isinstance(source.get("sha256"), str)
        or len(source["sha256"]) != 64
        or type(source.get("size_bytes")) is not int
        or source["size_bytes"] <= 0
    ):
        raise ValueError("Invalid Kim 2014 source identity in contract")
    expected = contract.get("expected_reconciliation", {})
    op_counts = expected.get("operator_counts", {})
    sp_counts = expected.get("species_counts", {})
    if (
        sum(op_counts.values()) != expected.get("n_observations")
        or sum(sp_counts.values()) != expected.get("n_observations")
        or expected.get("n_resolved_mhc_strings", 0) + expected.get("n_unresolved_mhc_strings", 0)
        != expected.get("n_raw_mhc_strings")
    ):
        raise ValueError("Kim 2014 contract reconciliation counts disagree")
    return contract


def fetch_kim2014_source(
    cache_directory: str | Path | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """Fetch checksum-pinned Kim 2014 ``bdata.20130222.mhci.public.1.txt`` via ``datacache``."""
    from .downloads import download_to_file, fetch

    if cache_directory is None:
        return fetch(DATASET_NAME, force=force)

    contract = kim2014_source_contract()
    src = contract["source"]
    directory = Path(cache_directory)
    check_cache_path(directory, directory)
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < _MIN_FREE_BYTES:
        raise OSError("Kim 2014 source download requires at least 1 GiB free disk reserve")
    dest = directory / src["filename"]
    check_cache_path(directory, dest)
    return download_to_file(
        src["source_url"],
        dest,
        label=DATASET_NAME,
        force=force,
        verbose=verbose,
        expected_sha256=src["sha256"],
        expected_size=src["size_bytes"],
    )


def _is_parsed_mutant(parsed: object) -> bool:
    if parsed is None:
        return False
    if bool(getattr(parsed, "mutations", ())):
        return True
    alpha = getattr(parsed, "alpha", None)
    beta = getattr(parsed, "beta", None)
    return bool(getattr(alpha, "mutations", ())) or bool(getattr(beta, "mutations", ()))


def _map_mhcgnomes_class(raw_cls: object) -> str:
    cls_str = str(raw_cls or "").strip()
    if cls_str in {"I", "Ia"}:
        return "I"
    if cls_str in {"Ib", "Ic", "Id", "non-classical", "non classical"}:
        return "non-classical"
    if cls_str.startswith("II"):
        return "II"
    return ""


def _resolve_kim_mhc(raw_mhc: str, raw_species: str) -> tuple[str, str, str, str, bool]:
    """Resolve a raw Kim 2014 MHC name via ``mhcgnomes``.

    Returns ``(canonical_or_raw, mhc_class_hint, species_hint, resolution_status, is_mutant)``.
    """
    cleaned = raw_mhc.strip()
    species_hint = _SPECIES_FALLBACK_MAP.get(raw_species.strip().casefold(), "")
    parsed = mhcgnomes.parse(cleaned, raise_on_error=False)
    if parsed is None:
        return cleaned, "I", species_hint, "unresolved_construct", False

    canonical = parsed.to_string()
    parsed_species = getattr(parsed, "species", None)
    if parsed_species is not None and getattr(parsed_species, "name", None):
        species_hint = str(parsed_species.name)
    cls_hint = _map_mhcgnomes_class(getattr(parsed, "mhc_class", ""))
    is_mut = _is_parsed_mutant(parsed)
    res = classify_allele_resolution(canonical)
    if res == "four_digit":
        status = "canonical_mutant_construct" if is_mut else "canonical_four_digit_allele"
    elif res == "two_digit":
        status = "canonical_two_digit_allele"
    elif res == "serological":
        status = "canonical_serotype"
    elif res == "class_only":
        status = "canonical_class_only"
    else:
        status = "canonical_other_parsed"
    return canonical, cls_hint, species_hint, status, is_mut


def scan_kim2014_binding(
    path: str | Path | None = None,
    *,
    provenance=None,
    verify_pinned_digest: bool = True,
    classify_source: bool = True,
) -> pd.DataFrame:
    """Scan Kim et al. 2014 ``bdata.20130222.mhci.public.1.txt`` into a binding DataFrame.

    Parameters
    ----------
    path
        Local path to ``bdata.20130222.mhci.public.1.txt``. When ``None``,
        resolves the dataset registered under ``"kim2014"`` via
        :func:`hitlist.downloads.get_path`.
    provenance
        Optional :class:`~hitlist.provenance.ContributorCollector` used during
        :func:`~hitlist.builder.build_observations` to capture line-level source
        contributor records.
    verify_pinned_digest
        When ``True`` (default), enforces the exact byte count, SHA-256, header,
        row count, operator counts, species counts, and unresolved allele census
        recorded in ``kim2014_binding.json``. Set ``False`` only for synthetic
        unit-test fixtures.
    classify_source
        Populate ``classify_ms_row`` source context flags for schema parity with
        :func:`hitlist.scanner.scan` (default ``True``).
    """
    if path is None:
        from .downloads import get_path

        source_path = get_path(DATASET_NAME)
    else:
        source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Kim 2014 binding file not found: {source_path}")

    contract = kim2014_source_contract()
    src_meta = contract["source"]
    protocol_meta = contract["assay_protocol"]
    expected_digest = {"sha256": src_meta["sha256"], "size_bytes": src_meta["size_bytes"]}

    before = file_digest(source_path)
    if verify_pinned_digest and before != expected_digest:
        raise ValueError(
            f"Kim 2014 binding file checksum/size mismatch at {source_path}: "
            f"got {before}, expected {expected_digest}"
        )
    raw_text = source_path.read_bytes().decode("utf-8")
    after = file_digest(source_path)
    if after != before:
        raise ValueError(f"Kim 2014 binding file changed during read: {source_path}")

    lines = raw_text.splitlines()
    if not lines:
        raise ValueError(f"Empty Kim 2014 binding file: {source_path}")
    header = lines[0]
    expected_cols = ["species", "mhc", "peptide_length", "cv", "sequence", "inequality", "meas"]
    if verify_pinned_digest:
        if header != src_meta["header"]:
            raise ValueError(
                f"Unexpected Kim 2014 header {header!r}; expected {src_meta['header']!r}"
            )
    elif header.split("\t") != expected_cols:
        raise ValueError(f"Unexpected Kim 2014 header {header!r}; expected tab-separated columns")

    pinned_verified = before == expected_digest
    pmid = int(src_meta["pmid"])
    source_url = src_meta["source_url"]
    reference_iri = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    reference_title = src_meta["reference_title"]
    assay_method = protocol_meta["assay_method"]
    response_measured = protocol_meta["response_measured"]
    reported_units = protocol_meta["reported_units"]
    assay_comments = (
        f"Kim et al. 2014 public MHC-I binding benchmark (PMID {pmid} / {src_meta['pmcid']}); "
        f"partition={BENCHMARK_PARTITION}; mixed IC50/EC50/KD nM values with preserved "
        f"censoring operators. {protocol_meta['context_note']}"
    )

    if provenance is not None:
        provenance.register_source(
            DATASET_NAME,
            source_path,
            description=f"{reference_title} ({source_url})",
        )

    assay_rec = assay_annotations("", assay_comments, assay_method, response_measured)

    construct_cache: dict[tuple[str, str], dict[str, Any]] = {}
    resolved_by_canonical: dict[str, set[str]] = defaultdict(set)
    raw_mhc_seen: set[str] = set()
    unresolved_mhc_seen: set[str] = set()
    operator_counts: Counter[str] = Counter()
    species_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for logical_row, (line_number, line) in enumerate(enumerate(lines[1:], start=2), start=1):
        if not line.strip():
            raise ValueError(f"Blank data line in Kim 2014 file at line {line_number}")
        parts = line.split("\t")
        if len(parts) != 7:
            raise ValueError(
                f"Malformed Kim 2014 row at line {line_number} "
                f"(expected 7 fields, got {len(parts)}): {line!r}"
            )
        raw_species, raw_mhc, raw_len, raw_cv, raw_seq, raw_ineq, raw_meas = [
            p.strip() for p in parts
        ]
        if raw_ineq not in _VALID_OPERATORS:
            raise ValueError(
                f"Unexpected Kim 2014 inequality {raw_ineq!r} at line {line_number}; "
                f"expected one of {sorted(_VALID_OPERATORS)}"
            )
        try:
            meas_val = float(raw_meas)
        except ValueError as err:
            raise ValueError(
                f"Non-numeric meas {raw_meas!r} in Kim 2014 file at line {line_number}"
            ) from err
        if not math.isfinite(meas_val) or meas_val <= 0.0:
            raise ValueError(
                f"Invalid non-positive or non-finite meas {raw_meas!r} at line {line_number}"
            )
        try:
            raw_len_int = int(raw_len)
        except ValueError as err:
            raise ValueError(
                f"Invalid peptide_length {raw_len!r} in Kim 2014 file at line {line_number}"
            ) from err

        raw_mhc_seen.add(raw_mhc)
        operator_counts[raw_ineq] += 1
        species_counts[raw_species] += 1

        ckey = (raw_species, raw_mhc)
        cmeta = construct_cache.get(ckey)
        if cmeta is None:
            mhc_res_input, cls_hint, sp_hint, c_status, is_mut = _resolve_kim_mhc(
                raw_mhc, raw_species
            )
            if c_status == "unresolved_construct":
                unresolved_mhc_seen.add(raw_mhc)
            else:
                resolved_by_canonical[mhc_res_input].add(raw_mhc)
            mhc_annot = resolve_mhc_annotation(mhc_res_input, cls_hint, sp_hint)
            mhc_fields: dict[str, Any] = mhc_annot.as_record_fields()
            if not mhc_fields["mhc_class"] and cls_hint:
                mhc_fields["mhc_class"] = cls_hint
            if not mhc_fields["mhc_species"] and sp_hint:
                mhc_fields["mhc_species"] = sp_hint
            mhc_res = str(mhc_fields["mhc_restriction"])
            mhc_cls = str(mhc_fields["mhc_class"])
            mhc_sp = str(mhc_fields["mhc_species"])
            non_pep = is_non_peptide_ligand(mhc_res)
            src_flags: dict[str, Any] = (
                classify_ms_row(
                    "",
                    "",
                    "",
                    "",
                    "",
                    pmid,
                    mhc_restriction=mhc_res,
                    mhc_species_context=mhc_sp,
                    submission_id="",
                    assay_comments=assay_comments,
                )
                if classify_source
                else {}
            )
            res_ev = restriction_evidence_for_row(
                mhc_res,
                pmid=pmid,
                submission_id="",
                is_binding_assay=True,
                is_monoallelic=bool(src_flags.get("is_monoallelic", False)),
                process_type="",
                disease="",
                culture_condition="",
                source_tissue="",
                cell_name="",
                assay_comments=assay_comments,
                assay_method=assay_method,
                response_measured=response_measured,
                qualitative_measurement="",
            )
            allele_set, set_prov, set_size = expand_allele_set(
                mhc_res,
                "",
                pmid,
                mhc_cls,
                frozenset(),
                species_context=mhc_sp,
            )
            cmeta_entry: dict[str, Any] = {
                "mhc_fields": mhc_fields,
                "mhc_species": mhc_sp,
                "construct_resolution_status": c_status,
                "is_mutant_mhc": is_mut,
                "is_non_peptide_ligand": non_pep,
                "src_flags": src_flags,
                "res_ev": res_ev,
                "mhc_allele_set": allele_set,
                "mhc_allele_provenance": set_prov,
                "mhc_allele_set_size": set_size,
            }
            construct_cache[ckey] = cmeta_entry
            cmeta = cmeta_entry

        seq_upper = raw_seq.upper()
        if _PLAIN_AA_RE.match(seq_upper):
            bare_peptide = seq_upper
            peptide_modifications_str = ""
            has_ptm = False
            peptide_extended = ""
        else:
            bare_peptide, peptide_modifications_str, has_ptm, peptide_extended = (
                parse_peptide_modifications(raw_seq)
            )
        if not bare_peptide:
            raise ValueError(f"Empty peptide in Kim 2014 file at line {line_number}")

        source_record_id = f"kim2014:bdata.20130222.mhci.public.1.txt:line:{line_number}"
        assay_iri = f"{source_url}#line={line_number}"

        prov_id = ""
        if provenance is not None:
            raw_fields = {
                "species": raw_species,
                "mhc": raw_mhc,
                "peptide_length": raw_len,
                "cv": raw_cv,
                "sequence": raw_seq,
                "inequality": raw_ineq,
                "meas": raw_meas,
                "line_number": line_number,
                "pmid": str(pmid),
                "benchmark_partition": BENCHMARK_PARTITION,
                "source_url": source_url,
                "source_sha256": before["sha256"],
            }
            rec_id = provenance.record(
                DATASET_NAME,
                logical_row,
                raw_fields,
                [raw_species, raw_mhc, raw_len, raw_cv, raw_seq, raw_ineq, raw_meas],
            )
            prov_id = provenance.observe(rec_id)

        cmeta_mhc: dict[str, Any] = cmeta["mhc_fields"]
        cmeta_flags: dict[str, Any] = cmeta["src_flags"]
        record: dict[str, Any] = {
            "peptide": bare_peptide,
            "peptide_modifications": peptide_modifications_str,
            "has_ptm": has_ptm,
            "peptide_extended": peptide_extended,
            **cmeta_mhc,
            "assay_iri": assay_iri,
            "reference_iri": reference_iri,
            "pmid": pmid,
            "submission_id": "",
            "reference_title": reference_title,
            "reference_authors": "",
            "reference_journal": "BMC Bioinformatics",
            "reference_year": 2014,
            "source_molecule": "",
            "source_molecule_iri": "",
            "molecule_parent": "",
            "molecule_parent_iri": "",
            "epitope_start_pos": pd.NA,
            "epitope_end_pos": pd.NA,
            "iedb_modified_residues": "",
            "iedb_modifications": "",
            "source_organism": "",
            "species": "",
            "host": "",
            "host_sex": "",
            "host_age": "",
            "host_geolocation": "",
            "host_mhc_types": "",
            "process_type": "",
            "in_vitro_process_type": "",
            "disease": "",
            "disease_stage": "",
            "source_tissue": "",
            "cell_name": "",
            "culture_condition": "",
            "antigen_processing_comments": "",
            "assay_location_in_reference": "",
            "assay_comments": assay_comments,
            "qualitative_measurement": "",
            "assay_method": assay_method,
            "response_measured": response_measured,
            "measurement_units": reported_units,
            "measurement_inequality": raw_ineq,
            "quantitative_measurement": raw_meas,
            "quantitative_value": meas_val,
            "n_subjects_tested": pd.NA,
            "n_subjects_responded": pd.NA,
            "response_frequency_pct": float("nan"),
            "pdb_id": "",
            "mhc_restriction_evidence_code": "",
            **assay_rec,
            "is_non_peptide_ligand": cmeta["is_non_peptide_ligand"],
            **cmeta_flags,
            "restriction_evidence": cmeta["res_ev"],
            "mhc_allele_set": cmeta["mhc_allele_set"],
            "mhc_allele_provenance": cmeta["mhc_allele_provenance"],
            "mhc_allele_set_size": cmeta["mhc_allele_set_size"],
            "ms_confidence_tier": "unreported",
            "ms_id_evidence": "unreported",
            "ms_psm_count": pd.NA,
            "ms_qvalue": float("nan"),
            "ms_pep": float("nan"),
            "ms_confidence_source": "",
            "attributed_sample_label": "",
            "source": DATASET_NAME,
            "source_url": source_url,
            "source_sha256": before["sha256"],
            "pinned_source_verified": pinned_verified,
            "source_line_number": line_number,
            "source_record_id": source_record_id,
            "reported_mhc_construct": raw_mhc,
            "construct_resolution_status": cmeta["construct_resolution_status"],
            "is_mutant_mhc": cmeta["is_mutant_mhc"],
            "kim2014_raw_species": raw_species,
            "kim2014_raw_peptide_length": raw_len_int,
            "kim2014_cv": raw_cv,
            "kim2014_raw_meas": raw_meas,
            "kim2014_raw_inequality": raw_ineq,
            "benchmark_partition": BENCHMARK_PARTITION,
            "raw_qualifier": raw_ineq,
            "qualifier_provenance": "reported_in_source_table",
            "measurement_origin_status": "compiled_binding_benchmark",
            "censoring_evidence_status": "reported_operator",
            "kim2014_overlap_status": "",
            "kim2014_source_lines": str(line_number),
            "iedb_overlap_basis": "",
            "iedb_overlap_status": "not_checked",
            "iedb_overlap_assay_iris": "",
            "iedb_overlap_reference_iris": "",
        }
        if provenance is not None:
            record["provenance_id"] = prov_id
        rows.append(record)

    collisions = {
        canon: sorted(raws) for canon, raws in resolved_by_canonical.items() if len(raws) > 1
    }
    if verify_pinned_digest:
        exp = contract["expected_reconciliation"]
        if (
            len(rows) != exp["n_observations"]
            or len(raw_mhc_seen) != exp["n_raw_mhc_strings"]
            or len(unresolved_mhc_seen) != exp["n_unresolved_mhc_strings"]
            or sorted(unresolved_mhc_seen) != sorted(exp["unresolved_mhc_strings"])
            or len(collisions) != exp["n_normalization_collisions"]
            or dict(operator_counts) != exp["operator_counts"]
            or dict(species_counts) != exp["species_counts"]
        ):
            raise ValueError(
                "Kim 2014 binding reconciliation counts disagreed with pinned contract: "
                f"rows={len(rows)}, mhc={len(raw_mhc_seen)}, unresolved={sorted(unresolved_mhc_seen)}, "
                f"collisions={collisions}"
            )

    df = pd.DataFrame(rows)
    df.attrs["normalization_collisions"] = collisions
    df.attrs["unresolved_mhc_strings"] = sorted(unresolved_mhc_seen)
    return df


class _Candidate(NamedTuple):
    value: float
    operator: str
    basis: str
    assay: str
    reference: str
    contributor: str
    position: int


def _tokens(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series("", index=frame.index, dtype="string")
    return frame[name].astype("string").fillna("").str.strip()


def _identities(frame: pd.DataFrame) -> pd.Series:
    raw = _tokens(frame, "mhc_restriction")
    return raw.map({token: resolve_allele_identity(token) for token in raw.unique()}).fillna("")


def _binding_candidates(frame: pd.DataFrame | None) -> dict[tuple[str, str], list[_Candidate]]:
    from .model_training import _MOLAR_FACTORS_TO_NM, _standardize_binding_values

    groups: dict[tuple[str, str], list[_Candidate]] = defaultdict(list)
    if frame is None or frame.empty or "quantitative_value" not in frame:
        return groups
    units = _tokens(frame, "measurement_units")
    keep = units.isin(_MOLAR_FACTORS_TO_NM) & _tokens(frame, "source").isin(["", "iedb", "cedar"])
    keep &= ~single_chain_exclusion_mask(frame)
    if "has_ptm" in frame:
        keep &= ~frame["has_ptm"].astype("boolean").fillna(False)
    positions = np.flatnonzero(keep)
    if not len(positions):
        return groups
    columns = (
        "mhc_restriction",
        "peptide",
        "response_measured",
        "measurement_units",
        "measurement_inequality",
        "quantitative_value",
        "is_binding_assay",
        "evidence_kind",
        "source",
        "assay_iri",
        "reference_iri",
        "pmid",
        "provenance_id",
    )
    rows = frame[[c for c in columns if c in frame]].iloc[positions].reset_index(drop=True)
    _standardize_binding_values(rows)
    values = rows["standardized_value"].copy()
    # Older callers supplied only a molar unit and no endpoint. A missing
    # endpoint cannot authorize any #1392 paper override.
    unnamed = _tokens(rows, "response_measured").eq("") & rows.binding_endpoint_family.ne(
        "not_binding"
    )
    if unnamed.any():
        values.loc[unnamed] = pd.to_numeric(
            rows.loc[unnamed, "quantitative_value"], errors="coerce"
        ) * _tokens(rows, "measurement_units")[unnamed].map(_MOLAR_FACTORS_TO_NM)
    basis = rows["operator_review_status"].replace({"": "reported", "control": "reported"})
    basis = basis.mask(
        rows.normalized_inequality.eq("") & basis.eq("reported"), rows.censoring_status
    )
    for allele, peptide, value, op, why, assay, reference, pid, pos in zip(
        _identities(rows),
        _tokens(rows, "peptide").str.upper(),
        values,
        rows.normalized_inequality,
        basis,
        _tokens(rows, "assay_iri"),
        _tokens(rows, "reference_iri"),
        _tokens(rows, "provenance_id"),
        positions,
        strict=True,
    ):
        if allele and peptide and pd.notna(value) and math.isfinite(value) and value > 0:
            groups[(allele, peptide)].append(
                _Candidate(value, op, why, assay, reference, pid, int(pos))
            )
    return groups


def _round_sig_figs(value: float, sig_figs: int = 3) -> float:
    """Round a positive finite float to *sig_figs* significant digits."""
    exponent = math.floor(math.log10(abs(value)))
    return round(value, sig_figs - 1 - exponent)


def _trunc_sig_figs(value: float, sig_figs: int = 3) -> float:
    """Truncate a positive finite float toward zero to *sig_figs* significant digits."""
    exponent = math.floor(math.log10(abs(value)))
    scale = 10.0 ** (sig_figs - 1 - exponent)
    return math.floor(value * scale + 1e-12) / scale


def _matches_sigfig_rounding(a: float, b: float, *, sig_figs: int = 3) -> bool:
    """Return True when one positive value is the 3-sig-fig rounded/truncated form of the other.

    IEDB historically stored Sette/Buus reciprocal relative-binding IC50 values rounded
    or truncated to 3 significant digits (e.g. Kim ``18834.028`` vs IEDB ``18800.0``,
    or Kim ``1089.004`` vs IEDB ``1080.0``; see #1732).
    """
    if a <= 0 or b <= 0 or not (math.isfinite(a) and math.isfinite(b)):
        return False
    for source_val, target_val in ((a, b), (b, a)):
        for approx in (
            _round_sig_figs(source_val, sig_figs),
            _trunc_sig_figs(source_val, sig_figs),
        ):
            if abs(target_val - approx) <= max(1e-6, 1e-4 * max(target_val, approx)):
                return True
    return False


def _compare_candidates(
    hits: list[_Candidate], value: float, operator: str, relative_tolerance: float
) -> tuple[str, str, list[_Candidate], list[_Candidate]]:
    """Return disposition, reason, best candidates and all possible benchmark overlaps."""
    if not hits:
        return "no_iedb_nm_overlap", "", [], []
    exact, rounded, uncertain = [], [], []
    same_value = False
    for hit in hits:
        delta = abs(hit.value - value)
        within_rel = delta <= max(1e-6, relative_tolerance * max(hit.value, value))
        within_sigfig = relative_tolerance > 0 and _matches_sigfig_rounding(
            value, hit.value, sig_figs=3
        )
        if not (within_rel or within_sigfig):
            continue
        same_value = True
        if not operator or not hit.operator:
            uncertain.append(hit)
        elif operator == hit.operator:
            (exact if delta <= 1e-9 else rounded).append(hit)
    candidates = exact + rounded + uncertain
    chosen = exact or rounded
    if chosen:
        # Repeated appearances of the same identified observation count once.
        # A tie between distinct assays cannot establish which supplied the
        # benchmark observation. Redirecting to all can span frozen splits.
        if len(chosen) > 1:
            identities = {(h.contributor, h.assay, h.reference) for h in chosen}
            if len(identities) > 1 or not (chosen[0].contributor or chosen[0].assay):
                basis = "multiple_exact_targets" if exact else "multiple_rounded_targets"
                return "iedb_multiple_candidates", basis, chosen, candidates
        status = "confirmed_iedb_exact_match" if exact else "confirmed_iedb_rounded_match"
        return status, ";".join(sorted({hit.basis for hit in chosen})), chosen, candidates
    if uncertain:
        basis = (
            ";".join(sorted({hit.basis for hit in uncertain}))
            if operator
            else "kim_operator_unresolved"
        )
        return "iedb_operator_unresolved", basis, [], uncertain
    reason = "different_operator" if same_value else "different_value"
    return "iedb_pmhc_different_value_or_operator", reason, [], []


def reconcile_kim2014_with_binding(
    kim_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
    *,
    relative_value_tolerance: float = 5e-3,
) -> pd.DataFrame:
    """Compare reported or reviewed operators and values without imputing equality.

    Keep all matching pMHC locators for inspection. Only identical, known
    operators qualify for redirects. Numeric matches within 1e-9 nM take
    precedence over rounded matches within max(1e-6 nM, relative tolerance) or
    exact 3-significant-figure rounding/truncation (#1732). Legacy non-human
    aliases (e.g. ``BoLA-HD6`` -> ``BoLA-6*013:01``, ``ELA-A1`` -> ``ELA-A1 class I``)
    and 1-field legacy alleles (e.g. ``Mamu-A1*001`` -> ``Mamu-A1*001:01``) fall
    back to canonical 2-field IEDB candidates when no exact allele match exists.
    """
    from .measurement_operators import OPERATOR_STATUS
    from .model_training import _MOLAR_FACTORS_TO_NM

    if relative_value_tolerance < 0 or not math.isfinite(relative_value_tolerance):
        raise ValueError("relative_value_tolerance must be finite and nonnegative")
    result = kim_df.copy()
    columns = (
        "iedb_overlap_status",
        "iedb_overlap_basis",
        "iedb_overlap_assay_iris",
        "iedb_overlap_reference_iris",
    )
    if result.empty:
        for col in columns:
            result[col] = pd.Series(dtype="string")
        return result

    groups = _binding_candidates(binding_df)
    # Build secondary 1-field fallback index for legacy 1-field alleles (e.g. Mamu-A1*001
    # matching Mamu-A1*001:01 in modern IEDB; #1732) without conflating distinct 2-field alleles.
    groups_by_1field: dict[tuple[str, str], list[_Candidate]] = defaultdict(list)
    for (g_allele, g_pep), g_hits in groups.items():
        if "*" in g_allele and ":" in g_allele:
            prefix = g_allele.split(":", 1)[0]
            groups_by_1field[(prefix, g_pep)].extend(g_hits)
    raw_aliases = kim2014_source_contract().get("legacy_allele_aliases", {})
    legacy_aliases: dict[str, str] = {}
    for src_a, tgt_a in raw_aliases.items():
        src_id = resolve_allele_identity(str(src_a)) or str(src_a)
        tgt_id = resolve_allele_identity(str(tgt_a)) or str(tgt_a)
        legacy_aliases[src_id] = tgt_id

    operators = _tokens(result, "measurement_inequality").replace({"≤": "<=", "≥": ">="})
    operators = operators.where(operators.isin(OPERATOR_STATUS), "")
    numbers = pd.to_numeric(result["quantitative_value"], errors="coerce")
    # A legacy projection may omit this column. The public contract fixes
    # its unit at nM. An explicit missing or unsupported unit cannot match.
    factors = (
        _tokens(result, "measurement_units").map(_MOLAR_FACTORS_TO_NM)
        if "measurement_units" in result
        else pd.Series(1.0, index=result.index)
    )
    decisions = []
    targets: list[list[str]] = []
    overlap: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for allele, peptide, status, value, factor, op, line in zip(
        _identities(result),
        _tokens(result, "peptide").str.upper(),
        _tokens(result, "construct_resolution_status"),
        numbers,
        factors,
        operators,
        _tokens(result, "source_line_number"),
        strict=True,
    ):
        if status == "unresolved_construct" or not allele:
            decisions.append(("unresolved_construct_not_matched", "", "", ""))
            targets.append([])
            continue
        if pd.isna(factor):
            decisions.append(("incompatible_kim_unit", "unsupported_unit", "", ""))
            targets.append([])
            continue
        value *= factor
        hits = groups.get((allele, peptide), [])
        if not hits and allele in legacy_aliases:
            hits = groups.get((legacy_aliases[allele], peptide), [])
        if not hits and "*" in allele and ":" not in allele:
            hits = groups_by_1field.get((allele, peptide), [])
        if pd.isna(value) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid Kim quantitative value")
        disposition, basis, matched, candidates = _compare_candidates(
            hits, value, op, relative_value_tolerance
        )
        decisions.append(
            (
                disposition,
                basis,
                ";".join(sorted({h.assay for h in hits if h.assay})),
                ";".join(sorted({h.reference for h in hits if h.reference})),
            )
        )
        targets.append(
            []
            if disposition == "iedb_multiple_candidates"
            else list(dict.fromkeys(h.contributor for h in matched if h.contributor))
        )
        for hit in candidates:
            why = (
                disposition
                if hit in matched
                else (
                    "iedb_operator_unresolved"
                    if not op or not hit.operator
                    else "rounded_alternative"
                )
            )
            overlap[hit.position].add((line, why))

    for col, items in zip(columns, zip(*decisions, strict=True), strict=True):
        result[col] = pd.Series(items, index=result.index, dtype="string")
    result.attrs["_matched_prov_targets"] = targets
    result.attrs["_kim_overlap"] = dict(overlap)
    return result


def deduplicate_kim2014_against_binding(
    kim_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
    *,
    provenance=None,
    annotate_binding: bool = False,
    relative_value_tolerance: float = 5e-3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile Kim 2014 against ``binding_df``, dropping only verified duplicates (#1167).

    Redirects contributor provenance for every dropped verified duplicate
    (``confirmed_iedb_exact_match`` or ``confirmed_iedb_rounded_match``) onto
    the matching IEDB ``provenance_id`` via ``supplementary_overlap`` while
    retaining all novel pMHC pairs, all distinct value/operator measurements on
    shared pMHC pairs, and unresolved records (for explicit accounting).
    The builder sets ``annotate_binding`` to add reverse benchmark links to
    ``binding_df`` in place for exclusion, retaining its own source attribution.
    """
    reconciled = reconcile_kim2014_with_binding(
        kim_df, binding_df, relative_value_tolerance=relative_value_tolerance
    )
    dup_statuses = {"confirmed_iedb_exact_match", "confirmed_iedb_rounded_match"}
    dup_mask = reconciled["iedb_overlap_status"].isin(dup_statuses)
    unres_mask = reconciled["iedb_overlap_status"].eq("unresolved_construct_not_matched")

    n_redirect_links = 0
    matched_targets: list[list[str]] = reconciled.attrs.pop("_matched_prov_targets", [])
    overlap = reconciled.attrs.pop("_kim_overlap", {})
    if annotate_binding and binding_df is not None:
        lines = np.full(len(binding_df), "", dtype=object)
        statuses = np.full(len(binding_df), "", dtype=object)
        for position, links in overlap.items():
            lines[position] = ";".join(sorted({line for line, _ in links if line}))
            statuses[position] = ";".join(sorted({why for _, why in links}))
        binding_df["kim2014_source_lines"] = pd.array(lines, dtype="string")
        binding_df["kim2014_overlap_status"] = pd.array(statuses, dtype="string")

    if dup_mask.any() and provenance is not None:
        prov_ids = _tokens(reconciled, "provenance_id").tolist()
        missing = np.zeros(len(reconciled), dtype=bool)
        redirected: set[tuple[str, str]] = set()
        for pos in np.flatnonzero(dup_mask):
            src_pid = prov_ids[pos]
            destinations = [pid for pid in matched_targets[pos] if pid != src_pid]
            if not src_pid or not destinations:
                missing[pos] = True
                continue
            for tgt_pid in destinations:
                if (src_pid, tgt_pid) not in redirected:
                    provenance.redirect(src_pid, tgt_pid, "supplementary_overlap")
                    redirected.add((src_pid, tgt_pid))
        n_redirect_links = len(redirected)
        reconciled.loc[missing, "iedb_overlap_status"] = "iedb_provenance_unresolved"
        reconciled.loc[missing, "iedb_overlap_basis"] = "missing_contributor_link"
        dup_mask &= ~missing

    retained = reconciled.loc[~dup_mask].reset_index(drop=True)
    status_counts = {
        status: int((reconciled["iedb_overlap_status"] == status).sum())
        for status in KIM2014_IEDB_OVERLAP_STATUSES
        if int((reconciled["iedb_overlap_status"] == status).sum()) > 0
    }
    by_operator: dict[str, dict[str, int]] = {}
    if "measurement_inequality" in reconciled.columns:
        for op, grp in reconciled.groupby("measurement_inequality", observed=True):
            op_s = str(op)
            by_operator[op_s] = {
                "n_input_rows": len(grp),
                "n_duplicate_rows": int(grp["iedb_overlap_status"].isin(dup_statuses).sum()),
                "n_retained_rows": int((~grp["iedb_overlap_status"].isin(dup_statuses)).sum()),
                "n_unresolved_rows": int(
                    grp["iedb_overlap_status"].eq("unresolved_construct_not_matched").sum()
                ),
            }

    summary: dict[str, Any] = {
        "n_input_rows": len(reconciled),
        "n_retained_rows": len(retained),
        "n_dropped_verified_duplicates": int(dup_mask.sum()),
        "n_unresolved_rows": int(unres_mask.sum()),
        "n_provenance_redirect_links": n_redirect_links,
        "n_benchmark_overlap_rows": len(overlap),
        "n_operator_unresolved_rows": status_counts.get("iedb_operator_unresolved", 0),
        "n_ambiguous_rows": status_counts.get("iedb_multiple_candidates", 0),
        "by_iedb_overlap_status": status_counts,
        "by_operator": by_operator,
        "normalization_collisions": kim_df.attrs.get("normalization_collisions", {}),
        "unresolved_mhc_strings": kim_df.attrs.get("unresolved_mhc_strings", []),
    }
    return retained, summary


def load_kim2014_binding(
    path: str | Path | None = None,
    *,
    binding_df: pd.DataFrame | None = None,
    deduplicate_confirmed_iedb: bool = False,
    allow_download: bool = False,
    verify_pinned_digest: bool = True,
) -> pd.DataFrame:
    """Load source-qualified Kim et al. 2014 public binding rows directly."""
    resolved_path = path
    if resolved_path is None:
        from .downloads import get_path

        try:
            resolved_path = get_path(DATASET_NAME)
        except (KeyError, FileNotFoundError):
            if not allow_download:
                raise
            resolved_path = fetch_kim2014_source()

    df = scan_kim2014_binding(
        resolved_path, verify_pinned_digest=verify_pinned_digest, classify_source=True
    )
    if binding_df is not None:
        if deduplicate_confirmed_iedb:
            df, _ = deduplicate_kim2014_against_binding(df, binding_df)
        else:
            df = reconcile_kim2014_with_binding(df, binding_df)
    return df
