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
``bdata.20130222.mhci.public.1.txt`` (PMID 25017736 / PMC4120718; 179,692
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
from typing import Any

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
from .managed_assets import check_cache_path
from .peptide_modifications import parse_peptide_modifications
from .provenance import file_digest

REVISION = "kim2014_mhci_public_binding_v1"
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
    "benchmark_partition",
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
    "unresolved_construct_not_matched",
)

_MOLAR_TO_NM: dict[str, float] = {
    "nM": 1.0,
    "nm": 1.0,
    "pM": 1e-3,
    "pm": 1e-3,
    "fM": 1e-6,
    "fm": 1e-6,
    "uM": 1e3,
    "um": 1e3,
    "µM": 1e3,
    "μM": 1e3,
    "mM": 1e6,
    "M": 1e9,
}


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


def _normalize_operator(op: str) -> str:
    s = str(op or "").strip()
    if s in {"", "="}:
        return "="
    if s in {"<", "<="}:
        return "<"
    if s in {">", ">="}:
        return ">"
    return s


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
        f"censoring operators."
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
            "host": cmeta["mhc_species"],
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


def reconcile_kim2014_with_binding(
    kim_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
    *,
    relative_value_tolerance: float = 1e-4,
) -> pd.DataFrame:
    """Annotate Kim 2014 rows with IEDB/CEDAR molar-affinity overlap provenance (#1167).

    Matches each Kim 2014 row against non-``kim2014`` molar binding rows in
    ``binding_df`` (converted to ``nM``) on canonical ``(allele, peptide)``,
    normalized censoring operator (``=`` / ``<`` / ``>``), and numeric value:

    - ``unresolved_construct_not_matched``: ``mhcgnomes`` could not resolve the
      reported MHC string (e.g. ``HLA-A3/11``).
    - ``no_iedb_nm_overlap``: no molar ``nM`` measurement exists on the same
      ``(allele, peptide)`` in ``binding_df``.
    - ``confirmed_iedb_exact_match``: same ``(allele, peptide, operator)`` with
      value agreeing within ``1e-9`` nM.
    - ``confirmed_iedb_rounded_match``: same ``(allele, peptide, operator)``
      with value agreeing within ``max(1e-6, relative_value_tolerance * max(|a|, |b|))``.
    - ``iedb_pmhc_different_value_or_operator``: same ``(allele, peptide)``
      exists in ``binding_df`` with a different value or censoring operator
      (preserved as a distinct measurement, never overwritten).
    """
    if relative_value_tolerance < 0 or not math.isfinite(relative_value_tolerance):
        raise ValueError("relative_value_tolerance must be finite and nonnegative")

    result = kim_df.copy()
    if result.empty:
        for col in (
            "iedb_overlap_status",
            "iedb_overlap_assay_iris",
            "iedb_overlap_reference_iris",
        ):
            result[col] = pd.Series(dtype="string")
        return result

    if binding_df is None or binding_df.empty:
        unres = (
            result["construct_resolution_status"].astype("string").eq("unresolved_construct")
            if "construct_resolution_status" in result.columns
            else pd.Series(False, index=result.index)
        )
        result["iedb_overlap_status"] = pd.Series(
            np.where(unres, "unresolved_construct_not_matched", "no_iedb_nm_overlap"),
            index=result.index,
            dtype="string",
        )
        result["iedb_overlap_assay_iris"] = pd.Series("", index=result.index, dtype="string")
        result["iedb_overlap_reference_iris"] = pd.Series("", index=result.index, dtype="string")
        return result

    bind = binding_df
    if "source" in bind.columns:
        bind = bind[~bind["source"].astype("string").fillna("").eq(DATASET_NAME)]

    iedb_by_pmhc: dict[tuple[str, str], list[tuple[str, float, str, str, str]]] = {}
    if not bind.empty and "measurement_units" in bind.columns:
        b_units = bind["measurement_units"].astype("string").fillna("").str.strip()
        b_mult = b_units.map(_MOLAR_TO_NM)
        molar_mask = b_mult.notna()
        if molar_mask.any():
            b_molar = bind.loc[molar_mask]
            b_vals = (
                pd.to_numeric(b_molar["quantitative_value"], errors="coerce")
                * b_mult.loc[molar_mask].to_numpy(dtype=np.float64)
                if "quantitative_value" in b_molar.columns
                else pd.Series(np.nan, index=b_molar.index, dtype="float64")
            )
            b_rest = b_molar["mhc_restriction"].astype("string").fillna("").str.strip()
            b_id_map = {raw: resolve_allele_identity(raw) for raw in b_rest.unique()}
            b_ids = b_rest.map(b_id_map)
            b_peps = b_molar["peptide"].astype("string").fillna("").str.strip().str.upper()
            b_ineqs = (
                b_molar["measurement_inequality"]
                .astype("string")
                .fillna("")
                .map(_normalize_operator)
                if "measurement_inequality" in b_molar.columns
                else pd.Series("=", index=b_molar.index, dtype="string")
            )
            b_assay = (
                b_molar["assay_iri"].astype("string").fillna("").str.strip()
                if "assay_iri" in b_molar.columns
                else pd.Series("", index=b_molar.index, dtype="string")
            )
            b_ref = (
                b_molar["reference_iri"].astype("string").fillna("").str.strip()
                if "reference_iri" in b_molar.columns
                else pd.Series("", index=b_molar.index, dtype="string")
            )
            b_prov = (
                b_molar["provenance_id"].astype("string").fillna("").str.strip()
                if "provenance_id" in b_molar.columns
                else pd.Series("", index=b_molar.index, dtype="string")
            )
            for aid, pep, op, val_nm, airi, riri, pid in zip(
                b_ids.tolist(),
                b_peps.tolist(),
                b_ineqs.tolist(),
                b_vals.tolist(),
                b_assay.tolist(),
                b_ref.tolist(),
                b_prov.tolist(),
                strict=False,
            ):
                if aid and pep and pd.notna(val_nm) and math.isfinite(float(val_nm)):
                    iedb_by_pmhc.setdefault((aid, pep), []).append(
                        (str(op), float(val_nm), str(airi), str(riri), str(pid))
                    )

    k_rest = result["mhc_restriction"].astype("string").fillna("").str.strip()
    k_id_map = {raw: resolve_allele_identity(raw) for raw in k_rest.unique()}
    k_ids = k_rest.map(k_id_map)
    k_peps = result["peptide"].astype("string").fillna("").str.strip().str.upper()
    k_vals = pd.to_numeric(result["quantitative_value"], errors="coerce")
    k_ops = result["measurement_inequality"].astype("string").fillna("").map(_normalize_operator)
    k_cstatus = (
        result["construct_resolution_status"].astype("string").fillna("")
        if "construct_resolution_status" in result.columns
        else pd.Series("", index=result.index, dtype="string")
    )

    statuses: list[str] = []
    assay_iris_out: list[str] = []
    ref_iris_out: list[str] = []
    matched_prov_targets: list[list[str]] = []

    for aid, pep, op, val_nm, cstat in zip(
        k_ids.tolist(),
        k_peps.tolist(),
        k_ops.tolist(),
        k_vals.tolist(),
        k_cstatus.tolist(),
        strict=False,
    ):
        if cstat == "unresolved_construct" or not aid:
            statuses.append("unresolved_construct_not_matched")
            assay_iris_out.append("")
            ref_iris_out.append("")
            matched_prov_targets.append([])
            continue
        hits = iedb_by_pmhc.get((aid, pep))
        if not hits:
            statuses.append("no_iedb_nm_overlap")
            assay_iris_out.append("")
            ref_iris_out.append("")
            matched_prov_targets.append([])
            continue

        assay_iris_out.append(";".join(sorted({h[2] for h in hits if h[2]})))
        ref_iris_out.append(";".join(sorted({h[3] for h in hits if h[3]})))

        v_f = float(val_nm)
        exact_pids = [h[4] for h in hits if h[0] == op and abs(h[1] - v_f) <= 1e-9 and h[4]]
        if any(h[0] == op and abs(h[1] - v_f) <= 1e-9 for h in hits):
            statuses.append("confirmed_iedb_exact_match")
            matched_prov_targets.append(list(dict.fromkeys(exact_pids)))
            continue

        close_pids = [
            h[4]
            for h in hits
            if h[0] == op
            and abs(h[1] - v_f) <= max(1e-6, relative_value_tolerance * max(abs(h[1]), abs(v_f)))
            and h[4]
        ]
        if any(
            h[0] == op
            and abs(h[1] - v_f) <= max(1e-6, relative_value_tolerance * max(abs(h[1]), abs(v_f)))
            for h in hits
        ):
            statuses.append("confirmed_iedb_rounded_match")
            matched_prov_targets.append(list(dict.fromkeys(close_pids)))
            continue

        statuses.append("iedb_pmhc_different_value_or_operator")
        matched_prov_targets.append([])

    result["iedb_overlap_status"] = pd.Series(statuses, index=result.index, dtype="string")
    result["iedb_overlap_assay_iris"] = pd.Series(
        assay_iris_out, index=result.index, dtype="string"
    )
    result["iedb_overlap_reference_iris"] = pd.Series(
        ref_iris_out, index=result.index, dtype="string"
    )
    result.attrs["_matched_prov_targets"] = matched_prov_targets
    return result


def deduplicate_kim2014_against_binding(
    kim_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
    *,
    provenance=None,
    relative_value_tolerance: float = 1e-4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile Kim 2014 against ``binding_df``, dropping only verified duplicates (#1167).

    Redirects contributor provenance for every dropped verified duplicate
    (``confirmed_iedb_exact_match`` or ``confirmed_iedb_rounded_match``) onto
    the matching IEDB ``provenance_id`` via ``supplementary_overlap`` while
    retaining all novel pMHC pairs, all distinct value/operator measurements on
    shared pMHC pairs, and unresolved records (for explicit accounting).
    """
    reconciled = reconcile_kim2014_with_binding(
        kim_df, binding_df, relative_value_tolerance=relative_value_tolerance
    )
    dup_statuses = {"confirmed_iedb_exact_match", "confirmed_iedb_rounded_match"}
    dup_mask = reconciled["iedb_overlap_status"].isin(dup_statuses)
    unres_mask = reconciled["iedb_overlap_status"].eq("unresolved_construct_not_matched")

    n_redirect_links = 0
    matched_targets: list[list[str]] = reconciled.attrs.pop("_matched_prov_targets", [])
    if (
        dup_mask.any()
        and provenance is not None
        and "provenance_id" in reconciled.columns
        and len(matched_targets) == len(reconciled)
    ):
        prov_ids = reconciled["provenance_id"].astype("string").fillna("").str.strip().tolist()
        for is_dup, src_pid, tgt_list in zip(
            dup_mask.tolist(), prov_ids, matched_targets, strict=False
        ):
            if not is_dup or not src_pid:
                continue
            for tgt_pid in tgt_list:
                if src_pid != tgt_pid:
                    provenance.redirect(src_pid, tgt_pid, "supplementary_overlap")
                    n_redirect_links += 1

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
