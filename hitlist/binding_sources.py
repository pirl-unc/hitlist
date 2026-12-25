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

"""Shared loader for YAML-declared external public MHC binding archives (#1708).

Qualifies external public binding affinity archives listed in
``hitlist/data/binding_sources.yaml`` — starting with DTU's NetMHCIIpan-4.3
public Class II BA archive (``NetMHCIIpan_train.tar.gz``, members
``c000_ba``..``c004_ba``; Nilsson et al. 2023, PMID 37939175 / Reynisson et al.
2020 / Jensen et al. 2018; 129,110 quantitative Class II measurements across 80
MHC-II alleles spanning HLA-DR, HLA-DQ, HLA-DP, and mouse H-2) — for Hitlist's
shared ``binding.parquet`` and ``binding_affinity.parquet`` tables:

- Fetches archives on demand via ``datacache`` with pinned SHA-256 and
  byte-size verification; never bundles non-Apache-2.0 files into the wheel.
- Parses ONLY the binding affinity (``c00*_ba``) partitions, strictly skipping
  eluted-ligand MS (``c00*_el``) files so MS rows never enter ``binding.parquet``.
- Back-transforms ``y = 1 - log(IC50_nM) / log(50000)`` with mathematically
  honest censoring provenance:
  - ``y <= 0.0`` -> ``>= 50000.0 nM`` (``log50k_floor_clamped_ge_50000nm``)
  - ``y >= 1.0`` -> ``<= 1.0 nM`` (``log50k_ceiling_clamped_le_1nm``)
  - ``0 < y < 1`` -> blank inequality (``source_transform_omits_operator``)
- Reconciles against primary IEDB/CEDAR quantitative Class II nM rows on
  canonical ``(allele, peptide)``: retains the richer primary record whenever
  already present (redirecting contributor provenance and annotating reverse
  links for ``#1625``-style benchmark exclusion) while admitting all genuinely
  novel Class II ``(allele, peptide)`` measurements.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import tarfile
from collections import defaultdict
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
from .curation_yaml import load_curation_yaml
from .managed_assets import check_cache_path
from .peptide_modifications import parse_peptide_modifications
from .provenance import file_digest

REVISION = "external_binding_sources_v1"
NETMHCIIPAN43_BA_DATASET = "netmhciipan43_ba"
NETMHCIIPAN43_BA_PARTITION = "netmhciipan43_public_ba_training"
CONTRACT_PATH = Path(__file__).parent / "data" / "binding_sources.yaml"
_MIN_FREE_BYTES = 1024**3
_PLAIN_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_LOG50K_BASE = 50000.0

NETMHCIIPAN43_BA_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "source_url",
    "source_sha256",
    "pinned_source_verified",
    "source_line_number",
    "source_record_id",
    "reported_mhc_construct",
    "construct_resolution_status",
    "is_mutant_mhc",
    "netmhciipan_cv_fold",
    "netmhciipan_raw_log50k",
    "raw_qualifier",
    "qualifier_provenance",
    "measurement_origin_status",
    "censoring_evidence_status",
    "benchmark_partition",
    "netmhciipan43_overlap_status",
    "netmhciipan43_source_records",
    "iedb_overlap_basis",
    "iedb_overlap_status",
    "iedb_overlap_assay_iris",
    "iedb_overlap_reference_iris",
)

NETMHCIIPAN43_IEDB_OVERLAP_STATUSES: tuple[str, ...] = (
    "not_checked",
    "no_iedb_nm_overlap",
    "confirmed_iedb_exact_match",
    "confirmed_iedb_rounded_match",
    "confirmed_iedb_clamped_ceiling_match",
    "iedb_pmhc_replicated_or_averaged",
    "iedb_provenance_unresolved",
    "unresolved_construct_not_matched",
)

_MOLAR_FACTORS_TO_NM: dict[str, float] = {
    "nm": 1.0,
    "um": 1_000.0,
    "μm": 1_000.0,
    "µm": 1_000.0,
    "mm": 1_000_000.0,
    "pm": 1e-3,
    "m": 1e9,
}

_BA_DEDUP_STATUSES: frozenset[str] = frozenset(
    {
        "confirmed_iedb_exact_match",
        "confirmed_iedb_rounded_match",
        "confirmed_iedb_clamped_ceiling_match",
        "iedb_pmhc_replicated_or_averaged",
    }
)


def external_binding_sources_contract(path: Path = CONTRACT_PATH) -> dict[str, Any]:
    """Load and validate the YAML contract for external public binding archives."""
    doc = load_curation_yaml(path)
    if doc.get("schema_version") != 1 or doc.get("revision") != REVISION:
        raise ValueError("Unsupported external binding sources contract revision")
    sources = doc.get("sources")
    if not isinstance(sources, dict) or NETMHCIIPAN43_BA_DATASET not in sources:
        raise ValueError("External binding sources contract missing netmhciipan43_ba")
    return doc


def netmhciipan43_ba_source_contract(path: Path = CONTRACT_PATH) -> dict[str, Any]:
    """Return a validated copy of the NetMHCIIpan-4.3 BA source contract."""
    doc = external_binding_sources_contract(path)
    spec = dict(doc["sources"][NETMHCIIPAN43_BA_DATASET])
    if (
        spec.get("dataset") != NETMHCIIPAN43_BA_DATASET
        or spec.get("benchmark_partition") != NETMHCIIPAN43_BA_PARTITION
        or not isinstance(spec.get("sha256"), str)
        or len(spec["sha256"]) != 64
        or type(spec.get("size_bytes")) is not int
        or spec["size_bytes"] <= 0
    ):
        raise ValueError("Invalid netmhciipan43_ba source identity in binding_sources.yaml")
    if spec.get("bundled") is not False:
        raise ValueError("netmhciipan43_ba must never be marked bundled: true")
    members = spec.get("ba_members")
    if not isinstance(members, list) or len(members) != 5:
        raise ValueError("netmhciipan43_ba contract must list all 5 c000_ba..c004_ba members")
    line_sum = 0
    for member in members:
        if (
            not isinstance(member.get("sha256"), str)
            or len(member["sha256"]) != 64
            or type(member.get("size_bytes")) is not int
            or member["size_bytes"] <= 0
            or type(member.get("n_lines")) is not int
            or member["n_lines"] <= 0
            or not str(member.get("member", "")).endswith("_ba")
        ):
            raise ValueError(f"Invalid BA member contract entry: {member!r}")
        line_sum += member["n_lines"]
    expected = spec.get("expected_reconciliation", {})
    if line_sum != expected.get("n_observations"):
        raise ValueError("netmhciipan43_ba member line sum disagrees with n_observations")
    clamp_sum = (
        int(expected.get("n_floor_clamped_ge_50000nm", 0))
        + int(expected.get("n_ceiling_clamped_le_1nm", 0))
        + int(expected.get("n_interior_unreported_operator", 0))
    )
    if clamp_sum != expected.get("n_observations"):
        raise ValueError("netmhciipan43_ba clamp counts disagree with n_observations")
    locus_sum = sum(int(v) for v in expected.get("by_locus", {}).values())
    if locus_sum != expected.get("n_observations"):
        raise ValueError("netmhciipan43_ba locus counts disagree with n_observations")
    return spec


def fetch_netmhciipan43_ba_source(
    cache_directory: str | Path | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """Fetch ``NetMHCIIpan_train.tar.gz`` on demand via ``datacache`` with SHA-256 verification."""
    from .downloads import download_to_file, fetch

    if cache_directory is None:
        return fetch(NETMHCIIPAN43_BA_DATASET, force=force)

    spec = netmhciipan43_ba_source_contract()
    directory = Path(cache_directory)
    check_cache_path(directory, directory)
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < _MIN_FREE_BYTES:
        raise OSError("NetMHCIIpan-4.3 BA download requires at least 1 GiB free disk reserve")
    dest = directory / str(spec["filename"])
    check_cache_path(directory, dest)
    return download_to_file(
        str(spec["url"]),
        dest,
        label=NETMHCIIPAN43_BA_DATASET,
        force=force,
        verbose=verbose,
        expected_sha256=str(spec["sha256"]),
        expected_size=int(spec["size_bytes"]),
    )


def _backtransform_log50k(raw_y: str) -> tuple[float, str, str, str]:
    """Convert NetMHCIIpan ``1 - log50k(IC50_nM)`` to ``(ic50_nm, ineq, qual_prov, censor_ev)``."""
    y = float(raw_y)
    if not math.isfinite(y):
        raise ValueError(f"Non-finite log50k binding target: {raw_y!r}")
    if y <= 0.0:
        return (
            _LOG50K_BASE,
            ">=",
            "log50k_floor_clamped_ge_50000nm",
            "log50k_floor_clamped_ge_50000nm",
        )
    if y >= 1.0:
        return (
            1.0,
            "<=",
            "log50k_ceiling_clamped_le_1nm",
            "log50k_ceiling_clamped_le_1nm",
        )
    ic50_nm = round(_LOG50K_BASE ** (1.0 - y), 6)
    return (
        ic50_nm,
        "",
        "source_transform_omits_operator",
        "source_transform_omits_operator",
    )


def _is_parsed_mutant(parsed: object) -> bool:
    if parsed is None:
        return False
    if bool(getattr(parsed, "mutations", ())):
        return True
    alpha = getattr(parsed, "alpha", None)
    beta = getattr(parsed, "beta", None)
    return bool(getattr(alpha, "mutations", ())) or bool(getattr(beta, "mutations", ()))


def _resolve_ba_mhc(raw_mhc: str) -> tuple[dict[str, Any], str, str, bool]:
    """Resolve a NetMHCIIpan-4.3 BA allele string via ``mhcgnomes``."""
    parsed = mhcgnomes.parse(raw_mhc, raise_on_error=False)
    is_mut = _is_parsed_mutant(parsed)
    canonical = parsed.to_string() if parsed is not None else raw_mhc
    species_obj = getattr(parsed, "species", None)
    species = ""
    if species_obj is not None:
        species = str(
            getattr(species_obj, "latin_name", None) or getattr(species_obj, "name", None) or ""
        )
    mhc_annot = resolve_mhc_annotation(canonical, "II", species)
    mhc_fields: dict[str, Any] = mhc_annot.as_record_fields()
    if not mhc_fields["mhc_class"]:
        mhc_fields["mhc_class"] = "II"
    if not mhc_fields["mhc_species"] and species:
        mhc_fields["mhc_species"] = species
    mhc_res = str(mhc_fields["mhc_restriction"])
    res_status = (
        "resolved_canonical_mhc"
        if parsed is not None and classify_allele_resolution(mhc_res) != "unresolved"
        else "unresolved_construct"
    )
    return mhc_fields, str(mhc_fields["mhc_species"]), res_status, is_mut


class _ConstructMeta(NamedTuple):
    mhc_fields: dict[str, Any]
    mhc_species: str
    construct_resolution_status: str
    is_mutant_mhc: bool
    is_non_peptide_ligand: bool
    src_flags: dict[str, Any]
    res_ev: str
    mhc_allele_set: str
    mhc_allele_provenance: str
    mhc_allele_set_size: int


def scan_netmhciipan43_ba_binding(
    tar_path: str | Path,
    *,
    provenance=None,
    verify_pinned_digest: bool = True,
    classify_source: bool = True,
) -> pd.DataFrame:
    """Scan ``c000_ba``..``c004_ba`` from ``NetMHCIIpan_train.tar.gz`` into ``binding.parquet`` schema.

    Strictly ignores ``c00*_el`` MS eluted-ligand files.
    """
    path = Path(tar_path)
    if not path.is_file():
        raise FileNotFoundError(f"NetMHCIIpan-4.3 BA archive not found: {path}")

    spec = netmhciipan43_ba_source_contract()
    before = file_digest(path)
    pinned_verified = (
        before["size_bytes"] == spec["size_bytes"] and before["sha256"] == spec["sha256"]
    )
    if verify_pinned_digest and not pinned_verified:
        raise ValueError(
            f"Pinned NetMHCIIpan-4.3 BA digest mismatch for {path}: "
            f"got {before['sha256']} ({before['size_bytes']} bytes), "
            f"expected {spec['sha256']} ({spec['size_bytes']} bytes)"
        )

    if provenance is not None:
        provenance.register_source(
            NETMHCIIPAN43_BA_DATASET,
            path,
            description=f"{spec['reference_title']} ({spec['url']})",
        )

    source_url = str(spec["url"])
    reference_iri = str(spec["reference_iri"])
    reference_title = str(spec["reference_title"])
    reference_journal = str(spec["reference_journal"])
    reference_year = int(spec["reference_year"])
    pmid = int(spec["pmid"])
    assay_method = "purified MHC/mixed/affinity benchmark"
    response_measured = "molar binding affinity (mixed IC50/EC50/KD)"
    reported_units = "nM"
    assay_comments = (
        "NetMHCIIpan-4.3 public MHC Class II binding affinity training archive "
        "(c000_ba-c004_ba; back-transformed from 1 - log50k(IC50_nM); "
        "y<=0 clamped to >=50000 nM, y>=1 clamped to <=1 nM, interior operator unreported)."
    )
    assay_rec = assay_annotations(
        assay_method=assay_method,
        response_measured=response_measured,
        qualitative_measurement="",
    )

    expected_members = {m["member"]: m for m in spec["ba_members"]}
    construct_cache: dict[str, _ConstructMeta] = {}
    records: list[dict[str, Any]] = []
    logical_row = 0

    with tarfile.open(path, "r:gz") as tf:
        members_by_name = {m.name: m for m in tf.getmembers() if m.isfile()}
        # Match by exact member path or basename (for compact unit-test tarballs)
        resolved_members: list[tuple[int, str, tarfile.TarInfo, dict[str, Any] | None]] = []
        for entry in spec["ba_members"]:
            name = str(entry["member"])
            info = members_by_name.get(name)
            if info is not None:
                resolved_members.append((int(entry["fold"]), name, info, entry))
        if not resolved_members:
            # Allow synthetic test tarballs containing subset c00*_ba members when unpinned
            if verify_pinned_digest:
                raise ValueError(f"NetMHCIIpan-4.3 BA members missing from {path}")
            for name, info in sorted(members_by_name.items()):
                base = Path(name).name
                m_fold = re.match(r"^c00(\d+)_ba$", base)
                if m_fold:
                    resolved_members.append(
                        (int(m_fold.group(1)), name, info, expected_members.get(name))
                    )
        if not resolved_members:
            raise ValueError(f"No c00*_ba members found in {path}")

        for fold, member_name, info, expected_entry in resolved_members:
            extracted = tf.extractfile(info)
            if extracted is None:
                continue
            raw_bytes = extracted.read()
            if verify_pinned_digest and expected_entry is not None:
                member_sha = hashlib.sha256(raw_bytes).hexdigest()
                if (
                    len(raw_bytes) != expected_entry["size_bytes"]
                    or member_sha != expected_entry["sha256"]
                ):
                    raise ValueError(
                        f"Pinned member digest mismatch for {member_name}: "
                        f"got {member_sha} ({len(raw_bytes)} bytes)"
                    )

            member_base = Path(member_name).name
            for line_number, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 3:
                    raise ValueError(
                        f"Malformed NetMHCIIpan BA line at {member_name}:{line_number}: {stripped!r}"
                    )
                raw_seq, raw_y, raw_mhc = parts[0], parts[1], parts[2]
                ic50_nm, ineq, qual_prov, censor_ev = _backtransform_log50k(raw_y)
                logical_row += 1

                cmeta = construct_cache.get(raw_mhc)
                if cmeta is None:
                    mhc_fields, mhc_sp, c_status, is_mut = _resolve_ba_mhc(raw_mhc)
                    mhc_res = str(mhc_fields["mhc_restriction"])
                    mhc_cls = str(mhc_fields["mhc_class"])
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
                    cmeta = _ConstructMeta(
                        mhc_fields=mhc_fields,
                        mhc_species=mhc_sp,
                        construct_resolution_status=c_status,
                        is_mutant_mhc=is_mut,
                        is_non_peptide_ligand=non_pep,
                        src_flags=src_flags,
                        res_ev=res_ev,
                        mhc_allele_set=allele_set,
                        mhc_allele_provenance=set_prov,
                        mhc_allele_set_size=set_size,
                    )
                    construct_cache[raw_mhc] = cmeta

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
                    raise ValueError(f"Empty peptide at {member_name}:{line_number}")

                source_record_id = f"{NETMHCIIPAN43_BA_DATASET}:{member_base}:line:{line_number}"
                assay_iri = f"{source_url}#{member_base}:line={line_number}"

                prov_id = ""
                if provenance is not None:
                    raw_fields = {
                        "member": member_name,
                        "fold": fold,
                        "line_number": line_number,
                        "peptide": raw_seq,
                        "y_log50k": raw_y,
                        "mhc": raw_mhc,
                        "ic50_nm": ic50_nm,
                        "inequality": ineq,
                        "pmid": str(pmid),
                        "benchmark_partition": NETMHCIIPAN43_BA_PARTITION,
                        "source_url": source_url,
                        "source_sha256": before["sha256"],
                    }
                    rec_id = provenance.record(
                        NETMHCIIPAN43_BA_DATASET,
                        logical_row,
                        raw_fields,
                        [member_base, str(line_number), raw_seq, raw_y, raw_mhc],
                    )
                    prov_id = provenance.observe(rec_id)

                cmeta_mhc = cmeta.mhc_fields
                cmeta_flags = cmeta.src_flags
                records.append(
                    {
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
                        "reference_journal": reference_journal,
                        "reference_year": reference_year,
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
                        "assay_location_in_reference": member_base,
                        "assay_comments": assay_comments,
                        "qualitative_measurement": "",
                        "assay_method": assay_method,
                        "response_measured": response_measured,
                        "measurement_units": reported_units,
                        "measurement_inequality": ineq,
                        "quantitative_measurement": f"{ic50_nm:g}",
                        "quantitative_value": ic50_nm,
                        "n_subjects_tested": pd.NA,
                        "n_subjects_responded": pd.NA,
                        "response_frequency_pct": float("nan"),
                        "pdb_id": "",
                        "mhc_restriction_evidence_code": "",
                        **assay_rec,
                        "is_non_peptide_ligand": cmeta.is_non_peptide_ligand,
                        **cmeta_flags,
                        "restriction_evidence": cmeta.res_ev,
                        "mhc_allele_set": cmeta.mhc_allele_set,
                        "mhc_allele_provenance": cmeta.mhc_allele_provenance,
                        "mhc_allele_set_size": cmeta.mhc_allele_set_size,
                        "ms_confidence_tier": "unreported",
                        "ms_id_evidence": "unreported",
                        "ms_psm_count": pd.NA,
                        "ms_qvalue": float("nan"),
                        "ms_pep": float("nan"),
                        "ms_confidence_source": "",
                        "attributed_sample_label": "",
                        "provenance_id": prov_id,
                        "source": NETMHCIIPAN43_BA_DATASET,
                        "source_url": source_url,
                        "source_sha256": before["sha256"],
                        "pinned_source_verified": pinned_verified,
                        "source_line_number": line_number,
                        "source_record_id": source_record_id,
                        "reported_mhc_construct": raw_mhc,
                        "construct_resolution_status": cmeta.construct_resolution_status,
                        "is_mutant_mhc": cmeta.is_mutant_mhc,
                        "netmhciipan_cv_fold": fold,
                        "netmhciipan_raw_log50k": raw_y,
                        "raw_qualifier": "",
                        "qualifier_provenance": qual_prov,
                        "measurement_origin_status": "dtu_log50k_backtransformed",
                        "censoring_evidence_status": censor_ev,
                        "benchmark_partition": NETMHCIIPAN43_BA_PARTITION,
                        "netmhciipan43_overlap_status": "",
                        "netmhciipan43_source_records": source_record_id,
                        "iedb_overlap_basis": "",
                        "iedb_overlap_status": "not_checked",
                        "iedb_overlap_assay_iris": "",
                        "iedb_overlap_reference_iris": "",
                    }
                )

    df = pd.DataFrame(records)
    if not df.empty:
        for int_col in (
            "pmid",
            "epitope_start_pos",
            "epitope_end_pos",
            "n_subjects_tested",
            "n_subjects_responded",
            "ms_psm_count",
            "source_line_number",
            "netmhciipan_cv_fold",
        ):
            df[int_col] = df[int_col].astype("Int64")
    return df


class _PrimaryBindingCandidate(NamedTuple):
    position: int
    value_nm: float
    operator: str
    assay: str
    reference: str
    contributor: str


def _tokens(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    return df[col].astype("string").fillna("").str.strip()


def _canonical_identities(df: pd.DataFrame) -> list[str]:
    raw_col = "allele" if "allele" in df.columns else "mhc_restriction"
    raw_vals = _tokens(df, raw_col).tolist()
    cache: dict[str, str] = {}
    out: list[str] = []
    for raw in raw_vals:
        if raw in cache:
            out.append(cache[raw])
            continue
        ident = resolve_allele_identity(raw) if raw else ""
        cache[raw] = ident or raw
        out.append(cache[raw])
    return out


def _primary_class_ii_candidates(
    binding_df: pd.DataFrame | None,
) -> dict[tuple[str, str], list[_PrimaryBindingCandidate]]:
    if binding_df is None or binding_df.empty:
        return {}
    sources = _tokens(binding_df, "source").str.lower()
    mhc_classes = _tokens(binding_df, "mhc_class").str.upper()
    units = _tokens(binding_df, "measurement_units").str.lower()
    factors = units.map(_MOLAR_FACTORS_TO_NM)
    values = pd.to_numeric(
        binding_df.get("quantitative_value", pd.Series(np.nan, index=binding_df.index)),
        errors="coerce",
    )
    elig = (
        ~sources.eq(NETMHCIIPAN43_BA_DATASET)
        & mhc_classes.eq("II")
        & factors.notna()
        & values.notna()
        & (values > 0)
    )
    if not elig.any():
        return {}

    positions = np.flatnonzero(elig.to_numpy(dtype=bool))
    sub = binding_df.iloc[positions]
    identities = _canonical_identities(sub)
    peptides = _tokens(sub, "peptide").str.upper().tolist()
    vals_nm = (
        values.iloc[positions].to_numpy(dtype="float64")
        * factors.iloc[positions].to_numpy(dtype="float64")
    ).tolist()
    ops = _tokens(sub, "measurement_inequality").replace({"≤": "<=", "≥": ">="}).tolist()
    assays = _tokens(sub, "assay_iri").tolist()
    refs = _tokens(sub, "reference_iri").tolist()
    provs = _tokens(sub, "provenance_id").tolist()

    groups: dict[tuple[str, str], list[_PrimaryBindingCandidate]] = defaultdict(list)
    for pos, ident, pep, val_nm, op, assay, ref, prov in zip(
        positions.tolist(),
        identities,
        peptides,
        vals_nm,
        ops,
        assays,
        refs,
        provs,
        strict=True,
    ):
        if ident and pep and math.isfinite(val_nm) and val_nm > 0:
            groups[(ident, pep)].append(
                _PrimaryBindingCandidate(pos, float(val_nm), op, assay, ref, prov)
            )
    return dict(groups)


def reconcile_netmhciipan43_ba_with_binding(
    n43_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Reconcile NetMHCIIpan-4.3 BA rows against primary quantitative Class II binding records."""
    result = n43_df.copy()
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

    groups = _primary_class_ii_candidates(binding_df)
    identities = _canonical_identities(result)
    peptides = _tokens(result, "peptide").str.upper().tolist()
    statuses = _tokens(result, "construct_resolution_status").tolist()
    vals = pd.to_numeric(result["quantitative_value"], errors="coerce").to_numpy(dtype="float64")
    ops = _tokens(result, "measurement_inequality").tolist()
    rec_ids = _tokens(result, "source_record_id").tolist()

    decisions: list[tuple[str, str, str, str]] = []
    targets: list[list[str]] = []
    overlap: dict[int, set[tuple[str, str]]] = defaultdict(set)

    for ident, pep, cstatus, val_nm, op, rec_id in zip(
        identities, peptides, statuses, vals.tolist(), ops, rec_ids, strict=True
    ):
        if cstatus == "unresolved_construct" or not ident:
            decisions.append(("unresolved_construct_not_matched", "", "", ""))
            targets.append([])
            continue
        hits = groups.get((ident, pep), [])
        if not hits:
            decisions.append(("no_iedb_nm_overlap", "", "", ""))
            targets.append([])
            continue

        assay_iris = ";".join(sorted({h.assay for h in hits if h.assay}))
        ref_iris = ";".join(sorted({h.reference for h in hits if h.reference}))
        best_rel = min(abs(val_nm - h.value_nm) / max(val_nm, h.value_nm, 1e-12) for h in hits)
        if op == ">=" and any(h.operator in {">", ">="} or h.value_nm >= 10000.0 for h in hits):
            disp = "confirmed_iedb_clamped_ceiling_match"
            basis = "clamped_ge_50000nm_matches_primary_weak_or_right_bound"
        elif best_rel <= 0.01:
            disp = "confirmed_iedb_exact_match"
            basis = "value_within_1pct"
        elif best_rel <= 0.05:
            disp = "confirmed_iedb_rounded_match"
            basis = "value_within_5pct"
        else:
            disp = "iedb_pmhc_replicated_or_averaged"
            basis = "same_canonical_class_ii_pmhc_prefer_primary_record"

        decisions.append((disp, basis, assay_iris, ref_iris))
        targets.append(list(dict.fromkeys(h.contributor for h in hits if h.contributor)))
        for hit in hits:
            overlap[hit.position].add((rec_id, disp))

    for col, items in zip(columns, zip(*decisions, strict=True), strict=True):
        result[col] = pd.Series(items, index=result.index, dtype="string")
    result.attrs["_matched_prov_targets"] = targets
    result.attrs["_n43_overlap"] = dict(overlap)
    return result


def deduplicate_netmhciipan43_ba_against_binding(
    n43_df: pd.DataFrame,
    binding_df: pd.DataFrame | None,
    *,
    provenance=None,
    annotate_binding: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate NetMHCIIpan-4.3 BA against primary quantitative Class II records (#1708).

    Always prefers primary IEDB/CEDAR quantitative Class II rows when the same
    canonical ``(allele, peptide)`` pair already exists, redirecting contributor
    provenance and annotating reverse links onto ``binding_df`` for benchmark
    partition exclusion while retaining every genuinely novel Class II pair.
    """
    reconciled = reconcile_netmhciipan43_ba_with_binding(n43_df, binding_df)
    dup_mask = reconciled["iedb_overlap_status"].isin(_BA_DEDUP_STATUSES)

    matched_targets: list[list[str]] = reconciled.attrs.pop("_matched_prov_targets", [])
    overlap = reconciled.attrs.pop("_n43_overlap", {})

    if annotate_binding and binding_df is not None:
        recs = np.full(len(binding_df), "", dtype=object)
        ov_statuses = np.full(len(binding_df), "", dtype=object)
        for position, links in overlap.items():
            recs[position] = ";".join(sorted({rec for rec, _ in links if rec}))
            ov_statuses[position] = ";".join(sorted({why for _, why in links if why}))
        binding_df["netmhciipan43_source_records"] = pd.array(recs, dtype="string")
        binding_df["netmhciipan43_overlap_status"] = pd.array(ov_statuses, dtype="string")

    n_redirect_links = 0
    if dup_mask.any() and provenance is not None:
        prov_ids = _tokens(reconciled, "provenance_id").tolist()
        missing = np.zeros(len(reconciled), dtype=bool)
        redirected: set[tuple[str, str]] = set()
        for pos in np.flatnonzero(dup_mask.to_numpy(dtype=bool)):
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
        if missing.any():
            reconciled.loc[missing, "iedb_overlap_status"] = "iedb_provenance_unresolved"
            reconciled.loc[missing, "iedb_overlap_basis"] = "missing_contributor_link"
            dup_mask = dup_mask & ~missing

    retained = reconciled.loc[~dup_mask].reset_index(drop=True)
    status_counts = {
        status: int((reconciled["iedb_overlap_status"] == status).sum())
        for status in NETMHCIIPAN43_IEDB_OVERLAP_STATUSES
        if int((reconciled["iedb_overlap_status"] == status).sum()) > 0
    }
    summary = {
        "dataset": NETMHCIIPAN43_BA_DATASET,
        "benchmark_partition": NETMHCIIPAN43_BA_PARTITION,
        "n_input_rows": len(reconciled),
        "n_dropped_verified_duplicates": int(dup_mask.sum()),
        "n_retained_rows": len(retained),
        "n_redirect_links": n_redirect_links,
        "by_overlap_status": status_counts,
    }
    return retained, summary
