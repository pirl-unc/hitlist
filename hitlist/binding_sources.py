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
import io
import math
import re
import shutil
import tarfile
import zipfile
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
JAPPE_2020_DATASET = "jappe_2020_thermostability"
CONTRACT_PATH = Path(__file__).parent / "data" / "binding_sources.yaml"
NETMHCIIPAN43_EL_CROSSWALK_PATH = (
    Path(__file__).parent / "data" / "netmhciipan43_el_sample_crosswalk.yaml"
)
NETMHCIIPAN43_EL_RECONCILIATION_STATUSES: tuple[str, ...] = (
    "confirmed_primary_measurement",
    "peptide_only_exact_candidate",
    "il_collapsed_candidate",
    "documented_exclusion",
    "ambiguous_sample_token",
    "unresolved_source_gap",
)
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
    # Mixed benchmark compilation (cellular + purified IEDB assays; no per-row method,
    # preparation, mechanism, or detector is reported — matches Kim 2014 contract, #1814).
    assay_method = ""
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


def jappe_2020_contract(path: Path | None = None) -> dict[str, Any]:
    """Return the verified Jappe et al. 2020 thermostability contract (#1709)."""
    contract = external_binding_sources_contract(CONTRACT_PATH if path is None else path)
    sources = contract.get("sources")
    if not isinstance(sources, dict) or JAPPE_2020_DATASET not in sources:
        raise ValueError(f"binding_sources.yaml missing {JAPPE_2020_DATASET!r} section")
    return dict(sources[JAPPE_2020_DATASET])


def _read_member_bytes(archive_or_dir: Path, member_name: str) -> bytes:
    if archive_or_dir.is_dir():
        target = archive_or_dir / member_name
        if not target.exists():
            raise FileNotFoundError(f"Missing expected member {member_name!r} in {archive_or_dir}")
        return target.read_bytes()
    with zipfile.ZipFile(archive_or_dir, "r") as zf:
        for info in zf.infolist():
            if Path(info.filename).name == member_name:
                return zf.read(info.filename)
    raise FileNotFoundError(f"Missing expected member {member_name!r} in {archive_or_dir}")


def _build_binding_row(
    *,
    source: str,
    evidence_row_id: str,
    source_record_id: str,
    peptide: str,
    mhc_restriction: str,
    mhc_class_hint: str,
    mhc_species_hint: str,
    response_measured: str,
    quantitative_value: float,
    measurement_units: str,
    measurement_inequality: str,
    assay_method: str,
    assay_comments: str,
    assay_location: str,
    pmid: int,
    reference_iri: str,
    reference_title: str,
    reference_journal: str,
    reference_year: int,
    source_url: str,
    source_sha256: str,
    pinned_verified: bool,
    source_line_number: int,
    is_mutant_mhc: bool = False,
    reported_mhc_construct: str | None = None,
) -> dict[str, Any]:
    annot = resolve_mhc_annotation(mhc_restriction, mhc_class_hint, mhc_species_hint)
    annot_fields = annot.as_record_fields()
    mhc_res = str(annot_fields["mhc_restriction"])
    mhc_cls = str(annot_fields["mhc_class"] or mhc_class_hint)
    mhc_sp = str(annot_fields["mhc_species"] or mhc_species_hint)
    allele_res = classify_allele_resolution(mhc_res)
    allele_set, allele_prov, allele_set_size = expand_allele_set(
        mhc_res,
        "",
        int(pmid),
        mhc_cls,
        frozenset(),
        species_context=mhc_sp,
    )
    _, pep_mods, is_mod, _ = parse_peptide_modifications(peptide)
    assay_fields = assay_annotations(
        assay_method=assay_method,
        response_measured=response_measured,
        qualitative_measurement="Positive",
    )
    ms_cls = classify_ms_row(
        "",
        "",
        "",
        "",
        "",
        int(pmid),
        mhc_restriction=mhc_res,
        mhc_species_context=mhc_sp,
        submission_id="",
        assay_comments=assay_comments,
    )
    res_ev = restriction_evidence_for_row(
        mhc_res,
        pmid=int(pmid),
        submission_id="",
        is_binding_assay=True,
        is_monoallelic=False,
        process_type="",
        disease="",
        culture_condition="",
        source_tissue="",
        cell_name="",
        assay_comments=assay_comments,
        assay_method=assay_method,
        response_measured=response_measured,
        qualitative_measurement="Positive",
    )
    val_str = f"{quantitative_value:g}"
    rep_construct = (
        str(reported_mhc_construct).strip()
        if reported_mhc_construct is not None and str(reported_mhc_construct).strip()
        else mhc_restriction
    )
    row: dict[str, Any] = {
        "evidence_row_id": evidence_row_id,
        "source": source,
        "peptide": peptide,
        "raw_peptide": peptide,
        "peptide_modifications": pep_mods,
        "is_modified_peptide": bool(is_mod),
        "is_non_peptide_ligand": bool(is_non_peptide_ligand(peptide)),
        "mhc_restriction": mhc_res,
        "reported_mhc_construct": rep_construct,
        "construct_resolution_status": (
            "resolved_mutant_mhc" if is_mutant_mhc else "resolved_canonical_mhc"
        ),
        "is_mutant_mhc": bool(is_mutant_mhc),
        "mhc_class": mhc_cls,
        "mhc_class_reported": mhc_class_hint,
        "mhc_class_source": annot_fields["mhc_class_source"],
        "mhc_class_corrected": annot_fields["mhc_class_corrected"],
        "mhc_species": mhc_sp,
        "mhc_species_source": annot_fields["mhc_species_source"],
        "mhc_species_context_disagrees": annot_fields["mhc_species_context_disagrees"],
        "allele_resolution": allele_res,
        "mhc_allele_set": allele_set,
        "mhc_allele_provenance": allele_prov,
        "mhc_allele_set_size": allele_set_size,
        "mhc_restriction_evidence_code": res_ev,
        "response_measured": response_measured,
        "assay_method": assay_method,
        "assay_comments": assay_comments,
        "assay_location_in_reference": assay_location,
        "qualitative_measurement": "Positive",
        "quantitative_measurement": val_str,
        "quantitative_value": float(quantitative_value),
        "measurement_units": measurement_units,
        "measurement_inequality": measurement_inequality,
        "pmid": int(pmid),
        "reference_iri": reference_iri,
        "reference_title": reference_title,
        "reference_journal": reference_journal,
        "reference_year": int(reference_year),
        "assay_iri": (
            f"{source_url}#{source_record_id}"
            if (source_url and source_record_id)
            else source_record_id
        ),
        "source_url": source_url,
        "source_sha256": source_sha256,
        "pinned_source_verified": bool(pinned_verified),
        "source_line_number": int(source_line_number),
        "source_record_id": source_record_id,
        "censoring_evidence_status": "explicit_source_operator",
        **assay_fields,
        **ms_cls,
    }
    return row


def scan_jappe_2020_thermostability(
    archive_path: str | Path,
    *,
    provenance=None,
    verify_pinned_digest: bool = True,
    classify_source: bool = False,
) -> pd.DataFrame:
    """Scan Jappe et al. 2020 CC-BY 4.0 thermostability & paired t1/2 Excel tables (#1709).

    Accepts either the downloaded Europe PMC supplementary zip archive or an
    extracted directory containing the four pinned Excel members
    (``MOESM6_ESM.xlsx``, ``MOESM7_ESM.xlsx``, ``MOESM8_ESM.xlsx``,
    ``MOESM11_ESM.xlsx``). Verifies every member's SHA-256 and byte size
    independently of zip container timestamps.
    """
    src_path = Path(archive_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Jappe 2020 thermostability archive not found: {src_path}")
    cfg = jappe_2020_contract()
    outliers_c0401 = set(cfg.get("competing_allele_outlier_peptides_c0401") or ())
    pmid = int(cfg["pmid"])
    ref_iri = str(cfg["reference_iri"])
    ref_title = str(cfg["reference_title"])
    ref_journal = str(cfg["reference_journal"])
    ref_year = int(cfg["reference_year"])
    source_url = str(cfg["url"])

    if provenance is not None and src_path.is_file():
        provenance.register_source(
            JAPPE_2020_DATASET,
            src_path,
            description=f"{ref_title} ({source_url})",
        )

    records: list[dict[str, Any]] = []
    for spec in cfg["excel_members"]:
        member_name = str(spec["member"])
        raw_bytes = _read_member_bytes(src_path, member_name)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        actual_size = len(raw_bytes)
        expected_sha = str(spec["sha256"])
        expected_size = int(spec["size_bytes"])
        member_verified = (actual_sha == expected_sha) and (actual_size == expected_size)
        if verify_pinned_digest and not member_verified:
            raise ValueError(
                f"Jappe 2020 member {member_name!r} digest mismatch: "
                f"got size={actual_size} sha256={actual_sha}, "
                f"expected size={expected_size} sha256={expected_sha}"
            )

        header_row = int(spec.get("header_row", 0))
        df_xl = pd.read_excel(
            io.BytesIO(raw_bytes), sheet_name=str(spec["sheet"]), header=header_row
        )
        allele = str(spec["allele"])
        kind = str(spec["kind"])
        unit = str(spec["unit"])
        pep_col = str(spec["peptide_col"])
        locator = str(spec["locator"])
        response_measured = (
            "50% dissociation temperature" if kind == "thermal_stability" else "half life"
        )
        assay_method = (
            str(cfg["assay_method_tm"])
            if kind == "thermal_stability"
            else str(cfg["assay_method_t12"])
        )

        value_specs: list[tuple[str, str]]
        if "value_cols" in spec:
            value_specs = [(str(v["col"]), str(v["background"])) for v in spec["value_cols"]]
        else:
            value_specs = [(str(spec["value_col"]), "")]

        member_count = 0
        pep_values = df_xl[pep_col].tolist() if pep_col in df_xl.columns else []
        col_lists = {
            vcol: (df_xl[vcol].tolist() if vcol in df_xl.columns else [None] * len(pep_values))
            for vcol, _ in value_specs
        }
        for row_idx, pep_raw in enumerate(pep_values):
            if pd.isna(pep_raw):
                continue
            peptide = str(pep_raw).strip().upper()
            if not peptide or not _PLAIN_AA_RE.match(peptide):
                continue
            line_no = row_idx + header_row + 2
            for vcol, bg_label in value_specs:
                val_raw = col_lists[vcol][row_idx]
                if val_raw is None or pd.isna(val_raw):
                    continue
                try:
                    val_num = float(val_raw)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(val_num) or val_num <= 0.0:
                    continue
                member_count += 1
                bg_slug = re.sub(r"[^A-Za-z0-9]+", "_", bg_label).strip("_").lower()
                rec_id = (
                    f"jappe2020:{spec['sheet']}:{bg_slug}:{line_no}"
                    if bg_slug
                    else f"jappe2020:{spec['sheet']}:{line_no}"
                )
                if kind == "thermal_stability":
                    comment = (
                        "Thermostability profiling (thermal IP/DIA-MS) in C1R lysates "
                        "incubated for 10 min across 37-73 C (W6/32 IP, R^2 > 0.85)."
                    )
                    if bg_label:
                        comment += f" Cell-line background: {bg_label}."
                    if allele == "HLA-C*04:01" and peptide in outliers_c0401:
                        comment += (
                            " Supplementary Table 1 notes high predicted affinity to a "
                            "competing endogenous/transfected C1R allele."
                        )
                else:
                    comment = (
                        "Time-course kinetic stability decay in C1R-A*02:01 lysates at 37 C "
                        "(0-5 hrs, W6/32 IP, DIA-MS, single-phase exponential decay R^2 > 0.85); "
                        "half-life t1/2 reported in hours."
                    )
                rec = _build_binding_row(
                    source=JAPPE_2020_DATASET,
                    evidence_row_id=rec_id,
                    source_record_id=rec_id,
                    peptide=peptide,
                    mhc_restriction=allele,
                    mhc_class_hint="I",
                    mhc_species_hint="Homo sapiens",
                    response_measured=response_measured,
                    quantitative_value=float(val_num),
                    measurement_units=unit,
                    measurement_inequality="=",
                    assay_method=assay_method,
                    assay_comments=comment,
                    assay_location=locator,
                    pmid=pmid,
                    reference_iri=ref_iri,
                    reference_title=ref_title,
                    reference_journal=ref_journal,
                    reference_year=ref_year,
                    source_url=source_url,
                    source_sha256=actual_sha,
                    pinned_verified=member_verified,
                    source_line_number=line_no,
                )
                records.append(rec)
        if verify_pinned_digest and member_count != int(spec["expected_rows"]):
            raise ValueError(
                f"Jappe 2020 member {member_name!r} row count mismatch: "
                f"got {member_count}, expected {spec['expected_rows']}"
            )

    df_out = pd.DataFrame(records)
    if df_out.empty:
        return df_out
    df_out["pmid"] = df_out["pmid"].astype("Int64")
    df_out["reference_year"] = df_out["reference_year"].astype("Int64")
    df_out["source_line_number"] = df_out["source_line_number"].astype("Int64")
    if provenance is not None:
        prov_ids: list[str] = []
        for logical_idx, rec in enumerate(records, start=1):
            rec_key = str(rec["source_record_id"])
            contrib_id = provenance.record(
                JAPPE_2020_DATASET,
                logical_idx,
                {
                    "source_record_id": rec_key,
                    "peptide": rec["peptide"],
                    "mhc_restriction": rec["mhc_restriction"],
                    "response_measured": rec["response_measured"],
                    "quantitative_value": rec["quantitative_value"],
                    "measurement_units": rec["measurement_units"],
                    "source_sha256": rec["source_sha256"],
                },
                [rec_key, str(rec["peptide"]), str(rec["mhc_restriction"])],
            )
            prov_ids.append(provenance.observe(contrib_id))
        df_out["provenance_id"] = pd.Series(prov_ids, dtype="string")
        df_out["provenance_status"] = pd.Series(
            "verified_source_row", index=df_out.index, dtype="string"
        )
    if classify_source:
        df_out["measurement_origin_status"] = pd.Series(
            "published_primary_supplementary_table", index=df_out.index, dtype="string"
        )
    return df_out


def _clean_nonempty_token(value: object) -> str:
    """Return stripped non-missing string token, mapping None/NaN/'nan' to ''."""
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if s.casefold() in {"", "nan", "none", "<na>"}:
        return ""
    return s


def _convert_time_to_minutes(val: float, raw_unit: str) -> float:
    u = raw_unit.strip().casefold()
    if u in {"h", "hr", "hrs", "hour", "hours"}:
        return val * 60.0
    if u in {"s", "sec", "secs", "second", "seconds"}:
        return val / 60.0
    return val


def expand_stability_comparator_arms(
    binding_df: pd.DataFrame,
    *,
    contract_path: Path | None = None,
) -> pd.DataFrame:
    """Idempotently expand verified paired comparator arms from IEDB comments (#1242, #1709, #1783).

    For declarative contracts under ``stability_comparator_arms`` in
    ``hitlist/data/binding_sources.yaml`` (such as PMID 22966084 / PMC3466378
    Table II 87 paired ``+1.0 uM HLA-DM`` half-lives, PMID 25413013 ``+HLA-DM``
    pairs, and PMID 15766274 / 16464085 paired pH 5.5 vs 7.3 arms), emits one
    explicit comparator stability record per verified primary row while leaving
    the primary row unmodified and skipping any arm already present in
    ``binding_df``.
    """
    if binding_df.empty:
        return binding_df
    contract = external_binding_sources_contract(
        CONTRACT_PATH if contract_path is None else contract_path
    )
    arms_cfg = contract.get("stability_comparator_arms")
    if not isinstance(arms_cfg, dict) or not arms_cfg:
        return binding_df
    if "assay_comments" not in binding_df.columns:
        return binding_df

    existing_ids: set[str] = set()
    if "evidence_row_id" in binding_df.columns:
        existing_ids.update(
            tok
            for tok in (_clean_nonempty_token(v) for v in binding_df["evidence_row_id"].tolist())
            if tok
        )
    if "assay_iri" in binding_df.columns:
        existing_ids.update(
            tok
            for tok in (_clean_nonempty_token(v) for v in binding_df["assay_iri"].tolist())
            if tok
        )

    pmid_num = (
        pd.to_numeric(binding_df["pmid"], errors="coerce")
        if "pmid" in binding_df.columns
        else pd.Series(math.nan, index=binding_df.index, dtype="float64")
    )
    refs = (
        binding_df["reference_iri"].astype("string").fillna("").str.strip()
        if "reference_iri" in binding_df.columns
        else pd.Series("", index=binding_df.index, dtype="string")
    )
    resps = (
        binding_df["response_measured"].astype("string").fillna("").str.casefold()
        if "response_measured" in binding_df.columns
        else pd.Series("", index=binding_df.index, dtype="string")
    )
    locs = (
        binding_df["assay_location_in_reference"].astype("string").fillna("").str.strip()
        if "assay_location_in_reference" in binding_df.columns
        else pd.Series("", index=binding_df.index, dtype="string")
    )
    srcs = (
        binding_df["source"].astype("string").fillna("").str.strip().str.casefold()
        if "source" in binding_df.columns
        else pd.Series("iedb", index=binding_df.index, dtype="string")
    )
    comments = binding_df["assay_comments"].astype("string").fillna("")

    new_rows: list[dict[str, Any]] = []
    for arm_name, spec in arms_cfg.items():
        target_pmid = int(spec["pmid"])
        target_ref = str(spec.get("reference_iri") or "").strip()
        exp_resp = str(spec.get("expected_response_measured") or "half life").strip().casefold()
        exp_locs = {str(x).strip() for x in (spec.get("expected_intrinsic_locations") or ())}
        pat = re.compile(str(spec["comment_pattern"]), re.IGNORECASE)
        arm_suffix = str(spec.get("arm_suffix") or "hla_dm_arm").strip()
        catalyst_ctx = str(spec.get("emitted_catalyst_context") or "hla_dm").strip()
        conc_um = (
            float(spec["emitted_catalyst_conc_um"])
            if spec.get("emitted_catalyst_conc_um") is not None
            else None
        )
        ph = float(spec["emitted_assay_ph"]) if spec.get("emitted_assay_ph") is not None else None
        temp_c = (
            float(spec["emitted_assay_temperature_c"])
            if spec.get("emitted_assay_temperature_c") is not None
            else None
        )
        salt_mm = (
            float(spec["emitted_salt_mm"]) if spec.get("emitted_salt_mm") is not None else None
        )
        locator = str(spec["source_locator"])
        unit = str(spec.get("expected_measurement_unit") or "min")

        mask = (
            (pmid_num.eq(float(target_pmid)) | (target_ref != "" and refs.eq(target_ref)))
            & resps.eq(exp_resp)
            & srcs.ne("iedb_comparator_arm")
        )
        if exp_locs and "assay_location_in_reference" in binding_df.columns:
            mask = mask & (locs.isin(exp_locs) | locs.eq(""))
        if not mask.any():
            continue

        for pos in np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False)):
            src_row = binding_df.iloc[pos]
            comment_text = str(comments.iloc[pos])
            match = pat.search(comment_text)
            if match is None:
                continue
            gd = match.groupdict()
            raw_val_tok = gd.get("value") or gd.get("value2")
            if not raw_val_tok:
                continue
            dm_val = float(raw_val_tok)
            if not math.isfinite(dm_val) or dm_val <= 0.0:
                continue
            raw_unit_tok = gd.get("unit") or gd.get("unit2") or unit
            if unit == "min":
                dm_val = _convert_time_to_minutes(dm_val, raw_unit_tok)
            raw_ineq = str(gd.get("ineq") or "=").strip()
            emitted_ineq = (
                ">" if raw_ineq in {">", ">>"} else ("<" if raw_ineq in {"<", "<<"} else raw_ineq)
            )

            orig_id = (
                _clean_nonempty_token(src_row.get("evidence_row_id"))
                or _clean_nonempty_token(src_row.get("assay_iri"))
                or _clean_nonempty_token(src_row.get("provenance_id"))
                or f"{arm_name}:{pos}"
            )
            orig_iri = _clean_nonempty_token(src_row.get("assay_iri"))
            arm_row_id = f"{orig_id}:{arm_suffix}"
            arm_iri = f"{orig_iri}#{arm_suffix}" if orig_iri else ""
            if arm_row_id in existing_ids or (arm_iri and arm_iri in existing_ids):
                continue
            existing_ids.add(arm_row_id)
            if arm_iri:
                existing_ids.add(arm_iri)

            row_dict: dict[str, Any] = {str(k): v for k, v in src_row.to_dict().items()}
            orig_val_str = _clean_nonempty_token(
                src_row.get("quantitative_measurement")
            ) or _clean_nonempty_token(src_row.get("quantitative_value"))
            row_dict["evidence_row_id"] = arm_row_id
            row_dict["source"] = "iedb_comparator_arm"
            if "assay_iri" in row_dict:
                row_dict["assay_iri"] = arm_iri
            if "quantitative_measurement" in row_dict:
                row_dict["quantitative_measurement"] = f"{dm_val:g}"
            if "quantitative_value" in row_dict:
                row_dict["quantitative_value"] = dm_val
            if "measurement_units" in row_dict:
                row_dict["measurement_units"] = unit
            if "measurement_inequality" in row_dict:
                row_dict["measurement_inequality"] = emitted_ineq
            if "assay_location_in_reference" in row_dict:
                row_dict["assay_location_in_reference"] = locator

            cond_parts: list[str] = []
            if catalyst_ctx == "hla_dm":
                if conc_um is not None:
                    cond_parts.append(f"in the presence of {conc_um:g} uM HLA-DM")
                else:
                    cond_parts.append("in the presence of HLA-DM")
            elif catalyst_ctx == "none":
                cond_parts.append("without HLA-DM")
            if ph is not None:
                cond_parts.append(f"at pH {ph:g}")
            if temp_c is not None:
                cond_parts.append(f"{temp_c:g} °C")
            if salt_mm is not None:
                cond_parts.append(f"{salt_mm:g} mM NaCl")
            cond_clause = ", ".join(cond_parts)
            if catalyst_ctx == "hla_dm":
                conc_prefix = f"{conc_um:g} uM " if conc_um is not None else ""
                row_dict["assay_comments"] = (
                    f"Paired {conc_prefix}HLA-DM catalyzed dissociation half-life (t1/2DM) "
                    f"measured {cond_clause} ({locator}); paired intrinsic t1/2in = "
                    f"{orig_val_str} {unit}."
                )
            else:
                row_dict["assay_comments"] = (
                    f"Paired comparator-condition dissociation half-life measured "
                    f"{cond_clause} ({locator}); paired primary t1/2 = {orig_val_str} {unit}."
                )
            orig_prov = _clean_nonempty_token(row_dict.get("provenance_id"))
            if orig_prov:
                row_dict["provenance_id"] = f"{orig_prov}:{arm_suffix}"
            new_rows.append(row_dict)

    if not new_rows:
        return binding_df
    extra_df = pd.DataFrame(new_rows)
    for col in binding_df.columns:
        if col not in extra_df.columns:
            extra_df[col] = pd.NA
    extra_df = extra_df[binding_df.columns]
    for col in binding_df.columns:
        if isinstance(binding_df[col].dtype, pd.CategoricalDtype):
            # Widen categorical cleanly via string concat
            binding_df = binding_df.copy()
            break
    out_parts = []
    for part in (binding_df, extra_df):
        p = part.copy()
        for col in p.columns:
            if isinstance(p[col].dtype, pd.CategoricalDtype):
                p[col] = p[col].astype("string")
        out_parts.append(p)
    return pd.concat(out_parts, ignore_index=True)


def load_pmc_open_stability_tables(
    *,
    contract_path: Path | None = None,
    provenance=None,
) -> pd.DataFrame:
    """Load CC-BY 4.0 PMC open-access stability tables declared in binding_sources.yaml (#1709, #1783)."""
    contract = external_binding_sources_contract(
        CONTRACT_PATH if contract_path is None else contract_path
    )
    tables_cfg = contract.get("pmc_open_stability_tables")
    if not isinstance(tables_cfg, dict) or not tables_cfg:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for table_key, spec in tables_cfg.items():
        if str(spec.get("license_status") or "") != "cc_by_4_0":
            raise ValueError(
                f"Bundled pmc_open_stability_tables entry {table_key!r} must be cc_by_4_0"
            )
        pmid = int(spec["pmid"])
        pmcid = str(spec["pmcid"])
        ref_iri = str(spec["reference_iri"])
        ref_title = str(spec["reference_title"])
        ref_journal = str(spec["reference_journal"])
        ref_year = int(spec["reference_year"])
        locator = str(spec["source_locator"])
        mhc_cls = str(spec["mhc_class"])
        mhc_sp = str(spec["mhc_species"])
        default_allele = str(spec.get("mhc_restriction") or "")
        default_resp = str(spec["response_measured"])
        default_unit = str(spec["measurement_units"])
        default_method = str(spec["assay_method"])
        default_comment = str(spec.get("assay_comments") or "")

        def _format_comment(
            raw_comment: str,
            *,
            ph_val: float | int | None,
            temp_val: float | int | None,
            salt_val: float | int | None,
            cat_val: object,
            cat_conc: float | int | None,
            loc_str: str,
        ) -> str:
            if raw_comment:
                return raw_comment
            parts = [f"Open-access CC-BY 4.0 table ({loc_str})"]
            if ph_val is not None:
                parts.append(f"pH {ph_val}")
            if temp_val is not None:
                parts.append(f"{temp_val} °C")
            if salt_val is not None:
                parts.append(f"{float(salt_val):g} mM NaCl")
            if cat_val == "none":
                parts.append("without HLA-DM")
            elif cat_val == "hla_dm":
                if cat_conc is not None:
                    parts.append(f"in the presence of {float(cat_conc):g} uM HLA-DM")
                else:
                    parts.append("in the presence of HLA-DM")
            return "; ".join(parts) + "."

        for idx, row_spec in enumerate(spec.get("rows") or (), start=1):
            rec_id = str(row_spec["source_record_id"])
            allele = str(row_spec.get("mhc_restriction") or default_allele)
            is_mut = bool(row_spec.get("is_mutant_mhc", spec.get("is_mutant_mhc", False)))
            rep_construct = (
                row_spec.get("reported_mhc_construct")
                or spec.get("reported_mhc_construct")
                or allele
            )
            resp = str(row_spec.get("response_measured") or default_resp)
            unit = str(row_spec.get("measurement_units") or default_unit)
            method = str(row_spec.get("assay_method") or default_method)
            row_comment = _format_comment(
                str(row_spec.get("assay_comments") or default_comment),
                ph_val=row_spec.get("assay_ph", spec.get("assay_ph")),
                temp_val=row_spec.get("assay_temperature_c", spec.get("assay_temperature_c")),
                salt_val=row_spec.get("salt_mm", spec.get("salt_mm")),
                cat_val=row_spec.get("catalyst_context", spec.get("catalyst_context")),
                cat_conc=row_spec.get("catalyst_conc_um", spec.get("catalyst_conc_um")),
                loc_str=locator,
            )
            rec = _build_binding_row(
                source="pmc_open_stability",
                evidence_row_id=rec_id,
                source_record_id=rec_id,
                peptide=str(row_spec["peptide"]).strip().upper(),
                mhc_restriction=allele,
                mhc_class_hint=mhc_cls,
                mhc_species_hint=mhc_sp,
                response_measured=resp,
                quantitative_value=float(row_spec["quantitative_value"]),
                measurement_units=unit,
                measurement_inequality=str(row_spec.get("measurement_inequality") or "="),
                assay_method=method,
                assay_comments=row_comment,
                assay_location=locator,
                pmid=pmid,
                reference_iri=ref_iri,
                reference_title=ref_title,
                reference_journal=ref_journal,
                reference_year=ref_year,
                source_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                source_sha256="",
                pinned_verified=True,
                source_line_number=idx,
                is_mutant_mhc=is_mut,
                reported_mhc_construct=str(rep_construct),
            )
            records.append(rec)

    df_out = pd.DataFrame(records)
    if df_out.empty:
        return df_out
    df_out["pmid"] = df_out["pmid"].astype("Int64")
    df_out["reference_year"] = df_out["reference_year"].astype("Int64")
    df_out["source_line_number"] = df_out["source_line_number"].astype("Int64")
    if provenance is not None:
        source_yaml = CONTRACT_PATH if contract_path is None else contract_path
        provenance.register_source(
            "pmc_open_stability",
            source_yaml,
            description="CC-BY 4.0 PMC open-access stability tables (binding_sources.yaml)",
        )
        prov_ids = []
        for logical_idx, rec in enumerate(records, start=1):
            rec_key = str(rec["source_record_id"])
            contrib_id = provenance.record(
                "pmc_open_stability",
                logical_idx,
                {
                    "source_record_id": rec_key,
                    "peptide": rec["peptide"],
                    "mhc_restriction": rec["mhc_restriction"],
                    "response_measured": rec["response_measured"],
                    "quantitative_value": rec["quantitative_value"],
                    "measurement_units": rec["measurement_units"],
                },
                [rec_key, str(rec["peptide"]), str(rec["mhc_restriction"])],
            )
            prov_ids.append(provenance.observe(contrib_id))
        df_out["provenance_id"] = pd.Series(prov_ids, dtype="string")
        df_out["provenance_status"] = pd.Series(
            "verified_source_row", index=df_out.index, dtype="string"
        )
    return df_out


# ── NetMHCIIpan-4.3 BA Archive Index (#1816) & EL Reconciliation (#1815) ────


def scan_netmhciipan43_ba_archive_index(
    tar_path: str | Path,
    *,
    verify_pinned_digest: bool = True,
) -> dict[str, Any]:
    """Enumerate every ``c00*_ba`` source ID and unique ``(peptide, mhc)`` pair (#1816).

    Lightweight audit helper used by Hitlist v2 release disposition accounting without
    exposing protected records or altering ``scan_netmhciipan43_ba_binding()``.
    """
    path = Path(tar_path)
    if not path.is_file():
        raise FileNotFoundError(f"NetMHCIIpan-4.3 BA archive not found: {path}")

    spec = netmhciipan43_ba_source_contract()
    digest = file_digest(path)
    pinned_verified = (
        digest["size_bytes"] == spec["size_bytes"] and digest["sha256"] == spec["sha256"]
    )
    if verify_pinned_digest and not pinned_verified:
        raise ValueError(
            f"Pinned NetMHCIIpan-4.3 BA digest mismatch for {path}: "
            f"got {digest['sha256']} ({digest['size_bytes']} bytes), "
            f"expected {spec['sha256']} ({spec['size_bytes']} bytes)"
        )

    expected_members = {m["member"]: m for m in spec["ba_members"]}
    source_records: dict[str, tuple[int, tuple[str, str]]] = {}
    unique_pairs: set[tuple[str, str]] = set()
    by_fold: dict[int, int] = defaultdict(int)

    with tarfile.open(path, "r:gz") as tf:
        members_by_name = {m.name: m for m in tf.getmembers() if m.isfile()}
        resolved_members: list[tuple[int, str, tarfile.TarInfo, dict[str, Any] | None]] = []
        for entry in spec["ba_members"]:
            name = str(entry["member"])
            info = members_by_name.get(name)
            if info is not None:
                resolved_members.append((int(entry["fold"]), name, info, entry))
        if not resolved_members:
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
                raw_seq, raw_mhc = parts[0].strip().upper(), parts[2].strip()
                rid = f"{NETMHCIIPAN43_BA_DATASET}:{member_base}:line:{line_number}"
                pair = (raw_seq, raw_mhc)
                source_records[rid] = (fold, pair)
                unique_pairs.add(pair)
                by_fold[fold] += 1

    return {
        "archive_sha256": digest["sha256"],
        "archive_size_bytes": digest["size_bytes"],
        "pinned_source_verified": pinned_verified,
        "n_input_source_records": len(source_records),
        "n_unique_input_pairs": len(unique_pairs),
        "by_fold_count": {str(k): int(v) for k, v in sorted(by_fold.items())},
        "source_records": source_records,
    }


def load_netmhciipan43_el_crosswalk(
    path: Path = NETMHCIIPAN43_EL_CROSSWALK_PATH,
) -> dict[str, Any]:
    """Load the reviewed sample-token crosswalk for NetMHCIIpan-4.3 EL folds (#1815)."""
    doc = load_curation_yaml(path)
    if doc.get("schema_version") != 1 or not isinstance(doc.get("study_prefixes"), dict):
        raise ValueError(f"Invalid NetMHCIIpan-4.3 EL crosswalk YAML: {path}")
    return doc


def resolve_netmhciipan43_el_token(
    sample_token: str,
    crosswalk: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map an EL sample token to its curated study prefix, PMIDs, and status (#1815)."""
    cw = load_netmhciipan43_el_crosswalk() if crosswalk is None else crosswalk
    tok = str(sample_token).strip()
    overrides = cw.get("token_overrides") or {}
    prefixes = cw.get("study_prefixes") or {}
    prefix = tok.split("_", 1)[0] if "_" in tok else tok
    base = dict(prefixes[prefix]) if prefix in prefixes else None
    override = dict(overrides[tok]) if tok in overrides else None

    if override is not None:
        merged = dict(base or {})
        merged.update(override)
        merged["sample_token"] = tok
        merged["study_prefix"] = str(merged.get("study_prefix") or prefix)
        merged["mapped"] = True
        return merged
    if base is not None:
        base["sample_token"] = tok
        base["study_prefix"] = prefix
        base["mapped"] = True
        return base
    return {
        "sample_token": tok,
        "study_prefix": prefix,
        "study_label": "",
        "primary_pmids": [],
        "host_species": "unknown",
        "corpus_status": "ambiguous_sample_token",
        "gap_reason": "Sample token prefix absent from netmhciipan43_el_sample_crosswalk.yaml",
        "mapped": False,
    }


def _parse_netmhciipan_allelelist(raw_bytes: bytes) -> dict[str, tuple[str, ...]]:
    """Parse ``NetMHCIIpan_train/allelelist`` preserving full multi-allelic bags intact."""
    mapping: dict[str, tuple[str, ...]] = {}
    for raw_line in raw_bytes.decode("utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        token = parts[0].strip()
        alleles = tuple(a.strip() for a in parts[1].split(",") if a.strip())
        if token:
            mapping[token] = alleles
    return mapping


def scan_netmhciipan43_el_positives(
    tar_path: str | Path,
    *,
    verify_pinned_digest: bool = True,
) -> dict[str, Any]:
    """Stream ONLY the five ``c00*_el`` EL folds from ``NetMHCIIpan_train.tar.gz`` (#1815).

    Strictly separates positive MS eluted-ligand rows (``label > 0``) from
    generated negative rows (``label <= 0``, counted separately and NEVER emitted
    as measured negatives), and preserves multi-allelic ``allelelist`` bags intact.
    Does not touch ``c00*_ba`` or modify ``scan_netmhciipan43_ba_binding()``.
    """
    path = Path(tar_path)
    if not path.is_file():
        raise FileNotFoundError(f"NetMHCIIpan-4.3 archive not found: {path}")

    spec = netmhciipan43_ba_source_contract()
    digest = file_digest(path)
    pinned_verified = (
        digest["size_bytes"] == spec["size_bytes"] and digest["sha256"] == spec["sha256"]
    )
    if verify_pinned_digest and not pinned_verified:
        raise ValueError(
            f"Pinned NetMHCIIpan-4.3 digest mismatch for {path}: "
            f"got {digest['sha256']} ({digest['size_bytes']} bytes), "
            f"expected {spec['sha256']} ({spec['size_bytes']} bytes)"
        )

    allelelist: dict[str, tuple[str, ...]] = {}
    positive_rows: list[tuple[int, int, str, str]] = []
    n_zero_rows = 0
    by_fold: dict[str, dict[str, int]] = {}
    distinct_peptides: set[str] = set()
    distinct_pairs: set[tuple[str, str]] = set()
    distinct_tokens: set[str] = set()

    with tarfile.open(path, "r:gz") as tf:
        members_by_name = {m.name: m for m in tf.getmembers() if m.isfile()}
        for name, info in members_by_name.items():
            if Path(name).name == "allelelist":
                extracted = tf.extractfile(info)
                if extracted is not None:
                    allelelist = _parse_netmhciipan_allelelist(extracted.read())
                break

        el_members: list[tuple[int, str, tarfile.TarInfo]] = []
        for name, info in sorted(members_by_name.items()):
            m_fold = re.match(r"^c00(\d+)_el$", Path(name).name)
            if m_fold:
                el_members.append((int(m_fold.group(1)), name, info))
        if not el_members:
            raise ValueError(f"No c00*_el members found in {path}")

        for fold, member_name, info in el_members:
            extracted = tf.extractfile(info)
            if extracted is None:
                continue
            fold_pos = 0
            fold_zero = 0
            fold_peps: set[str] = set()
            fold_pairs: set[tuple[str, str]] = set()
            for line_number, raw_line in enumerate(
                extracted.read().decode("utf-8").splitlines(), start=1
            ):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 3:
                    raise ValueError(
                        f"Malformed NetMHCIIpan EL line at {member_name}:{line_number}: {stripped!r}"
                    )
                pep = parts[0].strip().upper()
                try:
                    label = float(parts[1])
                except ValueError as err:
                    raise ValueError(
                        f"Non-numeric EL label at {member_name}:{line_number}: {parts[1]!r}"
                    ) from err
                token = parts[2].strip()
                if label > 0.0:
                    fold_pos += 1
                    positive_rows.append((fold, line_number, pep, token))
                    distinct_peptides.add(pep)
                    distinct_pairs.add((pep, token))
                    distinct_tokens.add(token)
                    fold_peps.add(pep)
                    fold_pairs.add((pep, token))
                else:
                    fold_zero += 1
            n_zero_rows += fold_zero
            by_fold[str(fold)] = {
                "n_positive_rows": fold_pos,
                "n_zero_rows_excluded": fold_zero,
                "n_distinct_peptides": len(fold_peps),
                "n_distinct_peptide_sample_pairs": len(fold_pairs),
            }

    return {
        "archive_sha256": digest["sha256"],
        "archive_size_bytes": digest["size_bytes"],
        "pinned_source_verified": pinned_verified,
        "n_positive_rows": len(positive_rows),
        "n_zero_rows_excluded": n_zero_rows,
        "n_distinct_peptides": len(distinct_peptides),
        "n_distinct_peptide_sample_pairs": len(distinct_pairs),
        "n_distinct_tokens": len(distinct_tokens),
        "by_fold": by_fold,
        "allelelist": allelelist,
        "positive_rows": positive_rows,
    }


def reconcile_netmhciipan43_el_with_corpus(
    tar_path: str | Path,
    *,
    bundle_dir: str | Path | None = None,
    release_dir: str | Path | None = None,
    verify_pinned_digest: bool = True,
    crosswalk_path: Path = NETMHCIIPAN43_EL_CROSSWALK_PATH,
) -> dict[str, Any]:
    """Reconcile positive NetMHCIIpan-4.3 EL rows against open Hitlist corpus tables (#1815).

    Reads only pre-split bundle tables (``mhc_ligand_ms_observations.parquet``,
    ``binding.parquet``) and open release partitions (``split in {"train", "validation"}``)
    — NEVER querying ``split == "test"`` and NEVER emitting protected sequences/labels.
    Generated archive zero rows are counted separately and never treated as negatives.
    """
    import pyarrow as _pa
    import pyarrow.compute as _pa_compute
    import pyarrow.parquet as _pq

    _pc: Any = _pa_compute

    crosswalk = load_netmhciipan43_el_crosswalk(crosswalk_path)
    scan = scan_netmhciipan43_el_positives(tar_path, verify_pinned_digest=verify_pinned_digest)

    corpus_exact: set[str] = set()
    corpus_il: set[str] = set()
    corpus_pmids: set[int] = set()
    pmid_peptides: dict[int, set[str]] = defaultdict(set)

    def _absorb_peptides(peps: list[Any], pmids: list[Any] | None = None) -> None:
        if pmids is None:
            for raw_p in peps:
                if raw_p:
                    p = str(raw_p).strip().upper()
                    if p:
                        corpus_exact.add(p)
                        corpus_il.add(p.replace("I", "L"))
        else:
            for raw_p, raw_pm in zip(peps, pmids, strict=True):
                if not raw_p:
                    continue
                p = str(raw_p).strip().upper()
                if not p:
                    continue
                corpus_exact.add(p)
                corpus_il.add(p.replace("I", "L"))
                if raw_pm is not None and not pd.isna(raw_pm):
                    try:
                        pm_int = int(raw_pm)
                    except (TypeError, ValueError):
                        continue
                    corpus_pmids.add(pm_int)
                    pmid_peptides[pm_int].add(p)

    if bundle_dir is not None:
        bdir = Path(bundle_dir)
        for fname in ("mhc_ligand_ms_observations.parquet", "binding.parquet"):
            fpath = bdir / fname
            if not fpath.is_file():
                continue
            pf = _pq.ParquetFile(fpath)
            avail = set(pf.schema_arrow.names)
            cols = ["peptide"] + (["pmid"] if "pmid" in avail else [])
            for batch in pf.iter_batches(columns=cols, batch_size=200_000):
                p_list = batch.column("peptide").to_pylist()
                pm_list = batch.column("pmid").to_pylist() if "pmid" in cols else None
                _absorb_peptides(p_list, pm_list)

    if release_dir is not None:
        rdir = Path(release_dir)
        samples_path = rdir / "samples.parquet"
        ms_path = rdir / "mhc_ms_peptides.parquet"
        if samples_path.is_file() and ms_path.is_file():
            s_tbl = _pq.read_table(samples_path, columns=["sample_id", "split", "pmid"])
            # Strictly open partitions only — NEVER read split == "test" (#1815).
            open_mask = _pc.is_in(
                s_tbl.column("split"),
                value_set=_pa.array(["train", "validation"], type=_pa.string()),
            )
            open_s = s_tbl.filter(open_mask)
            open_sid_to_pmid: dict[int, int | None] = {}
            for sid, pm in zip(
                open_s.column("sample_id").to_pylist(),
                open_s.column("pmid").to_pylist(),
                strict=True,
            ):
                open_sid_to_pmid[int(sid)] = int(pm) if pm is not None else None
            open_sids = _pa.array(sorted(open_sid_to_pmid), type=_pa.int32())
            if len(open_sids) > 0:
                pf_ms = _pq.ParquetFile(ms_path)
                for batch in pf_ms.iter_batches(
                    columns=["sample_id", "peptide"], batch_size=200_000
                ):
                    m = _pc.is_in(batch.column("sample_id"), value_set=open_sids)
                    sub = batch.filter(m)
                    if sub.num_rows == 0:
                        continue
                    sids_b = sub.column("sample_id").to_pylist()
                    peps_b = sub.column("peptide").to_pylist()
                    pms_b = [open_sid_to_pmid.get(int(s)) for s in sids_b]
                    _absorb_peptides(peps_b, pms_b)

    allelelist: dict[str, tuple[str, ...]] = scan["allelelist"]
    token_meta_cache: dict[str, dict[str, Any]] = {}

    def _classify_pair(pep: str, token: str) -> tuple[str, str, dict[str, Any]]:
        tmeta = token_meta_cache.get(token)
        if tmeta is None:
            tmeta = resolve_netmhciipan43_el_token(token, crosswalk)
            token_meta_cache[token] = tmeta
        mapped = bool(tmeta.get("mapped"))
        status_hint = str(tmeta.get("corpus_status") or "")
        primary_pmids = [int(p) for p in (tmeta.get("primary_pmids") or ()) if p is not None]
        if status_hint == "documented_exclusion":
            return (
                "documented_exclusion",
                str(tmeta.get("gap_reason") or "documented_exclusion"),
                tmeta,
            )
        if not mapped or (allelelist and token not in allelelist):
            reason = (
                "token_missing_from_allelelist"
                if (allelelist and token not in allelelist)
                else "unmapped_sample_token"
            )
            return "ambiguous_sample_token", reason, tmeta
        if pep in corpus_exact:
            if any(pep in pmid_peptides.get(pm, ()) for pm in primary_pmids):
                return (
                    "confirmed_primary_measurement",
                    "exact_peptide_and_primary_pmid_match",
                    tmeta,
                )
            return "peptide_only_exact_candidate", "exact_peptide_in_other_study_or_arm", tmeta
        if pep.replace("I", "L") in corpus_il:
            return "il_collapsed_candidate", "il_isobaric_candidate_only", tmeta
        return (
            "unresolved_source_gap",
            str(tmeta.get("gap_reason") or "absent_from_open_primary_corpus"),
            tmeta,
        )

    by_status_rows: dict[str, int] = defaultdict(int)
    by_status_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    by_fold_status: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    study_raw: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    study_pairs: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    token_raw: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    token_pairs: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    unmatched_exact_peps: set[str] = set()
    unmatched_il_peps: set[str] = set()

    pair_decision_cache: dict[tuple[str, str], tuple[str, str, dict[str, Any]]] = {}
    for fold, _line_no, pep, token in scan["positive_rows"]:
        pair = (pep, token)
        dec = pair_decision_cache.get(pair)
        if dec is None:
            dec = _classify_pair(pep, token)
            pair_decision_cache[pair] = dec
            if pep not in corpus_exact:
                unmatched_exact_peps.add(pep)
                if pep.replace("I", "L") not in corpus_il:
                    unmatched_il_peps.add(pep)
        status, _reason, tmeta = dec
        prefix = str(tmeta.get("study_prefix") or token)
        by_status_rows[status] += 1
        by_status_pairs[status].add(pair)
        by_fold_status[str(fold)][status] += 1
        study_raw[prefix][status] += 1
        study_pairs[prefix][status].add(pair)
        token_raw[token][status] += 1
        token_pairs[token][status].add(pair)

    by_status = {
        st: {
            "n_positive_rows": int(by_status_rows.get(st, 0)),
            "n_distinct_peptide_sample_pairs": len(by_status_pairs.get(st, set())),
        }
        for st in NETMHCIIPAN43_EL_RECONCILIATION_STATUSES
        if by_status_rows.get(st, 0) > 0
    }

    by_study_prefix: dict[str, dict[str, Any]] = {}
    for prefix in sorted(study_raw):
        p_meta = (crosswalk.get("study_prefixes") or {}).get(prefix) or {}
        by_study_prefix[prefix] = {
            "study_label": str(p_meta.get("study_label") or ""),
            "primary_pmids": list(p_meta.get("primary_pmids") or ()),
            "host_species": str(p_meta.get("host_species") or "unknown"),
            "corpus_status": str(p_meta.get("corpus_status") or "ambiguous_sample_token"),
            "n_positive_rows": int(sum(study_raw[prefix].values())),
            "n_distinct_peptide_sample_pairs": len(
                set().union(*study_pairs[prefix].values()) if study_pairs[prefix] else set()
            ),
            "by_status_rows": dict(sorted(study_raw[prefix].items())),
            "by_status_pairs": {st: len(ps) for st, ps in sorted(study_pairs[prefix].items())},
        }

    by_sample_token: dict[str, dict[str, Any]] = {}
    for tok in sorted(token_raw):
        tmeta = token_meta_cache[tok]
        alleles = allelelist.get(tok, ())
        by_sample_token[tok] = {
            "study_prefix": str(tmeta.get("study_prefix") or tok),
            "primary_pmids": list(tmeta.get("primary_pmids") or ()),
            "n_coexpressed_alleles": len(alleles),
            "alleles": list(alleles),
            "is_multiallelic": len(alleles) > 1,
            "n_positive_rows": int(sum(token_raw[tok].values())),
            "n_distinct_peptide_sample_pairs": len(
                set().union(*token_pairs[tok].values()) if token_pairs[tok] else set()
            ),
            "by_status_rows": dict(sorted(token_raw[tok].items())),
            "by_status_pairs": {st: len(ps) for st, ps in sorted(token_pairs[tok].items())},
        }

    return {
        "schema_version": 1,
        "archive_dataset": NETMHCIIPAN43_BA_DATASET,
        "archive_sha256": scan["archive_sha256"],
        "pinned_source_verified": scan["pinned_source_verified"],
        "mapping_revision": str(crosswalk.get("revision") or "unknown"),
        "protected_splits_excluded": ["test"],
        "n_positive_rows": scan["n_positive_rows"],
        "n_zero_rows_excluded": scan["n_zero_rows_excluded"],
        "n_distinct_peptides": scan["n_distinct_peptides"],
        "n_distinct_peptide_sample_pairs": scan["n_distinct_peptide_sample_pairs"],
        "n_distinct_tokens": scan["n_distinct_tokens"],
        "n_unmatched_exact_peptides": len(unmatched_exact_peps),
        "n_unmatched_il_peptides": len(unmatched_il_peps),
        "all_positives_accounted_for": sum(by_status_rows.values()) == scan["n_positive_rows"],
        "by_status": by_status,
        "by_fold": {
            fk: {
                **scan["by_fold"][fk],
                "by_status_rows": dict(sorted(by_fold_status[fk].items())),
            }
            for fk in sorted(scan["by_fold"])
        },
        "by_study_prefix": by_study_prefix,
        "by_sample_token": by_sample_token,
    }
