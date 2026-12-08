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

"""Unified partial-pathway / stage-isolated antigen processing assay schema & loaders (#1091).

Follows the #986 architecture contract: per-study metadata, pathway scope,
active/absent machinery declarations, license/availability status, and SHA-256-pinned
source assets live in YAML (:file:`hitlist/data/processing_assays.yaml`) rather than
bespoke per-paper Python modules, and normalized measurements land in one shared
SHA-256-verified modality table (``processing_assays.parquet``).

This module also defines the shared #1091 controlled vocabularies imported by
:mod:`hitlist.quantitative_ms` so cellular perturbation immunopeptidomes and
cell-free / stage-isolated assays share one consistent metadata contract for Presto.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml
from .downloads import data_dir
from .parquet_io import atomic_write_parquet

SCHEMA_VERSION: int = 1

#: Allowed processing pathway / assay scope values (#1091, #1097).
PROCESSING_PATHWAY_VALUES: frozenset[str] = frozenset(
    {
        "endogenous_whole_cell",
        "cell_free_proteasome_digest",
        "purified_tap_transport",
        "cell_free_erap_digest",
        "cytosolic_extract_rec_mhc_capture",
        "cytosolic_extract_rec_erap_mhc_capture",
        "tapbpr_bound_intermediate",
        "cell_free_reconstituted_class2",
        "allele_chaperone_dependence",
        "synthetic_ms_library",
        "bulk_proteome",
        "unknown",
    }
)

#: Allowed MHC construct provenance values (#1091, #1097).
MHC_CONSTRUCT_VALUES: frozenset[str] = frozenset(
    {
        "native_endogenous",
        "mhc_transfectant",
        "mhc_transgenic",
        "soluble_recombinant",
        "disulfide_empty_recombinant",
        "tapbpr_assisted_recombinant",
        "uv_exchange_recombinant",
        "none",
        "unknown",
    }
)

#: Allowed peptide/protein extraction method values (#1097).
EXTRACTION_METHOD_VALUES: frozenset[str] = frozenset(
    {
        "whole_cell_ip",
        "mild_acid_elution",
        "digitonin_cytosol",
        "acid_heat_extract",
        "whole_cell_lysate",
        "microsomal_membrane",
        "purified_in_vitro",
        "biofluid_native",
        "synthetic_pool",
        "unknown",
    }
)

#: Allowed paired-arm perturbation modes (#1091, #1093-#1096).
PERTURBATION_MODE_VALUES: frozenset[str] = frozenset(
    {
        "",
        "none",
        "knockout",
        "knockdown",
        "overexpression",
        "transfection",
        "rescue",
        "inhibitor",
        "viral_inhibitor",
        "allotype_variant",
        "gain_of_function",
        "loss_of_function",
        "cytokine",
        "absent_vs_present",
        "drug",
        "other",
    }
)

#: Allowed proteasome splicing classifications (#1091, #1092).
SPLICE_TYPE_VALUES: frozenset[str] = frozenset({"", "none", "cis", "trans", "unknown"})

#: Allowed stage-isolated measurement endpoint families (#1091-#1097).
ENDPOINT_FAMILY_VALUES: frozenset[str] = frozenset(
    {
        "proteasome_cleavage",
        "tap_ic50",
        "tap_affinity",
        "tap_translocation",
        "erap_trimming_rate",
        "erap_endpoint_fraction",
        "erap_kinetic_parameter",
        "erap_time_course",
        "mhc_capture_detection",
        "mhc_capture_intensity",
        "class2_cell_free_detection",
        "tapasin_independence_score",
        "small_molecule_reporter",
        "other",
    }
)

#: Allowed inequality qualifiers for affinity / threshold endpoints.
QUALIFIER_VALUES: frozenset[str] = frozenset({"", "=", "<", "<=", ">", ">="})

#: Shared explicit value-status states (missing is NEVER silently coerced to 0).
ASSAY_VALUE_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "observed",
        "missing",
        "below_lod",
        "below_lloq",
        "zero_reported",
        "failed_qc",
        "unsearched",
        "non_numeric",
    }
)

#: Canonical column order for ``processing_assays.parquet`` (#1091).
PROCESSING_ASSAY_COLUMNS: tuple[str, ...] = (
    # Identity & provenance
    "assay_record_id",
    "dataset_id",
    "pmid",
    "doi",
    "study_label",
    "source_accession",
    "source_file",
    "source_locator",
    # Pathway / assay scope (#1091 #1, #1097)
    "processing_pathway",
    "active_machinery",
    "absent_machinery",
    "mhc_construct",
    "extraction_method",
    "tapbpr_present",
    "organism_name",
    "mhc_class",
    "mhc_allele_set",
    # Paired-arm & perturbation contrast linkage (#1091 #2)
    "contrast_group_id",
    "arm_id",
    "control_arm_id",
    "perturbation_target",
    "perturbation_mode",
    "inhibitor_compound",
    "inhibitor_concentration_um",
    # Biochemical & substrate provenance (#1091 #3)
    "enzyme_isoform",
    "peptide",
    "precursor_sequence",
    "peptide_modifications_raw",
    "substrate_sequence",
    "substrate_uniprot",
    "substrate_id",
    "start_pos",
    "end_pos",
    "n_flank_15",
    "c_flank_15",
    "is_substrate_n_term",
    "is_substrate_c_term",
    "is_spliced",
    "splice_type",
    "temperature_c",
    "ph",
    "incubation_time_min",
    # Quantitative measurement & censoring
    "endpoint",
    "assay_method",
    "quant_value",
    "quant_raw",
    "quant_unit",
    "qualifier",
    "value_status",
    "log2_fc_vs_control",
    "adj_pvalue",
    "replicate_id",
    "eligibility_status",
    "source_conflict_note",
)

_FLOAT_COLUMNS: frozenset[str] = frozenset(
    {
        "inhibitor_concentration_um",
        "temperature_c",
        "ph",
        "incubation_time_min",
        "quant_value",
        "log2_fc_vs_control",
        "adj_pvalue",
    }
)
_INT_COLUMNS: frozenset[str] = frozenset({"pmid", "start_pos", "end_pos"})
_BOOL_COLUMNS: frozenset[str] = frozenset(
    {"tapbpr_present", "is_substrate_n_term", "is_substrate_c_term", "is_spliced"}
)


def normalize_machinery_tokens(value: object) -> str:
    """Normalize a machinery component list or ``;``-separated string into sorted unique tokens."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    tokens: set[str] = set()
    if isinstance(value, str):
        parts: Iterable[object] = value.split(";")
    elif isinstance(value, Iterable):
        parts = value
    else:
        parts = (value,)
    for part in parts:
        cleaned = str(part or "").strip()
        if cleaned:
            tokens.add(cleaned)
    return ";".join(sorted(tokens))


def split_machinery_tokens(value: object) -> frozenset[str]:
    """Return the set of machinery component tokens from a cell value."""
    normalized = normalize_machinery_tokens(value)
    if not normalized:
        return frozenset()
    return frozenset(normalized.split(";"))


def validate_machinery_disjoint(active_series: pd.Series, absent_series: pd.Series) -> None:
    """Assert that no row lists the same machinery component in both active and absent sets."""
    for idx, (act_raw, abs_raw) in enumerate(
        zip(
            active_series.astype("string").fillna(""),
            absent_series.astype("string").fillna(""),
        )
    ):
        if not act_raw or not abs_raw:
            continue
        overlap = split_machinery_tokens(act_raw) & split_machinery_tokens(abs_raw)
        if overlap:
            raise ValueError(
                f"Row {idx} lists machinery component(s) in both active_machinery and "
                f"absent_machinery: {sorted(overlap)}"
            )


def _registry_path() -> Path:
    return Path(__file__).parent / "data" / "processing_assays.yaml"


def processing_assays_path() -> Path:
    """Default path for the shared ``processing_assays.parquet`` modality table."""
    return data_dir() / "processing_assays" / "processing_assays.parquet"


def processing_assays_meta_path() -> Path:
    """Default path for the SHA-256 manifest sidecar of ``processing_assays.parquet``."""
    return data_dir() / "processing_assays" / "processing_assays_meta.json"


def _deterministic_assay_record_id(dataset_id: str, parts: tuple[object, ...]) -> str:
    digest = hashlib.sha256(
        "\x1f".join([dataset_id, *(str(p or "") for p in parts)]).encode("utf-8")
    ).hexdigest()[:16]
    return f"pa:{dataset_id}:{digest}"


@lru_cache(maxsize=4)
def load_processing_assays_registry(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate the YAML partial-pathway processing assay study registry."""
    target = Path(path) if path is not None else _registry_path()
    payload = load_curation_yaml(target) or {}
    studies = payload.get("studies") or []
    by_id: dict[str, dict[str, Any]] = {}
    for entry in studies:
        ds_id = str(entry.get("dataset_id") or "").strip()
        if not ds_id:
            raise ValueError(f"Entry in {target} missing required 'dataset_id'")
        if ds_id in by_id:
            raise ValueError(f"Duplicate dataset_id {ds_id!r} in {target}")
        pathway = str(entry.get("processing_pathway") or "unknown").strip()
        if pathway not in PROCESSING_PATHWAY_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown processing_pathway {pathway!r}")
        construct = str(entry.get("mhc_construct") or "unknown").strip()
        if construct not in MHC_CONSTRUCT_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown mhc_construct {construct!r}")
        extraction = str(entry.get("extraction_method") or "unknown").strip()
        if extraction not in EXTRACTION_METHOD_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown extraction_method {extraction!r}")
        active = split_machinery_tokens(entry.get("active_machinery"))
        absent = split_machinery_tokens(entry.get("absent_machinery"))
        overlap = active & absent
        if overlap:
            raise ValueError(
                f"Dataset {ds_id!r} declares overlapping active/absent machinery: {sorted(overlap)}"
            )
        for endpoint in entry.get("endpoints") or ():
            if endpoint not in ENDPOINT_FAMILY_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown endpoint {endpoint!r}")
        by_id[ds_id] = dict(entry)
    return by_id


def ingestible_processing_assay_datasets() -> list[str]:
    """Return ordered list of registered ``dataset_id`` values with active ingestion adapters."""
    registry = load_processing_assays_registry()
    return [
        ds_id
        for ds_id, entry in registry.items()
        if str(entry.get("ingestion_status") or "") == "ingestible"
    ]


def empty_processing_assays_frame() -> pd.DataFrame:
    """Return an empty DataFrame matching :data:`PROCESSING_ASSAY_COLUMNS`."""
    data: dict[str, pd.Series] = {}
    for col in PROCESSING_ASSAY_COLUMNS:
        if col in _FLOAT_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _INT_COLUMNS:
            data[col] = pd.Series(dtype="Int64")
        elif col in _BOOL_COLUMNS:
            data[col] = pd.Series(dtype="boolean")
        else:
            data[col] = pd.Series(dtype="string")
    return pd.DataFrame(data)


def validate_processing_assays_frame(df: pd.DataFrame) -> None:
    """Validate unified partial-pathway assay schema, enums, machinery disjointness, and bounds."""
    missing_cols = [c for c in PROCESSING_ASSAY_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"processing_assays frame missing required columns: {missing_cols}")
    if df.empty:
        return

    enum_checks = (
        ("processing_pathway", PROCESSING_PATHWAY_VALUES),
        ("mhc_construct", MHC_CONSTRUCT_VALUES),
        ("extraction_method", EXTRACTION_METHOD_VALUES),
        ("perturbation_mode", PERTURBATION_MODE_VALUES),
        ("splice_type", SPLICE_TYPE_VALUES),
        ("endpoint", ENDPOINT_FAMILY_VALUES),
        ("qualifier", QUALIFIER_VALUES),
        ("value_status", ASSAY_VALUE_STATUS_VALUES),
    )
    for col, allowed in enum_checks:
        invalid = set(df[col].astype("string").fillna("").unique()) - allowed
        if invalid:
            raise ValueError(f"Invalid {col} value(s): {sorted(invalid)}")

    validate_machinery_disjoint(df["active_machinery"], df["absent_machinery"])

    # Invariant: missing rows must have NaN quant_value (never coerced to 0.0).
    status_s = df["value_status"].astype("string").fillna("")
    vals = pd.to_numeric(df["quant_value"], errors="coerce")
    bad_missing = status_s.eq("missing") & vals.notna()
    if bad_missing.any():
        raise ValueError(
            f"{int(bad_missing.sum())} row(s) have value_status='missing' with non-NaN "
            "quant_value; missing entries must never be coerced to zero"
        )

    # Invariant: is_spliced must be consistent with splice_type.
    spliced_s = df["is_spliced"].astype("boolean")
    splice_type_s = df["splice_type"].astype("string").fillna("")
    bad_spliced_true = spliced_s.fillna(False) & splice_type_s.eq("none")
    if bad_spliced_true.any():
        raise ValueError(
            f"{int(bad_spliced_true.sum())} row(s) have is_spliced=True with splice_type='none'"
        )
    bad_spliced_false = (~spliced_s).fillna(False) & splice_type_s.isin({"cis", "trans"})
    if bad_spliced_false.any():
        raise ValueError(
            f"{int(bad_spliced_false.sum())} row(s) have is_spliced=False with "
            "splice_type in {'cis', 'trans'}"
        )

    # Invariant: an arm cannot be its own control arm.
    arm_s = df["arm_id"].astype("string").fillna("")
    ctrl_s = df["control_arm_id"].astype("string").fillna("")
    self_ctrl = arm_s.ne("") & arm_s.eq(ctrl_s)
    if self_ctrl.any():
        raise ValueError(f"{int(self_ctrl.sum())} row(s) set control_arm_id equal to arm_id")

    # Physical / statistical domain bounds when finite.
    for nonneg_col in ("inhibitor_concentration_um", "incubation_time_min"):
        s = pd.to_numeric(df[nonneg_col], errors="coerce")
        bad = s.notna() & (s < 0)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} row(s) have negative {nonneg_col}")

    ph_s = pd.to_numeric(df["ph"], errors="coerce")
    bad_ph = ph_s.notna() & ((ph_s < 0.0) | (ph_s > 14.0))
    if bad_ph.any():
        raise ValueError(f"{int(bad_ph.sum())} row(s) have out-of-range ph outside [0, 14]")

    padj_s = pd.to_numeric(df["adj_pvalue"], errors="coerce")
    bad_padj = padj_s.notna() & ((padj_s < 0.0) | (padj_s > 1.0))
    if bad_padj.any():
        raise ValueError(
            f"{int(bad_padj.sum())} row(s) have out-of-range adj_pvalue outside [0, 1]"
        )


def _finalize_processing_assays_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_processing_assays_frame()
    out = pd.DataFrame(index=df.index)
    for col in PROCESSING_ASSAY_COLUMNS:
        if col in _FLOAT_COLUMNS:
            if col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            else:
                out[col] = pd.Series(np.nan, index=df.index, dtype="float64")
        elif col in _INT_COLUMNS:
            if col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            else:
                out[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        elif col in _BOOL_COLUMNS:
            if col in df.columns:
                out[col] = df[col].astype("boolean")
            else:
                out[col] = pd.Series(pd.NA, index=df.index, dtype="boolean")
        else:
            if col in df.columns:
                out[col] = df[col].astype("string").fillna("")
            else:
                out[col] = pd.Series("", index=df.index, dtype="string")

    # Canonicalize sorted machinery token strings and default required enum sentinels.
    out["active_machinery"] = (
        out["active_machinery"].map(normalize_machinery_tokens).astype("string")
    )
    out["absent_machinery"] = (
        out["absent_machinery"].map(normalize_machinery_tokens).astype("string")
    )
    out["processing_pathway"] = out["processing_pathway"].replace("", "unknown").astype("string")
    out["mhc_construct"] = out["mhc_construct"].replace("", "unknown").astype("string")
    out["extraction_method"] = out["extraction_method"].replace("", "unknown").astype("string")
    out["endpoint"] = out["endpoint"].replace("", "other").astype("string")
    out["value_status"] = out["value_status"].replace("", "missing").astype("string")

    out = out.reset_index(drop=True)
    validate_processing_assays_frame(out)
    return out


def normalize_processing_assay_table(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    processing_pathway: str | None = None,
    active_machinery: Iterable[str] | str | None = None,
    absent_machinery: Iterable[str] | str | None = None,
    mhc_construct: str | None = None,
    extraction_method: str | None = None,
    endpoint: str = "other",
    assay_method: str = "",
    quant_unit: str = "",
    pmid: int | None = None,
    doi: str = "",
    study_label: str = "",
    source_accession: str = "",
    source_file: str = "",
    organism_name: str = "",
    mhc_class: str = "",
    peptide_col: str = "peptide",
    value_col: str | None = "quant_value",
    qualifier_col: str | None = None,
    contrast_group_id: str = "",
    arm_id_col: str | None = None,
    control_arm_id_col: str | None = None,
) -> pd.DataFrame:
    """Normalize a tabular partial-pathway assay DataFrame into ``processing_assays.parquet`` schema."""
    from .quantitative_ms import parse_quantitative_cell

    if df.empty:
        return empty_processing_assays_frame()

    reg = load_processing_assays_registry().get(dataset_id, {})
    eff_pmid = pmid if pmid is not None else reg.get("pmid")
    eff_doi = doi or str(reg.get("doi") or "")
    eff_label = study_label or str(reg.get("study_label") or dataset_id)
    eff_acc = source_accession or ";".join(reg.get("source_accessions") or ())
    eff_pathway = processing_pathway or str(reg.get("processing_pathway") or "unknown")
    eff_active = normalize_machinery_tokens(
        active_machinery if active_machinery is not None else reg.get("active_machinery")
    )
    eff_absent = normalize_machinery_tokens(
        absent_machinery if absent_machinery is not None else reg.get("absent_machinery")
    )
    eff_construct = mhc_construct or str(reg.get("mhc_construct") or "unknown")
    eff_extract = extraction_method or str(reg.get("extraction_method") or "unknown")
    eff_org = organism_name or str(reg.get("organism_name") or "")
    eff_class = mhc_class or str(reg.get("mhc_class") or "")

    rows: list[dict[str, Any]] = []
    for row_idx, rec in enumerate(df.to_dict("records"), start=1):
        pep = str(rec.get(peptide_col) or "").strip().upper()
        raw_val = rec.get(value_col) if value_col and value_col in rec else None
        q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_val)
        qual = ""
        if qualifier_col and qualifier_col in rec and rec.get(qualifier_col) is not None:
            qual = str(rec.get(qualifier_col) or "").strip()
        elif v_status in {"below_lod", "below_lloq"}:
            qual = "<"
        elif v_status in {"observed", "zero_reported"}:
            qual = "="

        arm_id = (
            str(rec.get(arm_id_col) or "").strip()
            if arm_id_col and arm_id_col in rec
            else str(rec.get("arm_id") or "").strip()
        )
        ctrl_arm_id = (
            str(rec.get(control_arm_id_col) or "").strip()
            if control_arm_id_col and control_arm_id_col in rec
            else str(rec.get("control_arm_id") or "").strip()
        )
        rid = _deterministic_assay_record_id(
            dataset_id, (source_file, row_idx, pep, arm_id, endpoint, q_raw)
        )
        row_out: dict[str, Any] = {
            "assay_record_id": rid,
            "dataset_id": dataset_id,
            "pmid": eff_pmid,
            "doi": eff_doi,
            "study_label": eff_label,
            "source_accession": eff_acc,
            "source_file": source_file,
            "source_locator": str(rec.get("source_locator") or f"row:{row_idx}"),
            "processing_pathway": str(rec.get("processing_pathway") or eff_pathway),
            "active_machinery": normalize_machinery_tokens(
                rec.get("active_machinery") if "active_machinery" in rec else eff_active
            ),
            "absent_machinery": normalize_machinery_tokens(
                rec.get("absent_machinery") if "absent_machinery" in rec else eff_absent
            ),
            "mhc_construct": str(rec.get("mhc_construct") or eff_construct),
            "extraction_method": str(rec.get("extraction_method") or eff_extract),
            "tapbpr_present": rec.get("tapbpr_present", pd.NA),
            "organism_name": str(rec.get("organism_name") or eff_org),
            "mhc_class": str(rec.get("mhc_class") or eff_class),
            "mhc_allele_set": str(rec.get("mhc_allele_set") or ""),
            "contrast_group_id": str(rec.get("contrast_group_id") or contrast_group_id),
            "arm_id": arm_id,
            "control_arm_id": ctrl_arm_id,
            "perturbation_target": str(rec.get("perturbation_target") or ""),
            "perturbation_mode": str(rec.get("perturbation_mode") or ""),
            "inhibitor_compound": str(rec.get("inhibitor_compound") or ""),
            "inhibitor_concentration_um": rec.get("inhibitor_concentration_um", math.nan),
            "enzyme_isoform": str(rec.get("enzyme_isoform") or ""),
            "peptide": pep,
            "precursor_sequence": str(rec.get("precursor_sequence") or "").strip().upper(),
            "peptide_modifications_raw": str(rec.get("peptide_modifications_raw") or ""),
            "substrate_sequence": str(rec.get("substrate_sequence") or "").strip().upper(),
            "substrate_uniprot": str(rec.get("substrate_uniprot") or ""),
            "substrate_id": str(rec.get("substrate_id") or ""),
            "start_pos": rec.get("start_pos", pd.NA),
            "end_pos": rec.get("end_pos", pd.NA),
            "n_flank_15": str(rec.get("n_flank_15") or "").strip().upper(),
            "c_flank_15": str(rec.get("c_flank_15") or "").strip().upper(),
            "is_substrate_n_term": rec.get("is_substrate_n_term", pd.NA),
            "is_substrate_c_term": rec.get("is_substrate_c_term", pd.NA),
            "is_spliced": rec.get("is_spliced", pd.NA),
            "splice_type": str(rec.get("splice_type") or ""),
            "temperature_c": rec.get("temperature_c", math.nan),
            "ph": rec.get("ph", math.nan),
            "incubation_time_min": rec.get("incubation_time_min", math.nan),
            "endpoint": str(rec.get("endpoint") or endpoint),
            "assay_method": str(rec.get("assay_method") or assay_method),
            "quant_value": q_val,
            "quant_raw": q_raw,
            "quant_unit": str(rec.get("quant_unit") or quant_unit),
            "qualifier": qual,
            "value_status": v_status,
            "log2_fc_vs_control": rec.get("log2_fc_vs_control", math.nan),
            "adj_pvalue": rec.get("adj_pvalue", math.nan),
            "replicate_id": str(rec.get("replicate_id") or ""),
            "eligibility_status": str(
                rec.get("eligibility_status")
                or (
                    "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed"
                )
            ),
            "source_conflict_note": str(rec.get("source_conflict_note") or ""),
        }
        rows.append(row_out)

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def summarize_processing_assays(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-dataset, per-pathway, and per-endpoint summary counts."""
    if df.empty:
        return {
            "n_rows": 0,
            "n_datasets": 0,
            "n_peptides": 0,
            "n_contrast_groups": 0,
            "counts_by_pathway": {},
            "counts_by_endpoint": {},
            "counts_by_value_status": {},
            "by_dataset": [],
        }

    by_dataset: list[dict[str, Any]] = []
    for ds_id, grp in df.groupby("dataset_id", sort=True):
        by_dataset.append(
            {
                "dataset_id": str(ds_id),
                "n_rows": len(grp),
                "n_peptides": int(grp["peptide"].replace("", pd.NA).dropna().nunique()),
                "n_contrast_groups": int(
                    grp["contrast_group_id"].replace("", pd.NA).dropna().nunique()
                ),
                "n_observed_rows": int(
                    grp["value_status"].isin({"observed", "zero_reported"}).sum()
                ),
                "n_missing_rows": int(grp["value_status"].eq("missing").sum()),
                "pathways": sorted(
                    {str(p) for p in grp["processing_pathway"].dropna().unique() if str(p)}
                ),
                "endpoints": sorted({str(e) for e in grp["endpoint"].dropna().unique() if str(e)}),
            }
        )
    return {
        "n_rows": len(df),
        "n_datasets": int(df["dataset_id"].nunique()),
        "n_peptides": int(df["peptide"].replace("", pd.NA).dropna().nunique()),
        "n_contrast_groups": int(df["contrast_group_id"].replace("", pd.NA).dropna().nunique()),
        "counts_by_pathway": {
            str(k): int(v) for k, v in df["processing_pathway"].value_counts().items()
        },
        "counts_by_endpoint": {str(k): int(v) for k, v in df["endpoint"].value_counts().items()},
        "counts_by_value_status": {
            str(k): int(v) for k, v in df["value_status"].value_counts().items()
        },
        "by_dataset": by_dataset,
    }


def write_processing_assays_parquet(
    frames: list[pd.DataFrame] | pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    meta_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and atomically write ``processing_assays.parquet`` + SHA-256 metadata sidecar."""
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = [f for f in frames if f is not None and not f.empty]

    combined = (
        _finalize_processing_assays_frame(pd.concat(frame_list, ignore_index=True))
        if frame_list
        else empty_processing_assays_frame()
    )
    if not combined.empty:
        combined = combined.sort_values(
            ["dataset_id", "processing_pathway", "endpoint", "peptide", "assay_record_id"],
            kind="mergesort",
            ignore_index=True,
        )

    target = Path(out_path) if out_path is not None else processing_assays_path()
    meta_target = (
        Path(meta_path) if meta_path is not None else target.with_name(target.stem + "_meta.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(combined, target)

    sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "parquet_file": target.name,
        "sha256": sha256,
        "size_bytes": target.stat().st_size,
        **summarize_processing_assays(combined),
    }
    meta_target.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_processing_assays(
    path: str | Path | None = None,
    *,
    dataset_id: str | list[str] | None = None,
    pmid: int | list[int] | None = None,
    processing_pathway: str | list[str] | None = None,
    endpoint: str | list[str] | None = None,
    contrast_group_id: str | list[str] | None = None,
    is_spliced: bool | None = None,
    observed_only: bool = False,
    verify_sha256: bool = True,
) -> pd.DataFrame:
    """Load the unified ``processing_assays.parquet`` modality table with optional filters."""
    target = Path(path) if path is not None else processing_assays_path()
    if not target.is_file():
        raise FileNotFoundError(f"Processing assays parquet not found: {target}")

    if verify_sha256:
        meta_file = target.with_name(target.stem + "_meta.json")
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            expected = meta.get("sha256")
            if expected:
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                    )

    df = pd.read_parquet(target)
    if dataset_id is not None:
        ds_set = {dataset_id} if isinstance(dataset_id, str) else set(dataset_id)
        df = df[df["dataset_id"].isin(ds_set)]
    if pmid is not None:
        pmid_set = {int(pmid)} if isinstance(pmid, int) else {int(p) for p in pmid}
        df = df[df["pmid"].isin(pmid_set)]
    if processing_pathway is not None:
        pw_set = (
            {processing_pathway} if isinstance(processing_pathway, str) else set(processing_pathway)
        )
        df = df[df["processing_pathway"].isin(pw_set)]
    if endpoint is not None:
        ep_set = {endpoint} if isinstance(endpoint, str) else set(endpoint)
        df = df[df["endpoint"].isin(ep_set)]
    if contrast_group_id is not None:
        cg_set = (
            {contrast_group_id} if isinstance(contrast_group_id, str) else set(contrast_group_id)
        )
        df = df[df["contrast_group_id"].isin(cg_set)]
    if is_spliced is not None:
        df = df[df["is_spliced"].astype("boolean").eq(bool(is_spliced)).fillna(False)]
    if observed_only:
        df = df[df["value_status"].isin({"observed", "zero_reported"})]
    return df.reset_index(drop=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified_asset(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file():
        if expected_sha256 and not allow_unverified_checksum:
            if _sha256_file(dest) == expected_sha256:
                return dest
        elif expected_size is None or dest.stat().st_size == expected_size:
            return dest

    if verbose:
        print(f"Fetching {dest.name} from {url} ...")
    tmp = dest.with_name(f".{dest.name}.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hitlist-processing-assays/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if expected_size is not None and not allow_unverified_checksum:
            actual_size = tmp.stat().st_size
            if actual_size != expected_size:
                raise ValueError(
                    f"Size mismatch for {dest.name}: expected {expected_size}, got {actual_size}"
                )
        if expected_sha256 and not allow_unverified_checksum:
            actual_sha = _sha256_file(tmp)
            if actual_sha != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
                )
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def fetch_processing_assay_sources(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Download and SHA-256-verify pinned public assets for registered processing-assay datasets."""
    registry = load_processing_assays_registry()
    ds_ids = list(datasets) if datasets is not None else ingestible_processing_assay_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "processing_assay_sources"
    resolved: dict[str, Path] = {}
    for ds_id in ds_ids:
        if ds_id not in registry:
            raise ValueError(f"Unknown processing assay dataset_id: {ds_id!r}")
        ds_dir = root / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        for spec in registry[ds_id].get("source_assets") or ():
            _download_verified_asset(
                spec["url"],
                ds_dir / spec["filename"],
                expected_sha256=spec.get("sha256"),
                expected_size=spec.get("size_bytes"),
                force=force,
                allow_unverified_checksum=allow_unverified_checksum,
                verbose=verbose,
            )
        resolved[ds_id] = ds_dir
    return resolved


def ingest_processing_assay_dataset(dataset_id: str, source_dir: str | Path) -> pd.DataFrame:
    """Compile and normalize one registered partial-pathway dataset from verified source files."""
    registry = load_processing_assays_registry()
    if dataset_id not in registry:
        raise ValueError(f"Unknown processing assay dataset_id: {dataset_id!r}")
    status = str(registry[dataset_id].get("ingestion_status") or "")
    raise ValueError(
        f"No processing assay ingestion adapter registered for dataset_id={dataset_id!r} "
        f"(ingestion_status={status!r})"
    )


def build_processing_assays(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    out_path: str | Path | None = None,
    force: bool = False,
    fetch: bool = True,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fetch, verify, ingest, and write the unified ``processing_assays.parquet`` artifact (#1091)."""
    ds_ids = list(datasets) if datasets is not None else ingestible_processing_assay_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "processing_assay_sources"
    if fetch and ds_ids:
        source_dirs = fetch_processing_assay_sources(
            ds_ids,
            source_root=root,
            force=force,
            allow_unverified_checksum=allow_unverified_checksum,
            verbose=verbose,
        )
    else:
        source_dirs = {ds_id: root / ds_id for ds_id in ds_ids}

    frames: list[pd.DataFrame] = []
    for ds_id in ds_ids:
        if verbose:
            print(f"Ingesting {ds_id} from {source_dirs[ds_id]} ...")
        df = ingest_processing_assay_dataset(ds_id, source_dirs[ds_id])
        if verbose:
            print(f"  -> {len(df):,} rows")
        if not df.empty:
            frames.append(df)

    return write_processing_assays_parquet(frames, out_path=out_path)
