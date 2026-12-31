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

"""Unified shared-modality quantitative MS immunopeptidomics Parquet schema & loaders (#24, #726, #817).

Follows the #986 architecture contract: per-paper metadata and study contracts live in
YAML (:file:`hitlist/data/quantitative_ms.yaml`) rather than bespoke per-paper Python
package families, and normalized quantitative peptide measurements land in a single
SHA-256-verified Parquet modality table (``quantitative_ms.parquet``).

Key scientific invariants enforced on every row:
1. **Unit & scale separation**: Arbitrary MS intensities/areas are never conflated
   with absolute ``copies_per_cell`` or ``fmol`` measurements, and ``raw`` vs
   ``normalized`` vs ``log2`` scales are always explicit.
2. **Missingness vs. zero vs. censoring**: Missing/unobserved entries remain
   ``value_status="missing"`` with ``quantitative_value=NaN`` — never coerced to
   ``0.0``. Left-censored measurements (``below_lod`` / ``below_lloq``) require an
   explicit bound (``lod_value`` or ``lloq_value``) or raw bound string.
3. **Pool & replicate lineage**: Quantitative MHC elution pools remain distinct from
   matched bulk proteomics (``measured_pool``), and biological vs. technical replicates,
   control arms (``control_condition_id``), and unresolved source conflicts
   (``source_conflict_note``) survive normalization intact.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .curation import (
    ALKYLATION_STATE_VALUES,
    FDR_TIER_VALUES,
    ION_MOBILITY_MODE_VALUES,
    classify_alkylation_state,
    classify_ion_mobility_mode,
    parse_fdr_metadata,
)
from .curation_yaml import load_curation_yaml
from .dataset import dataset_path
from .downloads import data_dir
from .parquet_io import atomic_write_parquet
from .peptide_modifications import CANONICAL_PTM_VALUES as CANONICAL_PTM_VALUES
from .peptide_modifications import normalize_peptide_ptms
from .processing_assays import (
    ASSAY_MS1_RESOLUTION_TIER_VALUES,
    ASSAY_MS_ID_EVIDENCE_VALUES,
    EXTRACTION_METHOD_VALUES,
    MHC_CONSTRUCT_VALUES,
    PERTURBATION_MODE_VALUES,
    PROCESSING_PATHWAY_VALUES,
    derive_processing_stages,
    index_source_assets,
    lookup_pmid_ms_acquisition,
    normalize_machinery_tokens,
    resolve_ms1_resolution_tier,
    split_machinery_tokens,
    validate_lod_bounds_frame,
    validate_machinery_disjoint,
    validate_processing_stages,
    validate_study_label_metadata,
)
from .processing_assays import (
    LOD_BASIS_VALUES as LOD_BASIS_VALUES,
)
from .release.ms_ontology import (
    MS_BINDING_POST_FILTER_VALUES,
    MS_DIA_WINDOW_TIER_VALUES,
    MS_LIBRARY_PROVENANCE_VALUES,
    MS_QUANT_ION_SOURCE_VALUES,
)

SCHEMA_VERSION: int = 7

#: Allowed standardized quantification metric kinds for Q3/Q4 deconvolution (#1183).
QUANT_METRIC_VALUES: frozenset[str] = frozenset(
    {
        "ms1_area",
        "ms1_intensity",
        "lfq",
        "maxlfq",
        "dia_precursor_quantity",
        "dia_fragment_area",
        "tmt_reporter",
        "psm_count",
        "copies_per_cell",
        "absolute_fmol",
        "targeted_transition_area",
        "ratio_or_fold_change",
        "unknown",
    }
)

#: Allowed per-row quantification evidence provenance kinds (#1183).
QUANT_EVIDENCE_TYPE_VALUES: frozenset[str] = frozenset(
    {
        "msms_direct",
        "mbr_transfer",
        "dia_library_match",
        "dia_direct_fragment",
        "targeted_transition",
        "imputed",
        "unobserved",
        "unknown",
    }
)

#: Canonical column order for ``quantitative_ms_runs.parquet`` (#1183).
QUANTITATIVE_MS_RUN_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "pmid",
    "study_id",
    "study_label",
    "run_key",
    "run_id",
    "sample_id",
    "sample_label",
    "ms_sample_id",
    "condition_id",
    "control_condition_id",
    "mhc_class",
    "mhc_species",
    "mhc_allele_set",
    "measured_pool",
    "processing_pathway",
    "instrument",
    "acquisition_mode",
    "fragmentation",
    "alkylation_state",
    "fdr_tier",
    "ion_mobility_mode",
    "faims_cv_voltages",
    "search_engine",
    "quantification_method",
    "quantification_level",
    "measurement_kind",
    "measurement_unit",
    "quantity_scale",
    "normalization_method",
    "quant_metric",
    "split_partition",
    "n_rows",
    "n_detected",
    "n_peptides_detected",
    "n_missing",
    "n_zero_reported",
    "n_censored",
    "n_imputed",
    "n_mbr_rows",
    "reported_lod",
    "reported_lloq",
    "empirical_run_min",
    "p01",
    "p05",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "p99",
    "max_observed",
    "effective_lod",
    "effective_lod_basis",
    "dynamic_range_log10",
)

#: Allowed quantification granularities for unified quantitative MS records (#1154).
QUANTIFICATION_LEVEL_VALUES: frozenset[str] = frozenset(
    {
        "peptide",
        "peptidoform",
        "precursor",
        "ion",
        "psm",
        "protein_group",
        "unknown",
    }
)

#: Allowed measurement kinds for unified quantitative MS records.
QUANTITY_KIND_VALUES: frozenset[str] = frozenset(
    {
        "copies_per_cell",
        "intensity",
        "area",
        "lfq_intensity",
        "tmt_intensity",
        "psm_count",
        "ratio_to_control",
        "log2_fold_change",
        "abundance",
        "other",
    }
)

#: Allowed explicit value-status states (missing is NEVER silently coerced to 0).
VALUE_STATUS_VALUES: frozenset[str] = frozenset(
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

#: Allowed explicit measurement units.
MEASUREMENT_UNIT_VALUES: frozenset[str] = frozenset(
    {
        "copies_per_cell",
        "fmol",
        "arbitrary_intensity",
        "peak_area",
        "tmt_reporter_intensity",
        "psm_count",
        "fold_change",
        "log2_fold_change",
        "relative_abundance",
        "unknown",
    }
)

#: Allowed explicit quantity scales.
QUANTITY_SCALE_VALUES: frozenset[str] = frozenset(
    {
        "raw",
        "normalized",
        "log2",
        "log10",
        "absolute",
        "relative",
        "unknown",
    }
)

#: Canonical column order for ``quantitative_ms.parquet``.
QUANTITATIVE_MS_COLUMNS: tuple[str, ...] = (
    "measurement_id",
    "dataset_id",
    "pmid",
    "study_label",
    "source_accession",
    "source_record_id",
    "source_file",
    "source_locator",
    "sample_id",
    "sample_label",
    "condition_id",
    "control_condition_id",
    "biological_replicate",
    "technical_replicate",
    "run_id",
    "organism_name",
    "mhc_class",
    "mhc_allele_set",
    "measured_pool",
    "quantification_method",
    "peptide",
    "peptide_modifications_raw",
    "parent_protein_raw",
    "precursor_charge",
    "quantity_kind",
    "quantitative_value",
    "quantitative_raw",
    "value_status",
    "measurement_unit",
    "quantity_scale",
    "normalization_method",
    "lod_value",
    "lloq_value",
    "lod_basis",
    "eligibility_status",
    "source_conflict_note",
    # Provenance, species, cell/tissue, partial-pathway stages, contrast & MS metadata (#1091)
    "source_url",
    "source_sha256",
    "source_organism",
    "mhc_species",
    "cell_line_name",
    "source_tissue",
    "processing_pathway",
    "included_processing_stages",
    "excluded_processing_stages",
    "active_machinery",
    "absent_machinery",
    "mhc_construct",
    "extraction_method",
    "contrast_group_id",
    "arm_id",
    "control_arm_id",
    "perturbation_target",
    "perturbation_mode",
    "inhibitor_compound",
    "inhibitor_concentration_um",
    "log2_fc_vs_control",
    "adj_pvalue",
    "instrument",
    "acquisition_mode",
    "ms1_resolution_tier",
    "prep_protocol",
    "ip_antibody",
    "search_engine",
    "ms_id_evidence",
    # Shotgun MS intensity granularity, transfer provenance & samples.parquet linkage (#1154)
    "ms_sample_id",
    "quantification_level",
    "is_imputed",
    "is_match_between_runs",
    "n_supporting_psms",
    "identification_qvalue",
    "identification_pep",
    "retention_time_min",
    "irt",
    "irt_predicted",
    "ion_mobility_inv_k0",
    # Sample-level MS acquisition covariates & #1183 deconvolution contract (#1272, #1183)
    "fragmentation",
    "alkylation_state",
    "fdr_tier",
    "ion_mobility_mode",
    "faims_cv_voltages",
    "quant_metric",
    "quant_evidence_type",
    # Standardized multi-engine PTM annotations normalized to canonical ProForma 2.0 (#1712)
    "peptide_modifications",
    "peptide_proforma",
    "has_ptm",
    # Thermal stability / incubation covariates for immunopeptidome-wide melt curves (#1848)
    "temperature_c",
    "incubation_time_min",
)

_FLOAT_COLUMNS: frozenset[str] = frozenset(
    {
        "quantitative_value",
        "lod_value",
        "lloq_value",
        "inhibitor_concentration_um",
        "log2_fc_vs_control",
        "adj_pvalue",
        "identification_qvalue",
        "identification_pep",
        "retention_time_min",
        "irt",
        "irt_predicted",
        "ion_mobility_inv_k0",
        "temperature_c",
        "incubation_time_min",
    }
)
_INT_COLUMNS: frozenset[str] = frozenset({"pmid", "n_supporting_psms"})
_BOOL_COLUMNS: frozenset[str] = frozenset({"is_imputed", "is_match_between_runs", "has_ptm"})

_BOUND_RE = re.compile(
    r"^\s*(?:<|<=|below\s+l?lo[dq]\s*[:=]?\s*)\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*$",
    re.IGNORECASE,
)
_BELOW_LOD_TEXT_RE = re.compile(r"<\s*lod|below\s*lod|blod|nd\b|not\s+detected", re.IGNORECASE)
_BELOW_LLOQ_TEXT_RE = re.compile(r"<\s*lloq|below\s*lloq|bloq|blloq", re.IGNORECASE)


def _registry_path() -> Path:
    return Path(__file__).parent / "data" / "quantitative_ms.yaml"


def quantitative_ms_path() -> Path:
    """Default path for the shared ``quantitative_ms.parquet`` modality table.

    Stored under ``<data_dir>/quantitative_ms/`` rather than inside an immutable
    datacache MHC bundle directory so independent quantitative MS builds never
    violate datacache bundle integrity manifests.
    """
    return data_dir() / "quantitative_ms" / "quantitative_ms.parquet"


def quantitative_ms_meta_path() -> Path:
    """Default path for the SHA-256 manifest sidecar of ``quantitative_ms.parquet``."""
    return data_dir() / "quantitative_ms" / "quantitative_ms_meta.json"


@lru_cache(maxsize=4)
def load_quantitative_ms_registry(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the YAML quantitative MS study registry keyed by ``dataset_id``."""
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
        validate_study_label_metadata(ds_id, entry)
        for unit in entry.get("measurement_units") or ():
            if unit not in MEASUREMENT_UNIT_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown measurement_unit {unit!r}")
        for kind in entry.get("quantity_kinds") or ():
            if kind not in QUANTITY_KIND_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown quantity_kind {kind!r}")
        for scale in entry.get("quantity_scales") or ():
            if scale not in QUANTITY_SCALE_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown quantity_scale {scale!r}")
        pathway = str(entry.get("processing_pathway") or "unknown").strip()
        if pathway not in PROCESSING_PATHWAY_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown processing_pathway {pathway!r}")
        construct = str(entry.get("mhc_construct") or "unknown").strip()
        if construct not in MHC_CONSTRUCT_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown mhc_construct {construct!r}")
        extraction = str(entry.get("extraction_method") or "unknown").strip()
        if extraction not in EXTRACTION_METHOD_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown extraction_method {extraction!r}")
        qlevel = str(entry.get("quantification_level") or "").strip()
        if qlevel and qlevel not in QUANTIFICATION_LEVEL_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown quantification_level {qlevel!r}")
        for cov_field, cov_allowed in (
            ("alkylation_state", set(ALKYLATION_STATE_VALUES)),
            ("fdr_tier", set(FDR_TIER_VALUES)),
            ("ion_mobility_mode", set(ION_MOBILITY_MODE_VALUES)),
            ("quant_ion_source", set(MS_QUANT_ION_SOURCE_VALUES)),
            ("dia_window_tier", set(MS_DIA_WINDOW_TIER_VALUES)),
            ("library_provenance", set(MS_LIBRARY_PROVENANCE_VALUES)),
            ("binding_post_filter", set(MS_BINDING_POST_FILTER_VALUES)),
        ):
            cov_val = str(entry.get(cov_field) or "").strip()
            if cov_val and cov_val not in cov_allowed:
                raise ValueError(
                    f"Dataset {ds_id!r} declares unknown {cov_field} {cov_val!r}; "
                    f"expected one of {sorted(cov_allowed)}"
                )
        if entry.get("dia_window_width_th") is not None:
            w = entry["dia_window_width_th"]
            if (
                isinstance(w, bool)
                or not isinstance(w, (int, float))
                or not math.isfinite(float(w))
                or float(w) <= 0.0
            ):
                raise ValueError(
                    f"Dataset {ds_id!r} dia_window_width_th={w!r} must be a positive float"
                )
        for ov_group_name in ("pool_overrides", "arm_metadata"):
            ov_map = entry.get(ov_group_name)
            if not isinstance(ov_map, dict):
                continue
            for ov_key, ov_entry in ov_map.items():
                if not isinstance(ov_entry, dict):
                    continue
                for cov_field, cov_allowed in (
                    ("quant_ion_source", set(MS_QUANT_ION_SOURCE_VALUES)),
                    ("dia_window_tier", set(MS_DIA_WINDOW_TIER_VALUES)),
                    ("library_provenance", set(MS_LIBRARY_PROVENANCE_VALUES)),
                    ("binding_post_filter", set(MS_BINDING_POST_FILTER_VALUES)),
                ):
                    cov_val = str(ov_entry.get(cov_field) or "").strip()
                    if cov_val and cov_val not in cov_allowed:
                        raise ValueError(
                            f"Dataset {ds_id!r} {ov_group_name}[{ov_key!r}] declares unknown "
                            f"{cov_field} {cov_val!r}; expected one of {sorted(cov_allowed)}"
                        )
                if ov_entry.get("dia_window_width_th") is not None:
                    w = ov_entry["dia_window_width_th"]
                    if (
                        isinstance(w, bool)
                        or not isinstance(w, (int, float))
                        or not math.isfinite(float(w))
                        or float(w) <= 0.0
                    ):
                        raise ValueError(
                            f"Dataset {ds_id!r} {ov_group_name}[{ov_key!r}] "
                            f"dia_window_width_th={w!r} must be a positive float"
                        )
        for bool_field in ("is_imputed", "is_match_between_runs"):
            if (
                bool_field in entry
                and entry[bool_field] is not None
                and not isinstance(entry[bool_field], bool)
            ):
                raise ValueError(
                    f"Dataset {ds_id!r} field {bool_field!r} must be a boolean or null"
                )
        declared_units = set(entry.get("measurement_units") or ())
        for idx, rule in enumerate(entry.get("lod_bounds") or ()):
            unit = str(rule.get("measurement_unit") or "").strip()
            if unit not in MEASUREMENT_UNIT_VALUES:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] unknown measurement_unit {unit!r}"
                )
            if declared_units and unit not in declared_units:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] measurement_unit {unit!r} "
                    f"not in declared measurement_units {sorted(declared_units)}"
                )
            basis = str(rule.get("lod_basis") or "").strip()
            if basis not in {"reported_lloq", "reported_lod"}:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] invalid lod_basis {basis!r}; "
                    "expected 'reported_lloq' or 'reported_lod'"
                )
            lod_v = rule.get("lod_value")
            lloq_v = rule.get("lloq_value")
            if lod_v is not None and (not isinstance(lod_v, (int, float)) or float(lod_v) <= 0.0):
                raise ValueError(f"Dataset {ds_id!r} lod_bounds[{idx}] lod_value must be > 0")
            if lloq_v is not None and (
                not isinstance(lloq_v, (int, float)) or float(lloq_v) <= 0.0
            ):
                raise ValueError(f"Dataset {ds_id!r} lod_bounds[{idx}] lloq_value must be > 0")
            if basis == "reported_lloq" and lloq_v is None:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] requires lloq_value for 'reported_lloq'"
                )
            if basis == "reported_lod" and lod_v is None:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] requires lod_value for 'reported_lod'"
                )
            if lod_v is not None and lloq_v is not None and float(lod_v) > float(lloq_v):
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] lod_value ({lod_v}) > lloq_value ({lloq_v})"
                )
        by_id[ds_id] = dict(entry)
    return by_id


def parse_quantitative_cell(raw_value: object) -> tuple[float, str, str, float, float]:
    """Parse a raw quantitative cell without conflating missing, zero, and censored bounds.

    Returns ``(quantitative_value, quantitative_raw, value_status, lod_value, lloq_value)``.
    """
    if raw_value is None:
        return math.nan, "", "missing", math.nan, math.nan
    if isinstance(raw_value, (float, np.floating)):
        if math.isnan(float(raw_value)) or math.isinf(float(raw_value)):
            return math.nan, "", "missing", math.nan, math.nan
        val = float(raw_value)
        status = "zero_reported" if val == 0.0 else "observed"
        return val, repr(val), status, math.nan, math.nan
    if isinstance(raw_value, (int, np.integer)) and not isinstance(raw_value, bool):
        val = float(raw_value)
        status = "zero_reported" if val == 0.0 else "observed"
        return val, str(int(raw_value)), status, math.nan, math.nan

    text = str(raw_value).strip()
    if not text or text.lower() in {"na", "n/a", "nan", "null", "none", "-", "."}:
        return math.nan, text, "missing", math.nan, math.nan

    # Detect explicit left-censored bounds (e.g. "<0.5", "<LOD", "<LLOQ").
    m_bound = _BOUND_RE.match(text)
    if m_bound:
        bound_val = float(m_bound.group(1))
        if _BELOW_LLOQ_TEXT_RE.search(text):
            return math.nan, text, "below_lloq", math.nan, bound_val
        return math.nan, text, "below_lod", bound_val, math.nan
    if _BELOW_LLOQ_TEXT_RE.search(text):
        return math.nan, text, "below_lloq", math.nan, math.nan
    if _BELOW_LOD_TEXT_RE.search(text):
        return math.nan, text, "below_lod", math.nan, math.nan

    try:
        val = float(text.replace(",", ""))
    except ValueError:
        return math.nan, text, "non_numeric", math.nan, math.nan
    if math.isnan(val) or math.isinf(val):
        return math.nan, text, "missing", math.nan, math.nan
    status = "zero_reported" if val == 0.0 else "observed"
    return val, text, status, math.nan, math.nan


def _scalar_str(value: object) -> str:
    """Convert a scalar to ``str``, mapping missing/NaN scalars to ``""`` (#1241).

    Checks missingness before stringifying so numeric/pandas NA scalars never turn
    into literal ``"nan"`` / ``"NAN"`` tokens, while genuine string literals such
    as peptide ``"NAN"``, raw measurement ``"NaN"``, or an explicit string ID
    survive verbatim without blanket string replacement.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _normalize_value_status(raw_status: object, parsed_status: str) -> str:
    text = _scalar_str(raw_status).strip().lower()
    if not text:
        return parsed_status
    mapping = {
        "observed": "observed",
        "positive": "observed",
        "source_positive": "observed",
        "source_negative": "observed",
        "present": "observed",
        "missing": "missing",
        "na": "missing",
        "empty": "missing",
        "blank": "missing",
        "source_missing_empty": "missing",
        "source_missing_na": "missing",
        "source_nonfinite": "missing",
        "zero": "zero_reported",
        "source_zero": "zero_reported",
        "zero_reported": "zero_reported",
        "below_lod": "below_lod",
        "blod": "below_lod",
        "below_lloq": "below_lloq",
        "blloq": "below_lloq",
        "failed_qc": "failed_qc",
        "unsearched": "unsearched",
        "non_numeric": "non_numeric",
        "unparsed_source_text": "non_numeric",
    }
    return mapping.get(text, parsed_status)


def _normalize_quantity_kind(raw_kind: object, default: str = "other") -> str:
    text = str(raw_kind or "").strip().lower()
    if text in QUANTITY_KIND_VALUES:
        return text
    if "copies" in text:
        return "copies_per_cell"
    if "lfq" in text:
        return "lfq_intensity"
    if "tmt" in text or "itraq" in text:
        return "tmt_intensity"
    if "area" in text:
        return "area"
    if "psm" in text:
        return "psm_count"
    if "log2" in text or "lfc" in text:
        return "log2_fold_change"
    if "ratio" in text or "fold" in text:
        return "ratio_to_control"
    if "intensit" in text or "quant" in text:
        return "intensity"
    if "abund" in text:
        return "abundance"
    return default


def _normalize_unit(raw_unit: object, quantity_kind: str, default: str = "unknown") -> str:
    text = str(raw_unit or "").strip().lower()
    if text in MEASUREMENT_UNIT_VALUES:
        return text
    if "copies" in text:
        return "copies_per_cell"
    if "fmol" in text:
        return "fmol"
    if "area" in text:
        return "peak_area"
    if "tmt" in text or "reporter" in text:
        return "tmt_reporter_intensity"
    if "psm" in text:
        return "psm_count"
    if "intensit" in text or text == "au":
        return "arbitrary_intensity"
    if quantity_kind == "copies_per_cell":
        return "copies_per_cell"
    if quantity_kind == "area":
        return "peak_area"
    if quantity_kind == "psm_count":
        return "psm_count"
    return default


def _normalize_scale(raw_scale: object, default: str = "unknown") -> str:
    text = str(raw_scale or "").strip().lower()
    if text in QUANTITY_SCALE_VALUES:
        return text
    if "log2" in text:
        return "log2"
    if "log10" in text:
        return "log10"
    if "norm" in text:
        return "normalized"
    if "abs" in text:
        return "absolute"
    if "rel" in text:
        return "relative"
    if "raw" in text or "unnorm" in text or "linear" in text:
        return "raw"
    return default


def _deterministic_measurement_id(dataset_id: str, parts: tuple[object, ...]) -> str:
    digest = hashlib.sha256(
        "\x1f".join([dataset_id, *(str(p or "") for p in parts)]).encode("utf-8")
    ).hexdigest()[:16]
    return f"qms:{dataset_id}:{digest}"


def _coerce_nullable_bool_series(series: pd.Series) -> pd.Series:
    """Coerce a Series to pandas nullable ``boolean`` dtype without turning NA into False."""
    if str(series.dtype) == "boolean":
        return series
    out: list[Any] = []
    for v in series.tolist():
        if v is None or v is pd.NA:
            out.append(pd.NA)
        elif isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        elif isinstance(v, (float, np.floating)) and math.isnan(float(v)):
            out.append(pd.NA)
        else:
            text = str(v).strip().lower()
            if text in {"true", "1", "yes"}:
                out.append(True)
            elif text in {"false", "0", "no"}:
                out.append(False)
            elif text in {"", "na", "nan", "none", "null", "<na>"}:
                out.append(pd.NA)
            else:
                raise ValueError(f"Invalid boolean value {v!r} in quantitative_ms frame")
    return pd.Series(out, index=series.index, dtype="boolean")


def empty_quantitative_ms_frame() -> pd.DataFrame:
    """Return an empty DataFrame matching :data:`QUANTITATIVE_MS_COLUMNS`."""
    data: dict[str, pd.Series] = {}
    for col in QUANTITATIVE_MS_COLUMNS:
        if col in _FLOAT_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _INT_COLUMNS:
            data[col] = pd.Series(dtype="Int64")
        elif col in _BOOL_COLUMNS:
            data[col] = pd.Series(dtype="boolean")
        else:
            data[col] = pd.Series(dtype="string")
    return pd.DataFrame(data)


def validate_quantitative_ms_frame(df: pd.DataFrame) -> None:
    """Validate unified quantitative MS schema, units, scales, and censoring invariants."""
    missing_cols = [c for c in QUANTITATIVE_MS_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"quantitative_ms frame missing required columns: {missing_cols}")
    if df.empty:
        return

    invalid_kinds = (
        set(df["quantity_kind"].astype("string").dropna().unique()) - QUANTITY_KIND_VALUES
    )
    if invalid_kinds:
        raise ValueError(f"Invalid quantity_kind value(s): {sorted(invalid_kinds)}")

    invalid_status = (
        set(df["value_status"].astype("string").dropna().unique()) - VALUE_STATUS_VALUES
    )
    if invalid_status:
        raise ValueError(f"Invalid value_status value(s): {sorted(invalid_status)}")

    invalid_units = (
        set(df["measurement_unit"].astype("string").dropna().unique()) - MEASUREMENT_UNIT_VALUES
    )
    if invalid_units:
        raise ValueError(f"Invalid measurement_unit value(s): {sorted(invalid_units)}")

    invalid_scales = (
        set(df["quantity_scale"].astype("string").dropna().unique()) - QUANTITY_SCALE_VALUES
    )
    if invalid_scales:
        raise ValueError(f"Invalid quantity_scale value(s): {sorted(invalid_scales)}")

    from .curation import STRINGIFIED_NULL_ALLELE_TOKENS

    raw_allele_vals = df["mhc_allele_set"].astype("string").fillna("").unique().tolist()
    bad_null_alleles = [
        tok
        for cell in raw_allele_vals
        for tok in str(cell).replace(",", ";").split(";")
        if tok.strip().casefold() in STRINGIFIED_NULL_ALLELE_TOKENS
    ]
    if bad_null_alleles:
        raise ValueError(
            f"Stringified null token(s) in quantitative_ms.mhc_allele_set: {sorted(set(bad_null_alleles))}"
        )

    # Invariant: copies_per_cell quantity_kind cannot carry arbitrary_intensity or peak_area unit.
    kind_s = df["quantity_kind"].astype("string").fillna("")
    unit_s = df["measurement_unit"].astype("string").fillna("")
    conflated = kind_s.eq("copies_per_cell") & unit_s.isin({"arbitrary_intensity", "peak_area"})
    if conflated.any():
        raise ValueError(
            f"{int(conflated.sum())} row(s) conflate quantity_kind='copies_per_cell' with "
            "arbitrary intensity/area measurement_unit"
        )

    # Invariant: peptide-level rows with empty peptide must never be admitted for
    # sequence-dependent training (protein-group bulk proteomics rows legitimately
    # have empty peptide and populated parent_protein_raw, #1241).
    pep_s = df["peptide"].astype("string").fillna("").str.strip()
    elig_s = df["eligibility_status"].astype("string").fillna("").str.strip()
    qlevel_s = df["quantification_level"].astype("string").fillna("").str.strip()
    pway_s = df["processing_pathway"].astype("string").fillna("").str.strip()
    pool_s = df["measured_pool"].astype("string").fillna("").str.strip()
    is_protein_level = (
        qlevel_s.eq("protein_group")
        | pway_s.eq("bulk_proteome")
        | pool_s.eq("matched_bulk_proteomics")
    )
    bad_empty_pep = (~is_protein_level) & pep_s.eq("") & elig_s.eq("admitted")
    if bad_empty_pep.any():
        raise ValueError(
            f"{int(bad_empty_pep.sum())} peptide-level row(s) have empty peptide with "
            "eligibility_status='admitted' (#1241)"
        )

    # Invariant: missing rows must have NaN quantitative_value (never coerced to 0.0).
    status_s = df["value_status"].astype("string").fillna("")
    vals = pd.to_numeric(df["quantitative_value"], errors="coerce")
    bad_missing = status_s.eq("missing") & vals.notna()
    if bad_missing.any():
        raise ValueError(
            f"{int(bad_missing.sum())} row(s) have value_status='missing' with non-NaN "
            "quantitative_value; missing entries must never be coerced to zero"
        )

    # #1091 partial-pathway, contrast & MS metadata invariants
    for col, allowed in (
        ("processing_pathway", PROCESSING_PATHWAY_VALUES),
        ("mhc_construct", MHC_CONSTRUCT_VALUES),
        ("extraction_method", EXTRACTION_METHOD_VALUES),
        ("perturbation_mode", PERTURBATION_MODE_VALUES),
        ("ms1_resolution_tier", ASSAY_MS1_RESOLUTION_TIER_VALUES),
        ("ms_id_evidence", ASSAY_MS_ID_EVIDENCE_VALUES),
    ):
        invalid = set(df[col].astype("string").fillna("").unique()) - allowed
        if invalid:
            raise ValueError(f"Invalid {col} value(s): {sorted(invalid)}")

    validate_machinery_disjoint(df["active_machinery"], df["absent_machinery"])
    validate_processing_stages(df["included_processing_stages"], df["excluded_processing_stages"])

    from .schema_conventions import coalesce_verified_alias_pair

    raw_arm_s = df["arm_id"].astype("string").fillna("").str.strip()
    raw_ctrl_s = df["control_arm_id"].astype("string").fillna("").str.strip()
    raw_self_ctrl = raw_arm_s.ne("") & raw_arm_s.eq(raw_ctrl_s)
    if raw_self_ctrl.any():
        raise ValueError(f"{int(raw_self_ctrl.sum())} row(s) set control_arm_id equal to arm_id")

    aligned_ids = coalesce_verified_alias_pair(
        df[["arm_id", "condition_id", "control_arm_id", "control_condition_id"]],
        "arm_id",
        "condition_id",
        strict=True,
        drop_alias=False,
    )
    aligned_ids = coalesce_verified_alias_pair(
        aligned_ids,
        "control_arm_id",
        "control_condition_id",
        strict=True,
        drop_alias=False,
    )

    arm_s = aligned_ids["arm_id"].astype("string").fillna("").str.strip()
    ctrl_s = aligned_ids["control_arm_id"].astype("string").fillna("").str.strip()
    self_ctrl = arm_s.ne("") & arm_s.eq(ctrl_s)
    if self_ctrl.any():
        raise ValueError(f"{int(self_ctrl.sum())} row(s) set control_arm_id equal to arm_id")

    conc_s = pd.to_numeric(df["inhibitor_concentration_um"], errors="coerce")
    bad_conc = conc_s.notna() & (conc_s < 0.0)
    if bad_conc.any():
        raise ValueError(f"{int(bad_conc.sum())} row(s) have negative inhibitor_concentration_um")

    padj_s = pd.to_numeric(df["adj_pvalue"], errors="coerce")
    bad_padj = padj_s.notna() & ((padj_s < 0.0) | (padj_s > 1.0))
    if bad_padj.any():
        raise ValueError(
            f"{int(bad_padj.sum())} row(s) have out-of-range adj_pvalue outside [0, 1]"
        )

    validate_lod_bounds_frame(df, allow_upper_bound=False)

    # #1154 shotgun MS intensity granularity, support & chromatography invariants
    invalid_qlevels = (
        set(df["quantification_level"].astype("string").fillna("").unique())
        - QUANTIFICATION_LEVEL_VALUES
    )
    if invalid_qlevels:
        raise ValueError(f"Invalid quantification_level value(s): {sorted(invalid_qlevels)}")

    psms_s = pd.to_numeric(df["n_supporting_psms"], errors="coerce")
    bad_psms = psms_s.notna() & (psms_s < 0)
    if bad_psms.any():
        raise ValueError(f"{int(bad_psms.sum())} row(s) have negative n_supporting_psms")

    qval_s = pd.to_numeric(df["identification_qvalue"], errors="coerce")
    bad_qval = qval_s.notna() & ((qval_s < 0.0) | (qval_s > 1.0))
    if bad_qval.any():
        raise ValueError(
            f"{int(bad_qval.sum())} row(s) have out-of-range identification_qvalue outside [0, 1]"
        )

    if "identification_pep" in df.columns:
        pep_s = pd.to_numeric(df["identification_pep"], errors="coerce")
        bad_pep = pep_s.notna() & ((pep_s < 0.0) | (pep_s > 1.0))
        if bad_pep.any():
            raise ValueError(
                f"{int(bad_pep.sum())} row(s) have out-of-range identification_pep outside [0, 1]"
            )

    rt_s = pd.to_numeric(df["retention_time_min"], errors="coerce")
    bad_rt = rt_s.notna() & (rt_s < 0.0)
    if bad_rt.any():
        raise ValueError(f"{int(bad_rt.sum())} row(s) have negative retention_time_min")

    im_s = pd.to_numeric(df["ion_mobility_inv_k0"], errors="coerce")
    bad_im = im_s.notna() & (im_s <= 0.0)
    if bad_im.any():
        raise ValueError(f"{int(bad_im.sum())} row(s) have non-positive ion_mobility_inv_k0")

    if "temperature_c" in df.columns:
        temp_s = pd.to_numeric(df["temperature_c"], errors="coerce")
        bad_temp = temp_s.notna() & ((temp_s < 0.0) | (temp_s > 120.0))
        if bad_temp.any():
            raise ValueError(
                f"{int(bad_temp.sum())} row(s) have out-of-range temperature_c outside [0, 120]"
            )

    if "incubation_time_min" in df.columns:
        inc_s = pd.to_numeric(df["incubation_time_min"], errors="coerce")
        bad_inc = inc_s.notna() & (inc_s < 0.0)
        if bad_inc.any():
            raise ValueError(f"{int(bad_inc.sum())} row(s) have negative incubation_time_min")

    imp_s = _coerce_nullable_bool_series(df["is_imputed"])
    bad_imp_missing = imp_s.fillna(False) & status_s.eq("missing")
    if bad_imp_missing.any():
        raise ValueError(
            f"{int(bad_imp_missing.sum())} row(s) mark is_imputed=True while value_status='missing'"
        )

    # #1272 / #1183 MS covariate & deconvolution enum invariants
    for col, allowed in (
        ("alkylation_state", set(ALKYLATION_STATE_VALUES)),
        ("fdr_tier", set(FDR_TIER_VALUES)),
        ("ion_mobility_mode", set(ION_MOBILITY_MODE_VALUES)),
        ("quant_metric", set(QUANT_METRIC_VALUES)),
        ("quant_evidence_type", set(QUANT_EVIDENCE_TYPE_VALUES)),
    ):
        invalid = set(df[col].astype("string").fillna("").unique()) - allowed
        if invalid:
            raise ValueError(f"Invalid {col} value(s): {sorted(invalid)}")

    # #1712 standardized PTM vocabulary invariant
    raw_ptm_cells = df["peptide_modifications"].astype("string").fillna("").unique().tolist()
    invalid_ptms = {
        tok.strip()
        for cell in raw_ptm_cells
        if str(cell).strip()
        for tok in str(cell).split(";")
        if tok.strip() and tok.strip() not in CANONICAL_PTM_VALUES
    }
    if invalid_ptms:
        raise ValueError(f"Invalid peptide_modifications token(s): {sorted(invalid_ptms)}")


def _apply_partial_pathway_defaults(out: pd.DataFrame) -> None:
    """Populate declarative #1091 pathway, stage, provenance, cell, species & MS defaults."""
    registry = load_quantitative_ms_registry()
    n = len(out)
    if n == 0:
        return

    # Validate bidirectional agreement and coalesce arm_id/condition_id and
    # control_arm_id/control_condition_id (#1203).
    from .schema_conventions import coalesce_verified_alias_pair

    aligned_ids = coalesce_verified_alias_pair(
        out[["arm_id", "condition_id", "control_arm_id", "control_condition_id"]],
        "arm_id",
        "condition_id",
        strict=True,
        drop_alias=False,
    )
    aligned_ids = coalesce_verified_alias_pair(
        aligned_ids,
        "control_arm_id",
        "control_condition_id",
        strict=True,
        drop_alias=False,
    )
    out["arm_id"] = aligned_ids["arm_id"]
    out["condition_id"] = aligned_ids["condition_id"]
    out["control_arm_id"] = aligned_ids["control_arm_id"]
    out["control_condition_id"] = aligned_ids["control_condition_id"]

    ds_vals = out["dataset_id"].tolist()
    pmid_vals = out["pmid"].tolist()
    file_vals = out["source_file"].tolist()
    url_vals = out["source_url"].tolist()
    sha_vals = out["source_sha256"].tolist()
    org_vals = out["organism_name"].tolist()
    src_org_vals = out["source_organism"].tolist()
    mhc_sp_vals = out["mhc_species"].tolist()
    cell_vals = out["cell_line_name"].tolist()
    tis_vals = out["source_tissue"].tolist()
    cls_vals = out["mhc_class"].tolist()
    pool_vals = out["measured_pool"].tolist()
    cond_vals = out["condition_id"].tolist()
    pw_vals = out["processing_pathway"].tolist()
    inc_vals = out["included_processing_stages"].tolist()
    exc_vals = out["excluded_processing_stages"].tolist()
    act_vals = out["active_machinery"].tolist()
    abs_vals = out["absent_machinery"].tolist()
    con_vals = out["mhc_construct"].tolist()
    ext_vals = out["extraction_method"].tolist()
    cg_vals = out["contrast_group_id"].tolist()
    pt_vals = out["perturbation_target"].tolist()
    pm_vals = out["perturbation_mode"].tolist()
    ic_vals = out["inhibitor_compound"].tolist()
    conc_vals = out["inhibitor_concentration_um"].tolist()
    inst_vals = out["instrument"].tolist()
    acq_vals = out["acquisition_mode"].tolist()
    tier_vals = out["ms1_resolution_tier"].tolist()
    prep_vals = out["prep_protocol"].tolist()
    ab_vals = out["ip_antibody"].tolist()
    eng_vals = out["search_engine"].tolist()
    ev_vals = out["ms_id_evidence"].tolist()
    frag_vals = out["fragmentation"].tolist()
    alk_vals = out["alkylation_state"].tolist()
    fdr_vals = out["fdr_tier"].tolist()
    im_vals = out["ion_mobility_mode"].tolist()
    faims_vals = out["faims_cv_voltages"].tolist()

    asset_cache: dict[str, dict[str, dict[str, str]]] = {}
    ms_cache: dict[int, dict[str, Any]] = {}

    for i in range(n):
        ds_id = ds_vals[i]
        entry = registry.get(ds_id, {})
        pool_ov = (entry.get("pool_overrides") or {}).get(pool_vals[i], {})
        arm_ov = (entry.get("arm_metadata") or {}).get(cond_vals[i], {})

        if ds_id not in asset_cache:
            indexed = dict(index_source_assets(entry))
            if ds_id in registry:
                for spec in _resolve_dataset_assets(ds_id):
                    fname = str(spec.get("filename") or "").strip()
                    if fname and fname not in indexed:
                        indexed[fname] = {
                            "url": str(spec.get("url") or "").strip(),
                            "sha256": str(spec.get("sha256") or "").strip(),
                        }
            asset_cache[ds_id] = indexed
        asset_info = asset_cache[ds_id].get(file_vals[i], {})
        if not url_vals[i] and asset_info.get("url"):
            url_vals[i] = asset_info["url"]
        if not sha_vals[i] and asset_info.get("sha256"):
            sha_vals[i] = asset_info["sha256"]

        if not pw_vals[i]:
            pw_vals[i] = str(
                arm_ov.get("processing_pathway")
                or pool_ov.get("processing_pathway")
                or entry.get("processing_pathway")
                or "unknown"
            )
        if not con_vals[i]:
            con_vals[i] = str(
                arm_ov.get("mhc_construct")
                or pool_ov.get("mhc_construct")
                or entry.get("mhc_construct")
                or "unknown"
            )
        if not ext_vals[i]:
            ext_vals[i] = str(
                arm_ov.get("extraction_method")
                or pool_ov.get("extraction_method")
                or entry.get("extraction_method")
                or "unknown"
            )
        if not act_vals[i] and "active_machinery" in arm_ov:
            act_vals[i] = normalize_machinery_tokens(arm_ov["active_machinery"])
        if not abs_vals[i] and "absent_machinery" in arm_ov:
            abs_vals[i] = normalize_machinery_tokens(arm_ov["absent_machinery"])
        if not cg_vals[i]:
            cg_vals[i] = str(
                pool_ov.get("contrast_group_id") or arm_ov.get("contrast_group_id") or ""
            )
        if not pt_vals[i] and "perturbation_target" in arm_ov:
            pt_vals[i] = str(arm_ov["perturbation_target"] or "")
        if not pm_vals[i] and "perturbation_mode" in arm_ov:
            pm_vals[i] = str(arm_ov["perturbation_mode"] or "")
        if not ic_vals[i] and "inhibitor_compound" in arm_ov:
            ic_vals[i] = str(arm_ov["inhibitor_compound"] or "")
        if pd.isna(conc_vals[i]) and arm_ov.get("inhibitor_concentration_um") is not None:
            conc_vals[i] = float(arm_ov["inhibitor_concentration_um"])

        # Species & cell/tissue metadata
        if not src_org_vals[i]:
            src_org_vals[i] = str(
                arm_ov.get("source_organism")
                or pool_ov.get("source_organism")
                or entry.get("source_organism")
                or org_vals[i]
                or ""
            )
        if not mhc_sp_vals[i] and con_vals[i] != "none":
            mhc_sp_vals[i] = str(
                arm_ov.get("mhc_species")
                or pool_ov.get("mhc_species")
                or entry.get("mhc_species")
                or org_vals[i]
                or ""
            )
        if not cell_vals[i]:
            if "cell_line_name" in arm_ov:
                cell_vals[i] = str(arm_ov.get("cell_line_name") or "")
            elif "cell_line_name" in pool_ov:
                cell_vals[i] = str(pool_ov.get("cell_line_name") or "")
            else:
                cell_vals[i] = str(entry.get("cell_line_name") or "")
        if not tis_vals[i]:
            tis_vals[i] = str(
                arm_ov.get("source_tissue")
                or pool_ov.get("source_tissue")
                or entry.get("source_tissue")
                or ""
            )

        # Processing-stage inclusion/exclusion
        if not inc_vals[i] and not exc_vals[i]:
            inc_vals[i], exc_vals[i] = derive_processing_stages(
                pw_vals[i],
                mhc_class=cls_vals[i],
                absent_machinery=abs_vals[i],
                active_machinery=act_vals[i],
            )
        else:
            inc_vals[i] = normalize_machinery_tokens(inc_vals[i])
            exc_vals[i] = normalize_machinery_tokens(exc_vals[i])

        # MS acquisition metadata: row > arm > pool > study > ms_acquisition.yaml(pmid)
        ms_fb: dict[str, Any] = {}
        raw_pmid = pmid_vals[i]
        if pd.notna(raw_pmid):
            p_int = int(raw_pmid)
            if p_int not in ms_cache:
                ms_cache[p_int] = lookup_pmid_ms_acquisition(p_int)
            ms_fb = ms_cache[p_int]

        if not inst_vals[i]:
            inst_vals[i] = str(
                arm_ov.get("instrument")
                or pool_ov.get("instrument")
                or entry.get("instrument")
                or ms_fb.get("instrument")
                or ""
            )
        if not acq_vals[i]:
            acq_vals[i] = str(
                arm_ov.get("acquisition_mode")
                or pool_ov.get("acquisition_mode")
                or entry.get("acquisition_mode")
                or ms_fb.get("acquisition_mode")
                or "unknown"
            )
        if not prep_vals[i]:
            prep_vals[i] = str(
                arm_ov.get("prep_protocol")
                or pool_ov.get("prep_protocol")
                or entry.get("prep_protocol")
                or ms_fb.get("prep_protocol")
                or "unknown"
            )
        if not ab_vals[i]:
            ab_vals[i] = str(
                arm_ov.get("ip_antibody")
                or pool_ov.get("ip_antibody")
                or entry.get("ip_antibody")
                or ms_fb.get("ip_antibody")
                or ""
            )
        if not eng_vals[i]:
            eng_vals[i] = str(
                arm_ov.get("search_engine")
                or pool_ov.get("search_engine")
                or entry.get("search_engine")
                or ms_fb.get("search_engine")
                or ""
            )
        if not tier_vals[i]:
            tier_vals[i] = resolve_ms1_resolution_tier(
                inst_vals[i],
                explicit_tier=str(
                    arm_ov.get("ms1_resolution_tier")
                    or pool_ov.get("ms1_resolution_tier")
                    or entry.get("ms1_resolution_tier")
                    or ms_fb.get("ms1_resolution_tier")
                    or ""
                )
                or None,
                acquisition_mode=acq_vals[i],
            )
        if not ev_vals[i]:
            ev_vals[i] = "unreported"
        if not frag_vals[i]:
            frag_vals[i] = str(
                arm_ov.get("fragmentation")
                or pool_ov.get("fragmentation")
                or entry.get("fragmentation")
                or ms_fb.get("fragmentation")
                or ""
            )
        if not alk_vals[i] or alk_vals[i] == "unknown":
            raw_alk = (
                arm_ov.get("alkylation_state")
                or pool_ov.get("alkylation_state")
                or entry.get("alkylation_state")
                or ms_fb.get("alkylation_state")
                or ""
            )
            alk_vals[i] = (
                classify_alkylation_state(
                    arm_ov.get("search_modifications")
                    or pool_ov.get("search_modifications")
                    or entry.get("search_modifications")
                    or ms_fb.get("search_modifications"),
                    explicit_state=str(raw_alk) if raw_alk else None,
                )
                or "unknown"
            )
        if not fdr_vals[i] or fdr_vals[i] == "unknown":
            raw_fdr_tier = str(
                arm_ov.get("fdr_tier")
                or pool_ov.get("fdr_tier")
                or entry.get("fdr_tier")
                or ms_fb.get("fdr_tier")
                or ""
            ).strip()
            if raw_fdr_tier and raw_fdr_tier in FDR_TIER_VALUES:
                fdr_vals[i] = raw_fdr_tier
            else:
                raw_fdr = (
                    arm_ov.get("fdr") or pool_ov.get("fdr") or entry.get("fdr") or ms_fb.get("fdr")
                )
                _, _, derived_tier, _ = parse_fdr_metadata(
                    str(raw_fdr) if raw_fdr is not None else None
                )
                fdr_vals[i] = derived_tier
        if not faims_vals[i]:
            faims_vals[i] = str(
                arm_ov.get("faims_cv_voltages")
                or pool_ov.get("faims_cv_voltages")
                or entry.get("faims_cv_voltages")
                or ms_fb.get("faims_cv_voltages")
                or ""
            ).strip()
        if not im_vals[i] or im_vals[i] == "unknown":
            raw_im = (
                arm_ov.get("ion_mobility_mode")
                or pool_ov.get("ion_mobility_mode")
                or entry.get("ion_mobility_mode")
                or ms_fb.get("ion_mobility_mode")
                or ""
            )
            im_vals[i] = classify_ion_mobility_mode(
                inst_vals[i],
                acq_vals[i],
                explicit_mode=str(raw_im) if raw_im else None,
                faims_cv_voltages=faims_vals[i],
            )

    out["source_url"] = pd.Series(url_vals, index=out.index, dtype="string")
    out["source_sha256"] = pd.Series(sha_vals, index=out.index, dtype="string")
    out["source_organism"] = pd.Series(src_org_vals, index=out.index, dtype="string")
    out["mhc_species"] = pd.Series(mhc_sp_vals, index=out.index, dtype="string")
    out["cell_line_name"] = pd.Series(cell_vals, index=out.index, dtype="string")
    out["source_tissue"] = pd.Series(tis_vals, index=out.index, dtype="string")
    out["processing_pathway"] = pd.Series(pw_vals, index=out.index, dtype="string")
    out["included_processing_stages"] = pd.Series(inc_vals, index=out.index, dtype="string")
    out["excluded_processing_stages"] = pd.Series(exc_vals, index=out.index, dtype="string")
    out["active_machinery"] = pd.Series(
        [normalize_machinery_tokens(v) for v in act_vals], index=out.index, dtype="string"
    )
    out["absent_machinery"] = pd.Series(
        [normalize_machinery_tokens(v) for v in abs_vals], index=out.index, dtype="string"
    )
    out["mhc_construct"] = pd.Series(con_vals, index=out.index, dtype="string")
    out["extraction_method"] = pd.Series(ext_vals, index=out.index, dtype="string")
    out["contrast_group_id"] = pd.Series(cg_vals, index=out.index, dtype="string")
    out["perturbation_target"] = pd.Series(pt_vals, index=out.index, dtype="string")
    out["perturbation_mode"] = pd.Series(pm_vals, index=out.index, dtype="string")
    out["inhibitor_compound"] = pd.Series(ic_vals, index=out.index, dtype="string")
    out["inhibitor_concentration_um"] = pd.Series(conc_vals, index=out.index, dtype="float64")
    out["instrument"] = pd.Series(inst_vals, index=out.index, dtype="string")
    out["acquisition_mode"] = pd.Series(acq_vals, index=out.index, dtype="string")
    out["ms1_resolution_tier"] = pd.Series(tier_vals, index=out.index, dtype="string")
    out["prep_protocol"] = pd.Series(prep_vals, index=out.index, dtype="string")
    out["ip_antibody"] = pd.Series(ab_vals, index=out.index, dtype="string")
    out["search_engine"] = pd.Series(eng_vals, index=out.index, dtype="string")
    out["ms_id_evidence"] = pd.Series(ev_vals, index=out.index, dtype="string")
    out["fragmentation"] = pd.Series(frag_vals, index=out.index, dtype="string")
    out["alkylation_state"] = pd.Series(alk_vals, index=out.index, dtype="string")
    out["fdr_tier"] = pd.Series(fdr_vals, index=out.index, dtype="string")
    out["ion_mobility_mode"] = pd.Series(im_vals, index=out.index, dtype="string")
    out["faims_cv_voltages"] = pd.Series(faims_vals, index=out.index, dtype="string")


_QMS_NON_CONTINUOUS_UNITS: frozenset[str] = frozenset(
    {"psm_count", "fold_change", "log2_fold_change", "unknown"}
)
_QMS_NON_CONTINUOUS_KINDS: frozenset[str] = frozenset(
    {"psm_count", "ratio_to_control", "log2_fold_change"}
)


def _apply_quantitative_ms_lod_defaults(out: pd.DataFrame) -> None:
    """Populate unit-matched primary-source LoD/LLOQ bounds, empirical run floors, and ``lod_basis`` (#1120)."""
    if out.empty:
        return

    registry = load_quantitative_ms_registry()
    status_s = out["value_status"].astype("string").fillna("")
    val_s = pd.to_numeric(out["quantitative_value"], errors="coerce")
    unit_s = out["measurement_unit"].astype("string").fillna("")
    kind_s = out["quantity_kind"].astype("string").fillna("")
    scale_s = out["quantity_scale"].astype("string").fillna("")
    unmeasured = status_s.isin({"unsearched", "failed_qc", "non_numeric"})

    # 1. Preserve cell-level parsed bounds (e.g. '<0.5', '<LLOQ 1.0') first.
    blank_b = out["lod_basis"].eq("")
    cell_lloq = blank_b & out["lloq_value"].notna()
    if cell_lloq.any():
        out.loc[cell_lloq, "lod_basis"] = "reported_lloq"
    blank_b = out["lod_basis"].eq("")
    cell_lod = blank_b & out["lod_value"].notna()
    if cell_lod.any():
        out.loc[cell_lod, "lod_basis"] = "reported_lod"

    # 2. Apply YAML primary-source lod_bounds rules (strictly unit-matched).
    for ds_id in out["dataset_id"].dropna().unique():
        rules = (registry.get(str(ds_id)) or {}).get("lod_bounds") or ()
        if not rules:
            continue
        ds_mask = out["dataset_id"].eq(ds_id) & ~unmeasured
        for rule in rules:
            m = ds_mask & unit_s.eq(str(rule["measurement_unit"]))
            pool_f = str(rule.get("measured_pool") or "").strip()
            if pool_f:
                m &= out["measured_pool"].eq(pool_f)
            pep_f = str(rule.get("peptide") or "").strip().upper()
            if pep_f:
                m &= out["peptide"].eq(pep_f)
            if not m.any():
                continue
            if rule.get("lod_value") is not None:
                m_lod = m & out["lod_value"].isna()
                if m_lod.any():
                    out.loc[m_lod, "lod_value"] = float(rule["lod_value"])
            if rule.get("lloq_value") is not None:
                m_lloq = m & out["lloq_value"].isna()
                if m_lloq.any():
                    out.loc[m_lloq, "lloq_value"] = float(rule["lloq_value"])
            m_b = m & out["lod_basis"].eq("")
            if m_b.any():
                out.loc[m_b, "lod_basis"] = str(rule["lod_basis"])

    # 3. Compute vectorized per-run empirical minimum floor for continuous abundance slices
    #    without a published unit-matched LoD/LLOQ.
    emp_eligible = (
        out["lod_basis"].eq("")
        & out["lod_value"].isna()
        & out["lloq_value"].isna()
        & ~unmeasured
        & ~unit_s.isin(_QMS_NON_CONTINUOUS_UNITS)
        & ~kind_s.isin(_QMS_NON_CONTINUOUS_KINDS)
    )
    if emp_eligible.any():
        is_log = scale_s.isin({"log2", "log10"})
        obs_valid = (
            emp_eligible & status_s.eq("observed") & val_s.notna() & (is_log | (val_s > 0.0))
        )
        if obs_valid.any():
            run_key = out["run_id"].where(out["run_id"].ne(""), out["sample_id"])
            tmp = pd.DataFrame(
                {
                    "dataset_id": out["dataset_id"],
                    "run_key": run_key,
                    "measured_pool": out["measured_pool"],
                    "quantity_kind": kind_s,
                    "measurement_unit": unit_s,
                    "quantity_scale": scale_s,
                    "quantitative_value": val_s,
                },
                index=out.index,
            )
            group_cols = [
                "dataset_id",
                "run_key",
                "measured_pool",
                "quantity_kind",
                "measurement_unit",
                "quantity_scale",
            ]
            run_mins = (
                tmp.loc[obs_valid].groupby(group_cols, sort=False)["quantitative_value"].min()
            )
            keys = pd.MultiIndex.from_frame(tmp.loc[emp_eligible, group_cols])
            mapped = pd.Series(
                keys.map(run_mins.to_dict()),
                index=out.index[emp_eligible],
                dtype="float64",
            )
            has_min = mapped.notna()
            if has_min.any():
                idx_fill = mapped.index[has_min]
                out.loc[idx_fill, "lod_value"] = mapped.loc[idx_fill]
                out.loc[idx_fill, "lod_basis"] = "empirical_run_min"

    # 4. Finalize remaining blank lod_basis deterministically.
    rem = out["lod_basis"].eq("")
    if rem.any():
        is_nd = rem & status_s.isin({"missing", "zero_reported", "below_lod", "below_lloq"})
        out.loc[is_nd, "lod_basis"] = "unreported_not_detected"
        rem = out["lod_basis"].eq("")
        out.loc[rem, "lod_basis"] = "not_applicable"

    # Ensure unmeasured/not_applicable rows never carry stale bounds.
    clear_bounds = out["lod_basis"].isin({"unreported_not_detected", "not_applicable"})
    if clear_bounds.any():
        out.loc[clear_bounds, "lod_value"] = np.nan
        out.loc[clear_bounds, "lloq_value"] = np.nan


def _apply_shotgun_metadata_defaults(out: pd.DataFrame) -> None:
    """Populate deterministic #1154 quantification granularity & transfer provenance defaults."""
    if out.empty:
        return
    registry = load_quantitative_ms_registry()

    qlevel = out["quantification_level"].astype("string").fillna("").str.strip()
    blank_ql = qlevel.eq("")
    if blank_ql.any():
        pool_s = out["measured_pool"].astype("string").fillna("")
        pep_s = out["peptide"].astype("string").fillna("").str.strip()
        pg_mask = blank_ql & pool_s.eq("matched_bulk_proteomics") & pep_s.eq("")
        if pg_mask.any():
            qlevel.loc[pg_mask] = "protein_group"

        for ds_id in out.loc[qlevel.eq(""), "dataset_id"].dropna().unique():
            reg_ql = str((registry.get(str(ds_id)) or {}).get("quantification_level") or "").strip()
            if reg_ql:
                ds_mask = qlevel.eq("") & out["dataset_id"].eq(ds_id)
                if ds_mask.any():
                    qlevel.loc[ds_mask] = reg_ql

        rem = qlevel.eq("")
        if rem.any():
            kind_s = out["quantity_kind"].astype("string").fillna("")
            charge_s = out["precursor_charge"].astype("string").fillna("").str.strip()
            psm_mask = rem & kind_s.eq("psm_count")
            if psm_mask.any():
                qlevel.loc[psm_mask] = "peptide"
            prec_mask = qlevel.eq("") & charge_s.ne("")
            if prec_mask.any():
                qlevel.loc[prec_mask] = "precursor"
            qlevel.loc[qlevel.eq("")] = "unknown"
    out["quantification_level"] = qlevel

    # Project nullable is_match_between_runs from row-level ms_id_evidence first (#1295)
    # so direct MS/MS or explicit MBR row evidence always takes precedence over study defaults.
    project_match_between_runs_flag(out)

    # Populate nullable boolean study defaults only where explicitly declared in YAML.
    for bool_col in ("is_imputed", "is_match_between_runs"):
        ser = _coerce_nullable_bool_series(out[bool_col])
        na_mask = ser.isna()
        if na_mask.any():
            for ds_id in out.loc[na_mask, "dataset_id"].dropna().unique():
                reg_val = (registry.get(str(ds_id)) or {}).get(bool_col)
                if isinstance(reg_val, bool):
                    fill_mask = ser.isna() & out["dataset_id"].eq(ds_id)
                    if fill_mask.any():
                        ser.loc[fill_mask] = reg_val
        out[bool_col] = ser

    # Backfill n_supporting_psms on psm_count rows where exact non-negative integer count is known.
    psm_na = out["n_supporting_psms"].isna()
    if psm_na.any():
        is_psm = (
            psm_na
            & out["quantity_kind"].astype("string").eq("psm_count")
            & out["value_status"].astype("string").isin({"observed", "zero_reported"})
            & out["quantitative_value"].notna()
        )
        if is_psm.any():
            vals = out.loc[is_psm, "quantitative_value"].to_numpy(dtype="float64")
            exact_nonneg = np.isfinite(vals) & (vals >= 0.0) & (vals == np.floor(vals))
            if exact_nonneg.any():
                fill_idx = out.index[is_psm][exact_nonneg]
                out.loc[fill_idx, "n_supporting_psms"] = pd.Series(
                    vals[exact_nonneg].astype("int64"), index=fill_idx, dtype="Int64"
                )


def project_match_between_runs_flag(out: pd.DataFrame) -> None:
    """Project nullable ``is_match_between_runs`` consistently from ``ms_id_evidence`` (#1295).

    Preserves explicit booleans and keeps ``is_imputed`` strictly separate:
    - ``ms_id_evidence == "match_between_runs"`` -> ``True``
    - ``ms_id_evidence in {"msms", "dia_library"}`` -> ``False``
    - ``unreported``, ``msms_and_mbr``, or blank -> stays ``<NA>`` (unknown)
    """
    if out.empty or "ms_id_evidence" not in out.columns:
        return
    if "is_match_between_runs" not in out.columns:
        out["is_match_between_runs"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    ser = _coerce_nullable_bool_series(out["is_match_between_runs"])
    na_mask = ser.isna()
    if na_mask.any():
        ev = out["ms_id_evidence"].astype("string").fillna("").str.strip().str.lower()
        fill_true = na_mask & ev.isin({"match_between_runs", "mbr"})
        if fill_true.any():
            ser.loc[fill_true] = True
        fill_false = na_mask & ev.isin({"msms", "dia_library"})
        if fill_false.any():
            ser.loc[fill_false] = False
    out["is_match_between_runs"] = ser


def derive_quant_metric(
    *,
    quantity_kind: str = "",
    measurement_unit: str = "",
    quantification_method: str = "",
    acquisition_mode: str = "",
    normalization_method: str = "",
) -> str:
    """Derive standardized #1183 ``quant_metric`` from measurement & acquisition metadata."""
    qk = str(quantity_kind or "").strip().lower()
    mu = str(measurement_unit or "").strip().lower()
    qm = str(quantification_method or "").strip().lower()
    acq = str(acquisition_mode or "").strip().lower()
    norm = str(normalization_method or "").strip().lower()

    if qk == "psm_count" or mu == "psm_count":
        return "psm_count"
    if qk == "copies_per_cell" or mu == "copies_per_cell":
        return "copies_per_cell"
    if mu == "fmol":
        return "absolute_fmol"
    if qk == "tmt_intensity" or mu == "tmt_reporter_intensity":
        return "tmt_reporter"
    if qk in {"ratio_to_control", "log2_fold_change"} or mu in {
        "fold_change",
        "log2_fold_change",
    }:
        return "ratio_or_fold_change"
    if any(tok in qm for tok in ("surequant", "mrm", "prm", "srm", "skyline")) or acq in {
        "prm",
        "srm",
        "mrm",
        "surequant",
    }:
        return "targeted_transition_area"
    if acq in {"dia", "dia-pasef"} or ("dia" in qm and "dda" not in qm):
        if "fragment" in qm or "ms2" in qm:
            return "dia_fragment_area"
        return "dia_precursor_quantity"
    if (
        "maxlfq" in qm
        or "maxlfq" in norm
        or (qk == "lfq_intensity" and ("ionquant" in qm or "maxquant" in qm))
    ):
        return "maxlfq"
    if qk == "lfq_intensity" or "lfq" in qm:
        return "lfq"
    if qk == "area" or mu == "peak_area":
        return "ms1_area"
    if qk in {"intensity", "abundance"} or mu in {"arbitrary_intensity", "relative_abundance"}:
        return "ms1_intensity"
    return "unknown"


def derive_quant_evidence_type(
    *,
    value_status: str = "",
    is_imputed: object = None,
    is_match_between_runs: object = None,
    ms_id_evidence: str = "",
    acquisition_mode: str = "",
    quantification_method: str = "",
) -> str:
    """Derive standardized #1183 ``quant_evidence_type`` without conflating missing/MBR/MS2."""
    vs = str(value_status or "").strip().lower()
    if vs in {"missing", "below_lod", "below_lloq", "unsearched", "failed_qc", "non_numeric"}:
        return "unobserved"
    if is_imputed is True:
        return "imputed"
    ev = str(ms_id_evidence or "").strip().lower()
    if is_match_between_runs is True or ev in {"mbr", "match_between_runs"}:
        return "mbr_transfer"
    acq = str(acquisition_mode or "").strip().lower()
    qm = str(quantification_method or "").strip().lower()
    if acq in {"dia", "dia-pasef"} or ("dia" in qm and "dda" not in qm) or ev == "dia_library":
        return "dia_library_match"
    if acq in {"prm", "srm", "mrm", "surequant", "tomahaq"} or any(
        tok in qm for tok in ("surequant", "mrm", "prm", "srm", "tomahaq", "skyline")
    ):
        return "targeted_transition"
    if ev in {"msms", "msms_and_mbr"}:
        return "msms_direct"
    return "unknown"


def _apply_deconvolution_metadata_defaults(out: pd.DataFrame) -> None:
    """Vectorized population of #1183 ``quant_metric`` and ``quant_evidence_type`` defaults."""
    if out.empty:
        return
    kind_col = "quantity_kind" if "quantity_kind" in out.columns else "measurement_kind"
    if "quant_metric" not in out.columns:
        out["quant_metric"] = pd.Series("", index=out.index, dtype="string")
    if "quant_evidence_type" not in out.columns:
        out["quant_evidence_type"] = pd.Series("", index=out.index, dtype="string")

    qm_s = out["quant_metric"].astype("string").fillna("").str.strip()
    blank_qm = qm_s.eq("")
    if blank_qm.any():
        idx_b = out.index[blank_qm]
        qk_s = (
            out.loc[idx_b, kind_col].astype("string").fillna("")
            if kind_col in out.columns
            else pd.Series("", index=idx_b, dtype="string")
        )
        mu_s = (
            out.loc[idx_b, "measurement_unit"].astype("string").fillna("")
            if "measurement_unit" in out.columns
            else pd.Series("", index=idx_b, dtype="string")
        )
        qm_in_s = (
            out.loc[idx_b, "quantification_method"].astype("string").fillna("")
            if "quantification_method" in out.columns
            else pd.Series("", index=idx_b, dtype="string")
        )
        acq_s = (
            out.loc[idx_b, "acquisition_mode"].astype("string").fillna("")
            if "acquisition_mode" in out.columns
            else pd.Series("", index=idx_b, dtype="string")
        )
        norm_s = (
            out.loc[idx_b, "normalization_method"].astype("string").fillna("")
            if "normalization_method" in out.columns
            else pd.Series("", index=idx_b, dtype="string")
        )
        packed = qk_s + "\x1f" + mu_s + "\x1f" + qm_in_s + "\x1f" + acq_s + "\x1f" + norm_s
        codes, uniques = pd.factorize(packed, sort=False)
        derived = np.empty(len(uniques), dtype=object)
        for u_idx, token in enumerate(uniques.tolist()):
            qk, mu, qm, acq, norm = str(token).split("\x1f")
            derived[u_idx] = derive_quant_metric(
                quantity_kind=qk,
                measurement_unit=mu,
                quantification_method=qm,
                acquisition_mode=acq,
                normalization_method=norm,
            )
        qm_s.loc[idx_b] = pd.Series(derived[codes], index=idx_b, dtype="string")
    out["quant_metric"] = qm_s

    qe_s = out["quant_evidence_type"].astype("string").fillna("").str.strip()
    blank_qe = qe_s.eq("")
    if blank_qe.any():
        idx_e = out.index[blank_qe]
        imp_s = (
            _coerce_nullable_bool_series(out.loc[idx_e, "is_imputed"]).astype("string").fillna("")
            if "is_imputed" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        mbr_s = (
            _coerce_nullable_bool_series(out.loc[idx_e, "is_match_between_runs"])
            .astype("string")
            .fillna("")
            if "is_match_between_runs" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        vs_s = (
            out.loc[idx_e, "value_status"].astype("string").fillna("")
            if "value_status" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        ev_s = (
            out.loc[idx_e, "ms_id_evidence"].astype("string").fillna("")
            if "ms_id_evidence" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        acq_e = (
            out.loc[idx_e, "acquisition_mode"].astype("string").fillna("")
            if "acquisition_mode" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        qm_e = (
            out.loc[idx_e, "quantification_method"].astype("string").fillna("")
            if "quantification_method" in out.columns
            else pd.Series("", index=idx_e, dtype="string")
        )
        packed_ev = (
            vs_s + "\x1f" + imp_s + "\x1f" + mbr_s + "\x1f" + ev_s + "\x1f" + acq_e + "\x1f" + qm_e
        )
        ev_codes, ev_uniques = pd.factorize(packed_ev, sort=False)
        ev_derived = np.empty(len(ev_uniques), dtype=object)
        for u_idx, token in enumerate(ev_uniques.tolist()):
            vs, imp, mbr, ev, acq, qm = str(token).split("\x1f")
            ev_derived[u_idx] = derive_quant_evidence_type(
                value_status=vs,
                is_imputed=True if imp == "True" else (False if imp == "False" else None),
                is_match_between_runs=True
                if mbr == "True"
                else (False if mbr == "False" else None),
                ms_id_evidence=ev,
                acquisition_mode=acq,
                quantification_method=qm,
            )
        qe_s.loc[idx_e] = pd.Series(ev_derived[ev_codes], index=idx_e, dtype="string")
    out["quant_evidence_type"] = qe_s


_SAMPLE_COVARIATE_BACKFILL_COLS: tuple[str, ...] = (
    "fragmentation",
    "alkylation_state",
    "fdr_tier",
    "ion_mobility_mode",
    "faims_cv_voltages",
)
_COVARIATE_UNKNOWN_SENTINELS: frozenset[str] = frozenset({"", "unknown"})


def _apply_v5_ms_covariate_defaults(out: pd.DataFrame) -> None:
    """Populate #1272 MS covariates from ``quantitative_ms.yaml`` + PMID overrides on pre-v5 chunks."""
    if out.empty:
        return
    for col in _SAMPLE_COVARIATE_BACKFILL_COLS:
        if col not in out.columns:
            default_val = (
                "unknown" if col in {"alkylation_state", "fdr_tier", "ion_mobility_mode"} else ""
            )
            out[col] = pd.Series(default_val, index=out.index, dtype="string")

    # Fast exit if all 5 MS covariate columns are already populated with known values.
    cur_series: dict[str, pd.Series] = {}
    needs_map: dict[str, pd.Series] = {}
    any_needs = False
    for col in _SAMPLE_COVARIATE_BACKFILL_COLS:
        cur = out[col].astype("string").fillna("").str.strip()
        is_enum = col in {"alkylation_state", "fdr_tier", "ion_mobility_mode"}
        needs = cur.isin(_COVARIATE_UNKNOWN_SENTINELS) if is_enum else cur.eq("")
        cur_series[col] = cur
        needs_map[col] = needs
        if needs.any():
            any_needs = True
    if not any_needs:
        return

    registry = load_quantitative_ms_registry()
    ds_s = (
        out["dataset_id"].astype("string").fillna("").str.strip()
        if "dataset_id" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    pool_s = (
        out["measured_pool"].astype("string").fillna("").str.strip()
        if "measured_pool" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    cond_s = (
        out["condition_id"].astype("string").fillna("").str.strip()
        if "condition_id" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    pmid_s = (
        pd.to_numeric(out["pmid"], errors="coerce").astype("Int64").astype("string").fillna("")
        if "pmid" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    inst_s = (
        out["instrument"].astype("string").fillna("").str.strip()
        if "instrument" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    acq_s = (
        out["acquisition_mode"].astype("string").fillna("").str.strip()
        if "acquisition_mode" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )

    packed = (
        ds_s
        + "\x1f"
        + pool_s
        + "\x1f"
        + cond_s
        + "\x1f"
        + pmid_s
        + "\x1f"
        + inst_s
        + "\x1f"
        + acq_s
    )
    codes, uniques = pd.factorize(packed, sort=False)
    n_u = len(uniques)
    col_tables = [np.empty(n_u, dtype=object) for _ in _SAMPLE_COVARIATE_BACKFILL_COLS]
    ms_cache: dict[int, dict[str, Any]] = {}
    for u_idx, token in enumerate(uniques.tolist()):
        u_ds, u_pool, u_cond, u_pmid, u_inst, u_acq = str(token).split("\x1f")
        entry = registry.get(u_ds, {})
        pool_ov = (entry.get("pool_overrides") or {}).get(u_pool, {})
        arm_ov = (entry.get("arm_metadata") or {}).get(u_cond, {})
        ms_fb: dict[str, Any] = {}
        if u_pmid:
            p_int = int(u_pmid)
            if p_int not in ms_cache:
                ms_cache[p_int] = lookup_pmid_ms_acquisition(p_int)
            ms_fb = ms_cache[p_int]

        frag = str(
            arm_ov.get("fragmentation")
            or pool_ov.get("fragmentation")
            or entry.get("fragmentation")
            or ms_fb.get("fragmentation")
            or ""
        )
        raw_alk = (
            arm_ov.get("alkylation_state")
            or pool_ov.get("alkylation_state")
            or entry.get("alkylation_state")
            or ms_fb.get("alkylation_state")
            or ""
        )
        alk = (
            classify_alkylation_state(
                arm_ov.get("search_modifications")
                or pool_ov.get("search_modifications")
                or entry.get("search_modifications")
                or ms_fb.get("search_modifications"),
                explicit_state=str(raw_alk) if raw_alk else None,
            )
            or "unknown"
        )
        raw_fdr_tier = str(
            arm_ov.get("fdr_tier")
            or pool_ov.get("fdr_tier")
            or entry.get("fdr_tier")
            or ms_fb.get("fdr_tier")
            or ""
        ).strip()
        if raw_fdr_tier and raw_fdr_tier in FDR_TIER_VALUES:
            fdr_tier = raw_fdr_tier
        else:
            raw_fdr = (
                arm_ov.get("fdr") or pool_ov.get("fdr") or entry.get("fdr") or ms_fb.get("fdr")
            )
            _, _, fdr_tier, _ = parse_fdr_metadata(str(raw_fdr) if raw_fdr is not None else None)
        faims_cv = str(
            arm_ov.get("faims_cv_voltages")
            or pool_ov.get("faims_cv_voltages")
            or entry.get("faims_cv_voltages")
            or ms_fb.get("faims_cv_voltages")
            or ""
        ).strip()
        raw_im = (
            arm_ov.get("ion_mobility_mode")
            or pool_ov.get("ion_mobility_mode")
            or entry.get("ion_mobility_mode")
            or ms_fb.get("ion_mobility_mode")
            or ""
        )
        im_mode = classify_ion_mobility_mode(
            u_inst or str(entry.get("instrument") or ms_fb.get("instrument") or ""),
            u_acq or str(entry.get("acquisition_mode") or ms_fb.get("acquisition_mode") or ""),
            explicit_mode=str(raw_im) if raw_im else None,
            faims_cv_voltages=faims_cv,
        )
        col_tables[0][u_idx] = frag
        col_tables[1][u_idx] = alk
        col_tables[2][u_idx] = fdr_tier
        col_tables[3][u_idx] = im_mode
        col_tables[4][u_idx] = faims_cv

    for col_idx, col in enumerate(_SAMPLE_COVARIATE_BACKFILL_COLS):
        cur = cur_series[col]
        needs = needs_map[col]
        is_enum = col in {"alkylation_state", "fdr_tier", "ion_mobility_mode"}
        if needs.any():
            needs_pos = np.flatnonzero(needs.to_numpy(dtype=bool))
            mapped = pd.Series(
                col_tables[col_idx][codes[needs_pos]],
                index=out.index[needs_pos],
                dtype="string",
            )
            valid_fill = ~mapped.isin(_COVARIATE_UNKNOWN_SENTINELS) if is_enum else mapped.ne("")
            if valid_fill.any():
                idx_fill = mapped.index[valid_fill]
                cur.loc[idx_fill] = mapped.loc[idx_fill]
        if is_enum:
            cur = cur.where(cur.ne(""), "unknown")
        out[col] = cur


def backfill_quantitative_ms_sample_covariates(
    qms_df: pd.DataFrame,
    samples_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Backfill blank/unknown MS covariates on ``quantitative_ms`` from ``samples.parquet`` (#1272).

    First joins via canonical ``ms_sample_id -> samples.sample_id``, then falls back
    for still-blank/unknown cells to unambiguous single-value PMID-level consensus
    across ``samples_df`` (never arbitrarily picks among conflicting sample values).
    """
    if qms_df.empty or samples_df is None or samples_df.empty:
        return qms_df
    if "sample_id" not in samples_df.columns:
        return qms_df

    out = qms_df
    avail_cols = [c for c in _SAMPLE_COVARIATE_BACKFILL_COLS if c in samples_df.columns]
    if not avail_cols:
        return out

    # Ensure target columns exist on qms_df
    for col in _SAMPLE_COVARIATE_BACKFILL_COLS:
        if col not in out.columns:
            default_val = (
                "unknown" if col in {"alkylation_state", "fdr_tier", "ion_mobility_mode"} else ""
            )
            out[col] = pd.Series(default_val, index=out.index, dtype="string")

    s_dedup = samples_df.drop_duplicates(subset=["sample_id"])
    sid_index = s_dedup["sample_id"].astype("string").fillna("").str.strip()
    has_ms_sid = "ms_sample_id" in out.columns
    ms_sid_s = (
        out["ms_sample_id"].astype("string").fillna("").str.strip()
        if has_ms_sid
        else pd.Series("", index=out.index, dtype="string")
    )
    linked_mask = ms_sid_s.ne("")

    has_pmid = "pmid" in out.columns and "pmid" in samples_df.columns
    qms_pmids = pd.to_numeric(out["pmid"], errors="coerce") if has_pmid else None
    samp_pmids = pd.to_numeric(s_dedup["pmid"], errors="coerce") if has_pmid else None

    for col in avail_cols:
        cur = out[col].astype("string").fillna("").str.strip()
        is_enum = col in {"alkylation_state", "fdr_tier", "ion_mobility_mode"}
        needs = cur.isin(_COVARIATE_UNKNOWN_SENTINELS) if is_enum else cur.eq("")
        if not needs.any():
            continue
        s_vals = s_dedup[col].astype("string").fillna("").str.strip()
        s_valid = ~s_vals.isin(_COVARIATE_UNKNOWN_SENTINELS) if is_enum else s_vals.ne("")
        if not s_valid.any():
            continue

        # 1. Exact ms_sample_id join
        if linked_mask.any():
            sid_map = dict(
                zip(sid_index.loc[s_valid].tolist(), s_vals.loc[s_valid].tolist(), strict=True)
            )
            if sid_map:
                cand_mask = needs & linked_mask
                mapped = ms_sid_s.loc[cand_mask].map(sid_map)
                hit = mapped.notna()
                if hit.any():
                    hit_idx = mapped.index[hit]
                    cur.loc[hit_idx] = mapped.loc[hit_idx].astype("string")
                    needs = cur.isin(_COVARIATE_UNKNOWN_SENTINELS) if is_enum else cur.eq("")

        # 2. Unambiguous single-value PMID-level consensus fallback
        if needs.any() and has_pmid and qms_pmids is not None and samp_pmids is not None:
            pmid_sets: dict[int, set[str]] = {}
            for p_raw, v_str in zip(
                samp_pmids.loc[s_valid].tolist(), s_vals.loc[s_valid].tolist(), strict=True
            ):
                if pd.isna(p_raw):
                    continue
                pmid_sets.setdefault(int(p_raw), set()).add(v_str)
            unambig_pmid_map = {p: next(iter(vs)) for p, vs in pmid_sets.items() if len(vs) == 1}
            if unambig_pmid_map:
                cand_mask = needs & qms_pmids.notna()
                if cand_mask.any():
                    mapped_p = qms_pmids.loc[cand_mask].astype("int64").map(unambig_pmid_map)
                    hit_p = mapped_p.notna()
                    if hit_p.any():
                        hit_idx = mapped_p.index[hit_p]
                        cur.loc[hit_idx] = mapped_p.loc[hit_idx].astype("string")

        out[col] = cur

    # Keep ion_mobility_mode synchronized if FAIMS CV voltages were backfilled.
    if "faims_cv_voltages" in out.columns and "ion_mobility_mode" in out.columns:
        has_faims_cv = out["faims_cv_voltages"].astype("string").fillna("").str.strip().ne("")
        im_unk = out["ion_mobility_mode"].astype("string").fillna("").isin({"", "unknown"})
        fix_faims = has_faims_cv & im_unk
        if fix_faims.any():
            out.loc[fix_faims, "ion_mobility_mode"] = "FAIMS"

    return out


_RUN_META_FIELDS: tuple[str, ...] = (
    "pmid",
    "study_id",
    "study_label",
    "run_id",
    "sample_id",
    "sample_label",
    "ms_sample_id",
    "condition_id",
    "control_condition_id",
    "mhc_class",
    "mhc_species",
    "mhc_allele_set",
    "processing_pathway",
    "instrument",
    "acquisition_mode",
    "fragmentation",
    "alkylation_state",
    "fdr_tier",
    "ion_mobility_mode",
    "faims_cv_voltages",
    "search_engine",
    "quantification_method",
    "quantification_level",
    "normalization_method",
    "split_partition",
)


class QuantitativeMsRunStatsAccumulator:
    """Streaming per-run empirical LoD & quantile accumulator for ``quantitative_ms`` (#1183).

    Groups strictly by ``(dataset_id, run_key, measured_pool, measurement_kind,
    measurement_unit, quantity_scale, quant_metric)`` so runs with distinct scales
    or metrics are never mixed inside one ranking / LoD group.
    """

    def __init__(self) -> None:
        self._meta: dict[tuple[str, ...], dict[str, Any]] = {}
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._peptides: dict[tuple[str, ...], set[str]] = {}
        self._values: dict[tuple[str, ...], list[np.ndarray]] = {}
        self._reported_lod: dict[tuple[str, ...], float] = {}
        self._reported_lloq: dict[tuple[str, ...], float] = {}

    def update(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        val_col = "measurement_value" if "measurement_value" in df.columns else "quantitative_value"
        kind_col = "measurement_kind" if "measurement_kind" in df.columns else "quantity_kind"

        run_id_s = (
            df["run_id"].astype("string").fillna("").str.strip()
            if "run_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        sample_id_s = (
            df["sample_id"].astype("string").fillna("").str.strip()
            if "sample_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        run_key_s = run_id_s.where(run_id_s.ne(""), sample_id_s)

        ds_s = (
            df["dataset_id"].astype("string").fillna("").str.strip()
            if "dataset_id" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        pool_s = (
            df["measured_pool"].astype("string").fillna("").str.strip()
            if "measured_pool" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        kind_s = (
            df[kind_col].astype("string").fillna("").str.strip()
            if kind_col in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        unit_s = (
            df["measurement_unit"].astype("string").fillna("").str.strip()
            if "measurement_unit" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        scale_s = (
            df["quantity_scale"].astype("string").fillna("").str.strip()
            if "quantity_scale" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        if "quant_metric" in df.columns:
            qmet_s = df["quant_metric"].astype("string").fillna("").str.strip()
            qmet_s = qmet_s.where(qmet_s.ne(""), "unknown")
        else:
            qmet_s = pd.Series("unknown", index=df.index, dtype="string")

        status_s = (
            df["value_status"].astype("string").fillna("").str.strip()
            if "value_status" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        vals = (
            pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=np.float64)
            if val_col in df.columns
            else np.full(len(df), np.nan, dtype=np.float64)
        )
        is_log = scale_s.isin({"log2", "log10"}).to_numpy(dtype=bool)
        is_obs_status = status_s.eq("observed").to_numpy(dtype=bool)
        finite_val = np.isfinite(vals)
        is_detected = is_obs_status & finite_val & (is_log | (vals > 0.0))
        is_missing = status_s.eq("missing").to_numpy(dtype=bool)
        is_zero = status_s.eq("zero_reported").to_numpy(dtype=bool)
        is_censored = status_s.isin({"below_lod", "below_lloq"}).to_numpy(dtype=bool)
        is_imp = (
            _coerce_nullable_bool_series(df["is_imputed"]).fillna(False).to_numpy(dtype=bool)
            if "is_imputed" in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        is_mbr = (
            _coerce_nullable_bool_series(df["is_match_between_runs"])
            .fillna(False)
            .to_numpy(dtype=bool)
            if "is_match_between_runs" in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        pep_arr = (
            df["peptide"].astype("string").fillna("").str.strip().to_numpy(dtype=object)
            if "peptide" in df.columns
            else np.full(len(df), "", dtype=object)
        )
        lod_basis_s = (
            df["lod_basis"].astype("string").fillna("").str.strip()
            if "lod_basis" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        lod_vals = (
            pd.to_numeric(df["lod_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "lod_value" in df.columns
            else np.full(len(df), np.nan, dtype=np.float64)
        )
        lloq_vals = (
            pd.to_numeric(df["lloq_value"], errors="coerce").to_numpy(dtype=np.float64)
            if "lloq_value" in df.columns
            else np.full(len(df), np.nan, dtype=np.float64)
        )
        is_rep_lod = lod_basis_s.eq("reported_lod").to_numpy(dtype=bool) & np.isfinite(lod_vals)
        is_rep_lloq = lod_basis_s.eq("reported_lloq").to_numpy(dtype=bool) & np.isfinite(lloq_vals)

        key_df = pd.DataFrame(
            {
                "dataset_id": ds_s.to_numpy(dtype=object),
                "run_key": run_key_s.to_numpy(dtype=object),
                "measured_pool": pool_s.to_numpy(dtype=object),
                "measurement_kind": kind_s.to_numpy(dtype=object),
                "measurement_unit": unit_s.to_numpy(dtype=object),
                "quantity_scale": scale_s.to_numpy(dtype=object),
                "quant_metric": qmet_s.to_numpy(dtype=object),
            }
        )
        grouped = key_df.groupby(
            [
                "dataset_id",
                "run_key",
                "measured_pool",
                "measurement_kind",
                "measurement_unit",
                "quantity_scale",
                "quant_metric",
            ],
            sort=False,
        ).indices

        meta_arrays: dict[str, np.ndarray] = {}
        for mf in _RUN_META_FIELDS:
            if mf in df.columns:
                if mf == "pmid":
                    meta_arrays[mf] = df[mf].to_numpy(dtype=object)
                else:
                    meta_arrays[mf] = (
                        df[mf].astype("string").fillna("").str.strip().to_numpy(dtype=object)
                    )

        for key_tuple, raw_pos in grouped.items():
            pos = np.asarray(raw_pos, dtype=np.intp)
            key = (
                tuple(str(k) for k in key_tuple)
                if isinstance(key_tuple, tuple)
                else (str(key_tuple),)
            )
            if key not in self._counts:
                # [n_rows, n_detected, n_missing, n_zero_reported, n_censored, n_imputed, n_mbr]
                self._counts[key] = [0, 0, 0, 0, 0, 0, 0]
                self._peptides[key] = set()
                self._values[key] = []
                first_idx = int(pos[0])
                m_dict: dict[str, Any] = {}
                for mf in _RUN_META_FIELDS:
                    if mf in meta_arrays:
                        v = meta_arrays[mf][first_idx]
                        if mf == "pmid":
                            m_dict[mf] = pd.NA if pd.isna(v) else int(v)
                        else:
                            m_dict[mf] = str(v)
                    else:
                        m_dict[mf] = pd.NA if mf == "pmid" else ""
                self._meta[key] = m_dict
            else:
                m_dict = self._meta[key]
                first_idx = int(pos[0])
                for mf in _RUN_META_FIELDS:
                    if mf in meta_arrays and mf != "pmid" and not m_dict[mf]:
                        cand = str(meta_arrays[mf][first_idx])
                        if cand:
                            m_dict[mf] = cand

            cnt = self._counts[key]
            det_sub = is_detected[pos]
            cnt[0] += len(pos)
            n_det = int(det_sub.sum())
            cnt[1] += n_det
            cnt[2] += int(is_missing[pos].sum())
            cnt[3] += int(is_zero[pos].sum())
            cnt[4] += int(is_censored[pos].sum())
            cnt[5] += int(is_imp[pos].sum())
            cnt[6] += int(is_mbr[pos].sum())

            if n_det > 0:
                det_pos = pos[det_sub]
                self._values[key].append(vals[det_pos].copy())
                pep_set = self._peptides[key]
                for p in pep_arr[det_pos]:
                    if p:
                        pep_set.add(sys.intern(str(p)))

            rep_lod_sub = is_rep_lod[pos]
            if rep_lod_sub.any():
                min_lod = float(np.min(lod_vals[pos[rep_lod_sub]]))
                prev = self._reported_lod.get(key)
                if prev is None or min_lod < prev:
                    self._reported_lod[key] = min_lod

            rep_lloq_sub = is_rep_lloq[pos]
            if rep_lloq_sub.any():
                min_lloq = float(np.min(lloq_vals[pos[rep_lloq_sub]]))
                prev_q = self._reported_lloq.get(key)
                if prev_q is None or min_lloq < prev_q:
                    self._reported_lloq[key] = min_lloq

    def to_frame(self) -> pd.DataFrame:
        """Materialize canonical sorted ``quantitative_ms_runs`` DataFrame."""
        if not self._counts:
            data: dict[str, Any] = {}
            int_cols = {
                "pmid",
                "n_rows",
                "n_detected",
                "n_peptides_detected",
                "n_missing",
                "n_zero_reported",
                "n_censored",
                "n_imputed",
                "n_mbr_rows",
            }
            flt_cols = {
                "reported_lod",
                "reported_lloq",
                "empirical_run_min",
                "p01",
                "p05",
                "p10",
                "p25",
                "p50",
                "p75",
                "p90",
                "p99",
                "max_observed",
                "effective_lod",
                "dynamic_range_log10",
            }
            for col in QUANTITATIVE_MS_RUN_COLUMNS:
                if col in int_cols:
                    data[col] = pd.Series(dtype="Int64")
                elif col in flt_cols:
                    data[col] = pd.Series(dtype="float64")
                else:
                    data[col] = pd.Series(dtype="string")
            return pd.DataFrame(data)

        rows: list[dict[str, Any]] = []
        quantile_probs = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
        for key in sorted(self._counts):
            ds_id, run_key, pool, m_kind, m_unit, q_scale, q_metric = key
            cnt = self._counts[key]
            m = self._meta[key]
            rep_lod = self._reported_lod.get(key, math.nan)
            rep_lloq = self._reported_lloq.get(key, math.nan)

            val_chunks = self._values[key]
            if val_chunks:
                arr = np.concatenate(val_chunks) if len(val_chunks) > 1 else val_chunks[0]
                emp_min = float(np.min(arr))
                max_obs = float(np.max(arr))
                p01, p05, p10, p25, p50, p75, p90, p99 = (
                    float(q) for q in np.quantile(arr, quantile_probs)
                )
            else:
                emp_min = max_obs = p01 = p05 = p10 = p25 = p50 = p75 = p90 = p99 = math.nan

            if math.isfinite(rep_lod):
                eff_lod = rep_lod
                eff_basis = "reported_lod"
            elif math.isfinite(rep_lloq):
                eff_lod = rep_lloq
                eff_basis = "reported_lloq"
            elif math.isfinite(emp_min):
                eff_lod = emp_min
                eff_basis = "empirical_run_min"
            else:
                eff_lod = math.nan
                eff_basis = "unavailable"

            dyn_range = math.nan
            if cnt[1] >= 2 and math.isfinite(p01) and math.isfinite(max_obs):
                if q_scale == "log2":
                    dyn_range = (max_obs - p01) * math.log10(2.0)
                elif q_scale == "log10":
                    dyn_range = max_obs - p01
                elif p01 > 0.0 and max_obs > 0.0:
                    dyn_range = math.log10(max_obs / p01)

            row: dict[str, Any] = {
                "dataset_id": ds_id,
                "pmid": m["pmid"],
                "study_id": m["study_id"]
                or (f"pmid:{m['pmid']}" if not pd.isna(m["pmid"]) else f"dataset:{ds_id}"),
                "study_label": m["study_label"],
                "run_key": run_key,
                "run_id": m["run_id"],
                "sample_id": m["sample_id"],
                "sample_label": m["sample_label"],
                "ms_sample_id": m["ms_sample_id"],
                "condition_id": m["condition_id"],
                "control_condition_id": m["control_condition_id"],
                "mhc_class": m["mhc_class"],
                "mhc_species": m["mhc_species"],
                "mhc_allele_set": m["mhc_allele_set"],
                "measured_pool": pool,
                "processing_pathway": m["processing_pathway"],
                "instrument": m["instrument"],
                "acquisition_mode": m["acquisition_mode"],
                "fragmentation": m["fragmentation"],
                "alkylation_state": m["alkylation_state"] or "unknown",
                "fdr_tier": m["fdr_tier"] or "unknown",
                "ion_mobility_mode": m["ion_mobility_mode"] or "unknown",
                "faims_cv_voltages": m["faims_cv_voltages"],
                "search_engine": m["search_engine"],
                "quantification_method": m["quantification_method"],
                "quantification_level": m["quantification_level"] or "unknown",
                "measurement_kind": m_kind,
                "measurement_unit": m_unit,
                "quantity_scale": q_scale,
                "normalization_method": m["normalization_method"],
                "quant_metric": q_metric,
                "split_partition": m["split_partition"],
                "n_rows": cnt[0],
                "n_detected": cnt[1],
                "n_peptides_detected": len(self._peptides[key]),
                "n_missing": cnt[2],
                "n_zero_reported": cnt[3],
                "n_censored": cnt[4],
                "n_imputed": cnt[5],
                "n_mbr_rows": cnt[6],
                "reported_lod": rep_lod,
                "reported_lloq": rep_lloq,
                "empirical_run_min": emp_min,
                "p01": p01,
                "p05": p05,
                "p10": p10,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
                "p99": p99,
                "max_observed": max_obs,
                "effective_lod": eff_lod,
                "effective_lod_basis": eff_basis,
                "dynamic_range_log10": dyn_range,
            }
            rows.append(row)

        out = pd.DataFrame(rows, columns=list(QUANTITATIVE_MS_RUN_COLUMNS))
        for col in (
            "pmid",
            "n_rows",
            "n_detected",
            "n_peptides_detected",
            "n_missing",
            "n_zero_reported",
            "n_censored",
            "n_imputed",
            "n_mbr_rows",
        ):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        for col in (
            "reported_lod",
            "reported_lloq",
            "empirical_run_min",
            "p01",
            "p05",
            "p10",
            "p25",
            "p50",
            "p75",
            "p90",
            "p99",
            "max_observed",
            "effective_lod",
            "dynamic_range_log10",
        ):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        for col in QUANTITATIVE_MS_RUN_COLUMNS:
            if col not in {
                "pmid",
                "n_rows",
                "n_detected",
                "n_peptides_detected",
                "n_missing",
                "n_zero_reported",
                "n_censored",
                "n_imputed",
                "n_mbr_rows",
                "reported_lod",
                "reported_lloq",
                "empirical_run_min",
                "p01",
                "p05",
                "p10",
                "p25",
                "p50",
                "p75",
                "p90",
                "p99",
                "max_observed",
                "effective_lod",
                "dynamic_range_log10",
            }:
                out[col] = out[col].astype("string").fillna("")
        return out


def summarize_quantitative_ms_runs(qms_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-run empirical LoD and distribution quantile summary table (#1183)."""
    acc = QuantitativeMsRunStatsAccumulator()
    acc.update(qms_df)
    return acc.to_frame()


_NON_LINKABLE_POOLS: frozenset[str] = frozenset(
    {
        "matched_bulk_proteomics",
        "mapp_capture_control",
        "proteasome_associated_peptides",
        "native_extracellular_lymph_peptides",
        "iso18_direct_spike_calibration",
        "iso18_hipmhc_calibration",
        "surequant_internal_standard_transition",
        "hla_class_i_elution_differential_contrast",
        "hla_class_ii_elution_differential_contrast",
    }
)


def resolve_quantitative_ms_sample_links(
    qms_df: pd.DataFrame,
    samples_df: pd.DataFrame,
) -> pd.Series:
    """Deterministically map MHC-eluted quantitative MS arms to canonical ``samples.sample_id`` (#1154).

    Never fabricates or arbitrarily picks among ambiguous sample candidates: a link is emitted
    only when an MHC-eluted row matches **exactly one** row in ``samples_df`` by:
      1. ``(pmid, mhc_class, condition_id)``
      2. ``(pmid, mhc_class, attributed_sample_label.lower())`` vs ``sample_label.lower()``
      3. ``(pmid, mhc_class, sample_label.lower())`` vs ``sample_label.lower()``

    Pre-populated non-empty ``ms_sample_id`` values on ``qms_df`` are preserved verbatim so
    downstream referential-integrity audits catch stale or orphan explicit IDs.
    """
    if qms_df.empty:
        return pd.Series(dtype="string")

    existing = (
        qms_df["ms_sample_id"].astype("string").fillna("").str.strip()
        if "ms_sample_id" in qms_df.columns
        else pd.Series("", index=qms_df.index, dtype="string")
    )
    if (
        samples_df.empty
        or "sample_id" not in samples_df.columns
        or "pmid" not in samples_df.columns
    ):
        return existing

    # Build strict 1-to-1 lookup indices on samples_df.
    from .bundle_tables import format_allele_set, parse_allele_set
    from .curation import canonicalize_mhc_allele_set

    def _norm_aset(raw_val: object) -> str:
        s = canonicalize_mhc_allele_set(raw_val)
        return format_allele_set(parse_allele_set(s)) if s else ""

    cond_candidates: dict[tuple[int, str, str], set[str]] = {}
    attr_candidates: dict[tuple[int, str, str], set[str]] = {}
    label_candidates: dict[tuple[int, str, str], set[str]] = {}
    aset_candidates: dict[tuple[int, str, str], set[str]] = {}
    unperturbed_sids: set[str] = set()

    s_pmids = pd.to_numeric(samples_df["pmid"], errors="coerce")
    s_ids = samples_df["sample_id"].astype("string").fillna("").str.strip()
    s_cls = (
        samples_df["mhc_class"].astype("string").fillna("").str.strip()
        if "mhc_class" in samples_df.columns
        else pd.Series("", index=samples_df.index, dtype="string")
    )
    s_cond = (
        samples_df["condition_id"].astype("string").fillna("").str.strip()
        if "condition_id" in samples_df.columns
        else pd.Series("", index=samples_df.index, dtype="string")
    )
    s_attr = (
        samples_df["attributed_sample_label"].astype("string").fillna("").str.strip().str.lower()
        if "attributed_sample_label" in samples_df.columns
        else pd.Series("", index=samples_df.index, dtype="string")
    )
    s_lbl = (
        samples_df["sample_label"].astype("string").fillna("").str.strip().str.lower()
        if "sample_label" in samples_df.columns
        else pd.Series("", index=samples_df.index, dtype="string")
    )
    s_aset_raw = (
        samples_df["mhc_allele_set"].astype("string").fillna("").str.strip()
        if "mhc_allele_set" in samples_df.columns
        else pd.Series("", index=samples_df.index, dtype="string")
    )
    s_aset_map = {val: _norm_aset(val) for val in s_aset_raw.unique().tolist()}
    s_aset = s_aset_raw.map(s_aset_map)

    def _s_blank_or_none(col: str) -> list[bool]:
        if col not in samples_df.columns:
            return [True] * len(samples_df)
        vals = samples_df[col].astype("string").fillna("").str.strip().str.lower()
        return vals.isin({"", "none"}).tolist()

    def _s_bool_false(col: str) -> list[bool]:
        if col not in samples_df.columns:
            return [True] * len(samples_df)
        ser = samples_df[col]
        if pd.api.types.is_bool_dtype(ser):
            return (~ser.fillna(False).astype(bool)).tolist()
        vals = ser.astype("string").fillna("").str.strip().str.lower()
        return vals.isin({"", "false", "0", "none", "no"}).tolist()

    s_unpert = [
        a and b and c and d and e
        for a, b, c, d, e in zip(
            _s_blank_or_none("condition_knockout_genes"),
            _s_blank_or_none("condition_drugs"),
            _s_blank_or_none("perturbation"),
            _s_bool_false("apm_perturbed"),
            _s_bool_false("study_apm_perturbed"),
            strict=False,
        )
    ]

    for p_val, sid, cls, cond, attr, lbl, aset, is_unp in zip(
        s_pmids.tolist(),
        s_ids.tolist(),
        s_cls.tolist(),
        s_cond.tolist(),
        s_attr.tolist(),
        s_lbl.tolist(),
        s_aset.tolist(),
        s_unpert,
        strict=False,
    ):
        if pd.isna(p_val) or not sid or not cls:
            continue
        p = int(p_val)
        if is_unp:
            unperturbed_sids.add(sid)
        if cond:
            cond_candidates.setdefault((p, cls, cond), set()).add(sid)
        if attr:
            attr_candidates.setdefault((p, cls, attr), set()).add(sid)
        if lbl:
            label_candidates.setdefault((p, cls, lbl), set()).add(sid)
        if aset:
            aset_candidates.setdefault((p, cls, aset), set()).add(sid)

    unique_cond = {k: next(iter(v)) for k, v in cond_candidates.items() if len(v) == 1}
    unique_attr = {k: next(iter(v)) for k, v in attr_candidates.items() if len(v) == 1}
    unique_label = {k: next(iter(v)) for k, v in label_candidates.items() if len(v) == 1}
    unique_baseline_aset = {
        k: next(iter(v))
        for k, v in aset_candidates.items()
        if len(v) == 1 and next(iter(v)) in unperturbed_sids
    }

    n_rows = len(qms_df)

    def _factorize_str(col: str, *, lower: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if col not in qms_df.columns:
            return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)
        s = qms_df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) and len(s.cat.categories) > 0:
            cats = s.cat.categories.astype("string").fillna("").str.strip()
            if lower:
                cats = cats.str.lower()
            c_arr = np.asarray(cats, dtype=object)
            c_codes, uniq = pd.factorize(pd.Index(c_arr, dtype=object), sort=False)
            uniq_arr = np.asarray(uniq, dtype=object)
            raw_c = s.cat.codes.to_numpy()
            if (raw_c < 0).any():
                empty_hits = np.flatnonzero(uniq_arr == "")
                empty_c = int(empty_hits[0]) if empty_hits.size > 0 else len(uniq_arr)
                if empty_hits.size == 0:
                    uniq_arr = np.append(uniq_arr, "")
                codes = np.where(raw_c >= 0, c_codes[np.maximum(raw_c, 0)], empty_c).astype(
                    np.int32, copy=False
                )
            else:
                codes = c_codes[raw_c].astype(np.int32, copy=False)
            return codes, uniq_arr
        cleaned = s.astype("string").fillna("").str.strip()
        if lower:
            cleaned = cleaned.str.lower()
        codes, uniq = pd.factorize(cleaned, sort=False)
        return codes.astype(np.int32, copy=False), np.asarray(uniq, dtype=object)

    e_codes, e_uniq = _factorize_str("ms_sample_id")
    cls_codes, cls_uniq = _factorize_str("mhc_class")
    pool_codes, pool_uniq = _factorize_str("measured_pool")
    cond_codes, cond_uniq = _factorize_str("condition_id")
    lbl_codes, lbl_uniq = _factorize_str("sample_label", lower=True)
    aset_codes, aset_uniq = _factorize_str("mhc_allele_set")
    ptgt_codes, ptgt_uniq = _factorize_str("perturbation_target", lower=True)
    pmode_codes, pmode_uniq = _factorize_str("perturbation_mode", lower=True)

    aset_uniq_norm = np.array([_norm_aset(v) for v in aset_uniq.tolist()], dtype=object)

    if "pmid" in qms_df.columns:
        p_arr = pd.to_numeric(qms_df["pmid"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        p_int = np.where(np.isfinite(p_arr), p_arr, -1).astype(np.int64)
        p_codes_raw, p_uniq = pd.factorize(p_int, sort=False)
        p_codes = p_codes_raw.astype(np.int32, copy=False)
    else:
        p_codes = np.zeros(n_rows, dtype=np.int32)
        p_uniq = np.array([-1], dtype=np.int64)

    mat = np.ascontiguousarray(
        np.column_stack(
            (
                e_codes,
                p_codes,
                cls_codes,
                pool_codes,
                cond_codes,
                lbl_codes,
                aset_codes,
                ptgt_codes,
                pmode_codes,
            )
        )
    )
    view = mat.view(np.dtype((np.void, 36))).ravel()
    t_codes, uniq_view = pd.factorize(view, sort=False)
    n_uniq = len(uniq_view)
    first_pos = np.empty(n_uniq, dtype=np.int64)
    first_pos[t_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    resolved_uniq = np.empty(n_uniq, dtype=object)
    for i, (cur, p_val, cls, pool, cond, lbl, aset_n, ptgt, pmode) in enumerate(
        zip(
            e_uniq[e_codes[first_pos]].tolist(),
            p_uniq[p_codes[first_pos]].tolist(),
            cls_uniq[cls_codes[first_pos]].tolist(),
            pool_uniq[pool_codes[first_pos]].tolist(),
            cond_uniq[cond_codes[first_pos]].tolist(),
            lbl_uniq[lbl_codes[first_pos]].tolist(),
            aset_uniq_norm[aset_codes[first_pos]].tolist(),
            ptgt_uniq[ptgt_codes[first_pos]].tolist(),
            pmode_uniq[pmode_codes[first_pos]].tolist(),
            strict=False,
        )
    ):
        if cur:
            resolved_uniq[i] = cur
            continue
        if p_val < 0 or cls not in {"I", "II", "non-classical"} or pool in _NON_LINKABLE_POOLS:
            resolved_uniq[i] = ""
            continue
        matched = ""
        if cond and (p_val, cls, cond) in unique_cond:
            matched = unique_cond[(p_val, cls, cond)]
        elif lbl and (p_val, cls, lbl) in unique_attr:
            matched = unique_attr[(p_val, cls, lbl)]
        elif lbl and (p_val, cls, lbl) in unique_label:
            matched = unique_label[(p_val, cls, lbl)]
        elif (
            aset_n
            and ptgt in {"", "none"}
            and pmode in {"", "none"}
            and (p_val, cls, aset_n) in unique_baseline_aset
        ):
            matched = unique_baseline_aset[(p_val, cls, aset_n)]
        resolved_uniq[i] = matched

    return pd.Series(resolved_uniq[t_codes], index=qms_df.index, dtype="string")


def parse_canonical_ptms(peptide: str, raw_mod: str) -> tuple[str, str, bool | None]:
    """Parse heterogeneous search-engine PTM annotations into canonical types + ProForma 2.0 (#1712).

    Delegates to :func:`hitlist.peptide_modifications.normalize_peptide_ptms` so all
    Hitlist modalities share a single canonical ProForma 2.0 representation.
    Returns ``(peptide_modifications, peptide_proforma, has_ptm)``.
    Protein-group rows with empty ``peptide`` and empty ``raw_mod`` return ``("", "", None)``.
    """
    return normalize_peptide_ptms(peptide, raw_mod)


def _apply_standardized_ptm_columns(out: pd.DataFrame) -> None:
    """Vectorized population of standardized PTM columns over unique (peptide, raw_mod) pairs (#1712)."""
    if out.empty:
        out["peptide_modifications"] = pd.Series(dtype="string")
        out["peptide_proforma"] = pd.Series(dtype="string")
        out["has_ptm"] = pd.Series(dtype="boolean")
        if "peptide_modification_sites" in out.columns:
            del out["peptide_modification_sites"]
        return

    pep_s = (
        out["peptide"].astype("string").fillna("").str.strip()
        if "peptide" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    raw_s = (
        out["peptide_modifications_raw"].astype("string").fillna("").str.strip()
        if "peptide_modifications_raw" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    # Pre-v7 migration: when legacy `peptide_modification_sites` exists without raw_mod,
    # normalize those legacy 1-based tokens directly into canonical ProForma 2.0.
    if "peptide_modification_sites" in out.columns:
        legacy_sites = out["peptide_modification_sites"].astype("string").fillna("").str.strip()
        raw_s = raw_s.where(raw_s.ne(""), legacy_sites)
        del out["peptide_modification_sites"]

    n = len(out)
    ptm_arr = np.full(n, "", dtype=object)
    proforma_arr = pep_s.str.upper().to_numpy(dtype=object)
    has_arr: list[Any] = [False] * n

    empty_pep_mask = pep_s.eq("").to_numpy(dtype=bool)
    nonempty_raw_mask = raw_s.ne("").to_numpy(dtype=bool)

    # Mark empty-peptide unmodified rows (protein-group bulk proteomics) as pd.NA
    na_indices = np.flatnonzero(empty_pep_mask & ~nonempty_raw_mask)
    for idx in na_indices.tolist():
        has_arr[idx] = pd.NA
        proforma_arr[idx] = ""

    mod_indices = np.flatnonzero(nonempty_raw_mask)
    if len(mod_indices) > 0:
        sub_pep = pep_s.iloc[mod_indices]
        sub_raw = raw_s.iloc[mod_indices]
        packed = sub_pep + "\x1f" + sub_raw
        codes, uniques = pd.factorize(packed, sort=False)
        u_ptm = np.empty(len(uniques), dtype=object)
        u_proforma = np.empty(len(uniques), dtype=object)
        u_has: list[Any] = [False] * len(uniques)
        for u_i, pair in enumerate(uniques.tolist()):
            p_str, r_str = str(pair).split("\x1f", 1)
            c_ptm, c_proforma, c_has = parse_canonical_ptms(p_str, r_str)
            u_ptm[u_i] = c_ptm
            u_proforma[u_i] = c_proforma
            u_has[u_i] = pd.NA if c_has is None else c_has
        ptm_arr[mod_indices] = u_ptm[codes]
        proforma_arr[mod_indices] = u_proforma[codes]
        for pos_idx, u_code in zip(mod_indices.tolist(), codes.tolist(), strict=True):
            has_arr[pos_idx] = u_has[u_code]

    out["peptide_modifications"] = pd.Series(ptm_arr, index=out.index, dtype="string")
    out["peptide_proforma"] = pd.Series(proforma_arr, index=out.index, dtype="string")
    out["has_ptm"] = pd.Series(has_arr, index=out.index, dtype="boolean")


def _count_canonical_ptm_tokens(series: pd.Series) -> dict[str, int]:
    """Count occurrences of each semicolon-delimited canonical PTM token."""
    counts: dict[str, int] = {}
    vc = series.astype("string").fillna("").value_counts()
    for cell, cnt in vc.items():
        cell_s = str(cell).strip()
        if not cell_s:
            continue
        for tok in cell_s.split(";"):
            tok_s = tok.strip()
            if tok_s:
                counts[tok_s] = counts.get(tok_s, 0) + int(cnt)
    return dict(sorted(counts.items()))


def _finalize_quantitative_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_quantitative_ms_frame()
    out = pd.DataFrame(index=df.index)
    for col in QUANTITATIVE_MS_COLUMNS:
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
                out[col] = _coerce_nullable_bool_series(df[col])
            else:
                out[col] = pd.Series(pd.NA, index=df.index, dtype="boolean")
        else:
            if col in df.columns:
                out[col] = df[col].astype("string").fillna("")
            else:
                out[col] = pd.Series("", index=df.index, dtype="string")
    from .curation import canonicalize_mhc_allele_set_series

    out = out.reset_index(drop=True)
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])
    _apply_partial_pathway_defaults(out)
    _apply_shotgun_metadata_defaults(out)
    _apply_deconvolution_metadata_defaults(out)
    _apply_quantitative_ms_lod_defaults(out)
    _apply_standardized_ptm_columns(out)
    validate_quantitative_ms_frame(out)
    return out


def normalize_quantitative_table(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    pmid: int | None = None,
    study_label: str = "",
    source_accession: str = "",
    source_file: str = "",
    organism_name: str = "Homo sapiens",
    mhc_class: str = "",
    measured_pool: str = "hla_class_i_elution",
    quantification_method: str = "",
    quantity_kind: str = "copies_per_cell",
    measurement_unit: str = "copies_per_cell",
    quantity_scale: str = "absolute",
    normalization_method: str = "",
    peptide_col: str = "peptide",
    value_col: str = "copies_per_cell",
    sample_id_col: str | None = "sample_id",
    sample_label_col: str | None = None,
    condition_id_col: str | None = None,
    control_condition_id_col: str | None = None,
    biological_replicate_col: str | None = None,
    technical_replicate_col: str | None = None,
    run_id_col: str | None = None,
    mhc_allele_set_col: str | None = None,
    modifications_col: str | None = None,
    parent_protein_col: str | None = None,
    charge_col: str | None = None,
    lod_col: str | None = None,
    lloq_col: str | None = None,
    source_conflict_note: str = "",
) -> pd.DataFrame:
    """Normalize a targeted PRIDE/MassIVE/supplementary quantitative table into the unified schema (#24).

    Never conflates arbitrary intensity with ``copies_per_cell`` and never turns missing
    entries into ``0.0``.
    """
    if peptide_col not in df.columns:
        raise ValueError(f"Input table missing required peptide column {peptide_col!r}")
    if value_col not in df.columns:
        raise ValueError(f"Input table missing required value column {value_col!r}")

    registry = load_quantitative_ms_registry()
    reg = registry.get(dataset_id, {})
    eff_pmid = pmid if pmid is not None else reg.get("pmid")
    eff_label = study_label or str(reg.get("study_label") or dataset_id)
    eff_acc = source_accession or ";".join(reg.get("source_accessions") or ())
    eff_org = organism_name or str(reg.get("organism_name") or "")
    eff_cls = mhc_class or str(reg.get("mhc_class") or "")
    eff_method = quantification_method or str(reg.get("quantification_method") or "")
    eff_conflict = source_conflict_note or str(reg.get("source_conflict_note") or "").strip()

    norm_kind = _normalize_quantity_kind(quantity_kind)
    norm_unit = _normalize_unit(measurement_unit, norm_kind)
    norm_scale = _normalize_scale(quantity_scale)

    if df.empty:
        return empty_quantitative_ms_frame()

    def _opt_str(col: str | None) -> list[str]:
        if not col or col not in df.columns:
            return [""] * len(df)
        return df[col].astype("string").fillna("").str.strip().tolist()

    def _opt_float(col: str | None) -> list[float]:
        if not col or col not in df.columns:
            return [math.nan] * len(df)
        return pd.to_numeric(df[col], errors="coerce").astype("float64").tolist()

    peptides = df[peptide_col].astype("string").fillna("").str.strip().str.upper().tolist()
    raw_vals = df[value_col].tolist()
    sample_ids = _opt_str(sample_id_col)
    sample_labels = _opt_str(sample_label_col)
    cond_ids = _opt_str(condition_id_col)
    ctrl_cond_ids = _opt_str(control_condition_id_col)
    bio_reps = _opt_str(biological_replicate_col)
    tech_reps = _opt_str(technical_replicate_col)
    run_ids = _opt_str(run_id_col)
    allele_sets = _opt_str(mhc_allele_set_col)
    mods = _opt_str(modifications_col)
    parents = _opt_str(parent_protein_col)
    charges = _opt_str(charge_col)
    lods_in = _opt_float(lod_col)
    lloqs_in = _opt_float(lloq_col)

    rows: list[dict[str, Any]] = []
    for i, (pep, raw_v) in enumerate(zip(peptides, raw_vals)):
        if not pep:
            continue
        q_val, q_raw, v_status, parsed_lod, parsed_lloq = parse_quantitative_cell(raw_v)
        eff_lod = lods_in[i] if not math.isnan(lods_in[i]) else parsed_lod
        eff_lloq = lloqs_in[i] if not math.isnan(lloqs_in[i]) else parsed_lloq
        sid = sample_ids[i] or sample_labels[i] or f"{dataset_id}:row:{i}"
        s_lbl = sample_labels[i] or sample_ids[i]
        locator = f"row:{i + 1}"
        mid = _deterministic_measurement_id(
            dataset_id, (i, pep, sid, cond_ids[i], norm_kind, norm_unit, norm_scale)
        )
        rows.append(
            {
                "measurement_id": mid,
                "dataset_id": dataset_id,
                "pmid": eff_pmid,
                "study_label": eff_label,
                "source_accession": eff_acc,
                "source_record_id": f"{dataset_id}:row:{i + 1}",
                "source_file": source_file,
                "source_locator": locator,
                "sample_id": sid,
                "sample_label": s_lbl,
                "condition_id": cond_ids[i],
                "control_condition_id": ctrl_cond_ids[i],
                "biological_replicate": bio_reps[i],
                "technical_replicate": tech_reps[i],
                "run_id": run_ids[i],
                "organism_name": eff_org,
                "mhc_class": eff_cls,
                "mhc_allele_set": allele_sets[i],
                "measured_pool": measured_pool,
                "quantification_method": eff_method,
                "peptide": pep,
                "peptide_modifications_raw": mods[i],
                "parent_protein_raw": parents[i],
                "precursor_charge": charges[i],
                "quantity_kind": norm_kind,
                "quantitative_value": q_val,
                "quantitative_raw": q_raw,
                "value_status": v_status,
                "measurement_unit": norm_unit,
                "quantity_scale": norm_scale,
                "normalization_method": normalization_method,
                "lod_value": eff_lod,
                "lloq_value": eff_lloq,
                "eligibility_status": "admitted"
                if v_status in {"observed", "zero_reported"}
                else "retained_non_observed",
                "source_conflict_note": eff_conflict,
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def _resolve_typed_dir(package_dir: str | Path, subdir: str, required_file: str) -> Path:
    root = Path(package_dir)
    for candidate in (root, root / "typed", root / subdir / "typed"):
        if (candidate / required_file).is_file():
            return candidate
    raise FileNotFoundError(f"Package missing {required_file} under {root}")


def normalize_hap1_quantitative_package(package_dir: str | Path) -> pd.DataFrame:
    """Adapt a built #726 HAP1 quantitative package into the shared ``quantitative_ms`` schema."""
    root = _resolve_typed_dir(package_dir, "hap1", "quantities.parquet")
    q_path = root / "quantities.parquet"

    quantities = pd.read_parquet(q_path)
    if quantities.empty:
        return empty_quantitative_ms_frame()

    samples = (
        pd.read_parquet(root / "samples.parquet")
        if (root / "samples.parquet").is_file()
        else pd.DataFrame()
    )
    contexts = (
        pd.read_parquet(root / "contexts.parquet")
        if (root / "contexts.parquet").is_file()
        else pd.DataFrame()
    )
    source_records = (
        pd.read_parquet(root / "source_records.parquet")
        if (root / "source_records.parquet").is_file()
        else pd.DataFrame()
    )

    sample_map = (
        samples.set_index("sample_id").to_dict("index")
        if not samples.empty and "sample_id" in samples.columns
        else {}
    )
    ctx_map = (
        contexts.set_index("context_id").to_dict("index")
        if not contexts.empty and "context_id" in contexts.columns
        else {}
    )
    rec_map = (
        source_records.set_index("source_record_id").to_dict("index")
        if not source_records.empty and "source_record_id" in source_records.columns
        else {}
    )

    reg = load_quantitative_ms_registry().get("shapiro_2025_hap1", {})
    pmid = reg.get("pmid", 40113210)
    study_label = str(reg.get("study_label") or "Shapiro 2025 — HAP1 quantitative")
    accession = ";".join(reg.get("source_accessions") or ("PXD056426",))

    rows: list[dict[str, Any]] = []
    for row in quantities.to_dict("records"):
        sid = str(row.get("sample_id") or "")
        cid = str(row.get("context_id") or "")
        srec_id = str(row.get("source_record_id") or "")
        s_info = sample_map.get(sid, {})
        c_info = ctx_map.get(cid, {})
        r_info = rec_map.get(srec_id, {})

        q_val, q_raw, parsed_status, lod_v, lloq_v = parse_quantitative_cell(
            row.get("quantitative_value")
            if pd.notna(row.get("quantitative_value"))
            else row.get("quantitative_raw")
        )
        v_status = _normalize_value_status(row.get("value_status"), parsed_status)
        if v_status == "missing":
            q_val = math.nan
        q_kind = _normalize_quantity_kind(row.get("quantity_kind"), default="intensity")
        q_unit = _normalize_unit(row.get("measurement_unit"), q_kind, default="arbitrary_intensity")
        q_scale = _normalize_scale(row.get("quantity_scale"), default="unknown")

        cond_id_val = str(s_info.get("condition_id") or c_info.get("condition_id") or "")
        pool_val = str(c_info.get("measured_pool") or s_info.get("modality") or "")
        raw_geno = str(c_info.get("mhc_genotype") or "").strip()
        if (
            cond_id_val == "hap1_b2m_ko"
            or "proteomics" in pool_val
            or "protein_inference" in pool_val
        ):
            allele_set_val = ""
        else:
            allele_set_val = ";".join(tok for tok in re.split(r"[;\s,]+", raw_geno) if tok)

        rows.append(
            {
                "measurement_id": str(row.get("measurement_id") or ""),
                "dataset_id": "shapiro_2025_hap1",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": srec_id,
                "source_file": str(r_info.get("source_file") or ""),
                "source_locator": str(
                    r_info.get("source_locator") or row.get("source_field") or ""
                ),
                "sample_id": sid,
                "sample_label": str(s_info.get("sample_label_raw") or ""),
                "condition_id": cond_id_val,
                "control_condition_id": str(c_info.get("control_condition_id") or ""),
                "biological_replicate": str(s_info.get("biological_replicate_raw") or ""),
                "technical_replicate": "",
                "run_id": "",
                "organism_name": str(c_info.get("organism_name") or "Homo sapiens"),
                "mhc_class": ""
                if ("proteomics" in pool_val or "protein_inference" in pool_val)
                else str(c_info.get("mhc_class") or "I"),
                "mhc_allele_set": allele_set_val,
                "measured_pool": pool_val,
                "quantification_method": "DDA_MS1_LFQ"
                if ("proteomics" in pool_val or "protein_inference" in pool_val)
                else "DIA_LFQ",
                "peptide": str(row.get("peptide_sequence") or "").strip().upper(),
                "peptide_modifications_raw": "",
                "parent_protein_raw": str(row.get("parent_label_raw") or ""),
                "precursor_charge": "",
                "quantity_kind": q_kind,
                "quantitative_value": q_val,
                "quantitative_raw": str(row.get("quantitative_raw") or q_raw),
                "value_status": v_status,
                "measurement_unit": q_unit,
                "quantity_scale": q_scale,
                "normalization_method": str(c_info.get("normalization_policy") or ""),
                "lod_value": lod_v,
                "lloq_value": lloq_v,
                "eligibility_status": (
                    "technical_standard_irt"
                    if (
                        "biognosys" in str(row.get("parent_label_raw") or "").lower()
                        or "irt-kit" in str(row.get("parent_label_raw") or "").lower()
                    )
                    else str(row.get("eligibility_status") or "")
                ),
                "source_conflict_note": "",
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def normalize_nanaware_lymph_package(package_dir: str | Path) -> pd.DataFrame:
    """Adapt a built #817 Nanaware 2024 lymph/DC package into the shared ``quantitative_ms`` schema."""
    root = _resolve_typed_dir(package_dir, "nanaware_lymph", "quantities.parquet")
    q_path = root / "quantities.parquet"

    quantities = pd.read_parquet(q_path)
    if quantities.empty:
        return empty_quantitative_ms_frame()

    samples = (
        pd.read_parquet(root / "samples.parquet")
        if (root / "samples.parquet").is_file()
        else pd.DataFrame()
    )
    contexts = (
        pd.read_parquet(root / "contexts.parquet")
        if (root / "contexts.parquet").is_file()
        else pd.DataFrame()
    )
    observations = (
        pd.read_parquet(root / "observations.parquet")
        if (root / "observations.parquet").is_file()
        else pd.DataFrame()
    )
    source_records = (
        pd.read_parquet(root / "source_records.parquet")
        if (root / "source_records.parquet").is_file()
        else pd.DataFrame()
    )

    sample_map = (
        samples.set_index("sample_id").to_dict("index")
        if not samples.empty and "sample_id" in samples.columns
        else {}
    )
    ctx_map = (
        contexts.set_index("context_id").to_dict("index")
        if not contexts.empty and "context_id" in contexts.columns
        else {}
    )
    obs_map = (
        observations.set_index("observation_id").to_dict("index")
        if not observations.empty and "observation_id" in observations.columns
        else {}
    )
    rec_map = (
        source_records.set_index("source_record_id").to_dict("index")
        if not source_records.empty and "source_record_id" in source_records.columns
        else {}
    )

    reg = load_quantitative_ms_registry().get("nanaware_2024_lymph_dc", {})
    pmid = reg.get("pmid", 38848214)
    study_label = str(reg.get("study_label") or "Nanaware 2024 — lymph/DC quantities")
    accession = ";".join(reg.get("source_accessions") or ("PXD051024",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    rows: list[dict[str, Any]] = []
    for row in quantities.to_dict("records"):
        sid = _scalar_str(row.get("sample_id"))
        cid = _scalar_str(row.get("context_id"))
        oid = _scalar_str(row.get("observation_id"))
        srec_id = _scalar_str(row.get("source_record_id"))
        s_info = sample_map.get(sid, {})
        c_info = ctx_map.get(cid, {})
        o_info = obs_map.get(oid, {})
        r_info = rec_map.get(srec_id, {})

        q_val, q_raw, parsed_status, lod_v, lloq_v = parse_quantitative_cell(
            row.get("quantitative_value")
            if pd.notna(row.get("quantitative_value"))
            else row.get("quantitative_raw")
        )
        v_status = _normalize_value_status(row.get("value_status"), parsed_status)
        if v_status == "missing":
            q_val = math.nan
        q_kind = _normalize_quantity_kind(row.get("quantity_kind"), default="area")
        q_unit = _normalize_unit(row.get("measurement_unit"), q_kind, default="peak_area")
        q_scale = _normalize_scale(row.get("quantity_scale"), default="raw")

        raw_mhc = _scalar_str(c_info.get("mhc_genotype")).strip()
        pool_nana = _scalar_str(c_info.get("measured_pool"))
        if "extracellular_lymph" in pool_nana or cid == "nanaware2024:human_native":
            nana_mhc_class = ""
            nana_allele_set = ""
        else:
            nana_mhc_class = _scalar_str(c_info.get("mhc_class")) or "II"
            nana_allele_set = (
                "H2-AA*b/AB*b" if raw_mhc.startswith("H-2-IAb_capture_context") else raw_mhc
            )

        pep_seq = _scalar_str(row.get("peptide_sequence")).strip().upper()
        pep_raw = _scalar_str(o_info.get("peptide_raw")).strip()
        seq_parse_status = _scalar_str(o_info.get("sequence_parse_status")).strip()
        mods_raw = _scalar_str(o_info.get("peptide_modifications_raw")).strip()
        if not pep_seq and pep_raw and not mods_raw:
            mods_raw = pep_raw
        row_conflict_note = conflict_note
        if not pep_seq:
            note_parts = [p for p in (conflict_note,) if p]
            if seq_parse_status:
                note_parts.append(f"sequence_parse_status={seq_parse_status}")
            if pep_raw:
                note_parts.append(f"peptide_raw={pep_raw}")
            row_conflict_note = "; ".join(note_parts)
        raw_elig = _scalar_str(row.get("eligibility_status")).strip()
        if not pep_seq and (not raw_elig or raw_elig == "admitted"):
            raw_elig = "unresolved_peptide_identity"
        raw_qtext = _scalar_str(row.get("quantitative_raw"))

        rows.append(
            {
                "measurement_id": _scalar_str(row.get("measurement_id")),
                "dataset_id": "nanaware_2024_lymph_dc",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": srec_id,
                "source_file": _scalar_str(r_info.get("source_file")),
                "source_locator": (
                    _scalar_str(row.get("source_cell")) or _scalar_str(r_info.get("source_locator"))
                ),
                "sample_id": sid,
                "sample_label": _scalar_str(s_info.get("sample_label_raw")),
                "condition_id": cid,
                "control_condition_id": "",
                "biological_replicate": _scalar_str(s_info.get("biological_replicate_raw")),
                "technical_replicate": "",
                "run_id": "",
                "organism_name": _scalar_str(c_info.get("organism_name")),
                "mhc_class": nana_mhc_class,
                "mhc_allele_set": nana_allele_set,
                "measured_pool": pool_nana,
                "quantification_method": "DDA_LFQ_area",
                "peptide": pep_seq,
                "peptide_modifications_raw": mods_raw,
                "parent_protein_raw": _scalar_str(row.get("parent_label_raw")),
                "precursor_charge": _scalar_str(o_info.get("charge_raw")),
                "quantity_kind": q_kind,
                "quantitative_value": q_val,
                "quantitative_raw": raw_qtext if raw_qtext != "" else q_raw,
                "value_status": v_status,
                "measurement_unit": q_unit,
                "quantity_scale": q_scale,
                "normalization_method": _scalar_str(c_info.get("normalization_policy")),
                "lod_value": lod_v,
                "lloq_value": lloq_v,
                "eligibility_status": raw_elig,
                "source_conflict_note": row_conflict_note,
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def validate_quantitative_ms_sample_links(
    qms_df: pd.DataFrame,
    samples_df: pd.DataFrame,
) -> dict[str, int]:
    """Verify every populated ``ms_sample_id`` resolves cleanly to unique ``samples.sample_id`` (#1240)."""
    if "sample_id" not in samples_df.columns:
        raise ValueError("samples_df is missing required 'sample_id' column")
    raw_sample_ids = samples_df["sample_id"].astype("string").fillna("").str.strip()
    if (raw_sample_ids == "").any():
        n_empty = int((raw_sample_ids == "").sum())
        raise ValueError(f"samples_df contains {n_empty} empty/null sample_id value(s)")
    dup_mask = raw_sample_ids.duplicated(keep=False)
    if dup_mask.any():
        dups = sorted(raw_sample_ids[dup_mask].unique().tolist())[:5]
        raise ValueError(f"samples_df contains non-unique sample_id values (e.g. {dups})")
    valid_sample_ids = set(raw_sample_ids.tolist())

    if "ms_sample_id" not in qms_df.columns:
        raise ValueError("qms_df is missing required 'ms_sample_id' column")

    n_rows = len(qms_df)
    n_linkable = (
        int((~qms_df["measured_pool"].astype("string").fillna("").isin(_NON_LINKABLE_POOLS)).sum())
        if "measured_pool" in qms_df.columns and n_rows
        else 0
    )
    ms_ids = qms_df["ms_sample_id"].astype("string").fillna("").str.strip()
    non_empty = ms_ids[ms_ids.ne("")]
    if not non_empty.empty:
        orphan_mask = ~non_empty.isin(valid_sample_ids)
        if orphan_mask.any():
            orphans = sorted(non_empty[orphan_mask].unique().tolist())[:5]
            raise ValueError(
                f"quantitative_ms contains {int(orphan_mask.sum())} row(s) with orphan "
                f"ms_sample_id not present in samples.sample_id (e.g. {orphans})"
            )
    return {
        "n_rows": n_rows,
        "n_linkable_ms_rows": n_linkable,
        "n_linked_ms_sample_rows": len(non_empty),
        "n_linked_ms_samples": int(non_empty.nunique()) if not non_empty.empty else 0,
        "n_orphan_ms_sample_rows": 0,
    }


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest using streaming I/O (avoids loading large Parquets into RAM)."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _quantitative_ms_arrow_schema():
    """Return the fixed canonical PyArrow schema matching :data:`QUANTITATIVE_MS_COLUMNS`."""
    import pyarrow as pa

    # Derive from empty_quantitative_ms_frame() so exact pandas extension dtype metadata
    # (Int64, boolean, string, float64) and large_string buffers match atomic_write_parquet().
    return pa.Table.from_pandas(empty_quantitative_ms_frame(), preserve_index=False).schema


class _QuantitativeMsSummaryAccumulator:
    """Incremental exact summary accumulator matching :func:`summarize_quantitative_ms` (#1865)."""

    def __init__(self) -> None:
        self.n_rows = 0
        self.datasets: set[str] = set()
        self.peptides: set[str] = set()
        self.samples: set[str] = set()
        self.conditions: set[str] = set()
        self.contrast_groups: set[str] = set()
        self.linked_ms_samples: set[str] = set()
        self.counts_by_value_status: Counter[str] = Counter()
        self.counts_by_unit: Counter[str] = Counter()
        self.counts_by_pool: Counter[str] = Counter()
        self.counts_by_pathway: Counter[str] = Counter()
        self.counts_by_lod_basis: Counter[str] = Counter()
        self.counts_by_quantification_level: Counter[str] = Counter()
        self.counts_by_quant_metric: Counter[str] = Counter()
        self.counts_by_quant_evidence_type: Counter[str] = Counter()
        self.counts_by_ion_mobility_mode: Counter[str] = Counter()
        self.counts_by_ptm: Counter[str] = Counter()
        self.n_rows_with_lod_value = 0
        self.n_rows_with_lloq_value = 0
        self.n_imputed_rows = 0
        self.n_mbr_rows = 0
        self.n_linkable_ms_rows = 0
        self.n_linked_ms_sample_rows = 0
        self.n_ion_mobility_rows = 0
        self.n_ptm_rows = 0
        self._by_dataset: dict[str, dict[str, Any]] = {}
        self._ds_sets: dict[str, dict[str, set[str]]] = {}

    def update(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        part = summarize_quantitative_ms(df)
        self.n_rows += int(part["n_rows"])
        self.n_rows_with_lod_value += int(part["n_rows_with_lod_value"])
        self.n_rows_with_lloq_value += int(part["n_rows_with_lloq_value"])
        self.n_imputed_rows += int(part["n_imputed_rows"])
        self.n_mbr_rows += int(part["n_mbr_rows"])
        self.n_linkable_ms_rows += int(part["n_linkable_ms_rows"])
        self.n_linked_ms_sample_rows += int(part["n_linked_ms_sample_rows"])
        self.n_ion_mobility_rows += int(part["n_ion_mobility_rows"])
        self.n_ptm_rows += int(part["n_ptm_rows"])

        for attr in (
            "counts_by_value_status",
            "counts_by_unit",
            "counts_by_pool",
            "counts_by_pathway",
            "counts_by_lod_basis",
            "counts_by_quantification_level",
            "counts_by_quant_metric",
            "counts_by_quant_evidence_type",
            "counts_by_ion_mobility_mode",
            "counts_by_ptm",
        ):
            getattr(self, attr).update(part[attr])

        self.datasets.update(str(v) for v in df["dataset_id"].dropna().unique())
        self.peptides.update(str(v) for v in df["peptide"].dropna().unique())
        self.samples.update(str(v) for v in df["sample_id"].dropna().unique())
        self.conditions.update(
            str(v) for v in df["condition_id"].replace("", pd.NA).dropna().unique()
        )
        if "contrast_group_id" in df.columns:
            self.contrast_groups.update(
                str(v) for v in df["contrast_group_id"].replace("", pd.NA).dropna().unique()
            )
        if "ms_sample_id" in df.columns:
            ms_s = df["ms_sample_id"].astype("string").fillna("").str.strip()
            self.linked_ms_samples.update(str(v) for v in ms_s[ms_s.ne("")].unique())

        for ds_entry in part["by_dataset"]:
            ds_id = str(ds_entry["dataset_id"])
            if ds_id not in self._by_dataset:
                self._by_dataset[ds_id] = dict(ds_entry)
                if len(part["by_dataset"]) == 1:
                    grp = df
                else:
                    grp = df.loc[df["dataset_id"].astype(str).eq(ds_id)]
                ms_g = (
                    grp["ms_sample_id"].astype("string").fillna("").str.strip()
                    if "ms_sample_id" in grp.columns
                    else pd.Series("", index=grp.index, dtype="string")
                )
                self._ds_sets[ds_id] = {
                    "peptides": {str(v) for v in grp["peptide"].dropna().unique()},
                    "samples": {str(v) for v in grp["sample_id"].dropna().unique()},
                    "conditions": {
                        str(v) for v in grp["condition_id"].replace("", pd.NA).dropna().unique()
                    },
                    "contrast_groups": {
                        str(v)
                        for v in grp["contrast_group_id"].replace("", pd.NA).dropna().unique()
                    }
                    if "contrast_group_id" in grp.columns
                    else set(),
                    "linked_ms_samples": {str(v) for v in ms_g[ms_g.ne("")].unique()},
                }
            else:
                cur = self._by_dataset[ds_id]
                grp = df.loc[df["dataset_id"].astype(str).eq(ds_id)]
                sets = self._ds_sets[ds_id]
                sets["peptides"].update(str(v) for v in grp["peptide"].dropna().unique())
                sets["samples"].update(str(v) for v in grp["sample_id"].dropna().unique())
                sets["conditions"].update(
                    str(v) for v in grp["condition_id"].replace("", pd.NA).dropna().unique()
                )
                if "contrast_group_id" in grp.columns:
                    sets["contrast_groups"].update(
                        str(v)
                        for v in grp["contrast_group_id"].replace("", pd.NA).dropna().unique()
                    )
                if "ms_sample_id" in grp.columns:
                    ms_g = grp["ms_sample_id"].astype("string").fillna("").str.strip()
                    sets["linked_ms_samples"].update(str(v) for v in ms_g[ms_g.ne("")].unique())
                cur["n_rows"] += int(ds_entry["n_rows"])
                cur["n_peptides"] = len(sets["peptides"])
                cur["n_samples"] = len(sets["samples"])
                cur["n_conditions"] = len(sets["conditions"])
                cur["n_contrast_groups"] = len(sets["contrast_groups"])
                cur["n_observed_rows"] += int(ds_entry["n_observed_rows"])
                cur["n_missing_rows"] += int(ds_entry["n_missing_rows"])
                cur["n_censored_rows"] += int(ds_entry["n_censored_rows"])
                cur["n_linkable_ms_rows"] += int(ds_entry["n_linkable_ms_rows"])
                cur["n_linked_ms_sample_rows"] += int(ds_entry["n_linked_ms_sample_rows"])
                cur["n_linked_ms_samples"] = len(sets["linked_ms_samples"])
                cur["measurement_units"] = sorted(
                    set(cur["measurement_units"]) | set(ds_entry["measurement_units"])
                )
                cur["measured_pools"] = sorted(
                    set(cur["measured_pools"]) | set(ds_entry["measured_pools"])
                )
                cur["processing_pathways"] = sorted(
                    set(cur["processing_pathways"]) | set(ds_entry["processing_pathways"])
                )

    def to_dict(self) -> dict[str, Any]:
        if self.n_rows == 0:
            return summarize_quantitative_ms(empty_quantitative_ms_frame())
        return {
            "n_rows": self.n_rows,
            "n_datasets": len(self.datasets),
            "n_peptides": len(self.peptides),
            "n_samples": len(self.samples),
            "n_conditions": len(self.conditions),
            "n_contrast_groups": len(self.contrast_groups),
            "counts_by_value_status": dict(self.counts_by_value_status),
            "counts_by_unit": dict(self.counts_by_unit),
            "counts_by_pool": dict(self.counts_by_pool),
            "counts_by_pathway": dict(self.counts_by_pathway),
            "counts_by_lod_basis": dict(self.counts_by_lod_basis),
            "counts_by_quantification_level": dict(self.counts_by_quantification_level),
            "counts_by_quant_metric": dict(self.counts_by_quant_metric),
            "counts_by_quant_evidence_type": dict(self.counts_by_quant_evidence_type),
            "counts_by_ion_mobility_mode": dict(self.counts_by_ion_mobility_mode),
            "n_rows_with_lod_value": self.n_rows_with_lod_value,
            "n_rows_with_lloq_value": self.n_rows_with_lloq_value,
            "n_imputed_rows": self.n_imputed_rows,
            "n_mbr_rows": self.n_mbr_rows,
            "n_linkable_ms_rows": self.n_linkable_ms_rows,
            "n_linked_ms_sample_rows": self.n_linked_ms_sample_rows,
            "n_linked_ms_samples": len(self.linked_ms_samples),
            "n_ion_mobility_rows": self.n_ion_mobility_rows,
            "n_ptm_rows": self.n_ptm_rows,
            "counts_by_ptm": dict(sorted(self.counts_by_ptm.items())),
            "by_dataset": [self._by_dataset[k] for k in sorted(self._by_dataset)],
        }


def write_quantitative_ms_parquet_stream(
    frames: Iterable[pd.DataFrame],
    out_path: str | Path | None = None,
    *,
    meta_path: str | Path | None = None,
    samples_df: pd.DataFrame | None = None,
    already_finalized: bool = False,
    row_group_size: int = 250_000,
) -> dict[str, Any]:
    """Stream-validate and atomically write ``quantitative_ms.parquet`` one chunk at a time (#1865)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = Path(out_path) if out_path is not None else quantitative_ms_path()
    meta_target = (
        Path(meta_path) if meta_path is not None else target.with_name(target.stem + "_meta.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    if samples_df is not None:
        ms_sample_link_status = (
            "resolved_against_samples_parquet"
            if not samples_df.empty
            else "unlinked_empty_samples_table"
        )
    else:
        ms_sample_link_status = "unlinked_no_samples_table"

    schema = _quantitative_ms_arrow_schema()
    acc = _QuantitativeMsSummaryAccumulator()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with pq.ParquetWriter(tmp_path, schema, compression="snappy") as writer:
            wrote_any = False
            for raw_chunk in frames:
                if raw_chunk is None or raw_chunk.empty:
                    continue
                chunk = raw_chunk if already_finalized else _finalize_quantitative_frame(raw_chunk)
                if already_finalized:
                    validate_quantitative_ms_frame(chunk)
                if samples_df is not None:
                    if not chunk.empty and not samples_df.empty:
                        chunk = chunk.copy()
                        chunk["ms_sample_id"] = resolve_quantitative_ms_sample_links(
                            chunk, samples_df
                        )
                        chunk = backfill_quantitative_ms_sample_covariates(chunk, samples_df)
                    validate_quantitative_ms_sample_links(chunk, samples_df)
                chunk = chunk.sort_values(
                    ["dataset_id", "measured_pool", "sample_id", "peptide", "measurement_id"],
                    kind="mergesort",
                    ignore_index=True,
                )
                acc.update(chunk)
                n_chunk = len(chunk)
                for start in range(0, n_chunk, row_group_size):
                    sub = chunk.iloc[start : start + row_group_size]
                    tbl = pa.Table.from_pandas(sub, schema=schema, preserve_index=False)
                    writer.write_table(tbl)
                    del tbl, sub
                wrote_any = True
                del chunk
                gc.collect()
            if not wrote_any:
                if samples_df is not None:
                    validate_quantitative_ms_sample_links(empty_quantitative_ms_frame(), samples_df)
                empty_tbl = pa.Table.from_pandas(
                    empty_quantitative_ms_frame(), schema=schema, preserve_index=False
                )
                writer.write_table(empty_tbl)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    sha256 = _sha256_file(target)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "parquet_file": target.name,
        "sha256": sha256,
        "size_bytes": target.stat().st_size,
        "ms_sample_link_status": ms_sample_link_status,
        **acc.to_dict(),
    }
    meta_target.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def write_quantitative_ms_parquet(
    frames: list[pd.DataFrame] | pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    meta_path: str | Path | None = None,
    samples_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Validate and atomically write ``quantitative_ms.parquet`` + SHA-256 metadata sidecar."""
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = [f for f in frames if f is not None and not f.empty]

    combined = (
        _finalize_quantitative_frame(pd.concat(frame_list, ignore_index=True))
        if frame_list
        else empty_quantitative_ms_frame()
    )
    if samples_df is not None:
        if not combined.empty and not samples_df.empty:
            combined["ms_sample_id"] = resolve_quantitative_ms_sample_links(combined, samples_df)
            combined = backfill_quantitative_ms_sample_covariates(combined, samples_df)
        validate_quantitative_ms_sample_links(combined, samples_df)
        ms_sample_link_status = (
            "resolved_against_samples_parquet"
            if not samples_df.empty
            else "unlinked_empty_samples_table"
        )
    else:
        ms_sample_link_status = "unlinked_no_samples_table"

    if not combined.empty:
        combined = combined.sort_values(
            ["dataset_id", "measured_pool", "sample_id", "peptide", "measurement_id"],
            kind="mergesort",
            ignore_index=True,
        )

    target = Path(out_path) if out_path is not None else quantitative_ms_path()
    meta_target = (
        Path(meta_path) if meta_path is not None else target.with_name(target.stem + "_meta.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(combined, target)

    sha256 = _sha256_file(target)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "parquet_file": target.name,
        "sha256": sha256,
        "size_bytes": target.stat().st_size,
        "ms_sample_link_status": ms_sample_link_status,
        **summarize_quantitative_ms(combined),
    }
    meta_target.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_quantitative_ms(
    path: str | Path | None = None,
    *,
    dataset_id: str | list[str] | None = None,
    pmid: int | list[int] | None = None,
    measured_pool: str | list[str] | None = None,
    measurement_unit: str | list[str] | None = None,
    processing_pathway: str | list[str] | None = None,
    contrast_group_id: str | list[str] | None = None,
    perturbation_target: str | list[str] | None = None,
    perturbation_mode: str | list[str] | None = None,
    included_stage: str | None = None,
    excluded_stage: str | None = None,
    quantification_level: str | list[str] | None = None,
    exclude_imputed: bool = False,
    observed_only: bool = False,
    verify_sha256: bool = True,
) -> pd.DataFrame:
    """Load the unified ``quantitative_ms.parquet`` modality table with optional filters."""
    target = Path(path) if path is not None else quantitative_ms_path()
    if not target.is_file():
        raise FileNotFoundError(f"Quantitative MS parquet not found: {target}")

    if verify_sha256:
        meta_file = target.with_name(target.stem + "_meta.json")
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            expected = meta.get("sha256")
            if expected:
                actual = _sha256_file(target)
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                    )

    df = pd.read_parquet(target)
    # Backward compatibility with pre-v7 Parquet files lacking #1154/#1272/#1183/#1712/ProForma columns.
    had_std_ptm = (
        "peptide_modifications" in df.columns
        and "peptide_proforma" in df.columns
        and "has_ptm" in df.columns
    )
    for col in QUANTITATIVE_MS_COLUMNS:
        if col not in df.columns:
            if col in _FLOAT_COLUMNS:
                df[col] = pd.Series(np.nan, index=df.index, dtype="float64")
            elif col in _INT_COLUMNS:
                df[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")
            elif col in _BOOL_COLUMNS:
                df[col] = pd.Series(pd.NA, index=df.index, dtype="boolean")
            elif col in {
                "quantification_level",
                "alkylation_state",
                "fdr_tier",
                "ion_mobility_mode",
                "quant_metric",
                "quant_evidence_type",
            }:
                df[col] = pd.Series("unknown", index=df.index, dtype="string")
            else:
                df[col] = pd.Series("", index=df.index, dtype="string")
    if not had_std_ptm and not df.empty:
        _apply_standardized_ptm_columns(df)
    elif "peptide_modification_sites" in df.columns:
        del df["peptide_modification_sites"]
    if dataset_id is not None:
        ds_set = {dataset_id} if isinstance(dataset_id, str) else set(dataset_id)
        df = df[df["dataset_id"].isin(ds_set)]
    if pmid is not None:
        pmid_set = {int(pmid)} if isinstance(pmid, int) else {int(p) for p in pmid}
        df = df[df["pmid"].isin(pmid_set)]
    if measured_pool is not None:
        pool_set = {measured_pool} if isinstance(measured_pool, str) else set(measured_pool)
        df = df[df["measured_pool"].isin(pool_set)]
    if measurement_unit is not None:
        unit_set = (
            {measurement_unit} if isinstance(measurement_unit, str) else set(measurement_unit)
        )
        df = df[df["measurement_unit"].isin(unit_set)]
    if processing_pathway is not None and "processing_pathway" in df.columns:
        pw_set = (
            {processing_pathway} if isinstance(processing_pathway, str) else set(processing_pathway)
        )
        df = df[df["processing_pathway"].isin(pw_set)]
    if contrast_group_id is not None and "contrast_group_id" in df.columns:
        cg_set = (
            {contrast_group_id} if isinstance(contrast_group_id, str) else set(contrast_group_id)
        )
        df = df[df["contrast_group_id"].isin(cg_set)]
    if perturbation_target is not None and "perturbation_target" in df.columns:
        pt_set = (
            {perturbation_target}
            if isinstance(perturbation_target, str)
            else set(perturbation_target)
        )
        df = df[df["perturbation_target"].isin(pt_set)]
    if perturbation_mode is not None and "perturbation_mode" in df.columns:
        pm_set = (
            {perturbation_mode} if isinstance(perturbation_mode, str) else set(perturbation_mode)
        )
        df = df[df["perturbation_mode"].isin(pm_set)]
    if included_stage is not None and "included_processing_stages" in df.columns:
        df = df[
            df["included_processing_stages"].map(
                lambda v: included_stage in split_machinery_tokens(v)
            )
        ]
    if excluded_stage is not None and "excluded_processing_stages" in df.columns:
        df = df[
            df["excluded_processing_stages"].map(
                lambda v: excluded_stage in split_machinery_tokens(v)
            )
        ]
    if quantification_level is not None and "quantification_level" in df.columns:
        ql_set = (
            {quantification_level}
            if isinstance(quantification_level, str)
            else set(quantification_level)
        )
        df = df[df["quantification_level"].isin(ql_set)]
    if exclude_imputed and "is_imputed" in df.columns:
        df = df[~_coerce_nullable_bool_series(df["is_imputed"]).fillna(False)]
    if observed_only:
        df = df[df["value_status"].isin({"observed", "zero_reported"})]
    return df.reset_index(drop=True)


def summarize_quantitative_ms(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-dataset, per-unit, per-pathway, and per-value_status summary counts."""
    if df.empty:
        return {
            "n_rows": 0,
            "n_datasets": 0,
            "n_peptides": 0,
            "n_samples": 0,
            "n_conditions": 0,
            "n_contrast_groups": 0,
            "counts_by_value_status": {},
            "counts_by_unit": {},
            "counts_by_pool": {},
            "counts_by_pathway": {},
            "counts_by_lod_basis": {},
            "counts_by_quantification_level": {},
            "counts_by_quant_metric": {},
            "counts_by_quant_evidence_type": {},
            "counts_by_ion_mobility_mode": {},
            "n_rows_with_lod_value": 0,
            "n_rows_with_lloq_value": 0,
            "n_imputed_rows": 0,
            "n_mbr_rows": 0,
            "n_linkable_ms_rows": 0,
            "n_linked_ms_sample_rows": 0,
            "n_linked_ms_samples": 0,
            "n_ion_mobility_rows": 0,
            "n_ptm_rows": 0,
            "counts_by_ptm": {},
            "by_dataset": [],
        }
    has_pw = "processing_pathway" in df.columns
    has_cg = "contrast_group_id" in df.columns
    has_ms_sid = "ms_sample_id" in df.columns
    by_dataset: list[dict[str, Any]] = []
    for ds_id, grp in df.groupby("dataset_id", sort=True):
        grp_ms_sid = (
            grp["ms_sample_id"].astype("string").fillna("").str.strip()
            if has_ms_sid
            else pd.Series("", index=grp.index, dtype="string")
        )
        grp_linked = grp_ms_sid.ne("")
        by_dataset.append(
            {
                "dataset_id": str(ds_id),
                "n_rows": len(grp),
                "n_peptides": int(grp["peptide"].nunique()),
                "n_samples": int(grp["sample_id"].nunique()),
                "n_conditions": int(grp["condition_id"].replace("", pd.NA).dropna().nunique()),
                "n_contrast_groups": int(
                    grp["contrast_group_id"].replace("", pd.NA).dropna().nunique()
                )
                if has_cg
                else 0,
                "n_observed_rows": int(
                    grp["value_status"].isin({"observed", "zero_reported"}).sum()
                ),
                "n_missing_rows": int(grp["value_status"].eq("missing").sum()),
                "n_censored_rows": int(grp["value_status"].isin({"below_lod", "below_lloq"}).sum()),
                "n_linkable_ms_rows": int(
                    (
                        ~grp["measured_pool"].astype("string").fillna("").isin(_NON_LINKABLE_POOLS)
                    ).sum()
                ),
                "n_linked_ms_sample_rows": int(grp_linked.sum()),
                "n_linked_ms_samples": int(grp_ms_sid[grp_linked].nunique())
                if grp_linked.any()
                else 0,
                "measurement_units": sorted(
                    {str(u) for u in grp["measurement_unit"].dropna().unique() if str(u)}
                ),
                "measured_pools": sorted(
                    {str(p) for p in grp["measured_pool"].dropna().unique() if str(p)}
                ),
                "processing_pathways": sorted(
                    {str(p) for p in grp["processing_pathway"].dropna().unique() if str(p)}
                )
                if has_pw
                else [],
            }
        )
    all_ms_sid = (
        df["ms_sample_id"].astype("string").fillna("").str.strip()
        if has_ms_sid
        else pd.Series("", index=df.index, dtype="string")
    )
    all_linked = all_ms_sid.ne("")
    return {
        "n_rows": len(df),
        "n_datasets": int(df["dataset_id"].nunique()),
        "n_peptides": int(df["peptide"].nunique()),
        "n_samples": int(df["sample_id"].nunique()),
        "n_conditions": int(df["condition_id"].replace("", pd.NA).dropna().nunique()),
        "n_contrast_groups": int(df["contrast_group_id"].replace("", pd.NA).dropna().nunique())
        if has_cg
        else 0,
        "counts_by_value_status": {
            str(k): int(v) for k, v in df["value_status"].value_counts().items()
        },
        "counts_by_unit": {
            str(k): int(v) for k, v in df["measurement_unit"].value_counts().items()
        },
        "counts_by_pool": {str(k): int(v) for k, v in df["measured_pool"].value_counts().items()},
        "counts_by_pathway": {
            str(k): int(v) for k, v in df["processing_pathway"].value_counts().items()
        }
        if has_pw
        else {},
        "counts_by_lod_basis": {str(k): int(v) for k, v in df["lod_basis"].value_counts().items()}
        if "lod_basis" in df.columns
        else {},
        "counts_by_quantification_level": {
            str(k): int(v) for k, v in df["quantification_level"].value_counts().items()
        }
        if "quantification_level" in df.columns
        else {},
        "counts_by_quant_metric": {
            str(k): int(v) for k, v in df["quant_metric"].value_counts().items()
        }
        if "quant_metric" in df.columns
        else {},
        "counts_by_quant_evidence_type": {
            str(k): int(v) for k, v in df["quant_evidence_type"].value_counts().items()
        }
        if "quant_evidence_type" in df.columns
        else {},
        "counts_by_ion_mobility_mode": {
            str(k): int(v) for k, v in df["ion_mobility_mode"].value_counts().items()
        }
        if "ion_mobility_mode" in df.columns
        else {},
        "n_rows_with_lod_value": int(df["lod_value"].notna().sum())
        if "lod_value" in df.columns
        else 0,
        "n_rows_with_lloq_value": int(df["lloq_value"].notna().sum())
        if "lloq_value" in df.columns
        else 0,
        "n_imputed_rows": int(_coerce_nullable_bool_series(df["is_imputed"]).fillna(False).sum())
        if "is_imputed" in df.columns
        else 0,
        "n_mbr_rows": int(
            _coerce_nullable_bool_series(df["is_match_between_runs"]).fillna(False).sum()
        )
        if "is_match_between_runs" in df.columns
        else 0,
        "n_linkable_ms_rows": int(
            (~df["measured_pool"].astype("string").fillna("").isin(_NON_LINKABLE_POOLS)).sum()
        ),
        "n_linked_ms_sample_rows": int(all_linked.sum()),
        "n_linked_ms_samples": int(all_ms_sid[all_linked].nunique()) if all_linked.any() else 0,
        "n_ion_mobility_rows": int(
            pd.to_numeric(df["ion_mobility_inv_k0"], errors="coerce").notna().sum()
        )
        if "ion_mobility_inv_k0" in df.columns
        else 0,
        "n_ptm_rows": int(_coerce_nullable_bool_series(df["has_ptm"]).fillna(False).sum())
        if "has_ptm" in df.columns
        else 0,
        "counts_by_ptm": _count_canonical_ptm_tokens(df["peptide_modifications"])
        if "peptide_modifications" in df.columns
        else {},
        "by_dataset": by_dataset,
    }


_PEAKS_FLANK_RE = re.compile(r"^[A-Z-]\.(.+)\.[A-Z-]$")
_PAREN_MOD_RE = re.compile(r"\([^)]*\)")
_BRACKET_MOD_RE = re.compile(r"\[[^\]]+\]")
_NON_AA_RE = re.compile(r"[^A-Z]")


def _opt_int_str(val: object) -> str:
    if val is None:
        return ""
    try:
        f = float(str(val))
    except (TypeError, ValueError):
        return ""
    if math.isnan(f) or math.isinf(f):
        return ""
    return str(int(f))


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
    """Download ``url`` atomically to ``dest`` and verify SHA-256 / size."""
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
        req = urllib.request.Request(url, headers={"User-Agent": "hitlist-quantitative-ms/1.0"})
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
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def normalize_perturbation_quantities_package(package_dir: str | Path) -> pd.DataFrame:
    """Adapt a Stopfer 2020 (PXD017407) ``perturbation_quantities`` package into ``quantitative_ms`` (#24)."""
    root = _resolve_typed_dir(package_dir, "perturbation_quantities", "measurements.parquet")
    measurements = pd.read_parquet(root / "measurements.parquet")
    if measurements.empty:
        return empty_quantitative_ms_frame()

    forms = (
        pd.read_parquet(root / "forms.parquet")
        if (root / "forms.parquet").is_file()
        else pd.DataFrame()
    )
    samples = (
        pd.read_parquet(root / "samples.parquet")
        if (root / "samples.parquet").is_file()
        else pd.DataFrame()
    )
    plexes = (
        pd.read_parquet(root / "plexes.parquet")
        if (root / "plexes.parquet").is_file()
        else pd.DataFrame()
    )
    conditions = (
        pd.read_parquet(root / "conditions.parquet")
        if (root / "conditions.parquet").is_file()
        else pd.DataFrame()
    )

    form_map = (
        forms.set_index("form_id").to_dict("index")
        if not forms.empty and "form_id" in forms.columns
        else {}
    )
    sample_map = (
        samples.set_index("sample_id").to_dict("index")
        if not samples.empty and "sample_id" in samples.columns
        else {}
    )
    plex_map = (
        plexes.set_index("plex_id").to_dict("index")
        if not plexes.empty and "plex_id" in plexes.columns
        else {}
    )
    cond_map = (
        conditions.set_index("condition_id").to_dict("index")
        if not conditions.empty and "condition_id" in conditions.columns
        else {}
    )

    reg = load_quantitative_ms_registry().get("stopfer_2020_hipmhc_tmt", {})
    pmid = reg.get("pmid", 32488085)
    study_label = str(reg.get("study_label") or "Stopfer 2020 — hipMHC+TMT")
    accession = ";".join(reg.get("source_accessions") or ("PXD017407",))

    kind_scale_map = {
        "raw_reporter": ("tmt_intensity", "tmt_reporter_intensity", "raw", ""),
        "hipmhc_normalized_reporter": (
            "tmt_intensity",
            "tmt_reporter_intensity",
            "normalized",
            "hipMHC_internal_standard",
        ),
        "mean_adjusted_reporter": (
            "tmt_intensity",
            "tmt_reporter_intensity",
            "normalized",
            "hipMHC_mean_adjusted",
        ),
    }
    status_map = {
        "reported_finite": "observed",
        "reported_zero": "zero_reported",
        "not_reported": "missing",
        "invalid_numeric": "non_numeric",
    }

    rows: list[dict[str, Any]] = []
    for rec in measurements.to_dict("records"):
        fid = str(rec.get("form_id") or "")
        sid = str(rec.get("sample_id") or "")
        pid = str(rec.get("plex_id") or "")
        f_info = form_map.get(fid, {})
        s_info = sample_map.get(sid, {})
        p_info = plex_map.get(pid, {})
        cid = str(s_info.get("condition_id") or "")
        c_info = cond_map.get(cid, {})

        pep = str(f_info.get("peptide_sequence") or "").strip().upper()
        if not pep:
            continue

        raw_kind = str(rec.get("quantity_kind") or "")
        q_kind, q_unit, q_scale, norm_method = kind_scale_map.get(
            raw_kind, ("tmt_intensity", "tmt_reporter_intensity", "unknown", raw_kind)
        )
        raw_status = str(rec.get("value_status") or "")
        q_val, q_raw, parsed_status, lod_v, lloq_v = parse_quantitative_cell(
            rec.get("quantitative_value")
            if pd.notna(rec.get("quantitative_value"))
            else rec.get("quantitative_raw")
        )
        v_status = status_map.get(raw_status, parsed_status)
        if v_status == "missing":
            q_val = math.nan

        arm_role = str(s_info.get("arm_role") or "")
        ctrl_cid = str(p_info.get("control_condition_id") or "") if arm_role == "treated" else ""
        dose_qual = str(p_info.get("dose_qualification") or "")
        conflict = (
            f"dose_qualification={dose_qual}"
            if dose_qual and dose_qual != "source_title_and_header_agree"
            else ""
        )
        locator = str(rec.get("source_locator") or "")
        src_file = locator.split("#", 1)[0] if "#" in locator else ""
        allele_set = ""
        for cand_key in ("cellular_mhc_genotype", "candidate_mhc_set", "reported_mhc"):
            cand_val = c_info.get(cand_key)
            if cand_val is not None and pd.notna(cand_val):
                cand_text = str(cand_val).strip()
                if cand_text and cand_text.casefold() not in {"nan", "none", "null", "na"}:
                    allele_set = ";".join(cand_text.split()) if ";" not in cand_text else cand_text
                    break
        mod_raw = str(f_info.get("modified_sequence_raw") or "")
        mods_text = mod_raw if mod_raw and mod_raw != pep else ""
        parent_raw = str(f_info.get("protein_label_raw") or f_info.get("gene_symbol_raw") or "")
        slot_ord = s_info.get("source_slot_ordinal")
        bio_rep = str(int(slot_ord)) if pd.notna(slot_ord) else ""

        rows.append(
            {
                "measurement_id": str(rec.get("measurement_id") or ""),
                "dataset_id": "stopfer_2020_hipmhc_tmt",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": str(rec.get("source_record_id") or ""),
                "source_file": src_file,
                "source_locator": locator,
                "sample_id": sid,
                "sample_label": str(s_info.get("reporter_channel") or sid),
                "condition_id": cid,
                "control_condition_id": ctrl_cid,
                "biological_replicate": bio_rep,
                "technical_replicate": "",
                "run_id": pid,
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": allele_set,
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "hipMHC_TMT",
                "peptide": pep,
                "peptide_modifications_raw": mods_text,
                "parent_protein_raw": parent_raw,
                "precursor_charge": "",
                "quantity_kind": q_kind,
                "quantitative_value": q_val,
                "quantitative_raw": str(rec.get("quantitative_raw") or q_raw),
                "value_status": v_status,
                "measurement_unit": q_unit,
                "quantity_scale": q_scale,
                "normalization_method": norm_method,
                "lod_value": lod_v,
                "lloq_value": lloq_v,
                "eligibility_status": "admitted"
                if v_status in {"observed", "zero_reported"}
                else "retained_non_observed",
                "source_conflict_note": conflict,
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_stopfer_2020_absolute_table(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Stopfer 2020 Supplementary Data 2 Table 2.1 (MOESM4) interpolated endogenous fmol (#24)."""
    import openpyxl

    path = Path(xlsx_path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if "Table 2.1" not in wb.sheetnames:
            raise ValueError(f"{path.name} missing expected 'Table 2.1' worksheet")
        ws = wb["Table 2.1"]
        grid = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    reg = load_quantitative_ms_registry().get("stopfer_2020_hipmhc_tmt", {})
    pmid = reg.get("pmid", 32488085)
    study_label = str(reg.get("study_label") or "Stopfer 2020 — hipMHC+TMT")
    accession = ";".join(reg.get("source_accessions") or ("PXD017407",))

    header_re = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*([ACDEFGHIKLMNPQRSTVWY]+)\s*$")
    rows: list[dict[str, Any]] = []
    cur_gene = ""
    cur_pep = ""
    cur_channels: list[str] = []

    for row_idx, row in enumerate(grid, start=1):
        first = str(row[0] or "").strip() if row else ""
        m = header_re.match(first)
        if m:
            cur_gene, cur_pep = m.group(1), m.group(2).upper()
            cur_channels = []
            continue
        if not cur_pep:
            continue
        # Endogenous TMT channel headers live in cols F-H (indices 5-7).
        if len(row) >= 8:
            cand_ch = [str(row[c] or "").strip() for c in (5, 6, 7)]
            if all(ch.upper().startswith("TMT") for ch in cand_ch):
                cur_channels = cand_ch
        col_e = str(row[4] or "").strip().lower() if len(row) > 4 else ""
        if "fmol" in col_e and "interpolated" in col_e and len(row) >= 8:
            channels = cur_channels or ["rep1", "rep2", "rep3"]
            for rep_idx, col_idx in enumerate((5, 6, 7), start=1):
                ch = channels[rep_idx - 1]
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(row[col_idx])
                sid = f"stopfer2020:mda_mb_231:{cur_gene}:{ch}"
                mid = _deterministic_measurement_id(
                    "stopfer_2020_hipmhc_tmt",
                    ("moesm4_table2_1", row_idx, col_idx, cur_pep, ch),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "stopfer_2020_hipmhc_tmt",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"stopfer2020:Table2.1:r{row_idx}",
                        "source_file": path.name,
                        "source_locator": f"Table 2.1!R{row_idx}C{col_idx + 1}",
                        "sample_id": sid,
                        "sample_label": f"MDA-MB-231 {ch}",
                        "condition_id": "mda_mb_231_untreated",
                        "control_condition_id": "",
                        "biological_replicate": str(rep_idx),
                        "technical_replicate": "",
                        "run_id": f"mda_mb_231_tmt6_{cur_gene}",
                        "organism_name": "Homo sapiens",
                        "mhc_class": "I",
                        "mhc_allele_set": "HLA-A*02:01",
                        "measured_pool": "hla_class_i_elution",
                        "quantification_method": "hipMHC_TMT",
                        "peptide": cur_pep,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": cur_gene,
                        "precursor_charge": "2",
                        "quantity_kind": "abundance",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "fmol",
                        "quantity_scale": "absolute",
                        "normalization_method": "hipMHC_linear_standard_curve",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": "",
                    }
                )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


_STOPFER_SKMEL5_HLA1 = "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*40:01;HLA-C*03:04;HLA-C*07:02"


def _parse_stopfer_2021_sd02(
    xlsx_path: Path, *, pmid: int, study_label: str, accession: str, conflict_note: str
) -> list[dict[str, Any]]:
    import openpyxl

    rows: list[dict[str, Any]] = []
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        if "DatasetS2A" in wb.sheetnames:
            ws = wb["DatasetS2A"]
            channel_specs = [
                (4, "TMT126", "DMSO1", "skmel5_dmso_control", "", "1"),
                (5, "TMT127", "DMSO2", "skmel5_dmso_control", "", "2"),
                (6, "TMT128", "DMSO3", "skmel5_dmso_control", "", "3"),
                (7, "TMT129", "100nM 1", "skmel5_binimetinib_100nm", "skmel5_dmso_control", "1"),
                (8, "TMT130", "100nM 2", "skmel5_binimetinib_100nm", "skmel5_dmso_control", "2"),
                (9, "TMT131", "100nM 3", "skmel5_binimetinib_100nm", "skmel5_dmso_control", "3"),
            ]
            for r_idx, row in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
                if not row or not row[0]:
                    continue
                pep = _NON_AA_RE.sub("", str(row[0]).strip().upper())
                if not pep:
                    continue
                gene = str(row[2] or "").strip().strip("'")
                prot = str(row[3] or "").strip()
                parent = gene or prot
                for c_idx, ch, lbl, cond, ctrl, rep in channel_specs:
                    raw_val = row[c_idx] if len(row) > c_idx else None
                    q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_val)
                    sid = f"stopfer2021:skmel5_tmt:{ch}:{lbl.replace(' ', '_')}"
                    mid = _deterministic_measurement_id(
                        "stopfer_2021_surequant_isomhc",
                        ("sd02_s2a", r_idx, c_idx, pep, ch),
                    )
                    rows.append(
                        {
                            "measurement_id": mid,
                            "dataset_id": "stopfer_2021_surequant_isomhc",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": accession,
                            "source_record_id": f"stopfer2021:DatasetS2A:r{r_idx}",
                            "source_file": xlsx_path.name,
                            "source_locator": f"DatasetS2A!R{r_idx}C{c_idx + 1}",
                            "sample_id": sid,
                            "sample_label": f"SKMEL5 {lbl} ({ch})",
                            "condition_id": cond,
                            "control_condition_id": ctrl,
                            "biological_replicate": rep,
                            "technical_replicate": "",
                            "run_id": "skmel5_tmt6plex",
                            "organism_name": "Homo sapiens",
                            "mhc_class": "I",
                            "mhc_allele_set": _STOPFER_SKMEL5_HLA1,
                            "measured_pool": "hla_class_i_elution",
                            "acquisition_mode": "DDA",
                            "search_engine": "Proteome Discoverer",
                            "quantification_method": "TMT6plex",
                            "peptide": pep,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": parent,
                            "precursor_charge": "",
                            "quantity_kind": "tmt_intensity",
                            "quantitative_value": q_val,
                            "quantitative_raw": q_raw,
                            "value_status": v_status,
                            "measurement_unit": "tmt_reporter_intensity",
                            "quantity_scale": "normalized",
                            "normalization_method": "TMT6plex_reported",
                            "lod_value": lod_v,
                            "lloq_value": lloq_v,
                            "eligibility_status": "admitted"
                            if v_status in {"observed", "zero_reported"}
                            else "retained_non_observed",
                            "source_conflict_note": conflict_note,
                        }
                    )

        if "DatasetS2B" in wb.sheetnames:
            ws = wb["DatasetS2B"]
            for r_idx, row in enumerate(ws.iter_rows(min_row=4, values_only=True), start=4):
                if not row or not row[0]:
                    continue
                pep = _NON_AA_RE.sub("", str(row[0]).strip().upper())
                if not pep:
                    continue
                mods = str(row[1] or "").strip()
                gene = str(row[3] or "").strip().strip("'")
                prot = str(row[2] or "").strip()
                parent = gene or prot
                for rep_num, c_idx in enumerate((4, 5, 6, 7, 8), start=1):
                    raw_val = row[c_idx] if len(row) > c_idx else None
                    q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_val)
                    sid = f"stopfer2021:skmel5_lfq:rep{rep_num}"
                    mid = _deterministic_measurement_id(
                        "stopfer_2021_surequant_isomhc",
                        ("sd02_s2b", r_idx, c_idx, pep, rep_num),
                    )
                    rows.append(
                        {
                            "measurement_id": mid,
                            "dataset_id": "stopfer_2021_surequant_isomhc",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": accession,
                            "source_record_id": f"stopfer2021:DatasetS2B:r{r_idx}",
                            "source_file": xlsx_path.name,
                            "source_locator": f"DatasetS2B!R{r_idx}C{c_idx + 1}",
                            "sample_id": sid,
                            "sample_label": f"SKMEL5 LFQ Replicate {rep_num}",
                            "condition_id": "skmel5_lfq_untreated",
                            "control_condition_id": "",
                            "biological_replicate": str(rep_num),
                            "technical_replicate": "",
                            "run_id": f"skmel5_lfq_rep{rep_num}",
                            "organism_name": "Homo sapiens",
                            "mhc_class": "I",
                            "mhc_allele_set": _STOPFER_SKMEL5_HLA1,
                            "measured_pool": "hla_class_i_elution",
                            "acquisition_mode": "DDA",
                            "search_engine": "Proteome Discoverer",
                            "quantification_method": "DDA_LFQ_area",
                            "peptide": pep,
                            "peptide_modifications_raw": mods,
                            "parent_protein_raw": parent,
                            "precursor_charge": "",
                            "quantity_kind": "area",
                            "quantitative_value": q_val,
                            "quantitative_raw": q_raw,
                            "value_status": v_status,
                            "measurement_unit": "peak_area",
                            "quantity_scale": "raw",
                            "normalization_method": "",
                            "lod_value": lod_v,
                            "lloq_value": lloq_v,
                            "eligibility_status": "admitted"
                            if v_status in {"observed", "zero_reported"}
                            else "retained_non_observed",
                            "source_conflict_note": conflict_note,
                        }
                    )
    finally:
        wb.close()
    return rows


def _parse_stopfer_2021_sd04_t1(
    xlsx_path: Path, *, pmid: int, study_label: str, accession: str, conflict_note: str
) -> list[dict[str, Any]]:
    import openpyxl

    rows: list[dict[str, Any]] = []
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        if "T1" not in wb.sheetnames:
            return rows
        ws = wb["T1"]
        # Side-by-side table: abundance block is strictly cols F..J (indices 5..9).
        for r_idx, row in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
            if not row or len(row) <= 7 or not row[5]:
                continue
            pep = _NON_AA_RE.sub("", str(row[5]).strip().upper())
            if not pep:
                continue
            prot = str(row[6] or "").strip()
            gene = str(row[9] or "").strip().strip("'") if len(row) > 9 else ""
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(row[7])
            mid = _deterministic_measurement_id(
                "stopfer_2021_surequant_isomhc", ("sd04_t1", r_idx, pep)
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "stopfer_2021_surequant_isomhc",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"stopfer2021:sd04:T1:r{r_idx}",
                    "source_file": xlsx_path.name,
                    "source_locator": f"T1!H{r_idx}",
                    "sample_id": "stopfer2021:tumor:T1",
                    "sample_label": "Primary Melanoma Tumor T1",
                    "condition_id": "melanoma_biopsy_T1",
                    "control_condition_id": "",
                    "biological_replicate": "1",
                    "technical_replicate": "",
                    "run_id": "tumor_T1_discovery_ms1",
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": "",
                    "measured_pool": "primary_tumor_hla_class_i_elution",
                    "acquisition_mode": "DDA",
                    "search_engine": "Proteome Discoverer",
                    "quantification_method": "DDA_MS1_abundance",
                    "peptide": pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": gene or prot,
                    "precursor_charge": "",
                    "quantity_kind": "abundance",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                    "source_conflict_note": conflict_note,
                }
            )
    finally:
        wb.close()
    return rows


def _parse_stopfer_2021_skyline_transitions(
    xlsx_path: Path,
    *,
    is_tumor: bool,
    pmid: int,
    study_label: str,
    accession: str,
    conflict_note: str,
) -> list[dict[str, Any]]:
    from .iso18_calibration import (
        iso18_calibration_source_contract,
        parse_skmel5_binimetinib_transitions,
    )

    rows: list[dict[str, Any]] = []
    if not is_tumor:
        trans_df = parse_skmel5_binimetinib_transitions(xlsx_path)
        if trans_df.empty:
            return rows
        contract_reps = iso18_calibration_source_contract()["skmel5_replicate_design"]["replicates"]
        grouped = trans_df.groupby(
            ["peptide", "modified_sequence", "replicate_id", "precursor_charge"],
            dropna=False,
            sort=True,
        )
        for key, grp in grouped:
            if not isinstance(key, tuple) or len(key) != 4:
                continue
            pep_base, mod_seq, rep_name, charge = key
            pep = _NON_AA_RE.sub("", str(pep_base or "").strip().upper())
            if not pep:
                continue
            mod_str = str(mod_seq or "").strip()
            is_heavy = bool(_BRACKET_MOD_RE.search(mod_str))
            pool = "surequant_internal_standard_transition" if is_heavy else "hla_class_i_elution"
            rep_str = str(rep_name or "")
            rep_meta = contract_reps.get(rep_str, {})
            arm = str(rep_meta.get("arm") or "unknown")
            cond_id = f"skmel5_{arm}"
            ctrl_id = "" if arm == "vehicle_dmso" else "skmel5_vehicle_dmso"
            bio_rep = str(rep_meta.get("replicate_index") or "")
            series = str(rep_meta.get("series") or "")
            areas = pd.to_numeric(grp["transition_area"], errors="coerce")
            if areas.notna().any():
                total_area = float(areas.sum())
                v_status = "zero_reported" if total_area == 0.0 else "observed"
                q_raw = repr(total_area)
            else:
                total_area = math.nan
                v_status = "missing"
                q_raw = ""
            mid = _deterministic_measurement_id(
                "stopfer_2021_surequant_isomhc",
                ("skmel5_skyline", pep, mod_str, rep_str, str(charge)),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "stopfer_2021_surequant_isomhc",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"stopfer2021:skmel5_skyline:{rep_str}:{mod_str}",
                    "source_file": xlsx_path.name,
                    "source_locator": f"n_transitions={len(grp)};series={series}",
                    "sample_id": f"stopfer2021:skmel5_surequant:{rep_str}",
                    "sample_label": rep_str,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": bio_rep,
                    "technical_replicate": series,
                    "run_id": rep_str,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": "" if is_heavy else _STOPFER_SKMEL5_HLA1,
                    "measured_pool": pool,
                    "acquisition_mode": "SureQuant",
                    "search_engine": "Skyline",
                    "quantification_method": "SureQuant_IsoMHC",
                    "peptide": pep,
                    "peptide_modifications_raw": mod_str if is_heavy else "",
                    "parent_protein_raw": "",
                    "precursor_charge": str(charge) if pd.notna(charge) else "",
                    "quantity_kind": "area",
                    "quantitative_value": total_area,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": math.nan,
                    "lloq_value": math.nan,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                    "source_conflict_note": conflict_note,
                }
            )
        return rows

    # Tumor biopsy Skyline transition export (Tumors_TransitionResults.xlsx)
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        headers = [str(c or "").strip() for c in next(it)]
        col_idx = {h: i for i, h in enumerate(headers)}
        accum: dict[tuple[str, str, str, str], list[float | None]] = {}
        for row in it:
            if not row:
                continue
            pep_raw = row[col_idx["Peptide"]] if "Peptide" in col_idx else None
            if not pep_raw:
                continue
            pep = _NON_AA_RE.sub("", str(pep_raw).strip().upper())
            if not pep:
                continue
            mod_str = str(row[col_idx["Modified Sequence"]] or "").strip()
            rep_str = str(row[col_idx["Replicate"]] or "").strip()
            chg_raw = row[col_idx["Precursor Charge"]] if "Precursor Charge" in col_idx else ""
            chg_str = str(chg_raw).strip() if chg_raw is not None else ""
            area_raw = row[col_idx["Area"]] if "Area" in col_idx else None
            val, _, st, _, _ = parse_quantitative_cell(area_raw)
            accum.setdefault((pep, mod_str, rep_str, chg_str), []).append(
                val if st in {"observed", "zero_reported"} else None
            )
    finally:
        wb.close()

    for (pep, mod_str, rep_str, chg_str), vals in sorted(accum.items()):
        is_heavy = bool(_BRACKET_MOD_RE.search(mod_str))
        pool = (
            "surequant_internal_standard_transition"
            if is_heavy
            else "primary_tumor_hla_class_i_elution"
        )
        valid = [v for v in vals if v is not None]
        if valid:
            total_area = float(sum(valid))
            v_status = "zero_reported" if total_area == 0.0 else "observed"
            q_raw = repr(total_area)
        else:
            total_area = math.nan
            v_status = "missing"
            q_raw = ""
        mid = _deterministic_measurement_id(
            "stopfer_2021_surequant_isomhc",
            ("tumors_skyline", pep, mod_str, rep_str, chg_str),
        )
        rows.append(
            {
                "measurement_id": mid,
                "dataset_id": "stopfer_2021_surequant_isomhc",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": f"stopfer2021:tumors_skyline:{rep_str}:{mod_str}",
                "source_file": xlsx_path.name,
                "source_locator": f"n_transitions={len(vals)}",
                "sample_id": f"stopfer2021:tumor_surequant:{rep_str}",
                "sample_label": f"Primary Melanoma Tumor {rep_str}",
                "condition_id": f"melanoma_biopsy_{rep_str}",
                "control_condition_id": "",
                "biological_replicate": "1",
                "technical_replicate": "",
                "run_id": rep_str,
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "measured_pool": pool,
                "quantification_method": "SureQuant_IsoMHC",
                "peptide": pep,
                "peptide_modifications_raw": mod_str if is_heavy else "",
                "parent_protein_raw": "",
                "precursor_charge": chg_str,
                "quantity_kind": "area",
                "quantitative_value": total_area,
                "quantitative_raw": q_raw,
                "value_status": v_status,
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "normalization_method": "",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "eligibility_status": "admitted"
                if v_status in {"observed", "zero_reported"}
                else "retained_non_observed",
                "source_conflict_note": conflict_note,
            }
        )
    return rows


def parse_stopfer_2021_quantitative_tables(source_dir: str | Path) -> pd.DataFrame:
    """Ingest Stopfer 2021 (PXD024917 / PMC8449407) quantitative & calibration tables (#24)."""
    from .iso18_calibration import parse_iso18_calibration_workbooks

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("stopfer_2021_surequant_isomhc", {})
    pmid = int(reg.get("pmid", 34497125))
    study_label = str(reg.get("study_label") or "Stopfer 2021 — SureQuant-IsoMHC")
    accession = ";".join(reg.get("source_accessions") or ("PXD024917",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    rows: list[dict[str, Any]] = []

    sd02 = root / "pnas.2111173118.sd02.xlsx"
    if sd02.is_file():
        rows.extend(
            _parse_stopfer_2021_sd02(
                sd02,
                pmid=pmid,
                study_label=study_label,
                accession=accession,
                conflict_note=conflict_note,
            )
        )

    sd04 = root / "pnas.2111173118.sd04.xlsx"
    if sd04.is_file():
        rows.extend(
            _parse_stopfer_2021_sd04_t1(
                sd04,
                pmid=pmid,
                study_label=study_label,
                accession=accession,
                conflict_note=conflict_note,
            )
        )

    # S3A/S3B known-dose Iso18 calibration spikes (kept in distinct calibration pools)
    if (
        (root / "pnas.2111173118.sd01.xlsx").is_file()
        and (root / "pnas.2111173118.sd03.xlsx").is_file()
        and (root / "pnas.2111173118.sd06.xlsx").is_file()
    ):
        cal = parse_iso18_calibration_workbooks(root)
        cal_df = cal["calibration_measurements"]
        for rec in cal_df.to_dict("records"):
            pep = _NON_AA_RE.sub("", _scalar_str(rec.get("peptide")).strip().upper())
            if not pep:
                continue
            sheet = _scalar_str(rec.get("source_sheet"))
            pool = (
                "iso18_direct_spike_calibration"
                if sheet == "DatasetS3A"
                else "iso18_hipmhc_calibration"
            )
            dose = rec.get("nominal_standard_amount_fmol")
            dose_tag = f"{dose}fmol" if pd.notna(dose) else "unknown_dose"
            col_lbl = _scalar_str(rec.get("source_ordinal_column"))
            raw_sig = (
                rec.get("reported_signal_area")
                if pd.notna(rec.get("reported_signal_area"))
                else rec.get("reported_signal_raw")
            )
            q_val, q_raw, parsed_status, lod_v, lloq_v = parse_quantitative_cell(raw_sig)
            val_state = _scalar_str(rec.get("value_state"))
            if val_state == "literal_blank":
                v_status = "missing"
                q_val = math.nan
            else:
                v_status = parsed_status
            mid = _deterministic_measurement_id(
                "stopfer_2021_surequant_isomhc",
                ("sd03_cal", sheet, rec.get("source_cell"), pep, dose_tag, col_lbl),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "stopfer_2021_surequant_isomhc",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"stopfer2021:{sheet}:{_scalar_str(rec.get('source_cell'))}",
                    "source_file": "pnas.2111173118.sd03.xlsx",
                    "source_locator": f"{sheet}!{_scalar_str(rec.get('source_cell'))}",
                    "sample_id": f"stopfer2021:{pool}:{dose_tag}:col{col_lbl}",
                    "sample_label": f"{sheet} {dose_tag} col {col_lbl}",
                    "condition_id": f"{pool}_{dose_tag}",
                    "control_condition_id": "",
                    "biological_replicate": col_lbl,
                    "technical_replicate": "",
                    "run_id": _scalar_str(rec.get("verified_acquisition_replicate")),
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": "",
                    "measured_pool": pool,
                    "acquisition_mode": "SureQuant",
                    "search_engine": "Skyline",
                    "quantification_method": "SureQuant_IsoMHC",
                    "peptide": pep,
                    "peptide_modifications_raw": _scalar_str(rec.get("modified_sequence")),
                    "parent_protein_raw": _scalar_str(rec.get("gene")),
                    "precursor_charge": "",
                    "quantity_kind": "area",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": "calibration_standard",
                    "source_conflict_note": conflict_note,
                }
            )

    skmel5_trans = root / "SKMEL5_Transitions_DMSO_MEKi.xlsx"
    if skmel5_trans.is_file():
        rows.extend(
            _parse_stopfer_2021_skyline_transitions(
                skmel5_trans,
                is_tumor=False,
                pmid=pmid,
                study_label=study_label,
                accession=accession,
                conflict_note=conflict_note,
            )
        )

    tumors_trans = root / "Tumors_TransitionResults.xlsx"
    if tumors_trans.is_file():
        rows.extend(
            _parse_stopfer_2021_skyline_transitions(
                tumors_trans,
                is_tumor=True,
                pmid=pmid,
                study_label=study_label,
                accession=accession,
                conflict_note=conflict_note,
            )
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_pollock_2021_tomahaq_tables(source_dir: str | Path) -> pd.DataFrame:
    """Ingest Pollock 2021 (MSV000086582 / NeoToma2021) TOMAHAQ MS3 & untargeted TMT tables (#24)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("pollock_2021_tomahaq", {})
    pmid = int(reg.get("pmid", 34129938))
    study_label = str(reg.get("study_label") or "Pollock 2021 — TOMAHAQ")
    accession = ";".join(reg.get("source_accessions") or ("MSV000086582",))

    rows: list[dict[str, Any]] = []

    # 1. Targeted TOMAHAQ MS3 (Fig4C toma1..3.csv mapped via 4_targets_1..3.csv)
    toma_channels = [
        ("MS3Quant2", "Control", "idadpgkg_mc38_ifn_gamma_control", ""),
        (
            "MS3Quant6",
            "Dox",
            "idadpgkg_mc38_ifn_gamma_doxycycline",
            "idadpgkg_mc38_ifn_gamma_control",
        ),
        (
            "MS3Quant9",
            "Both",
            "idadpgkg_mc38_ifn_gamma_doxycycline_dtag_13",
            "idadpgkg_mc38_ifn_gamma_control",
        ),
        (
            "MS3Quant10",
            "dTag",
            "idadpgkg_mc38_ifn_gamma_dtag_13",
            "idadpgkg_mc38_ifn_gamma_control",
        ),
    ]
    for list_idx in (1, 2, 3):
        toma_path = root / f"toma{list_idx}.csv"
        map_path = root / f"4_targets_{list_idx}.csv"
        if not (toma_path.is_file() and map_path.is_file()):
            continue
        tmap_df = pd.read_csv(map_path, header=None, names=["Protein", "Peptide"])
        tmap = dict(
            zip(
                tmap_df["Protein"].astype("string").str.strip(),
                tmap_df["Peptide"].astype("string").str.strip(),
            )
        )
        tdf = pd.read_csv(toma_path)
        for r_idx, rec in enumerate(tdf.to_dict("records"), start=1):
            prot = str(rec.get("Protein") or "").strip()
            raw_pep = str(tmap.get(prot, "")).strip()
            if not raw_pep:
                continue
            has_ox = "*" in raw_pep
            pep = _NON_AA_RE.sub("", raw_pep.upper())
            if not pep:
                continue
            mod_raw = f"Oxidation(M): {raw_pep}" if has_ox else ""
            chg_str = _opt_int_str(rec.get("z"))
            ms2_scan_str = _opt_int_str(rec.get("MS2ScanNumber"))
            sps_str = _opt_int_str(rec.get("MS3SPSIons"))
            loc_meta = f"row:{r_idx};ms2_scan={ms2_scan_str};sps_ions={sps_str}"
            for col_name, arm_lbl, cond_id, ctrl_id in toma_channels:
                if col_name not in rec:
                    continue
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(rec.get(col_name))
                sid = f"pollock2021:toma{list_idx}:{arm_lbl}"
                mid = _deterministic_measurement_id(
                    "pollock_2021_tomahaq",
                    (f"toma{list_idx}", r_idx, pep, col_name),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "pollock_2021_tomahaq",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pollock2021:toma{list_idx}:r{r_idx}",
                        "source_file": toma_path.name,
                        "source_locator": f"{loc_meta};col={col_name}",
                        "sample_id": sid,
                        "sample_label": f"idAdpgkG MC38 {arm_lbl} (TOMAHAQ list {list_idx})",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": "1",
                        "technical_replicate": f"target_list_{list_idx}",
                        "run_id": f"toma{list_idx}",
                        "organism_name": "Mus musculus",
                        "mhc_class": "I",
                        "mhc_allele_set": "H2-K*b;H2-D*b",
                        "measured_pool": "hla_class_i_elution_tomahaq_ms3",
                        "quantification_method": "TOMAHAQ",
                        "peptide": pep,
                        "peptide_modifications_raw": mod_raw,
                        "parent_protein_raw": prot,
                        "precursor_charge": chg_str,
                        "quantity_kind": "tmt_intensity",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "tmt_reporter_intensity",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": "",
                    }
                )

    # 2. Untargeted TMT-6plex MS2 (Fig4E untargeted_MS2.csv)
    ms2_path = root / "untargeted_MS2.csv"
    if ms2_path.is_file():
        ms2_df = pd.read_csv(ms2_path)
        ms2_channels = [
            ("Intensity TMT6-127", "Control", "idadpgkg_mc38_ifn_gamma_control", ""),
            (
                "Intensity TMT6-129",
                "Dox",
                "idadpgkg_mc38_ifn_gamma_doxycycline",
                "idadpgkg_mc38_ifn_gamma_control",
            ),
            (
                "Intensity TMT6-130",
                "Both",
                "idadpgkg_mc38_ifn_gamma_doxycycline_dtag_13",
                "idadpgkg_mc38_ifn_gamma_control",
            ),
            (
                "Intensity TMT6-131",
                "dTag",
                "idadpgkg_mc38_ifn_gamma_dtag_13",
                "idadpgkg_mc38_ifn_gamma_control",
            ),
        ]
        for r_idx, rec in enumerate(ms2_df.to_dict("records"), start=1):
            raw_seq = str(rec.get("Peptide") or "").strip()
            if not raw_seq:
                continue
            m_flank = _PEAKS_FLANK_RE.match(raw_seq)
            inner = m_flank.group(1) if m_flank else raw_seq
            pep = _NON_AA_RE.sub("", _PAREN_MOD_RE.sub("", inner).upper())
            if not pep:
                continue
            ptm = str(rec.get("PTM") or "").strip()
            mod_raw = f"{inner}; {ptm}" if ptm else (inner if inner != pep else "")
            prot = str(rec.get("Protein Accession") or "").strip()
            scan = str(rec.get("Scan") or "").strip()
            for col_name, arm_lbl, cond_id, ctrl_id in ms2_channels:
                if col_name not in rec:
                    continue
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(rec.get(col_name))
                sid = f"pollock2021:untargeted_ms2:{arm_lbl}"
                mid = _deterministic_measurement_id(
                    "pollock_2021_tomahaq",
                    ("untargeted_ms2", r_idx, pep, col_name),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "pollock_2021_tomahaq",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pollock2021:untargeted_ms2:r{r_idx}",
                        "source_file": ms2_path.name,
                        "source_locator": f"row:{r_idx};scan={scan};col={col_name}",
                        "sample_id": sid,
                        "sample_label": f"idAdpgkG MC38 {arm_lbl} (untargeted TMT-MS2)",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": "1",
                        "technical_replicate": "",
                        "run_id": str(rec.get("Source File") or "untargeted_MS2"),
                        "organism_name": "Mus musculus",
                        "mhc_class": "I",
                        "mhc_allele_set": "H2-K*b;H2-D*b",
                        "measured_pool": "hla_class_i_elution_untargeted_tmt",
                        "quantification_method": "TMT6plex_MS2",
                        "peptide": pep,
                        "peptide_modifications_raw": mod_raw,
                        "parent_protein_raw": prot,
                        "precursor_charge": "",
                        "quantity_kind": "tmt_intensity",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "tmt_reporter_intensity",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": "",
                    }
                )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_wu_2019_lc_mrm_table(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Wu 2019 (PMID 31253788 / PMC6599079) MOESM5 absolute copies-per-cell table (#24)."""
    import openpyxl

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("wu_2019_lc_mrm", {})
    pmid = int(reg.get("pmid", 31253788))
    study_label = str(reg.get("study_label") or "Wu 2019 — LC-MRM copies/cell")
    accession = ";".join(reg.get("source_accessions") or ("PMC6599079",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()
    epitope_table: dict[str, dict[str, str]] = reg.get("epitope_table") or {}

    arm_map = {
        "DC2.4 | direct infection": ("dc2_4_direct_infection", "DC2.4 direct PR8 infection"),
        "LET1 | direct infection": ("let1_direct_infection", "LET1 direct PR8 infection"),
        "A549>Mutu | Cross-presentation": (
            "a549_mutu_cross_presentation",
            "A549->MutuDC PR8 cross-presentation",
        ),
    }

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb["Direct&Cross-presentation"]
        grid = [list(r[:25]) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    rows: list[dict[str, Any]] = []
    cur_cond_id = ""
    cur_arm_label = ""
    cur_headers: list[tuple[int, str]] = []

    for r_idx, row in enumerate(grid, start=1):
        first = str(row[0] or "").strip() if row else ""
        if first in arm_map:
            cur_cond_id, cur_arm_label = arm_map[first]
            cur_headers = [
                (c_idx, str(cell).strip())
                for c_idx, cell in enumerate(row[1:], start=1)
                if cell is not None and str(cell).strip()
            ]
            continue
        if not cur_cond_id or not first.lower().startswith("replicate"):
            continue
        rep_num = re.sub(r"[^0-9]", "", first) or first
        for c_idx, ep_label in cur_headers:
            ep_meta = epitope_table.get(ep_label)
            if not ep_meta:
                continue
            pep = str(ep_meta["peptide"]).strip().upper()
            allele = str(ep_meta["allele"]).strip()
            prot = str(ep_meta["protein"]).strip()
            raw_cell = row[c_idx] if c_idx < len(row) else None
            raw_text = str(raw_cell).strip() if raw_cell is not None else ""
            if raw_text.upper() in {"N.T.", "NT", "NOT TESTED"}:
                q_val, q_raw, v_status, lod_v, lloq_v = (
                    math.nan,
                    raw_text,
                    "unsearched",
                    math.nan,
                    math.nan,
                )
            else:
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_cell)
            sid = f"wu2019:{cur_cond_id}:rep{rep_num}"
            mid = _deterministic_measurement_id(
                "wu_2019_lc_mrm",
                (cur_cond_id, rep_num, ep_label, pep, allele),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "wu_2019_lc_mrm",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"wu2019:MOESM5:r{r_idx}",
                    "source_file": path.name,
                    "source_locator": f"Direct&Cross-presentation!R{r_idx}C{c_idx + 1}",
                    "sample_id": sid,
                    "sample_label": f"{cur_arm_label} Replicate {rep_num}",
                    "condition_id": cur_cond_id,
                    "control_condition_id": "",
                    "biological_replicate": rep_num,
                    "technical_replicate": "",
                    "run_id": sid,
                    "organism_name": "Mus musculus",
                    "mhc_class": "I",
                    "mhc_allele_set": allele,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "LC_MRM",
                    "peptide": pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": f"{prot} ({ep_label})",
                    "precursor_charge": "",
                    "quantity_kind": "copies_per_cell",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "copies_per_cell",
                    "quantity_scale": "absolute",
                    "normalization_method": "AQUA_heavy_standard_curve",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                    "source_conflict_note": conflict_note,
                }
            )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


_BRACKET_MOD_RE = re.compile(r"\[[^\]]*\]")


def _parse_maxquant_id_evidence(raw_id_type: object) -> str:
    """Map MaxQuant 'Identification type' cell to canonical ``ms_id_evidence`` token."""
    text = str(raw_id_type or "").strip().lower()
    if "ms/ms" in text or "msms" in text:
        return "msms"
    if "matching" in text:
        return "match_between_runs"
    return "unreported"


def _is_maxquant_flagged(val: object) -> bool:
    return str(val or "").strip() == "+"


def parse_temponeras_2022_erap2i_table(peptides_txt: str | Path) -> pd.DataFrame:
    """Parse Temponeras 2022 (PMID 35163832 / PXD029895) MOLT-4 ERAP2i MaxQuant peptides (#1094)."""
    path = Path(peptides_txt)
    reg = load_quantitative_ms_registry().get("temponeras_2022_erap2i", {})
    pmid = int(reg.get("pmid", 35163832))
    study_label = str(reg.get("study_label") or "Temponeras 2022 — MOLT-4 ERAP2i (DG011A)")
    accession = ";".join(reg.get("source_accessions") or ("PXD029895", "PMC8836666"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()
    mhc_alleles = "HLA-A*01:01;HLA-A*25:01;HLA-B*18:01;HLA-B*57:01;HLA-C*06:02;HLA-C*12:03"

    df = pd.read_csv(path, sep="\t", low_memory=False)
    run_re = re.compile(r"^Intensity (Control|DG001)_(\d+)_(\d+)$")
    run_specs: list[tuple[str, str, str, str, str, str, str]] = []
    for col in df.columns:
        m = run_re.match(str(col))
        if not m:
            continue
        arm_raw, bio_rep, tech_rep = m.groups()
        run_tag = f"{arm_raw}_{bio_rep}_{tech_rep}"
        id_col = f"Identification type {run_tag}"
        if arm_raw == "Control":
            cond_id, ctrl_id = "molt4_control", ""
        else:
            cond_id, ctrl_id = "molt4_dg011a_1um", "molt4_control"
        run_specs.append((str(col), id_col, run_tag, cond_id, ctrl_id, bio_rep, tech_rep))

    rows: list[dict[str, Any]] = []
    for r_idx, rec in enumerate(df.to_dict("records"), start=1):
        if _is_maxquant_flagged(rec.get("Reverse")) or _is_maxquant_flagged(
            rec.get("Potential contaminant")
        ):
            continue
        pep = _NON_AA_RE.sub("", str(rec.get("Sequence") or "").strip().upper())
        if not pep:
            continue
        parent = str(
            rec.get("Leading razor protein") or rec.get("Proteins") or rec.get("Gene names") or ""
        ).strip()
        if parent.lower() == "nan":
            parent = ""
        charges_raw = str(rec.get("Charges") or "").strip()
        if charges_raw.lower() == "nan":
            charges_raw = ""
        for int_col, id_col, run_tag, cond_id, ctrl_id, bio_rep, tech_rep in run_specs:
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(rec.get(int_col))
            ms_ev = _parse_maxquant_id_evidence(rec.get(id_col))
            if v_status == "observed" or (v_status == "zero_reported" and ms_ev == "msms"):
                elig = "admitted"
            else:
                elig = "unobserved_in_run"
            sid = f"temponeras2022:{run_tag}"
            mid = _deterministic_measurement_id(
                "temponeras_2022_erap2i",
                (r_idx, pep, run_tag),
            )
            lbl_prefix = "MOLT-4 Control" if cond_id == "molt4_control" else "MOLT-4 DG011A 1uM"
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "temponeras_2022_erap2i",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"pxd029895:peptides:r{r_idx}",
                    "source_file": path.name,
                    "source_locator": f"row:{r_idx};col={int_col}",
                    "sample_id": sid,
                    "sample_label": f"{lbl_prefix} rep {bio_rep}.{tech_rep}",
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": bio_rep,
                    "technical_replicate": tech_rep,
                    "run_id": run_tag,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": mhc_alleles,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_MaxQuant_intensity",
                    "peptide": pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": parent,
                    "precursor_charge": charges_raw,
                    "quantity_kind": "intensity",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": elig,
                    "source_conflict_note": conflict_note,
                    "ms_id_evidence": ms_ev,
                }
            )
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_a375_2025_erap1_workbook(mmc2_xlsx: str | Path) -> pd.DataFrame:
    """Parse A-375 2025 (PMID 40189142 / PMC12136889) ERAP1 KO & inhibitor workbook (#1094)."""
    import openpyxl

    path = Path(mmc2_xlsx)
    reg = load_quantitative_ms_registry().get("a375_2025_erap1_ko_inh", {})
    pmid = int(reg.get("pmid", 40189142))
    study_label = str(reg.get("study_label") or "A-375 2025 — ERAP1 KO & allosteric inhibitor")
    accession = ";".join(reg.get("source_accessions") or ("PXD054494", "PXD054491", "PMC12136889"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()
    mhc_alleles = "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01"

    cond_map = {
        "WT": ("a375_wt", "", "A-375 WT"),
        "ERAP1_KO": ("a375_erap1_ko", "a375_wt", "A-375 ERAP1 KO"),
        "Inhibitor": (
            "a375_erap1_inhibitor_10um",
            "a375_wt",
            "A-375 ERAP1 inhibitor 10uM",
        ),
    }

    rows: list[dict[str, Any]] = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        # 1. Precursor-level DIA MaxLFQ reports (Report 1 & Report 2)
        for report_num, sheet_name in (
            (1, "Report 1 blanks removed"),
            (2, "Report 2 blanks removed"),
        ):
            if sheet_name not in wb.sheetnames:
                continue
            ws = wb[sheet_name]
            it = ws.iter_rows(values_only=True)
            header_raw = next(it, None)
            if not header_raw:
                continue
            h_idx = {str(h or "").strip(): i for i, h in enumerate(header_raw)}

            def _cell(row: tuple[Any, ...], name: str, col_map: dict[str, int] = h_idx) -> Any:
                idx = col_map.get(name)
                return row[idx] if idx is not None and idx < len(row) else None

            for r_idx, row in enumerate(it, start=2):
                if not row:
                    continue
                is_decoy = _cell(row, "EG.IsDecoy")
                if str(is_decoy).strip().lower() in {"true", "1", "yes"}:
                    continue
                cond_raw = str(_cell(row, "R.Condition") or "").strip()
                if cond_raw not in cond_map:
                    continue
                cond_id, ctrl_id, cond_lbl = cond_map[cond_raw]
                pep = _NON_AA_RE.sub(
                    "", str(_cell(row, "PEP.StrippedSequence") or "").strip().upper()
                )
                if not pep:
                    continue
                mod_raw = str(_cell(row, "EG.IntModifiedPeptide") or "").strip().strip("_")
                if mod_raw == pep:
                    mod_raw = ""
                parent = str(_cell(row, "PG.ProteinGroups") or "").strip()
                fname = str(_cell(row, "R.FileName") or "").strip()
                rep_str = _opt_int_str(_cell(row, "R.Replicate"))
                # PMC12136889 Experimental Design (#1228): each report/arm has 2 biological stems
                # (e.g. 15467 & 15468) each injected in 3 technical repeats (_1, _2, _3).
                if "_" in fname:
                    stem_tok, tech_tok = fname.rsplit("_", 1)
                    bio_rep = f"report_{report_num}_{stem_tok}" if stem_tok else rep_str
                    tech_rep = f"tech_{tech_tok}" if tech_tok else f"report_{report_num}"
                else:
                    bio_rep = rep_str
                    tech_rep = f"report_{report_num}"
                chg_str = _opt_int_str(_cell(row, "FG.Charge"))
                is_imputed = str(_cell(row, "EG.IsImputed")).strip().lower() in {
                    "true",
                    "1",
                    "yes",
                }
                # Recover Spectronaut EG.Qvalue, EG.ApexRT (minutes), EG.iRTEmpirical, EG.iRTPredicted (#1856)
                eg_qval, _, _, _, _ = parse_quantitative_cell(_cell(row, "EG.Qvalue"))
                if not math.isnan(eg_qval):
                    eg_qval = min(max(eg_qval, 0.0), 1.0)
                eg_rt, _, _, _, _ = parse_quantitative_cell(_cell(row, "EG.ApexRT"))
                if not math.isnan(eg_rt) and eg_rt < 0.0:
                    eg_rt = math.nan
                eg_irt_emp, _, _, _, _ = parse_quantitative_cell(_cell(row, "EG.iRTEmpirical"))
                eg_irt_pred, _, _, _, _ = parse_quantitative_cell(_cell(row, "EG.iRTPredicted"))
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(
                    _cell(row, "FG.Quantity")
                )
                if is_imputed:
                    elig = "imputed_value"
                    q_ev_type = "imputed"
                elif v_status in {"observed", "zero_reported"}:
                    elig = "admitted"
                    q_ev_type = "dia_direct_fragment"
                else:
                    elig = "retained_non_observed"
                    q_ev_type = "unobserved"
                sid = f"a375_2025:r{report_num}:{cond_raw}:{fname}"
                mid = _deterministic_measurement_id(
                    "a375_2025_erap1_ko_inh",
                    (sheet_name, r_idx, fname, pep, mod_raw, chg_str),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "a375_2025_erap1_ko_inh",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pmc12136889:report{report_num}:r{r_idx}",
                        "source_file": path.name,
                        "source_locator": f"{sheet_name}!R{r_idx}",
                        "sample_id": sid,
                        "sample_label": f"{cond_lbl} Report {report_num} ({fname})",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": bio_rep,
                        "technical_replicate": tech_rep,
                        "run_id": fname,
                        "organism_name": "Homo sapiens",
                        "mhc_class": "I",
                        "mhc_allele_set": mhc_alleles,
                        "measured_pool": "hla_class_i_elution",
                        "quantification_method": "DIA_Spectronaut_MaxLFQ",
                        "peptide": pep,
                        "peptide_modifications_raw": mod_raw,
                        "parent_protein_raw": parent,
                        "precursor_charge": chg_str,
                        "quantity_kind": "lfq_intensity",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "normalized",
                        "normalization_method": str(_cell(row, "E.LFQMethod") or "MaxLFQ"),
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": elig,
                        "source_conflict_note": conflict_note,
                        "quantification_level": "precursor",
                        "is_imputed": is_imputed,
                        "is_match_between_runs": False,
                        "identification_qvalue": eg_qval,
                        "retention_time_min": eg_rt,
                        "irt": eg_irt_emp,
                        "irt_predicted": eg_irt_pred,
                        "ms_id_evidence": "msms",
                        "quant_evidence_type": q_ev_type,
                    }
                )

        # 2. Pre-computed differential contrast sheets (Inhibitor/WT and ERAP1_KO/WT)
        for sheet_name, cond_id, ctrl_id, arm_lbl in (
            (
                "candidates merged inh_wt",
                "a375_erap1_inhibitor_10um",
                "a375_wt",
                "A-375 ERAP1 inhibitor 10uM vs WT",
            ),
            (
                "candidates merged ko_wt",
                "a375_erap1_ko",
                "a375_wt",
                "A-375 ERAP1 KO vs WT",
            ),
        ):
            if sheet_name not in wb.sheetnames:
                continue
            ws = wb[sheet_name]
            it = ws.iter_rows(values_only=True)
            header_raw = next(it, None)
            if not header_raw:
                continue
            h_idx = {str(h or "").strip(): i for i, h in enumerate(header_raw)}

            def _cval(row: tuple[Any, ...], name: str, col_map: dict[str, int] = h_idx) -> Any:
                idx = col_map.get(name)
                return row[idx] if idx is not None and idx < len(row) else None

            for r_idx, row in enumerate(it, start=2):
                if not row:
                    continue
                pep = _NON_AA_RE.sub("", str(_cval(row, "Peptide Sequence") or "").strip().upper())
                if not pep:
                    continue
                run_num = _opt_int_str(_cval(row, "Run"))
                parent = str(_cval(row, "ProteinGroups") or _cval(row, "UniProtIds") or "").strip()
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(
                    _cval(row, "AVG Log2 Ratio")
                )
                q_pval, _pr, _ps, _, _ = parse_quantitative_cell(_cval(row, "Qvalue"))
                if not math.isnan(q_pval):
                    q_pval = min(max(q_pval, 0.0), 1.0)
                sid = f"a375_2025:contrast:{cond_id}:run{run_num}"
                mid = _deterministic_measurement_id(
                    "a375_2025_erap1_ko_inh",
                    (sheet_name, r_idx, run_num, pep),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "a375_2025_erap1_ko_inh",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pmc12136889:{sheet_name}:r{r_idx}",
                        "source_file": path.name,
                        "source_locator": f"{sheet_name}!R{r_idx}",
                        "sample_id": sid,
                        "sample_label": f"{arm_lbl} (Report {run_num} summary)",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": f"report_{run_num}" if run_num else "",
                        "technical_replicate": "",
                        "run_id": f"report_{run_num}" if run_num else "",
                        "organism_name": "Homo sapiens",
                        "mhc_class": "I",
                        "mhc_allele_set": mhc_alleles,
                        "measured_pool": "hla_class_i_elution_differential_contrast",
                        "quantification_method": "DIA_Spectronaut_MaxLFQ",
                        "peptide": pep,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": parent,
                        "precursor_charge": "",
                        "quantity_kind": "log2_fold_change",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "log2_fold_change",
                        "quantity_scale": "log2",
                        "normalization_method": "Spectronaut_MaxLFQ_contrast",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "differential_summary"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": conflict_note,
                        "log2_fc_vs_control": q_val,
                        "adj_pvalue": q_pval,
                        "ms_id_evidence": "unreported",
                        "quant_evidence_type": "unknown",
                    }
                )
    finally:
        wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_a375_2025_bulk_proteome(
    pg_matrix_tsv: str | Path,
    key_xlsx: str | Path,
) -> pd.DataFrame:
    """Parse A-375 2025 unimputed DIA-NN whole-cell proteome (PRIDE PXD060572, #1094).

    Pairs ``Stratikos_30431_181224_report.pg_matrix.tsv`` (9,403 protein groups x 36 runs)
    with ``KEY_30431.xlsx`` (4 biological replicates x 3 technical injections per arm:
    ``WT_1..4``, ``Compound_1..4``, ``ERAP1_KO_1..4``). Preserves raw unimputed MaxLFQ
    intensities with explicit ``missing`` status for NaN cells rather than using the
    Perseus-imputed supplement ``mmc3.xlsx``.
    """
    import openpyxl

    pg_path = Path(pg_matrix_tsv)
    key_path = Path(key_xlsx)
    reg = load_quantitative_ms_registry().get("a375_2025_erap1_ko_inh", {})
    pmid = int(reg.get("pmid", 40189142))
    study_label = str(reg.get("study_label") or "A-375 2025 — ERAP1 KO & allosteric inhibitor")
    accession = ";".join(
        reg.get("source_accessions")
        or ("PXD054494", "PXD054491", "PXD060572", "PXD060575", "PMC12136889")
    )
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    key_map: dict[str, tuple[str, str, str, str]] = {}
    wb = openpyxl.load_workbook(key_path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx == 0 or not row or row[0] is None or row[1] is None:
                continue
            raw_num = _opt_int_str(row[0])
            bio_label = str(row[1]).strip()
            if not raw_num or not bio_label:
                continue
            bio_upper = bio_label.upper()
            if bio_upper.startswith("WT_"):
                cond_id, ctrl_id, cond_lbl = "a375_wt", "", "A-375 WT"
                bio_rep = bio_label.split("_", 1)[1]
            elif bio_upper.startswith("COMPOUND_"):
                cond_id, ctrl_id, cond_lbl = (
                    "a375_erap1_inhibitor_10um",
                    "a375_wt",
                    "A-375 ERAP1 inhibitor 10uM",
                )
                bio_rep = bio_label.split("_", 1)[1]
            elif bio_upper.startswith("ERAP1_KO_"):
                cond_id, ctrl_id, cond_lbl = "a375_erap1_ko", "a375_wt", "A-375 ERAP1 KO"
                bio_rep = bio_label.split("_")[-1]
            else:
                continue
            key_map[raw_num] = (cond_id, ctrl_id, cond_lbl, bio_rep)
    finally:
        wb.close()

    if not key_map:
        raise ValueError(f"No valid A-375 sample key entries parsed from {key_path}")

    df_pg = pd.read_csv(pg_path, sep="\t", low_memory=False)
    run_cols: list[tuple[str, str, str, str, str, str, str]] = []
    for col in df_pg.columns:
        col_str = str(col)
        m = re.search(r"(\d+)_(\d+)\.raw$", col_str, flags=re.IGNORECASE)
        if not m:
            continue
        file_num, tech_rep = m.group(1), m.group(2)
        mapped = key_map.get(file_num)
        if mapped is None:
            continue
        cond_id, ctrl_id, cond_lbl, bio_rep = mapped
        run_id = f"{file_num}_{tech_rep}"
        run_cols.append((col_str, run_id, cond_id, ctrl_id, cond_lbl, bio_rep, tech_rep))

    if not run_cols:
        raise ValueError(f"No mapped DIA-NN run columns found in {pg_path}")

    pg_vals = df_pg["Protein.Group"].fillna("").astype(str).tolist()
    gene_vals = (
        df_pg["Genes"].fillna("").astype(str).tolist()
        if "Genes" in df_pg.columns
        else [""] * len(df_pg)
    )
    rows: list[dict[str, Any]] = []
    for col_str, run_id, cond_id, ctrl_id, cond_lbl, bio_rep, tech_rep in run_cols:
        col_vals = df_pg[col_str].tolist()
        sid = f"a375_2025:bulk:{cond_id}:{run_id}"
        sample_lbl = f"{cond_lbl} bulk proteome ({run_id})"
        for r_idx, (pg, gene, raw_val) in enumerate(zip(pg_vals, gene_vals, col_vals), start=2):
            pg_clean = pg.strip()
            gene_clean = gene.strip()
            if not pg_clean and not gene_clean:
                continue
            parent = (
                f"{pg_clean} ({gene_clean})"
                if (pg_clean and gene_clean)
                else (pg_clean or gene_clean)
            )
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_val)
            elig = (
                "admitted" if v_status in {"observed", "zero_reported"} else "retained_non_observed"
            )
            mid = _deterministic_measurement_id(
                "a375_2025_erap1_ko_inh",
                ("bulk_pg_matrix", r_idx, run_id, pg_clean),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "a375_2025_erap1_ko_inh",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"pxd060572:pg_matrix:r{r_idx}:{run_id}",
                    "source_file": pg_path.name,
                    "source_locator": f"{pg_path.name}:row:{r_idx}:{run_id}",
                    "sample_id": sid,
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": bio_rep,
                    "technical_replicate": tech_rep,
                    "run_id": run_id,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "",
                    "mhc_allele_set": "",
                    "measured_pool": "matched_bulk_proteomics",
                    "quantification_method": "DIA_DIANN_MaxLFQ",
                    "peptide": "",
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": parent,
                    "precursor_charge": "",
                    "quantity_kind": "lfq_intensity",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "normalized",
                    "normalization_method": "DIA-NN_MaxLFQ",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": elig,
                    "source_conflict_note": conflict_note,
                    "ms_id_evidence": "msms",
                }
            )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_tsao_2024_erap_hlae_tables(source_dir: str | Path) -> pd.DataFrame:
    """Parse Tsao 2024 (PMID 39561763 / PXD052031) HLA-E AQUA fmol tables across ERAP KOs (#1094)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("tsao_2024_erap_hlae", {})
    pmid = int(reg.get("pmid", 39561763))
    study_label = str(reg.get("study_label") or "Tsao 2024 — HLA-E VL9 AQUA ERAP1/2 KO")
    accession = ";".join(reg.get("source_accessions") or ("PXD052031",))

    line_specs = [
        ("HCT_AQUA.csv", "hct116", "HCT 116", "Colon"),
        ("SCaBER_AQUA.csv", "scaber", "SCaBER", "Bladder"),
        ("NCI_AQUA.csv", "nci_h1650", "NCI-H1650", "Lung"),
    ]
    group_specs: dict[str, tuple[str, str, str, str, str]] = {
        # Group -> (cond_suffix, pert_target, pert_mode, active_mach, absent_mach)
        "NTC": (
            "ntc",
            "IFNG",
            "cytokine",
            "B2M;ERAP1;ERAP2;HLA-E;MHC;TAP1;TAP2;TAPBP",
            "",
        ),
        "ERAP1": (
            "erap1_ko",
            "ERAP1",
            "knockout",
            "B2M;ERAP2;HLA-E;MHC;TAP1;TAP2;TAPBP",
            "ERAP1",
        ),
        "ERAP2": (
            "erap2_ko",
            "ERAP2",
            "knockout",
            "B2M;ERAP1;HLA-E;MHC;TAP1;TAP2;TAPBP",
            "ERAP2",
        ),
        "ERAP1_ERAP2": (
            "erap1_erap2_dko",
            "ERAP1;ERAP2",
            "knockout",
            "B2M;HLA-E;MHC;TAP1;TAP2;TAPBP",
            "ERAP1;ERAP2",
        ),
        "HLAE_KO": (
            "hlae_ko",
            "HLA-E",
            "knockout",
            "B2M;ERAP1;ERAP2;TAP1;TAP2;TAPBP",
            "HLA-E",
        ),
        "B2M_KO": (
            "b2m_ko",
            "B2M",
            "knockout",
            "ERAP1;ERAP2;TAP1;TAP2;TAPBP",
            "B2M",
        ),
    }

    rows: list[dict[str, Any]] = []
    for fname, line_slug, cell_name, tissue in line_specs:
        csv_path = root / fname
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        for r_idx, rec in enumerate(df.to_dict("records"), start=1):
            grp = str(rec.get("Group") or "").strip()
            if grp not in group_specs:
                continue
            cond_suffix, p_target, p_mode, act_mach, abs_mach = group_specs[grp]
            cond_id = f"{line_slug}_{cond_suffix}"
            ctrl_id = "" if grp == "NTC" else f"{line_slug}_ntc"
            raw_mod_seq = str(rec.get("Peptide Modified Sequence") or "").strip()
            pep = _NON_AA_RE.sub("", _BRACKET_MOD_RE.sub("", raw_mod_seq).upper())
            if not pep:
                continue
            mod_display = str(rec.get("Peptide_mod_Sequence") or "").strip()
            mod_raw = (
                raw_mod_seq if raw_mod_seq != pep else (mod_display if mod_display != pep else "")
            )
            light_prec = str(rec.get("light Precursor") or "").strip()
            chg_count = light_prec.count("+")
            chg_str = str(chg_count) if chg_count > 0 else ""
            rep_str = _opt_int_str(rec.get("Rep"))
            raw_file = str(rec.get("Raw_file") or "").strip()
            comment = str(rec.get("Peptide_comment") or "").strip().lower()
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(rec.get("fmol_light"))
            if comment == "noise_exclude":
                v_status = "failed_qc"
                elig = "failed_qc"
            elif v_status in {"observed", "zero_reported"}:
                elig = "admitted"
            else:
                elig = "retained_non_observed"
            sid = f"tsao2024:{line_slug}:{grp}:rep{rep_str}"
            mid = _deterministic_measurement_id(
                "tsao_2024_erap_hlae",
                (fname, r_idx, grp, rep_str, raw_mod_seq),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "tsao_2024_erap_hlae",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"pxd052031:{fname}:r{r_idx}",
                    "source_file": fname,
                    "source_locator": f"row:{r_idx};comment={comment or 'ok'}",
                    "sample_id": sid,
                    "sample_label": f"{cell_name} IFN-g {grp} rep {rep_str}",
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": rep_str,
                    "technical_replicate": "",
                    "run_id": raw_file,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "nonclassical",
                    "mhc_allele_set": "HLA-E",
                    "measured_pool": "hla_e_elution",
                    "quantification_method": "AQUA_DDA_MS1_fmol",
                    "peptide": pep,
                    "peptide_modifications_raw": mod_raw,
                    "parent_protein_raw": str(
                        rec.get("Peptide_ID") or rec.get("Protein") or ""
                    ).strip(),
                    "precursor_charge": chg_str,
                    "quantity_kind": "abundance",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "fmol",
                    "quantity_scale": "absolute",
                    "normalization_method": "AQUA_heavy_200fmol_spike",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": elig,
                    "source_conflict_note": "",
                    "cell_line_name": cell_name,
                    "source_tissue": tissue,
                    "contrast_group_id": f"tsao_2024_{line_slug}_hlae",
                    "perturbation_target": p_target,
                    "perturbation_mode": p_mode,
                    "active_machinery": act_mach,
                    "absent_machinery": abs_mach,
                    "ms_id_evidence": "msms",
                }
            )
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_chen_2020_b51_erap1_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Chen 2020 (PMID 32161166 / PMC7196583) HeLa HLA-B*51:01 ERAP1 KD workbook (#1094)."""
    import openpyxl

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("chen_2020_b51_erap1_kd", {})
    pmid = int(reg.get("pmid", 32161166))
    study_label = str(reg.get("study_label") or "Chen 2020 — HeLa HLA-B*51:01 ERAP1 KD")
    accession = ";".join(reg.get("source_accessions") or ("PXD013064", "PMC7196583"))

    arm_specs = [
        (
            "Exp-1 ctr-siRNA",
            "hela_abc_ko_hla_b_51_01_control_shrna",
            "",
            "1",
            "Exp-1 Control shRNA",
        ),
        (
            "Exp-2 ctr-siRNA",
            "hela_abc_ko_hla_b_51_01_control_shrna",
            "",
            "2",
            "Exp-2 Control shRNA",
        ),
        (
            "Exp-1 ERAP1-siRNA",
            "hela_abc_ko_hla_b_51_01_erap1_shrna",
            "hela_abc_ko_hla_b_51_01_control_shrna",
            "1",
            "Exp-1 ERAP1 shRNA",
        ),
        (
            "Exp-2 ERAP1-siRNA",
            "hela_abc_ko_hla_b_51_01_erap1_shrna",
            "hela_abc_ko_hla_b_51_01_control_shrna",
            "2",
            "Exp-2 ERAP1 shRNA",
        ),
    ]

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        header_raw = next(it, None)
        if not header_raw:
            return empty_quantitative_ms_frame()
        h_idx = {str(h or "").strip(): i for i, h in enumerate(header_raw)}
        pep_col = h_idx.get("Peptide")
        acc_col = h_idx.get("Accession")
        if pep_col is None:
            return empty_quantitative_ms_frame()
        resolved_arms = [
            (h_idx[col_name], col_name, cond_id, ctrl_id, exp_rep, lbl)
            for col_name, cond_id, ctrl_id, exp_rep, lbl in arm_specs
            if col_name in h_idx
        ]
        for r_idx, row in enumerate(it, start=2):
            if not row or pep_col >= len(row) or not row[pep_col]:
                continue
            pep = _NON_AA_RE.sub("", str(row[pep_col]).strip().upper())
            if not pep:
                continue
            parent = (
                str(row[acc_col] or "").strip()
                if acc_col is not None and acc_col < len(row)
                else ""
            )
            for c_idx, col_name, cond_id, ctrl_id, exp_rep, lbl in resolved_arms:
                raw_cell = row[c_idx] if c_idx < len(row) else None
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_cell)
                sid = f"chen2020:{cond_id}:exp{exp_rep}"
                mid = _deterministic_measurement_id(
                    "chen_2020_b51_erap1_kd",
                    (r_idx, pep, col_name),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "chen_2020_b51_erap1_kd",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pmc7196583:supp:r{r_idx}",
                        "source_file": path.name,
                        "source_locator": f"{ws.title}!R{r_idx}C{c_idx + 1}",
                        "sample_id": sid,
                        "sample_label": f"HeLa.ABC-KO.B51 {lbl}",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": exp_rep,
                        "technical_replicate": "",
                        "run_id": f"exp{exp_rep}_{cond_id}",
                        "organism_name": "Homo sapiens",
                        "mhc_class": "I",
                        "mhc_allele_set": "HLA-B*51:01",
                        "measured_pool": "hla_class_i_elution",
                        "quantification_method": "DDA_MS1_intensity",
                        "peptide": pep,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": parent,
                        "precursor_charge": "",
                        "quantity_kind": "intensity",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status == "observed"
                        else "unobserved_in_run",
                        "source_conflict_note": "",
                        "ms_id_evidence": "msms" if v_status == "observed" else "unreported",
                    }
                )
    finally:
        wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_sanz_bravo_2018b_erap2_table(peptides_txt: str | Path) -> pd.DataFrame:
    """Parse Sanz-Bravo 2018b (PMID 29769354 / PXD007679) HLA-A*29:02 ERAP2 OE peptides (#1094)."""
    path = Path(peptides_txt)
    reg = load_quantitative_ms_registry().get("sanz_bravo_2018b_erap2_oe", {})
    pmid = int(reg.get("pmid", 29769354))
    study_label = str(reg.get("study_label") or "Sanz-Bravo 2018b — HLA-A*29:02 ERAP2 OE")
    accession = ";".join(reg.get("source_accessions") or ("PXD007679", "PMC6072538"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    contract_url = "http://ftp.pride.ebi.ac.uk/pride/data/archive/2018/05/PXD007679/A29-19-3-18.zip#combined/txt/peptides.txt"
    contract_sha = "c47c5f02a1996b8c52db32eaf53070caf9aaf26d23ba8815f4510abc57c32eeb"
    if reg.get("package_contract_ref"):
        contract = json.loads(
            _package_data_path(str(reg["package_contract_ref"])).read_text(encoding="utf-8")
        )
        arch = contract.get("pride_inventory", {}).get("lentiviral_oe_archive", {})
        member = arch.get("verified_extracted_members", {}).get("peptides.txt", {})
        if arch.get("url") and member.get("member_suffix"):
            base_url = str(arch["url"]).replace(
                "https://ftp.pride.ebi.ac.uk/", "http://ftp.pride.ebi.ac.uk/"
            )
            contract_url = f"{base_url}#{member['member_suffix']}"
        if member.get("sha256"):
            contract_sha = str(member["sha256"])

    df = pd.read_csv(path, sep="\t", low_memory=False)
    run_specs = [
        ("A29(-)-1", "Seq56011_QE2", "pf97387_gfp_lentiviral_control", "", "1", "PF-GFP rep 1"),
        ("A29(-)-2", "Seq56012_QE2", "pf97387_gfp_lentiviral_control", "", "2", "PF-GFP rep 2"),
        ("A29(-)-3", "Seq56013_QE2", "pf97387_gfp_lentiviral_control", "", "3", "PF-GFP rep 3"),
        (
            "A29(+)-1",
            "Seq56014_QE2",
            "pf97387_erap2_lentiviral_oe",
            "pf97387_gfp_lentiviral_control",
            "1",
            "PF-ERAP2 OE rep 1",
        ),
        (
            "A29(+)-2",
            "Seq56015_QE2",
            "pf97387_erap2_lentiviral_oe",
            "pf97387_gfp_lentiviral_control",
            "2",
            "PF-ERAP2 OE rep 2",
        ),
        (
            "A29(+)-3",
            "Seq56016_QE2",
            "pf97387_erap2_lentiviral_oe",
            "pf97387_gfp_lentiviral_control",
            "3",
            "PF-ERAP2 OE rep 3",
        ),
    ]
    active_runs = [spec for spec in run_specs if f"Intensity {spec[0]}" in df.columns]

    rows: list[dict[str, Any]] = []
    for r_idx, rec in enumerate(df.to_dict("records"), start=1):
        if _is_maxquant_flagged(rec.get("Reverse")) or _is_maxquant_flagged(
            rec.get("Potential contaminant")
        ):
            continue
        pep = _NON_AA_RE.sub("", str(rec.get("Sequence") or "").strip().upper())
        if not pep:
            continue
        parent = str(
            rec.get("Leading razor protein") or rec.get("Proteins") or rec.get("Gene names") or ""
        ).strip()
        if parent.lower() == "nan":
            parent = ""
        charges_raw = str(rec.get("Charges") or "").strip()
        if charges_raw.lower() == "nan":
            charges_raw = ""
        for exp_lbl, raw_run, cond_id, ctrl_id, rep_str, sample_lbl in active_runs:
            int_col = f"Intensity {exp_lbl}"
            id_col = f"Identification type {exp_lbl}"
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(rec.get(int_col))
            ms_ev = _parse_maxquant_id_evidence(rec.get(id_col))
            if v_status == "observed" or (v_status == "zero_reported" and ms_ev == "msms"):
                elig = "admitted"
            else:
                elig = "unobserved_in_run"
            sid = f"sanz_bravo_2018b:{exp_lbl}"
            mid = _deterministic_measurement_id(
                "sanz_bravo_2018b_erap2_oe",
                (r_idx, pep, exp_lbl),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "sanz_bravo_2018b_erap2_oe",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"pxd007679:peptides:r{r_idx}",
                    "source_file": path.name,
                    "source_locator": f"A29-19-3-18.zip#combined/txt/peptides.txt:row:{r_idx};col={int_col}",
                    "source_url": contract_url,
                    "source_sha256": contract_sha,
                    "sample_id": sid,
                    "sample_label": f"PF97387 {sample_lbl}",
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": rep_str,
                    "technical_replicate": "",
                    "run_id": raw_run,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": "HLA-A*29:02",
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_MaxQuant_intensity",
                    "peptide": pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": parent,
                    "precursor_charge": charges_raw,
                    "quantity_kind": "intensity",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": elig,
                    "source_conflict_note": conflict_note,
                    "ms_id_evidence": ms_ev,
                }
            )
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def _parse_mzid_gz_psm_counts(mzid_gz_path: str | Path) -> list[dict[str, Any]]:
    """Stream-parse a gzipped mzIdentML file into aggregated per-(run, peptide, mod, charge) PSM counts."""
    import gzip
    import xml.etree.ElementTree as ET
    from collections import defaultdict

    path = Path(mzid_gz_path)
    spectra_stem: dict[str, str] = {}
    peptides: dict[str, tuple[str, str]] = {}
    dbseq_acc: dict[str, str] = {}
    pep_ev_prot: dict[str, tuple[str, bool]] = {}
    agg: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"n_psms": 0, "proteins": set(), "best_score": math.nan}
    )

    with gzip.open(path, "rb") as fh:
        for _event, elem in ET.iterparse(fh, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "SpectraData":
                sid = str(elem.attrib.get("id") or "")
                loc = str(elem.attrib.get("location") or elem.attrib.get("name") or "")
                stem = Path(loc.replace("\\", "/")).stem
                if sid:
                    spectra_stem[sid] = stem
                elem.clear()
            elif tag == "DBSequence":
                dbid = str(elem.attrib.get("id") or "")
                acc = str(elem.attrib.get("accession") or "")
                if dbid and acc:
                    dbseq_acc[dbid] = acc
                elem.clear()
            elif tag == "Peptide":
                pid = str(elem.attrib.get("id") or "")
                seq = ""
                mods: list[str] = []
                for child in elem:
                    ctag = child.tag.rsplit("}", 1)[-1]
                    if ctag == "PeptideSequence" and child.text:
                        seq = _NON_AA_RE.sub("", child.text.strip().upper())
                    elif ctag == "Modification":
                        loc_pos = child.attrib.get("location") or ""
                        mod_name = ""
                        for sub in child:
                            if sub.tag.rsplit("}", 1)[-1] == "cvParam":
                                mod_name = str(sub.attrib.get("name") or "")
                                if mod_name:
                                    break
                        if mod_name:
                            mods.append(f"{mod_name}@{loc_pos}" if loc_pos else mod_name)
                if pid and seq:
                    peptides[pid] = (seq, ";".join(mods))
                elem.clear()
            elif tag == "PeptideEvidence":
                peid = str(elem.attrib.get("id") or "")
                db_ref = str(elem.attrib.get("dBSequence_ref") or "")
                is_decoy = str(elem.attrib.get("isDecoy") or "").lower() == "true"
                if peid:
                    pep_ev_prot[peid] = (dbseq_acc.get(db_ref, ""), is_decoy)
                elem.clear()
            elif tag == "SpectrumIdentificationResult":
                sdata_ref = str(elem.attrib.get("spectraData_ref") or "")
                run_stem = spectra_stem.get(sdata_ref, sdata_ref)
                for child in elem:
                    if child.tag.rsplit("}", 1)[-1] != "SpectrumIdentificationItem":
                        continue
                    if str(child.attrib.get("passThreshold") or "true").lower() != "true":
                        continue
                    rank_str = str(child.attrib.get("rank") or "1")
                    if rank_str != "1":
                        continue
                    pep_ref = str(child.attrib.get("peptide_ref") or "")
                    if pep_ref not in peptides:
                        continue
                    seq, mod_raw = peptides[pep_ref]
                    chg = str(child.attrib.get("chargeState") or "")
                    is_decoy = False
                    prots: list[str] = []
                    best_s = math.nan
                    for sub in child:
                        stag = sub.tag.rsplit("}", 1)[-1]
                        if stag == "PeptideEvidenceRef":
                            ev_ref = str(sub.attrib.get("peptideEvidence_ref") or "")
                            acc, dec = pep_ev_prot.get(ev_ref, ("", False))
                            if dec:
                                is_decoy = True
                            elif acc:
                                prots.append(acc)
                        elif stag == "cvParam":
                            val = sub.attrib.get("value")
                            if val is not None:
                                try:
                                    fv = float(val)
                                    if math.isnan(best_s) or fv > best_s:
                                        best_s = fv
                                except ValueError:
                                    pass
                    if is_decoy:
                        continue
                    key = (run_stem, seq, mod_raw, chg)
                    slot = agg[key]
                    slot["n_psms"] += 1
                    for acc in prots:
                        slot["proteins"].add(acc)
                    if not math.isnan(best_s) and (
                        math.isnan(slot["best_score"]) or best_s > slot["best_score"]
                    ):
                        slot["best_score"] = best_s
                elem.clear()

    out: list[dict[str, Any]] = []
    for (run_stem, seq, mod_raw, chg), slot in agg.items():
        out.append(
            {
                "run_stem": run_stem,
                "peptide": seq,
                "peptide_modifications_raw": mod_raw,
                "precursor_charge": chg,
                "parent_protein_raw": ";".join(sorted(slot["proteins"]))[:500],
                "n_psms": int(slot["n_psms"]),
                "best_score": slot["best_score"],
            }
        )
    return out


def parse_kaur_2023_b44_tapasin(source_dir: str | Path) -> pd.DataFrame:
    """Parse Kaur 2023 (PMID 37737643 / PXD046825) 721.221 HLA-B*44:02/05 +/- tapasin KO (#1095)."""
    import openpyxl

    root = Path(source_dir)
    mzid_path = root / "peptides_1_1_0.mzid.gz"
    legend_path = root / "Legend_for_Identifiers_of_Mass_spectrometry_files.xlsx"
    if not mzid_path.is_file():
        raise FileNotFoundError(f"Kaur 2023 mzid.gz not found: {mzid_path}")

    reg = load_quantitative_ms_registry().get("kaur_2023_b44_tapasin", {})
    pmid = int(reg.get("pmid", 37737643))
    study_label = str(reg.get("study_label") or "Kaur 2023 — 721.221 HLA-B*44 +/- tapasin KO")
    accession = ";".join(reg.get("source_accessions") or ("PXD046825", "PMC10592002"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    # Map run stems -> (condition_id, control_condition_id, allele, label, eligibility, comparisons)
    # Preserve both author-defined 6-run comparative sheets without duplicating observations (#1229).
    run_map: dict[str, tuple[str, str, str, str, str, list[str]]] = {}
    if legend_path.is_file():
        wb = openpyxl.load_workbook(legend_path, read_only=True, data_only=True)
        try:
            for sname in wb.sheetnames:
                low_sn = sname.lower()
                is_extra = "additional" in low_sn
                elig = "excluded_batch_per_author_legend" if is_extra else "admitted"
                if is_extra:
                    comp_id = ""
                elif "tpn-ko" in low_sn or "tpn_ko" in low_sn:
                    comp_id = "kaur_2023_b4405_tpn_ko"
                elif "4402" in low_sn or "44:02" in low_sn:
                    comp_id = "kaur_2023_b4405_vs_b4402"
                else:
                    comp_id = re.sub(r"[^a-z0-9]+", "_", low_sn).strip("_")
                ws = wb[sname]
                rows_grid = [r for r in ws.iter_rows(values_only=True) if any(r)]
                if len(rows_grid) < 3:
                    continue
                col_headers = [str(c or "").strip() for c in rows_grid[1]]
                for row in rows_grid[2:]:
                    for c_idx, cell in enumerate(row):
                        run_id = str(cell or "").strip()
                        if not run_id or c_idx >= len(col_headers):
                            continue
                        hdr = col_headers[c_idx]
                        if "TPN-KO" in hdr:
                            base_spec = (
                                "lcl721_221_b4405_tpn_ko",
                                "lcl721_221_b4405_wt",
                                "HLA-B*44:05",
                                "721.221 B*44:05 TPN-KO",
                                elig,
                            )
                        elif "44:02" in hdr:
                            base_spec = (
                                "lcl721_221_b4402_wt",
                                "lcl721_221_b4405_wt",
                                "HLA-B*44:02",
                                "721.221 B*44:02 WT",
                                elig,
                            )
                        else:
                            base_spec = (
                                "lcl721_221_b4405_wt",
                                "",
                                "HLA-B*44:05",
                                "721.221 B*44:05 WT",
                                elig,
                            )
                        prev = run_map.get(run_id)
                        if prev is None:
                            comps = [comp_id] if comp_id else []
                            run_map[run_id] = (*base_spec, comps)
                        else:
                            prev_comps = list(prev[5])
                            if comp_id and comp_id not in prev_comps:
                                prev_comps.append(comp_id)
                            if prev[4] != "admitted" and elig == "admitted":
                                run_map[run_id] = (*base_spec, prev_comps)
                            else:
                                run_map[run_id] = (*prev[:5], prev_comps)
        finally:
            wb.close()

    psm_records = _parse_mzid_gz_psm_counts(mzid_path)
    rows: list[dict[str, Any]] = []
    for rec in psm_records:
        run_stem = rec["run_stem"]
        if run_stem not in run_map:
            continue
        cond_id, ctrl_id, allele, lbl, elig, comp_list = run_map[run_stem]
        cg_joined = ";".join(comp_list) if elig == "admitted" else ""
        comp_tag = f";comparisons={cg_joined}" if cg_joined else ""
        n_psms = int(rec["n_psms"])
        mid = _deterministic_measurement_id(
            "kaur_2023_b44_tapasin",
            (run_stem, rec["peptide"], rec["peptide_modifications_raw"], rec["precursor_charge"]),
        )
        rows.append(
            {
                "measurement_id": mid,
                "dataset_id": "kaur_2023_b44_tapasin",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": f"pxd046825:{run_stem}",
                "source_file": mzid_path.name,
                "source_locator": (
                    f"run={run_stem};peaks_score={rec['best_score']:.2f}{comp_tag}"
                    if not math.isnan(rec["best_score"])
                    else f"run={run_stem}{comp_tag}"
                ),
                "sample_id": f"kaur2023:{cond_id}:{run_stem}",
                "sample_label": f"{lbl} ({run_stem})",
                "contrast_group_id": cg_joined,
                "condition_id": cond_id,
                "control_condition_id": ctrl_id,
                "biological_replicate": run_stem,
                "technical_replicate": "",
                "run_id": run_stem,
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": allele,
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "DDA_PEAKS_PSM_count",
                "peptide": rec["peptide"],
                "peptide_modifications_raw": rec["peptide_modifications_raw"],
                "parent_protein_raw": rec["parent_protein_raw"],
                "precursor_charge": rec["precursor_charge"],
                "quantity_kind": "psm_count",
                "quantitative_value": float(n_psms),
                "quantitative_raw": str(n_psms),
                "value_status": "observed",
                "measurement_unit": "psm_count",
                "quantity_scale": "raw",
                "normalization_method": "",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "eligibility_status": elig,
                "source_conflict_note": conflict_note if elig != "admitted" else "",
                "ms_id_evidence": "msms",
            }
        )
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_pxd054743_b44_tapasin_focusing(mzid_gz_path: str | Path) -> pd.DataFrame:
    """Parse PXD054743 721.220 HLA-B*44:02+tsn / B*44:05+tsn / B*44:05-W147A (tapasin-null) (#1095)."""
    path = Path(mzid_gz_path)
    reg = load_quantitative_ms_registry().get("pxd054743_b44_tapasin_focusing", {})
    study_label = str(reg.get("study_label") or "PXD054743 — 721.220 HLA-B*44 tapasin focusing")
    accession = ";".join(reg.get("source_accessions") or ("PXD054743",))
    pool_re = re.compile(r"pool_(\d+)", re.IGNORECASE)

    psm_records = _parse_mzid_gz_psm_counts(path)
    rows: list[dict[str, Any]] = []
    for rec in psm_records:
        run_stem = rec["run_stem"]
        low = run_stem.lower()
        if "b4402tsn" in low:
            cond_id, ctrl_id, allele, lbl = (
                "lcl721_220_b4402_tsn",
                "lcl721_220_b4405_tsn",
                "HLA-B*44:02",
                "721.220 B*44:02 + tapasin",
            )
        elif "b4405w147a" in low:
            cond_id, ctrl_id, allele, lbl = (
                "lcl721_220_b4405_w147a_tpn_null",
                "lcl721_220_b4405_tsn",
                "HLA-B*44:05",
                "721.220 B*44:05-W147A (tapasin-null)",
            )
        elif "b4405tsn" in low:
            cond_id, ctrl_id, allele, lbl = (
                "lcl721_220_b4405_tsn",
                "",
                "HLA-B*44:05",
                "721.220 B*44:05 + tapasin",
            )
        else:
            continue
        m_pool = pool_re.search(run_stem)
        pool_num = m_pool.group(1) if m_pool else ""
        n_psms = int(rec["n_psms"])
        mid = _deterministic_measurement_id(
            "pxd054743_b44_tapasin_focusing",
            (run_stem, rec["peptide"], rec["peptide_modifications_raw"], rec["precursor_charge"]),
        )
        rows.append(
            {
                "measurement_id": mid,
                "dataset_id": "pxd054743_b44_tapasin_focusing",
                "pmid": pd.NA,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": f"pxd054743:{run_stem}",
                "source_file": path.name,
                "source_locator": f"run={run_stem};peaks_score={rec['best_score']:.2f}"
                if not math.isnan(rec["best_score"])
                else f"run={run_stem}",
                "sample_id": f"pxd054743:{cond_id}:pool{pool_num}",
                "sample_label": f"{lbl} pool {pool_num}",
                "condition_id": cond_id,
                "control_condition_id": ctrl_id,
                "biological_replicate": "1",
                "technical_replicate": f"pool_{pool_num}" if pool_num else "",
                "run_id": run_stem,
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": allele,
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "DDA_PEAKS_PSM_count",
                "peptide": rec["peptide"],
                "peptide_modifications_raw": rec["peptide_modifications_raw"],
                "parent_protein_raw": rec["parent_protein_raw"],
                "precursor_charge": rec["precursor_charge"],
                "quantity_kind": "psm_count",
                "quantitative_value": float(n_psms),
                "quantitative_raw": str(n_psms),
                "value_status": "observed",
                "measurement_unit": "psm_count",
                "quantity_scale": "raw",
                "normalization_method": "",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "eligibility_status": "admitted",
                "source_conflict_note": "",
                "ms_id_evidence": "msms",
            }
        )
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_aflalo_2025_b44_tapbpr_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Aflalo 2025 (PMID 41246309 / PMC12615179) HeLaM B*44:02/05 TAPBPR WT vs KD (#1095)."""
    import openpyxl

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("aflalo_2025_b44_tapbpr", {})
    pmid = int(reg.get("pmid", 41246309))
    study_label = str(reg.get("study_label") or "Aflalo 2025 — HeLaM HLA-B*44 TAPBPR WT vs KD")
    accession = ";".join(reg.get("source_accessions") or ("PXD063219", "PMC12615179"))

    arm_map = {
        "B4402 wt": ("helam_b4402_tapbpr_wt", "", "HLA-B*44:02", "HeLaM B*44:02 TAPBPR WT"),
        "B4402 KD": (
            "helam_b4402_tapbpr_kd",
            "helam_b4402_tapbpr_wt",
            "HLA-B*44:02",
            "HeLaM B*44:02 TAPBPR KD",
        ),
        "B4405 wt": ("helam_b4405_tapbpr_wt", "", "HLA-B*44:05", "HeLaM B*44:05 TAPBPR WT"),
        "B4405 KD": (
            "helam_b4405_tapbpr_kd",
            "helam_b4405_tapbpr_wt",
            "HLA-B*44:05",
            "HeLaM B*44:05 TAPBPR KD",
        ),
    }

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        ws = wb["Sheet1"]
        it = ws.iter_rows(values_only=True)
        header_raw = next(it, None)
        if not header_raw:
            return empty_quantitative_ms_frame()
        h_idx = {str(h or "").strip(): i for i, h in enumerate(header_raw)}
        cond_col = h_idx.get("Cell line/Condition", 7)
        area_col = h_idx.get("Area", 4)
        prot_col = h_idx.get("Protein Group Accessions", 2)
        mod_col = h_idx.get("Modifications", 3)
        qval_col = h_idx.get("q-Value", 5)
        psm_col = h_idx.get("# PSMs", 1)

        for r_idx, row in enumerate(it, start=2):
            if not row or not row[0]:
                continue
            cond_raw = str(row[cond_col] or "").strip() if cond_col < len(row) else ""
            if cond_raw not in arm_map:
                continue
            cond_id, ctrl_id, allele, lbl = arm_map[cond_raw]
            pep = _NON_AA_RE.sub("", str(row[0]).strip().upper())
            if not pep:
                continue
            mod_raw = str(row[mod_col] or "").strip() if mod_col < len(row) and row[mod_col] else ""
            parent = (
                str(row[prot_col] or "").strip() if prot_col < len(row) and row[prot_col] else ""
            )
            psms_str = _opt_int_str(row[psm_col] if psm_col < len(row) else None)
            q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(
                row[area_col] if area_col < len(row) else None
            )
            qv_num, _, _, _, _ = parse_quantitative_cell(
                row[qval_col] if qval_col < len(row) else None
            )
            if not math.isnan(qv_num):
                qv_num = min(max(qv_num, 0.0), 1.0)
            mid = _deterministic_measurement_id(
                "aflalo_2025_b44_tapbpr",
                (r_idx, cond_id, pep, mod_raw),
            )
            rows.append(
                {
                    "measurement_id": mid,
                    "dataset_id": "aflalo_2025_b44_tapbpr",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"pmc12615179:Table1:r{r_idx}",
                    "source_file": path.name,
                    "source_locator": f"Sheet1!R{r_idx};psms={psms_str}",
                    "sample_id": f"aflalo2025:{cond_id}",
                    "sample_label": lbl,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_id,
                    "biological_replicate": "pooled_5reps",
                    "technical_replicate": "",
                    "run_id": cond_id,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "I",
                    "mhc_allele_set": allele,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_MS1_area",
                    "peptide": pep,
                    "peptide_modifications_raw": mod_raw,
                    "parent_protein_raw": parent,
                    "precursor_charge": "",
                    "quantity_kind": "area",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": v_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "lod_value": lod_v,
                    "lloq_value": lloq_v,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                    "source_conflict_note": "",
                    "adj_pvalue": qv_num,
                    "ms_id_evidence": "msms",
                }
            )
    finally:
        wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_altenburg_2026_mouse_tapbpr_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Altenburg 2026 (PMID 42064070 / PMC13124576) mouse B16 & MC-38 TAPBPR KD/KO (#1095)."""
    import openpyxl

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("altenburg_2026_mouse_tapbpr", {})
    pmid = int(reg.get("pmid", 42064070))
    study_label = str(reg.get("study_label") or "Altenburg 2026 — Mouse B16 & MC-38 TAPBPR KD/KO")
    accession = ";".join(reg.get("source_accessions") or ("PXD068540", "PMC13124576"))

    # condition -> (cond_id, ctrl_id, allele, cell_line, tissue, ip_ab, contrast_id, pert_target, pert_mode, active, absent)
    cond_specs: dict[str, tuple[str, str, str, str, str, str, str, str, str, str, str]] = {
        "B16_WT_DBKO": (
            "b16_db_ko_kb_tapbpr_wt",
            "",
            "H2-K*b",
            "B16",
            "Melanoma",
            "Y-3",
            "altenburg_2026_b16_h2kb_tapbpr",
            "",
            "none",
            "ERAP1;MHC;TAP1;TAP2;TAPBP;TAPBPR",
            "H2-Db",
        ),
        "B16_Bulk_DBKO": (
            "b16_db_ko_kb_tapbpr_kd",
            "b16_db_ko_kb_tapbpr_wt",
            "H2-K*b",
            "B16",
            "Melanoma",
            "Y-3",
            "altenburg_2026_b16_h2kb_tapbpr",
            "TAPBPR",
            "knockdown",
            "ERAP1;MHC;TAP1;TAP2;TAPBP",
            "H2-Db",
        ),
        "B16_WT_KBKO": (
            "b16_kb_ko_db_tapbpr_wt",
            "",
            "H2-D*b",
            "B16",
            "Melanoma",
            "B22-249",
            "altenburg_2026_b16_h2db_tapbpr",
            "",
            "none",
            "ERAP1;MHC;TAP1;TAP2;TAPBP;TAPBPR",
            "H2-Kb",
        ),
        "B16_Bulk_KBKO": (
            "b16_kb_ko_db_tapbpr_kd",
            "b16_kb_ko_db_tapbpr_wt",
            "H2-D*b",
            "B16",
            "Melanoma",
            "B22-249",
            "altenburg_2026_b16_h2db_tapbpr",
            "TAPBPR",
            "knockdown",
            "ERAP1;MHC;TAP1;TAP2;TAPBP",
            "H2-Kb",
        ),
        "MC38_WT_KB": (
            "mc38_kb_tapbpr_wt",
            "",
            "H2-K*b",
            "MC38",
            "Colon",
            "Y-3",
            "altenburg_2026_mc38_h2kb_tapbpr",
            "",
            "none",
            "ERAP1;MHC;TAP1;TAP2;TAPBP;TAPBPR",
            "",
        ),
        "MC38_CL3_KB": (
            "mc38_kb_tapbpr_ko",
            "mc38_kb_tapbpr_wt",
            "H2-K*b",
            "MC38",
            "Colon",
            "Y-3",
            "altenburg_2026_mc38_h2kb_tapbpr",
            "TAPBPR",
            "knockout",
            "ERAP1;MHC;TAP1;TAP2;TAPBP",
            "TAPBPR",
        ),
        "MC38_WT_DB": (
            "mc38_db_tapbpr_wt",
            "",
            "H2-D*b",
            "MC38",
            "Colon",
            "B22-249",
            "altenburg_2026_mc38_h2db_tapbpr",
            "",
            "none",
            "ERAP1;MHC;TAP1;TAP2;TAPBP;TAPBPR",
            "",
        ),
        "MC38_CL3_DB": (
            "mc38_db_tapbpr_ko",
            "mc38_db_tapbpr_wt",
            "H2-D*b",
            "MC38",
            "Colon",
            "B22-249",
            "altenburg_2026_mc38_h2db_tapbpr",
            "TAPBPR",
            "knockout",
            "ERAP1;MHC;TAP1;TAP2;TAPBP",
            "TAPBPR",
        ),
    }

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        for sname in ("B16", "MC-38"):
            if sname not in wb.sheetnames:
                continue
            ws = wb[sname]
            it = ws.iter_rows(values_only=True)
            header_raw = next(it, None)
            if not header_raw:
                continue
            h_idx = {str(h or "").strip(): i for i, h in enumerate(header_raw)}
            seq_col = h_idx.get(
                "Sequence (m to M)", h_idx.get("sequence", h_idx.get("Sequence", 0))
            )
            cond_col = h_idx.get("Cell line/Condition")
            area_col = h_idx.get("Area")
            prot_col = h_idx.get("Protein Group Accessions")
            mod_col = h_idx.get("Modifications")
            qval_col = h_idx.get("q-Value")
            chg_col = h_idx.get("Charge")
            rep_col = h_idx.get("Replicate")
            psm_col = h_idx.get("# PSMs")
            if cond_col is None or area_col is None:
                continue

            for r_idx, row in enumerate(it, start=2):
                if not row or cond_col >= len(row):
                    continue
                cond_raw = str(row[cond_col] or "").strip()
                if cond_raw not in cond_specs:
                    continue
                (
                    cond_id,
                    ctrl_id,
                    allele,
                    cell_line,
                    tissue,
                    ip_ab,
                    cg_id,
                    p_target,
                    p_mode,
                    act_m,
                    abs_m,
                ) = cond_specs[cond_raw]
                raw_seq = str(row[seq_col] or "").strip() if seq_col < len(row) else ""
                pep = _NON_AA_RE.sub("", raw_seq.upper())
                if not pep:
                    continue
                mod_raw = (
                    str(row[mod_col] or "").strip()
                    if mod_col is not None and mod_col < len(row) and row[mod_col]
                    else ""
                )
                parent = (
                    str(row[prot_col] or "").strip()
                    if prot_col is not None and prot_col < len(row) and row[prot_col]
                    else ""
                )
                chg_str = _opt_int_str(
                    row[chg_col] if chg_col is not None and chg_col < len(row) else None
                )
                rep_str = (
                    str(row[rep_col] or "").strip()
                    if rep_col is not None and rep_col < len(row) and row[rep_col] is not None
                    else ""
                )
                psms_str = _opt_int_str(
                    row[psm_col] if psm_col is not None and psm_col < len(row) else None
                )
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(
                    row[area_col] if area_col < len(row) else None
                )
                qv_num, _, _, _, _ = parse_quantitative_cell(
                    row[qval_col] if qval_col is not None and qval_col < len(row) else None
                )
                if not math.isnan(qv_num):
                    qv_num = min(max(qv_num, 0.0), 1.0)
                sid = f"altenburg2026:{cond_id}:{rep_str or 'pooled'}"
                mid = _deterministic_measurement_id(
                    "altenburg_2026_mouse_tapbpr",
                    (sname, r_idx, cond_id, rep_str, pep, mod_raw, chg_str),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "altenburg_2026_mouse_tapbpr",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pmc13124576:{sname}:r{r_idx}",
                        "source_file": path.name,
                        "source_locator": f"{sname}!R{r_idx};psms={psms_str}",
                        "sample_id": sid,
                        "sample_label": f"{cond_raw}" + (f" ({rep_str})" if rep_str else ""),
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": rep_str,
                        "technical_replicate": "",
                        "run_id": f"{cond_id}_{rep_str}" if rep_str else cond_id,
                        "organism_name": "Mus musculus",
                        "mhc_class": "I",
                        "mhc_allele_set": allele,
                        "measured_pool": "hla_class_i_elution",
                        "quantification_method": "DDA_MS1_area",
                        "peptide": pep,
                        "peptide_modifications_raw": mod_raw,
                        "parent_protein_raw": parent,
                        "precursor_charge": chg_str,
                        "quantity_kind": "area",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "peak_area",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": "",
                        "cell_line_name": cell_line,
                        "source_tissue": tissue,
                        "contrast_group_id": cg_id,
                        "perturbation_target": p_target,
                        "perturbation_mode": p_mode,
                        "active_machinery": act_m,
                        "absent_machinery": abs_m,
                        "ip_antibody": ip_ab,
                        "adj_pvalue": qv_num,
                        "ms_id_evidence": "msms",
                    }
                )
    finally:
        wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_welsh_2020_h2o_ko_tables(source_dir: str | Path) -> pd.DataFrame:
    """Parse Welsh 2020 (PMID 32069316 / PMC7028248) C57BL/6 B-cell H2-O WT vs KO tables (#1096)."""
    import openpyxl

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("welsh_2020_h2o_ko", {})
    pmid = int(reg.get("pmid", 32069316))
    study_label = str(
        reg.get("study_label")
        or "Welsh 2020 — C57BL/6 splenic B-cell H2-O (HLA-DO) WT vs KO (I-Ab)"
    )
    accession = ";".join(reg.get("source_accessions") or ("PMC7028248",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    flank_re = re.compile(r"^(?:\(([A-Za-z-])\))?([A-Za-z]+)(?:\(([A-Za-z-])\))?$")
    lower_mod_map = {
        "m": "oxidation(M)",
        "c": "modification(C)",
        "n": "deamidation(N)",
        "q": "deamidation(Q)",
    }

    specs = (
        ("s1_table_shared.xlsx", "S1_shared", 3, 4),
        ("s2_table_do_wt_unique.xlsx", "S2_do_wt_unique", 3, None),
        ("s3_table_do_ko_unique.xlsx", "S3_do_ko_unique", None, 3),
    )

    rows: list[dict[str, Any]] = []
    for filename, table_tag, wt_col, ko_col in specs:
        xlsx_path = root / filename
        if not xlsx_path.is_file():
            continue
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            all_rows = list(ws.iter_rows(values_only=True))
            for r_idx, row in enumerate(all_rows[1:], start=2):
                if not row or len(row) < 4 or row[2] is None:
                    continue
                raw_core = str(row[2]).strip()
                if not raw_core:
                    continue
                compact = re.sub(r"\s+", "", raw_core)
                m = flank_re.match(compact)
                if m:
                    inner_seq = m.group(2)
                else:
                    # Strip leading/trailing parenthesized flanks if present
                    stripped = re.sub(r"^\([^)]*\)|\([^)]*\)$", "", compact)
                    inner_seq = stripped
                pep = _NON_AA_RE.sub("", inner_seq.upper())
                if not pep:
                    continue
                mods: list[str] = []
                for pos, ch in enumerate(inner_seq, start=1):
                    if ch.islower():
                        mods.append(f"{lower_mod_map.get(ch, f'mod({ch})')}@{pos}")
                mod_raw = ";".join(mods)
                parent = str(row[1] or "").strip() if row[1] is not None else ""

                arm_cells = (
                    (
                        "b6_bcell_do_wt",
                        "",
                        "C57BL/6 splenic B cells (DO-WT)",
                        "DO-WT",
                        row[wt_col] if wt_col is not None and wt_col < len(row) else None,
                    ),
                    (
                        "b6_bcell_do_ko",
                        "b6_bcell_do_wt",
                        "C57BL/6 splenic B cells (DO-KO)",
                        "DO-KO",
                        row[ko_col] if ko_col is not None and ko_col < len(row) else None,
                    ),
                )
                for cond_id, ctrl_id, sample_label, run_tag, raw_val in arm_cells:
                    if raw_val is None or str(raw_val).strip() == "":
                        q_val, q_raw, v_status, lod_v, lloq_v = (
                            np.nan,
                            "",
                            "missing",
                            np.nan,
                            np.nan,
                        )
                    else:
                        q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_val)
                    mid = _deterministic_measurement_id(
                        "welsh_2020_h2o_ko",
                        (table_tag, r_idx, pep, cond_id),
                    )
                    rows.append(
                        {
                            "measurement_id": mid,
                            "dataset_id": "welsh_2020_h2o_ko",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": accession,
                            "source_record_id": f"pmc7028248:{table_tag}:r{r_idx}",
                            "source_file": filename,
                            "source_locator": f"{table_tag}!R{r_idx};raw_core={compact}",
                            "sample_id": f"welsh2020:{cond_id}",
                            "sample_label": sample_label,
                            "condition_id": cond_id,
                            "control_condition_id": ctrl_id,
                            "biological_replicate": "pooled_2exp",
                            "technical_replicate": "",
                            "run_id": f"welsh2020_{run_tag}",
                            "organism_name": "Mus musculus",
                            "mhc_class": "II",
                            "mhc_allele_set": "H2-AA*b/AB*b",
                            "measured_pool": "hla_class_ii_elution",
                            "quantification_method": "DDA_Mascot_ProteomeDiscoverer_PSM_count",
                            "peptide": pep,
                            "peptide_modifications_raw": mod_raw,
                            "parent_protein_raw": parent,
                            "precursor_charge": "",
                            "quantity_kind": "psm_count",
                            "quantitative_value": q_val,
                            "quantitative_raw": q_raw,
                            "value_status": v_status,
                            "measurement_unit": "psm_count",
                            "quantity_scale": "raw",
                            "normalization_method": "none",
                            "lod_value": lod_v,
                            "lloq_value": lloq_v,
                            "eligibility_status": "admitted"
                            if v_status == "observed"
                            else "unobserved_in_run",
                            "source_conflict_note": conflict_note,
                        }
                    )
        finally:
            wb.close()

    if not rows:
        return _finalize_quantitative_frame(pd.DataFrame(columns=QUANTITATIVE_MS_COLUMNS))
    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_alvaro_benito_2018_hla_dm_tables(source_dir: str | Path) -> pd.DataFrame:
    """Parse Alvaro-Benito 2018 (PMID 29774024 / PMC5943503) T2.DR3 HLA-DM tables (#1096)."""
    import openpyxl

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("alvaro_benito_2018_hla_dm", {})
    pmid = int(reg.get("pmid", 29774024))
    study_label = str(
        reg.get("study_label") or "Alvaro-Benito 2018 — T2.DR3 HLA-DM high vs low vs DM-null"
    )
    accession = ";".join(reg.get("source_accessions") or ("PXD008775", "PMC5943503"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    rows: list[dict[str, Any]] = []

    # 1. Table S3: PLAtEAU relative abundance (%) across DMhigh, DMlow, DRonly (DM-null)
    t3_path = root / "table_3.xlsx"
    if t3_path.is_file():
        run_re = re.compile(r"^(DMhigh|DMlow|DRonly)_([AB])_(\d+)$")
        wb = openpyxl.load_workbook(t3_path, read_only=True, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            all_rows = list(ws.iter_rows(values_only=True))
            if len(all_rows) >= 3:
                headers = [str(c or "").strip() for c in all_rows[1]]
                run_cols: list[tuple[int, str, str, str, str, str]] = []
                for c_idx, h in enumerate(headers):
                    m = run_re.match(h)
                    if not m:
                        continue
                    arm_raw, bio_lbl, tech_num = m.groups()
                    if arm_raw == "DMhigh":
                        cond_id, ctrl_id = "t2_dr3_dm_high", "t2_dr3_dm_low"
                    elif arm_raw == "DMlow":
                        cond_id, ctrl_id = "t2_dr3_dm_low", ""
                    else:
                        cond_id, ctrl_id = "t2_dr3_dm_null", "t2_dr3_dm_low"
                    run_cols.append((c_idx, h, cond_id, ctrl_id, bio_lbl, tech_num))

                for r_idx, row in enumerate(all_rows[2:], start=3):
                    if not row or not row[0]:
                        continue
                    raw_ep = str(row[0]).strip()
                    # Skip trailing descriptive footnote row (contains spaces / no Proteins col).
                    if " " in raw_ep:
                        continue
                    has_star = "*" in raw_ep
                    pep = _NON_AA_RE.sub("", raw_ep.upper())
                    if not pep:
                        continue
                    parent = str(row[1] or "").strip() if len(row) > 1 and row[1] else ""
                    for c_idx, run_name, cond_id, ctrl_id, bio_lbl, tech_num in run_cols:
                        raw_cell = row[c_idx] if c_idx < len(row) else None
                        q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_cell)
                        mid = _deterministic_measurement_id(
                            "alvaro_benito_2018_hla_dm",
                            ("table_3", r_idx, pep, run_name),
                        )
                        rows.append(
                            {
                                "measurement_id": mid,
                                "dataset_id": "alvaro_benito_2018_hla_dm",
                                "pmid": pmid,
                                "study_label": study_label,
                                "source_accession": accession,
                                "source_record_id": f"pmc5943503:table_3:r{r_idx}",
                                "source_file": t3_path.name,
                                "source_locator": f"Sheet1!R{r_idx}C{c_idx + 1}"
                                + (f";raw_epitope={raw_ep}" if has_star else ""),
                                "sample_id": f"alvaro2018:{run_name}",
                                "sample_label": f"T2.DR3 {run_name}",
                                "condition_id": cond_id,
                                "control_condition_id": ctrl_id,
                                "biological_replicate": bio_lbl,
                                "technical_replicate": tech_num,
                                "run_id": run_name,
                                "organism_name": "Homo sapiens",
                                "mhc_class": "II",
                                "mhc_allele_set": "HLA-DRB1*03:01",
                                "measured_pool": "hla_class_ii_elution",
                                "quantification_method": "DDA_MaxQuant_PLAtEAU_relative_abundance",
                                "peptide": pep,
                                "peptide_modifications_raw": "",
                                "parent_protein_raw": parent,
                                "precursor_charge": "",
                                "quantity_kind": "abundance",
                                "quantitative_value": q_val,
                                "quantitative_raw": q_raw,
                                "value_status": v_status,
                                "measurement_unit": "relative_abundance",
                                "quantity_scale": "relative",
                                "normalization_method": "PLAtEAU_percent_total_intensity",
                                "lod_value": lod_v,
                                "lloq_value": lloq_v,
                                "eligibility_status": "admitted"
                                if v_status == "observed"
                                else "unobserved_in_run",
                                "source_conflict_note": conflict_note if has_star else "",
                                "ms_id_evidence": "msms"
                                if v_status == "observed"
                                else "unreported",
                            }
                        )
        finally:
            wb.close()

    # 2. Tables S4 (MaxQuant peptides) & S5 (PLAtEAU consensus epitopes): DMH vs DML log2FC
    for fname, tag_lbl in (
        ("table_4.xlsx", "maxquant_peptides_dmh_vs_dml"),
        ("table_5.xlsx", "plateau_epitopes_dmh_vs_dml"),
    ):
        fpath = root / fname
        if not fpath.is_file():
            continue
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            all_rows = list(ws.iter_rows(values_only=True))
            if len(all_rows) < 3:
                continue
            cur_group = ""
            for r_idx, row in enumerate(all_rows[2:], start=3):
                if not row:
                    continue
                if row[0] is not None and str(row[0]).strip() in {"DML", "DMH"}:
                    cur_group = str(row[0]).strip()
                raw_seq = str(row[1] or "").strip() if len(row) > 1 and row[1] else ""
                if not raw_seq or " " in raw_seq:
                    continue
                pep = _NON_AA_RE.sub("", raw_seq.upper())
                if not pep:
                    continue
                neg_log_p, _, _, _, _ = parse_quantitative_cell(row[2] if len(row) > 2 else None)
                lfc_val, lfc_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(
                    row[3] if len(row) > 3 else None
                )
                pval = (10.0 ** (-neg_log_p)) if not math.isnan(neg_log_p) else math.nan
                if not math.isnan(pval):
                    pval = min(max(pval, 0.0), 1.0)
                parent = str(row[5] or row[4] or "").strip() if len(row) > 5 else ""
                mid = _deterministic_measurement_id(
                    "alvaro_benito_2018_hla_dm",
                    (fname, r_idx, pep, cur_group),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "alvaro_benito_2018_hla_dm",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pmc5943503:{fname}:r{r_idx}",
                        "source_file": fname,
                        "source_locator": f"Sheet1!R{r_idx};enriched_in={cur_group}",
                        "sample_id": f"alvaro2018:{tag_lbl}",
                        "sample_label": f"T2.DR3 DMhigh vs DMlow ({tag_lbl})",
                        "condition_id": "t2_dr3_dm_high",
                        "control_condition_id": "t2_dr3_dm_low",
                        "biological_replicate": "A+B",
                        "technical_replicate": "",
                        "run_id": tag_lbl,
                        "organism_name": "Homo sapiens",
                        "mhc_class": "II",
                        "mhc_allele_set": "HLA-DRB1*03:01",
                        "measured_pool": "hla_class_ii_elution_differential_contrast",
                        "quantification_method": "DDA_MaxQuant_PLAtEAU_relative_abundance",
                        "peptide": pep,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": parent,
                        "precursor_charge": "",
                        "quantity_kind": "log2_fold_change",
                        "quantitative_value": lfc_val,
                        "quantitative_raw": lfc_raw,
                        "value_status": v_status,
                        "measurement_unit": "log2_fold_change",
                        "quantity_scale": "log2",
                        "normalization_method": "t_test_log2_fold_difference_DMH_vs_DML",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status in {"observed", "zero_reported"}
                        else "retained_non_observed",
                        "source_conflict_note": conflict_note,
                        "log2_fc_vs_control": lfc_val,
                        "adj_pvalue": pval,
                        "ms_id_evidence": "msms",
                    }
                )
        finally:
            wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def _package_data_path(rel_ref: str) -> Path:
    cleaned = rel_ref.removeprefix("hitlist/")
    return Path(__file__).parent / cleaned


def parse_olsson_2022_dodm_ratio_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Olsson 2022 (PMID 35085787 / PXD024392) DO:DM titration + DO-KO workbook (#860, #1096)."""
    from .dohm_ratio_peptidomics import parse_dodm_ratio_workbook

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("olsson_2022_dodm_ratio", {})
    pmid = int(reg.get("pmid", 35085787))
    study_label = str(
        reg.get("study_label")
        or "Olsson 2022 — T2.DR4 HLA-DM & 4-level HLA-DO:DM titration + CRISPR DO-KO"
    )
    accession = ";".join(reg.get("source_accessions") or ("PXD024392", "PMC10329146"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    parsed = parse_dodm_ratio_workbook(path, verify_pin=False)
    q_df: pd.DataFrame = parsed["ms1_quantities"]
    if q_df.empty:
        return empty_quantitative_ms_frame()

    cond_map: dict[str, tuple[str, str]] = {
        "DR4": ("t2_dr4_no_dm_do", ""),
        "DR4DM": ("t2_dr4_dm_only", "t2_dr4_no_dm_do"),
        "DR4DMDO+": ("t2_dr4_dm_do_low", "t2_dr4_dm_only"),
        "DR4DMDO++": ("t2_dr4_dm_do_med", "t2_dr4_dm_only"),
        "DR4DMDO+++": ("t2_dr4_dm_do_high", "t2_dr4_dm_only"),
        "DOKO": ("t2_dr4_dm_doko_from_2d7", "t2_dr4_dm_do_high"),
    }
    state_map = {
        "positive": "observed",
        "explicit_zero": "zero_reported",
        "missing": "missing",
    }

    cond_keys = q_df["condition_key"].astype("string").fillna("")
    condition_ids = cond_keys.map(lambda k: cond_map.get(str(k), (str(k), ""))[0])
    control_ids = cond_keys.map(lambda k: cond_map.get(str(k), ("", ""))[1])
    v_status = q_df["value_state"].astype("string").map(state_map).fillna("missing")
    q_vals = pd.to_numeric(q_df["raw_ms1_area"], errors="coerce")
    q_raw = pd.Series(
        [
            "" if math.isnan(v) else f"{v:.6g}"
            for v in q_vals.to_numpy(dtype=float, na_value=math.nan)
        ],
        index=q_df.index,
        dtype="string",
    )
    run_ids = q_df["run_id"].astype("string").fillna("")
    clones = q_df["clone_name"].astype("string").fillna("")
    elig = v_status.map(lambda s: "admitted" if s == "observed" else "unobserved_in_run")

    pep_clean = (
        q_df["peptide"]
        .astype("string")
        .fillna("")
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    has_ptm = q_df["has_ptm"].astype(bool)
    mods_raw = q_df["peptide_raw"].astype("string").fillna("").where(has_ptm, "")
    parent_raw = q_df["accession_raw"].astype("string").fillna("")
    prots_fallback = q_df["proteins_raw"].astype("string").fillna("")
    parent_combined = parent_raw.where(parent_raw != "", prots_fallback)

    out = pd.DataFrame(
        {
            "measurement_id": q_df["measurement_id"].astype("string"),
            "dataset_id": "olsson_2022_dodm_ratio",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": accession,
            "source_record_id": "pmc10329146:mmc4:r" + q_df["source_row_1based"].astype("string"),
            "source_file": path.name,
            "source_locator": q_df["source_cell_locator"].astype("string"),
            "sample_id": "olsson2022:" + run_ids,
            "sample_label": "T2.DR4 " + clones + " (" + run_ids + ")",
            "condition_id": condition_ids,
            "control_condition_id": control_ids,
            "biological_replicate": q_df["biological_replicate"].astype("string"),
            "technical_replicate": q_df["technical_replicate"].astype("string"),
            "run_id": run_ids,
            "organism_name": "Homo sapiens",
            "mhc_class": "II",
            "mhc_allele_set": q_df["mhc_allele_set"].astype("string"),
            "measured_pool": "hla_class_ii_elution",
            "quantification_method": "DDA_MS1_peak_area",
            "peptide": pep_clean,
            "peptide_modifications_raw": mods_raw,
            "parent_protein_raw": parent_combined,
            "precursor_charge": "",
            "quantity_kind": "area",
            "quantitative_value": q_vals,
            "quantitative_raw": q_raw,
            "value_status": v_status,
            "measurement_unit": "peak_area",
            "quantity_scale": "raw",
            "normalization_method": "none",
            "lod_value": np.nan,
            "lloq_value": np.nan,
            "eligibility_status": elig,
            "source_conflict_note": conflict_note,
            "ms_id_evidence": "unreported",
        }
    )
    out = out[out["peptide"] != ""].reset_index(drop=True)
    return _finalize_quantitative_frame(out)


def parse_bergseng_2015_dq_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Bergseng 2015 (PMID 25502872 / PMC4297300) HLA-DQ MS1 ion-volume workbook (#859, #24)."""
    from .bergseng_2015_dq import parse_bergseng_2015_workbook

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("bergseng_2015_dq", {})
    pmid = int(reg.get("pmid", 25502872))
    study_label = str(
        reg.get("study_label")
        or "Bergseng 2015 — HLA-DQ2.5 / DQ2.2 / DQ7.5 B-LCL quantitative MS1 ion volumes"
    )
    accession = ";".join(reg.get("source_accessions") or ("PMC4297300",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    parsed = parse_bergseng_2015_workbook(path, verify_pin=False)
    meas_df: pd.DataFrame = parsed["measurements"]
    peps_df: pd.DataFrame = parsed["peptides"]
    runs_df: pd.DataFrame = parsed["runs"]
    if meas_df.empty:
        return empty_quantitative_ms_frame()

    pep_cols = [
        "peptide_number",
        "proteins_raw",
        "leading_razor_protein",
        "charges_raw",
        "reverse_flag",
        "contaminant_flag",
    ]
    run_cols = [
        "run_id",
        "cell_line_name",
        "table1_join_status",
        "dq_serotype",
        "mhc_allele_set",
    ]
    merged = meas_df.merge(peps_df[pep_cols], on="peptide_number", how="left").merge(
        runs_df[run_cols], on="run_id", how="left"
    )

    state_map = {
        "positive": "observed",
        "explicit_zero": "zero_reported",
        "missing": "missing",
    }
    v_status = merged["value_state"].astype("string").map(state_map).fillna("missing")
    q_vals = pd.to_numeric(merged["raw_ion_peak_volume"], errors="coerce")
    q_raw = pd.Series(
        [
            "" if math.isnan(v) else f"{v:.6g}"
            for v in q_vals.to_numpy(dtype=float, na_value=math.nan)
        ],
        index=merged.index,
        dtype="string",
    )

    pep_clean = (
        merged["peptide"]
        .astype("string")
        .fillna("")
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    grp_s = merged["header_group"].astype("string").fillna("")
    run_ids = merged["run_id"].astype("string").fillna("")
    cell_lines = merged["cell_line_name"].astype("string").fillna("")
    serotypes = merged["dq_serotype"].astype("string").fillna("")
    join_status = merged["table1_join_status"].astype("string").fillna("")
    rev_flag = merged["reverse_flag"].astype("string").fillna("")
    contam_flag = merged["contaminant_flag"].astype("string").fillna("")
    exceeds_pep = merged["exceeds_methods_pep_0_1"].astype(bool)

    elig = pd.Series("admitted", index=merged.index, dtype="string")
    elig = elig.mask(v_status != "observed", "unobserved_in_run")
    elig = elig.mask(exceeds_pep, "exceeds_methods_pep_0_1")
    elig = elig.mask(contam_flag != "", "contaminant_flagged")
    elig = elig.mask(rev_flag != "", "reverse_decoy_flagged")
    elig = elig.mask(join_status == "unresolved_alias", "unresolved_header_alias")

    parent_razor = merged["leading_razor_protein"].astype("string").fillna("")
    parent_all = merged["proteins_raw"].astype("string").fillna("")
    parent_combined = parent_razor.where(parent_razor != "", parent_all)

    sample_label = (
        cell_lines.where(cell_lines != "", grp_s)
        + " ("
        + serotypes.where(serotypes != "", "unresolved_alias")
        + ")"
    )

    out = pd.DataFrame(
        {
            "measurement_id": merged["measurement_id"].astype("string"),
            "dataset_id": "bergseng_2015_dq",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": accession,
            "source_record_id": "pmc4297300:moesm3:p" + merged["peptide_number"].astype("string"),
            "source_file": path.name,
            "source_locator": merged["source_cell_locator"].astype("string"),
            "sample_id": "bergseng2015:" + run_ids,
            "sample_label": sample_label,
            "condition_id": "bergseng_2015_" + grp_s.str.lower(),
            "control_condition_id": "",
            "biological_replicate": merged["experiment_number"].astype("string"),
            "technical_replicate": merged["technical_replicate"].astype("string"),
            "run_id": run_ids,
            "organism_name": "Homo sapiens",
            "mhc_class": "II",
            "mhc_allele_set": merged["mhc_allele_set"].astype("string").fillna(""),
            "measured_pool": "hla_class_ii_elution",
            "quantification_method": "DDA_MaxQuant_ion_peak_volume",
            "peptide": pep_clean,
            "peptide_modifications_raw": "",
            "parent_protein_raw": parent_combined,
            "precursor_charge": merged["charges_raw"].astype("string").fillna(""),
            "quantity_kind": "area",
            "quantitative_value": q_vals,
            "quantitative_raw": q_raw,
            "value_status": v_status,
            "measurement_unit": "peak_area",
            "quantity_scale": "raw",
            "normalization_method": "none",
            "lod_value": np.nan,
            "lloq_value": np.nan,
            "eligibility_status": elig,
            "source_conflict_note": conflict_note,
            "cell_line_name": cell_lines,
            "ms_id_evidence": "unreported",
        }
    )
    out = out[out["peptide"] != ""].reset_index(drop=True)
    return _finalize_quantitative_frame(out)


def parse_wolf_levy_2018_mapp_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Wolf-Levy 2018 (PMID 30346940 / PXD009092) MAPP UT vs TNF+IFN workbook (#752, #1092)."""
    import openpyxl

    path = Path(xlsx_path)
    reg = load_quantitative_ms_registry().get("wolf_levy_2018_mapp", {})
    pmid = int(reg.get("pmid", 30346940))
    study_label = str(
        reg.get("study_label")
        or "Wolf-Levy 2018 — HEK293 MAPP intracellular proteasome degradome (UT vs TNFa+IFNg)"
    )
    accession = ";".join(reg.get("source_accessions") or ("PXD009092", "PMC8897557"))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        ws = wb[wb.sheetnames[0]]
        all_rows = list(ws.iter_rows(values_only=True))
        # Row 0: title, Row 1: Log10 Transformed / Imputed banner, Row 2: column headers,
        # Row 3: '(n = 4983)' / '(n = 5311)', Row 4+: peptide rows.
        # Only columns 2 (UT) and 3 (TNF+IFN) are unimputed Log10 Transformed intensities;
        # columns 4 and 5 are imputed and are strictly excluded.
        arms = (
            (2, "hek293_mapp_ut", "", "HEK293 MAPP UT (unimputed Log10 median)"),
            (
                3,
                "hek293_mapp_tnf_ifng",
                "hek293_mapp_ut",
                "HEK293 MAPP TNFa+IFNg (unimputed Log10 median)",
            ),
        )
        for r_idx, row in enumerate(all_rows[4:], start=5):
            if not row or not row[0]:
                continue
            pep = _NON_AA_RE.sub("", str(row[0]).strip().upper())
            if not pep:
                continue
            gene = str(row[1] or "").strip() if len(row) > 1 and row[1] is not None else ""
            for col_i, cond_id, ctrl_id, sample_lbl in arms:
                raw_cell = row[col_i] if len(row) > col_i else None
                q_val, q_raw, v_status, lod_v, lloq_v = parse_quantitative_cell(raw_cell)
                mid = _deterministic_measurement_id(
                    "wolf_levy_2018_mapp",
                    ("moesm10", r_idx, pep, cond_id),
                )
                rows.append(
                    {
                        "measurement_id": mid,
                        "dataset_id": "wolf_levy_2018_mapp",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": accession,
                        "source_record_id": f"pxd009092:moesm10:r{r_idx}",
                        "source_file": path.name,
                        "source_locator": f"Sheet1!R{r_idx}C{col_i + 1}",
                        "sample_id": f"wolflevy2018:{cond_id}",
                        "sample_label": sample_lbl,
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "biological_replicate": "median",
                        "technical_replicate": "",
                        "run_id": cond_id,
                        "organism_name": "Homo sapiens",
                        "mhc_class": "",
                        "mhc_allele_set": "",
                        "measured_pool": "proteasome_associated_peptides",
                        "quantification_method": "DDA_MaxQuant_MAPP_log10_median_intensity",
                        "peptide": pep,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": gene,
                        "precursor_charge": "",
                        "quantity_kind": "intensity",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": v_status,
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "log10",
                        "normalization_method": "log10_transformed_median_unimputed",
                        "lod_value": lod_v,
                        "lloq_value": lloq_v,
                        "eligibility_status": "admitted"
                        if v_status == "observed"
                        else "unobserved_in_run",
                        "source_conflict_note": conflict_note,
                        "ms_id_evidence": "unreported",
                    }
                )
    finally:
        wb.close()

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def parse_goldberg_2025_mapp_zip(zip_path: str | Path) -> pd.DataFrame:
    """Parse Goldberg 2025 (PMID 40044870 / PXD052314) Table 5 MAPP_peptidomics (#825, #1092)."""
    import io
    import zipfile

    import openpyxl

    path = Path(zip_path)
    reg = load_quantitative_ms_registry().get("goldberg_2025_mapp", {})
    pmid = int(reg.get("pmid", 40044870))
    study_label = str(
        reg.get("study_label")
        or "Goldberg 2025 — A549 MAPP intracellular proteasome degradome (Ctrl vs Salmonella 1h/4h)"
    )
    accession = ";".join(reg.get("source_accessions") or ("PXD052314",))
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    run_re = re.compile(r"^Intensity (\d+_A549AMP30_(Ctrl|Infect|Ctrl4|Infect4)_(\d+))$")
    arm_map: dict[str, tuple[str, str]] = {
        "Ctrl": ("a549_mapp_ctrl_1h", ""),
        "Infect": ("a549_mapp_infect_1h", "a549_mapp_ctrl_1h"),
        "Ctrl4": ("a549_mapp_ctrl_4h", ""),
        "Infect4": ("a549_mapp_infect_4h", "a549_mapp_ctrl_4h"),
    }

    with zipfile.ZipFile(path) as zf:
        t5_members = [n for n in zf.namelist() if "Table 5" in n and n.endswith(".xlsx")]
        if not t5_members:
            raise FileNotFoundError(f"Supplementary Table 5 workbook not found in {path}")
        raw_xlsx = zf.read(t5_members[0])

    wb = openpyxl.load_workbook(io.BytesIO(raw_xlsx), read_only=True, data_only=True)
    try:
        ws = wb["MAPP_peptidomics"]
        all_rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    if len(all_rows) < 2:
        return empty_quantitative_ms_frame()

    headers = [str(c or "").strip() for c in all_rows[0]]
    h_idx = {h: i for i, h in enumerate(headers) if h}
    seq_i = h_idx["Sequence"]
    prot_i = h_idx.get("Leading razor protein", h_idx.get("Proteins"))
    gene_i = h_idx.get("Gene names")
    start_i = h_idx.get("Start position")
    end_i = h_idx.get("End position")
    chg_i = h_idx.get("Charges")

    run_specs: list[tuple[int, int | None, str, str, str, str]] = []
    for c_idx, h in enumerate(headers):
        m = run_re.match(h)
        if not m:
            continue
        run_name, cond_tok, rep_num = m.groups()
        cond_id, ctrl_id = arm_map[cond_tok]
        id_type_col = h_idx.get(f"Identification type {run_name}")
        run_specs.append((c_idx, id_type_col, run_name, cond_id, ctrl_id, rep_num))

    if not run_specs:
        return empty_quantitative_ms_frame()

    # Build column-oriented lists for fast vectorized assembly (~253K rows).
    mids: list[str] = []
    rec_ids: list[str] = []
    locators: list[str] = []
    sample_ids: list[str] = []
    sample_labels: list[str] = []
    cond_ids: list[str] = []
    ctrl_ids: list[str] = []
    bio_reps: list[str] = []
    run_ids: list[str] = []
    peptides: list[str] = []
    parents: list[str] = []
    charges: list[str] = []
    q_vals: list[float] = []
    q_raws: list[str] = []
    v_statuses: list[str] = []
    eligs: list[str] = []
    ms_evs: list[str] = []

    for r_idx, row in enumerate(all_rows[1:], start=2):
        if len(row) <= seq_i or not row[seq_i]:
            continue
        pep = _NON_AA_RE.sub("", str(row[seq_i]).strip().upper())
        if not pep:
            continue
        prot = str(row[prot_i] or "").strip() if prot_i is not None and len(row) > prot_i else ""
        if not prot and gene_i is not None and len(row) > gene_i:
            prot = str(row[gene_i] or "").strip()
        chg = str(row[chg_i] or "").strip() if chg_i is not None and len(row) > chg_i else ""
        s_pos = (
            str(row[start_i])
            if start_i is not None and len(row) > start_i and row[start_i] is not None
            else ""
        )
        e_pos = (
            str(row[end_i])
            if end_i is not None and len(row) > end_i and row[end_i] is not None
            else ""
        )
        coord_tag = f";pos={s_pos}-{e_pos}" if s_pos and e_pos else ""
        rec_id = f"pxd052314:table5:r{r_idx}"

        for c_idx, id_col, run_name, cond_id, ctrl_id, rep_num in run_specs:
            raw_v = row[c_idx] if len(row) > c_idx else None
            raw_id = row[id_col] if id_col is not None and len(row) > id_col else None
            ms_ev = _parse_maxquant_id_evidence(raw_id)
            if raw_v is None or raw_v == "" or not isinstance(raw_v, (int, float)):
                val = math.nan
                raw_s = ""
                status = "missing"
                elig = "unobserved_in_run"
            else:
                val = float(raw_v)
                if math.isnan(val):
                    raw_s = ""
                    status = "missing"
                    elig = "unobserved_in_run"
                elif val == 0.0:
                    raw_s = "0"
                    status = "zero_reported"
                    elig = "unobserved_in_run"
                else:
                    raw_s = f"{val:.6g}"
                    status = "observed"
                    elig = "admitted"
            mids.append(f"goldberg2025:r{r_idx}:{run_name}")
            rec_ids.append(rec_id)
            locators.append(f"MAPP_peptidomics!R{r_idx}C{c_idx + 1}{coord_tag}")
            sample_ids.append(f"goldberg2025:{run_name}")
            sample_labels.append(f"A549 MAPP {run_name}")
            cond_ids.append(cond_id)
            ctrl_ids.append(ctrl_id)
            bio_reps.append(rep_num)
            run_ids.append(run_name)
            peptides.append(pep)
            parents.append(prot)
            charges.append(chg)
            q_vals.append(val)
            q_raws.append(raw_s)
            v_statuses.append(status)
            eligs.append(elig)
            ms_evs.append(ms_ev)

    if not mids:
        return empty_quantitative_ms_frame()

    out = pd.DataFrame(
        {
            "measurement_id": mids,
            "dataset_id": "goldberg_2025_mapp",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": accession,
            "source_record_id": rec_ids,
            "source_file": path.name,
            "source_locator": locators,
            "sample_id": sample_ids,
            "sample_label": sample_labels,
            "condition_id": cond_ids,
            "control_condition_id": ctrl_ids,
            "biological_replicate": bio_reps,
            "technical_replicate": "",
            "run_id": run_ids,
            "organism_name": "Homo sapiens",
            "mhc_class": "",
            "mhc_allele_set": "",
            "measured_pool": "proteasome_associated_peptides",
            "quantification_method": "DDA_MaxQuant_MAPP_intensity",
            "peptide": peptides,
            "peptide_modifications_raw": "",
            "parent_protein_raw": parents,
            "precursor_charge": charges,
            "quantity_kind": "intensity",
            "quantitative_value": q_vals,
            "quantitative_raw": q_raws,
            "value_status": v_statuses,
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "normalization_method": "none",
            "lod_value": np.nan,
            "lloq_value": np.nan,
            "eligibility_status": eligs,
            "source_conflict_note": conflict_note,
            "ms_id_evidence": ms_evs,
        }
    )
    return _finalize_quantitative_frame(out)


def _fetch_remote_tar_gz_member_verified(
    url: str,
    member_suffix: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> Path:
    """Stream-extract one member from a remote ``.tar.gz`` archive and verify its SHA-256."""
    import tarfile

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file():
        if expected_sha256 and not allow_unverified_checksum:
            if _sha256_file(dest) == expected_sha256:
                return dest
        elif expected_size is None or dest.stat().st_size == expected_size:
            return dest

    if verbose:
        print(f"Streaming {member_suffix} from {url} ...")
    tmp = dest.with_name(f".{dest.name}.part")
    found = False
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hitlist-quantitative-ms/1.0"})
        with (
            urllib.request.urlopen(req, timeout=300) as resp,
            tarfile.open(fileobj=resp, mode="r|gz") as tf,
        ):
            for member in tf:
                if member.name == member_suffix or member.name.endswith("/" + member_suffix):
                    src_fh = tf.extractfile(member)
                    if src_fh is None:
                        continue
                    with tmp.open("wb") as out:
                        while True:
                            chunk = src_fh.read(1 << 20)
                            if not chunk:
                                break
                            out.write(chunk)
                    found = True
                    break
        if not found:
            raise FileNotFoundError(f"Archive member {member_suffix!r} not found in {url}")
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


def parse_wolf_levy_2018_controlled_mapp_table(
    peptides_txt: str | Path,
    *,
    dataset_id: str,
) -> pd.DataFrame:
    """Parse Wolf-Levy 2018 controlled MAPP MaxQuant peptides.txt (PXD009508 / PXD007263)."""
    import csv

    path = Path(peptides_txt)
    if dataset_id not in (
        "wolf_levy_2018_mapp_epoxomicin",
        "wolf_levy_2018_mapp_cytokine_timecourse",
    ):
        raise ValueError(f"Unsupported controlled MAPP dataset_id: {dataset_id!r}")

    reg = load_quantitative_ms_registry().get(dataset_id, {})
    pmid = int(reg.get("pmid", 30346940))
    study_label = str(reg.get("study_label") or dataset_id)
    accession = ";".join(reg.get("source_accessions") or ())
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    epoxo_re = re.compile(r"^Intensity (\d+_7181-300a_(alpha6|iso|gap)-(ut|epoxo)_([123]))$")
    tnf_re = re.compile(r"^Intensity (\d+_TNF-TP-0-6_([0126])_([123]))$")

    mids: list[str] = []
    rec_ids: list[str] = []
    locators: list[str] = []
    sample_ids: list[str] = []
    sample_labels: list[str] = []
    cond_ids: list[str] = []
    ctrl_ids: list[str] = []
    bio_reps: list[str] = []
    run_ids: list[str] = []
    pools: list[str] = []
    peptides: list[str] = []
    parents: list[str] = []
    charges: list[str] = []
    q_vals: list[float] = []
    q_raws: list[str] = []
    v_statuses: list[str] = []
    eligs: list[str] = []
    ms_evs: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        run_specs: list[tuple[str, str, str, str, str, str, str, str]] = []
        for col in fieldnames:
            if dataset_id == "wolf_levy_2018_mapp_epoxomicin":
                m = epoxo_re.match(col)
                if not m:
                    continue
                run_name, capture, treatment, rep_str = m.groups()
                cond_id = f"hek293_mapp_{capture}_{treatment}"
                ctrl_id = f"hek293_mapp_{capture}_ut" if treatment == "epoxo" else ""
                pool = (
                    "proteasome_associated_peptides"
                    if capture == "alpha6"
                    else "mapp_capture_control"
                )
                cap_elig = "" if capture == "alpha6" else f"capture_control_{capture}"
                id_col = f"Identification type {run_name}"
                run_specs.append((col, id_col, run_name, cond_id, ctrl_id, rep_str, pool, cap_elig))
            else:
                m = tnf_re.match(col)
                if not m:
                    continue
                run_name, hour_str, rep_str = m.groups()
                cond_id = f"hek293_mapp_tnf_{hour_str}h"
                ctrl_id = "hek293_mapp_tnf_0h" if hour_str != "0" else ""
                id_col = f"Identification type {run_name}"
                run_specs.append(
                    (
                        col,
                        id_col,
                        run_name,
                        cond_id,
                        ctrl_id,
                        rep_str,
                        "proteasome_associated_peptides",
                        "",
                    )
                )

        if not run_specs:
            return empty_quantitative_ms_frame()

        tag = "pxd009508" if dataset_id == "wolf_levy_2018_mapp_epoxomicin" else "pxd007263"
        for r_idx, rec in enumerate(reader, start=2):
            seq_raw = str(rec.get("Sequence") or "").strip().upper()
            pep = _NON_AA_RE.sub("", seq_raw)
            if not pep:
                continue
            prot = str(
                rec.get("Leading razor protein")
                or rec.get("Proteins")
                or rec.get("Gene names")
                or ""
            ).strip()
            chg = str(rec.get("Charges") or "").strip()
            s_pos = str(rec.get("Start position") or "").strip()
            e_pos = str(rec.get("End position") or "").strip()
            coord_tag = f";pos={s_pos}-{e_pos}" if s_pos and e_pos else ""
            is_rev = str(rec.get("Reverse") or "").strip() == "+"
            is_contam = str(rec.get("Potential contaminant") or "").strip() == "+"
            rec_id = f"{tag}:peptides:r{r_idx}"

            for int_col, id_col, run_name, cond_id, ctrl_id, rep_str, pool, cap_elig in run_specs:
                raw_v = rec.get(int_col)
                ms_ev = _parse_maxquant_id_evidence(rec.get(id_col))
                q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_v)
                if is_rev:
                    elig = "reverse_decoy_flagged"
                elif is_contam:
                    elig = "contaminant_flagged"
                elif cap_elig:
                    elig = cap_elig
                elif v_status == "observed":
                    elig = "admitted"
                else:
                    elig = "unobserved_in_run"

                mids.append(f"{tag}:r{r_idx}:{run_name}")
                rec_ids.append(rec_id)
                locators.append(f"peptides.txt!R{r_idx}:{int_col}{coord_tag}")
                sample_ids.append(f"{tag}:{run_name}")
                sample_labels.append(f"HEK293 MAPP {run_name}")
                cond_ids.append(cond_id)
                ctrl_ids.append(ctrl_id)
                bio_reps.append(rep_str)
                run_ids.append(run_name)
                pools.append(pool)
                peptides.append(pep)
                parents.append(prot)
                charges.append(chg)
                q_vals.append(q_val)
                q_raws.append(q_raw)
                v_statuses.append(v_status)
                eligs.append(elig)
                ms_evs.append(ms_ev)

    if not mids:
        return empty_quantitative_ms_frame()

    out = pd.DataFrame(
        {
            "measurement_id": mids,
            "dataset_id": dataset_id,
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": accession,
            "source_record_id": rec_ids,
            "source_file": path.name,
            "source_locator": locators,
            "sample_id": sample_ids,
            "sample_label": sample_labels,
            "condition_id": cond_ids,
            "control_condition_id": ctrl_ids,
            "biological_replicate": bio_reps,
            "technical_replicate": "",
            "run_id": run_ids,
            "organism_name": "Homo sapiens",
            "mhc_class": "",
            "mhc_allele_set": "",
            "measured_pool": pools,
            "quantification_method": "DDA_MaxQuant_MAPP_intensity",
            "peptide": peptides,
            "peptide_modifications_raw": "",
            "parent_protein_raw": parents,
            "precursor_charge": charges,
            "quantity_kind": "intensity",
            "quantitative_value": q_vals,
            "quantitative_raw": q_raws,
            "value_status": v_statuses,
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "normalization_method": "none",
            "lod_value": np.nan,
            "lloq_value": np.nan,
            "eligibility_status": eligs,
            "source_conflict_note": conflict_note,
            "ms_id_evidence": ms_evs,
        }
    )
    return _finalize_quantitative_frame(out)


def _resolve_dataset_assets(dataset_id: str) -> list[dict[str, Any]]:
    """Return pinned asset specs (filename, url, sha256, size_bytes) for an ingestible dataset."""
    registry = load_quantitative_ms_registry()
    if dataset_id not in registry:
        raise ValueError(f"Unknown quantitative MS dataset_id: {dataset_id!r}")
    entry = registry[dataset_id]
    assets: list[dict[str, Any]] = []

    if dataset_id == "shapiro_2025_hap1":
        # Pinned immutable PMC Open Data S3 mmc5-mmc8 assets live in entry["source_assets"].
        pass
    elif dataset_id == "nanaware_2024_lymph_dc":
        contract = json.loads(
            _package_data_path(entry["package_contract_ref"]).read_text(encoding="utf-8")
        )
        # Only quantitative workbooks referenced by contract["blocks"] are needed for quantities.
        block_files = {b["filename"] for b in contract["blocks"]}
        for a in contract["assets"]:
            if a["filename"] in block_files:
                assets.append(
                    {
                        "filename": a["filename"],
                        "url": a["source_url"],
                        "sha256": a["sha256"],
                        "size_bytes": a.get("size_bytes"),
                    }
                )
    elif dataset_id == "stopfer_2020_hipmhc_tmt":
        contract = json.loads(
            _package_data_path(entry["package_contract_ref"]).read_text(encoding="utf-8")
        )
        for a in contract["assets"]:
            assets.append(
                {
                    "filename": a["filename"],
                    "url": a["source_url"],
                    "sha256": a["sha256"],
                    "size_bytes": a.get("size_bytes"),
                }
            )
    elif dataset_id == "stopfer_2021_surequant_isomhc":
        contract = json.loads(
            _package_data_path(entry["package_contract_ref"]).read_text(encoding="utf-8")
        )
        for key in (
            "sd01",
            "sd03",
            "sd06",
            "sd07",
            "pride_direct_spike",
            "pride_hipmhc_spikein",
            "pride_skmel5_dmso_meki",
        ):
            a = contract["verified_assets"][key]
            assets.append(
                {
                    "filename": a["filename"],
                    "url": a["url"],
                    "sha256": a["sha256"],
                    "size_bytes": a.get("size_bytes"),
                }
            )

    elif entry.get("assets_manifest_ref"):
        manifest_payload = json.loads(
            _package_data_path(str(entry["assets_manifest_ref"])).read_text(encoding="utf-8")
        )
        for a in manifest_payload.get("assets") or ():
            assets.append(
                {
                    "filename": a["filename"],
                    "url": a["url"],
                    "sha256": a["sha256"],
                    "size_bytes": a.get("size_bytes"),
                }
            )

    for a in entry.get("source_assets") or ():
        assets.append(
            {
                "filename": a["filename"],
                "url": a["url"],
                "sha256": a["sha256"],
                "size_bytes": a.get("size_bytes"),
                "archive_member": a.get("archive_member"),
            }
        )
    return assets


def ingestible_quantitative_ms_datasets() -> list[str]:
    """Return ordered list of registered ``dataset_id`` values with public ingestible sources."""
    registry = load_quantitative_ms_registry()
    return [
        ds_id
        for ds_id, entry in registry.items()
        if str(entry.get("ingestion_status") or "") == "ingestible"
    ]


def fetch_quantitative_ms_sources(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Download and SHA-256-verify pinned public assets for quantitative MS datasets."""
    ds_ids = list(datasets) if datasets is not None else ingestible_quantitative_ms_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "quantitative_ms_sources"
    resolved: dict[str, Path] = {}
    for ds_id in ds_ids:
        entry = load_quantitative_ms_registry().get(ds_id) or {}
        if entry.get("packaged_supplementary_dir"):
            resolved[ds_id] = Path(__file__).parent / "data" / "supplementary"
            continue
        ds_dir = root / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        if ds_id == "sanz_bravo_2018b_erap2_oe":
            from .study_qualifications import _fetch_remote_zip_members_verified

            entry = load_quantitative_ms_registry()[ds_id]
            contract = json.loads(
                _package_data_path(str(entry["package_contract_ref"])).read_text(encoding="utf-8")
            )
            arch = contract["pride_inventory"]["lentiviral_oe_archive"]
            url = str(arch["url"]).replace(
                "https://ftp.pride.ebi.ac.uk/", "http://ftp.pride.ebi.ac.uk/"
            )
            members = {"peptides.txt": arch["verified_extracted_members"]["peptides.txt"]}
            _fetch_remote_zip_members_verified(
                url,
                int(arch["size_bytes"]),
                members,
                ds_dir,
                force=force,
            )
            resolved[ds_id] = ds_dir
            continue
        ftps_conns: dict[str, Any] = {}
        try:
            for spec in _resolve_dataset_assets(ds_id):
                dest = ds_dir / spec["filename"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                url_str = str(spec["url"])
                if spec.get("archive_member"):
                    _fetch_remote_tar_gz_member_verified(
                        url_str,
                        str(spec["archive_member"]),
                        dest,
                        expected_sha256=spec.get("sha256"),
                        expected_size=spec.get("size_bytes"),
                        force=force,
                        allow_unverified_checksum=allow_unverified_checksum,
                        verbose=verbose,
                    )
                elif url_str.startswith("ftps://"):
                    _download_verified_ftps_asset(
                        url_str,
                        dest,
                        expected_sha256=spec.get("sha256"),
                        expected_size=spec.get("size_bytes"),
                        force=force,
                        allow_unverified_checksum=allow_unverified_checksum,
                        conn_cache=ftps_conns,
                    )
                else:
                    _download_verified_asset(
                        url_str,
                        dest,
                        expected_sha256=spec.get("sha256"),
                        expected_size=spec.get("size_bytes"),
                        force=force,
                        allow_unverified_checksum=allow_unverified_checksum,
                        verbose=verbose,
                    )
        finally:
            import contextlib

            for conn in ftps_conns.values():
                with contextlib.suppress(Exception):
                    conn.quit()
        resolved[ds_id] = ds_dir
    return resolved


def parse_hap1_supplement_tables(source_dir: str | Path) -> pd.DataFrame:
    """Parse Shapiro 2025 HAP1 immutable PMC S3 tables (mmc5/6/7/8) into ``quantitative_ms`` (#726)."""
    import csv

    import openpyxl

    from .hap1_quantitative import CONTRACT, _number, _sample_id

    root = Path(source_dir)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    reg = load_quantitative_ms_registry().get("shapiro_2025_hap1", {})
    pmid = int(reg.get("pmid", 40113210))
    study_label = str(reg.get("study_label") or "Shapiro 2025 — HAP1 quantitative")
    accession = ";".join(reg.get("source_accessions") or ("PXD056426",))

    # Build contexts & declared sample roster from mmc5.xlsx + hap1_contract.json
    contexts: dict[tuple[str, str], dict[str, Any]] = {}
    for cond_key, reviewed in contract["contexts"].items():
        for modality, protocol in contract["protocols"].items():
            contexts[(modality, cond_key)] = {
                "context_id": f"{reviewed['condition_id']}:{modality}",
                "condition_id": reviewed["condition_id"],
                "control_condition_id": ""
                if cond_key == "wt"
                else contract["contexts"]["wt"]["condition_id"],
                "organism_name": contract["organism_name"],
                "mhc_class": reviewed["mhc_class"],
                "mhc_genotype": reviewed["mhc"],
                **protocol,
            }

    samples: dict[str, dict[str, Any]] = {}
    mmc5 = root / "mmc5.xlsx"
    if mmc5.is_file():
        wb = openpyxl.load_workbook(mmc5, read_only=True, data_only=True)
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                it = ws.iter_rows(values_only=True)
                header_raw = next(it, None)
                if not header_raw:
                    continue
                headers = [str(c or "").strip() for c in header_raw]
                h_idx = {h: i for i, h in enumerate(headers)}
                cond_col = h_idx.get("knockout_condition", h_idx.get("ko_cond"))
                rep_col = h_idx.get("biological_replicate", h_idx.get("BR"))
                if cond_col is None or rep_col is None:
                    continue
                mode_col = h_idx.get("acquisition_mode", h_idx.get("mode"))
                for row in it:
                    if not row or cond_col >= len(row) or row[cond_col] is None:
                        continue
                    cond_key = str(row[cond_col]).strip()
                    rep_val = str(row[rep_col]).strip() if rep_col < len(row) else ""
                    mode_val = (
                        str(row[mode_col]).strip()
                        if mode_col is not None and mode_col < len(row) and row[mode_col]
                        else ("proteomics" if "proteomics" in sname.lower() else "DIA")
                    )
                    modality = "proteomics" if mode_val == "proteomics" else "elution"
                    if (modality, cond_key) not in contexts:
                        continue
                    sid = _sample_id(modality, cond_key, rep_val)
                    samples[sid] = {
                        "sample_id": sid,
                        "condition_key": cond_key,
                        "modality": modality,
                        "biological_replicate_raw": rep_val,
                        "sample_label_raw": f"{cond_key}_{rep_val}",
                        "ctx": contexts[(modality, cond_key)],
                    }
        finally:
            wb.close()

    col_re = re.compile(
        r"^(.+)_([123])_?\.(sampling_density|intensity|protein_coverage_proteomics)$"
    )
    status_map = {
        "source_positive": "observed",
        "source_negative": "observed",
        "source_zero": "zero_reported",
        "source_missing_empty": "missing",
        "source_missing_NA": "missing",
        "source_nonfinite": "missing",
        "unparsed_source_text": "non_numeric",
    }
    rows: list[dict[str, Any]] = []

    for member in ("mmc6.csv", "mmc7.csv", "mmc8.csv"):
        csv_path = root / member
        if not csv_path.is_file():
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                continue
            field_specs: list[tuple[str, str, str, str, str]] = []
            for field in reader.fieldnames:
                if field in ("peptide", "mapped_proteins", "protein_id"):
                    continue
                m = col_re.match(field)
                if m is None:
                    continue
                cond_key, rep_str, suffix = m.groups()
                field_specs.append((field, cond_key, rep_str, suffix, member))

            for row_idx, rec in enumerate(reader, start=1):
                pep = str(rec.get("peptide") or "").strip().upper()
                parent = str(rec.get("mapped_proteins") or rec.get("protein_id") or "").strip()
                for field, cond_key, rep_str, suffix, mem in field_specs:
                    modality = "elution" if pep or suffix == "sampling_density" else "proteomics"
                    sid = _sample_id(modality, cond_key, rep_str)
                    s_info = samples.get(sid)
                    ctx = (
                        s_info["ctx"]
                        if s_info is not None
                        else contexts.get((modality, cond_key), {})
                    )
                    raw_val = rec.get(field)
                    val, raw_status = _number(raw_val)
                    v_status = status_map.get(raw_status, "missing" if val is None else "observed")
                    q_val = math.nan if v_status == "missing" or val is None else float(val)

                    if mem == "mmc6.csv":
                        pool = "hla_class_i_elution"
                        q_kind, q_unit, q_scale = "intensity", "arbitrary_intensity", "normalized"
                        elig = (
                            "technical_standard_irt"
                            if ("biognosys" in parent.lower() or "irt-kit" in parent.lower())
                            else "deferred_endpoint_recipe"
                        )
                    elif mem == "mmc7.csv":
                        pool = "hla_class_i_elution_noncanonical"
                        q_kind, q_unit, q_scale = "intensity", "arbitrary_intensity", "normalized"
                        elig = (
                            "technical_standard_irt"
                            if ("biognosys" in parent.lower() or "irt-kit" in parent.lower())
                            else "deferred_noncanonical_replay"
                        )
                    else:
                        pool = "matched_bulk_proteomics"
                        if suffix == "intensity":
                            q_kind, q_unit, q_scale = (
                                "lfq_intensity",
                                "arbitrary_intensity",
                                "normalized",
                            )
                        else:
                            q_kind, q_unit, q_scale = (
                                "abundance",
                                "relative_abundance",
                                "relative",
                            )
                        elig = "deferred_endpoint_recipe"

                    mid = _deterministic_measurement_id(
                        "shapiro_2025_hap1", (mem, row_idx, field, pep, parent)
                    )
                    cond_id_str = str(ctx.get("condition_id") or cond_key)
                    raw_geno = str(ctx.get("mhc_genotype") or "").strip()
                    if cond_id_str == "hap1_b2m_ko" or pool == "matched_bulk_proteomics":
                        hap1_allele_set = ""
                    else:
                        hap1_allele_set = ";".join(
                            tok for tok in re.split(r"[;\s,]+", raw_geno) if tok
                        )
                    rows.append(
                        {
                            "measurement_id": mid,
                            "dataset_id": "shapiro_2025_hap1",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": accession,
                            "source_record_id": f"hap1:{mem}:r{row_idx}",
                            "source_file": mem,
                            "source_locator": f"{mem}:row:{row_idx}:{field}",
                            "sample_id": sid,
                            "sample_label": f"{cond_key}_{rep_str}",
                            "condition_id": cond_id_str,
                            "control_condition_id": str(ctx.get("control_condition_id") or ""),
                            "biological_replicate": rep_str,
                            "technical_replicate": "",
                            "run_id": "",
                            "organism_name": str(ctx.get("organism_name") or "Homo sapiens"),
                            "mhc_class": ""
                            if pool == "matched_bulk_proteomics"
                            else str(ctx.get("mhc_class") or "I"),
                            "mhc_allele_set": hap1_allele_set,
                            "measured_pool": pool,
                            "quantification_method": "DDA_MS1_LFQ"
                            if ("proteomics" in pool or "protein_inference" in pool)
                            else "DIA_LFQ",
                            "peptide": pep,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": parent,
                            "precursor_charge": "",
                            "quantity_kind": q_kind,
                            "quantitative_value": q_val,
                            "quantitative_raw": "" if raw_val is None else str(raw_val),
                            "value_status": v_status,
                            "measurement_unit": q_unit,
                            "quantity_scale": q_scale,
                            "normalization_method": str(ctx.get("normalization_policy") or ""),
                            "lod_value": math.nan,
                            "lloq_value": math.nan,
                            "eligibility_status": elig,
                            "source_conflict_note": "",
                        }
                    )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


_MEURER_2021_CONTROLS: dict[str, str] = {
    "dp10_dm_a": "dp10_a",
    "dp10_dm_b": "dp10_b",
    "dp402_dm_a": "dp402_a",
    "dp402_dm_b": "dp402_b",
}

_NIELSEN_2018_CONDITION_BY_LABEL: dict[str, str] = {
    "641_A18_Tpm (BoLA-I A18)": "bola_641_a18_tpm",
    "1011_A10_Tpm (BoLA-I A10)": "bola_1011_a10_tpm",
    "500004_A10 (BoLA-I A10)": "bola_500004_a10_cona",
    "104003_A14 (BoLA-I A14)": "bola_104003_a14_cona",
    "2229_A14_Tpm (BoLA-I A14)": "bola_2229_a14_tpm",
}

_MOTZ_2022_CONDITION_BY_LABEL: dict[str, str] = {
    "PAM mock-infected (SLA-I Lr-Hp 35.0/24.0 mod)": "motz_2022_pam_mock",
    "PAM PRRSV-1 AUT15-33-infected (SLA-I Lr-Hp 35.0/24.0 mod)": "motz_2022_pam_prrsv_aut1533",
}

_GOMEZ_2024_ALLELES_BY_CELL: dict[str, str] = {
    "JY": "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02",
    "HeLa": "HLA-A*68:02;HLA-B*15:03;HLA-C*12:03",
    "SK-MEL-37": "HLA-A*02:01;HLA-A*11:01;HLA-B*15:01;HLA-B*56:01;HLA-C*01:02",
    "Raji": "HLA-A*03:01;HLA-B*15:10;HLA-C*03:04;HLA-C*04:01",
    "Plasma": "",
}

_GOMEZ_2024_TISSUE_BY_CELL: dict[str, str] = {
    "JY": "Blood",
    "HeLa": "Cervix",
    "SK-MEL-37": "Skin",
    "Raji": "Blood",
    "Plasma": "Blood",
}

_GOMEZ_2024_ORGANISM_MAP: dict[str, str] = {
    "HUMAN": "Homo sapiens",
    "SARS2": "Severe acute respiratory syndrome coronavirus 2",
    "EBVG": "Human gammaherpesvirus 4",
    "AEQVI": "Aequorea victoria",
}


_GOMEZ_2024_USECOLS: frozenset[str] = frozenset(
    {
        "Condition",
        "ConditionGenotype",
        "Cell.Line",
        "Genotype",
        "TIMS_ramp",
        "Polygon",
        "BioReplicate",
        "TechReplicate",
        "Sample",
        "Accession",
        "OrganismFirst",
        "Precursor_Id",
        "Sequence",
        "PTM",
        "Charge",
        "RT",
        "invk0",
        "Source_File_ID",
        "mokapot_q_value",
        "Area",
    }
)


def _is_packaged_supplementary_dir(source_dir: str | Path) -> bool:
    packaged = (Path(__file__).parent / "data" / "supplementary").resolve()
    try:
        return Path(source_dir).resolve() == packaged
    except OSError:
        return False


def _resolve_packaged_supplementary_file(source_dir: str | Path, filename: str) -> Path:
    """Resolve a supplementary CSV locally or via the data-assets mirror when externalized (#1788)."""
    path = Path(source_dir) / filename
    if path.is_file():
        return path
    if _is_packaged_supplementary_dir(source_dir):
        from .downloads import EXTERNAL_DATA_ASSETS, packaged_or_fetched

        if filename in EXTERNAL_DATA_ASSETS:
            return packaged_or_fetched(path, filename)
    return path


def parse_meurer_2021_dp_dm_supplements(source_dir: str | Path) -> pd.DataFrame:
    """Parse packaged Meurer 2021 HLA-DP (±HLA-DM) PSM-count supplements (#895, #1155)."""
    root = Path(source_dir)
    files = sorted(root.glob("meurer_2021_dp_dm_dp*.csv.gz"))
    if not files and _is_packaged_supplementary_dir(root):
        from .supplement import load_supplementary_manifest

        manifest_names = sorted(
            str(entry["file"])
            for entry in load_supplementary_manifest()
            if int(entry.get("pmid") or 0) == 33025005
            and str(entry.get("file") or "").startswith("meurer_2021_dp_dm_dp")
        )
        files = [
            resolved
            for fname in manifest_names
            if (resolved := _resolve_packaged_supplementary_file(root, fname)).is_file()
        ]
    if not files:
        raise FileNotFoundError(f"No meurer_2021_dp_dm_dp*.csv.gz files found in {root}")

    reg = load_quantitative_ms_registry().get("meurer_2021_dp_dm", {})
    pmid = int(reg.get("pmid", 33025005))
    study_label = str(reg.get("study_label") or "Meurer 2021 — HeLa HLA-DP (±HLA-DM)")
    parts: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path)
        if df.empty:
            continue
        peps = df["peptide"].astype("string").fillna("").str.strip().str.upper()
        labels = df["attributed_sample_label"].astype("string").fillna("").str.strip()
        conds = labels.str.lower()
        ctrls = conds.map(lambda c: _MEURER_2021_CONTROLS.get(str(c), ""))
        bioreps = labels.str.rsplit("_", n=1).str[-1]
        psms = pd.to_numeric(df["n_supporting_psms"], errors="coerce").astype("Int64")
        vals = psms.astype("float64")
        # #1196: native_target_fpr_high is a configured fixed study cutoff (0.01),
        # NOT a per-observation identification q-value; study cutoff lives in fdr_tier.
        acqs = (
            df["source_acquisitions"].astype("string").fillna("")
            if "source_acquisitions" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        prots = (
            df["native_protein_annotations"].astype("string").fillna("")
            if "native_protein_annotations" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        mods = (
            df["peptide_modifications"].astype("string").fillna("")
            if "peptide_modifications" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        alleles = df["mhc_restriction"].astype("string").fillna("").str.strip()
        row_idx = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": "qms:meurer_2021_dp_dm:" + conds + ":" + peps + ":" + row_idx,
                    "dataset_id": "meurer_2021_dp_dm",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD017154",
                    "source_record_id": path.name + ":" + row_idx,
                    "source_file": path.name,
                    "source_locator": "row=" + row_idx + ";acqs=" + acqs,
                    "sample_id": "meurer_2021:" + conds,
                    "sample_label": labels,
                    "condition_id": conds,
                    "control_condition_id": ctrls,
                    "biological_replicate": bioreps,
                    "technical_replicate": "",
                    "run_id": acqs,
                    "organism_name": "Homo sapiens",
                    "mhc_class": "II",
                    "mhc_allele_set": alleles,
                    "measured_pool": "hla_class_ii_elution",
                    "quantification_method": "DDA_ProteomeDiscoverer_PSM_count",
                    "peptide": peps,
                    "peptide_modifications_raw": mods,
                    "parent_protein_raw": prots,
                    "precursor_charge": "",
                    "quantity_kind": "psm_count",
                    "quantitative_value": vals,
                    "quantitative_raw": psms.astype("string").fillna(""),
                    "value_status": np.where(
                        vals.isna(), "missing", np.where(vals.eq(0), "zero_reported", "observed")
                    ),
                    "measurement_unit": "psm_count",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=df.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=df.index, dtype="boolean"),
                    "n_supporting_psms": psms,
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_nielsen_2018_bola_supplement(source_dir: str | Path) -> pd.DataFrame:
    """Parse packaged Nielsen 2018 bovine BoLA-I PSM-count supplement (#980, #1155)."""
    path = _resolve_packaged_supplementary_file(source_dir, "nielsen_2018_bola_class1.csv.gz")
    if not path.is_file():
        raise FileNotFoundError(f"Nielsen 2018 BoLA supplement not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        return empty_quantitative_ms_frame()
    reg = load_quantitative_ms_registry().get("nielsen_2018_bola_class1", {})
    pmid = int(reg.get("pmid", 29115832))
    study_label = str(reg.get("study_label") or "Nielsen 2018 — Bovine BoLA class I PSM counts")
    peps = df["peptide"].astype("string").fillna("").str.strip().str.upper()
    labels = df["attributed_sample_label"].astype("string").fillna("").str.strip()
    conds = labels.map(
        lambda s: _NIELSEN_2018_CONDITION_BY_LABEL.get(str(s), str(s).lower().replace(" ", "_"))
    )
    alleles = df["host_mhc_types"].astype("string").fillna("").str.strip()
    src_files = df["source_file"].astype("string").fillna("").str.strip()
    psms = pd.to_numeric(df["n_supporting_psms"], errors="coerce").astype("Int64")
    vals = psms.astype("float64")
    scores = df["max_peaks_score"].astype("string").fillna("")
    row_idx = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
    out = pd.DataFrame(
        {
            "measurement_id": "qms:nielsen_2018_bola_class1:" + conds + ":" + peps + ":" + row_idx,
            "dataset_id": "nielsen_2018_bola_class1",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD008151",
            "source_record_id": path.name + ":" + row_idx,
            "source_file": src_files,
            "source_locator": "row=" + row_idx + ";max_peaks_score=" + scores,
            "sample_id": "nielsen_2018:" + conds,
            "sample_label": labels,
            "condition_id": conds,
            "control_condition_id": "",
            "biological_replicate": "",
            "technical_replicate": "",
            "run_id": src_files,
            "organism_name": "Bos taurus",
            "mhc_class": "I",
            "mhc_allele_set": alleles,
            "measured_pool": "hla_class_i_elution",
            "quantification_method": "DDA_PEAKS_PSM_count",
            "peptide": peps,
            "peptide_modifications_raw": "",
            "parent_protein_raw": "",
            "precursor_charge": "",
            "quantity_kind": "psm_count",
            "quantitative_value": vals,
            "quantitative_raw": psms.astype("string").fillna(""),
            "value_status": np.where(
                vals.isna(), "missing", np.where(vals.eq(0), "zero_reported", "observed")
            ),
            "measurement_unit": "psm_count",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": "admitted",
            "source_conflict_note": "",
            "quantification_level": "peptide",
            "is_imputed": pd.Series(False, index=df.index, dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=df.index, dtype="boolean"),
            "n_supporting_psms": psms,
        }
    )
    return _finalize_quantitative_frame(out)


def parse_motz_2022_pig_sla_supplement(source_dir: str | Path) -> pd.DataFrame:
    """Parse packaged Mötz 2022 porcine SLA-I PSM-count supplement (#980, #1155)."""
    path = _resolve_packaged_supplementary_file(source_dir, "motz_2022_pig_sla_class1.csv.gz")
    if not path.is_file():
        raise FileNotFoundError(f"Mötz 2022 pig SLA supplement not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        return empty_quantitative_ms_frame()
    reg = load_quantitative_ms_registry().get("motz_2022_pig_sla_class1", {})
    pmid = int(reg.get("pmid", 36146698))
    study_label = str(reg.get("study_label") or "Mötz 2022 — Porcine SLA-I PSM counts")
    peps = df["peptide"].astype("string").fillna("").str.strip().str.upper()
    labels = df["attributed_sample_label"].astype("string").fillna("").str.strip()
    conds = labels.map(
        lambda s: _MOTZ_2022_CONDITION_BY_LABEL.get(str(s), str(s).lower().replace(" ", "_"))
    )
    ctrls = np.where(conds.eq("motz_2022_pam_prrsv_aut1533"), "motz_2022_pam_mock", "")
    src_orgs = df["source_organism"].astype("string").fillna("Sus scrofa").str.strip()
    src_files = df["source_file"].astype("string").fillna("").str.strip()
    runs = df["replicate_runs"].astype("string").fillna("").str.strip()
    mods = df["peptide_modifications"].astype("string").fillna("").str.strip()
    prots = df["protein_accessions"].astype("string").fillna("").str.strip()
    psms = pd.to_numeric(df["n_supporting_psms"], errors="coerce").astype("Int64")
    vals = psms.astype("float64")
    scores = df["max_peptideshaker_score"].astype("string").fillna("")
    row_idx = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
    out = pd.DataFrame(
        {
            "measurement_id": "qms:motz_2022_pig_sla_class1:" + conds + ":" + peps + ":" + row_idx,
            "dataset_id": "motz_2022_pig_sla_class1",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD035499",
            "source_record_id": path.name + ":" + row_idx,
            "source_file": src_files,
            "source_locator": "row=" + row_idx + ";replicates=" + runs + ";score=" + scores,
            "sample_id": "motz_2022:" + conds,
            "sample_label": labels,
            "condition_id": conds,
            "control_condition_id": ctrls,
            "biological_replicate": runs,
            "technical_replicate": "",
            "run_id": runs,
            "organism_name": "Sus scrofa",
            "source_organism": src_orgs,
            "mhc_species": "Sus scrofa",
            "mhc_class": "I",
            "mhc_allele_set": "SLA-1*07;SLA-1*08;SLA-1*12;SLA-1*13;SLA-2*06;SLA-2*10;SLA-3*04;SLA-3*05",
            "measured_pool": "hla_class_i_elution",
            "quantification_method": "DDA_PeptideShaker_PSM_count",
            "peptide": peps,
            "peptide_modifications_raw": mods,
            "parent_protein_raw": prots,
            "precursor_charge": "",
            "quantity_kind": "psm_count",
            "quantitative_value": vals,
            "quantitative_raw": psms.astype("string").fillna(""),
            "value_status": np.where(
                vals.isna(), "missing", np.where(vals.eq(0), "zero_reported", "observed")
            ),
            "measurement_unit": "psm_count",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": "admitted",
            "source_conflict_note": "",
            "quantification_level": "peptidoform",
            "is_imputed": pd.Series(False, index=df.index, dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=df.index, dtype="boolean"),
            "n_supporting_psms": psms,
        }
    )
    return _finalize_quantitative_frame(out)


def parse_gomez_zepeda_2024_pasef_zips(source_dir: str | Path) -> pd.DataFrame:
    """Parse Gomez-Zepeda 2024 Nature Comms S4 (MOESM7) + S6 (MOESM9) DDA-PASEF precursor areas (#1155)."""
    import zipfile

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("gomez_zepeda_2024_pasef", {})
    pmid = int(reg.get("pmid", 38480730))
    study_label = str(
        reg.get("study_label") or "Gomez-Zepeda 2024 — Thunder-DDA-PASEF HLA-I precursor peak areas"
    )

    specs = (
        ("41467_2024_46380_MOESM7_ESM.zip", "S4_pep_all_06154.csv", "s4"),
        ("41467_2024_46380_MOESM9_ESM.zip", "S6_pep_all_06133b.csv", "s6"),
    )
    parts: list[pd.DataFrame] = []
    for zip_name, member_name, tag in specs:
        zpath = root / zip_name
        if not zpath.is_file():
            continue
        with zipfile.ZipFile(zpath) as zf, zf.open(member_name) as fh:
            raw = pd.read_csv(
                fh,
                usecols=lambda c: c in _GOMEZ_2024_USECOLS,
                low_memory=False,
            )
        if raw.empty:
            continue

        peps = (
            raw["Sequence"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(r"[^A-Z]", "", regex=True)
        )
        valid = peps.str.len() >= 5
        raw = raw.loc[valid].reset_index(drop=True)
        peps = peps.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        cell = raw["Cell.Line"].astype("string").fillna("").str.strip()
        cell_clean = cell.where(cell.ne("Plasma"), "")
        tissues = cell.map(lambda c: _GOMEZ_2024_TISSUE_BY_CELL.get(str(c), ""))
        alleles = cell.map(lambda c: _GOMEZ_2024_ALLELES_BY_CELL.get(str(c), ""))
        org_first = raw["OrganismFirst"].astype("string").fillna("").str.strip().str.upper()
        src_org = org_first.map(lambda o: _GOMEZ_2024_ORGANISM_MAP.get(str(o), "Homo sapiens"))

        if tag == "s6" and "ConditionGenotype" in raw.columns:
            cond_raw = raw["ConditionGenotype"].astype("string").fillna("").str.strip()
            cond_id = ("gomez_2024_" + cond_raw.str.lower()).astype("string")
            geno = raw["Genotype"].astype("string").fillna("").str.strip()
            ctrl_cond = np.where(
                geno.eq("WT"),
                "",
                "gomez_2024_" + cell.str.lower() + "_wt",
            )
            cg_id = "gomez_2024_s6_" + cell.str.lower() + "_spike"
            ptarget = "SARS-CoV-2 Spike"
            pmode = np.where(geno.eq("WT"), "none", "overexpression")
        else:
            cond_raw = raw["Condition"].astype("string").fillna("").str.strip()
            cond_id = (
                "gomez_2024_" + cond_raw.str.lower().str.replace("-", "_", regex=False)
            ).astype("string")
            poly = raw["Polygon"].astype("string").fillna("None").str.strip()
            ramp = raw["TIMS_ramp"].astype("string").fillna("").str.strip().str.lower()
            ctrl_cond = np.where(
                poly.eq("Thunder"),
                "gomez_2024_"
                + ramp
                + "_"
                + cell.str.lower().str.replace("-", "_", regex=False)
                + "_none",
                "",
            )
            cg_id = (
                "gomez_2024_s4_" + ramp + "_" + cell.str.lower().str.replace("-", "_", regex=False)
            )
            ptarget = ""
            pmode = "none"

        sample_raw = raw["Sample"].astype("string").fillna("").str.strip()
        biorep = raw["BioReplicate"].astype("string").fillna("").str.strip()
        techrep = raw["TechReplicate"].astype("string").fillna("").str.strip()
        run_id = raw["Source_File_ID"].astype("string").fillna("").str.strip()
        charge = (
            pd.to_numeric(raw["Charge"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("")
        )
        mods = raw["PTM"].astype("string").fillna("").str.strip()
        prots = raw["Accession"].astype("string").fillna("").str.strip()
        prec_id = raw["Precursor_Id"].astype("string").fillna("").str.strip()
        rt_min = pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
        invk0 = pd.to_numeric(raw["invk0"], errors="coerce").astype("float64")
        invk0 = invk0.where(invk0 > 0.0, np.nan)
        qval = (
            pd.to_numeric(raw["mokapot_q_value"], errors="coerce").astype("float64")
            if "mokapot_q_value" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        area = pd.to_numeric(raw["Area"], errors="coerce").astype("float64")
        val_status = pd.Series("observed", index=raw.index, dtype="string")
        val_status = val_status.where(area.notna(), "missing")
        val_status = val_status.where(~area.eq(0.0), "zero_reported")
        row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype("string")

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": "qms:gomez_zepeda_2024_pasef:" + tag + ":" + row_idx,
                    "dataset_id": "gomez_zepeda_2024_pasef",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD040385",
                    "source_record_id": f"{tag}:" + prec_id + ":" + row_idx,
                    "source_file": zip_name,
                    "source_locator": f"member={member_name};row=" + row_idx,
                    "sample_id": "gomez_2024:" + tag + ":" + sample_raw,
                    "sample_label": sample_raw,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_cond,
                    "biological_replicate": biorep,
                    "technical_replicate": techrep,
                    "run_id": run_id,
                    "organism_name": "Homo sapiens",
                    "source_organism": src_org,
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_clean,
                    "source_tissue": tissues,
                    "mhc_class": "I",
                    "mhc_allele_set": alleles,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_PASEF_PEAKS_MS1_area",
                    "peptide": peps,
                    "peptide_modifications_raw": mods,
                    "parent_protein_raw": prots,
                    "precursor_charge": charge,
                    "quantity_kind": "area",
                    "quantitative_value": area,
                    "quantitative_raw": raw["Area"].astype("string").fillna(""),
                    "value_status": val_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "contrast_group_id": cg_id,
                    "perturbation_target": ptarget,
                    "perturbation_mode": pmode,
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=raw.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=raw.index, dtype="boolean"),
                    "identification_qvalue": qval,
                    "retention_time_min": rt_min,
                    "ion_mobility_inv_k0": invk0,
                }
            )
        )

    if not parts:
        raise FileNotFoundError(f"Neither Gomez-Zepeda 2024 MOESM7 nor MOESM9 zip found in {root}")
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


# ── Wave 2A PRIDE Shotgun MS Intensity Parsers (#1155) ──────────────────────

_PEAKS_MOD_PAREN_RE = re.compile(r"\([^)]*\)")
_NON_AA_RE = re.compile(r"[^A-Z]")

_CHONG_2018_ALLELES_I: dict[str, str] = {
    "CD165": "HLA-A*02:05;HLA-A*24:02;HLA-B*15:01;HLA-B*50:01;HLA-C*03:03;HLA-C*06:02",
    "CM467": "HLA-A*01:01;HLA-A*24:02;HLA-B*13:02;HLA-B*39:06;HLA-C*06:02;HLA-C*12:03",
    "JY": "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02",
    "PD42": "HLA-A*02:06;HLA-A*24:02;HLA-B*07:02;HLA-B*55:01;HLA-C*01:02;HLA-C*07:02",
    "RA957": "HLA-A*02:20;HLA-A*68:01;HLA-B*35:03;HLA-B*39:01;HLA-C*04:01;HLA-C*07:02",
    "TIL1": "HLA-A*02:01;HLA-B*18:01;HLA-B*38:01;HLA-C*05:01",
    "TIL3": "HLA-A*01:01;HLA-A*23:01;HLA-B*07:02;HLA-B*15:01;HLA-C*12:03;HLA-C*14:02",
    "UWB1.289": "HLA-A*03:01;HLA-A*68:01;HLA-B*07:02;HLA-C*03:32;HLA-C*07:02",
}

_CHONG_2018_ALLELES_II: dict[str, str] = {
    "CD165": (
        "HLA-DPA1*01:03/DPB1*04:01;HLA-DPA1*01:03/DPB1*04:02;"
        "HLA-DQA1*05:05/DQB1*03:01;HLA-DRB1*11:01;HLA-DRB3*02:02"
    ),
    "CM467": (
        "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*23:01;"
        "HLA-DQA1*01:02/DQB1*02:02;HLA-DQA1*01:02/DQB1*05:02;"
        "HLA-DQA1*02:01/DQB1*02:02;HLA-DQA1*02:01/DQB1*05:02;"
        "HLA-DRB1*07:01;HLA-DRB1*16:01;HLA-DRB4*01:03;HLA-DRB5*02:02"
    ),
    "JY": (
        "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*04:01;"
        "HLA-DQA1*01:03/DQB1*03:02;HLA-DQA1*01:03/DQB1*06:03;"
        "HLA-DQA1*03:01/DQB1*03:02;HLA-DQA1*03:01/DQB1*06:03;"
        "HLA-DRB1*04:04;HLA-DRB1*13:01;HLA-DRB3*01:01;HLA-DRB4*01:03"
    ),
    "PD42": (
        "HLA-DPA1*01:03/DPB1*04:01;HLA-DPA1*01:03/DPB1*05:01;"
        "HLA-DPA1*02:02/DPB1*04:01;HLA-DPA1*02:02/DPB1*05:01;"
        "HLA-DQA1*01:01/DQB1*05:01;HLA-DQA1*01:01/DQB1*06:02;"
        "HLA-DQA1*01:02/DQB1*05:01;HLA-DQA1*01:02/DQB1*06:02;"
        "HLA-DRB1*01:02;HLA-DRB1*15:01;HLA-DRB5*01:01"
    ),
    "RA957": (
        "HLA-DPA1*01:03/DPB1*04:01;HLA-DPA1*01:03/DPB1*04:02;"
        "HLA-DQA1*03:03/DQB1*03:01;HLA-DQA1*03:03/DQB1*04:02;"
        "HLA-DQA1*04:01/DQB1*03:01;HLA-DQA1*04:01/DQB1*04:02;"
        "HLA-DRB1*04:01;HLA-DRB1*08:01;HLA-DRB4*01:03"
    ),
    "TIL1": (
        "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*04:01;"
        "HLA-DQA1*01:01/DQB1*03:01;HLA-DQA1*01:01/DQB1*05:01;"
        "HLA-DQA1*03:03/DQB1*03:01;HLA-DQA1*03:03/DQB1*05:01;"
        "HLA-DRB1*01:01;HLA-DRB1*04:08;HLA-DRB4*01:03"
    ),
    "TIL3": (
        "HLA-DPA1*01:03/DPB1*03:01;HLA-DPA1*01:03/DPB1*04:01;"
        "HLA-DQA1*01:02/DQB1*03:01;HLA-DQA1*01:02/DQB1*05:02;"
        "HLA-DQA1*05:05/DQB1*03:01;HLA-DQA1*05:05/DQB1*05:02;"
        "HLA-DRB1*12:01;HLA-DRB1*15:01;HLA-DRB3*02:02;HLA-DRB5*01:01"
    ),
    "3830-NJF": (
        "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*06:01;"
        "HLA-DQA1*03:01/DQB1*03:01;HLA-DQA1*03:01/DQB1*03:02;"
        "HLA-DQA1*05:05/DQB1*03:01;HLA-DQA1*05:05/DQB1*03:02;"
        "HLA-DRB1*04:04;HLA-DRB1*11:01;HLA-DRB3*02:02;HLA-DRB4*01:03"
    ),
    "3849-BR": (
        "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*04:01;"
        "HLA-DQA1*05:05/DQB1*03:01;HLA-DRB1*11:04;HLA-DRB3*02:02"
    ),
    "3865-DM": (
        "HLA-DPA1*01:03/DPB1*04:01;HLA-DPA1*01:03/DPB1*20:01;"
        "HLA-DQA1*01:01/DQB1*03:03;HLA-DQA1*01:01/DQB1*05:01;"
        "HLA-DQA1*02:01/DQB1*03:03;HLA-DQA1*02:01/DQB1*05:01;"
        "HLA-DRB1*01:01;HLA-DRB1*07:01;HLA-DRB4*01:03"
    ),
    "3912-BAM": (
        "HLA-DPA1*01:03/DPB1*04:01;HLA-DQA1*03:01/DQB1*02:01;"
        "HLA-DQA1*03:01/DQB1*03:02;HLA-DQA1*05:01/DQB1*02:01;"
        "HLA-DQA1*05:01/DQB1*03:02;HLA-DRB1*03:01;HLA-DRB1*04:01;"
        "HLA-DRB3*01:01;HLA-DRB4*01:03"
    ),
}

_CHONG_2018_TISSUE: dict[str, str] = {
    "CD165": "EBV-LCL",
    "CM467": "EBV-LCL",
    "JY": "EBV-LCL",
    "PD42": "EBV-LCL",
    "RA957": "EBV-LCL",
    "TIL1": "Melanoma TIL",
    "TIL3": "Melanoma TIL",
    "UWB1.289": "Ovary",
    "3830-NJF": "Meningioma",
    "3849-BR": "Meningioma",
    "3865-DM": "Meningioma",
    "3912-BAM": "Meningioma",
}

_CHONG_2018_CELL_LINES: frozenset[str] = frozenset(
    {"CD165", "CM467", "JY", "PD42", "RA957", "UWB1.289"}
)

_DE_BEIJER_ORGANISM_MAP: dict[str, str] = {
    "HUMAN": "Homo sapiens",
    "HBV": "Hepatitis B virus",
}

_PXD051490_FALLBACK_HLA: dict[str, str] = {
    "D1": "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*55:01;HLA-C*03:03;HLA-C*07:02",
    "D2": "HLA-A*02:01;HLA-A*11:01;HLA-B*35:01;HLA-B*40:01;HLA-C*03:04;HLA-C*04:01",
    "D3": "HLA-A*02:01;HLA-A*11:01;HLA-B*08:01;HLA-B*15:01;HLA-C*03:03;HLA-C*07:01",
    "D4": "HLA-A*02:01;HLA-A*11:01;HLA-B*35:01;HLA-B*40:01;HLA-C*03:04;HLA-C*04:01",
    "D5": "HLA-A*02:01;HLA-A*11:01;HLA-B*08:01;HLA-B*44:02;HLA-C*05:01;HLA-C*07:01",
    "D6": "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*51:01;HLA-C*07:02;HLA-C*14:02",
}


def _clean_peaks_peptide_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Strip PEAKS inline mass-shift annotations like ``M(+15.99)`` -> ``M`` cleanly.

    Returns ``(clean_peptide, raw_modified_or_empty)``.
    """
    raw = series.astype("string").fillna("").str.strip()
    has_mod = raw.str.contains(r"\(", regex=True)
    clean = (
        raw.str.replace(_PEAKS_MOD_PAREN_RE, "", regex=True)
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    mod_raw = raw.where(has_mod, "")
    return clean, mod_raw


def parse_psoriatic_arthritis_2026_pasef(source_dir: str | Path) -> pd.DataFrame:
    """Parse PXD062985 FragPipe/IonQuant combined_peptides.tsv + SDRF (#1155)."""
    root = Path(source_dir)
    tsv_path = root / "combined_peptides.tsv"
    if not tsv_path.is_file():
        raise FileNotFoundError(f"PXD062985 combined_peptides.tsv not found: {tsv_path}")

    reg = load_quantitative_ms_registry().get("psoriatic_arthritis_2026_pasef", {})
    pmid = int(reg.get("pmid", 42653321))
    study_label = str(
        reg.get("study_label")
        or "Psoriatic arthritis PBMC HLA-I DDA-PASEF (PXD062985 — FragPipe/IonQuant)"
    )

    sdrf_meta: dict[str, dict[str, str]] = {}
    sdrf_path = root / "PXD062985_community_annotated.sdrf.tsv"
    if sdrf_path.is_file():
        sdrf_df = pd.read_csv(sdrf_path, sep="\t", dtype="string").fillna("")
        for srow in sdrf_df.to_dict(orient="records"):
            indiv = str(srow.get("characteristics[individual]", "")).strip()
            src_name = str(srow.get("source name", "")).strip()
            disease = str(srow.get("characteristics[disease]", "")).strip().lower()
            data_file = str(srow.get("comment[data file]", "")).strip()
            batch = str(srow.get("comment[sample preparation batch]", "")).strip()
            if indiv:
                sdrf_meta[indiv] = {
                    "source_name": src_name,
                    "disease": disease,
                    "data_file": data_file,
                    "batch": batch,
                }

    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    if df.empty:
        return empty_quantitative_ms_frame()

    peps = (
        df["Peptide Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    valid_pep = peps.str.len() >= 5
    df = df.loc[valid_pep].reset_index(drop=True)
    peps = peps.loc[valid_pep].reset_index(drop=True)
    if df.empty:
        return empty_quantitative_ms_frame()

    prot_id = (
        df["Protein ID"].astype("string").fillna("").str.strip()
        if "Protein ID" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    gene = (
        df["Gene"].astype("string").fillna("").str.strip()
        if "Gene" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    parent_prot = prot_id.where(gene.eq(""), prot_id + " (" + gene + ")")
    raw_charges = (
        df["Charges"].astype("string").fillna("").str.strip()
        if "Charges" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    # FragPipe combined_peptides.tsv concatenates multi-charge sets without delimiters
    # (e.g. "12", "23", "123", "13"); keep only unambiguous single-digit charge states (#1878).
    charges = raw_charges.where(raw_charges.str.fullmatch(r"[1-9]"), "")
    row_nums = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")

    mt_cols = [c for c in df.columns if c.endswith(" Match Type")]
    parts: list[pd.DataFrame] = []
    for mt_col in mt_cols:
        sample_tok = mt_col[: -len(" Match Type")].strip()
        sc_col = f"{sample_tok} Spectral Count"
        int_col = f"{sample_tok} Intensity"
        lfq_col = f"{sample_tok} MaxLFQ Intensity"
        if int_col not in df.columns:
            continue

        mt_vals = df[mt_col].astype("string").fillna("").str.strip()
        matched = mt_vals.isin(["MS/MS", "MBR"])
        if not bool(matched.any()):
            continue

        idx = df.index[matched]
        sub_peps = peps.loc[idx].reset_index(drop=True)
        sub_prot = parent_prot.loc[idx].reset_index(drop=True)
        sub_chg = charges.loc[idx].reset_index(drop=True)
        sub_rows = row_nums.loc[idx].reset_index(drop=True)
        sub_mt = mt_vals.loc[idx].reset_index(drop=True)
        is_mbr = sub_mt.eq("MBR").astype("boolean")
        psms = (
            pd.to_numeric(df.loc[idx, sc_col], errors="coerce")
            .astype("Int64")
            .reset_index(drop=True)
            if sc_col in df.columns
            else pd.Series(pd.NA, index=range(len(idx)), dtype="Int64")
        )

        indiv_id = sample_tok.split("_", 1)[0]
        cohort_tag = sample_tok.split("_", 1)[1] if "_" in sample_tok else ""
        s_info = sdrf_meta.get(indiv_id, {})
        disease = s_info.get("disease") or (
            "psoriatic arthritis" if cohort_tag.upper() == "PSA" else "normal"
        )
        is_psa = "psoriatic" in disease or cohort_tag.upper() == "PSA"
        cond_id = f"pxd062985_psa_{indiv_id}" if is_psa else f"pxd062985_hc_{indiv_id}"
        run_id = s_info.get("data_file") or sample_tok
        batch = s_info.get("batch") or ""
        sample_lbl = s_info.get("source_name") or sample_tok
        loc_base = (
            "row="
            + sub_rows
            + ";col="
            + sample_tok
            + ";match="
            + sub_mt
            + (f";batch={batch}" if batch else "")
        )

        # 1) Raw MS1 Intensity
        raw_int = df.loc[idx, int_col].reset_index(drop=True)
        val_int = pd.to_numeric(raw_int, errors="coerce").astype("float64")
        st_int = pd.Series("observed", index=val_int.index, dtype="string")
        st_int = st_int.where(val_int.notna(), "missing")
        st_int = st_int.where(~val_int.eq(0.0), "zero_reported")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:pxd062985:{sample_tok}:int:" + sub_rows,
                    "dataset_id": "psoriatic_arthritis_2026_pasef",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD062985",
                    "source_record_id": f"combined_peptides:{sample_tok}:int:" + sub_rows,
                    "source_file": tsv_path.name,
                    "source_locator": loc_base + ";metric=Intensity",
                    "sample_id": f"pxd062985:{sample_tok}",
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": indiv_id,
                    "technical_replicate": "1",
                    "run_id": run_id,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "source_tissue": "Blood",
                    "mhc_class": "I",
                    "mhc_allele_set": "",
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_PASEF_FragPipe_IonQuant",
                    "peptide": sub_peps,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": sub_prot,
                    "precursor_charge": sub_chg,
                    "quantity_kind": "intensity",
                    "quantitative_value": val_int,
                    "quantitative_raw": raw_int.astype("string").fillna(""),
                    "value_status": st_int,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "ms_id_evidence": np.where(is_mbr.fillna(False), "match_between_runs", "msms"),
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=val_int.index, dtype="boolean"),
                    "is_match_between_runs": is_mbr,
                    "n_supporting_psms": psms,
                }
            )
        )

        # 2) IonQuant MaxLFQ Intensity
        if lfq_col in df.columns:
            raw_lfq = df.loc[idx, lfq_col].reset_index(drop=True)
            val_lfq = pd.to_numeric(raw_lfq, errors="coerce").astype("float64")
            st_lfq = pd.Series("observed", index=val_lfq.index, dtype="string")
            st_lfq = st_lfq.where(val_lfq.notna(), "missing")
            st_lfq = st_lfq.where(~val_lfq.eq(0.0), "zero_reported")
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:pxd062985:{sample_tok}:lfq:" + sub_rows,
                        "dataset_id": "psoriatic_arthritis_2026_pasef",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD062985",
                        "source_record_id": f"combined_peptides:{sample_tok}:lfq:" + sub_rows,
                        "source_file": tsv_path.name,
                        "source_locator": loc_base + ";metric=MaxLFQ",
                        "sample_id": f"pxd062985:{sample_tok}",
                        "sample_label": sample_lbl,
                        "condition_id": cond_id,
                        "control_condition_id": "",
                        "biological_replicate": indiv_id,
                        "technical_replicate": "1",
                        "run_id": run_id,
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "source_tissue": "Blood",
                        "mhc_class": "I",
                        "mhc_allele_set": "",
                        "measured_pool": "hla_class_i_elution",
                        "quantification_method": "DDA_PASEF_FragPipe_IonQuant",
                        "peptide": sub_peps,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": sub_prot,
                        "precursor_charge": sub_chg,
                        "quantity_kind": "lfq_intensity",
                        "quantitative_value": val_lfq,
                        "quantitative_raw": raw_lfq.astype("string").fillna(""),
                        "value_status": st_lfq,
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "normalized",
                        "normalization_method": "IonQuant_MaxLFQ",
                        "eligibility_status": "admitted",
                        "source_conflict_note": "",
                        "ms_id_evidence": np.where(
                            is_mbr.fillna(False), "match_between_runs", "msms"
                        ),
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=val_lfq.index, dtype="boolean"),
                        "is_match_between_runs": is_mbr,
                        "n_supporting_psms": psms,
                    }
                )
            )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def _pxd051490_parse_run_metadata(
    source_file: str,
    key_map: dict[str, dict[str, str]],
    hla_by_donor: dict[str, str],
) -> tuple[str, str, str, str, str, str, str]:
    """Return ``(donor, cell_type, adjuvant, acq_mode, tech_rep, mhc_alleles, sample_label)``."""
    info = key_map.get(source_file)
    if info:
        donor = info["donor"]
        cell_type = info["cell_type"]
        adjuvant = info["adjuvant"]
        acq_mode = info["acq_mode"]
        tech_rep = info["tech_rep"]
        sample_label = info["manuscript_name"]
    else:
        sf_low = source_file.lower()
        acq_mode = "DIA" if "_dia_" in sf_low else "DDA"
        if "noslp" in sf_low:
            adjuvant = "AV_noSLP"
        elif "amplivant" in sf_low or "_av" in sf_low:
            adjuvant = "AV"
        elif "polylc" in sf_low or "polyic" in sf_low or "_pic" in sf_low:
            adjuvant = "PIC"
        else:
            adjuvant = "unknown"
        m_hd = re.search(r"hd0?(\d+)", sf_low)
        m_dc = re.search(r"dc(\d+)", sf_low)
        if "kk07" in sf_low or source_file.startswith("2322_"):
            cell_type = "Prim. DC"
            donor = f"KK07_DC{m_dc.group(1)}" if m_dc else "KK07"
        else:
            cell_type = "moDC"
            if m_hd:
                donor = f"D{int(m_hd.group(1))}"
            elif m_dc:
                donor = f"D{int(m_dc.group(1))}"
            else:
                donor = "unknown"
        tech_rep = "2" if "run2" in sf_low else ("3" if "run3" in sf_low else "1")
        sample_label = f"{donor} {adjuvant}".strip()

    alleles = hla_by_donor.get(donor, _PXD051490_FALLBACK_HLA.get(donor, ""))
    return donor, cell_type, adjuvant, acq_mode, tech_rep, alleles, sample_label


def parse_pxd051490_slp_dia_dda(source_dir: str | Path) -> pd.DataFrame:
    """Parse Kessler 2025 (PXD051490) PEAKS DIA + DDA PSM peak areas (#1155)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("pxd051490_slp_dia_dda", {})
    pmid = int(reg.get("pmid", 39827205))
    study_label = str(
        reg.get("study_label")
        or "Kessler 2025 — SLP-pulsed moDC/primary DC HLA-I DDA+DIA (PXD051490)"
    )

    hla_by_donor: dict[str, str] = dict(_PXD051490_FALLBACK_HLA)
    sdrf_path = root / "PXD051490_community_annotated.sdrf.tsv"
    if sdrf_path.is_file():
        sdrf_df = pd.read_csv(sdrf_path, sep="\t", dtype="string").fillna("")
        for srow in sdrf_df.to_dict(orient="records"):
            indiv = str(srow.get("characteristics[individual]", "")).strip()
            typing = str(srow.get("characteristics[mhc typing]", "")).strip()
            if indiv and typing and typing.lower() != "not available":
                hla_by_donor[indiv] = typing

    key_map: dict[str, dict[str, str]] = {}
    key_path = root / "Donor_Translation_Key_Updated_June26_for_upload_PRIDE.xlsx"
    if key_path.is_file():
        kdf = pd.read_excel(key_path)
        for krow in kdf.to_dict(orient="records"):
            m_name = str(krow.get("Manuscript name", "") or "").strip()
            donor_num = krow.get("Manuscript donor nr.")
            donor = f"D{int(donor_num)}" if donor_num is not None and pd.notna(donor_num) else ""
            cell_type = str(krow.get("Cell type", "") or "moDC").strip()
            acq = str(krow.get("Acquisition type", "") or "").strip().upper()
            raw_adj = str(krow.get("Adjuvant", "") or "").strip()
            # Note: DIA rows in the Excel key have "moDC" pasted in the Adjuvant column;
            # Manuscript name ("D1 AV" / "D1 PIC") is authoritative.
            if " AV" in m_name or raw_adj.upper() == "AV":
                adjuvant = "AV"
            elif " PIC" in m_name or raw_adj.upper() == "PIC":
                adjuvant = "PIC"
            else:
                adjuvant = raw_adj or "unknown"
            for col_name, default_rep in (("Source file 1", "1"), ("Source file  2", "2")):
                if col_name not in kdf.columns:
                    continue
                cell_val = krow.get(col_name)
                if pd.isna(cell_val):
                    continue
                tokens = [tok.strip() for tok in str(cell_val).split(";") if tok.strip()]
                for tok_i, fn in enumerate(tokens, start=1):
                    # D7-D9 repeat the same semicolon-delimited pair in both columns; never
                    # overwrite Source file 1 replicate assignments from duplicate Source file 2 (#1202).
                    if fn in key_map:
                        continue
                    rep = (
                        "2"
                        if "run2" in fn.lower()
                        else (
                            "3"
                            if "run3" in fn.lower()
                            else (str(tok_i) if len(tokens) > 1 else default_rep)
                        )
                    )
                    key_map[fn] = {
                        "donor": donor or "unknown",
                        "cell_type": cell_type,
                        "adjuvant": adjuvant,
                        "acq_mode": acq or ("DIA" if "_dia_" in fn.lower() else "DDA"),
                        "tech_rep": rep,
                        "manuscript_name": m_name or f"{donor} {adjuvant}".strip(),
                    }

    specs = (
        ("Combined_2296_2368_dia_db.psms.csv", "DIA"),
        ("Recombined_2296_2322_2368_incl_MetOx_db.psms.csv", "DDA"),
    )
    parts: list[pd.DataFrame] = []
    for filename, default_acq in specs:
        csv_path = root / filename
        if not csv_path.is_file():
            continue
        raw = pd.read_csv(csv_path, low_memory=False)
        if raw.empty:
            continue

        peps, mod_inline = _clean_peaks_peptide_series(raw["Peptide"])
        valid = peps.str.len() >= 5
        raw = raw.loc[valid].reset_index(drop=True)
        peps = peps.loc[valid].reset_index(drop=True)
        mod_inline = mod_inline.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        ptm_col = (
            raw["PTM"].astype("string").fillna("").str.strip()
            if "PTM" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        combined_mods = mod_inline.where(ptm_col.eq(""), ptm_col + " | " + mod_inline)
        mods = ptm_col.where(mod_inline.eq(""), combined_mods)
        prots = (
            raw["Accession"].astype("string").fillna("").str.strip()
            if "Accession" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        charge = (
            pd.to_numeric(raw["z"], errors="coerce").astype("Int64").astype("string").fillna("")
            if "z" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        rt_min = (
            pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
            if "RT" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        score = (
            raw["-10LgP"].astype("string").fillna("").str.strip()
            if "-10LgP" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        scan = (
            raw["Scan"].astype("string").fillna("").str.strip()
            if "Scan" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        src_files = raw["Source File"].astype("string").fillna("").str.strip()
        area = pd.to_numeric(raw["Area"], errors="coerce").astype("float64")
        val_status = pd.Series("observed", index=raw.index, dtype="string")
        val_status = val_status.where(area.notna(), "missing")
        val_status = val_status.where(~area.eq(0.0), "zero_reported")

        uniq_files = src_files.unique().tolist()
        meta_cache = {
            sf: _pxd051490_parse_run_metadata(str(sf), key_map, hla_by_donor) for sf in uniq_files
        }
        donors = src_files.map({sf: v[0] for sf, v in meta_cache.items()}).astype("string")
        cell_types = src_files.map({sf: v[1] for sf, v in meta_cache.items()}).astype("string")
        adjuvants = src_files.map({sf: v[2] for sf, v in meta_cache.items()}).astype("string")
        acq_modes = src_files.map(
            {sf: (v[3] or default_acq) for sf, v in meta_cache.items()}
        ).astype("string")
        tech_reps = src_files.map({sf: v[4] for sf, v in meta_cache.items()}).astype("string")
        alleles = src_files.map({sf: v[5] for sf, v in meta_cache.items()}).astype("string")
        sample_lbls = src_files.map({sf: v[6] for sf, v in meta_cache.items()}).astype("string")

        cond_id = (
            "pxd051490_"
            + donors.str.lower()
            + "_"
            + adjuvants.str.lower()
            + "_"
            + acq_modes.str.lower()
        ).astype("string")
        # Omit unsupported control links (e.g. D7 AV has no D7 PIC arm in PXD051490, #1202).
        present_conds = set(cond_id.unique().tolist())
        cand_ctrl = ("pxd051490_" + donors.str.lower() + "_pic_" + acq_modes.str.lower()).astype(
            "string"
        )
        ctrl_cond = np.where(adjuvants.eq("AV") & cand_ctrl.isin(present_conds), cand_ctrl, "")
        cg_id = "pxd051490_" + donors.str.lower() + "_" + acq_modes.str.lower()
        # Keep individual acquisition identity for unresolved runs instead of pooling into
        # a single fallback sample_id like pxd051490:KK07:unknown:DDA (#1202).
        run_stems = src_files.str.replace(r"\.raw$", "", case=False, regex=True)
        base_sample_id = "pxd051490:" + donors + ":" + adjuvants + ":" + acq_modes
        is_unresolved_run = adjuvants.eq("unknown") | donors.eq("unknown")
        sample_ids = base_sample_id.where(~is_unresolved_run, base_sample_id + ":" + run_stems)
        row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype("string")
        tag = default_acq.lower()

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:pxd051490:{tag}:" + row_idx,
                    "dataset_id": "pxd051490_slp_dia_dda",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD051490",
                    "source_record_id": f"{tag}:scan=" + scan + ":" + row_idx,
                    "source_file": filename,
                    "source_locator": "row="
                    + row_idx
                    + ";scan="
                    + scan
                    + ";-10LgP="
                    + score
                    + ";cell="
                    + cell_types,
                    "sample_id": sample_ids,
                    "sample_label": sample_lbls,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_cond,
                    "biological_replicate": donors,
                    "technical_replicate": tech_reps,
                    "run_id": src_files,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "source_tissue": "Blood",
                    "mhc_class": "I",
                    "mhc_allele_set": alleles,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "PEAKS_DIA_DDA_MS1_area",
                    "acquisition_mode": acq_modes,
                    "peptide": peps,
                    "peptide_modifications_raw": mods,
                    "parent_protein_raw": prots,
                    "precursor_charge": charge,
                    "quantity_kind": "area",
                    "quantitative_value": area,
                    "quantitative_raw": raw["Area"].astype("string").fillna(""),
                    "value_status": val_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(
                        val_status.isin(["observed", "zero_reported"]),
                        "admitted",
                        "retained_non_observed",
                    ),
                    "source_conflict_note": "",
                    "contrast_group_id": cg_id,
                    "perturbation_target": "TLR2_Amplivant_vs_TLR3_PolyIC",
                    "perturbation_mode": "other",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=raw.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=raw.index, dtype="boolean"),
                    "retention_time_min": rt_min,
                }
            )
        )

    if not parts:
        raise FileNotFoundError(f"No PXD051490 PEAKS PSM CSVs found in {root}")
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def _parse_chong_2018_column(col: str, member_tag: str) -> dict[str, str] | None:
    """Parse one Chong 2018 MaxQuant column header into canonical metadata."""
    if col == "Intensity" or col == "LFQ intensity":
        return None
    if col.startswith("LFQ intensity "):
        tok = col[len("LFQ intensity ") :].strip()
        low = tok.lower()
        arm = "ifng" if "ifng" in low else "ctrl"
        rep = tok.rsplit("_", 1)[-1] if "_" in tok else "1"
        return {
            "line": "UWB1.289",
            "mhc_class": "",
            "pool": "matched_bulk_proteomics",
            "qkind": "lfq_intensity",
            "cond_id": f"chong_2018_uwb1289_proteome_{arm}",
            "ctrl_id": "chong_2018_uwb1289_proteome_ctrl" if arm == "ifng" else "",
            "bio_rep": rep,
            "tech_rep": "1",
            "sample_label": f"UWB1.289 {'IFNg' if arm == 'ifng' else 'ctrl'} bulk proteome",
            "keep_missing": "1",
        }
    if not col.startswith("Intensity "):
        return None
    tok = col[len("Intensity ") :].strip()

    if tok.startswith("UWB1289_"):
        parts = tok.split("_")
        arm = "ifng" if len(parts) > 1 and parts[1].lower() == "ifng" else "ctrl"
        rep = parts[2] if len(parts) > 2 else "1"
        return {
            "line": "UWB1.289",
            "mhc_class": "I",
            "pool": "hla_class_i_elution",
            "qkind": "intensity",
            "cond_id": f"chong_2018_uwb1289_{arm}",
            "ctrl_id": "chong_2018_uwb1289_ctrl" if arm == "ifng" else "",
            "bio_rep": rep,
            "tech_rep": "1",
            "sample_label": f"UWB1.289 {'IFNg' if arm == 'ifng' else 'ctrl'}",
            "keep_missing": "1",
        }

    if tok.startswith("HLApII_") or tok.startswith("HLAIIp_"):
        mhc_class = "II"
        pool = "hla_class_ii_elution"
        rest = tok.split("_", 1)[1]
    elif tok.startswith("HLApI_") or tok.startswith("HLAIp_"):
        mhc_class = "I"
        pool = "hla_class_i_elution"
        rest = tok.split("_", 1)[1]
    else:
        return None

    parts = rest.split("_")
    raw_line = parts[0]
    if raw_line == "CM647":
        line = "CM467"
    elif raw_line == "CD165spike":
        line = "CD165"
    else:
        line = raw_line

    tech_rep = "1"
    if member_tag in {"sens_i", "sens_ii"} and len(parts) >= 3:
        dose = parts[1]
        bio_rep = parts[2]
        cond_id = f"chong_2018_{line.lower()}_sens_{dose}"
        ctrl_id = f"chong_2018_{line.lower()}_sens_1e8" if dose != "1e8" else ""
        sample_lbl = f"{line} ({dose} cells)"
    elif member_tag == "jy_interplate" and len(parts) >= 3:
        batch_date = parts[1]
        bio_rep = parts[2]
        tech_rep = parts[3] if len(parts) > 3 else "1"
        cond_id = f"chong_2018_jy_interplate_{batch_date}"
        ctrl_id = ""
        sample_lbl = f"JY interplate {batch_date}"
    else:
        bio_rep = parts[1] if len(parts) > 1 else "1"
        tech_rep = parts[2] if len(parts) > 2 else "1"
        suffix = "_spike" if raw_line == "CD165spike" else ""
        cond_id = f"chong_2018_{line.lower().replace('-', '_')}{suffix}"
        ctrl_id = ""
        sample_lbl = line

    return {
        "line": line,
        "mhc_class": mhc_class,
        "pool": pool,
        "qkind": "intensity",
        "cond_id": cond_id,
        "ctrl_id": ctrl_id,
        "bio_rep": bio_rep,
        "tech_rep": tech_rep,
        "sample_label": sample_lbl,
        "keep_missing": "0",
    }


def parse_chong_2018_ht_immunopeptidomics_zip(source_dir: str | Path) -> pd.DataFrame:
    """Parse Chong 2018 (PXD006939) Alloutputtables.zip log2 MaxQuant tables (#1155)."""
    import zipfile

    root = Path(source_dir)
    zpath = root / "Alloutputtables.zip"
    if not zpath.is_file():
        raise FileNotFoundError(f"Chong 2018 Alloutputtables.zip not found: {zpath}")

    reg = load_quantitative_ms_registry().get("chong_2018_ht_immunopeptidomics", {})
    pmid = int(reg.get("pmid", 29242379))
    study_label = str(
        reg.get("study_label")
        or "Chong 2018 — High-throughput HLA-I/II platform & UWB1.289 ±IFNg (PXD006939)"
    )

    member_tags = (
        ("All output tables/Peptide output table Experiment Plate Nr 1.txt", "plate1"),
        ("All output tables/Peptide output table Experiment Plate Nr 2.txt", "plate2"),
        ("All output tables/Peptide output table HLAIp Sensitivity Experiment.txt", "sens_i"),
        ("All output tables/Peptide output table HLAIIp Sensitivity Experiment.txt", "sens_ii"),
        ("All output tables/Peptide output table IFN\u03b3 Experiment.txt", "ifng_pep"),
        ("All output tables/Peptide output table JY Interplate Performance.txt", "jy_interplate"),
        ("All output tables/Proteingroups output table IFN\u03b3 Experiment.txt", "ifng_pg"),
    )

    parts: list[pd.DataFrame] = []
    with zipfile.ZipFile(zpath) as zf:
        available = set(zf.namelist())
        for member, tag in member_tags:
            if member not in available:
                continue
            with zf.open(member) as fh:
                df = pd.read_csv(fh, sep="\t", low_memory=False)
            if df.empty:
                continue

            is_pg = tag == "ifng_pg"
            if is_pg:
                prot_col = (
                    "Majority protein IDs"
                    if "Majority protein IDs" in df.columns
                    else "Protein IDs"
                )
                prots = df[prot_col].astype("string").fillna("").str.strip()
                genes = (
                    df["Gene names"].astype("string").fillna("").str.strip()
                    if "Gene names" in df.columns
                    else pd.Series("", index=df.index, dtype="string")
                )
                parent_prot = prots.where(genes.eq(""), prots + " (" + genes + ")")
                peps = pd.Series("", index=df.index, dtype="string")
                qvals = (
                    pd.to_numeric(df["Q-value"], errors="coerce").astype("float64")
                    if "Q-value" in df.columns
                    else pd.Series(np.nan, index=df.index, dtype="float64")
                )
            else:
                peps = (
                    df["Sequence"]
                    .astype("string")
                    .fillna("")
                    .str.strip()
                    .str.upper()
                    .str.replace(_NON_AA_RE, "", regex=True)
                )
                valid = peps.str.len() >= 5
                df = df.loc[valid].reset_index(drop=True)
                peps = peps.loc[valid].reset_index(drop=True)
                if df.empty:
                    continue
                prots = (
                    df["Leading razor protein"].astype("string").fillna("").str.strip()
                    if "Leading razor protein" in df.columns
                    else (
                        df["Proteins"].astype("string").fillna("").str.strip()
                        if "Proteins" in df.columns
                        else pd.Series("", index=df.index, dtype="string")
                    )
                )
                genes = (
                    df["Gene names"].astype("string").fillna("").str.strip()
                    if "Gene names" in df.columns
                    else pd.Series("", index=df.index, dtype="string")
                )
                parent_prot = prots.where(genes.eq(""), prots + " (" + genes + ")")
                qvals = pd.Series(np.nan, index=df.index, dtype="float64")

            row_nums = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
            for col in df.columns:
                meta = _parse_chong_2018_column(col, tag)
                if meta is None:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce").astype("float64")
                keep_missing = meta["keep_missing"] == "1"
                mask = pd.Series(True, index=df.index) if keep_missing else vals.notna()
                if not bool(mask.any()):
                    continue

                idx = df.index[mask]
                sub_vals = vals.loc[idx].reset_index(drop=True)
                sub_raw = df.loc[idx, col].astype("string").fillna("").reset_index(drop=True)
                sub_peps = peps.loc[idx].reset_index(drop=True)
                sub_prot = parent_prot.loc[idx].reset_index(drop=True)
                sub_rows = row_nums.loc[idx].reset_index(drop=True)
                sub_qvals = qvals.loc[idx].reset_index(drop=True)
                st = pd.Series("observed", index=sub_vals.index, dtype="string")
                st = st.where(sub_vals.notna(), "missing")
                st = st.where(~sub_vals.eq(0.0), "zero_reported")

                line = meta["line"]
                mhc_cls = meta["mhc_class"]
                alleles = (
                    _CHONG_2018_ALLELES_I.get(line, "")
                    if mhc_cls == "I"
                    else (_CHONG_2018_ALLELES_II.get(line, "") if mhc_cls == "II" else "")
                )
                cell_line = line if line in _CHONG_2018_CELL_LINES else ""
                tissue = _CHONG_2018_TISSUE.get(line, "")
                col_slug = re.sub(r"[^a-zA-Z0-9]+", "_", col).strip("_").lower()
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": f"qms:chong_2018:{tag}:{col_slug}:" + sub_rows,
                            "dataset_id": "chong_2018_ht_immunopeptidomics",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD006939",
                            "source_record_id": f"{tag}:{col_slug}:" + sub_rows,
                            "source_file": zpath.name,
                            "source_locator": f"member={member};col={col};row=" + sub_rows,
                            "sample_id": f"chong_2018:{tag}:{col_slug}",
                            "sample_label": meta["sample_label"],
                            "condition_id": meta["cond_id"],
                            "control_condition_id": meta["ctrl_id"],
                            "biological_replicate": meta["bio_rep"],
                            "technical_replicate": meta["tech_rep"],
                            "run_id": col,
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens" if mhc_cls else "",
                            "cell_line_name": cell_line,
                            "source_tissue": tissue,
                            "mhc_class": mhc_cls,
                            "mhc_allele_set": alleles,
                            "measured_pool": meta["pool"],
                            "quantification_method": (
                                "DDA_MaxQuant_log2_LFQ" if is_pg else "DDA_MaxQuant_log2_intensity"
                            ),
                            "processing_pathway": "bulk_proteome"
                            if is_pg
                            else "endogenous_whole_cell",
                            "mhc_construct": "none" if is_pg else "native_endogenous",
                            "extraction_method": "whole_cell_lysate" if is_pg else "whole_cell_ip",
                            "peptide": sub_peps,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": sub_prot,
                            "precursor_charge": "",
                            "quantity_kind": meta["qkind"],
                            "quantitative_value": sub_vals,
                            "quantitative_raw": sub_raw,
                            "value_status": st,
                            "measurement_unit": "arbitrary_intensity",
                            "quantity_scale": "log2",
                            "normalization_method": "MaxLFQ_log2" if is_pg else "log2",
                            "eligibility_status": np.where(
                                st.isin(["observed", "zero_reported"]),
                                "admitted",
                                "retained_non_observed",
                            ),
                            "source_conflict_note": "",
                            "quantification_level": "protein_group" if is_pg else "peptide",
                            "is_imputed": pd.Series(False, index=sub_vals.index, dtype="boolean"),
                            "is_match_between_runs": pd.Series(
                                pd.NA, index=sub_vals.index, dtype="boolean"
                            ),
                            "identification_qvalue": sub_qvals,
                        }
                    )
                )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_de_beijer_2022_hbv_hepatocytes_workbook(source_dir: str | Path) -> pd.DataFrame:
    """Parse de Beijer 2022 (PXD023143) hepatocyte HBV/HCC PEAKS workbook (#1155)."""
    import openpyxl

    root = Path(source_dir)
    wb_path = root / "Peptide_overview_and_donor_key.xlsx"
    if not wb_path.is_file():
        raise FileNotFoundError(
            f"de Beijer 2022 Peptide_overview_and_donor_key.xlsx not found: {wb_path}"
        )

    reg = load_quantitative_ms_registry().get("de_beijer_2022_hbv_hepatocytes", {})
    pmid = int(reg.get("pmid", 36185575))
    study_label = str(
        reg.get("study_label") or "de Beijer 2022 — Primary hepatocyte HBV & HCC HLA-I (PXD023143)"
    )

    wb = openpyxl.load_workbook(wb_path, read_only=True, data_only=True)
    try:
        donor_num_by_code: dict[str, str] = {}
        if "Donor key" in wb.sheetnames:
            for r_idx, row in enumerate(wb["Donor key"].iter_rows(values_only=True)):
                if r_idx == 0 or not row or len(row) < 2:
                    continue
                d_num, d_code = row[0], row[1]
                if d_num is not None and d_code is not None:
                    donor_num_by_code[str(d_code).strip()] = str(d_num).strip()

        sheet_name = "All DB search included pep"
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Expected sheet {sheet_name!r} in {wb_path}; found {wb.sheetnames}")

        ws = wb[sheet_name]
        header: list[str] = []
        cols_data: dict[str, list[Any]] = {
            "donor": [],
            "tissue": [],
            "peptide": [],
            "score": [],
            "charge": [],
            "rt": [],
            "area": [],
            "scan": [],
            "src_file": [],
            "accession": [],
            "organism": [],
            "ptm": [],
            "row_num": [],
        }
        i_donor, i_tissue, i_pep, i_score, i_charge = 0, 1, 3, 4, 9
        i_rt, i_area, i_scan, i_src, i_acc, i_org, i_ptm = 10, 11, 14, 16, 17, 18, 19
        for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
            if r_idx == 0:
                header = [str(c or "").strip() for c in row]
                col_idx = {name: i for i, name in enumerate(header)}
                i_donor = col_idx.get("Donor", 0)
                i_tissue = col_idx.get("Tissue", 1)
                i_pep = col_idx.get("Peptide", 3)
                i_score = col_idx.get("-10lgP", 4)
                i_charge = col_idx.get("Z", 9)
                i_rt = col_idx.get("RT", 10)
                i_area = col_idx.get("Area", 11)
                i_scan = col_idx.get("Scan", 14)
                i_src = col_idx.get("Source File", 16)
                i_acc = col_idx.get("Accession", 17)
                i_org = col_idx.get("Organism", 18)
                i_ptm = col_idx.get("PTM", 19)
                continue
            if not row:
                continue
            rlen = len(row)
            raw_pep = row[i_pep] if i_pep < rlen else None
            if raw_pep is None or not str(raw_pep).strip():
                continue

            cols_data["donor"].append(row[i_donor] if i_donor < rlen else None)
            cols_data["tissue"].append(row[i_tissue] if i_tissue < rlen else None)
            cols_data["peptide"].append(raw_pep)
            cols_data["score"].append(row[i_score] if i_score < rlen else None)
            cols_data["charge"].append(row[i_charge] if i_charge < rlen else None)
            cols_data["rt"].append(row[i_rt] if i_rt < rlen else None)
            cols_data["area"].append(row[i_area] if i_area < rlen else None)
            cols_data["scan"].append(row[i_scan] if i_scan < rlen else None)
            cols_data["src_file"].append(row[i_src] if i_src < rlen else None)
            cols_data["accession"].append(row[i_acc] if i_acc < rlen else None)
            cols_data["organism"].append(row[i_org] if i_org < rlen else None)
            cols_data["ptm"].append(row[i_ptm] if i_ptm < rlen else None)
            cols_data["row_num"].append(r_idx + 1)
    finally:
        wb.close()

    if not cols_data["peptide"]:
        return empty_quantitative_ms_frame()

    raw_df = pd.DataFrame(cols_data)
    peps, mod_inline = _clean_peaks_peptide_series(raw_df["peptide"])
    valid = peps.str.len() >= 5
    raw_df = raw_df.loc[valid].reset_index(drop=True)
    peps = peps.loc[valid].reset_index(drop=True)
    mod_inline = mod_inline.loc[valid].reset_index(drop=True)
    if raw_df.empty:
        return empty_quantitative_ms_frame()

    donors_raw = raw_df["donor"].astype("string").fillna("").str.strip()
    donor_base = donors_raw.str.split(" - ", n=1).str[0].str.strip()
    donor_num = donor_base.map(lambda c: donor_num_by_code.get(str(c), "")).astype("string")
    tissues_raw = raw_df["tissue"].astype("string").fillna("").str.strip()
    tissue_slug = tissues_raw.str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    donor_slug = donors_raw.str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    cond_id = ("de_beijer_2022_" + donor_slug + "_" + tissue_slug).astype("string")
    sample_lbl = np.where(
        donor_num.ne(""),
        "Donor " + donor_num + " (" + donors_raw + ") — " + tissues_raw,
        donors_raw + " — " + tissues_raw,
    )
    orgs_raw = raw_df["organism"].astype("string").fillna("Human").str.strip().str.upper()
    src_org = orgs_raw.map(lambda o: _DE_BEIJER_ORGANISM_MAP.get(str(o), "Homo sapiens")).astype(
        "string"
    )

    ptm_col = raw_df["ptm"].astype("string").fillna("").str.strip()
    combined_mods = mod_inline.where(ptm_col.eq(""), ptm_col + " | " + mod_inline)
    mods = ptm_col.where(mod_inline.eq(""), combined_mods)
    prots = raw_df["accession"].astype("string").fillna("").str.strip()
    charge = (
        pd.to_numeric(raw_df["charge"], errors="coerce").astype("Int64").astype("string").fillna("")
    )
    rt_min = pd.to_numeric(raw_df["rt"], errors="coerce").astype("float64")
    area = pd.to_numeric(raw_df["area"], errors="coerce").astype("float64")
    val_status = pd.Series("observed", index=raw_df.index, dtype="string")
    val_status = val_status.where(area.notna(), "missing")
    val_status = val_status.where(~area.eq(0.0), "zero_reported")
    score = raw_df["score"].astype("string").fillna("").str.strip()
    scan = raw_df["scan"].astype("string").fillna("").str.strip()
    run_id = raw_df["src_file"].astype("string").fillna("").str.strip()
    row_nums = raw_df["row_num"].astype("string")

    out = pd.DataFrame(
        {
            "measurement_id": "qms:de_beijer_2022:" + row_nums,
            "dataset_id": "de_beijer_2022_hbv_hepatocytes",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD023143",
            "source_record_id": "All_DB_search_included_pep:" + row_nums,
            "source_file": wb_path.name,
            "source_locator": "sheet=All DB search included pep;row="
            + row_nums
            + ";scan="
            + scan
            + ";-10lgP="
            + score,
            "sample_id": "de_beijer_2022:" + donor_slug + ":" + tissue_slug,
            "sample_label": sample_lbl,
            "condition_id": cond_id,
            "control_condition_id": "",
            "biological_replicate": donor_base,
            "technical_replicate": "",
            "run_id": run_id,
            "organism_name": "Homo sapiens",
            "source_organism": src_org,
            "mhc_species": "Homo sapiens",
            "source_tissue": "Liver",
            "mhc_class": "I",
            "mhc_allele_set": "",
            "measured_pool": "hla_class_i_elution",
            "quantification_method": "DDA_PEAKS_MS1_area",
            "peptide": peps,
            "peptide_modifications_raw": mods,
            "parent_protein_raw": prots,
            "precursor_charge": charge,
            "quantity_kind": "area",
            "quantitative_value": area,
            "quantitative_raw": raw_df["area"].astype("string").fillna(""),
            "value_status": val_status,
            "measurement_unit": "peak_area",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": np.where(
                val_status.isin(["observed", "zero_reported"]),
                "admitted",
                "retained_non_observed",
            ),
            "source_conflict_note": "",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=raw_df.index, dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=raw_df.index, dtype="boolean"),
            "retention_time_min": rt_min,
        }
    )
    return _finalize_quantitative_frame(out)


# ── Wave 2B MassIVE Mono-Allelic Spectrum Mill Parsers (#1155) ──────────────

_SPECTRUM_MILL_USECOLS: frozenset[str] = frozenset(
    {
        "filename",
        "parent_charge",
        "deltaForwardReverseScore",
        "totalIntensity",
        "sequence",
        "modifications",
        "retentionTimeMin",
        "species",
        "accession_number",
        "geneSymbol",
    }
)

_SPECTRUM_MILL_LAB_CONTAMINANT_SPECIES: frozenset[str] = frozenset(
    {
        "STRSG",
        "BIOGNOSYS-IRT",
        "STRAV",
        "STRVL",
        "BOVIN",
        "RABIT",
        "PIG",
        "SHEEP",
        "CHICK",
        "ECOLI",
        "YEAST",
        "TRYPSIN",
    }
)

_SARKIZOVA_ALLELE_RE = re.compile(r"^([ABCG])(\d{2})(\d{2})_")
_STRAZAR_ALLELE_RE = re.compile(
    r"^(DPB|DQB|DRB)(\d?)(\d{2})(\d{2})_(DPA|DQA|DRA)(\d{2})(\d{2})_(.*)$"
)


def _download_verified_ftps_asset(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    conn_cache: dict[str, Any] | None = None,
) -> Path:
    """Download one SHA-256-verified asset over explicit TLS FTP (e.g. MassIVE FTPS)."""
    import ftplib
    from urllib.parse import urlparse

    if not force and dest.is_file():
        if expected_sha256:
            actual = _sha256_file(dest)
            if actual.lower() == expected_sha256.lower():
                return dest
        elif expected_size is not None and dest.stat().st_size == expected_size:
            return dest

    parsed = urlparse(url)
    host = parsed.hostname or ""
    remote_path = parsed.path
    if not host or not remote_path:
        raise ValueError(f"Invalid FTPS URL: {url!r}")

    def _get_conn() -> ftplib.FTP_TLS:
        if conn_cache is not None and host in conn_cache:
            return conn_cache[host]
        ftp = ftplib.FTP_TLS(host, timeout=60)
        ftp.login()
        ftp.prot_p()
        if conn_cache is not None:
            conn_cache[host] = ftp
        return ftp

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for _ in range(4):
        try:
            ftp = _get_conn()
            with tmp_path.open("wb") as fh:
                ftp.retrbinary(f"RETR {remote_path}", fh.write)
            last_exc = None
            break
        except Exception as exc:
            import contextlib

            last_exc = exc
            if conn_cache is not None and host in conn_cache:
                with contextlib.suppress(Exception):
                    conn_cache[host].close()
                conn_cache.pop(host, None)
    if last_exc is not None:
        tmp_path.unlink(missing_ok=True)
        raise last_exc

    actual_sha = _sha256_file(tmp_path)
    if (
        expected_sha256
        and actual_sha.lower() != expected_sha256.lower()
        and not allow_unverified_checksum
    ):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha}"
        )
    if (
        expected_size is not None
        and tmp_path.stat().st_size != expected_size
        and not allow_unverified_checksum
    ):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Size mismatch for {url}: expected {expected_size}, got {tmp_path.stat().st_size}"
        )
    tmp_path.replace(dest)
    return dest


def _is_pure_lab_contaminant_species(sp_val: str) -> bool:
    """Return True only when every pipe-delimited species token is a lab/bead/iRT contaminant."""
    text = sp_val.strip().upper()
    if not text:
        return False
    tokens = [t.strip() for t in text.split("|") if t.strip()]
    if not tokens:
        return False
    return all(t in _SPECTRUM_MILL_LAB_CONTAMINANT_SPECIES for t in tokens)


def _parse_spectrum_mill_ssv_file(ssv_path: Path) -> pd.DataFrame:
    """Aggregate one Spectrum Mill PSM ``.ssv`` export to run-level peptide MS1 peak areas.

    Filters out ``deltaForwardReverseScore <= 0`` (per Spectrum Mill README) and pure
    laboratory/IP-bead/iRT contaminant species. Deduplicates repeated MS2 scans of the same
    ``(run_id, peptide, raw_sequence, parent_charge)`` by taking ``max(totalIntensity)``
    before summing across charge states / peptidoforms per ``(run_id, peptide)``.
    """
    raw = pd.read_csv(
        ssv_path,
        sep=";",
        usecols=lambda c: c in _SPECTRUM_MILL_USECOLS,
        low_memory=False,
    )
    if raw.empty or "sequence" not in raw.columns or "totalIntensity" not in raw.columns:
        return pd.DataFrame()

    if "deltaForwardReverseScore" in raw.columns:
        dfr = pd.to_numeric(raw["deltaForwardReverseScore"], errors="coerce")
        raw = raw.loc[dfr > 0.0].copy()
        if raw.empty:
            return pd.DataFrame()

    if "species" in raw.columns:
        sp_s = raw["species"].astype("string").fillna("")
        uniq_sp = sp_s.unique().tolist()
        contam_map = {str(v): _is_pure_lab_contaminant_species(str(v)) for v in uniq_sp}
        is_contam = sp_s.map(contam_map).fillna(False).astype(bool)
        raw = raw.loc[~is_contam].copy()
        if raw.empty:
            return pd.DataFrame()

    raw_seq = raw["sequence"].astype("string").fillna("").str.strip()
    pep = raw_seq.str.upper().str.replace(_NON_AA_RE, "", regex=True)
    area = pd.to_numeric(raw["totalIntensity"], errors="coerce").astype("float64")
    valid = pep.str.len().ge(5) & area.notna() & area.ge(0.0)
    raw = raw.loc[valid].reset_index(drop=True)
    raw_seq = raw_seq.loc[valid].reset_index(drop=True)
    pep = pep.loc[valid].reset_index(drop=True)
    area = area.loc[valid].reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame()

    fname = (
        raw["filename"].astype("string").fillna("").str.strip()
        if "filename" in raw.columns
        else pd.Series(ssv_path.stem, index=raw.index, dtype="string")
    )
    run_id = fname.str.rsplit(".", n=3).str[0].astype("string")
    charge = (
        pd.to_numeric(raw["parent_charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "parent_charge" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    rt_min = (
        pd.to_numeric(raw["retentionTimeMin"], errors="coerce").astype("float64")
        if "retentionTimeMin" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    mod_col = (
        raw["modifications"].astype("string").fillna("").str.strip()
        if "modifications" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    has_lower = raw_seq.ne(pep)
    mod_with_seq = raw_seq.where(mod_col.eq(""), mod_col + " | " + raw_seq)
    mods = mod_col.where(~has_lower, mod_with_seq)
    acc = (
        raw["accession_number"].astype("string").fillna("").str.strip()
        if "accession_number" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    gene = (
        raw["geneSymbol"].astype("string").fillna("").str.strip()
        if "geneSymbol" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    parent = acc.where(gene.eq(""), acc + " (" + gene + ")")

    work = pd.DataFrame(
        {
            "run_id": run_id,
            "peptide": pep,
            "raw_seq": raw_seq,
            "charge": charge,
            "area": area,
            "rt_min": rt_min,
            "mods": mods,
            "parent": parent,
        }
    )
    # Step 1: deduplicate repeated MS2 scans of the same precursor (run, pep, raw_seq, charge).
    prec = work.groupby(["run_id", "peptide", "raw_seq", "charge"], sort=False, as_index=False).agg(
        prec_area=("area", "max"),
        n_psms=("area", "size"),
        rt_med=("rt_min", "median"),
        mods=("mods", "first"),
        parent=("parent", "first"),
    )
    # Step 2: sum precursor MS1 areas across charge states / peptidoforms per (run, peptide).
    agg = prec.groupby(["run_id", "peptide"], sort=False, as_index=False).agg(
        area=("prec_area", "sum"),
        n_supporting_psms=("n_psms", "sum"),
        retention_time_min=("rt_med", "median"),
        peptide_modifications_raw=("mods", "first"),
        parent_protein_raw=("parent", "first"),
        precursor_charge=("charge", "first"),
    )
    return agg


def parse_sarkizova_2020_monoallelic_ssv(source_dir: str | Path) -> pd.DataFrame:
    """Parse Sarkizova 2020 (MSV000084172) mono-allelic HLA-I/G Spectrum Mill .ssv exports (#1155)."""
    root = Path(source_dir)
    ssv_files = sorted(root.rglob("*.ssv"))
    if not ssv_files:
        raise FileNotFoundError(f"No Sarkizova 2020 Spectrum Mill .ssv files found under {root}")

    reg = load_quantitative_ms_registry().get("sarkizova_2020_monoallelic_hla1", {})
    pmid = int(reg.get("pmid", 31844290))
    study_label = str(
        reg.get("study_label")
        or "Sarkizova 2020 — 79 mono-allelic HLA-I/G B721.221 MS1 areas (MSV000084172)"
    )

    parts: list[pd.DataFrame] = []
    for ssv_path in ssv_files:
        rel = ssv_path.relative_to(root).as_posix()
        fn = ssv_path.name
        is_blank = rel.startswith("Blanks_") or fn.lower().startswith("blank")
        alkylation = "noIAA" if "noiaa" in rel.lower() else "IAA"

        if is_blank:
            allele_str = ""
            mhc_class = "I"
            mhc_construct = "none"
            elig = "background_control"
            stem_slug = re.sub(r"[^a-z0-9]+", "_", fn.split(".")[0].lower()).strip("_")
            cond_id = f"sarkizova_2020_blank_{alkylation.lower()}_{stem_slug}"
            sample_lbl = f"721.221 {fn.split('.')[0]} ({alkylation})"
        else:
            m = _SARKIZOVA_ALLELE_RE.match(fn)
            if not m:
                continue
            loc, f1, f2 = m.groups()
            allele_str = f"HLA-{loc}*{f1}:{f2}"
            mhc_class = "non-classical" if loc == "G" else "I"
            mhc_construct = "mhc_transfectant"
            elig = "admitted"
            cond_id = f"721_221_hla_{loc.lower()}_{f1}_{f2}"
            sample_lbl = f"721.221-{allele_str}"

        agg = _parse_spectrum_mill_ssv_file(ssv_path)
        if agg.empty:
            continue

        row_idx = pd.Series(np.arange(1, len(agg) + 1), index=agg.index).astype("string")
        area = agg["area"].astype("float64")
        val_status = pd.Series("observed", index=agg.index, dtype="string")
        val_status = val_status.where(area.notna(), "missing")
        val_status = val_status.where(~area.eq(0.0), "zero_reported")
        file_slug = re.sub(r"[^a-z0-9]+", "_", fn.split(".")[0].lower()).strip("_")

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:sarkizova_2020:{file_slug}:" + row_idx,
                    "dataset_id": "sarkizova_2020_monoallelic_hla1",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "MSV000084172",
                    "source_record_id": f"{rel}:" + row_idx,
                    "source_file": rel,
                    "source_locator": f"file={rel};alkylation={alkylation};run=" + agg["run_id"],
                    "sample_id": f"sarkizova_2020:{cond_id}:" + agg["run_id"],
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": "",
                    "technical_replicate": "",
                    "run_id": agg["run_id"],
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "721.221",
                    "source_tissue": "EBV-LCL",
                    "mhc_class": mhc_class,
                    "mhc_allele_set": allele_str,
                    "mhc_construct": mhc_construct,
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_SpectrumMill_MS1_area",
                    "peptide": agg["peptide"],
                    "peptide_modifications_raw": agg["peptide_modifications_raw"],
                    "parent_protein_raw": agg["parent_protein_raw"],
                    "precursor_charge": agg["precursor_charge"],
                    "quantity_kind": "area",
                    "quantitative_value": area,
                    "quantitative_raw": area.astype("string").fillna(""),
                    "value_status": val_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": elig,
                    "source_conflict_note": "",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=agg.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=agg.index, dtype="boolean"),
                    "n_supporting_psms": agg["n_supporting_psms"].astype("Int64"),
                    "retention_time_min": agg["retention_time_min"].astype("float64"),
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_strazar_2023_monoallelic_ssv(source_dir: str | Path) -> pd.DataFrame:
    """Parse Stražar 2023 (MSV000089225) mono-allelic HLA-II Spectrum Mill .ssv exports (#1155)."""
    root = Path(source_dir)
    ssv_files = sorted(root.rglob("*.ssv"))
    if not ssv_files:
        raise FileNotFoundError(f"No Stražar 2023 Spectrum Mill .ssv files found under {root}")

    reg = load_quantitative_ms_registry().get("strazar_2023_monoallelic_hla2", {})
    pmid = int(reg.get("pmid", 37301199))
    study_label = str(
        reg.get("study_label")
        or "Stražar 2023 — 42 mono-allelic HLA-II Expi293F MS1 areas (MSV000089225)"
    )

    parts: list[pd.DataFrame] = []
    for ssv_path in ssv_files:
        rel = ssv_path.relative_to(root).as_posix()
        fn = ssv_path.name
        stem = fn.split(".")[0]
        low = fn.lower()
        is_ctrl = "noalphacontrol" in low or "dqako" in low or "blank" in low or "control" in low

        contrast_group = ""
        ctrl_cond = ""
        ptarget = ""
        pmode = "none"
        icompound = ""

        if is_ctrl:
            allele_str = ""
            mhc_construct = "none"
            elig = "background_control"
            stem_slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
            cond_id = f"strazar_2023_ctrl_{stem_slug}"
            sample_lbl = f"Expi293F {stem}"
            capture_note = stem
        else:
            m = _STRAZAR_ALLELE_RE.match(stem)
            if not m:
                continue
            bl, bg, bf1, bf2, al, af1, af2, rest = m.groups()
            b_gene = f"{bl}1" if bl in ("DPB", "DQB") else (f"DRB{bg}" if bg else "DRB1")
            a_gene = "DRA" if al == "DRA" else f"{al}1"
            if al == "DRA":
                allele_str = f"HLA-DRA*{af1}:{af2}/{b_gene}*{bf1}:{bf2}"
                base_label = f"StrepII-HLA-{b_gene}*{bf1}:{bf2}"
                base_cond = f"strepii_hla_{b_gene.lower()}_{bf1}_{bf2}"
            else:
                allele_str = f"HLA-{a_gene}*{af1}:{af2}/{b_gene}*{bf1}:{bf2}"
                base_label = f"StrepII-{allele_str}"
                base_cond = f"strepii_hla_{a_gene.lower()}_{af1}_{af2}_{b_gene.lower()}_{bf1}_{bf2}"

            mhc_construct = "mhc_transfectant"
            elig = "admitted"
            rest_low = rest.lower()
            capture_note = rest
            if "pbsstarvation" in rest_low:
                cond_id = f"{base_cond}_pbs_starvation"
                sample_lbl = f"{base_label} (PBS starvation)"
                contrast_group = f"strazar_2023_{base_cond}_autophagy"
                ctrl_cond = f"{base_cond}_1hr"
                ptarget = "PBS_starvation"
                pmode = "other"
                icompound = ""
            elif "torintreated" in rest_low:
                suffix = "torin_2xdna" if "2xdna" in rest_low else "torin"
                cond_id = f"{base_cond}_{suffix}"
                sample_lbl = f"{base_label} ({rest})"
                contrast_group = f"strazar_2023_{base_cond}_autophagy"
                ctrl_cond = f"{base_cond}_1hr"
                # Separate reported compound ('Torin' from MSV000089225 TorinTreated label)
                # from any unasserted target claim; PMC10519123 does not specify Torin1 vs
                # Torin2 or a concentration/unit (#1220).
                ptarget = ""
                pmode = "inhibitor"
                icompound = "Torin"
            else:
                rest_slug = re.sub(r"[^a-z0-9]+", "_", rest_low).strip("_")
                cond_id = f"{base_cond}_{rest_slug}" if rest_slug else base_cond
                # Preserve exact StrepII baseline sample_label for 1:1 samples.parquet linkage.
                sample_lbl = base_label
                if base_cond == "strepii_hla_drb1_11_01" and rest_slug == "1hr":
                    contrast_group = f"strazar_2023_{base_cond}_autophagy"

        agg = _parse_spectrum_mill_ssv_file(ssv_path)
        if agg.empty:
            continue

        row_idx = pd.Series(np.arange(1, len(agg) + 1), index=agg.index).astype("string")
        area = agg["area"].astype("float64")
        val_status = pd.Series("observed", index=agg.index, dtype="string")
        val_status = val_status.where(area.notna(), "missing")
        val_status = val_status.where(~area.eq(0.0), "zero_reported")
        file_slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:strazar_2023:{file_slug}:" + row_idx,
                    "dataset_id": "strazar_2023_monoallelic_hla2",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "MSV000089225",
                    "source_record_id": f"{rel}:" + row_idx,
                    "source_file": rel,
                    "source_locator": f"file={rel};capture={capture_note};run=" + agg["run_id"],
                    "sample_id": f"strazar_2023:{cond_id}:" + agg["run_id"],
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": ctrl_cond,
                    "biological_replicate": "",
                    "technical_replicate": "",
                    "run_id": agg["run_id"],
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "Expi293F",
                    "source_tissue": "Embryonic Kidney",
                    "mhc_class": "II",
                    "mhc_allele_set": allele_str,
                    "mhc_construct": mhc_construct,
                    "measured_pool": "hla_class_ii_elution",
                    "quantification_method": "DDA_SpectrumMill_MS1_area",
                    "peptide": agg["peptide"],
                    "peptide_modifications_raw": agg["peptide_modifications_raw"],
                    "parent_protein_raw": agg["parent_protein_raw"],
                    "precursor_charge": agg["precursor_charge"],
                    "quantity_kind": "area",
                    "quantitative_value": area,
                    "quantitative_raw": area.astype("string").fillna(""),
                    "value_status": val_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": elig,
                    "source_conflict_note": "",
                    "contrast_group_id": contrast_group,
                    "perturbation_target": ptarget,
                    "perturbation_mode": pmode,
                    "inhibitor_compound": icompound,
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=agg.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=agg.index, dtype="boolean"),
                    "n_supporting_psms": agg["n_supporting_psms"].astype("Int64"),
                    "retention_time_min": agg["retention_time_min"].astype("float64"),
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


# Verified primary-source HLA-I genotypes from Bassani-Sternberg et al. 2016
# (Nat Commun 2016, PMID 27869121 / PMC5121339) Supplementary Table 2.
# Mel-5 was typed at 2-digit resolution by HLAminer; Mel-8, Mel-12, Mel-15, and
# Mel-16 were typed at 4-digit resolution by NGS. All other 20 patients and all
# HLA-II pulldowns had no reported allele typing and remain empty.
BASSANI_STERNBERG_2016_PATIENT_HLA_I: dict[str, str] = {
    "Mel-5": "HLA-A*01;HLA-A*25;HLA-B*08;HLA-B*18",
    "Mel-8": "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
    "Mel-12": "HLA-A*01:01;HLA-B*08:01;HLA-C*07:01",
    "Mel-15": "HLA-A*03:01;HLA-A*68:01;HLA-B*27:05;HLA-B*35:03;HLA-C*02:02;HLA-C*04:01",
    "Mel-16": "HLA-A*01:01;HLA-A*24:02;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
}


def parse_bassani_sternberg_2016_melanoma_workbook(source_dir: str | Path) -> pd.DataFrame:
    """Parse Bassani-Sternberg 2016 melanoma HLA-I/II intensities (PMID 27869121; #1169, #1155).

    Reads Nature Communications 2016 Supplementary Data 2 (``ncomms13404-s3.xlsx``)
    across all 25 melanoma HLA-I columns and 21 sequential HLA-II columns,
    preserving per-patient sample labels, verbatim MaxQuant modifications, PEP
    (``identification_pep``), verified Supplementary Table 2 genotypes, and
    1-based Excel row locators without emitting missing cells as zeros.
    """
    src = Path(source_dir)
    wb_path = src if src.is_file() else src / "ncomms13404-s3.xlsx"
    if not wb_path.is_file():
        raise FileNotFoundError(
            f"Bassani-Sternberg 2016 Supplementary Data 2 workbook not found: {wb_path}"
        )

    reg = load_quantitative_ms_registry().get("bassani_sternberg_2016_melanoma", {})
    pmid = int(reg.get("pmid") or 27869121)
    study_label = str(
        reg.get("study_label")
        or "Bassani-Sternberg 2016 — 25 melanoma biopsies HLA-I & HLA-II log2 intensities (PXD004894)"
    )

    df = pd.read_excel(wb_path, skiprows=1)
    if df.empty or "Sequence" not in df.columns:
        return empty_quantitative_ms_frame()

    int_cols = [
        c
        for c in df.columns
        if isinstance(c, str)
        and c.startswith("Intensity ")
        and (c.endswith("_HLA-I (arbitrary units)") or c.endswith("_HLA-II (arbitrary units)"))
    ]
    if not int_cols:
        raise ValueError(f"No patient HLA-I/HLA-II intensity columns found in {wb_path}")

    seqs = df["Sequence"].astype("string").fillna("").str.strip().str.upper()
    valid_seq = seqs.ne("")
    mods_raw = (
        df["Modifications"].astype("string").fillna("").str.strip()
        if "Modifications" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    mods_clean = mods_raw.mask(mods_raw.str.lower().isin({"unmodified", "none"}), "")
    genes = (
        df["Gene Names"].astype("string").fillna("").str.strip()
        if "Gene Names" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    prots = (
        df["Proteins"].astype("string").fillna("").str.strip()
        if "Proteins" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    parent_prot = genes.where(genes.ne(""), prots)
    peps_prob = (
        pd.to_numeric(df["Posterior error probability, PEP"], errors="coerce")
        if "Posterior error probability, PEP" in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    excel_rows = pd.Series(np.arange(3, len(df) + 3, dtype=np.int64), index=df.index)

    parts: list[pd.DataFrame] = []
    for col in int_cols:
        core = col[len("Intensity ") : col.index(" (arbitrary units)")]
        patient, cls_tok = core.split("_HLA-", 1)
        mhc_class = cls_tok.strip()
        pool = "hla_class_i_elution" if mhc_class == "I" else "hla_class_ii_elution"
        ip_ab = "W6/32" if mhc_class == "I" else "HB-145"
        allele_str = (
            BASSANI_STERNBERG_2016_PATIENT_HLA_I.get(patient, "") if mhc_class == "I" else ""
        )
        pat_slug = patient.lower().replace("-", "")
        cls_slug = "hla_i" if mhc_class == "I" else "hla_ii"
        cond_id = f"bassani_sternberg_2016_{pat_slug}_{cls_slug}"
        sample_lbl = f"{patient} HLA-{mhc_class}"

        vals = pd.to_numeric(df[col], errors="coerce")
        keep = valid_seq & vals.notna() & vals.gt(0.0)
        if not keep.any():
            continue

        k_idx = np.flatnonzero(keep.to_numpy(dtype=bool))
        k_vals = vals.iloc[k_idx].to_numpy(dtype=np.float64)
        k_rows = excel_rows.iloc[k_idx].astype("string").to_numpy(dtype=object)
        k_peps = seqs.iloc[k_idx].to_numpy(dtype=object)
        k_mods = mods_clean.iloc[k_idx].to_numpy(dtype=object)
        k_parent = parent_prot.iloc[k_idx].to_numpy(dtype=object)
        k_pep_prob = peps_prob.iloc[k_idx].to_numpy(dtype=np.float64)
        n_k = len(k_idx)

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": [
                        f"qms:bs2016:{pat_slug}_{cls_slug}:row{r}" for r in k_rows.tolist()
                    ],
                    "dataset_id": "bassani_sternberg_2016_melanoma",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD004894",
                    "source_record_id": [
                        f"ncomms13404-s3.xlsx:{col}:row{r}" for r in k_rows.tolist()
                    ],
                    "source_file": wb_path.name,
                    "source_locator": [
                        f"sheet=Supplementary data 2;col={col};row={r}" for r in k_rows.tolist()
                    ],
                    "sample_id": f"bs2016:{pat_slug}_{cls_slug}",
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": patient,
                    "technical_replicate": "",
                    "run_id": f"{patient}_HLA-{mhc_class}",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "",
                    "source_tissue": "Skin",
                    "mhc_class": mhc_class,
                    "mhc_allele_set": allele_str,
                    "mhc_construct": "native_endogenous",
                    "ip_antibody": ip_ab,
                    "measured_pool": pool,
                    "quantification_method": "DDA_MaxQuant_log2_intensity",
                    "peptide": k_peps,
                    "peptide_modifications_raw": k_mods,
                    "parent_protein_raw": k_parent,
                    "precursor_charge": pd.Series([pd.NA] * n_k, dtype="Int64"),
                    "quantity_kind": "intensity",
                    "quantitative_value": k_vals,
                    "quantitative_raw": [f"{v:.6g}" for v in k_vals.tolist()],
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "log2",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "contrast_group_id": "",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "quantification_level": "peptidoform",
                    "is_imputed": pd.Series([False] * n_k, dtype="boolean"),
                    "is_match_between_runs": pd.Series([pd.NA] * n_k, dtype="boolean"),
                    "identification_pep": k_pep_prob,
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


# Verified 4-digit donor HLA-A/B (and HLA-C where typed) from Pearson 2016 Table S1
# (JCI88590.sdt1-6.xlsx) and Bassani-Sternberg 2017 Table S1A / S1 PDF p. 10 (#1170).
# Ten donors without HLA-C typing explicitly retain HLA-A/B-only sets.
PEARSON_2016_DONOR_HLA_I: dict[str, str] = {
    "pat_AC2": "HLA-A*03:01;HLA-A*32:01;HLA-B*27:05;HLA-B*45:01",
    "pat_C": "HLA-A*02:01;HLA-A*03:01;HLA-B*07:02;HLA-C*07:02",
    "pat_CELG": "HLA-A*02:01;HLA-A*24:02;HLA-B*15:01;HLA-B*73:01;HLA-C*03:03;HLA-C*15:05",
    "pat_CP2": "HLA-A*11:01;HLA-B*14:02;HLA-B*44:02",
    "pat_FL": "HLA-A*03:01;HLA-A*11:01;HLA-B*44:03;HLA-B*50:01",
    "pat_J": "HLA-A*02:01;HLA-A*03:01;HLA-B*07:02;HLA-C*07:02",
    "pat_JPB3": "HLA-A*02:01;HLA-A*11:01;HLA-B*27:05;HLA-B*56:01",
    "pat_JT2": "HLA-A*11:01;HLA-B*18:03;HLA-B*35:01",
    "pat_M": "HLA-A*03:01;HLA-A*29:02;HLA-B*08:01;HLA-B*44:03;HLA-C*07:01;HLA-C*16:01",
    "pat_MA": "HLA-A*02:01;HLA-A*29:02;HLA-B*44:03;HLA-B*57:01;HLA-C*07:01;HLA-C*16:01",
    "pat_ML": "HLA-A*02:01;HLA-A*11:01;HLA-B*40:01;HLA-B*44:03",
    "pat_NS2": "HLA-A*02:01;HLA-B*13:02;HLA-B*41:01",
    "pat_NT": "HLA-A*01:01;HLA-A*32:01;HLA-B*08:01",
    "pat_PF1": "HLA-A*01:01;HLA-A*02:01;HLA-B*07:02;HLA-B*44:03;HLA-C*07:02;HLA-C*16:01",
    "pat_R": "HLA-A*03:01;HLA-A*29:02;HLA-B*08:01;HLA-B*44:03;HLA-C*07:01;HLA-C*16:01",
    "pat_RT": "HLA-A*01:01;HLA-A*02:01;HLA-B*18:01;HLA-B*39:24;HLA-C*05:01;HLA-C*07:01",
    "pat_SR": "HLA-A*02:01;HLA-A*23:01;HLA-B*18:01;HLA-B*44:03",
    "pat_ST": "HLA-A*03:01;HLA-A*24:02;HLA-B*07:02;HLA-B*27:05",
}

# Verified sample metadata for Bassani-Sternberg 2017 S1 Dataset (PMID 28832583, PXD005231).
BASSANI_STERNBERG_2017_S1_SAMPLE_META: dict[str, tuple[str, str, str, str, str]] = {
    "Apher1": (
        "Apher1 (healthy donor leukapheresis)",
        "apher1_healthy_donor_leukapheresis",
        "",
        "Blood",
        "HLA-A*03:01;HLA-A*29:02;HLA-B*44:02;HLA-B*44:03;HLA-C*12:03;HLA-C*16:01",
    ),
    "Apher6": (
        "Apher6 (healthy donor leukapheresis)",
        "apher6_healthy_donor_leukapheresis",
        "",
        "Blood",
        "HLA-A*02:01;HLA-A*03:01;HLA-B*07:02;HLA-C*07:02",
    ),
    "CD165": (
        "CD165 (EBV-LCL)",
        "cd165_ebv_lcl",
        "CD165",
        "Blood",
        "HLA-A*02:05;HLA-A*24:02;HLA-B*15:01;HLA-B*50:01;HLA-C*03:03;HLA-C*06:02",
    ),
    "CM467": (
        "CM467 (EBV-LCL)",
        "cm467_ebv_lcl",
        "CM467",
        "Blood",
        "HLA-A*01:01;HLA-A*24:02;HLA-B*13:02;HLA-B*39:06;HLA-C*06:02;HLA-C*12:03",
    ),
    "GD149": (
        "GD149 (EBV-LCL)",
        "gd149_ebv_lcl",
        "GD149",
        "Blood",
        "HLA-A*01:01;HLA-A*24:02;HLA-B*38:01;HLA-B*44:03;HLA-C*06:02;HLA-C*12:03",
    ),
    "MD155": (
        "MD155 (EBV-LCL)",
        "md155_ebv_lcl",
        "MD155",
        "Blood",
        "HLA-A*02:01;HLA-A*24:02;HLA-B*15:01;HLA-B*18:01;HLA-C*03:03;HLA-C*07:01",
    ),
    "PD42": (
        "PD42 (EBV-LCL)",
        "pd42_ebv_lcl",
        "PD42",
        "Blood",
        "HLA-A*02:06;HLA-A*24:02;HLA-B*07:02;HLA-B*55:01;HLA-C*01:02;HLA-C*07:02",
    ),
    "RA957": (
        "RA957 (EBV-LCL)",
        "ra957_ebv_lcl",
        "RA957",
        "Blood",
        "HLA-A*02:20;HLA-A*68:01;HLA-B*35:03;HLA-B*39:01;HLA-C*04:01;HLA-C*07:02",
    ),
    "TIL1": (
        "TIL1 (melanoma TIL, expanded)",
        "til1_melanoma_til_expanded",
        "",
        "Skin",
        "HLA-A*02:01;HLA-B*18:01;HLA-B*38:01;HLA-C*05:01",
    ),
    "TIL3": (
        "TIL3 (melanoma TIL, expanded)",
        "til3_melanoma_til_expanded",
        "",
        "Skin",
        "HLA-A*01:01;HLA-A*23:01;HLA-B*07:02;HLA-B*15:01;HLA-C*12:03;HLA-C*14:02",
    ),
}

MOMMEN_2014_FRAGMENTATION_SHEETS: tuple[str, ...] = (
    "CID-FT",
    "HCD",
    "ETD-FT",
    "Sequential CIDHCD",
    "EThcD",
    "SCX sequential CIDHCD",
    "SCX EThcD",
)

_MOMMEN_2014_SHEET_FRAGMENTATION: dict[str, str] = {
    "CID-FT": "CID",
    "HCD": "HCD",
    "ETD-FT": "ETD",
    "Sequential CIDHCD": "CID;HCD",
    "EThcD": "EThcD",
    "SCX sequential CIDHCD": "CID;HCD",
    "SCX EThcD": "EThcD",
}

MOMMEN_2014_GR_HLA_2DIGIT = "HLA-A*01;HLA-A*03;HLA-B*07;HLA-B*27;HLA-C*02;HLA-C*07"


def _read_bs2017_table(
    source_dir: str | Path, *, zip_name: str, member_name: str
) -> tuple[pd.DataFrame, str]:
    import zipfile

    src = Path(source_dir)
    if src.is_file():
        if src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src) as zf, zf.open(member_name) as fh:
                return pd.read_csv(fh, sep="\t", low_memory=False), src.name
        return pd.read_csv(src, sep="\t", low_memory=False), src.name
    zip_path = src / zip_name
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf, zf.open(member_name) as fh:
            return pd.read_csv(fh, sep="\t", low_memory=False), zip_path.name
    direct = src / Path(member_name).name
    if direct.is_file():
        return pd.read_csv(direct, sep="\t", low_memory=False), direct.name
    raise FileNotFoundError(f"Bassani-Sternberg 2017 archive not found: {zip_path} (or {direct})")


def parse_pearson_2016_bs2017_s2_zip(source_dir: str | Path) -> pd.DataFrame:
    """Parse Pearson 2016 18-donor B-LCL MaxQuant reanalysis (Bassani-Sternberg 2017 S2; #1170).

    Reads ``Dataset2/Dataset2.txt`` from ``pcbi.1005725.s003.zip`` (linear raw intensities;
    zero cells are non-detections and omitted). Preserves original PMID 27841757 and PRIDE
    PXD004023 provenance alongside reanalysis metadata (PMID 28832583) and verified donor
    genotypes (keeping missing HLA-C fields explicit).
    """
    df, src_name = _read_bs2017_table(
        source_dir, zip_name="pcbi.1005725.s003.zip", member_name="Dataset2/Dataset2.txt"
    )
    if df.empty or "Sequence" not in df.columns:
        return empty_quantitative_ms_frame()

    reg = load_quantitative_ms_registry().get("pearson_2016_bs2017_s2", {})
    pmid = int(reg.get("pmid") or 27841757)
    study_label = str(
        reg.get("study_label")
        or "Pearson 2016 — 18 B-LCL donors MaxQuant reanalysis intensities (Bassani-Sternberg 2017 S2; PXD004023)"
    )

    int_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("Intensity ")]
    if not int_cols:
        raise ValueError(f"No Intensity columns found in {src_name}")

    seqs = df["Sequence"].astype("string").fillna("").str.strip().str.upper()
    valid_seq = seqs.ne("")
    genes = (
        df["Gene names"].astype("string").fillna("").str.strip()
        if "Gene names" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    prots = (
        df["Proteins"].astype("string").fillna("").str.strip()
        if "Proteins" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    parent_prot = genes.where(genes.ne(""), prots)
    peps_prob = (
        pd.to_numeric(df["PEP"], errors="coerce")
        if "PEP" in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    charges = (
        pd.to_numeric(
            df["Charges"].astype("string").fillna("").str.split(";").str[0], errors="coerce"
        ).astype("Int64")
        if "Charges" in df.columns
        else pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64")
    )
    row_nums = pd.Series(np.arange(2, len(df) + 2, dtype=np.int64), index=df.index)

    parts: list[pd.DataFrame] = []
    for col in int_cols:
        donor = col[len("Intensity ") :].strip()
        slug = donor.lower()
        allele_str = PEARSON_2016_DONOR_HLA_I.get(donor, "")
        cond_id = f"{slug}_pearson_2016_b_lcl"
        sample_lbl = f"{donor} (Pearson 2016 B-LCL)"

        vals = pd.to_numeric(df[col], errors="coerce")
        keep = valid_seq & vals.notna() & vals.gt(0.0)
        if not keep.any():
            continue

        k_idx = np.flatnonzero(keep.to_numpy(dtype=bool))
        k_vals = vals.iloc[k_idx].to_numpy(dtype=np.float64)
        k_rows = row_nums.iloc[k_idx].astype("string").to_numpy(dtype=object)
        k_peps = seqs.iloc[k_idx].to_numpy(dtype=object)
        k_parent = parent_prot.iloc[k_idx].to_numpy(dtype=object)
        k_pep_prob = peps_prob.iloc[k_idx].to_numpy(dtype=np.float64)
        k_chg = charges.iloc[k_idx].reset_index(drop=True)
        n_k = len(k_idx)

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": [
                        f"qms:pearson2016_s2:{slug}:row{r}" for r in k_rows.tolist()
                    ],
                    "dataset_id": "pearson_2016_bs2017_s2",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD004023",
                    "source_record_id": [f"Dataset2.txt:{col}:row{r}" for r in k_rows.tolist()],
                    "source_file": src_name,
                    "source_locator": [
                        f"member=Dataset2/Dataset2.txt;reanalysis_pmid=28832583;col={col};row={r}"
                        for r in k_rows.tolist()
                    ],
                    "sample_id": f"pearson2016:{slug}",
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": donor,
                    "technical_replicate": "",
                    "run_id": f"{donor}_MaxQuant_S2",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "B-LCL",
                    "source_tissue": "Blood",
                    "mhc_class": "I",
                    "mhc_allele_set": allele_str,
                    "mhc_construct": "native_endogenous",
                    "ip_antibody": "W6/32",
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_MaxQuant_intensity",
                    "peptide": k_peps,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": k_parent,
                    "precursor_charge": k_chg,
                    "quantity_kind": "intensity",
                    "quantitative_value": k_vals,
                    "quantitative_raw": [f"{v:.6g}" for v in k_vals.tolist()],
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "contrast_group_id": "",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series([False] * n_k, dtype="boolean"),
                    "is_match_between_runs": pd.Series([pd.NA] * n_k, dtype="boolean"),
                    "identification_pep": k_pep_prob,
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_bassani_sternberg_2017_s1_zip(source_dir: str | Path) -> pd.DataFrame:
    """Parse Bassani-Sternberg 2017 S1 10-sample HLA-I log2 intensities (PMID 28832583; #1170).

    Reads ``Dataset1/Dataset1.txt`` from ``pcbi.1005725.s002.zip`` (PXD005231; log2
    intensities with ``NaN`` for non-detections), strictly separate from S2 (PXD004023).
    """
    df, src_name = _read_bs2017_table(
        source_dir, zip_name="pcbi.1005725.s002.zip", member_name="Dataset1/Dataset1.txt"
    )
    if df.empty or "Sequence" not in df.columns:
        return empty_quantitative_ms_frame()

    reg = load_quantitative_ms_registry().get("bassani_sternberg_2017_s1", {})
    pmid = int(reg.get("pmid") or 28832583)
    study_label = str(
        reg.get("study_label")
        or "Bassani-Sternberg 2017 — 10 new HLA-I immunopeptidomes log2 intensities (S1 Dataset; PXD005231)"
    )

    int_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("Intensity ")]
    if not int_cols:
        raise ValueError(f"No Intensity columns found in {src_name}")

    seqs = df["Sequence"].astype("string").fillna("").str.strip().str.upper()
    valid_seq = seqs.ne("")
    genes = (
        df["Gene names"].astype("string").fillna("").str.strip()
        if "Gene names" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    prots = (
        df["Proteins"].astype("string").fillna("").str.strip()
        if "Proteins" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    parent_prot = genes.where(genes.ne(""), prots)
    peps_prob = (
        pd.to_numeric(df["PEP"], errors="coerce")
        if "PEP" in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    row_nums = pd.Series(np.arange(2, len(df) + 2, dtype=np.int64), index=df.index)

    parts: list[pd.DataFrame] = []
    for col in int_cols:
        tok = col[len("Intensity ") :].strip()
        if tok not in BASSANI_STERNBERG_2017_S1_SAMPLE_META:
            continue
        sample_lbl, cond_id, cell_line, tissue, allele_str = BASSANI_STERNBERG_2017_S1_SAMPLE_META[
            tok
        ]
        slug = tok.lower()

        vals = pd.to_numeric(df[col], errors="coerce")
        keep = valid_seq & vals.notna() & vals.gt(0.0)
        if not keep.any():
            continue

        k_idx = np.flatnonzero(keep.to_numpy(dtype=bool))
        k_vals = vals.iloc[k_idx].to_numpy(dtype=np.float64)
        k_rows = row_nums.iloc[k_idx].astype("string").to_numpy(dtype=object)
        k_peps = seqs.iloc[k_idx].to_numpy(dtype=object)
        k_parent = parent_prot.iloc[k_idx].to_numpy(dtype=object)
        k_pep_prob = peps_prob.iloc[k_idx].to_numpy(dtype=np.float64)
        n_k = len(k_idx)

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": [f"qms:bs2017_s1:{slug}:row{r}" for r in k_rows.tolist()],
                    "dataset_id": "bassani_sternberg_2017_s1",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD005231",
                    "source_record_id": [f"Dataset1.txt:{col}:row{r}" for r in k_rows.tolist()],
                    "source_file": src_name,
                    "source_locator": [
                        f"member=Dataset1/Dataset1.txt;col={col};row={r}" for r in k_rows.tolist()
                    ],
                    "sample_id": f"bs2017_s1:{slug}",
                    "sample_label": sample_lbl,
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": tok,
                    "technical_replicate": "",
                    "run_id": f"{tok}_MaxQuant_S1",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line,
                    "source_tissue": tissue,
                    "mhc_class": "I",
                    "mhc_allele_set": allele_str,
                    "mhc_construct": "native_endogenous",
                    "ip_antibody": "W6/32",
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_MaxQuant_log2_intensity",
                    "peptide": k_peps,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": k_parent,
                    "precursor_charge": pd.Series([pd.NA] * n_k, dtype="Int64"),
                    "quantity_kind": "intensity",
                    "quantitative_value": k_vals,
                    "quantitative_raw": [f"{v:.6g}" for v in k_vals.tolist()],
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "log2",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "contrast_group_id": "",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series([False] * n_k, dtype="boolean"),
                    "is_match_between_runs": pd.Series([pd.NA] * n_k, dtype="boolean"),
                    "identification_pep": k_pep_prob,
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_mommen_2014_gr_ethcd_workbook(source_dir: str | Path) -> pd.DataFrame:
    """Parse Mommen 2014 GR EBV-LCL HLA-I Precursor Areas across 7 fragmentation sheets (#1171).

    Accepts either a direct ``sd01.xlsx`` workbook or the archived
    ``data_published.20200501.tar.bz2`` tarball (extracting ``ms/24616531/sd01.xlsx``
    in memory). All 7 sheets belong to the single ``GR (EBV-LCL)`` specimen with
    fragmentation method preserved in ``technical_replicate``/``run_id`` and exact
    2-digit HLA genotype (``HLA-A*01;HLA-A*03;HLA-B*07;HLA-B*27;HLA-C*02;HLA-C*07``).
    """
    import io
    import tarfile

    src = Path(source_dir)
    wb_input: Path | io.BytesIO
    src_file = "sd01.xlsx"
    if src.is_file() and src.suffix.lower() == ".xlsx":
        wb_input = src
        src_file = src.name
    elif src.is_dir() and (src / "sd01.xlsx").is_file():
        wb_input = src / "sd01.xlsx"
    else:
        tar_path = src if src.is_file() else src / "data_published.20200501.tar.bz2"
        if not tar_path.is_file():
            raise FileNotFoundError(
                f"Mommen 2014 sd01.xlsx or archived tarball not found under {src}"
            )
        raw_bytes: bytes | None = None
        with tarfile.open(tar_path, "r:bz2") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith("24616531/sd01.xlsx"):
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        raw_bytes = extracted.read()
                    break
        if raw_bytes is None:
            raise FileNotFoundError(f"Member ms/24616531/sd01.xlsx not found inside {tar_path}")
        wb_input = io.BytesIO(raw_bytes)
        src_file = f"{tar_path.name}:ms/24616531/sd01.xlsx"

    reg = load_quantitative_ms_registry().get("mommen_2014_gr_ethcd", {})
    pmid = int(reg.get("pmid") or 24616531)
    study_label = str(
        reg.get("study_label")
        or "Mommen 2014 — GR EBV-LCL HLA-I Precursor Area across EThcD & 6 fragmentation methods"
    )

    xl = pd.ExcelFile(wb_input)
    sheets = [s for s in MOMMEN_2014_FRAGMENTATION_SHEETS if s in xl.sheet_names]
    if not sheets:
        raise ValueError(f"No Mommen 2014 acquisition sheets found in {src_file}")

    parts: list[pd.DataFrame] = []
    for sheet in sheets:
        df = pd.read_excel(xl, sheet_name=sheet)
        if df.empty or "Sequence" not in df.columns:
            continue
        seqs = df["Sequence"].astype("string").fillna("").str.strip().str.upper()
        valid = seqs.str.match(r"^[A-Z]+$", na=False)
        if not valid.any():
            continue

        idx = np.flatnonzero(valid.to_numpy(dtype=bool))
        n_k = len(idx)
        sub = df.iloc[idx]
        k_peps = seqs.iloc[idx].to_numpy(dtype=object)
        k_rows = (idx + 2).tolist()
        sheet_slug = re.sub(r"[^a-z0-9]+", "_", sheet.lower()).strip("_")

        mods = (
            sub["Modifications"].astype("string").fillna("").str.strip().to_numpy(dtype=object)
            if "Modifications" in sub.columns
            else [""] * n_k
        )
        prots = (
            sub["Protein Group Accessions"]
            .astype("string")
            .fillna("")
            .str.strip()
            .to_numpy(dtype=object)
            if "Protein Group Accessions" in sub.columns
            else [""] * n_k
        )
        areas = (
            pd.to_numeric(sub["Precursor Area"], errors="coerce").to_numpy(dtype=np.float64)
            if "Precursor Area" in sub.columns
            else np.full(n_k, np.nan, dtype=np.float64)
        )
        obs_mask = np.isfinite(areas) & (areas > 0.0)
        qvals = (
            pd.to_numeric(sub["q-Value"], errors="coerce").to_numpy(dtype=np.float64)
            if "q-Value" in sub.columns
            else np.full(n_k, np.nan, dtype=np.float64)
        )
        rts = (
            pd.to_numeric(sub["RT [min]"], errors="coerce").to_numpy(dtype=np.float64)
            if "RT [min]" in sub.columns
            else np.full(n_k, np.nan, dtype=np.float64)
        )
        charges = (
            pd.to_numeric(sub["Charge"], errors="coerce").astype("Int64").reset_index(drop=True)
            if "Charge" in sub.columns
            else pd.Series([pd.NA] * n_k, dtype="Int64")
        )
        spec_files = (
            sub["Spectrum File"].astype("string").fillna("").str.strip().tolist()
            if "Spectrum File" in sub.columns
            else [""] * n_k
        )

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": [f"qms:mommen2014:{sheet_slug}:row{r}" for r in k_rows],
                    "dataset_id": "mommen_2014_gr_ethcd",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PMC3970485",
                    "source_record_id": [f"{sheet}:row{r}" for r in k_rows],
                    "source_file": src_file,
                    "source_locator": [
                        f"sheet={sheet};row={r};spectrum_file={sf}"
                        for r, sf in zip(k_rows, spec_files, strict=True)
                    ],
                    "sample_id": "mommen2014:gr_ebv_lcl",
                    "sample_label": "GR (EBV-LCL)",
                    "condition_id": "gr_ebv_lcl",
                    "control_condition_id": "",
                    "biological_replicate": "GR",
                    "technical_replicate": sheet,
                    "run_id": [f"{sheet_slug}:{sf}" if sf else sheet_slug for sf in spec_files],
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "GR",
                    "source_tissue": "Blood",
                    "mhc_class": "I",
                    "mhc_allele_set": MOMMEN_2014_GR_HLA_2DIGIT,
                    "mhc_construct": "native_endogenous",
                    "ip_antibody": "W6/32",
                    "fragmentation": _MOMMEN_2014_SHEET_FRAGMENTATION.get(sheet, "EThcD"),
                    "measured_pool": "hla_class_i_elution",
                    "quantification_method": "DDA_PD_precursor_area",
                    "peptide": k_peps,
                    "peptide_modifications_raw": mods,
                    "parent_protein_raw": prots,
                    "precursor_charge": charges,
                    "quantity_kind": "area",
                    "quantitative_value": np.where(obs_mask, areas, np.nan),
                    "quantitative_raw": [
                        f"{v:.6g}" if ok else ""
                        for v, ok in zip(areas.tolist(), obs_mask.tolist(), strict=True)
                    ],
                    "value_status": ["observed" if ok else "missing" for ok in obs_mask.tolist()],
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "contrast_group_id": "",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "quantification_level": "peptidoform",
                    "is_imputed": pd.Series([False] * n_k, dtype="boolean"),
                    "is_match_between_runs": pd.Series([False] * n_k, dtype="boolean"),
                    "identification_qvalue": qvals,
                    "retention_time_min": rts,
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


# ---------------------------------------------------------------------------
# Multi-lab TIMS Ion Mobility (1/K0, RT, Charge, PTM) parsers (#1712)
# ---------------------------------------------------------------------------

# Verified 4-digit HLA-I genotypes from Wahle et al. PMC10765297 Supplementary Table 1
# cross-referenced against mmc2.xlsx Rawfilelegend folder-to-donor assignments (#1712).
_WAHLE_2023_DONOR_HLA_BY_TABLE_S1: dict[int, str] = {
    1: "HLA-A*24:02;HLA-A*26:01;HLA-B*39:01;HLA-B*40:01;HLA-C*03:04;HLA-C*12:03",
    2: "HLA-A*24:02;HLA-A*31:01;HLA-B*27:07;HLA-B*50:01;HLA-C*06:02;HLA-C*15:02",
    3: "HLA-A*02:01;HLA-A*32:01;HLA-B*15:01;HLA-B*35:01;HLA-C*03:04;HLA-C*04:01",
    4: "HLA-A*02:01;HLA-A*32:01;HLA-B*08:01;HLA-B*35:03;HLA-C*04:01;HLA-C*07:01",
    5: "HLA-A*02:06;HLA-A*11:01;HLA-B*15:13;HLA-B*40:01;HLA-C*08:01;HLA-C*15:02",
    6: "HLA-A*01:01;HLA-A*25:01;HLA-B*07:02;HLA-B*55:01;HLA-C*03:03;HLA-C*07:02",
    7: "HLA-A*24:02;HLA-A*30:01;HLA-B*07:43;HLA-B*07:236;HLA-C*07:02;HLA-C*08:02",
    8: "HLA-A*01:01;HLA-A*24:03;HLA-B*38:20;HLA-B*57:01;HLA-C*06:02;HLA-C*12:03",
}

# Exact mapping from MassIVE zip subfolder numeric token -> PMC10765297 Table S1 donor ID.
_WAHLE_2023_FOLDER_TO_DONOR: dict[str, int] = {
    "1": 1,
    "4": 2,
    "6": 3,
    "9": 4,
    "5": 5,
    "3": 6,
    "10": 7,
    "8": 8,
}

_WAHLE_DDA_USECOLS: frozenset[str] = frozenset(
    {
        "Peptide",
        "Charge",
        "Retention",
        "Ion Mobility",
        "Intensity",
        "Assigned Modifications",
        "PeptideProphet Probability",
        "Protein ID",
        "Gene",
    }
)

_WAHLE_DIA_USECOLS: frozenset[str] = frozenset(
    {
        "Run",
        "Stripped.Sequence",
        "Modified.Sequence",
        "Precursor.Charge",
        "RT",
        "IM",
        "Q.Value",
        "Precursor.Quantity",
        "Protein.Ids",
        "Genes",
    }
)


def _wahle_donor_from_member(zip_name: str, member: str) -> tuple[int, str]:
    """Resolve (Table S1 donor ID, condition tag) from a Wahle MSV000092557 archive member."""
    parts = [p for p in member.replace("\\", "/").split("/") if p]
    if zip_name == "Results_Figure1_2.zip":
        cond = "_".join(parts[1:-2]) if len(parts) > 3 else "fig1_2"
        return 1, f"fig1_2_{cond}".lower().replace(" ", "_")

    # Longitudinal timeline subfolders under 9optimized/{0301,9,cov,green,red} -> Donor 4
    for tok in parts:
        tl = tok.lower()
        if tl in {"0301", "cov", "green", "red"}:
            return 4, f"donor4_timeline_{tl}"

    # Match donor folder tokens like "10_opt", "10_optimized", "p10", "6opt", "4optimized", "5_all", "3"
    for tok in parts[:-1]:
        m = re.match(r"^p?(\d+)(?:_?opt(?:imized)?|_all)?$", tok.lower())
        if m and m.group(1) in _WAHLE_2023_FOLDER_TO_DONOR:
            donor_id = _WAHLE_2023_FOLDER_TO_DONOR[m.group(1)]
            tag = (
                "frac"
                if "frac" in zip_name.lower()
                else ("dda" if "dda" in member.lower() else "dia")
            )
            return donor_id, f"donor{donor_id}_{tag}"

    return 0, "unknown"


def parse_wahle_2023_imbas_diapasef(source_dir: str | Path) -> pd.DataFrame:
    """Parse Wahle 2023 IMBAS-MS DDA-PASEF (FragPipe) + DIA-PASEF (DIA-NN) TIMS zips (#1712)."""
    import zipfile

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("wahle_2023_imbas_diapasef", {})
    pmid = int(reg.get("pmid", 38043703))
    study_label = str(
        reg.get("study_label") or "Wahle 2023 — IMBAS-MS DDA/DIA-PASEF plasma soluble HLA-I atlas"
    )

    zip_order = (
        "Results_Figure3_frac.zip",
        "Results_Figure3and4.zip",
        "Results_Figure5.zip",
        "Results_Figure1_2.zip",
    )
    seen_dia_runs: set[str] = set()
    seen_dda_runs: set[str] = set()
    parts: list[pd.DataFrame] = []

    for zip_name in zip_order:
        zpath = root / zip_name
        if not zpath.is_file():
            continue
        with zipfile.ZipFile(zpath) as zf:
            members = sorted(zf.namelist())
            for member in members:
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                # Skip combined Figure 5 aggregate report that duplicates per-donor searches
                if member.endswith("/all/report.tsv"):
                    continue

                if member.endswith("/report.tsv") or member == "report.tsv":
                    with zf.open(member) as fh:
                        raw = pd.read_csv(
                            fh,
                            sep="\t",
                            usecols=lambda c: c in _WAHLE_DIA_USECOLS,
                            low_memory=False,
                        )
                    if raw.empty or "Stripped.Sequence" not in raw.columns:
                        continue

                    run_s = raw["Run"].astype("string").fillna("").str.strip()
                    new_run_mask = ~run_s.isin(seen_dia_runs)
                    raw = raw.loc[new_run_mask].reset_index(drop=True)
                    if raw.empty:
                        continue
                    seen_dia_runs.update(raw["Run"].astype(str).unique().tolist())

                    qval = (
                        pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
                        if "Q.Value" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    pep = (
                        raw["Stripped.Sequence"]
                        .astype("string")
                        .fillna("")
                        .str.strip()
                        .str.upper()
                        .str.replace(_NON_AA_RE, "", regex=True)
                    )
                    keep = pep.str.len().ge(5) & (qval.isna() | qval.le(0.01))
                    raw = raw.loc[keep].reset_index(drop=True)
                    pep = pep.loc[keep].reset_index(drop=True)
                    qval = qval.loc[keep].reset_index(drop=True)
                    if raw.empty:
                        continue

                    donor_id, cond_tag = _wahle_donor_from_member(zip_name, member)
                    alleles = _WAHLE_2023_DONOR_HLA_BY_TABLE_S1.get(donor_id, "")
                    run_clean = raw["Run"].astype("string").fillna("").str.strip()
                    mod_seq = (
                        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
                        if "Modified.Sequence" in raw.columns
                        else pep
                    )
                    mods_raw = mod_seq.where(mod_seq.ne(pep), "")
                    charge = (
                        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
                        .astype("Int64")
                        .astype("string")
                        .fillna("")
                        if "Precursor.Charge" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    rt_min = (
                        pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
                        if "RT" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    rt_min = rt_min.where(rt_min >= 0.0, np.nan)
                    im_v = (
                        pd.to_numeric(raw["IM"], errors="coerce").astype("float64")
                        if "IM" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    im_v = im_v.where(im_v > 0.0, np.nan)
                    qty = (
                        pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
                        if "Precursor.Quantity" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    v_status = pd.Series("observed", index=raw.index, dtype="string")
                    v_status = v_status.where(qty.notna(), "missing")
                    v_status = v_status.where(~qty.eq(0.0), "zero_reported")

                    prot = (
                        raw["Protein.Ids"].astype("string").fillna("").str.strip()
                        if "Protein.Ids" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    gene = (
                        raw["Genes"].astype("string").fillna("").str.strip()
                        if "Genes" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    parent = prot.where(gene.eq(""), prot + " (" + gene + ")").where(
                        prot.ne(""), gene
                    )
                    row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype(
                        "string"
                    )
                    m_tag = hashlib.sha256(f"{zip_name}:{member}".encode()).hexdigest()[:8]

                    parts.append(
                        pd.DataFrame(
                            {
                                "measurement_id": f"qms:wahle_2023:dia:{m_tag}:" + row_idx,
                                "dataset_id": "wahle_2023_imbas_diapasef",
                                "pmid": pmid,
                                "study_label": study_label,
                                "source_accession": "MSV000092557",
                                "source_record_id": f"dia:{m_tag}:" + row_idx,
                                "source_file": zip_name,
                                "source_locator": f"member={member};row=" + row_idx,
                                "sample_id": "wahle_2023:dia:" + run_clean,
                                "sample_label": run_clean,
                                "condition_id": f"wahle_2023_{cond_tag}",
                                "control_condition_id": "",
                                "contrast_group_id": (
                                    "wahle_2023_fig3_4_dia_vs_dda"
                                    if (
                                        zip_name == "Results_Figure3and4.zip"
                                        and cond_tag.endswith("_dia")
                                    )
                                    else ""
                                ),
                                "biological_replicate": f"donor_{donor_id}" if donor_id else "",
                                "technical_replicate": "",
                                "run_id": run_clean,
                                "organism_name": "Homo sapiens",
                                "source_organism": "Homo sapiens",
                                "mhc_species": "Homo sapiens",
                                "cell_line_name": "",
                                "source_tissue": "Plasma",
                                "mhc_class": "I",
                                "mhc_allele_set": alleles,
                                "measured_pool": "hla_class_i_elution",
                                "quantification_method": "DIA_PASEF_DIANN_precursor_quantity",
                                "peptide": pep,
                                "peptide_modifications_raw": mods_raw,
                                "parent_protein_raw": parent,
                                "precursor_charge": charge,
                                "quantity_kind": "intensity",
                                "quantitative_value": qty,
                                "quantitative_raw": raw["Precursor.Quantity"]
                                .astype("string")
                                .fillna("")
                                if "Precursor.Quantity" in raw.columns
                                else pd.Series("", index=raw.index, dtype="string"),
                                "value_status": v_status,
                                "measurement_unit": "arbitrary_intensity",
                                "quantity_scale": "raw",
                                "normalization_method": "",
                                "eligibility_status": "admitted",
                                "source_conflict_note": "",
                                "acquisition_mode": "DIA-PASEF",
                                "search_engine": "DIA-NN 1.8.1",
                                "ms_id_evidence": "msms",
                                "quantification_level": "precursor",
                                "is_imputed": pd.Series(False, index=raw.index, dtype="boolean"),
                                "is_match_between_runs": pd.Series(
                                    False, index=raw.index, dtype="boolean"
                                ),
                                "identification_qvalue": qval,
                                "retention_time_min": rt_min,
                                "ion_mobility_inv_k0": im_v,
                                "quant_metric": "dia_precursor_quantity",
                                "quant_evidence_type": "dia_library_match",
                            }
                        )
                    )

                elif member.endswith("psm.tsv"):
                    run_name = member.split("/")[-2] if "/" in member else Path(member).stem
                    if run_name in seen_dda_runs:
                        continue
                    seen_dda_runs.add(run_name)
                    with zf.open(member) as fh:
                        raw = pd.read_csv(
                            fh,
                            sep="\t",
                            usecols=lambda c: c in _WAHLE_DDA_USECOLS,
                            low_memory=False,
                        )
                    if raw.empty or "Peptide" not in raw.columns:
                        continue

                    pep = (
                        raw["Peptide"]
                        .astype("string")
                        .fillna("")
                        .str.strip()
                        .str.upper()
                        .str.replace(_NON_AA_RE, "", regex=True)
                    )
                    keep = pep.str.len().ge(5)
                    raw = raw.loc[keep].reset_index(drop=True)
                    pep = pep.loc[keep].reset_index(drop=True)
                    if raw.empty:
                        continue

                    charge = (
                        pd.to_numeric(raw["Charge"], errors="coerce")
                        .astype("Int64")
                        .astype("string")
                        .fillna("")
                        if "Charge" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    mods_raw = (
                        raw["Assigned Modifications"].astype("string").fillna("").str.strip()
                        if "Assigned Modifications" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    # FragPipe psm.tsv Retention is in seconds -> convert cleanly to minutes!
                    ret_sec = (
                        pd.to_numeric(raw["Retention"], errors="coerce").astype("float64")
                        if "Retention" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    rt_min = (ret_sec / 60.0).where(ret_sec >= 0.0, np.nan)
                    im_v = (
                        pd.to_numeric(raw["Ion Mobility"], errors="coerce").astype("float64")
                        if "Ion Mobility" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    im_v = im_v.where(im_v > 0.0, np.nan)
                    inten = (
                        pd.to_numeric(raw["Intensity"], errors="coerce").astype("float64")
                        if "Intensity" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    prob = (
                        pd.to_numeric(raw["PeptideProphet Probability"], errors="coerce").astype(
                            "float64"
                        )
                        if "PeptideProphet Probability" in raw.columns
                        else pd.Series(np.nan, index=raw.index, dtype="float64")
                    )
                    pep_err = (1.0 - prob).clip(lower=0.0, upper=1.0)
                    prot = (
                        raw["Protein ID"].astype("string").fillna("").str.strip()
                        if "Protein ID" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    gene = (
                        raw["Gene"].astype("string").fillna("").str.strip()
                        if "Gene" in raw.columns
                        else pd.Series("", index=raw.index, dtype="string")
                    )
                    parent = prot.where(gene.eq(""), prot + " (" + gene + ")").where(
                        prot.ne(""), gene
                    )

                    work = pd.DataFrame(
                        {
                            "peptide": pep,
                            "mods": mods_raw,
                            "charge": charge,
                            "inten": inten,
                            "rt_min": rt_min,
                            "im_v": im_v,
                            "pep_err": pep_err,
                            "parent": parent,
                        }
                    )
                    agg = work.groupby(
                        ["peptide", "mods", "charge"], sort=False, as_index=False
                    ).agg(
                        inten=("inten", "max"),
                        n_psms=("peptide", "size"),
                        rt_min=("rt_min", "median"),
                        im_v=("im_v", "median"),
                        pep_err=("pep_err", "min"),
                        parent=("parent", "first"),
                    )
                    donor_id, cond_tag = _wahle_donor_from_member(zip_name, member)
                    alleles = _WAHLE_2023_DONOR_HLA_BY_TABLE_S1.get(donor_id, "")
                    v_status = pd.Series("observed", index=agg.index, dtype="string")
                    v_status = v_status.where(agg["inten"].notna(), "missing")
                    v_status = v_status.where(~agg["inten"].eq(0.0), "zero_reported")
                    row_idx = pd.Series(np.arange(1, len(agg) + 1), index=agg.index).astype(
                        "string"
                    )
                    m_tag = hashlib.sha256(f"{zip_name}:{member}".encode()).hexdigest()[:8]

                    parts.append(
                        pd.DataFrame(
                            {
                                "measurement_id": f"qms:wahle_2023:dda:{m_tag}:" + row_idx,
                                "dataset_id": "wahle_2023_imbas_diapasef",
                                "pmid": pmid,
                                "study_label": study_label,
                                "source_accession": "MSV000092557",
                                "source_record_id": f"dda:{m_tag}:" + row_idx,
                                "source_file": zip_name,
                                "source_locator": f"member={member};precursor=" + row_idx,
                                "sample_id": f"wahle_2023:dda:{run_name}",
                                "sample_label": run_name,
                                "condition_id": f"wahle_2023_{cond_tag}",
                                "control_condition_id": "",
                                "contrast_group_id": (
                                    "wahle_2023_fig3_4_dia_vs_dda"
                                    if (
                                        zip_name == "Results_Figure3and4.zip"
                                        and cond_tag.endswith("_dda")
                                    )
                                    else ""
                                ),
                                "biological_replicate": f"donor_{donor_id}" if donor_id else "",
                                "technical_replicate": "",
                                "run_id": run_name,
                                "organism_name": "Homo sapiens",
                                "source_organism": "Homo sapiens",
                                "mhc_species": "Homo sapiens",
                                "cell_line_name": "",
                                "source_tissue": "Plasma",
                                "mhc_class": "I",
                                "mhc_allele_set": alleles,
                                "measured_pool": "hla_class_i_elution",
                                "quantification_method": "DDA_PASEF_FragPipe_MS1_intensity",
                                "peptide": agg["peptide"],
                                "peptide_modifications_raw": agg["mods"],
                                "parent_protein_raw": agg["parent"],
                                "precursor_charge": agg["charge"],
                                "quantity_kind": "intensity",
                                "quantitative_value": agg["inten"],
                                "quantitative_raw": agg["inten"]
                                .map(lambda v: f"{v:.6g}" if pd.notna(v) else "")
                                .astype("string"),
                                "value_status": v_status,
                                "measurement_unit": "arbitrary_intensity",
                                "quantity_scale": "raw",
                                "normalization_method": "",
                                "eligibility_status": "admitted",
                                "source_conflict_note": "",
                                "acquisition_mode": "DDA-PASEF",
                                "search_engine": "FragPipe 19.1",
                                "ms_id_evidence": "msms",
                                "quantification_level": "precursor",
                                "is_imputed": pd.Series(False, index=agg.index, dtype="boolean"),
                                "is_match_between_runs": pd.Series(
                                    False, index=agg.index, dtype="boolean"
                                ),
                                "n_supporting_psms": agg["n_psms"].astype("Int64"),
                                "identification_pep": agg["pep_err"],
                                "retention_time_min": agg["rt_min"],
                                "ion_mobility_inv_k0": agg["im_v"],
                                "quant_metric": "ms1_intensity",
                                "quant_evidence_type": "msms_direct",
                            }
                        )
                    )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


_PHULPHAGAR_A375_HLA1 = "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01"
# Concordant DRB1 alleles from Cellosaurus CVCL_0132 / reference_mhc_genotypes.yaml
# (PubMed 25960936 & 26589293); exported with mhc_allele_set_completeness='partial_subset'
# because pan-HLA-II IP also captures discordant DQ and untyped DP (#1848).
_PHULPHAGAR_A375_HLA2_DRB1 = "HLA-DRB1*04:05;HLA-DRB1*07:01"

_PHULPHAGAR_USECOLS: frozenset[str] = frozenset(
    {
        "filename",
        "parent_charge",
        "numPSMsObserved",
        "score",
        "deltaForwardReverseScore",
        "percent_scored_peak_intensity",
        "backbone_cleavage_score",
        "totalIntensity",
        "nterm",
        "sequence",
        "modifications",
        "retentionTimeMin",
        "IonMobility_1_over_K0",
        "species",
        "accession_number",
        "geneSymbol",
    }
)


def parse_phulphagar_2023_timstof_pasef(source_dir: str | Path) -> pd.DataFrame:
    """Parse Phulphagar 2023 timsTOF SCP Spectrum Mill HLA-I/II precursor exports (#1712)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("phulphagar_2023_timstof_pasef", {})
    pmid = int(reg.get("pmid", 37142057))
    study_label = str(
        reg.get("study_label")
        or "Phulphagar 2023 — timsTOF SCP DDA-PASEF HLA-I/II benchmark (A-375 & CPTAC melanoma)"
    )

    # Strictly timsTOF SCP tables (Exploris Tables S2/S5 are never ingested here)
    table_specs: tuple[tuple[str, str, str, str, str, str, str, str, str], ...] = (
        (
            "Table_S3_peptideExport.CS.1.ssv",
            "s3_a375_hla1",
            "I",
            "hla_class_i_elution",
            "W6/32",
            "A-375",
            "Melanoma",
            _PHULPHAGAR_A375_HLA1,
            "sequential_ip",
        ),
        (
            "Table_S6_peptideExport.CS.1.ssv",
            "s6_a375_hla2_bulk",
            "II",
            "hla_class_ii_elution",
            "pan-HLA-II",
            "A-375",
            "Melanoma",
            _PHULPHAGAR_A375_HLA2_DRB1,
            "sequential_ip",
        ),
        (
            "Table_S7_peptideExport.CS.1.ssv",
            "s7_a375_hla2_direct",
            "II",
            "hla_class_ii_elution",
            "pan-HLA-II",
            "A-375",
            "Melanoma",
            _PHULPHAGAR_A375_HLA2_DRB1,
            "low_input_micro_ip",
        ),
        (
            "Table_S10_peptideExport.CS.1.ssv",
            "s10_cptac_melanoma_hla1",
            "I",
            "hla_class_i_elution",
            "W6/32",
            "",
            "Cutaneous Melanoma",
            "",
            "low_input_micro_ip",
        ),
    )

    parts: list[pd.DataFrame] = []
    for fname, tag, mhc_cls, pool, antibody, cell_line, tissue, alleles, prep_proto in table_specs:
        ssv_path = root / fname
        if not ssv_path.is_file():
            continue
        raw = pd.read_csv(
            ssv_path,
            sep=";",
            usecols=lambda c: c in _PHULPHAGAR_USECOLS,
            low_memory=False,
        )
        if raw.empty or "sequence" not in raw.columns or "totalIntensity" not in raw.columns:
            continue

        # 1. Target-decoy Spectrum Mill guard
        if "deltaForwardReverseScore" in raw.columns:
            dfr = pd.to_numeric(raw["deltaForwardReverseScore"], errors="coerce")
            raw = raw.loc[dfr > 0.0].copy()
            if raw.empty:
                continue

        # 2. Exclude pure lab / Protein-G bead (STRSG) / bovine / iRT contaminants
        if "species" in raw.columns:
            sp_s = raw["species"].astype("string").fillna("")
            uniq_sp = sp_s.unique().tolist()
            contam_map = {str(v): _is_pure_lab_contaminant_species(str(v)) for v in uniq_sp}
            raw = raw.loc[~sp_s.map(contam_map).fillna(False).astype(bool)].copy()
            if raw.empty:
                continue

        raw_seq = raw["sequence"].astype("string").fillna("").str.strip()
        pep = raw_seq.str.upper().str.replace(_NON_AA_RE, "", regex=True)
        pep_len = pep.str.len()

        # 3. Published Methods length + backbone cleavage score (BCS) + nuORF subset filters
        bcs = (
            pd.to_numeric(raw["backbone_cleavage_score"], errors="coerce")
            if "backbone_cleavage_score" in raw.columns
            else pd.Series(99.0, index=raw.index, dtype="float64")
        )
        if mhc_cls == "I":
            keep = pep_len.ge(8) & pep_len.le(12) & (bcs.isna() | bcs.ge(5.0))
        else:
            keep = pep_len.ge(12) & pep_len.le(40) & (bcs.isna() | bcs.ge(7.0))

        if "species" in raw.columns and "score" in raw.columns:
            sp_low = raw["species"].astype("string").fillna("").str.lower()
            uniq_sp_low = sp_low.unique().tolist()
            nuorf_only_map = {
                str(v): (
                    ("nuorf" in str(v) or "smorf" in str(v))
                    and "human" not in {t.strip() for t in str(v).split("|")}
                )
                for v in uniq_sp_low
            }
            is_nuorf_only = sp_low.map(nuorf_only_map).fillna(False).astype(bool)
            sm_score = pd.to_numeric(raw["score"], errors="coerce").fillna(0.0)
            sm_spi = (
                pd.to_numeric(raw["percent_scored_peak_intensity"], errors="coerce").fillna(0.0)
                if "percent_scored_peak_intensity" in raw.columns
                else pd.Series(100.0, index=raw.index, dtype="float64")
            )
            keep = keep & (~is_nuorf_only | ((sm_score >= 7.0) & (sm_spi >= 50.0)))

        inten = pd.to_numeric(raw["totalIntensity"], errors="coerce").astype("float64")
        keep = keep & inten.notna() & inten.ge(0.0)

        raw = raw.loc[keep].reset_index(drop=True)
        raw_seq = raw_seq.loc[keep].reset_index(drop=True)
        pep = pep.loc[keep].reset_index(drop=True)
        inten = inten.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        fn_s = (
            raw["filename"].astype("string").fillna("").str.strip()
            if "filename" in raw.columns
            else pd.Series(tag, index=raw.index, dtype="string")
        )
        run_id = fn_s.str.rsplit(".", n=3).str[0].astype("string")
        charge = (
            pd.to_numeric(raw["parent_charge"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("")
            if "parent_charge" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        rt_min = (
            pd.to_numeric(raw["retentionTimeMin"], errors="coerce").astype("float64")
            if "retentionTimeMin" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        im_v = (
            pd.to_numeric(raw["IonMobility_1_over_K0"], errors="coerce").astype("float64")
            if "IonMobility_1_over_K0" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        im_v = im_v.where(im_v > 0.0, np.nan)
        n_psms_in = (
            pd.to_numeric(raw["numPSMsObserved"], errors="coerce").fillna(1).astype("int64")
            if "numPSMsObserved" in raw.columns
            else pd.Series(1, index=raw.index, dtype="int64")
        )

        # Build lossless raw PTM token combining modifications + nterm Acetyl + case-sensitive seq
        mod_col = (
            raw["modifications"].astype("string").fillna("").str.strip()
            if "modifications" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        nterm_s = (
            raw["nterm"].astype("string").fillna("").str.strip()
            if "nterm" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        is_ac = nterm_s.str.lower().eq("acetyl")
        mod_with_ac = mod_col.where(
            ~is_ac,
            pd.Series("Acetylation (N-term)", index=raw.index, dtype="string").where(
                mod_col.eq(""), mod_col + "; Acetylation (N-term)"
            ),
        )
        has_lower = raw_seq.ne(pep)
        mods_raw = mod_with_ac.where(
            ~has_lower,
            raw_seq.where(mod_with_ac.eq(""), mod_with_ac + " | " + raw_seq),
        )

        acc = (
            raw["accession_number"].astype("string").fillna("").str.strip()
            if "accession_number" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        gene = (
            raw["geneSymbol"].astype("string").fillna("").str.strip()
            if "geneSymbol" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        parent = acc.where(gene.eq(""), acc + " (" + gene + ")").where(acc.ne(""), gene)

        work = pd.DataFrame(
            {
                "run_id": run_id,
                "peptide": pep,
                "raw_seq": raw_seq,
                "nterm": nterm_s,
                "charge": charge,
                "inten": inten,
                "n_psms": n_psms_in,
                "rt_min": rt_min,
                "im_v": im_v,
                "mods": mods_raw,
                "parent": parent,
            }
        )
        # Strict precursor-level grouping: NEVER merge different charges or peptidoforms on TIMS!
        agg = work.groupby(
            ["run_id", "peptide", "raw_seq", "nterm", "charge"], sort=False, as_index=False
        ).agg(
            inten=("inten", "max"),
            n_psms=("n_psms", "sum"),
            rt_min=("rt_min", "median"),
            im_v=("im_v", "median"),
            mods=("mods", "first"),
            parent=("parent", "first"),
        )
        v_status = pd.Series("observed", index=agg.index, dtype="string")
        v_status = v_status.where(~agg["inten"].eq(0.0), "zero_reported")
        row_idx = pd.Series(np.arange(1, len(agg) + 1), index=agg.index).astype("string")

        # Extract CPTAC donor IDs (e.g., C3L-02656) on Table_S10 for cleaner condition grouping
        if tag == "s10_cptac_melanoma_hla1":
            donor_tok = agg["run_id"].str.extract(r"(C3[LN]-\d+)", expand=False).fillna("cptac")
            cond_id = ("phulphagar_2023_" + donor_tok.str.lower() + "_hla1").astype("string")
        else:
            cond_id = pd.Series(f"phulphagar_2023_{tag}", index=agg.index, dtype="string")

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:phulphagar_2023:{tag}:" + row_idx,
                    "dataset_id": "phulphagar_2023_timstof_pasef",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "MSV000091456",
                    "source_record_id": f"{tag}:" + row_idx,
                    "source_file": fname,
                    "source_locator": f"table={tag};precursor=" + row_idx,
                    "sample_id": f"phulphagar_2023:{tag}:" + agg["run_id"],
                    "sample_label": agg["run_id"],
                    "condition_id": cond_id,
                    "control_condition_id": "",
                    "biological_replicate": "",
                    "technical_replicate": "",
                    "run_id": agg["run_id"],
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line,
                    "source_tissue": tissue,
                    "mhc_class": mhc_cls,
                    "mhc_allele_set": alleles,
                    "measured_pool": pool,
                    "quantification_method": "DDA_PASEF_SpectrumMill_MS1_intensity",
                    "peptide": agg["peptide"],
                    "peptide_modifications_raw": agg["mods"],
                    "parent_protein_raw": agg["parent"],
                    "precursor_charge": agg["charge"],
                    "quantity_kind": "intensity",
                    "quantitative_value": agg["inten"],
                    "quantitative_raw": agg["inten"]
                    .map(lambda v: f"{v:.6g}" if pd.notna(v) else "")
                    .astype("string"),
                    "value_status": v_status,
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "prep_protocol": prep_proto,
                    "ip_antibody": antibody,
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=agg.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=agg.index, dtype="boolean"),
                    "n_supporting_psms": agg["n_psms"].astype("Int64"),
                    "retention_time_min": agg["rt_min"],
                    "ion_mobility_inv_k0": agg["im_v"],
                    "quant_metric": "ms1_intensity",
                    "quant_evidence_type": "msms_direct",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


_HOFER_TISSUE_MAP: dict[str, str] = {
    "pbmc": "PBMC",
    "spleen": "Spleen",
    "bonemarrow": "Bone marrow",
    "thymus": "Thymus",
    "liver": "Liver",
    "lung": "Lung",
    "kidney": "Kidney",
    "brain": "Brain",
    "skin": "Skin",
    "aorta": "Aorta",
    "muscle": "Muscle",
    "cerebellum": "Cerebellum",
    "smallintestine": "Small intestine",
    "adrenalgland": "Adrenal gland",
    "bladder": "Bladder",
    "thyroid": "Thyroid",
    "tongue": "Tongue",
}

_PROTON_MASS: float = 1.007276466812


def parse_hofer_2023_tofims_pasef(source_dir: str | Path) -> pd.DataFrame:
    """Parse Hofer 2023 benignTOFIMS timsTOF Pro PEAKS HLA-I/II precursor CSVs (#1712)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("hofer_2023_tofims_pasef", {})
    pmid = int(reg.get("pmid", 37978195))
    study_label = str(
        reg.get("study_label")
        or "Hofer 2023 — benignTOFIMS timsTOF Pro HLA-I/II primary tissue & PBMC panel"
    )

    csv_files = sorted(
        p for p in root.glob("*.csv") if p.is_file() and "orbitrap" not in p.name.lower()
    )
    parts: list[pd.DataFrame] = []

    for csv_path in csv_files:
        fname = csv_path.name
        low = fname.lower()
        if "w6-32" in low or "w632" in low:
            mhc_cls = "I"
            pool = "hla_class_i_elution"
            antibody = "W6/32"
        elif "tue39" in low or "l243" in low:
            mhc_cls = "II"
            pool = "hla_class_ii_elution"
            antibody = "Tu39;L243"
        else:
            continue

        m_meta = re.search(
            r"_(benign|malignant)_(UDN\d+|CLL_\d+|HNSCC|RCC)_([^_]+)_", fname, re.IGNORECASE
        )
        cohort = m_meta.group(1).lower() if m_meta else "benign"
        donor = m_meta.group(2) if m_meta else csv_path.stem
        tissue_raw = m_meta.group(3) if m_meta else ""
        tissue = _HOFER_TISSUE_MAP.get(tissue_raw.lower(), tissue_raw)

        raw = pd.read_csv(csv_path, low_memory=False)
        if raw.empty or "Peptide" not in raw.columns:
            continue

        raw_pep = raw["Peptide"].astype("string").fillna("").str.strip()
        bare_pep = (
            raw_pep.str.replace(_PAREN_MOD_RE, "", regex=True)
            .str.replace(_BRACKET_MOD_RE, "", regex=True)
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        keep = bare_pep.str.len().ge(5)
        raw = raw.loc[keep].reset_index(drop=True)
        raw_pep = raw_pep.loc[keep].reset_index(drop=True)
        bare_pep = bare_pep.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        # Reconstruct exact precursor charge from Mass / (m/z - H+) with 0.1 Da sanity check
        mass = pd.to_numeric(raw["Mass"], errors="coerce").to_numpy(dtype="float64")
        mz = pd.to_numeric(raw["m/z"], errors="coerce").to_numpy(dtype="float64")
        denom = mz - _PROTON_MASS
        with np.errstate(divide="ignore", invalid="ignore"):
            z_round = np.rint(mass / denom)
            z_err = np.abs(mass - z_round * denom)
        valid_z = np.isfinite(z_round) & (z_round >= 1) & (z_round <= 8) & (z_err <= 0.1)
        charges = pd.Series(
            [
                str(int(z)) if ok else ""
                for z, ok in zip(z_round.tolist(), valid_z.tolist(), strict=True)
            ],
            index=raw.index,
            dtype="string",
        )

        # Parse 1/k0 Range midpoint ("0.9047-0.9188" -> 0.91175 V*s/cm^2)
        if "1/k0 Range" in raw.columns:
            rng = raw["1/k0 Range"].astype("string").fillna("").str.split("-", n=1, expand=True)
            lo = pd.to_numeric(rng[0], errors="coerce").astype("float64")
            hi = (
                pd.to_numeric(rng[1], errors="coerce").astype("float64") if rng.shape[1] > 1 else lo
            )
            im_v = 0.5 * (lo + hi)
            im_v = im_v.where(im_v > 0.0, np.nan)
        else:
            im_v = pd.Series(np.nan, index=raw.index, dtype="float64")

        rt_min = (
            pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
            if "RT" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)

        # Match Area Sample <Fraction> & #Feature Sample <Fraction> to each row's Source File run
        frac_arr = (
            pd.to_numeric(raw["Fraction"], errors="coerce").fillna(1).astype("int64").tolist()
            if "Fraction" in raw.columns
            else [1] * len(raw)
        )
        area_cols = {
            k: pd.to_numeric(raw[f"Area Sample {k}"], errors="coerce").tolist()
            for k in (1, 2, 3)
            if f"Area Sample {k}" in raw.columns
        }
        feat_cols = {
            k: pd.to_numeric(raw[f"#Feature Sample {k}"], errors="coerce").tolist()
            for k in (1, 2, 3)
            if f"#Feature Sample {k}" in raw.columns
        }
        feat_fallback = (
            pd.to_numeric(raw["#Feature"], errors="coerce").tolist()
            if "#Feature" in raw.columns
            else [np.nan] * len(raw)
        )
        area_vals: list[float] = []
        feat_vals: list[Any] = []
        for i, fr in enumerate(frac_arr):
            a_col = area_cols.get(fr) or area_cols.get(1)
            a_v = float(a_col[i]) if (a_col is not None and pd.notna(a_col[i])) else math.nan
            area_vals.append(a_v)
            f_col = feat_cols.get(fr)
            f_v = f_col[i] if (f_col is not None and pd.notna(f_col[i])) else feat_fallback[i]
            feat_vals.append(int(f_v) if pd.notna(f_v) and float(f_v) >= 0 else pd.NA)

        area_s = pd.Series(area_vals, index=raw.index, dtype="float64")
        v_status = pd.Series("observed", index=raw.index, dtype="string")
        v_status = v_status.where(area_s.notna(), "missing")
        v_status = v_status.where(~area_s.eq(0.0), "zero_reported")

        ptm_col = (
            raw["PTM"].astype("string").fillna("").str.strip()
            if "PTM" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        has_inline_mod = raw_pep.str.contains(r"\(", regex=True)
        mods_raw = ptm_col.where(
            ~has_inline_mod,
            raw_pep.where(ptm_col.eq(""), ptm_col + " | " + raw_pep),
        )

        run_id = (
            raw["Source File"].astype("string").fillna("").str.strip()
            if "Source File" in raw.columns
            else pd.Series(csv_path.stem, index=raw.index, dtype="string")
        )
        run_id = run_id.where(run_id.ne(""), csv_path.stem)
        parent = (
            raw["Accession"].astype("string").fillna("").str.strip()
            if "Accession" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        prec_id = (
            raw["Precursor Id"].astype("string").fillna("").str.strip()
            if "Precursor Id" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype("string")
        f_tag = hashlib.sha256(fname.encode("utf-8")).hexdigest()[:8]

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:hofer_2023:{f_tag}:" + row_idx,
                    "dataset_id": "hofer_2023_tofims_pasef",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD038782",
                    "source_record_id": f"{f_tag}:" + prec_id + ":" + row_idx,
                    "source_file": fname,
                    "source_locator": "row=" + row_idx,
                    "sample_id": f"hofer_2023:{donor}:{tissue_raw}:hla{mhc_cls}",
                    "sample_label": f"{donor}_{tissue_raw}_HLA-{mhc_cls}",
                    "condition_id": f"hofer_2023_{cohort}_{donor.lower()}_{tissue_raw.lower()}_hla{mhc_cls}",
                    "control_condition_id": "",
                    "biological_replicate": donor,
                    "technical_replicate": pd.Series(
                        [str(fr) for fr in frac_arr], index=raw.index, dtype="string"
                    ),
                    "run_id": run_id,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "",
                    "source_tissue": tissue,
                    "mhc_class": mhc_cls,
                    "mhc_allele_set": "",
                    "measured_pool": pool,
                    "quantification_method": "DDA_PASEF_PEAKS_MS1_area",
                    "peptide": bare_pep,
                    "peptide_modifications_raw": mods_raw,
                    "parent_protein_raw": parent,
                    "precursor_charge": charges,
                    "quantity_kind": "area",
                    "quantitative_value": area_s,
                    "quantitative_raw": area_s.map(
                        lambda v: f"{v:.6g}" if pd.notna(v) else ""
                    ).astype("string"),
                    "value_status": v_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "ip_antibody": antibody,
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=raw.index, dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=raw.index, dtype="boolean"),
                    "n_supporting_psms": pd.Series(feat_vals, index=raw.index, dtype="Int64"),
                    "retention_time_min": rt_min,
                    "ion_mobility_inv_k0": im_v,
                    "quant_metric": "ms1_area",
                    "quant_evidence_type": "msms_direct",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


_LANNAN_2025_PEAKS_MOD_MAP: dict[tuple[str, str], str] = {
    ("M", "+15.99"): "Oxidation",
    ("W", "+15.99"): "Oxidation",
    ("H", "+15.99"): "Oxidation",
    ("C", "+15.99"): "Oxidation",
    ("C", "+31.99"): "Dioxidation",
    ("C", "+47.98"): "Trioxidation",
    ("C", "+119.00"): "Cysteinyl",
    ("C", "+305.07"): "Glutathione",
    ("C", "-1.01"): "Dehydro",
    ("Q", "-17.03"): "Gln->pyro-Glu",
    ("E", "-18.01"): "Glu->pyro-Glu",
    ("N", "+0.98"): "Deamidated",
    ("Q", "+0.98"): "Deamidated",
    ("W", "+3.99"): "Trp->Kynurenin",
    ("W", "+19.99"): "Trp->Hydroxykynurenin",
}

_LANNAN_2025_PEAKS_MOD_RE = re.compile(r"([A-Z])\(([^)]+)\)")
_LANNAN_2025_ALLELE_RE = re.compile(r"_D(\d{2})(\d{2})(?:-[A-Za-z0-9]+)?_")
_LANNAN_2025_DONOR_RE = re.compile(r"_(\d{5})_")
_LANNAN_2025_BOCO_DOSE_RE = re.compile(r"bococizumab-(\d+)_", re.IGNORECASE)
_LANNAN_2025_SPIKEIN_PEPTIDES: frozenset[str] = frozenset({"DRVYIHPFHL"})
_LANNAN_2025_CANONICAL_AAS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Verified 4-digit donor HLA Class II typing from PMC12365056 Supplementary Table 3 (MOESM2_ESM.pdf).
_LANNAN_2025_MDDC_DONOR_HLA: dict[str, dict[str, tuple[str, ...]]] = {
    "64980": {
        "drb": ("DRB1*03:01", "DRB3*01:01"),
        "dqa1": ("DQA1*05:01",),
        "dqb1": ("DQB1*02:01",),
        "dpa1": ("DPA1*02:01",),
        "dpb1": ("DPB1*01:01",),
    },
    "64983": {
        "drb": ("DRB1*01:01", "DRB1*04:01", "DRB4*01:03"),
        "dqa1": ("DQA1*01:01", "DQA1*03:03"),
        "dqb1": ("DQB1*03:01", "DQB1*05:01"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*03:01", "DPB1*04:01"),
    },
    "64985": {
        "drb": ("DRB1*07:01", "DRB1*15:01", "DRB4*01:01", "DRB5*01:01"),
        "dqa1": ("DQA1*01:02", "DQA1*02:01"),
        "dqb1": ("DQB1*02:02", "DQB1*06:02"),
        "dpa1": ("DPA1*01:03", "DPA1*02:01"),
        "dpb1": ("DPB1*03:01", "DPB1*11:01"),
    },
    "64987": {
        "drb": ("DRB1*07:01", "DRB1*08:01", "DRB4*01:03"),
        "dqa1": ("DQA1*02:01", "DQA1*04:01"),
        "dqb1": ("DQB1*02:02", "DQB1*04:02"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*03:01", "DPB1*04:01"),
    },
    "82278": {
        "drb": ("DRB1*04:07", "DRB1*15:01", "DRB4*01:03", "DRB5*01:01"),
        "dqa1": ("DQA1*01:02", "DQA1*03:03"),
        "dqb1": ("DQB1*03:01", "DQB1*06:02"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*02:01", "DPB1*04:01"),
    },
    "82280": {
        "drb": ("DRB1*04:01", "DRB1*11:01", "DRB3*02:02", "DRB4*01:03"),
        "dqa1": ("DQA1*03:01", "DQA1*05:05"),
        "dqb1": ("DQB1*03:01", "DQB1*03:02"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*04:01", "DPB1*06:01"),
    },
    "82282": {
        "drb": ("DRB1*13:01", "DRB1*13:02", "DRB3*01:01", "DRB3*03:01"),
        "dqa1": ("DQA1*01:02", "DQA1*01:03"),
        "dqb1": ("DQB1*06:03", "DQB1*06:04"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*03:01", "DPB1*04:01"),
    },
    "82284": {
        "drb": ("DRB1*04:04", "DRB1*11:04", "DRB3*02:02", "DRB4*01:03"),
        "dqa1": ("DQA1*03:01", "DQA1*05:05"),
        "dqb1": ("DQB1*03:01", "DQB1*03:02"),
        "dpa1": ("DPA1*01:03", "DPA1*02:01"),
        "dpb1": ("DPB1*04:01", "DPB1*13:01"),
    },
    "91097": {
        "drb": ("DRB1*07:01", "DRB1*15:01", "DRB4*01:03", "DRB5*01:01"),
        "dqa1": ("DQA1*01:02", "DQA1*02:01"),
        "dqb1": ("DQB1*02:02", "DQB1*06:02"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*04:01", "DPB1*04:02"),
    },
    "91368": {
        "drb": ("DRB1*01:01", "DRB1*03:01", "DRB3*01:01"),
        "dqa1": ("DQA1*01:01", "DQA1*05:01"),
        "dqb1": ("DQB1*02:01", "DQB1*05:01"),
        "dpa1": ("DPA1*01:03",),
        "dpb1": ("DPB1*04:01", "DPB1*04:02"),
    },
}


def _lannan_donor_allele_set(donor_id: str, *, pan_hla_ii: bool) -> str:
    typing = _LANNAN_2025_MDDC_DONOR_HLA.get(donor_id)
    if not typing:
        return ""
    alleles: list[str] = [f"HLA-DRA*01:01/{drb}" for drb in typing["drb"]]
    if pan_hla_ii:
        for dqa in typing["dqa1"]:
            for dqb in typing["dqb1"]:
                alleles.append(f"HLA-{dqa}/{dqb}")
        for dpa in typing["dpa1"]:
            for dpb in typing["dpb1"]:
                alleles.append(f"HLA-{dpa}/{dpb}")
    return ";".join(alleles)


def _lannan_peaks_peptide_to_proforma(raw_pep: str) -> tuple[str, str]:
    """Strip PEAKS flanking residues and map verified variable PTMs to ProForma 2.0."""
    s = str(raw_pep or "").strip()
    if len(s) >= 2 and s[1] == ".":
        s = s[2:]
    if len(s) >= 2 and s[-2] == ".":
        s = s[:-2]
    if not s:
        return "", ""

    def _repl(match: re.Match[str]) -> str:
        aa, delta = match.group(1), match.group(2).strip()
        name = _LANNAN_2025_PEAKS_MOD_MAP.get((aa, delta))
        return f"{aa}[{name}]" if name else f"{aa}[{delta}]"

    proforma = _LANNAN_2025_PEAKS_MOD_RE.sub(_repl, s)
    bare = _NON_AA_RE.sub("", _LANNAN_2025_PEAKS_MOD_RE.sub(r"\1", s).upper())
    return bare, proforma


def _lannan_infer_test_article(fname: str, run_id: str) -> tuple[str, str]:
    """Return ``(test_article_slug, dose_ug_ml_or_empty)`` for a Lannan 2025 run."""
    low = run_id.lower()
    m_dose = _LANNAN_2025_BOCO_DOSE_RE.search(run_id)
    if m_dose:
        return "bococizumab", m_dose.group(1)
    if "3015014" in low or "frovocimab" in low:
        return "frovocimab", ""
    if "alirocumab" in low:
        return "alirocumab", ""
    if "bococizumab" in low:
        return "bococizumab", ""
    if "evolocumab" in low:
        return "evolocumab", ""
    if "adalimumab" in low:
        return "adalimumab", ""
    if "golimumab" in low:
        return "golimumab", ""
    if "atr-107" in low or "atr107" in fname.lower() or "il21r" in low or "il-21r" in low:
        return "atr107", ""
    return "unspecified", ""


def _lannan_accession_priority(acc: str, is_top: bool) -> tuple[int, int, str]:
    acc_s = str(acc or "").strip()
    top_rank = 0 if is_top else 1
    up = acc_s.upper()
    if up.endswith("_HUMAN") or (
        "|" not in acc_s and not up.endswith(("_BOVIN", "_MOUSE", "_RABIT", "_CAPHI"))
    ):
        sp_rank = 0
    elif up.endswith("_BOVIN"):
        sp_rank = 2
    else:
        sp_rank = 1
    return (top_rank, sp_rank, acc_s)


def parse_lannan_2025_monoallelic_hladr(source_dir: str | Path) -> pd.DataFrame:
    """Parse Lannan & Siegel 2025 (PMID 40830406 / MSV000094594) PEAKS HLA-II CSVs (#1717)."""
    root = Path(source_dir)
    csv_files = sorted(
        p for p in root.glob("*.csv") if p.is_file() and "protein-peptides" in p.name.lower()
    )
    if not csv_files:
        raise FileNotFoundError(f"No Lannan 2025 PEAKS protein-peptides CSVs found under {root}")

    reg = load_quantitative_ms_registry().get("lannan_2025_monoallelic_hladr", {})
    pmid = int(reg.get("pmid", 40830406))
    study_label = str(
        reg.get("study_label")
        or "Lannan & Siegel 2025 — 15 monoallelic HLA-DRB1 Raji B-cell & matched donor moDC MAPPs (MSV000094594)"
    )
    conflict_note = str(reg.get("source_conflict_note") or "").strip()

    parts: list[pd.DataFrame] = []
    for csv_path in csv_files:
        fname = csv_path.name
        low_fn = fname.lower()
        is_dc_dr = "dc-dr" in low_fn
        is_dc_pan = "dc-pan" in low_fn
        is_dc = is_dc_dr or is_dc_pan

        df = pd.read_csv(csv_path, low_memory=False)
        if df.empty or "Peptide" not in df.columns:
            continue

        area_cols = [c for c in df.columns if str(c).startswith("Area ")]
        if not area_cols:
            continue

        # Strip flanking residues, convert PEAKS PTMs to ProForma 2.0, filter spike-ins / short seqs.
        parsed_peps = [
            _lannan_peaks_peptide_to_proforma(str(v))
            for v in df["Peptide"].astype("string").fillna("").tolist()
        ]
        bare_list = [p[0] for p in parsed_peps]
        pf_list = [p[1] for p in parsed_peps]
        keep_mask = [
            len(b) >= 7
            and b not in _LANNAN_2025_SPIKEIN_PEPTIDES
            and not bool(set(b) - _LANNAN_2025_CANONICAL_AAS)
            for b in bare_list
        ]
        if not any(keep_mask):
            continue

        work = df.loc[keep_mask].copy().reset_index(drop=True)
        work["_bare_pep"] = [b for b, ok in zip(bare_list, keep_mask, strict=True) if ok]
        work["_proforma"] = [pf for pf, ok in zip(pf_list, keep_mask, strict=True) if ok]

        # Deduplicate PEAKS homolog protein-group rows by exact modified peptide sequence:
        # prioritize Top=True and human/test-article accessions, join all distinct parent accessions.
        acc_vals = (
            work["Accession"].astype("string").fillna("").tolist()
            if "Accession" in work.columns
            else [""] * len(work)
        )
        top_vals = (
            work["Top"].astype("string").fillna("").str.lower().eq("true").tolist()
            if "Top" in work.columns
            else [False] * len(work)
        )
        work["_prio"] = [
            _lannan_accession_priority(a, t) for a, t in zip(acc_vals, top_vals, strict=True)
        ]
        work = work.sort_values("_prio", kind="mergesort").reset_index(drop=True)

        # Build deduplicated parent accession map per modified peptide sequence.
        parent_map: dict[str, list[str]] = {}
        for pf_key, acc_raw in zip(
            work["_proforma"].tolist(),
            work["Accession"].astype("string").fillna("").tolist()
            if "Accession" in work.columns
            else [""] * len(work),
            strict=True,
        ):
            acc_s = str(acc_raw).strip()
            bucket = parent_map.setdefault(pf_key, [])
            if acc_s and acc_s not in bucket:
                bucket.append(acc_s)

        dedup = work.drop_duplicates(subset=["_proforma"], keep="first").reset_index(drop=True)
        dedup_bare = dedup["_bare_pep"].astype("string").tolist()
        dedup_pf = dedup["_proforma"].astype("string").tolist()
        dedup_mods = [pf if "[" in pf else "" for pf in dedup_pf]
        dedup_parents = [";".join(parent_map.get(pf, [])) for pf in dedup_pf]
        src_stems = (
            dedup["Source File"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.replace(r"\.raw$", "", regex=True)
            .tolist()
            if "Source File" in dedup.columns
            else [""] * len(dedup)
        )
        rt_arr = (
            pd.to_numeric(dedup["RT"], errors="coerce").to_numpy(dtype="float64")
            if "RT" in dedup.columns
            else np.full(len(dedup), np.nan, dtype="float64")
        )
        z_arr = (
            pd.to_numeric(dedup["z"], errors="coerce").to_numpy(dtype="float64")
            if "z" in dedup.columns
            else np.full(len(dedup), np.nan, dtype="float64")
        )
        cohort_slug = re.sub(r"[^a-z0-9]+", "_", csv_path.stem.lower()).strip("_")

        for area_col in area_cols:
            run_id = str(area_col)[5:].strip()
            spec_col = f"#Spec {run_id}"
            area_vals = pd.to_numeric(dedup[area_col], errors="coerce").to_numpy(dtype="float64")
            if spec_col in dedup.columns:
                spec_vals = (
                    pd.to_numeric(dedup[spec_col], errors="coerce")
                    .fillna(0)
                    .to_numpy(dtype="int64")
                )
            else:
                spec_vals = np.zeros(len(dedup), dtype="int64")

            has_area = np.isfinite(area_vals) & (area_vals > 0.0)
            has_spec = spec_vals > 0
            keep_idx = np.flatnonzero(has_area | has_spec)
            if len(keep_idx) == 0:
                continue

            drug_slug, dose_ug_ml = _lannan_infer_test_article(fname, run_id)
            if is_dc:
                m_donor = _LANNAN_2025_DONOR_RE.search(run_id)
                donor_id = m_donor.group(1) if m_donor else run_id
                alleles = _lannan_donor_allele_set(donor_id, pan_hla_ii=is_dc_pan)
                pool = "mddc_pan_hla_ii_elution" if is_dc_pan else "mddc_hla_dr_elution"
                antibody = "Tu39" if is_dc_pan else "L243"
                cell_line = ""
                tissue = "Monocyte-derived dendritic cell"
                mhc_construct = "native_endogenous"
                ip_tag = "pan_hlaii" if is_dc_pan else "hladr"
                cond_id = f"mddc_{donor_id}_{ip_tag}_{drug_slug}"
                sample_lbl = f"moDC donor {donor_id} ({antibody}, {drug_slug})"
                pert_target = drug_slug if drug_slug != "unspecified" else ""
                pert_mode = "drug" if pert_target else "none"
            else:
                m_al = _LANNAN_2025_ALLELE_RE.search(run_id)
                if not m_al:
                    continue
                aa, bb = m_al.group(1), m_al.group(2)
                alleles = f"HLA-DRA*01:01/DRB1*{aa}:{bb}"
                pool = "hla_class_ii_elution"
                antibody = "L243"
                cell_line = "Raji"
                tissue = "B-cell"
                mhc_construct = "mhc_transfectant"
                dose_suffix = f"_{dose_ug_ml}ugml" if dose_ug_ml else ""
                cond_id = f"raji_17g10_drb1_{aa}_{bb}_{drug_slug}{dose_suffix}"
                dose_lbl = f" {dose_ug_ml} ug/mL" if dose_ug_ml else ""
                sample_lbl = f"Raji-17g10 HLA-DRB1*{aa}:{bb} ({drug_slug}{dose_lbl})"
                pert_target = drug_slug if drug_slug != "unspecified" else ""
                pert_mode = "drug" if pert_target else "none"

            sample_id_val = f"lannan2025:{cohort_slug}:{run_id}"
            idx_list = keep_idx.tolist()
            n_keep = len(idx_list)
            row_idx = pd.Series(np.arange(1, n_keep + 1), dtype="string")

            out_area = [float(area_vals[k]) if has_area[k] else np.nan for k in idx_list]
            out_raw = [f"{area_vals[k]:.6g}" if has_area[k] else "" for k in idx_list]
            out_status = ["observed" if has_area[k] else "missing" for k in idx_list]
            out_ev = ["msms" if has_spec[k] else "match_between_runs" for k in idx_list]
            out_qev = ["msms_direct" if has_spec[k] else "mbr_transfer" for k in idx_list]
            out_mbr = [bool(not has_spec[k]) for k in idx_list]
            out_psms = [int(spec_vals[k]) if has_spec[k] else pd.NA for k in idx_list]
            out_rt = [
                float(rt_arr[k]) if src_stems[k] == run_id and np.isfinite(rt_arr[k]) else np.nan
                for k in idx_list
            ]
            out_z = [
                str(round(float(z_arr[k])))
                if src_stems[k] == run_id and np.isfinite(z_arr[k]) and z_arr[k] >= 1
                else ""
                for k in idx_list
            ]

            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:lannan2025:{cohort_slug}:{run_id}:" + row_idx,
                        "dataset_id": "lannan_2025_monoallelic_hladr",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "MSV000094594;PMC12365056",
                        "source_record_id": f"{fname}:{run_id}:" + row_idx,
                        "source_file": fname,
                        "source_locator": f"file={fname};col={area_col}",
                        "sample_id": sample_id_val,
                        "sample_label": sample_lbl,
                        "condition_id": cond_id,
                        "control_condition_id": "",
                        "biological_replicate": "",
                        "technical_replicate": "",
                        "run_id": run_id,
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": cell_line,
                        "source_tissue": tissue,
                        "mhc_class": "II",
                        "mhc_allele_set": alleles,
                        "mhc_construct": mhc_construct,
                        "measured_pool": pool,
                        "quantification_method": "DDA_PEAKS_MS1_area",
                        "peptide": [dedup_bare[k] for k in idx_list],
                        "peptide_modifications_raw": [dedup_mods[k] for k in idx_list],
                        "parent_protein_raw": [dedup_parents[k] for k in idx_list],
                        "precursor_charge": out_z,
                        "quantity_kind": "area",
                        "quantitative_value": pd.Series(out_area, dtype="float64"),
                        "quantitative_raw": pd.Series(out_raw, dtype="string"),
                        "value_status": pd.Series(out_status, dtype="string"),
                        "measurement_unit": "peak_area",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": "admitted",
                        "source_conflict_note": conflict_note,
                        "ip_antibody": antibody,
                        "instrument": "Orbitrap Fusion Lumos",
                        "fragmentation": "EThcD",
                        "acquisition_mode": "DDA",
                        "alkylation_state": "open_cysteinylation",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": "acid_elution_ip",
                        "search_engine": "PEAKS Online X v1.5",
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": pert_target,
                        "perturbation_mode": pert_mode,
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=range(n_keep), dtype="boolean"),
                        "is_match_between_runs": pd.Series(out_mbr, dtype="boolean"),
                        "ms_id_evidence": pd.Series(out_ev, dtype="string"),
                        "n_supporting_psms": pd.Series(out_psms, dtype="Int64"),
                        "retention_time_min": pd.Series(out_rt, dtype="float64"),
                        "quant_metric": "ms1_area",
                        "quant_evidence_type": pd.Series(out_qev, dtype="string"),
                    }
                )
            )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


_MHC1_TIP_A375_HLA1 = "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01"
_MHC1_TIP_JY_HLA1 = "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"
_UORF_2025_CELL_LINE_META: dict[str, tuple[str, str, str, str]] = {
    # filename -> (slug, cell_line_name, source_tissue, mhc_allele_set)
    "231_uORFs_PTX_all-reps_directDIA_generic-uORF-DB_Report_immunopeptidomics_v2_Pivot.xls": (
        "mdamb231",
        "MDA-MB-231",
        "Breast carcinoma",
        "HLA-A*02:01;HLA-A*02:17;HLA-B*40:02;HLA-B*41:01;HLA-C*02:02",
    ),
    "159_uORFs_PTX_all-reps_directDIA_generic-uORF-DB_Report_immunopeptidomics_v2_Pivot.xls": (
        "sum159pt",
        "SUM-159PT",
        "Breast carcinoma",
        "HLA-A*02:01;HLA-A*24:02;HLA-B*15:01;HLA-B*51:01;HLA-C*03:03;HLA-C*15:02",
    ),
    "U2OS_uORFs_PTX_all-reps_directDIA_generic-uORF-DB_Report_immunopeptidomics_v2_Pivot.xls": (
        "u2os",
        "U-2 OS",
        "Osteosarcoma",
        "HLA-A*02:01;HLA-A*32:01;HLA-B*44:02;HLA-C*05:01;HLA-C*07:04",
    ),
}
_H1048_HLA1 = "HLA-A*23:01;HLA-A*68:02;HLA-B*53:01;HLA-C*04:01;HLA-C*06:02"
_HELA_HLA1 = "HLA-A*68:02;HLA-B*15:03;HLA-C*12:03"
# Verified 4-digit melanoma patient HLA-A/B/C genotypes from PMC13813490 Table 1 (#1848).
_MELANOMA_2026_PATIENT_META: dict[int, tuple[str, str]] = {
    1: ("27704", "HLA-A*30:04;HLA-A*01:02;HLA-B*18:03;HLA-B*08:01;HLA-C*07:01;HLA-C*12:12"),
    2: ("47429", "HLA-A*01:01;HLA-A*02:05;HLA-B*08:01;HLA-B*45:01;HLA-C*06:02;HLA-C*07:01"),
    3: ("48354", "HLA-A*02:13;HLA-A*68:01;HLA-B*40:01;HLA-B*49:01;HLA-C*03:04;HLA-C*06:02"),
    4: ("48625", "HLA-A*03:01;HLA-B*08:01;HLA-B*35:01;HLA-C*04:01"),
    5: ("52534", "HLA-A*01:01;HLA-B*08:01;HLA-B*14:01;HLA-C*07:01;HLA-C*08:15"),
}
_SPECTRONAUT_QTY_COL_RE = re.compile(r"^\[\d+\]\s+(.+?)\.EG\.TotalQuantity \(Settings\)$")
_SPECTRONAUT_RUN_META_RE = re.compile(
    r"^(?P<prefix>[A-Za-z0-9-]+)_(?P<arm>ctrl|PTX|SMG1i)_CV_(?P<cv>-?\d+)_bio(?P<rep>\d+)$",
    re.IGNORECASE,
)


def _diann_parent_protein(df: pd.DataFrame) -> pd.Series:
    prot = (
        df["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    gene = (
        df["Genes"].astype("string").fillna("").str.strip()
        if "Genes" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    return prot.where(gene.eq(""), prot + " (" + gene + ")").where(prot.ne(""), gene)


def _mhc1_tip_diann_run_meta(fname: str, run_stem: str) -> dict[str, str]:
    """Resolve verified experimental metadata for one PXD065279 Orbitrap Astral DIA-NN run."""
    low = run_stem.lower()
    base: dict[str, str] = {
        "cell_line_name": "A-375",
        "source_tissue": "Melanoma",
        "mhc_allele_set": _MHC1_TIP_A375_HLA1,
        "mhc_construct": "native_endogenous",
        "measured_pool": "hla_class_i_mild_acid_elution",
        "extraction_method": "mild_acid_elution",
        "prep_protocol": "mild_acid_surface",
        "ip_antibody": "none",
        "search_engine": "DIA-NN 2.0",
        "condition_id": "",
        "control_condition_id": "",
        "contrast_group_id": "",
        "biological_replicate": "",
        "perturbation_target": "",
        "perturbation_mode": "none",
        "absent_machinery": "",
        "sample_label": run_stem,
    }
    if fname.startswith("MB_41_"):
        m = re.search(r"MB_41_(mhc1IP|mhc1tip)_(\d+[KM])_(\d+)$", run_stem, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unexpected MB_41 run column {run_stem!r}")
        meth, dose, rep = m.group(1).lower(), m.group(2).upper(), m.group(3)
        base["biological_replicate"] = rep
        base["contrast_group_id"] = f"mhc1_tip_mb41_ip_vs_mae_{dose.lower()}"
        if meth == "mhc1ip":
            base["measured_pool"] = "hla_class_i_elution"
            base["extraction_method"] = "whole_cell_ip"
            base["prep_protocol"] = "acid_elution_ip"
            base["ip_antibody"] = "W6/32"
            base["condition_id"] = f"mhc1_tip_mb41_a375_ip_{dose.lower()}"
            base["sample_label"] = f"A-375 W6/32 IP {dose} rep {rep} (Astral nDIA)"
        else:
            base["condition_id"] = f"mhc1_tip_mb41_a375_mae_{dose.lower()}"
            base["control_condition_id"] = f"mhc1_tip_mb41_a375_ip_{dose.lower()}"
            base["sample_label"] = f"A-375 MHC1-TIP MAE {dose} rep {rep} (Astral nDIA)"
        return base

    if fname.startswith("MB_43_"):
        m = re.search(r"MB_43_(ctrl|\d+ng)$", run_stem, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unexpected MB_43 DIA run column {run_stem!r}")
        tok = m.group(1).lower()
        dose = "0ng" if tok == "ctrl" else tok
        base["condition_id"] = f"mhc1_tip_mb43_a375_ndia_ifng_{dose}"
        base["control_condition_id"] = "" if dose == "0ng" else "mhc1_tip_mb43_a375_ndia_ifng_0ng"
        base["contrast_group_id"] = f"mhc1_tip_mb43_a375_ifng_{dose}_ndia_vs_dda"
        base["perturbation_target"] = "" if dose == "0ng" else "IFNG"
        base["perturbation_mode"] = "none" if dose == "0ng" else "cytokine"
        # Source-verified acquisition-agnostic pairing label matching MB_43 DDA per dose (#1852)
        base["sample_label"] = f"A-375 MHC1-TIP IFNg {dose}"
        return base

    if fname.startswith("MB_39_"):
        m = re.search(r"(ctrl|tgfb)_(\d+)$", low)
        if not m:
            raise ValueError(f"Unexpected MB_39 run column {run_stem!r}")
        arm, rep = m.group(1), m.group(2)
        base["biological_replicate"] = rep
        base["contrast_group_id"] = "mhc1_tip_mb39_a375_tgfb"
        if arm == "ctrl":
            base["condition_id"] = "mhc1_tip_mb39_a375_ctrl"
            base["sample_label"] = f"A-375 MHC1-TIP ctrl rep {rep} (Astral nDIA)"
        else:
            base["condition_id"] = "mhc1_tip_mb39_a375_tgfb"
            base["control_condition_id"] = "mhc1_tip_mb39_a375_ctrl"
            base["perturbation_target"] = "TGFB1"
            base["perturbation_mode"] = "cytokine"
            base["sample_label"] = f"A-375 MHC1-TIP TGFb rep {rep} (Astral nDIA)"
        return base

    if fname.startswith("MB_45_"):
        base["contrast_group_id"] = "mhc1_tip_mb45_a375_sequential_mae_ip"
        m_rep = re.search(r"(\d+)$", run_stem)
        rep = m_rep.group(1) if m_rep else ""
        if "ko_ip" in low:
            base["biological_replicate"] = rep
            base["measured_pool"] = "hla_class_i_elution"
            base["extraction_method"] = "whole_cell_ip"
            base["prep_protocol"] = "acid_elution_ip"
            base["ip_antibody"] = "W6/32"
            base["mhc_allele_set"] = ""
            base["mhc_construct"] = "none"
            base["perturbation_target"] = "B2M"
            base["perturbation_mode"] = "knockout"
            base["absent_machinery"] = "B2M"
            base["condition_id"] = "mhc1_tip_mb45_a375_b2m_ko_ip"
            base["control_condition_id"] = "mhc1_tip_mb45_a375_wt_ip"
            base["sample_label"] = f"A-375 B2M-KO W6/32 IP rep {rep} (Astral nDIA)"
            return base
        if "wt_ip_aftermae" in low:
            base["biological_replicate"] = rep
            base["measured_pool"] = "hla_class_i_elution"
            base["extraction_method"] = "whole_cell_ip"
            base["prep_protocol"] = "acid_elution_ip"
            base["ip_antibody"] = "W6/32"
            base["condition_id"] = "mhc1_tip_mb45_a375_wt_ip_after_mae"
            base["control_condition_id"] = "mhc1_tip_mb45_a375_wt_ip"
            base["sample_label"] = f"A-375 WT W6/32 IP after MAE rep {rep} (Astral nDIA)"
            return base
        if "wt_ip" in low:
            base["biological_replicate"] = rep
            base["measured_pool"] = "hla_class_i_elution"
            base["extraction_method"] = "whole_cell_ip"
            base["prep_protocol"] = "acid_elution_ip"
            base["ip_antibody"] = "W6/32"
            base["condition_id"] = "mhc1_tip_mb45_a375_wt_ip"
            base["sample_label"] = f"A-375 WT W6/32 IP rep {rep} (Astral nDIA)"
            return base
        if "mae_wt" in low:
            base["biological_replicate"] = rep
            base["condition_id"] = "mhc1_tip_mb45_a375_wt_mae"
            base["control_condition_id"] = "mhc1_tip_mb45_a375_wt_ip"
            base["sample_label"] = f"A-375 WT MHC1-TIP MAE rep {rep} (Astral nDIA)"
            return base
        raise ValueError(f"Unexpected MB_45 run column {run_stem!r}")

    if fname.startswith("MB_46_"):
        m = re.search(r"PDTF(\d+)$", run_stem, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unexpected MB_46 DIA run column {run_stem!r}")
        num = m.group(1)
        base["cell_line_name"] = ""
        base["source_tissue"] = "Tumor fragment"
        base["mhc_allele_set"] = ""
        base["search_engine"] = "MSFragger-DIA;MSBooster;DIA-NN 1.8.2"
        base["condition_id"] = "mhc1_tip_mb46_pdtf_direct_dia"
        base["biological_replicate"] = f"PDTF{num}"
        base["contrast_group_id"] = f"mhc1_tip_mb46_pdtf{num}_ndia_vs_dda"
        # Source-verified acquisition-agnostic pairing label matching MB_46 DDA per fragment (#1852)
        base["sample_label"] = f"PDTF{num} MHC1-TIP"
        return base

    raise ValueError(f"Unhandled PXD065279 DIA-NN file {fname!r}")


def _mhc1_tip_fragpipe_sample_meta(fname: str, sample_tok: str) -> dict[str, str]:
    """Resolve verified experimental metadata for one PXD065279 Exploris 480 FragPipe DDA sample."""
    base: dict[str, str] = {
        "cell_line_name": "A-375",
        "source_tissue": "Melanoma",
        "mhc_allele_set": _MHC1_TIP_A375_HLA1,
        "mhc_construct": "native_endogenous",
        "measured_pool": "hla_class_i_mild_acid_elution",
        "extraction_method": "mild_acid_elution",
        "prep_protocol": "mild_acid_surface",
        "ip_antibody": "none",
        "condition_id": "",
        "control_condition_id": "",
        "contrast_group_id": "",
        "biological_replicate": "",
        "perturbation_target": "",
        "perturbation_mode": "none",
        "absent_machinery": "",
        "sample_label": sample_tok,
    }
    if fname.startswith("MB_30_"):
        base["contrast_group_id"] = "mhc1_tip_mb30_a375_wt_vs_b2m_ko"
        if sample_tok == "WT":
            base["condition_id"] = "mhc1_tip_mb30_a375_wt"
            base["sample_label"] = "A-375 WT MHC1-TIP (Exploris DDA)"
        elif sample_tok == "B2M_KO":
            base["condition_id"] = "mhc1_tip_mb30_a375_b2m_ko"
            base["control_condition_id"] = "mhc1_tip_mb30_a375_wt"
            base["mhc_allele_set"] = ""
            base["mhc_construct"] = "none"
            base["perturbation_target"] = "B2M"
            base["perturbation_mode"] = "knockout"
            base["absent_machinery"] = "B2M"
            base["sample_label"] = "A-375 B2M-KO MHC1-TIP (Exploris DDA)"
        else:
            raise ValueError(f"Unexpected MB_30 sample token {sample_tok!r}")
        return base

    if fname.startswith("MB_43_"):
        m = re.match(r"^ifn_(\d+)$", sample_tok, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unexpected MB_43 DDA sample token {sample_tok!r}")
        dose = m.group(1)
        base["condition_id"] = f"mhc1_tip_mb43_a375_dda_ifng_{dose}ng"
        base["control_condition_id"] = "" if dose == "0" else "mhc1_tip_mb43_a375_dda_ifng_0ng"
        base["contrast_group_id"] = f"mhc1_tip_mb43_a375_ifng_{dose}ng_ndia_vs_dda"
        base["perturbation_target"] = "" if dose == "0" else "IFNG"
        base["perturbation_mode"] = "none" if dose == "0" else "cytokine"
        # Source-verified acquisition-agnostic pairing label matching MB_43 Astral nDIA per dose (#1852)
        base["sample_label"] = f"A-375 MHC1-TIP IFNg {dose}ng"
        return base

    if fname.startswith("MB_46_"):
        base["cell_line_name"] = ""
        base["source_tissue"] = "Tumor fragment"
        base["mhc_allele_set"] = ""
        base["condition_id"] = "mhc1_tip_mb46_pdtf_dda"
        base["biological_replicate"] = f"PDTF{sample_tok}"
        base["contrast_group_id"] = f"mhc1_tip_mb46_pdtf{sample_tok}_ndia_vs_dda"
        # Source-verified acquisition-agnostic pairing label matching MB_46 Astral directDIA (#1852)
        base["sample_label"] = f"PDTF{sample_tok} MHC1-TIP"
        return base

    if fname.startswith("MB_49_"):
        m = re.match(r"^([0-9]+[a-z]+)_(ctrl|ifng)_(\d+)$", sample_tok, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unexpected MB_49 PDO sample token {sample_tok!r}")
        pdo_code, arm, rep = m.group(1).lower(), m.group(2).lower(), m.group(3)
        base["cell_line_name"] = ""
        base["source_tissue"] = "Colorectal cancer organoid"
        base["mhc_allele_set"] = ""
        base["biological_replicate"] = f"{pdo_code}_rep{rep}"
        base["condition_id"] = f"mhc1_tip_mb49_pdo_{pdo_code}_{arm}"
        base["control_condition_id"] = "" if arm == "ctrl" else f"mhc1_tip_mb49_pdo_{pdo_code}_ctrl"
        base["contrast_group_id"] = f"mhc1_tip_mb49_pdo_{pdo_code}_ifng"
        base["perturbation_target"] = "" if arm == "ctrl" else "IFNG"
        base["perturbation_mode"] = "none" if arm == "ctrl" else "cytokine"
        base["sample_label"] = f"CRC PDO {pdo_code} {arm} rep {rep} MHC1-TIP (Exploris DDA)"
        return base

    if fname.startswith("MB_60_"):
        base["cell_line_name"] = "JY"
        base["source_tissue"] = "B-cell"
        base["mhc_allele_set"] = _MHC1_TIP_JY_HLA1
        base["condition_id"] = "mhc1_tip_mb60_jy_dda"
        base["sample_label"] = "JY MHC1-TIP (Exploris DDA)"
        return base

    raise ValueError(f"Unhandled PXD065279 FragPipe DDA file {fname!r}")


def parse_mhc1_tip_2026_astral_mae(source_dir: str | Path) -> pd.DataFrame:
    """Parse Bhattacharjee 2026 (PMID 41571884 / PXD065279) Orbitrap Astral nDIA & Exploris DDA tables (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("mhc1_tip_2026_astral_mae", {})
    pmid = int(reg.get("pmid", 41571884))
    study_label = str(
        reg.get("study_label")
        or "Bhattacharjee 2026 — MHC1-TIP mild acid elution vs W6/32 IP Orbitrap Astral nDIA & Exploris DDA (PXD065279)"
    )

    diann_files = (
        "MB_41_IP_vs_MHC1-TIP_DIANN_report.pr_matrix.tsv",
        "MB_43_IFNg_A375_DIANN_report.pr_matrix.tsv",
        "MB_39_TGFb_immunopeptidomes_DIANN_report.pr_matrix.tsv",
        "MB_45_A375_MHC1-TIP_IP_after_mild_acid_DIANN_report.pr_matrix.tsv",
        "MB_46_TumourFragments_immunopeptidomes_directDIA_report.pr_matrix.tsv",
    )
    fragpipe_files = (
        "MB_30_A375_WT_and_B2M-KO_MHC1-TIP_fragpipe_combined_peptide.tsv",
        "MB_43_IFNg_A375_DDA_combined_peptide.tsv",
        "MB_46_TumourFragments_immunopeptidomes_DDA_fragpipe_combined_peptide.tsv",
        "MB_49_PDO_immunopeptidomes_DDA_fragpipe_combined_peptide.tsv",
        "MB_60_JY_DDA_combined_peptide.tsv",
    )

    parts: list[pd.DataFrame] = []

    for fname in diann_files:
        fpath = root / fname
        if not fpath.is_file():
            continue
        df = pd.read_csv(fpath, sep="\t", low_memory=False)
        if df.empty or "Stripped.Sequence" not in df.columns:
            continue
        if "Protein.Ids" in df.columns:
            pids = df["Protein.Ids"].astype("string").fillna("")
            df = df.loc[~pids.str.startswith("rev_")].copy()
        pep = (
            df["Stripped.Sequence"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = pep.str.len().ge(5)
        df = df.loc[valid].reset_index(drop=True)
        pep = pep.loc[valid].reset_index(drop=True)
        if df.empty:
            continue

        mod_seq = (
            df["Modified.Sequence"].astype("string").fillna("").str.strip()
            if "Modified.Sequence" in df.columns
            else pep
        )
        mods_raw = mod_seq.where(mod_seq.ne(pep), "")
        charge = (
            pd.to_numeric(df["Precursor.Charge"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("")
            if "Precursor.Charge" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        parent = _diann_parent_protein(df)
        row_nums = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
        f_tag = re.sub(r"[^a-z0-9]+", "_", fpath.stem.lower()).strip("_")

        run_cols = [c for c in df.columns if str(c).lower().endswith(".raw")]
        for col in run_cols:
            run_stem = str(col).replace("\\", "/").rsplit("/", 1)[-1]
            run_stem = re.sub(r"\.raw$", "", run_stem, flags=re.IGNORECASE)
            vals = pd.to_numeric(df[col], errors="coerce").astype("float64")
            vals_arr = vals.to_numpy(dtype=np.float64, na_value=np.nan)
            obs = vals.notna() & np.isfinite(vals_arr) & vals.gt(0.0)
            if not bool(obs.any()):
                continue
            meta = _mhc1_tip_diann_run_meta(fname, run_stem)
            idx = df.index[obs]
            n_obs = len(idx)
            sub_rows = row_nums.loc[idx].reset_index(drop=True)
            sub_vals = vals.loc[idx].reset_index(drop=True)
            is_direct = fname.startswith("MB_46_")
            is_mbr_off = fname.startswith("MB_41_")
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:mhc1_tip:{f_tag}:{run_stem}:" + sub_rows,
                        "dataset_id": "mhc1_tip_2026_astral_mae",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD065279;PMC12923572",
                        "source_record_id": f"{fname}:{run_stem}:" + sub_rows,
                        "source_file": fname,
                        "source_locator": f"file={fname};run={run_stem};row=" + sub_rows,
                        "sample_id": f"mhc1_tip:ndia:{run_stem}",
                        "sample_label": meta["sample_label"],
                        "condition_id": meta["condition_id"],
                        "control_condition_id": meta["control_condition_id"],
                        "contrast_group_id": meta["contrast_group_id"],
                        "biological_replicate": meta["biological_replicate"],
                        "technical_replicate": "",
                        "run_id": run_stem,
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": meta["cell_line_name"],
                        "source_tissue": meta["source_tissue"],
                        "mhc_class": "I",
                        "mhc_allele_set": meta["mhc_allele_set"],
                        "mhc_construct": meta["mhc_construct"],
                        "measured_pool": meta["measured_pool"],
                        "extraction_method": meta["extraction_method"],
                        "quantification_method": (
                            "nDIA_MSFraggerDIA_DIANN_precursor_quantity"
                            if is_direct
                            else "nDIA_DIANN_precursor_quantity"
                        ),
                        "peptide": pep.loc[idx].reset_index(drop=True),
                        "peptide_modifications_raw": mods_raw.loc[idx].reset_index(drop=True),
                        "parent_protein_raw": parent.loc[idx].reset_index(drop=True),
                        "precursor_charge": charge.loc[idx].reset_index(drop=True),
                        "quantity_kind": "intensity",
                        "quantitative_value": sub_vals,
                        "quantitative_raw": sub_vals.map(lambda v: f"{v:.6g}").astype("string"),
                        "value_status": "observed",
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": "admitted",
                        "source_conflict_note": "",
                        "instrument": "Orbitrap Astral",
                        "fragmentation": "HCD",
                        "acquisition_mode": "narrow-window DIA",
                        "alkylation_state": "mixed",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": meta["prep_protocol"],
                        "ip_antibody": meta["ip_antibody"],
                        "search_engine": meta["search_engine"],
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": meta["perturbation_target"],
                        "perturbation_mode": meta["perturbation_mode"],
                        "absent_machinery": meta["absent_machinery"],
                        "ms_id_evidence": "msms",
                        "quantification_level": "precursor",
                        "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                        "is_match_between_runs": pd.Series(
                            False if is_mbr_off else pd.NA,
                            index=range(n_obs),
                            dtype="boolean",
                        ),
                        "quant_metric": "dia_precursor_quantity",
                        "quant_evidence_type": "dia_library_match",
                    }
                )
            )

    for fname in fragpipe_files:
        fpath = root / fname
        if not fpath.is_file():
            continue
        df = pd.read_csv(fpath, sep="\t", low_memory=False)
        if df.empty or "Peptide Sequence" not in df.columns:
            continue
        if "Protein" in df.columns:
            prots = df["Protein"].astype("string").fillna("")
            df = df.loc[~prots.str.startswith("rev_")].copy()
        pep = (
            df["Peptide Sequence"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = pep.str.len().ge(5)
        df = df.loc[valid].reset_index(drop=True)
        pep = pep.loc[valid].reset_index(drop=True)
        if df.empty:
            continue

        prot_id = (
            df["Protein ID"].astype("string").fillna("").str.strip()
            if "Protein ID" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        gene = (
            df["Gene"].astype("string").fillna("").str.strip()
            if "Gene" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        parent = prot_id.where(gene.eq(""), prot_id + " (" + gene + ")").where(prot_id.ne(""), gene)
        charges = (
            df["Charges"].astype("string").fillna("").str.strip()
            if "Charges" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        row_nums = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")
        f_tag = re.sub(r"[^a-z0-9]+", "_", fpath.stem.lower()).strip("_")

        mt_cols = [c for c in df.columns if c.endswith(" Match Type")]
        for mt_col in mt_cols:
            sample_tok = mt_col[: -len(" Match Type")].strip()
            int_col = f"{sample_tok} Intensity"
            sc_col = f"{sample_tok} Spectral Count"
            if int_col not in df.columns:
                continue
            mt_vals = df[mt_col].astype("string").fillna("").str.strip()
            matched = mt_vals.isin(["MS/MS", "MBR"])
            if not bool(matched.any()):
                continue
            meta = _mhc1_tip_fragpipe_sample_meta(fname, sample_tok)
            idx = df.index[matched]
            n_obs = len(idx)
            sub_rows = row_nums.loc[idx].reset_index(drop=True)
            sub_mt = mt_vals.loc[idx].reset_index(drop=True)
            is_mbr = sub_mt.eq("MBR").astype("boolean")
            raw_int = df.loc[idx, int_col].reset_index(drop=True)
            val_int = pd.to_numeric(raw_int, errors="coerce").astype("float64")
            st_int = pd.Series("observed", index=val_int.index, dtype="string")
            st_int = st_int.where(val_int.notna(), "missing")
            st_int = st_int.where(~val_int.eq(0.0), "zero_reported")
            psms = (
                pd.to_numeric(df.loc[idx, sc_col], errors="coerce")
                .astype("Int64")
                .reset_index(drop=True)
                if sc_col in df.columns
                else pd.Series(pd.NA, index=range(n_obs), dtype="Int64")
            )
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:mhc1_tip:{f_tag}:{sample_tok}:" + sub_rows,
                        "dataset_id": "mhc1_tip_2026_astral_mae",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD065279;PMC12923572",
                        "source_record_id": f"{fname}:{sample_tok}:" + sub_rows,
                        "source_file": fname,
                        "source_locator": f"file={fname};sample={sample_tok};row=" + sub_rows,
                        "sample_id": f"mhc1_tip:dda:{f_tag}:{sample_tok}",
                        "sample_label": meta["sample_label"],
                        "condition_id": meta["condition_id"],
                        "control_condition_id": meta["control_condition_id"],
                        "contrast_group_id": meta["contrast_group_id"],
                        "biological_replicate": meta["biological_replicate"],
                        "technical_replicate": "",
                        "run_id": f"{f_tag}:{sample_tok}",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": meta["cell_line_name"],
                        "source_tissue": meta["source_tissue"],
                        "mhc_class": "I",
                        "mhc_allele_set": meta["mhc_allele_set"],
                        "mhc_construct": meta["mhc_construct"],
                        "measured_pool": meta["measured_pool"],
                        "extraction_method": meta["extraction_method"],
                        "quantification_method": "DDA_FragPipe_IonQuant_MS1_intensity",
                        "peptide": pep.loc[idx].reset_index(drop=True),
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": parent.loc[idx].reset_index(drop=True),
                        "precursor_charge": charges.loc[idx].reset_index(drop=True),
                        "quantity_kind": "intensity",
                        "quantitative_value": val_int,
                        "quantitative_raw": raw_int.astype("string").fillna(""),
                        "value_status": st_int,
                        "measurement_unit": "arbitrary_intensity",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": "admitted",
                        "source_conflict_note": "",
                        "instrument": "Orbitrap Exploris 480",
                        "fragmentation": "HCD",
                        "acquisition_mode": "DDA",
                        "alkylation_state": "mixed",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": meta["prep_protocol"],
                        "ip_antibody": meta["ip_antibody"],
                        "search_engine": "FragPipe 22.0 (MSFragger + MSBooster + IonQuant)",
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": meta["perturbation_target"],
                        "perturbation_mode": meta["perturbation_mode"],
                        "absent_machinery": meta["absent_machinery"],
                        "ms_id_evidence": np.where(
                            is_mbr.fillna(False), "match_between_runs", "msms"
                        ),
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                        "is_match_between_runs": is_mbr,
                        "n_supporting_psms": psms,
                        "quant_metric": "ms1_intensity",
                        "quant_evidence_type": np.where(
                            is_mbr.fillna(False), "mbr_transfer", "msms_direct"
                        ),
                    }
                )
            )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_melanoma_2026_astral_shla(source_dir: str | Path) -> pd.DataFrame:
    """Parse Melanoma 2026 (PMID 42901311 / PXD078553) paired tissue vs plasma sHLA Astral nDIA workbook (#1848)."""
    root = Path(source_dir)
    wb_path = root / "Melanoma_plasma_Tissue_complete.xlsx"
    if not wb_path.is_file():
        raise FileNotFoundError(f"Melanoma 2026 Astral sHLA workbook not found: {wb_path}")
    reg = load_quantitative_ms_registry().get("melanoma_2026_astral_shla", {})
    pmid = int(reg.get("pmid", 42901311))
    study_label = str(
        reg.get("study_label")
        or "Melanoma 2026 — Paired tumor mHLA vs pre-surgery plasma sHLA Orbitrap Astral nDIA (PXD078553)"
    )

    xl = pd.ExcelFile(wb_path)
    parts: list[pd.DataFrame] = []
    sheet_re = re.compile(r"^Patient(\d+)_(tissue|plasma)$", re.IGNORECASE)

    for sheet_name in xl.sheet_names:
        m_sh = sheet_re.match(str(sheet_name).strip())
        if not m_sh:
            continue
        patient_num = int(m_sh.group(1))
        compartment = m_sh.group(2).lower()
        if patient_num not in _MELANOMA_2026_PATIENT_META:
            continue
        patient_code, alleles = _MELANOMA_2026_PATIENT_META[patient_num]

        df = pd.read_excel(wb_path, sheet_name=sheet_name)
        if df.empty or "Peptide" not in df.columns:
            continue
        if "Database" in df.columns:
            df = df.loc[
                df["Database"].astype("string").fillna("").str.strip().str.upper().eq("TARGET")
            ].copy()
        if "Found By" in df.columns:
            df = df.loc[
                df["Found By"].astype("string").fillna("").str.strip().eq("DB Search")
            ].copy()
        if df.empty:
            continue

        area_cols = [c for c in df.columns if str(c).startswith("Area")]
        if not area_cols:
            continue
        area_col = area_cols[0]

        pep = (
            df["Peptide"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = pep.str.len().ge(5)
        df = df.loc[valid].reset_index(drop=True)
        pep = pep.loc[valid].reset_index(drop=True)
        if df.empty:
            continue

        ptm_sum = (
            df["PTM"].astype("string").fillna("").str.strip()
            if "PTM" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        tag_seq = (
            df["tag(>=0.0%)"].astype("string").fillna("").str.strip()
            if "tag(>=0.0%)" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        has_ptm_m = ptm_sum.ne("") | (tag_seq.ne("") & tag_seq.ne(pep))
        both_ptm = ptm_sum.ne("") & tag_seq.ne("")
        mods_nonempty = tag_seq.where(tag_seq.ne(""), ptm_sum).where(
            ~both_ptm, ptm_sum + " | " + tag_seq
        )
        mods_raw = pd.Series("", index=df.index, dtype="string").where(~has_ptm_m, mods_nonempty)

        charge = (
            pd.to_numeric(df["z"], errors="coerce").astype("Int64").astype("string").fillna("")
            if "z" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        area_val = pd.to_numeric(df[area_col], errors="coerce").astype("float64")
        rt_min = (
            pd.to_numeric(df["RT"], errors="coerce").astype("float64")
            if "RT" in df.columns
            else pd.Series(np.nan, index=df.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        acc = (
            df["Accession"].astype("string").fillna("").str.strip()
            if "Accession" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        gene = (
            df["Gene"].astype("string").fillna("").str.strip()
            if "Gene" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        parent = acc.where(gene.eq(""), acc + " (" + gene + ")").where(acc.ne(""), gene)
        src_file = (
            df["Source File"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.replace(r"\.raw$", "", regex=True)
            if "Source File" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        run_id_val = (
            str(src_file.loc[src_file.ne("")].iloc[0])
            if bool(src_file.ne("").any())
            else f"{patient_code}_{compartment}"
        )

        work = pd.DataFrame(
            {
                "peptide": pep,
                "mods_raw": mods_raw,
                "charge": charge,
                "area": area_val,
                "rt_min": rt_min,
                "parent": parent,
            }
        )
        work = (
            work.sort_values("area", ascending=False, na_position="last")
            .drop_duplicates(subset=["peptide", "mods_raw", "charge"], keep="first")
            .reset_index(drop=True)
        )
        n_obs = len(work)
        row_idx = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        v_status = pd.Series("observed", index=work.index, dtype="string")
        v_status = v_status.where(work["area"].notna(), "missing")
        v_status = v_status.where(~work["area"].eq(0.0), "zero_reported")

        is_plasma = compartment == "plasma"
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:melanoma2026:p{patient_num}:{compartment}:" + row_idx,
                    "dataset_id": "melanoma_2026_astral_shla",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD078553;PMC13813490",
                    "source_record_id": f"{sheet_name}:" + row_idx,
                    "source_file": wb_path.name,
                    "source_locator": f"sheet={sheet_name};col={area_col};row=" + row_idx,
                    "sample_id": f"melanoma2026:p{patient_num}_{patient_code}:{compartment}",
                    "sample_label": (
                        f"Melanoma patient {patient_num} ({patient_code}) pre-surgery plasma sHLA-I"
                        if is_plasma
                        else f"Melanoma patient {patient_num} ({patient_code}) tumor tissue mHLA-I"
                    ),
                    "condition_id": f"melanoma_2026_p{patient_num}_{compartment}",
                    "control_condition_id": (
                        f"melanoma_2026_p{patient_num}_tissue" if is_plasma else ""
                    ),
                    "contrast_group_id": f"melanoma_2026_p{patient_num}_tissue_vs_shla",
                    "biological_replicate": f"patient_{patient_num}_{patient_code}",
                    "technical_replicate": "",
                    "run_id": run_id_val,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "",
                    "source_tissue": "Plasma" if is_plasma else "Melanoma",
                    "mhc_class": "I",
                    "mhc_allele_set": alleles,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": (
                        "plasma_shla_class_i_elution" if is_plasma else "hla_class_i_elution"
                    ),
                    "extraction_method": "biofluid_native" if is_plasma else "whole_cell_ip",
                    "quantification_method": "nDIA_PEAKS_MS1_area",
                    "peptide": work["peptide"],
                    "peptide_modifications_raw": work["mods_raw"],
                    "parent_protein_raw": work["parent"],
                    "precursor_charge": work["charge"],
                    "quantity_kind": "area",
                    "quantitative_value": work["area"],
                    "quantitative_raw": work["area"]
                    .map(lambda v: f"{v:.6g}" if pd.notna(v) else "")
                    .astype("string"),
                    "value_status": v_status,
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Astral",
                    "fragmentation": "HCD",
                    "acquisition_mode": "narrow-window DIA",
                    "alkylation_state": "mixed",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "secreted_mhc_ip" if is_plasma else "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "PEAKS 12.5",
                    "processing_pathway": "endogenous_whole_cell",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "retention_time_min": work["rt_min"],
                    "quant_metric": "ms1_area",
                    "quant_evidence_type": "msms_direct",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def _parse_spectronaut_faims_dia_pivot(
    fpath: Path,
    *,
    dataset_id: str,
    pmid: int,
    study_label: str,
    source_accession: str,
    line_slug: str,
    cell_line_name: str,
    source_tissue: str,
    mhc_allele_set: str,
    drug_arm_token: str,
    perturbation_target: str,
    perturbation_mode: str,
    inhibitor_compound: str,
    inhibitor_concentration_um: float,
) -> list[pd.DataFrame]:
    """Parse one Spectronaut 17.6 FAIMS-DIA directDIA Pivot TSV (skipping 'Filtered' cells) (#1848)."""
    df = pd.read_csv(fpath, sep="\t", low_memory=False)
    if df.empty or "EG.PrecursorId" not in df.columns:
        return []

    prec_raw = df["EG.PrecursorId"].astype("string").fillna("").str.strip()
    split_chg = prec_raw.str.rsplit(".", n=1, expand=True)
    mod_seq_body = split_chg[0].astype("string").fillna("").str.strip()
    charge = (
        split_chg[1].astype("string").fillna("").str.strip()
        if split_chg.shape[1] > 1
        else pd.Series("", index=df.index, dtype="string")
    )
    bare_pep = (
        mod_seq_body.str.replace(r"\[[^\]]*\]", "", regex=True)
        .str.strip("_")
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    valid = bare_pep.str.len().ge(5)
    df = df.loc[valid].reset_index(drop=True)
    bare_pep = bare_pep.loc[valid].reset_index(drop=True)
    mod_seq_body = mod_seq_body.loc[valid].reset_index(drop=True)
    charge = charge.loc[valid].reset_index(drop=True)
    if df.empty:
        return []

    mods_raw = mod_seq_body.where(mod_seq_body.str.contains(r"\[", regex=True), "")
    prot = (
        df["PG.ProteinGroups"].astype("string").fillna("").str.strip()
        if "PG.ProteinGroups" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    gene = (
        df["PG.Genes"].astype("string").fillna("").str.strip()
        if "PG.Genes" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    parent = prot.where(gene.eq(""), prot + " (" + gene + ")").where(prot.ne(""), gene)
    row_nums = pd.Series(np.arange(1, len(df) + 1), index=df.index).astype("string")

    parts: list[pd.DataFrame] = []
    for col in df.columns:
        m_col = _SPECTRONAUT_QTY_COL_RE.match(str(col))
        if not m_col:
            continue
        run_tok = m_col.group(1).strip()
        m_meta = _SPECTRONAUT_RUN_META_RE.match(run_tok)
        if not m_meta:
            raise ValueError(f"Unexpected Spectronaut FAIMS-DIA run column {col!r}")
        arm_raw = m_meta.group("arm")
        cv_val = m_meta.group("cv")
        bio_rep = m_meta.group("rep")
        is_drug = arm_raw.lower() == drug_arm_token.lower()
        cv_slug = cv_val.replace("-", "neg")

        col_prefix = str(col)[: -len(".EG.TotalQuantity (Settings)")]
        qv_col = f"{col_prefix}.EG.Qvalue"
        rt_col = f"{col_prefix}.EG.MeanApexRT"

        qty = pd.to_numeric(df[col], errors="coerce").astype("float64")
        qval = (
            pd.to_numeric(df[qv_col], errors="coerce").astype("float64")
            if qv_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype="float64")
        )
        rt_min = (
            pd.to_numeric(df[rt_col], errors="coerce").astype("float64")
            if rt_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)

        qty_arr = qty.to_numpy(dtype=np.float64, na_value=np.nan)
        obs = qty.notna() & np.isfinite(qty_arr) & qty.gt(0.0) & (qval.isna() | qval.le(0.01))
        if not bool(obs.any()):
            continue

        idx = df.index[obs]
        n_obs = len(idx)
        sub_rows = row_nums.loc[idx].reset_index(drop=True)
        sub_qty = qty.loc[idx].reset_index(drop=True)
        ctrl_cond = f"{dataset_id}_{line_slug}_ctrl_cv{cv_slug}"
        arm_cond = (
            f"{dataset_id}_{line_slug}_{drug_arm_token.lower()}_cv{cv_slug}"
            if is_drug
            else ctrl_cond
        )
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:{dataset_id}:{run_tok}:" + sub_rows,
                    "dataset_id": dataset_id,
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": source_accession,
                    "source_record_id": f"{fpath.name}:{run_tok}:" + sub_rows,
                    "source_file": fpath.name,
                    "source_locator": f"file={fpath.name};run={run_tok};row=" + sub_rows,
                    "sample_id": f"{dataset_id}:{run_tok}",
                    "sample_label": (f"{cell_line_name} {arm_raw} FAIMS CV {cv_val}V bio{bio_rep}"),
                    "condition_id": arm_cond,
                    "control_condition_id": ctrl_cond if is_drug else "",
                    "contrast_group_id": f"{dataset_id}_{line_slug}_{drug_arm_token.lower()}_cv{cv_slug}",
                    "biological_replicate": f"bio{bio_rep}",
                    "technical_replicate": "",
                    "run_id": run_tok,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line_name,
                    "source_tissue": source_tissue,
                    "mhc_class": "I",
                    "mhc_allele_set": mhc_allele_set,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "FAIMS_DIA_Spectronaut_directDIA_quantity",
                    "peptide": bare_pep.loc[idx].reset_index(drop=True),
                    "peptide_modifications_raw": mods_raw.loc[idx].reset_index(drop=True),
                    "parent_protein_raw": parent.loc[idx].reset_index(drop=True),
                    "precursor_charge": charge.loc[idx].reset_index(drop=True),
                    "quantity_kind": "intensity",
                    "quantitative_value": sub_qty,
                    "quantitative_raw": sub_qty.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Exploris 480",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "FAIMS",
                    "faims_cv_voltages": cv_val,
                    "alkylation_state": "alkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "Spectronaut 17.6",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": perturbation_target if is_drug else "",
                    "perturbation_mode": perturbation_mode if is_drug else "none",
                    "inhibitor_compound": inhibitor_compound if is_drug else "",
                    "inhibitor_concentration_um": (
                        inhibitor_concentration_um if is_drug else np.nan
                    ),
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "identification_qvalue": qval.loc[idx].reset_index(drop=True),
                    "retention_time_min": rt_min.loc[idx].reset_index(drop=True),
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    return parts


def parse_uorf_2025_faims_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse uORF 2025 (PMID 40866359 / PXD057839) FAIMS-DIA Spectronaut directDIA Pivot tables (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("uorf_2025_faims_dia", {})
    pmid = int(reg.get("pmid", 40866359))
    study_label = str(
        reg.get("study_label")
        or "uORF 2025 — FAIMS-DIA Spectronaut directDIA cancer HLA-I (± paclitaxel, PXD057839)"
    )

    parts: list[pd.DataFrame] = []
    for fname, (slug, cell_line, tissue, alleles) in _UORF_2025_CELL_LINE_META.items():
        fpath = root / fname
        if not fpath.is_file():
            continue
        parts.extend(
            _parse_spectronaut_faims_dia_pivot(
                fpath,
                dataset_id="uorf_2025_faims_dia",
                pmid=pmid,
                study_label=study_label,
                source_accession="PXD057839;PMC12391379",
                line_slug=slug,
                cell_line_name=cell_line,
                source_tissue=tissue,
                mhc_allele_set=alleles,
                drug_arm_token="PTX",
                perturbation_target="TUBB",
                perturbation_mode="drug",
                inhibitor_compound="paclitaxel",
                inhibitor_concentration_um=1.0,
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_torres_fernandez_2026_h1048_faims_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Torres-Fernandez 2026 (PMID 42711693 / PXD066995) NCI-H1048 FAIMS-DIA directDIA tables (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("torres_fernandez_2026_h1048_faims_dia", {})
    pmid = int(reg.get("pmid", 42711693))
    study_label = str(
        reg.get("study_label")
        or "Torres-Fernandez 2026 — NCI-H1048 SCLC FAIMS-DIA Spectronaut directDIA (± SMG1i, PXD066995)"
    )

    parts: list[pd.DataFrame] = []
    for fname in (
        "H1048_SMG1i_directDIA_CV_-50_no-rep3_Report_immunopeptidomics_v2_Pivot.xls",
        "H1048_SMG1i_directDIA_CV_-65_no-rep3_Report_immunopeptidomics_v2_Pivot.xls",
    ):
        fpath = root / fname
        if not fpath.is_file():
            continue
        parts.extend(
            _parse_spectronaut_faims_dia_pivot(
                fpath,
                dataset_id="torres_fernandez_2026_h1048_faims_dia",
                pmid=pmid,
                study_label=study_label,
                source_accession="PXD066995;PMC13551691",
                line_slug="nci_h1048",
                cell_line_name="NCI-H1048",
                source_tissue="Small cell lung carcinoma",
                mhc_allele_set=_H1048_HLA1,
                drug_arm_token="SMG1i",
                perturbation_target="SMG1",
                perturbation_mode="inhibitor",
                inhibitor_compound="SMG1i",
                inhibitor_concentration_um=0.5,
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_willems_2025_diapasef_hela(source_dir: str | Path) -> pd.DataFrame:
    """Parse Willems 2025 (PMID 41166551 / PXD063560) HeLa timsTOF SCP dia-PASEF + diaTracer + TIMS2Rescore report (#1848)."""
    import zipfile

    root = Path(source_dir)
    zp = root / "multiengine_pipeline_diaTracer.zip"
    if not zp.is_file():
        raise FileNotFoundError(f"Willems 2025 diaTracer zip archive not found: {zp}")
    reg = load_quantitative_ms_registry().get("willems_2025_diapasef_hela", {})
    pmid = int(reg.get("pmid", 41166551))
    study_label = str(
        reg.get("study_label")
        or "Willems 2025 — HeLa timsTOF SCP dia-PASEF + diaTracer + TIMS2Rescore (± Listeria, PXD063560)"
    )

    with zipfile.ZipFile(zp) as zf:
        pq_members = [n for n in zf.namelist() if n.endswith("report.parquet")]
        if not pq_members:
            raise FileNotFoundError(f"report.parquet not found inside {zp}")
        with zf.open(pq_members[0]) as fh:
            raw = pd.read_parquet(fh)

    if raw.empty or "Stripped.Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    if "Decoy" in raw.columns:
        raw = raw.loc[pd.to_numeric(raw["Decoy"], errors="coerce").fillna(0).eq(0)].copy()

    qval = (
        pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
        if "Q.Value" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    qty = (
        pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
        if "Precursor.Quantity" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    pep = (
        raw["Stripped.Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    keep = pep.str.len().ge(5) & (qval.isna() | qval.le(0.01)) & qty.notna() & qty.gt(0.0)
    raw = raw.loc[keep].reset_index(drop=True)
    pep = pep.loc[keep].reset_index(drop=True)
    qval = qval.loc[keep].reset_index(drop=True)
    qty = qty.loc[keep].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    run_s = raw["Run"].astype("string").fillna("").str.strip()
    is_listeria_run = run_s.str.contains("helalis", case=False, regex=False)
    rep_s = run_s.str.extract(r"helalis?_(\d+)", flags=re.IGNORECASE)[0].fillna("")
    pids = (
        raw["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    is_bacterial_pep = pids.str.contains("_LISMG", case=False, regex=False) & ~pids.str.contains(
        "_HUMAN", case=False, regex=False
    )
    src_org = pd.Series(
        np.where(is_bacterial_pep, "Listeria monocytogenes", "Homo sapiens"),
        index=raw.index,
        dtype="string",
    )
    mod_seq = (
        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
        if "Modified.Sequence" in raw.columns
        else pep
    )
    mods_raw = mod_seq.where(mod_seq.ne(pep), "")
    charge = (
        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor.Charge" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    rt_min = (
        pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
        if "RT" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    rt_min = rt_min.where(rt_min >= 0.0, np.nan)
    im_v = (
        pd.to_numeric(raw["IM"], errors="coerce").astype("float64")
        if "IM" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    im_v = im_v.where(im_v > 0.0, np.nan)

    row_idx = pd.Series(np.arange(1, len(raw) + 1), dtype="string")
    out = pd.DataFrame(
        {
            "measurement_id": "qms:willems2025:diapasef:" + row_idx,
            "dataset_id": "willems_2025_diapasef_hela",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD063560;PMC12687359",
            "source_record_id": "report.parquet:" + row_idx,
            "source_file": zp.name,
            "source_locator": "member=report.parquet;row=" + row_idx,
            "sample_id": "willems2025:diapasef:" + run_s,
            "sample_label": np.where(
                is_listeria_run,
                "HeLa + Listeria monocytogenes rep " + rep_s + " (dia-PASEF)",
                "HeLa uninfected rep " + rep_s + " (dia-PASEF)",
            ),
            "condition_id": np.where(
                is_listeria_run,
                "willems_2025_hela_listeria",
                "willems_2025_hela_uninfected",
            ),
            "control_condition_id": np.where(is_listeria_run, "willems_2025_hela_uninfected", ""),
            "contrast_group_id": "willems_2025_hela_listeria_infection",
            "biological_replicate": rep_s,
            "technical_replicate": "",
            "run_id": run_s,
            "organism_name": "Homo sapiens",
            "source_organism": src_org,
            "mhc_species": "Homo sapiens",
            "cell_line_name": "HeLa",
            "source_tissue": "Cervical carcinoma",
            "mhc_class": "I",
            "mhc_allele_set": _HELA_HLA1,
            "mhc_construct": "native_endogenous",
            "measured_pool": "hla_class_i_elution",
            "extraction_method": "whole_cell_ip",
            "quantification_method": "DIA_PASEF_diaTracer_TIMS2Rescore_DIANN_quantity",
            "peptide": pep,
            "peptide_modifications_raw": mods_raw,
            "parent_protein_raw": pids,
            "precursor_charge": charge,
            "quantity_kind": "intensity",
            "quantitative_value": qty,
            "quantitative_raw": qty.map(lambda v: f"{v:.6g}").astype("string"),
            "value_status": "observed",
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": "admitted",
            "source_conflict_note": "",
            "instrument": "timsTOF SCP",
            "fragmentation": "CID",
            "acquisition_mode": "DIA-PASEF",
            "ion_mobility_mode": "TIMS",
            "alkylation_state": "open_cysteinylation",
            "fdr_tier": "strict_le_1pct",
            "prep_protocol": "acid_elution_ip",
            "ip_antibody": "W6/32",
            "search_engine": "diaTracer;MSFragger;Comet;Sage;PEAKS Studio 12.5;TIMS2Rescore;DIA-NN",
            "processing_pathway": "endogenous_whole_cell",
            "perturbation_target": np.where(is_listeria_run, "Listeria monocytogenes", ""),
            "perturbation_mode": np.where(is_listeria_run, "infection", "none"),
            "ms_id_evidence": "msms",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=raw.index, dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=raw.index, dtype="boolean"),
            "identification_qvalue": qval,
            "retention_time_min": rt_min,
            "ion_mobility_inv_k0": im_v,
            "quant_metric": "dia_precursor_quantity",
            "quant_evidence_type": "dia_library_match",
        }
    )
    return _finalize_quantitative_frame(out)


# ── Phase 2b High-Yield MS Modalities, DIA & Immunopeptidome Thermostability (#1848) ──

_BIOGNOSYS_IRT_PEPTIDES: frozenset[str] = frozenset(
    {
        "LGGNEQVTR",
        "GAGSSEPVTGLDAK",
        "VEATFGVDESNAK",
        "YILAGVENSK",
        "TPVISGGPYEYR",
        "TPVITGAPYEYR",
        "DGLDAASYYAPVR",
        "ADVTPADFSEWSK",
        "GTFIIDPGGVIR",
        "GTFIIDPAAVIR",
        "LFLQFGAQGSPFLK",
    }
)

_C1R_A0201_HLA1 = "HLA-A*02:01;HLA-B*35:03;HLA-C*04:01"
_C1R_B0702_HLA1 = "HLA-B*07:02;HLA-B*35:03;HLA-C*04:01"
_C1R_B5701_HLA1 = "HLA-B*57:01;HLA-B*35:03;HLA-C*04:01"
_C1R_HLA2 = (
    "HLA-DRB1*12:01;HLA-DRB3*02:02;"
    "HLA-DQA1*05:05/DQB1*03:01;"
    "HLA-DPA1*02:01/DPB1*04:01;HLA-DPA1*02:01/DPB1*04:02"
)
_JY_HLA1 = "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"
_JY_HLA2 = (
    "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*04:01;"
    "HLA-DQA1*01:03/DQB1*06:03;HLA-DQA1*03:01/DQB1*03:02;"
    "HLA-DRB1*04:04;HLA-DRB1*13:01"
)
_GR_HLA1 = "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-B*27:05;HLA-C*02:02;HLA-C*07:02"
_JURKAT_HLA1 = "HLA-A*03:01;HLA-B*07:02;HLA-B*35:03;HLA-C*04:01;HLA-C*07:02"
_U937_HLA1 = "HLA-A*03:01;HLA-B*18:01;HLA-B*51:01;HLA-C*01:02;HLA-C*07:01"
_PANC1_HLA1 = "HLA-A*02:01;HLA-A*11:01;HLA-B*38:01;HLA-C*12:03"
_BV173_HLA1 = "HLA-A*02:01;HLA-A*30:01;HLA-B*15:10;HLA-B*18:01;HLA-C*03:04;HLA-C*12:03"
_MDAMB231_HLA1 = "HLA-A*02:01;HLA-A*02:17;HLA-B*40:02;HLA-B*41:01;HLA-C*02:02"
_CASKI_HLA1 = "HLA-A*02:01;HLA-A*03:01;HLA-B*07:02;HLA-B*37:01;HLA-C*07:02"
_A375_HLA1 = "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01"
_DC24_H2_I = "H2-Db;H2-Kb"

_HLA_ATLAS_DONOR_ALLELES: dict[str, str] = {
    "AUT01-DN04": "HLA-A*02:01;HLA-A*23:01;HLA-B*27:05;HLA-B*50:01;HLA-C*02:02;HLA-C*06:02",
    "AUT01-DN12": "HLA-A*02:01;HLA-A*11:01;HLA-B*15:01;HLA-B*35:01;HLA-C*03:04;HLA-C*04:01",
    "AUT01-DN14": "HLA-A*02:01;HLA-A*68:02;HLA-B*14:02;HLA-B*27:05;HLA-C*02:02;HLA-C*08:02",
    "AUT01-DN15": "HLA-A*01:01;HLA-A*02:01;HLA-B*08:01;HLA-B*44:02;HLA-C*07:01;HLA-C*07:04",
}

_HLA_ATLAS_TISSUE_MAP: dict[str, str] = {
    "bonemarrow": "bone_marrow",
    "brain": "brain",
    "kidney": "kidney",
    "liver": "liver",
    "lung": "lung",
    "lymphnode": "lymph_node",
    "ovary": "ovary",
    "smallintestine": "small_intestine",
    "spleen": "spleen",
}


def _strip_peaks_inline_mods(raw_seq: str) -> str:
    """Strip PEAKS inline mass-shift annotations like ``AM(+15.99)K`` to bare AA."""
    s = re.sub(r"\([^)]*\)", "", str(raw_seq or ""))
    return _NON_AA_RE.sub("", s.upper())


def _parse_float_series_comma(series: pd.Series) -> pd.Series:
    """Parse numeric Series accepting either '.' or European ',' decimal separators."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = series.astype("string").fillna("").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _min_float_from_list_str(raw: object) -> float:
    """Extract the minimum finite float from a stringified Python list like ``'[0.001, 0.002]'``."""
    s = str(raw or "").strip()
    if not s or s.lower() == "nan":
        return float("nan")
    best = float("inf")
    for tok in s.strip("[]").split(","):
        tok = tok.strip().strip("'\"")
        if not tok:
            continue
        try:
            val = float(tok)
        except ValueError:
            continue
        if math.isfinite(val) and val < best:
            best = val
    return best if math.isfinite(best) else float("nan")


def _first_peptidoform_and_charge(raw: object) -> tuple[str, str]:
    """Extract ``(peptidoform_without_charge, charge_str)`` from ``\"['M[UNIMOD:Oxidation]K/2', ...]\"``."""
    s = str(raw or "").strip()
    if not s or s.lower() == "nan":
        return "", ""
    inner = s.strip("[]")
    first = inner.split(",")[0].strip().strip("'\"")
    if "/" in first:
        body, chg = first.rsplit("/", 1)
        chg = chg.strip()
        return body.strip(), chg if chg.isdigit() else ""
    return first, ""


def _fragpipe_match_type_fields(
    match_s: pd.Series, detected: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Map FragPipe Match Type column to ``(ms_id_evidence, quant_evidence_type, is_mbr)``."""
    low = match_s.astype("string").fillna("").str.strip().str.lower()
    is_mbr = (low.eq("mbr") | low.str.contains("match", regex=False)) & detected
    ms_ev = pd.Series(
        np.where(~detected, "unreported", np.where(is_mbr, "match_between_runs", "msms")),
        index=match_s.index,
        dtype="string",
    )
    q_ev = pd.Series(
        np.where(~detected, "unobserved", np.where(is_mbr, "mbr_transfer", "msms_direct")),
        index=match_s.index,
        dtype="string",
    )
    return ms_ev, q_ev, pd.Series(is_mbr, index=match_s.index, dtype="boolean")


def parse_jappe_2020_thermostability_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Jappe 2020 (PMID 33298915 / PXD017839 DIA + PXD017824 DDA) thermal melt curves (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("jappe_2020_thermostability_dia", {})
    pmid = int(reg.get("pmid", 33298915))
    study_label = str(
        reg.get("study_label")
        or "Jappe 2020 — C1R-A*02:01 & C1R-B*07:02 immunopeptidome-wide DIA thermal stability curves (37-73 C, PXD017839/PXD017824)"
    )

    parts: list[pd.DataFrame] = []

    # 1. Main 12-temperature (37-73 C, 10 min, r1..r3) Skyline DIA matrices
    main_specs = (
        ("Skyline_report_thermal_stability_A0201.csv", "a0201", "C1R-A*02:01", _C1R_A0201_HLA1),
        ("Skyline_report_thermal_stability_B0702.csv", "b0702", "C1R-B*07:02", _C1R_B0702_HLA1),
    )
    for fname, allele_slug, cell_line, allele_set in main_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath, sep=";", dtype=str)
        if raw.empty:
            continue
        pep_col = raw.columns[0]
        peps = (
            raw[pep_col]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = peps.str.len().ge(5)
        raw = raw.loc[valid].reset_index(drop=True)
        peps = peps.loc[valid].reset_index(drop=True)
        is_irt = peps.isin(_BIOGNOSYS_IRT_PEPTIDES)
        row_nums = pd.Series(np.arange(1, len(raw) + 1), dtype="string")

        run_prefixes = [
            c[: -len(" Total Area")] for c in raw.columns if str(c).endswith(" Total Area")
        ]
        for run_tok in run_prefixes:
            m = re.match(r"^(\d+)_r(\d+)$", run_tok.strip())
            if not m:
                continue
            temp_c = float(m.group(1))
            rep_s = f"r{m.group(2)}"
            area = _parse_float_series_comma(raw[f"{run_tok} Total Area"])
            dotp_col = f"{run_tok} Library Dot Product"
            rt_col = f"{run_tok} Peptide Retention Time"
            dotp = (
                _parse_float_series_comma(raw[dotp_col])
                if dotp_col in raw.columns
                else pd.Series(1.0, index=raw.index, dtype="float64")
            )
            rt_min = (
                _parse_float_series_comma(raw[rt_col])
                if rt_col in raw.columns
                else pd.Series(np.nan, index=raw.index, dtype="float64")
            )
            rt_min = rt_min.where(rt_min >= 0.0, np.nan)

            # PMC7726561 Methods: peak areas with Library Dot Product < 0.8 were zeroed/rejected.
            obs = area.notna() & area.gt(0.0) & dotp.notna() & dotp.ge(0.8)
            q_val = area.where(obs, np.nan)
            q_raw = q_val.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype("string")
            n_rows = len(raw)
            is_heated = temp_c > 37.0
            cond_id = f"jappe2020_{allele_slug}_{int(temp_c)}c_10min"
            ctrl_id = f"jappe2020_{allele_slug}_37c_10min" if is_heated else ""

            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:jappe2020:{allele_slug}:{run_tok}:" + row_nums,
                        "dataset_id": "jappe_2020_thermostability_dia",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD017839;PMC7726561",
                        "source_record_id": f"{fname}:{run_tok}:" + row_nums,
                        "source_file": fname,
                        "source_locator": f"file={fname};run={run_tok};row=" + row_nums,
                        "sample_id": f"jappe2020:{allele_slug}:{run_tok}",
                        "sample_label": f"{cell_line} thermal {int(temp_c)}C 10min {rep_s}",
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "contrast_group_id": f"jappe2020_{allele_slug}_thermal_10min",
                        "biological_replicate": rep_s,
                        "technical_replicate": "",
                        "run_id": f"{allele_slug}_{run_tok}",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": cell_line,
                        "source_tissue": "EBV-transformed B lymphoblastoid cell line",
                        "mhc_class": "I",
                        "mhc_allele_set": allele_set,
                        "mhc_construct": "mhc_transfectant",
                        "measured_pool": "hla_class_i_elution",
                        "extraction_method": "whole_cell_ip",
                        "quantification_method": "DIA_Skyline_total_area_thermal_gradient",
                        "peptide": peps,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": np.where(is_irt, "Biognosys iRT", ""),
                        "precursor_charge": "",
                        "quantity_kind": "area",
                        "quantitative_value": q_val,
                        "quantitative_raw": q_raw,
                        "value_status": np.where(obs, "observed", "missing"),
                        "measurement_unit": "peak_area",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": np.where(
                            is_irt, "technical_standard_irt", "admitted"
                        ),
                        "source_conflict_note": "",
                        "instrument": "Q Exactive Plus",
                        "fragmentation": "HCD",
                        "acquisition_mode": "DIA",
                        "ion_mobility_mode": "none",
                        "alkylation_state": "unalkylated",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": "acid_elution_ip",
                        "ip_antibody": "W6/32",
                        "search_engine": "Skyline",
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": "thermal_denaturation" if is_heated else "",
                        "perturbation_mode": "other" if is_heated else "none",
                        "ms_id_evidence": np.where(obs, "msms", "unreported"),
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                        "is_match_between_runs": pd.Series(
                            False, index=range(n_rows), dtype="boolean"
                        ),
                        "retention_time_min": rt_min,
                        "quant_metric": "dia_fragment_area",
                        "quant_evidence_type": np.where(obs, "dia_library_match", "unobserved"),
                        "temperature_c": temp_c,
                        "incubation_time_min": 10.0,
                    }
                )
            )

    # 2. 5 min vs 10 min incubation-time pilot on C1R-A*02:01 (comma decimal separator!)
    pilot_path = root / "Report_incubationtime_test_C1R-A2data_A2B7blib_20191212.csv"
    if pilot_path.is_file():
        raw = pd.read_csv(pilot_path, sep=";", dtype=str)
        if not raw.empty:
            pep_col = raw.columns[0]
            peps = (
                raw[pep_col]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.upper()
                .str.replace(_NON_AA_RE, "", regex=True)
            )
            valid = peps.str.len().ge(5)
            raw = raw.loc[valid].reset_index(drop=True)
            peps = peps.loc[valid].reset_index(drop=True)
            is_irt = peps.isin(_BIOGNOSYS_IRT_PEPTIDES)
            row_nums = pd.Series(np.arange(1, len(raw) + 1), dtype="string")
            run_prefixes = [
                c[: -len(" Total Area")] for c in raw.columns if str(c).endswith(" Total Area")
            ]
            for run_tok in run_prefixes:
                m = re.match(r"^(\d+)C_(\d+)min_DIA-r(\d+)$", run_tok.strip())
                if not m:
                    continue
                temp_c = float(m.group(1))
                dur_min = float(m.group(2))
                rep_s = f"r{m.group(3)}"
                area = _parse_float_series_comma(raw[f"{run_tok} Total Area"])
                dotp_col = f"{run_tok} Library Dot Product"
                rt_col = f"{run_tok} Peptide Retention Time"
                dotp = (
                    _parse_float_series_comma(raw[dotp_col])
                    if dotp_col in raw.columns
                    else pd.Series(1.0, index=raw.index, dtype="float64")
                )
                rt_min = (
                    _parse_float_series_comma(raw[rt_col])
                    if rt_col in raw.columns
                    else pd.Series(np.nan, index=raw.index, dtype="float64")
                )
                rt_min = rt_min.where(rt_min >= 0.0, np.nan)
                obs = area.notna() & area.gt(0.0) & dotp.notna() & dotp.ge(0.8)
                q_val = area.where(obs, np.nan)
                q_raw = q_val.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype("string")
                n_rows = len(raw)
                is_heated = temp_c > 37.0
                cond_id = f"jappe2020_a0201_pilot_{int(temp_c)}c_{int(dur_min)}min"
                ctrl_id = f"jappe2020_a0201_pilot_37c_{int(dur_min)}min" if is_heated else ""
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": f"qms:jappe2020:pilot:{run_tok}:" + row_nums,
                            "dataset_id": "jappe_2020_thermostability_dia",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD017839;PMC7726561",
                            "source_record_id": f"{pilot_path.name}:{run_tok}:" + row_nums,
                            "source_file": pilot_path.name,
                            "source_locator": f"file={pilot_path.name};run={run_tok};row="
                            + row_nums,
                            "sample_id": f"jappe2020:pilot:{run_tok}",
                            "sample_label": (
                                f"C1R-A*02:01 thermal pilot {int(temp_c)}C {int(dur_min)}min {rep_s}"
                            ),
                            "condition_id": cond_id,
                            "control_condition_id": ctrl_id,
                            "contrast_group_id": f"jappe2020_a0201_pilot_{int(dur_min)}min",
                            "biological_replicate": rep_s,
                            "technical_replicate": "",
                            "run_id": f"pilot_{run_tok}",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens",
                            "cell_line_name": "C1R-A*02:01",
                            "source_tissue": "EBV-transformed B lymphoblastoid cell line",
                            "mhc_class": "I",
                            "mhc_allele_set": _C1R_A0201_HLA1,
                            "mhc_construct": "mhc_transfectant",
                            "measured_pool": "hla_class_i_elution",
                            "extraction_method": "whole_cell_ip",
                            "quantification_method": "DIA_Skyline_total_area_thermal_gradient",
                            "peptide": peps,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": np.where(is_irt, "Biognosys iRT", ""),
                            "precursor_charge": "",
                            "quantity_kind": "area",
                            "quantitative_value": q_val,
                            "quantitative_raw": q_raw,
                            "value_status": np.where(obs, "observed", "missing"),
                            "measurement_unit": "peak_area",
                            "quantity_scale": "raw",
                            "normalization_method": "",
                            "eligibility_status": np.where(
                                is_irt, "technical_standard_irt", "admitted"
                            ),
                            "source_conflict_note": "",
                            "instrument": "Q Exactive Plus",
                            "fragmentation": "HCD",
                            "acquisition_mode": "DIA",
                            "ion_mobility_mode": "none",
                            "alkylation_state": "unalkylated",
                            "fdr_tier": "strict_le_1pct",
                            "prep_protocol": "acid_elution_ip",
                            "ip_antibody": "W6/32",
                            "search_engine": "Skyline",
                            "processing_pathway": "endogenous_whole_cell",
                            "perturbation_target": "thermal_denaturation" if is_heated else "",
                            "perturbation_mode": "other" if is_heated else "none",
                            "ms_id_evidence": np.where(obs, "msms", "unreported"),
                            "quantification_level": "peptide",
                            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                            "is_match_between_runs": pd.Series(
                                False, index=range(n_rows), dtype="boolean"
                            ),
                            "retention_time_min": rt_min,
                            "quant_metric": "dia_fragment_area",
                            "quant_evidence_type": np.where(obs, "dia_library_match", "unobserved"),
                            "temperature_c": temp_c,
                            "incubation_time_min": dur_min,
                        }
                    )
                )

    # 3. Companion PXD017824 DDA PEAKS spectral-library runs
    dda_specs = (
        ("PEAKS_C1R-A0201_BB7.2_FDR1.csv", "a0201_dda", "C1R-A*02:01", "HLA-A*02:01", "BB7.2"),
        ("PEAKS_C1R-B0702_w632_FDR1.csv", "b0702_dda", "C1R-B*07:02", _C1R_B0702_HLA1, "W6/32"),
    )
    for fname, slug, cell_line, allele_set, ip_ab in dda_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath)
        if raw.empty or "Peptide" not in raw.columns:
            continue
        area_cols = [c for c in raw.columns if str(c).startswith("Area")]
        area = (
            pd.to_numeric(raw[area_cols[0]], errors="coerce").astype("float64")
            if area_cols
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        raw_pep = raw["Peptide"].astype("string").fillna("").str.strip()
        bare_pep = raw_pep.map(_strip_peaks_inline_mods).astype("string")
        valid = bare_pep.str.len().ge(5)
        raw = raw.loc[valid].reset_index(drop=True)
        raw_pep = raw_pep.loc[valid].reset_index(drop=True)
        bare_pep = bare_pep.loc[valid].reset_index(drop=True)
        area = area.loc[valid].reset_index(drop=True)
        ptm_col = (
            raw["PTM"].astype("string").fillna("").str.strip()
            if "PTM" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        mods_raw = pd.Series(
            [
                f"{p} | {rp}" if (p and "(" in rp) else (rp if "(" in rp else p)
                for p, rp in zip(ptm_col.tolist(), raw_pep.tolist(), strict=True)
            ],
            dtype="string",
        )
        rt_min = (
            pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
            if "RT" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        acc = (
            raw["Accession"].astype("string").fillna("").str.strip()
            if "Accession" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        is_irt = bare_pep.isin(_BIOGNOSYS_IRT_PEPTIDES)
        has_area = area.notna() & area.gt(0.0)
        q_val = area.where(has_area, np.nan)
        q_raw = q_val.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype("string")
        n_rows = len(raw)
        row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:jappe2020:{slug}:" + row_nums,
                    "dataset_id": "jappe_2020_thermostability_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD017824;PMC7726561",
                    "source_record_id": f"{fname}:" + row_nums,
                    "source_file": fname,
                    "source_locator": f"file={fname};row=" + row_nums,
                    "sample_id": f"jappe2020:{slug}",
                    "sample_label": f"{cell_line} DDA library ({ip_ab})",
                    "condition_id": f"jappe2020_{slug}",
                    "control_condition_id": "",
                    "contrast_group_id": "",
                    "biological_replicate": "lib",
                    "technical_replicate": "",
                    "run_id": slug,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line,
                    "source_tissue": "EBV-transformed B lymphoblastoid cell line",
                    "mhc_class": "I",
                    "mhc_allele_set": allele_set,
                    "mhc_construct": "mhc_transfectant",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "PEAKS_DDA_MS1_area_spectral_library",
                    "peptide": bare_pep,
                    "peptide_modifications_raw": mods_raw,
                    "parent_protein_raw": acc,
                    "precursor_charge": "",
                    "quantity_kind": "area",
                    "quantitative_value": q_val,
                    "quantitative_raw": q_raw,
                    "value_status": np.where(has_area, "observed", "missing"),
                    "measurement_unit": "peak_area",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": "",
                    "instrument": "Q Exactive Plus",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DDA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "unalkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": ip_ab,
                    "search_engine": "PEAKS",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "ms_id_evidence": np.where(has_area, "msms", "unreported"),
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "retention_time_min": rt_min,
                    "quant_metric": "ms1_area",
                    "quant_evidence_type": np.where(has_area, "msms_direct", "unobserved"),
                    "temperature_c": np.nan,
                    "incubation_time_min": np.nan,
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_dc24_2026_zenoswath_thermostability(source_dir: str | Path) -> pd.DataFrame:
    """Parse Shahbazy 2026 (PMID 43223375 / PXD057919) mouse DC2.4 ZenoSWATH-DIA melt curves (#1848)."""
    root = Path(source_dir)
    fpath = root / "S3_DIA-NN_ZenoSWATH_SL-MSFrgg_DC24_VACV_rawoutput.xlsx"
    if not fpath.is_file():
        raise FileNotFoundError(f"DC2.4 ZenoSWATH DIA-NN workbook not found: {fpath}")
    reg = load_quantitative_ms_registry().get("dc24_2026_zenoswath_thermostability", {})
    pmid = int(reg.get("pmid", 43223375))
    study_label = str(
        reg.get("study_label")
        or "Shahbazy 2026 — Mouse DC2.4 ZenoSWATH-DIA immunopeptidome thermostability curves (37-73 C, PXD057919)"
    )

    raw = pd.read_excel(fpath)
    if raw.empty or "Stripped.Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    pep = (
        raw["Stripped.Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    qty = pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
    keep = pep.str.len().ge(5) & qty.notna() & qty.gt(0.0)
    raw = raw.loc[keep].reset_index(drop=True)
    pep = pep.loc[keep].reset_index(drop=True)
    qty = qty.loc[keep].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    run_s = raw["Run"].astype("string").fillna("").str.strip()
    ext = run_s.str.extract(r"_(\d+)C_r(\d+)", flags=re.IGNORECASE)
    temp_s = pd.to_numeric(ext[0], errors="coerce").astype("float64")
    rep_s = "r" + ext[1].fillna("").astype("string")
    is_heated = temp_s.notna() & temp_s.gt(37.0)
    temp_int_str = temp_s.fillna(0).astype(int).astype("string")

    pids = (
        raw["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    pnames = (
        raw["Protein.Names"].astype("string").fillna("").str.strip()
        if "Protein.Names" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    is_irt = (
        pids.str.contains("biognosys|irt", case=False, regex=True)
        | pnames.str.contains("biognosys|irt", case=False, regex=True)
        | pep.isin(_BIOGNOSYS_IRT_PEPTIDES)
    )
    is_vacv = (~is_irt) & (
        pnames.str.contains("VACC", case=False, regex=False)
        | pids.str.contains("VACC", case=False, regex=False)
    )
    src_org = pd.Series(
        np.where(is_vacv, "Vaccinia virus", "Mus musculus"),
        index=raw.index,
        dtype="string",
    )
    pool = pd.Series(
        np.where(is_vacv, "hla_class_i_pulsed_viral_peptides", "hla_class_i_elution"),
        index=raw.index,
        dtype="string",
    )
    pway = pd.Series(
        np.where(is_vacv, "exogenous_peptide_loading", "endogenous_whole_cell"),
        index=raw.index,
        dtype="string",
    )

    mod_seq = (
        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
        if "Modified.Sequence" in raw.columns
        else pep
    )
    mods_raw = mod_seq.where(mod_seq.ne(pep), "")
    charge = (
        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor.Charge" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    qval = (
        pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
        if "Q.Value" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)
    pep_err = (
        pd.to_numeric(raw["PEP"], errors="coerce").astype("float64")
        if "PEP" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    pep_err = pep_err.where((pep_err >= 0.0) & (pep_err <= 1.0), np.nan)
    rt_min = (
        pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
        if "RT" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    rt_min = rt_min.where(rt_min >= 0.0, np.nan)
    irt_v = (
        pd.to_numeric(raw["iRT"], errors="coerce").astype("float64")
        if "iRT" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    irt_p = (
        pd.to_numeric(raw["Predicted.iRT"], errors="coerce").astype("float64")
        if "Predicted.iRT" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )

    n_rows = len(raw)
    row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
    cond_id = "dc24_zenoswath_" + temp_int_str + "c"
    out = pd.DataFrame(
        {
            "measurement_id": "qms:dc24_2026:zenoswath:" + row_nums,
            "dataset_id": "dc24_2026_zenoswath_thermostability",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD057919",
            "source_record_id": f"{fpath.name}:" + row_nums,
            "source_file": fpath.name,
            "source_locator": f"file={fpath.name};row=" + row_nums,
            "sample_id": "dc24_2026:zenoswath:" + temp_int_str + "C_" + rep_s,
            "sample_label": "DC2.4 thermal " + temp_int_str + "C 10min " + rep_s,
            "condition_id": cond_id,
            "control_condition_id": np.where(is_heated, "dc24_zenoswath_37c", ""),
            "contrast_group_id": "dc24_2026_zenoswath_thermal_10min",
            "biological_replicate": rep_s,
            "technical_replicate": "",
            "run_id": run_s,
            "organism_name": "Mus musculus",
            "source_organism": src_org,
            "mhc_species": "Mus musculus",
            "cell_line_name": "DC2.4",
            "source_tissue": "bone marrow",
            "mhc_class": "I",
            "mhc_allele_set": _DC24_H2_I,
            "mhc_construct": "native_endogenous",
            "measured_pool": pool,
            "extraction_method": "whole_cell_ip",
            "quantification_method": "ZenoSWATH_DIA_DIANN_precursor_quantity_thermal_gradient",
            "peptide": pep,
            "peptide_modifications_raw": mods_raw,
            "parent_protein_raw": pids.where(pnames.eq(""), pids + " (" + pnames + ")"),
            "precursor_charge": charge,
            "quantity_kind": "intensity",
            "quantitative_value": qty,
            "quantitative_raw": qty.map(lambda v: f"{v:.6g}").astype("string"),
            "value_status": "observed",
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
            "source_conflict_note": "",
            "instrument": "ZenoTOF 7600",
            "fragmentation": "CID",
            "acquisition_mode": "ZenoSWATH",
            "ion_mobility_mode": "none",
            "alkylation_state": "unalkylated",
            "fdr_tier": "moderate_le_5pct",
            "prep_protocol": "acid_elution_ip",
            "ip_antibody": "28-14-8S;Y-3",
            "search_engine": "DIA-NN 1.8.0",
            "processing_pathway": pway,
            "perturbation_target": np.where(is_heated, "thermal_denaturation", ""),
            "perturbation_mode": np.where(is_heated, "other", "none"),
            "ms_id_evidence": "msms",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "identification_qvalue": qval,
            "identification_pep": pep_err,
            "retention_time_min": rt_min,
            "irt": irt_v,
            "irt_predicted": irt_p,
            "quant_metric": "dia_precursor_quantity",
            "quant_evidence_type": "dia_library_match",
            "temperature_c": temp_s,
            "incubation_time_min": 10.0,
        }
    )
    return _finalize_quantitative_frame(out)


def parse_dc24_2026_mrmhr_thermostability(source_dir: str | Path) -> pd.DataFrame:
    """Parse Shahbazy 2026 (PMID 43223375 / PXD058188) mouse DC2.4 targeted MRMHR melt curves (#1848)."""
    root = Path(source_dir)
    fpath = root / "Skyline_MRMHR_SearchResults_VACV_rawreport.xlsx"
    if not fpath.is_file():
        raise FileNotFoundError(f"DC2.4 MRMHR Skyline workbook not found: {fpath}")
    reg = load_quantitative_ms_registry().get("dc24_2026_mrmhr_thermostability", {})
    pmid = int(reg.get("pmid", 43223375))
    study_label = str(
        reg.get("study_label")
        or "Shahbazy 2026 — Mouse DC2.4 targeted MRMHR VACV thermostability curves (37-73 C, PXD058188)"
    )

    raw = pd.read_excel(fpath)
    if raw.empty or "Peptide Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    if "Is Decoy" in raw.columns:
        raw = raw.loc[~raw["Is Decoy"].fillna(False).astype(bool)].copy()

    pep = (
        raw["Peptide Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    area = pd.to_numeric(raw["Total Area"], errors="coerce").astype("float64")
    keep = pep.str.len().ge(5) & area.notna() & area.gt(0.0)
    raw = raw.loc[keep].reset_index(drop=True)
    pep = pep.loc[keep].reset_index(drop=True)
    area = area.loc[keep].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    rep_name = raw["Replicate Name"].astype("string").fillna("").str.strip()
    is_swath = rep_name.str.upper().str.startswith("SWATH_")
    ext_mrm = rep_name.str.extract(r"^(\d+)C_r(\d+)$", flags=re.IGNORECASE)
    ext_sw = rep_name.str.extract(r"^SWATH_r(\d+)$", flags=re.IGNORECASE)
    temp_s = pd.to_numeric(ext_mrm[0], errors="coerce").astype("float64")
    temp_s = temp_s.where(~is_swath, 37.0)
    rep_num = ext_mrm[1].where(~is_swath, ext_sw[0]).fillna("")
    rep_s = "r" + rep_num.astype("string")
    is_heated = (~is_swath) & temp_s.notna() & temp_s.gt(37.0)
    temp_int_str = temp_s.fillna(37).astype(int).astype("string")

    pname = (
        raw["Protein Name"].astype("string").fillna("").str.strip()
        if "Protein Name" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    is_irt = pname.str.contains("biognosys|irt", case=False, regex=True) | pep.isin(
        _BIOGNOSYS_IRT_PEPTIDES
    )
    mod_col = "Peptide Modified Sequence Unimod Ids"
    mod_seq = (
        raw[mod_col].astype("string").fillna("").str.strip() if mod_col in raw.columns else pep
    )
    mods_raw = mod_seq.where(mod_seq.ne(pep), "")
    charge = (
        pd.to_numeric(raw["Precursor Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor Charge" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    # Best Retention Time looks like '8.24+/-0.03' -> extract leading float
    rt_raw = (
        raw["Best Retention Time"]
        .astype("string")
        .fillna("")
        .str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0]
        if "Best Retention Time" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="object")
    )
    rt_min = pd.to_numeric(rt_raw, errors="coerce").astype("float64")
    rt_min = rt_min.where(rt_min >= 0.0, np.nan)
    qval = (
        pd.to_numeric(raw["Detection Q Value"], errors="coerce").astype("float64")
        if "Detection Q Value" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)

    n_rows = len(raw)
    row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
    fname_s = (
        raw["File Name"].astype("string").fillna("").str.strip()
        if "File Name" in raw.columns
        else rep_name
    )
    out = pd.DataFrame(
        {
            "measurement_id": "qms:dc24_2026:mrmhr:" + row_nums,
            "dataset_id": "dc24_2026_mrmhr_thermostability",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD058188",
            "source_record_id": f"{fpath.name}:" + row_nums,
            "source_file": fpath.name,
            "source_locator": f"file={fpath.name};row=" + row_nums,
            "sample_id": "dc24_2026:mrmhr:" + rep_name,
            "sample_label": np.where(
                is_swath,
                "DC2.4 VACV 37C 10min " + rep_s + " (Skyline SWATH ref)",
                "DC2.4 VACV MRMHR " + temp_int_str + "C 10min " + rep_s,
            ),
            "condition_id": np.where(
                is_swath,
                "dc24_mrmhr_swath_ref_37c",
                "dc24_mrmhr_" + temp_int_str + "c",
            ),
            "control_condition_id": np.where(is_heated, "dc24_mrmhr_37c", ""),
            "contrast_group_id": "dc24_2026_mrmhr_thermal_10min",
            "biological_replicate": rep_s,
            "technical_replicate": "",
            "run_id": fname_s,
            "organism_name": "Mus musculus",
            "source_organism": np.where(is_irt, "Mus musculus", "Vaccinia virus"),
            "mhc_species": "Mus musculus",
            "cell_line_name": "DC2.4",
            "source_tissue": "bone marrow",
            "mhc_class": "I",
            "mhc_allele_set": _DC24_H2_I,
            "mhc_construct": "native_endogenous",
            "measured_pool": "hla_class_i_pulsed_viral_peptides",
            "extraction_method": "whole_cell_ip",
            "quantification_method": "MRMHR_Skyline_targeted_area_thermal_gradient",
            "peptide": pep,
            "peptide_modifications_raw": mods_raw,
            "parent_protein_raw": pname,
            "precursor_charge": charge,
            "quantity_kind": "area",
            "quantitative_value": area,
            "quantitative_raw": area.map(lambda v: f"{v:.6g}").astype("string"),
            "value_status": "observed",
            "measurement_unit": "peak_area",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
            "source_conflict_note": "",
            "instrument": "ZenoTOF 7600",
            "fragmentation": "CID",
            "acquisition_mode": np.where(is_swath, "ZenoSWATH", "MRMHR"),
            "ion_mobility_mode": "none",
            "alkylation_state": "unalkylated",
            "fdr_tier": "unknown",
            "prep_protocol": "acid_elution_ip",
            "ip_antibody": "28-14-8S;Y-3",
            "search_engine": "Skyline 22.2",
            "processing_pathway": "exogenous_peptide_loading",
            "perturbation_target": np.where(is_heated, "thermal_denaturation", ""),
            "perturbation_mode": np.where(is_heated, "other", "none"),
            "ms_id_evidence": "msms",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "identification_qvalue": qval,
            "retention_time_min": rt_min,
            "quant_metric": np.where(is_swath, "dia_fragment_area", "targeted_transition_area"),
            "quant_evidence_type": np.where(is_swath, "dia_library_match", "targeted_transition"),
            "temperature_c": temp_s,
            "incubation_time_min": 10.0,
        }
    )
    return _finalize_quantitative_frame(out)


def parse_hla_ligand_atlas_2025_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse HLA Ligand Atlas DIA (PMID 40887106 / PXD024837 + PXD024809) autopsy organs & JY dilutions (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("hla_ligand_atlas_2025_dia", {})
    pmid = int(reg.get("pmid", 40887106))
    study_label = str(
        reg.get("study_label")
        or "HLA Ligand Atlas DIA 2025 — Benign human autopsy organs & JY dilutions (OpenSWATH DIA, PXD024837/PXD024809)"
    )

    # Load DN12 full-haplotype first so overlapping runs with A02 retain DN12 rows cleanly.
    file_order = (
        ("AUT01-DN12_peptide_quantities.csv", "PXD024837;PMC12406853"),
        ("A02_peptide_quantities.csv", "PXD024837;PMC12406853"),
        ("Dilute_peptide_quantities.csv", "PXD024809;PMC12406853"),
    )
    seen_keys: set[tuple[str, str, str]] = set()
    parts: list[pd.DataFrame] = []

    for fname, accession in file_order:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(
            fpath,
            sep="\t",
            usecols=["run", "RT", "intensity", "peak_group_rank", "m_score", "sequence", "charge"],
        )
        if raw.empty:
            continue
        m_score = pd.to_numeric(raw["m_score"], errors="coerce").astype("float64")
        pgr = pd.to_numeric(raw["peak_group_rank"], errors="coerce").astype("float64")
        intensity = pd.to_numeric(raw["intensity"], errors="coerce").astype("float64")
        # Require true OpenSWATH/PyProphet detection (drop TRIC unaligned/requantified NaN padding).
        keep = m_score.notna() & pgr.notna() & intensity.notna() & intensity.gt(0.0)
        raw = raw.loc[keep].reset_index(drop=True)
        m_score = m_score.loc[keep].reset_index(drop=True)
        intensity = intensity.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        run_s = raw["run"].astype("string").fillna("").str.strip()
        seq_raw = raw["sequence"].astype("string").fillna("").str.strip()
        chg_s = (
            pd.to_numeric(raw["charge"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("")
        )
        # Deduplicate overlapping (run, sequence, charge) across DN12 & A02 exports.
        dedup_mask: list[bool] = []
        for r_tok, s_tok, c_tok in zip(
            run_s.tolist(), seq_raw.tolist(), chg_s.tolist(), strict=True
        ):
            k = (r_tok, s_tok, c_tok)
            if k in seen_keys:
                dedup_mask.append(False)
            else:
                seen_keys.add(k)
                dedup_mask.append(True)
        if not any(dedup_mask):
            continue
        dm = pd.Series(dedup_mask, index=raw.index)
        raw = raw.loc[dm].reset_index(drop=True)
        run_s = run_s.loc[dm].reset_index(drop=True)
        seq_raw = seq_raw.loc[dm].reset_index(drop=True)
        chg_s = chg_s.loc[dm].reset_index(drop=True)
        m_score = m_score.loc[dm].reset_index(drop=True)
        intensity = intensity.loc[dm].reset_index(drop=True)

        bare_pep = (
            seq_raw.str.replace(r"\(UniMod:\d+\)", "", regex=True)
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid_pep = bare_pep.str.len().ge(5)
        raw = raw.loc[valid_pep].reset_index(drop=True)
        run_s = run_s.loc[valid_pep].reset_index(drop=True)
        seq_raw = seq_raw.loc[valid_pep].reset_index(drop=True)
        chg_s = chg_s.loc[valid_pep].reset_index(drop=True)
        m_score = m_score.loc[valid_pep].reset_index(drop=True)
        intensity = intensity.loc[valid_pep].reset_index(drop=True)
        bare_pep = bare_pep.loc[valid_pep].reset_index(drop=True)
        if raw.empty:
            continue

        mods_raw = seq_raw.where(seq_raw.ne(bare_pep), "")
        rt_min = pd.to_numeric(raw["RT"], errors="coerce").astype("float64") / 60.0
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        qval = m_score.where((m_score >= 0.0) & (m_score <= 1.0), np.nan)

        # Parse donor / organ / JY dilution metadata per unique run
        run_meta: dict[str, tuple[str, str, str, str, str, str]] = {}
        for r_tok in run_s.unique().tolist():
            m_dn = re.search(r"(AUT01-DN\d+)_([A-Za-z]+)_W6-32.*DIA_#(\d+)", r_tok)
            if m_dn:
                donor = m_dn.group(1)
                organ_raw = m_dn.group(2)
                trep = f"tech{m_dn.group(3)}"
                tissue = _HLA_ATLAS_TISSUE_MAP.get(organ_raw.lower(), organ_raw.lower())
                alleles = _HLA_ATLAS_DONOR_ALLELES.get(donor, "")
                cond = f"hla_atlas_dia_{donor.lower()}_{tissue}"
                lbl = f"{donor} {tissue} W6/32 DIA {trep}"
                run_meta[r_tok] = ("", tissue, alleles, cond, lbl, trep)
            else:
                m_jy = re.search(r"(Dilution[0-9\-]+)_([^_]+)_DIA#(\d+)", r_tok)
                dil = m_jy.group(1) if m_jy else "dilution"
                conc = m_jy.group(2) if m_jy else ""
                trep = f"tech{m_jy.group(3)}" if m_jy else "tech1"
                cond = f"hla_atlas_dia_jy_{dil.lower().replace('-', '_')}"
                lbl = f"JY {dil} ({conc}) DIA {trep}"
                run_meta[r_tok] = (
                    "JY",
                    "blood",
                    _JY_HLA1,
                    cond,
                    lbl,
                    trep,
                )

        cell_s = run_s.map({k: v[0] for k, v in run_meta.items()}).astype("string")
        tis_s = run_s.map({k: v[1] for k, v in run_meta.items()}).astype("string")
        all_s = run_s.map({k: v[2] for k, v in run_meta.items()}).astype("string")
        cond_s = run_s.map({k: v[3] for k, v in run_meta.items()}).astype("string")
        lbl_s = run_s.map({k: v[4] for k, v in run_meta.items()}).astype("string")
        trep_s = run_s.map({k: v[5] for k, v in run_meta.items()}).astype("string")

        n_rows = len(raw)
        row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
        stem = Path(fname).stem.lower()
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:hla_atlas_dia:{stem}:" + row_nums,
                    "dataset_id": "hla_ligand_atlas_2025_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": accession,
                    "source_record_id": f"{fname}:" + row_nums,
                    "source_file": fname,
                    "source_locator": f"file={fname};row=" + row_nums,
                    "sample_id": "hla_atlas_dia:" + run_s,
                    "sample_label": lbl_s,
                    "condition_id": cond_s,
                    "control_condition_id": "",
                    "contrast_group_id": "",
                    "biological_replicate": "",
                    "technical_replicate": trep_s,
                    "run_id": run_s,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_s,
                    "source_tissue": tis_s,
                    "mhc_class": "I",
                    "mhc_allele_set": all_s,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "OpenSWATH_PyProphet_DIA_intensity",
                    "peptide": bare_pep,
                    "peptide_modifications_raw": mods_raw,
                    "parent_protein_raw": "",
                    "precursor_charge": chg_s,
                    "quantity_kind": "intensity",
                    "quantitative_value": intensity,
                    "quantitative_raw": intensity.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(
                        bare_pep.isin(_BIOGNOSYS_IRT_PEPTIDES),
                        "technical_standard_irt",
                        "admitted",
                    ),
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Fusion Lumos",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "unalkylated",
                    "fdr_tier": "moderate_le_5pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "OpenSWATH;PyProphet;TRIC",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "identification_qvalue": qval,
                    "retention_time_min": rt_min,
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_c1r_2023_dia_purcell(source_dir: str | Path) -> pd.DataFrame:
    """Parse Shahbazy 2023 (PMID 36796644 / PXD034539) C1R-A*02:01 & C1R-B*57:01 4-engine DIA benchmark (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("c1r_2023_dia_purcell", {})
    pmid = int(reg.get("pmid", 36796644))
    study_label = str(
        reg.get("study_label")
        or "Shahbazy 2023 — C1R-A*02:01 & C1R-B*57:01 multi-engine DIA benchmark & titration (PXD034539)"
    )

    parts: list[pd.DataFrame] = []
    csv_specs = (
        (
            "ResultsSummary_C1R-A0201_DIA_analysis.csv",
            "a0201_speclib",
            "C1R-A*02:01",
            _C1R_A0201_HLA1,
        ),
        (
            "ResultsSummary_C1R-B5701_DIA_analysis.csv",
            "b5701_speclib",
            "C1R-B*57:01",
            _C1R_B5701_HLA1,
        ),
        (
            "summary_results_C1RA0201_againstHybridSpecLib.csv",
            "a0201_hybrid",
            "C1R-A*02:01",
            _C1R_A0201_HLA1,
        ),
        (
            "summary_results_C1RB5701_againstHybridSpecLib.csv",
            "b5701_hybrid",
            "C1R-B*57:01",
            _C1R_B5701_HLA1,
        ),
    )

    for fname, arm_slug, cell_line, allele_set in csv_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath)
        if raw.empty:
            continue
        pep_col = raw.columns[0]
        peps = (
            raw[pep_col]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        for col in raw.columns[1:]:
            col_s = str(col).strip()
            m = re.match(r"^([rS]\d+)-(.+)$", col_s)
            rep_s = m.group(1) if m else col_s
            eng = m.group(2).strip() if m else "DIA"
            vals = pd.to_numeric(raw[col], errors="coerce").fillna(0)
            det = vals.eq(1) & peps.str.len().ge(5)
            if not bool(det.any()):
                continue
            sub_peps = peps.loc[det].reset_index(drop=True)
            n_obs = len(sub_peps)
            row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
            eng_slug = re.sub(r"[^a-z0-9]+", "", eng.lower())
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:c1r2023:{arm_slug}:{eng_slug}:{rep_s}:" + row_nums,
                        "dataset_id": "c1r_2023_dia_purcell",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD034539;PMC10060114",
                        "source_record_id": f"{fname}:{col_s}:" + row_nums,
                        "source_file": fname,
                        "source_locator": f"file={fname};col={col_s};idx=" + row_nums,
                        "sample_id": f"c1r2023:{arm_slug}:{eng_slug}:{rep_s}",
                        "sample_label": f"{cell_line} DIA {arm_slug} {eng} {rep_s}",
                        "condition_id": f"c1r2023_{arm_slug}_{eng_slug}",
                        "control_condition_id": "",
                        "contrast_group_id": f"c1r2023_{arm_slug.split('_', 1)[0]}_dia_search_mode",
                        "biological_replicate": rep_s,
                        "technical_replicate": "",
                        "run_id": f"{arm_slug}_{eng_slug}_{rep_s}",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": cell_line,
                        "source_tissue": "EBV-transformed B lymphoblastoid cell line",
                        "mhc_class": "I",
                        "mhc_allele_set": allele_set,
                        "mhc_construct": "mhc_transfectant",
                        "measured_pool": "hla_class_i_elution",
                        "extraction_method": "whole_cell_ip",
                        "quantification_method": "DIA_multi_engine_binary_detection_benchmark",
                        "peptide": sub_peps,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": "",
                        "precursor_charge": "",
                        "quantity_kind": "other",
                        "quantitative_value": np.nan,
                        "quantitative_raw": "",
                        "value_status": "observed",
                        "measurement_unit": "unknown",
                        "quantity_scale": "unknown",
                        "normalization_method": "",
                        "eligibility_status": np.where(
                            sub_peps.isin(_BIOGNOSYS_IRT_PEPTIDES),
                            "technical_standard_irt",
                            "admitted",
                        ),
                        "source_conflict_note": "",
                        "instrument": "Q Exactive Plus",
                        "fragmentation": "HCD",
                        "acquisition_mode": "DIA",
                        "ion_mobility_mode": "none",
                        "alkylation_state": "unalkylated",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": "acid_elution_ip",
                        "ip_antibody": "W6/32",
                        "search_engine": eng,
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": "",
                        "perturbation_mode": "none",
                        "ms_id_evidence": "msms",
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                        "is_match_between_runs": pd.Series(
                            False, index=range(n_obs), dtype="boolean"
                        ),
                        "quant_metric": "unknown",
                        "quant_evidence_type": "dia_library_match",
                    }
                )
            )

    tit_path = root / "ResultsSummary_TitrationData_C1R-B5701_DIA_analysis.xlsx"
    if tit_path.is_file():
        sheets = pd.read_excel(tit_path, sheet_name=None)
        for sheet_name, raw in sheets.items():
            eng = "PEAKS" if str(sheet_name).strip().upper() == "PEKAS" else str(sheet_name).strip()
            eng_slug = re.sub(r"[^a-z0-9]+", "", eng.lower())
            if raw.empty:
                continue
            pep_col = raw.columns[0]
            peps = (
                raw[pep_col]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.upper()
                .str.replace(_NON_AA_RE, "", regex=True)
            )
            for col in raw.columns[1:]:
                col_s = str(col).strip()
                m = re.match(r"^(DF[0-9\-]+)_r(\d+)$", col_s)
                dil_tok = m.group(1) if m else col_s
                rep_s = f"r{m.group(2)}" if m else "r1"
                vals = pd.to_numeric(raw[col], errors="coerce").fillna(0)
                det = vals.eq(1) & peps.str.len().ge(5)
                if not bool(det.any()):
                    continue
                sub_peps = peps.loc[det].reset_index(drop=True)
                n_obs = len(sub_peps)
                row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
                dil_slug = dil_tok.lower().replace("-", "_")
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": (
                                f"qms:c1r2023:titration:{eng_slug}:{dil_slug}:{rep_s}:" + row_nums
                            ),
                            "dataset_id": "c1r_2023_dia_purcell",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD034539;PMC10060114",
                            "source_record_id": f"{tit_path.name}:{sheet_name}:{col_s}:" + row_nums,
                            "source_file": tit_path.name,
                            "source_locator": (
                                f"file={tit_path.name};sheet={sheet_name};col={col_s};idx="
                                + row_nums
                            ),
                            "sample_id": f"c1r2023:titration:{eng_slug}:{dil_slug}:{rep_s}",
                            "sample_label": f"C1R-B*57:01 DIA titration {dil_tok} {eng} {rep_s}",
                            "condition_id": f"c1r2023_b5701_titration_{eng_slug}_{dil_slug}",
                            "control_condition_id": "",
                            "contrast_group_id": "",
                            "biological_replicate": rep_s,
                            "technical_replicate": "",
                            "run_id": f"titration_{eng_slug}_{dil_slug}_{rep_s}",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens",
                            "cell_line_name": "C1R-B*57:01",
                            "source_tissue": "EBV-transformed B lymphoblastoid cell line",
                            "mhc_class": "I",
                            "mhc_allele_set": _C1R_B5701_HLA1,
                            "mhc_construct": "mhc_transfectant",
                            "measured_pool": "hla_class_i_elution",
                            "extraction_method": "whole_cell_ip",
                            "quantification_method": "DIA_multi_engine_binary_detection_benchmark",
                            "peptide": sub_peps,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": "",
                            "precursor_charge": "",
                            "quantity_kind": "other",
                            "quantitative_value": np.nan,
                            "quantitative_raw": "",
                            "value_status": "observed",
                            "measurement_unit": "unknown",
                            "quantity_scale": "unknown",
                            "normalization_method": "",
                            "eligibility_status": np.where(
                                sub_peps.isin(_BIOGNOSYS_IRT_PEPTIDES),
                                "technical_standard_irt",
                                "admitted",
                            ),
                            "source_conflict_note": "",
                            "instrument": "Q Exactive Plus",
                            "fragmentation": "HCD",
                            "acquisition_mode": "DIA",
                            "ion_mobility_mode": "none",
                            "alkylation_state": "unalkylated",
                            "fdr_tier": "strict_le_1pct",
                            "prep_protocol": "acid_elution_ip",
                            "ip_antibody": "W6/32",
                            "search_engine": eng,
                            "processing_pathway": "endogenous_whole_cell",
                            "perturbation_target": "",
                            "perturbation_mode": "none",
                            "ms_id_evidence": "msms",
                            "quantification_level": "peptide",
                            "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                            "is_match_between_runs": pd.Series(
                                False, index=range(n_obs), dtype="boolean"
                            ),
                            "quant_metric": "unknown",
                            "quant_evidence_type": "dia_library_match",
                        }
                    )
                )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_santambrogio_2021_mouse_iab_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Clement/Santambrogio 2021 (PMID 33725478 / PXD023581) mouse spleen H2-IAb DIA mzid.gz (#1848)."""
    import gzip
    import xml.etree.ElementTree as ET

    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("santambrogio_2021_mouse_iab_dia", {})
    pmid = int(reg.get("pmid", 33725478))
    study_label = str(
        reg.get("study_label")
        or "Clement/Santambrogio 2021 — Mouse C57BL/6 vs Ob/Ob spleen H2-IAb MHC-II DIA (PXD023581)"
    )

    records: list[dict[str, Any]] = []
    for fpath in sorted(root.glob("*.mzid.gz")):
        fname = fpath.name
        m = re.match(r"peptides_(Control_BL6|OB_OB)_DIA_Rep(\d+)\.mzid\.gz$", fname, re.IGNORECASE)
        if not m:
            continue
        is_ob = m.group(1).upper() == "OB_OB"
        rep_s = f"Rep{m.group(2)}"
        run_slug = f"{'ob_ob' if is_ob else 'bl6_ctrl'}_dia_{rep_s.lower()}"

        with gzip.open(fpath, "rb") as fh:
            tree_root = ET.parse(fh).getroot()
        ns_uri = tree_root.tag.split("}")[0].strip("{") if "}" in tree_root.tag else ""
        ns = {"m": ns_uri} if ns_uri else {}
        p_tag = "m:" if ns else ""

        pep_map: dict[str, tuple[str, str]] = {}
        for p_el in tree_root.findall(f".//{p_tag}SequenceCollection/{p_tag}Peptide", ns):
            pid = p_el.attrib.get("id", "")
            seq_el = p_el.find(f"{p_tag}PeptideSequence", ns)
            seq = (
                _NON_AA_RE.sub("", (seq_el.text or "").strip().upper())
                if seq_el is not None
                else ""
            )
            if len(seq) < 5:
                continue
            mod_parts: list[str] = []
            for mod_el in p_el.findall(f"{p_tag}Modification", ns):
                loc = mod_el.attrib.get("location", "")
                res = mod_el.attrib.get("residues", "")
                delta = mod_el.attrib.get("monoisotopicMassDelta", "")
                cv = mod_el.find(f"{p_tag}cvParam", ns)
                cv_name = cv.attrib.get("name", "") if cv is not None else ""
                if cv_name:
                    mod_parts.append(f"{cv_name} ({res or loc})")
                elif delta:
                    mod_parts.append(f"{loc}{res}({delta})")
            pep_map[pid] = (seq, ";".join(mod_parts))

        ev_to_prot: dict[str, str] = {}
        for ev_el in tree_root.findall(f".//{p_tag}SequenceCollection/{p_tag}PeptideEvidence", ns):
            ev_id = ev_el.attrib.get("id", "")
            if ev_el.attrib.get("isDecoy", "false").lower() == "true":
                ev_to_prot[ev_id] = "__DECOY__"
            else:
                ev_to_prot[ev_id] = ev_el.attrib.get("dBSequence_ref", "").replace(
                    "DBSEQUENCE_", ""
                )

        agg: dict[tuple[str, str, str], tuple[int, str]] = {}
        for sii in tree_root.findall(f".//{p_tag}SpectrumIdentificationItem", ns):
            if sii.attrib.get("passThreshold", "true").lower() != "true":
                continue
            pref = sii.attrib.get("peptide_ref", "")
            if pref not in pep_map:
                continue
            prots: list[str] = []
            is_decoy = False
            for eref in sii.findall(f"{p_tag}PeptideEvidenceRef", ns):
                ref_id = eref.attrib.get("peptideEvidence_ref", "")
                p_val = ev_to_prot.get(ref_id, "")
                if p_val == "__DECOY__":
                    is_decoy = True
                elif p_val:
                    prots.append(p_val)
            if is_decoy:
                continue
            seq, mods_raw = pep_map[pref]
            chg = sii.attrib.get("chargeState", "").strip()
            k = (seq, mods_raw, chg)
            prev_n, prev_prot = agg.get(k, (0, ""))
            agg[k] = (prev_n + 1, prev_prot or (";".join(dict.fromkeys(prots))[:200]))

        for idx, ((seq, mods_raw, chg), (n_psms, prot)) in enumerate(sorted(agg.items()), start=1):
            records.append(
                {
                    "measurement_id": f"qms:santambrogio2021:{run_slug}:{idx}",
                    "dataset_id": "santambrogio_2021_mouse_iab_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD023581;PMC8046741",
                    "source_record_id": f"{fname}:{idx}",
                    "source_file": fname,
                    "source_locator": f"file={fname};group={idx}",
                    "sample_id": f"santambrogio2021:{run_slug}",
                    "sample_label": (
                        f"Mouse {'Ob/Ob' if is_ob else 'C57BL/6 control'} spleen H2-IAb DIA {rep_s}"
                    ),
                    "condition_id": (
                        "santambrogio_2021_ob_ob" if is_ob else "santambrogio_2021_bl6_control"
                    ),
                    "control_condition_id": "santambrogio_2021_bl6_control" if is_ob else "",
                    "contrast_group_id": "santambrogio_2021_ob_ob_vs_bl6",
                    "biological_replicate": rep_s,
                    "technical_replicate": "",
                    "run_id": run_slug,
                    "organism_name": "Mus musculus",
                    "source_organism": "Mus musculus",
                    "mhc_species": "Mus musculus",
                    "cell_line_name": "",
                    "source_tissue": "spleen",
                    "mhc_class": "II",
                    "mhc_allele_set": "H2-IAb",
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_ii_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "DIA_PEAKS_mzid_psm_count",
                    "peptide": seq,
                    "peptide_modifications_raw": mods_raw,
                    "parent_protein_raw": prot,
                    "precursor_charge": chg,
                    "quantity_kind": "psm_count",
                    "quantitative_value": float(n_psms),
                    "quantitative_raw": str(n_psms),
                    "value_status": "observed",
                    "measurement_unit": "psm_count",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "instrument": "Q Exactive HF",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "alkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "M5/114",
                    "search_engine": "PEAKS Studio 10.5",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "Lep" if is_ob else "",
                    "perturbation_mode": "loss_of_function" if is_ob else "none",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": False,
                    "is_match_between_runs": False,
                    "n_supporting_psms": n_psms,
                    "quant_metric": "psm_count",
                    "quant_evidence_type": "dia_library_match",
                }
            )

    if not records:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.DataFrame(records))


def parse_excedion_2025_ethcd_hla(source_dir: str | Path) -> pd.DataFrame:
    """Parse Excedion 2025 (PMID 40812732 / PXD064573) Orbitrap Excedion Pro EThcD vs HCD PSMs (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("excedion_2025_ethcd_hla", {})
    pmid = int(reg.get("pmid", 40812732))
    study_label = str(
        reg.get("study_label")
        or "Excedion 2025 — Orbitrap Excedion Pro paired EThcD vs HCD HLA-I on JY, GR, Jurkat (PXD064573)"
    )

    line_meta: dict[str, tuple[str, str, str]] = {
        "jy": ("JY", "EBV-transformed B lymphoblastoid cell line", _JY_HLA1),
        "gr": ("GR", "EBV-transformed B lymphoblastoid cell line", _GR_HLA1),
        "jurkat": ("Jurkat", "T-cell acute lymphoblastic leukemia", _JURKAT_HLA1),
    }

    parts: list[pd.DataFrame] = []
    wb_specs = (
        ("Immunopeptidomics_data.xlsx", "main", 60.0),
        ("Immunopeptidomics_PTMs_data.xlsx", "ptm", 600_000.0),
    )
    for fname, tag, rt_divisor in wb_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_excel(
            fpath,
            usecols=[
                "Spectrum File",
                "Peptide",
                "Charge",
                "Retention",
                "Assigned Modifications",
                "Protein",
            ],
        )
        if raw.empty:
            continue
        pep = (
            raw["Peptide"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = pep.str.len().ge(5)
        raw = raw.loc[valid].reset_index(drop=True)
        pep = pep.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        sf_base = (
            raw["Spectrum File"]
            .astype("string")
            .fillna("")
            .map(lambda s: Path(str(s).replace("\\", "/")).name)
        )
        mods = raw["Assigned Modifications"].astype("string").fillna("").str.strip()
        chg = (
            pd.to_numeric(raw["Charge"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("")
        )
        rt_min = pd.to_numeric(raw["Retention"], errors="coerce").astype("float64") / rt_divisor
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        prot = raw["Protein"].astype("string").fillna("").str.strip()

        work = pd.DataFrame(
            {
                "sf": sf_base,
                "pep": pep,
                "mods": mods,
                "chg": chg,
                "rt": rt_min,
                "prot": prot,
            }
        )
        agg = (
            work.groupby(["sf", "pep", "mods", "chg"], sort=False, as_index=False)
            .agg(
                n_psms=("pep", "size"),
                rt_med=("rt", "median"),
                prot_first=("prot", "first"),
            )
            .reset_index(drop=True)
        )

        run_info: dict[str, tuple[str, str, str, str, str, str]] = {}
        for sf in agg["sf"].unique().tolist():
            low = sf.lower()
            is_ethcd = "etd-sa30" in low or "ethcd" in low
            frag = "EThcD" if is_ethcd else "HCD"
            method_gen = "old" if "_old_" in low else "new"
            if "jurkat" in low:
                lk = "jurkat"
            elif "gr-sample" in low or "_gr_" in low:
                lk = "gr"
            else:
                lk = "jy"
            m_rep = re.search(r"sample_0?(\d+)", low)
            rep_s = f"R{m_rep.group(1)}" if m_rep else "R1"
            run_info[sf] = (
                lk,
                frag,
                method_gen,
                rep_s,
                Path(sf).stem,
                f"{lk}_{method_gen}_{frag.lower()}_{rep_s}",
            )

        lk_s = agg["sf"].map({k: v[0] for k, v in run_info.items()})
        frag_s = agg["sf"].map({k: v[1] for k, v in run_info.items()}).astype("string")
        gen_s = agg["sf"].map({k: v[2] for k, v in run_info.items()}).astype("string")
        rep_s = agg["sf"].map({k: v[3] for k, v in run_info.items()}).astype("string")
        run_s = agg["sf"].map({k: v[4] for k, v in run_info.items()}).astype("string")
        cell_s = lk_s.map({k: v[0] for k, v in line_meta.items()}).astype("string")
        tis_s = lk_s.map({k: v[1] for k, v in line_meta.items()}).astype("string")
        all_s = lk_s.map({k: v[2] for k, v in line_meta.items()}).astype("string")
        is_eth = frag_s.eq("EThcD")

        cond_base = "excedion2025_" + tag + "_" + lk_s.astype("string") + "_" + gen_s
        cond_s = cond_base + "_" + frag_s.str.lower()
        ctrl_s = pd.Series(np.where(is_eth, cond_base + "_hcd", ""), dtype="string")
        n_rows = len(agg)
        row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
        npsms_s = agg["n_psms"].astype("Int64")

        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:excedion2025:{tag}:" + row_nums,
                    "dataset_id": "excedion_2025_ethcd_hla",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD064573",
                    "source_record_id": f"{fname}:" + row_nums,
                    "source_file": fname,
                    "source_locator": f"file={fname};group=" + row_nums,
                    "sample_id": f"excedion2025:{tag}:" + run_s,
                    "sample_label": cell_s
                    + " "
                    + frag_s
                    + " ("
                    + gen_s
                    + ", "
                    + tag
                    + ") "
                    + rep_s,
                    "condition_id": cond_s,
                    "control_condition_id": ctrl_s,
                    "contrast_group_id": cond_base + "_ethcd_vs_hcd",
                    "biological_replicate": rep_s,
                    "technical_replicate": rep_s,
                    "run_id": run_s,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_s,
                    "source_tissue": tis_s,
                    "mhc_class": "I",
                    "mhc_allele_set": all_s,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "FragPipe_PSM_count_EThcD_vs_HCD",
                    "peptide": agg["pep"],
                    "peptide_modifications_raw": agg["mods"],
                    "parent_protein_raw": agg["prot_first"],
                    "precursor_charge": agg["chg"],
                    "quantity_kind": "psm_count",
                    "quantitative_value": agg["n_psms"].astype("float64"),
                    "quantitative_raw": npsms_s.astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "psm_count",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Excedion Pro",
                    "fragmentation": frag_s,
                    "acquisition_mode": "DDA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "open_cysteinylation",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "FragPipe 22.0;MSFragger",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": np.where(is_eth, "fragmentation_ethcd", ""),
                    "perturbation_mode": np.where(is_eth, "other", "none"),
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "n_supporting_psms": npsms_s,
                    "retention_time_min": agg["rt_med"].astype("float64"),
                    "quant_metric": "psm_count",
                    "quant_evidence_type": "msms_direct",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_panc1_2025_zenoswath_brp(source_dir: str | Path) -> pd.DataFrame:
    """Parse PANC-1 2025 (PMID 40639727 / PXD054360 + PXD054417) ZenoSWATH-DIA vs DDA & bRP library (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("panc1_2025_zenoswath_brp", {})
    pmid = int(reg.get("pmid", 40639727))
    study_label = str(
        reg.get("study_label")
        or "PANC-1 2025 — ZenoSWATH-DIA vs DDA low-input (± IFN-gamma) & bRP library (PXD054360/PXD054417)"
    )
    parts: list[pd.DataFrame] = []

    # 1. 18 low-input ZenoSWATH-DIA runs (DIA-NN report)
    dia_path = root / "Panc1_HLAp_Small_DIA_DIANN_main_Report.tsv"
    if dia_path.is_file():
        raw = pd.read_csv(
            dia_path,
            sep="\t",
            usecols=[
                "Run",
                "Protein.Ids",
                "Genes",
                "Modified.Sequence",
                "Stripped.Sequence",
                "Precursor.Charge",
                "Q.Value",
                "PEP",
                "Precursor.Quantity",
                "RT",
                "iRT",
                "Predicted.iRT",
            ],
        )
        if not raw.empty:
            pep = (
                raw["Stripped.Sequence"]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.upper()
                .str.replace(_NON_AA_RE, "", regex=True)
            )
            qty = pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
            qval = pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
            keep = pep.str.len().ge(5) & qty.notna() & qty.gt(0.0) & (qval.isna() | qval.le(0.01))
            raw = raw.loc[keep].reset_index(drop=True)
            pep = pep.loc[keep].reset_index(drop=True)
            qty = qty.loc[keep].reset_index(drop=True)
            qval = qval.loc[keep].reset_index(drop=True)
            if not raw.empty:
                run_s = raw["Run"].astype("string").fillna("").str.strip()
                ext = run_s.str.extract(r"_(0h|72h)_(1e6|5e6|1e7)_r(\d+)", flags=re.IGNORECASE)
                tp_s = ext[0].fillna("0h").str.lower().astype("string")
                cells_s = ext[1].fillna("1e7").str.lower().astype("string")
                rep_s = "r" + ext[2].fillna("1").astype("string")
                is_ifng = tp_s.eq("72h")

                pids = raw["Protein.Ids"].astype("string").fillna("").str.strip()
                genes = raw["Genes"].astype("string").fillna("").str.strip()
                is_irt = pids.str.contains("biognosys|irt", case=False, regex=True) | pep.isin(
                    _BIOGNOSYS_IRT_PEPTIDES
                )
                mod_seq = raw["Modified.Sequence"].astype("string").fillna("").str.strip()
                mods_raw = mod_seq.where(mod_seq.ne(pep), "")
                charge = (
                    pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
                    .astype("Int64")
                    .astype("string")
                    .fillna("")
                )
                pep_err = pd.to_numeric(raw["PEP"], errors="coerce").astype("float64")
                pep_err = pep_err.where((pep_err >= 0.0) & (pep_err <= 1.0), np.nan)
                rt_min = pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
                rt_min = rt_min.where(rt_min >= 0.0, np.nan)
                irt_v = pd.to_numeric(raw["iRT"], errors="coerce").astype("float64")
                irt_p = pd.to_numeric(raw["Predicted.iRT"], errors="coerce").astype("float64")

                n_rows = len(raw)
                row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": "qms:panc1_2025:zenoswath:" + row_nums,
                            "dataset_id": "panc1_2025_zenoswath_brp",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD054417",
                            "source_record_id": f"{dia_path.name}:" + row_nums,
                            "source_file": dia_path.name,
                            "source_locator": f"file={dia_path.name};row=" + row_nums,
                            "sample_id": "panc1_2025:zenoswath:"
                            + tp_s
                            + "_"
                            + cells_s
                            + "_"
                            + rep_s,
                            # Acquisition-agnostic sample_label for exact dia_vs_dda pairing (#1852)
                            "sample_label": "PANC-1 " + tp_s + " " + cells_s,
                            "condition_id": "panc1_2025_zenoswath_" + tp_s + "_" + cells_s,
                            "control_condition_id": np.where(
                                is_ifng, "panc1_2025_zenoswath_0h_" + cells_s, ""
                            ),
                            "contrast_group_id": "panc1_2025_zenoswath_ifng_" + cells_s,
                            "biological_replicate": rep_s,
                            "technical_replicate": "",
                            "run_id": run_s,
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens",
                            "cell_line_name": "PANC-1",
                            "source_tissue": "Pancreatic ductal adenocarcinoma",
                            "mhc_class": "I",
                            "mhc_allele_set": _PANC1_HLA1,
                            "mhc_construct": "native_endogenous",
                            "measured_pool": "hla_class_i_elution",
                            "extraction_method": "whole_cell_ip",
                            "quantification_method": "ZenoSWATH_DIA_vs_DDA_and_bRP_library",
                            "peptide": pep,
                            "peptide_modifications_raw": mods_raw,
                            "parent_protein_raw": pids.where(
                                genes.eq(""), pids + " (" + genes + ")"
                            ),
                            "precursor_charge": charge,
                            "quantity_kind": "intensity",
                            "quantitative_value": qty,
                            "quantitative_raw": qty.map(lambda v: f"{v:.6g}").astype("string"),
                            "value_status": "observed",
                            "measurement_unit": "arbitrary_intensity",
                            "quantity_scale": "raw",
                            "normalization_method": "",
                            "eligibility_status": np.where(
                                is_irt, "technical_standard_irt", "admitted"
                            ),
                            "source_conflict_note": "",
                            "instrument": "ZenoTOF 7600",
                            "fragmentation": "CID",
                            "acquisition_mode": "ZenoSWATH",
                            "ion_mobility_mode": "none",
                            "alkylation_state": "unalkylated",
                            "fdr_tier": "strict_le_1pct",
                            "prep_protocol": "acid_elution_ip",
                            "ip_antibody": "W6/32",
                            "search_engine": "DIA-NN",
                            "processing_pathway": "endogenous_whole_cell",
                            "perturbation_target": np.where(is_ifng, "IFNG", ""),
                            "perturbation_mode": np.where(is_ifng, "cytokine", "none"),
                            "ms_id_evidence": "msms",
                            "quantification_level": "precursor",
                            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                            "is_match_between_runs": pd.Series(
                                False, index=range(n_rows), dtype="boolean"
                            ),
                            "identification_qvalue": qval,
                            "identification_pep": pep_err,
                            "retention_time_min": rt_min,
                            "irt": irt_v,
                            "irt_predicted": irt_p,
                            "quant_metric": "dia_precursor_quantity",
                            "quant_evidence_type": "dia_library_match",
                        }
                    )
                )

    # 2. 18 matched low-input DDA runs (FragPipe combined_peptide_output)
    dda_path = root / "Panc1_HLAp_Small_input_DDA_FragPipe_combined_peptide_output.tsv"
    if dda_path.is_file():
        raw = pd.read_csv(dda_path, sep="\t")
        if not raw.empty and "Peptide Sequence" in raw.columns:
            peps = (
                raw["Peptide Sequence"]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.upper()
                .str.replace(_NON_AA_RE, "", regex=True)
            )
            prot = (
                raw["Protein ID"].astype("string").fillna("").str.strip()
                if "Protein ID" in raw.columns
                else pd.Series("", index=raw.index, dtype="string")
            )
            gene = (
                raw["Gene"].astype("string").fillna("").str.strip()
                if "Gene" in raw.columns
                else pd.Series("", index=raw.index, dtype="string")
            )
            parent = prot.where(gene.eq(""), prot + " (" + gene + ")")
            chgs = (
                raw["Charges"].astype("string").fillna("").str.split(",").str[0].str.strip()
                if "Charges" in raw.columns
                else pd.Series("", index=raw.index, dtype="string")
            )
            int_cols = [
                c
                for c in raw.columns
                if str(c).endswith(" Intensity") and not str(c).endswith(" MaxLFQ Intensity")
            ]
            for col in int_cols:
                arm_tok = str(col)[: -len(" Intensity")].strip()
                m = re.match(r"^(0h|72h)_(1e6|5e6|1e7)_(\d+)$", arm_tok, re.IGNORECASE)
                if not m:
                    continue
                tp = m.group(1).lower()
                cells = m.group(2).lower()
                rep_s = f"r{m.group(3)}"
                is_ifng = tp == "72h"
                qty = pd.to_numeric(raw[col], errors="coerce").astype("float64")
                sc_col = f"{arm_tok} Spectral Count"
                mt_col = f"{arm_tok} Match Type"
                sc = (
                    pd.to_numeric(raw[sc_col], errors="coerce").astype("Int64")
                    if sc_col in raw.columns
                    else pd.Series(pd.NA, index=raw.index, dtype="Int64")
                )
                mt = (
                    raw[mt_col].astype("string").fillna("")
                    if mt_col in raw.columns
                    else pd.Series("MS/MS", index=raw.index, dtype="string")
                )
                obs = peps.str.len().ge(5) & ((qty.notna() & qty.gt(0.0)) | (sc.notna() & sc.gt(0)))
                if not bool(obs.any()):
                    continue
                idx = raw.index[obs]
                n_obs = len(idx)
                sub_peps = peps.loc[idx].reset_index(drop=True)
                sub_qty = qty.loc[idx].reset_index(drop=True)
                sub_qty = sub_qty.where(sub_qty.gt(0.0), np.nan)
                sub_sc = sc.loc[idx].reset_index(drop=True)
                sub_mt = mt.loc[idx].reset_index(drop=True)
                has_val = sub_qty.notna()
                ms_ev, q_ev, is_mbr = _fragpipe_match_type_fields(
                    sub_mt, pd.Series(True, index=range(n_obs))
                )
                row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
                sub_prot = parent.loc[idx].reset_index(drop=True)
                is_irt = sub_prot.str.contains(
                    "biognosys|irt", case=False, regex=True
                ) | sub_peps.isin(_BIOGNOSYS_IRT_PEPTIDES)
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": f"qms:panc1_2025:dda:{arm_tok}:" + row_nums,
                            "dataset_id": "panc1_2025_zenoswath_brp",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD054360",
                            "source_record_id": f"{dda_path.name}:{arm_tok}:" + row_nums,
                            "source_file": dda_path.name,
                            "source_locator": f"file={dda_path.name};arm={arm_tok};idx=" + row_nums,
                            "sample_id": f"panc1_2025:dda:{tp}_{cells}_{rep_s}",
                            "sample_label": f"PANC-1 {tp} {cells}",
                            "condition_id": f"panc1_2025_dda_{tp}_{cells}",
                            "control_condition_id": f"panc1_2025_dda_0h_{cells}" if is_ifng else "",
                            "contrast_group_id": f"panc1_2025_dda_ifng_{cells}",
                            "biological_replicate": rep_s,
                            "technical_replicate": "",
                            "run_id": f"dda_{arm_tok}",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens",
                            "cell_line_name": "PANC-1",
                            "source_tissue": "Pancreatic ductal adenocarcinoma",
                            "mhc_class": "I",
                            "mhc_allele_set": _PANC1_HLA1,
                            "mhc_construct": "native_endogenous",
                            "measured_pool": "hla_class_i_elution",
                            "extraction_method": "whole_cell_ip",
                            "quantification_method": "ZenoSWATH_DIA_vs_DDA_and_bRP_library",
                            "peptide": sub_peps,
                            "peptide_modifications_raw": "",
                            "parent_protein_raw": sub_prot,
                            "precursor_charge": chgs.loc[idx].reset_index(drop=True),
                            "quantity_kind": np.where(has_val, "intensity", "psm_count"),
                            "quantitative_value": np.where(
                                has_val, sub_qty, sub_sc.astype("float64")
                            ),
                            "quantitative_raw": pd.Series(
                                np.where(
                                    has_val,
                                    sub_qty.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype(
                                        "string"
                                    ),
                                    sub_sc.astype("string").fillna(""),
                                ),
                                dtype="string",
                            ),
                            "value_status": "observed",
                            "measurement_unit": np.where(
                                has_val, "arbitrary_intensity", "psm_count"
                            ),
                            "quantity_scale": "raw",
                            "normalization_method": "",
                            "eligibility_status": np.where(
                                is_irt, "technical_standard_irt", "admitted"
                            ),
                            "source_conflict_note": "",
                            "instrument": "ZenoTOF 7600",
                            "fragmentation": "CID",
                            "acquisition_mode": "DDA",
                            "ion_mobility_mode": "none",
                            "alkylation_state": "unalkylated",
                            "fdr_tier": "strict_le_1pct",
                            "prep_protocol": "acid_elution_ip",
                            "ip_antibody": "W6/32",
                            "search_engine": "FragPipe;MSFragger",
                            "processing_pathway": "endogenous_whole_cell",
                            "perturbation_target": "IFNG" if is_ifng else "",
                            "perturbation_mode": "cytokine" if is_ifng else "none",
                            "ms_id_evidence": ms_ev,
                            "quantification_level": "peptide",
                            "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                            "is_match_between_runs": is_mbr,
                            "n_supporting_psms": sub_sc,
                            "quant_metric": np.where(has_val, "ms1_intensity", "psm_count"),
                            "quant_evidence_type": q_ev,
                        }
                    )
                )

    # 3. High-pH RP fractionated deep DDA library
    brp_path = root / "Panc1_HLAp_HPH_RP_Library_FragPipe_peptide_output.tsv"
    if brp_path.is_file():
        raw = pd.read_csv(brp_path, sep="\t")
        if not raw.empty and "Peptide" in raw.columns:
            peps = (
                raw["Peptide"]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.upper()
                .str.replace(_NON_AA_RE, "", regex=True)
            )
            valid = peps.str.len().ge(5)
            raw = raw.loc[valid].reset_index(drop=True)
            peps = peps.loc[valid].reset_index(drop=True)
            if not raw.empty:
                qty = pd.to_numeric(raw["Intensity"], errors="coerce").astype("float64")
                qty = qty.where(qty.gt(0.0), np.nan)
                sc = pd.to_numeric(raw["Spectral Count"], errors="coerce").astype("Int64")
                mods = (
                    raw["Assigned Modifications"].astype("string").fillna("").str.strip()
                    if "Assigned Modifications" in raw.columns
                    else pd.Series("", index=raw.index, dtype="string")
                )
                prot = raw["Protein ID"].astype("string").fillna("").str.strip()
                gene = raw["Gene"].astype("string").fillna("").str.strip()
                parent = prot.where(gene.eq(""), prot + " (" + gene + ")")
                chg = raw["Charges"].astype("string").fillna("").str.split(",").str[0].str.strip()
                is_irt = parent.str.contains("biognosys|irt", case=False, regex=True) | peps.isin(
                    _BIOGNOSYS_IRT_PEPTIDES
                )
                n_rows = len(raw)
                row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
                has_val = qty.notna()
                parts.append(
                    pd.DataFrame(
                        {
                            "measurement_id": "qms:panc1_2025:brp_lib:" + row_nums,
                            "dataset_id": "panc1_2025_zenoswath_brp",
                            "pmid": pmid,
                            "study_label": study_label,
                            "source_accession": "PXD054360",
                            "source_record_id": f"{brp_path.name}:" + row_nums,
                            "source_file": brp_path.name,
                            "source_locator": f"file={brp_path.name};row=" + row_nums,
                            "sample_id": "panc1_2025:brp_library",
                            "sample_label": "PANC-1 high-pH RP fractionated DDA library",
                            "condition_id": "panc1_2025_brp_library",
                            "control_condition_id": "",
                            "contrast_group_id": "",
                            "biological_replicate": "brp_pool",
                            "technical_replicate": "",
                            "run_id": "panc1_hph_rp_library",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "Homo sapiens",
                            "cell_line_name": "PANC-1",
                            "source_tissue": "Pancreatic ductal adenocarcinoma",
                            "mhc_class": "I",
                            "mhc_allele_set": _PANC1_HLA1,
                            "mhc_construct": "native_endogenous",
                            "measured_pool": "hla_class_i_elution",
                            "extraction_method": "whole_cell_ip",
                            "quantification_method": "ZenoSWATH_DIA_vs_DDA_and_bRP_library",
                            "peptide": peps,
                            "peptide_modifications_raw": mods,
                            "parent_protein_raw": parent,
                            "precursor_charge": chg,
                            "quantity_kind": np.where(has_val, "intensity", "psm_count"),
                            "quantitative_value": np.where(has_val, qty, sc.astype("float64")),
                            "quantitative_raw": pd.Series(
                                np.where(
                                    has_val,
                                    qty.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype(
                                        "string"
                                    ),
                                    sc.astype("string").fillna(""),
                                ),
                                dtype="string",
                            ),
                            "value_status": "observed",
                            "measurement_unit": np.where(
                                has_val, "arbitrary_intensity", "psm_count"
                            ),
                            "quantity_scale": "raw",
                            "normalization_method": "",
                            "eligibility_status": np.where(
                                is_irt, "technical_standard_irt", "admitted"
                            ),
                            "source_conflict_note": "",
                            "instrument": "ZenoTOF 7600",
                            "fragmentation": "CID",
                            "acquisition_mode": "DDA",
                            "ion_mobility_mode": "none",
                            "alkylation_state": "unalkylated",
                            "fdr_tier": "strict_le_1pct",
                            "prep_protocol": "high_ph_rp_fractionation",
                            "ip_antibody": "W6/32",
                            "search_engine": "FragPipe;MSFragger",
                            "processing_pathway": "endogenous_whole_cell",
                            "perturbation_target": "",
                            "perturbation_mode": "none",
                            "ms_id_evidence": "msms",
                            "quantification_level": "peptide",
                            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                            "is_match_between_runs": pd.Series(
                                False, index=range(n_rows), dtype="boolean"
                            ),
                            "n_supporting_psms": sc,
                            "quant_metric": np.where(has_val, "ms1_intensity", "psm_count"),
                            "quant_evidence_type": "msms_direct",
                        }
                    )
                )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_zenotof_2026_excid_phospho(source_dir: str | Path) -> pd.DataFrame:
    """Parse ZenoTOF 2026 (PXD070392) C1R-A*02:01 (I/II) & PANC-1 (± IFN-gamma) ZrIMAC ExCID vs CID (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("zenotof_2026_excid_phospho", {})
    study_label = str(
        reg.get("study_label")
        or "ZenoTOF 2026 — C1R-A*02:01 (I/II) & PANC-1 (± IFN-gamma) ZrIMAC ExCID vs CID phospho (PXD070392)"
    )
    parts: list[pd.DataFrame] = []

    file_specs = (
        ("240731_C1RA2_I-II_ZrIMAC_CID-ExCID_Acq_231225_FP22_peptides.tsv", "c1r"),
        ("250308_Panc1_IFNg_ZrIMAC_CID-ExCID_Acq_250305_FP22_peptides.tsv", "panc1"),
    )
    for fname, cohort in file_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath, sep="\t")
        if raw.empty or "Peptide Sequence" not in raw.columns:
            continue
        peps = (
            raw["Peptide Sequence"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        prot = raw["Protein ID"].astype("string").fillna("").str.strip()
        gene = raw["Gene"].astype("string").fillna("").str.strip()
        parent = prot.where(gene.eq(""), prot + " (" + gene + ")")
        chgs = raw["Charges"].astype("string").fillna("").str.split(",").str[0].str.strip()
        int_cols = [
            c
            for c in raw.columns
            if str(c).endswith(" Intensity") and not str(c).endswith(" MaxLFQ Intensity")
        ]
        for col in int_cols:
            arm_tok = str(col)[: -len(" Intensity")].strip()
            if cohort == "c1r":
                m = re.match(r"^(CIIMix|W632)_(Tot|tot|pSTY)_(CID|EADCID|ExCID)_(\d+)$", arm_tok)
                if not m:
                    continue
                is_c2 = m.group(1) == "CIIMix"
                is_phospho = m.group(2).lower() == "psty"
                is_excid = m.group(3) in {"EADCID", "ExCID"}
                rep_s = f"r{m.group(4)}"
                cell_line = "C1R-A*02:01"
                tissue = "blood"
                mhc_cls = "II" if is_c2 else "I"
                allele_set = _C1R_HLA2 if is_c2 else _C1R_A0201_HLA1
                mhc_con = "native_endogenous" if is_c2 else "mhc_transfectant"
                ip_ab = "B7/21;SPV-L3;LB3.1" if is_c2 else "W6/32"
                pool = (
                    ("hla_class_ii_phospho_zrimac" if is_phospho else "hla_class_ii_elution")
                    if is_c2
                    else ("hla_class_i_phospho_zrimac" if is_phospho else "hla_class_i_elution")
                )
                frag = "ExCID" if is_excid else "CID"
                base_cond = (
                    f"zenotof2026_c1r_{'c2' if is_c2 else 'c1'}_{'psty' if is_phospho else 'tot'}"
                )
                cond_id = f"{base_cond}_{frag.lower()}"
                ctrl_id = f"{base_cond}_cid" if is_excid else ""
                cg_id = f"{base_cond}_excid_vs_cid"
                pert_tgt = "fragmentation_excid" if is_excid else ""
                pert_mode = "other" if is_excid else "none"
                slbl = f"C1R-A*02:01 {'HLA-II' if is_c2 else 'HLA-I'} {'pSTY' if is_phospho else 'total'} {frag} {rep_s}"
            else:
                m = re.match(r"^Panc1_(0h|72h)_(Tot|tot|pSTY)_(CID|EADCID|ExCID)_(\d+)$", arm_tok)
                if not m:
                    continue
                is_ifng = m.group(1) == "72h"
                is_phospho = m.group(2).lower() == "psty"
                is_excid = m.group(3) in {"EADCID", "ExCID"}
                rep_s = f"r{m.group(4)}"
                cell_line = "PANC-1"
                tissue = "pancreas"
                mhc_cls = "I"
                allele_set = _PANC1_HLA1
                mhc_con = "native_endogenous"
                ip_ab = "W6/32"
                pool = "hla_class_i_phospho_zrimac" if is_phospho else "hla_class_i_elution"
                frag = "ExCID" if is_excid else "CID"
                tp = m.group(1)
                frac = "psty" if is_phospho else "tot"
                cond_id = f"zenotof2026_panc1_{tp}_{frac}_{frag.lower()}"
                if is_excid:
                    ctrl_id = f"zenotof2026_panc1_{tp}_{frac}_cid"
                    cg_id = f"zenotof2026_panc1_{tp}_{frac}_excid_vs_cid"
                    pert_tgt = "fragmentation_excid;IFNG" if is_ifng else "fragmentation_excid"
                    pert_mode = "other"
                elif is_ifng:
                    ctrl_id = f"zenotof2026_panc1_0h_{frac}_cid"
                    cg_id = f"zenotof2026_panc1_ifng_{frac}_cid"
                    pert_tgt = "IFNG"
                    pert_mode = "cytokine"
                else:
                    ctrl_id = ""
                    cg_id = f"zenotof2026_panc1_0h_{frac}_excid_vs_cid"
                    pert_tgt = ""
                    pert_mode = "none"
                slbl = f"PANC-1 {tp} {'pSTY' if is_phospho else 'total'} {frag} {rep_s}"

            qty = pd.to_numeric(raw[col], errors="coerce").astype("float64")
            sc_col = f"{arm_tok} Spectral Count"
            mt_col = f"{arm_tok} Match Type"
            sc = (
                pd.to_numeric(raw[sc_col], errors="coerce").astype("Int64")
                if sc_col in raw.columns
                else pd.Series(pd.NA, index=raw.index, dtype="Int64")
            )
            mt = (
                raw[mt_col].astype("string").fillna("")
                if mt_col in raw.columns
                else pd.Series("MS/MS", index=raw.index, dtype="string")
            )
            obs = peps.str.len().ge(5) & ((qty.notna() & qty.gt(0.0)) | (sc.notna() & sc.gt(0)))
            if not bool(obs.any()):
                continue
            idx = raw.index[obs]
            n_obs = len(idx)
            sub_peps = peps.loc[idx].reset_index(drop=True)
            sub_qty = qty.loc[idx].reset_index(drop=True)
            sub_qty = sub_qty.where(sub_qty.gt(0.0), np.nan)
            sub_sc = sc.loc[idx].reset_index(drop=True)
            sub_mt = mt.loc[idx].reset_index(drop=True)
            has_val = sub_qty.notna()
            ms_ev, q_ev, is_mbr = _fragpipe_match_type_fields(
                sub_mt, pd.Series(True, index=range(n_obs))
            )
            row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
            sub_prot = parent.loc[idx].reset_index(drop=True)
            is_irt = sub_prot.str.contains("biognosys|irt", case=False, regex=True) | sub_peps.isin(
                _BIOGNOSYS_IRT_PEPTIDES
            )
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:zenotof2026:{cohort}:{arm_tok}:" + row_nums,
                        "dataset_id": "zenotof_2026_excid_phospho",
                        "pmid": pd.Series(pd.NA, index=range(n_obs), dtype="Int64"),
                        "study_label": study_label,
                        "source_accession": "PXD070392",
                        "source_record_id": f"{fname}:{arm_tok}:" + row_nums,
                        "source_file": fname,
                        "source_locator": f"file={fname};arm={arm_tok};idx=" + row_nums,
                        "sample_id": f"zenotof2026:{cohort}:{arm_tok}",
                        "sample_label": slbl,
                        "condition_id": cond_id,
                        "control_condition_id": ctrl_id,
                        "contrast_group_id": cg_id,
                        "biological_replicate": rep_s,
                        "technical_replicate": "",
                        "run_id": f"{cohort}_{arm_tok}",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": cell_line,
                        "source_tissue": tissue,
                        "mhc_class": mhc_cls,
                        "mhc_allele_set": allele_set,
                        "mhc_construct": mhc_con,
                        "measured_pool": pool,
                        "extraction_method": "whole_cell_ip",
                        "quantification_method": "FragPipe_ExCID_vs_CID_ZrIMAC_intensity",
                        "peptide": sub_peps,
                        "peptide_modifications_raw": "",
                        "parent_protein_raw": sub_prot,
                        "precursor_charge": chgs.loc[idx].reset_index(drop=True),
                        "quantity_kind": np.where(has_val, "intensity", "psm_count"),
                        "quantitative_value": np.where(has_val, sub_qty, sub_sc.astype("float64")),
                        "quantitative_raw": pd.Series(
                            np.where(
                                has_val,
                                sub_qty.map(lambda v: f"{v:.6g}" if pd.notna(v) else "").astype(
                                    "string"
                                ),
                                sub_sc.astype("string").fillna(""),
                            ),
                            dtype="string",
                        ),
                        "value_status": "observed",
                        "measurement_unit": np.where(has_val, "arbitrary_intensity", "psm_count"),
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": np.where(
                            is_irt, "technical_standard_irt", "admitted"
                        ),
                        "source_conflict_note": "",
                        "instrument": "ZenoTOF 7600",
                        "fragmentation": frag,
                        "acquisition_mode": "DDA",
                        "ion_mobility_mode": "none",
                        "alkylation_state": "unalkylated",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": "acid_elution_ip",
                        "ip_antibody": ip_ab,
                        "search_engine": "FragPipe 22.0;MSFragger",
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": pert_tgt,
                        "perturbation_mode": pert_mode,
                        "ms_id_evidence": ms_ev,
                        "quantification_level": "peptide",
                        "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                        "is_match_between_runs": is_mbr,
                        "n_supporting_psms": sub_sc,
                        "quant_metric": np.where(has_val, "ms1_intensity", "psm_count"),
                        "quant_evidence_type": q_ev,
                    }
                )
            )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_impens_2026_micro_ip_timstof(source_dir: str | Path) -> pd.DataFrame:
    """Parse Impens 2026 (PMID 42155729 / PXD062352) timsTOF SCP 96-well micro-IP PSMs (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("impens_2026_micro_ip_timstof", {})
    pmid = int(reg.get("pmid", 42155729))
    study_label = str(
        reg.get("study_label")
        or "Impens 2026 — timsTOF SCP 96-well micro-IP (JY I/II, HeLa, U-937 ± BCG/Listeria, PXD062352)"
    )

    # Map Bruker .d run stem -> Sample label from File_Overview.xlsx when present
    run_to_sample: dict[str, str] = {}
    fo_path = root / "File_Overview.xlsx"
    if fo_path.is_file():
        fo = pd.read_excel(fo_path)
        if {"Filename", "Sample"} <= set(fo.columns):
            for fn, smp in zip(
                fo["Filename"].astype(str).tolist(), fo["Sample"].astype(str).tolist(), strict=True
            ):
                stem = fn.replace(".d.zip", "").replace(".d", "").strip()
                if stem:
                    run_to_sample[stem] = smp.strip()

    file_specs = (
        (
            "JY_class_I_all_dilutions_psms.txt",
            "jy_c1",
            "JY",
            "EBV-transformed B lymphoblastoid cell line",
            "I",
            _JY_HLA1,
            "hla_class_i_elution",
            "W6/32",
            None,
        ),
        (
            "JY_class_II_all_dilutions_psms.txt",
            "jy_c2",
            "JY",
            "EBV-transformed B lymphoblastoid cell line",
            "II",
            _JY_HLA2,
            "hla_class_ii_elution",
            "PdV5.2",
            None,
        ),
        (
            "HeLa_class_I_all_dilutions_psms.txt",
            "hela_c1",
            "HeLa",
            "Cervical carcinoma",
            "I",
            _HELA_HLA1,
            "hla_class_i_elution",
            "W6/32",
            None,
        ),
        (
            "U937_class_I_all_dilutions_psms.txt",
            "u937_c1",
            "U-937",
            "Histiocytic lymphoma",
            "I",
            _U937_HLA1,
            "hla_class_i_elution",
            "W6/32",
            None,
        ),
        (
            "U937_BCG_infection_psms.txt",
            "u937_bcg",
            "U-937",
            "Histiocytic lymphoma",
            "I",
            _U937_HLA1,
            "hla_class_i_elution",
            "W6/32",
            "bcg",
        ),
        (
            "U937_Listeria_infection_psms.txt",
            "u937_listeria",
            "U-937",
            "Histiocytic lymphoma",
            "I",
            _U937_HLA1,
            "hla_class_i_elution",
            "W6/32",
            "listeria",
        ),
    )

    parts: list[pd.DataFrame] = []
    for fname, tag, cell_line, tissue, mhc_cls, allele_set, pool, ip_ab, inf_mode in file_specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        hdr = pd.read_csv(fpath, sep="\t", nrows=0).columns.tolist()
        want = [
            c
            for c in (
                "run",
                "peptide",
                "peptidoform",
                "protein_list",
                "species",
                "peptide_qval",
                "peptide_PEP",
                "retention_time",
                "ion_mobility",
                "condition",
            )
            if c in hdr
        ]
        raw = pd.read_csv(fpath, sep="\t", usecols=want)
        if raw.empty or "peptide" not in raw.columns:
            continue
        pep = (
            raw["peptide"]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .str.replace(_NON_AA_RE, "", regex=True)
        )
        valid = pep.str.len().ge(5)
        raw = raw.loc[valid].reset_index(drop=True)
        pep = pep.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        pf_pairs = [
            _first_peptidoform_and_charge(v)
            for v in (
                raw["peptidoform"].tolist() if "peptidoform" in raw.columns else [""] * len(raw)
            )
        ]
        pf_body = pd.Series([p[0] for p in pf_pairs], dtype="string")
        chg_s = pd.Series([p[1] for p in pf_pairs], dtype="string")
        mods_raw = pf_body.where(pf_body.str.contains("[", regex=False), "")

        qv_s = pd.Series(
            [
                _min_float_from_list_str(v)
                for v in (
                    raw["peptide_qval"].tolist()
                    if "peptide_qval" in raw.columns
                    else [np.nan] * len(raw)
                )
            ],
            dtype="float64",
        )
        qv_s = qv_s.where((qv_s >= 0.0) & (qv_s <= 1.0), np.nan)
        pp_s = pd.Series(
            [
                _min_float_from_list_str(v)
                for v in (
                    raw["peptide_PEP"].tolist()
                    if "peptide_PEP" in raw.columns
                    else [np.nan] * len(raw)
                )
            ],
            dtype="float64",
        )
        pp_s = pp_s.where((pp_s >= 0.0) & (pp_s <= 1.0), np.nan)
        rt_s = (
            pd.to_numeric(raw["retention_time"], errors="coerce").astype("float64")
            if "retention_time" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_s = rt_s.where(rt_s >= 0.0, np.nan)
        im_s = (
            pd.to_numeric(raw["ion_mobility"], errors="coerce").astype("float64")
            if "ion_mobility" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        im_s = im_s.where(im_s > 0.0, np.nan)

        sp_col = (
            raw["species"].astype("string").fillna("").str.strip()
            if "species" in raw.columns
            else pd.Series("HUMAN", index=raw.index, dtype="string")
        )
        prot_col = (
            raw["protein_list"].astype("string").fillna("").str.strip()
            if "protein_list" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        run_col = raw["run"].astype("string").fillna("").str.strip()

        work = pd.DataFrame(
            {
                "run": run_col,
                "pep": pep,
                "mods": mods_raw,
                "chg": chg_s,
                "qv": qv_s,
                "pp": pp_s,
                "rt": rt_s,
                "im": im_s,
                "sp": sp_col,
                "prot": prot_col,
            }
        )
        agg = (
            work.groupby(["run", "pep", "mods", "chg"], sort=False, as_index=False)
            .agg(
                n_psms=("pep", "size"),
                qv_min=("qv", "min"),
                pp_min=("pp", "min"),
                rt_med=("rt", "median"),
                im_med=("im", "median"),
                sp_first=("sp", "first"),
                prot_first=("prot", "first"),
            )
            .reset_index(drop=True)
        )

        # Resolve per-run condition, control_condition, replicate, sample_label
        run_meta: dict[str, tuple[str, str, str, str, str, str]] = {}
        for r_tok in agg["run"].unique().tolist():
            low = r_tok.lower()
            if inf_mode == "bcg":
                is_inf = "bcg" in low
                m_rep = re.search(r"(\d+)$", r_tok)
                rep_s = f"r{m_rep.group(1)}" if m_rep else "r1"
                cond_id = "impens2026_u937_bcg" if is_inf else "impens2026_u937_bcg_uninfected"
                ctrl_id = "impens2026_u937_bcg_uninfected" if is_inf else ""
                lbl = f"U-937 {'BCG infected' if is_inf else 'uninfected'} {rep_s}"
                ptgt = "Mycobacterium bovis BCG" if is_inf else ""
                pmode = "infection" if is_inf else "none"
            elif inf_mode == "listeria":
                is_inf = "listeria" in low
                m_rep = re.search(r"(\d+)$", r_tok)
                rep_s = f"r{m_rep.group(1)}" if m_rep else "r1"
                cond_id = (
                    "impens2026_u937_listeria" if is_inf else "impens2026_u937_listeria_uninfected"
                )
                ctrl_id = "impens2026_u937_listeria_uninfected" if is_inf else ""
                lbl = f"U-937 {'Listeria infected' if is_inf else 'uninfected'} {rep_s}"
                ptgt = "Listeria monocytogenes" if is_inf else ""
                pmode = "infection" if is_inf else "none"
            else:
                # Dilution series: either '0.5_a' or Bruker stem mapped via File_Overview.xlsx
                fo_lbl = run_to_sample.get(r_tok, "")
                if fo_lbl:
                    m_fo = re.search(r"([0-9.]+)\s*MY.*rep\s*(\d+)", fo_lbl, re.IGNORECASE)
                    dil = m_fo.group(1).replace(".", "p") if m_fo else "dil"
                    rep_s = f"r{m_fo.group(2)}" if m_fo else "r1"
                    lbl = f"{fo_lbl} (micro-IP HLA-{mhc_cls})"
                else:
                    m_d = re.match(r"^([0-9.]+)_([a-z0-9]+)$", low)
                    dil = m_d.group(1).replace(".", "p") if m_d else re.sub(r"[^a-z0-9]+", "_", low)
                    rep_s = m_d.group(2) if m_d else "r1"
                    lbl = (
                        f"{cell_line} {dil.replace('p', '.')}M cells micro-IP HLA-{mhc_cls} {rep_s}"
                    )
                cond_id = f"impens2026_{tag}_{dil}m"
                ctrl_id = ""
                ptgt = ""
                pmode = "none"
            run_meta[r_tok] = (cond_id, ctrl_id, rep_s, lbl, ptgt, pmode)

        sp_agg = agg["sp_first"].astype("string").fillna("")
        is_bcg_pep = sp_agg.eq("MYCBP")
        is_lis_pep = sp_agg.eq("LISMG")
        src_org = pd.Series(
            np.where(
                is_bcg_pep,
                "Mycobacterium bovis",
                np.where(is_lis_pep, "Listeria monocytogenes", "Homo sapiens"),
            ),
            dtype="string",
        )
        n_rows = len(agg)
        row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
        npsms_s = agg["n_psms"].astype("Int64")
        imp_cond = agg["run"].map({k: v[0] for k, v in run_meta.items()}).astype("string")
        imp_ctrl = agg["run"].map({k: v[1] for k, v in run_meta.items()}).astype("string")
        imp_rep = agg["run"].map({k: v[2] for k, v in run_meta.items()}).astype("string")
        imp_lbl = agg["run"].map({k: v[3] for k, v in run_meta.items()}).astype("string")
        imp_ptgt = agg["run"].map({k: v[4] for k, v in run_meta.items()}).astype("string")
        imp_pmode = agg["run"].map({k: v[5] for k, v in run_meta.items()}).astype("string")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:impens2026:{tag}:" + row_nums,
                    "dataset_id": "impens_2026_micro_ip_timstof",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD062352",
                    "source_record_id": f"{fname}:" + row_nums,
                    "source_file": fname,
                    "source_locator": f"file={fname};group=" + row_nums,
                    "sample_id": f"impens2026:{tag}:" + agg["run"],
                    "sample_label": imp_lbl,
                    "condition_id": imp_cond,
                    "control_condition_id": imp_ctrl,
                    "contrast_group_id": (
                        f"impens2026_{tag}_infection" if inf_mode is not None else ""
                    ),
                    "biological_replicate": imp_rep,
                    "technical_replicate": "",
                    "run_id": agg["run"],
                    "organism_name": "Homo sapiens",
                    "source_organism": src_org,
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line,
                    "source_tissue": tissue,
                    "mhc_class": mhc_cls,
                    "mhc_allele_set": allele_set,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": pool,
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "TIMS2Rescore_multiengine_DDA_PASEF_psm_count",
                    "peptide": agg["pep"],
                    "peptide_modifications_raw": agg["mods"],
                    "parent_protein_raw": agg["prot_first"],
                    "precursor_charge": agg["chg"],
                    "quantity_kind": "psm_count",
                    "quantitative_value": agg["n_psms"].astype("float64"),
                    "quantitative_raw": npsms_s.astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "psm_count",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": "admitted",
                    "source_conflict_note": "",
                    "instrument": "timsTOF SCP",
                    "fragmentation": "CID",
                    "acquisition_mode": "DDA-PASEF",
                    "ion_mobility_mode": "TIMS",
                    "alkylation_state": "open_cysteinylation",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "low_input_micro_ip",
                    "ip_antibody": ip_ab,
                    "search_engine": "MSFragger;Comet;Sage;PEAKS;TIMS2Rescore",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": imp_ptgt,
                    "perturbation_mode": imp_pmode,
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
                    "n_supporting_psms": npsms_s,
                    "identification_qvalue": agg["qv_min"].astype("float64"),
                    "identification_pep": agg["pp_min"].astype("float64"),
                    "retention_time_min": agg["rt_med"].astype("float64"),
                    "ion_mobility_inv_k0": agg["im_med"].astype("float64"),
                    "quant_metric": "psm_count",
                    "quant_evidence_type": "msms_direct",
                }
            )
        )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_dmso_2026_hla_supercharging(source_dir: str | Path) -> pd.DataFrame:
    """Parse DMSO 2026 (PMID 41893728 / PMC13030240 / PXD072997) ± 5% DMSO B-LCL Class I & II (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("dmso_2026_hla_supercharging", {})
    pmid = int(reg.get("pmid", 41893728))
    study_label = str(
        reg.get("study_label")
        or "DMSO 2026 — B-LCL ± 5% DMSO ESI supercharging HLA-I & HLA-II (PXD072997)"
    )

    specs = (
        (
            "ClassI_peptides.csv",
            "class1",
            "I",
            "HLA-A*01:01;HLA-B*08:01;HLA-C*07:01",
            "hla_class_i_elution",
            "W6/32",
        ),
        (
            "ClassII_peptides.csv",
            "class2",
            "II",
            "HLA-DRB1*01:01",
            "hla_class_ii_elution",
            "",
        ),
    )

    parts: list[pd.DataFrame] = []
    for fname, cls_slug, mhc_cls, allele_set, pool, ip_ab in specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath)
        if raw.empty or "Peptide" not in raw.columns:
            continue
        raw_pep = raw["Peptide"].astype("string").fillna("").str.strip()
        bare_pep = raw_pep.map(_strip_peaks_inline_mods).astype("string")
        valid = bare_pep.str.len().ge(5)
        raw = raw.loc[valid].reset_index(drop=True)
        raw_pep = raw_pep.loc[valid].reset_index(drop=True)
        bare_pep = bare_pep.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        ptm_col = (
            raw["PTM"].astype("string").fillna("").str.strip()
            if "PTM" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        mods_raw = pd.Series(
            [
                f"{p} | {rp}" if (p and "(" in rp) else (rp if "(" in rp else p)
                for p, rp in zip(ptm_col.tolist(), raw_pep.tolist(), strict=True)
            ],
            dtype="string",
        )
        chg_s = (
            pd.to_numeric(raw["z"], errors="coerce").astype("Int64").astype("string").fillna("")
            if "z" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )
        rt_min = (
            pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
            if "RT" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_min = rt_min.where(rt_min >= 0.0, np.nan)
        acc = (
            raw["Accession"].astype("string").fillna("").str.strip()
            if "Accession" in raw.columns
            else pd.Series("", index=raw.index, dtype="string")
        )

        area_cols = [c for c in raw.columns if str(c).startswith("Area ")]
        for col in area_cols:
            m = re.search(r"_(CTRL|DMSO)_Rep(\d+)$", str(col).strip(), re.IGNORECASE)
            if not m:
                continue
            is_dmso = m.group(1).upper() == "DMSO"
            rep_s = f"Rep{m.group(2)}"
            area = pd.to_numeric(raw[col], errors="coerce").astype("float64")
            obs = area.notna() & area.gt(0.0)
            if not bool(obs.any()):
                continue
            idx = raw.index[obs]
            n_obs = len(idx)
            sub_area = area.loc[idx].reset_index(drop=True)
            row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
            arm_tok = "dmso" if is_dmso else "ctrl"
            parts.append(
                pd.DataFrame(
                    {
                        "measurement_id": f"qms:dmso2026:{cls_slug}:{arm_tok}:{rep_s}:" + row_nums,
                        "dataset_id": "dmso_2026_hla_supercharging",
                        "pmid": pmid,
                        "study_label": study_label,
                        "source_accession": "PXD072997;PMC13030240",
                        "source_record_id": f"{fname}:{arm_tok}:{rep_s}:" + row_nums,
                        "source_file": fname,
                        "source_locator": f"file={fname};col={col};idx=" + row_nums,
                        "sample_id": f"dmso2026:{cls_slug}:{arm_tok}:{rep_s}",
                        "sample_label": (
                            f"B-LCL HLA-{mhc_cls} {'5% DMSO' if is_dmso else 'CTRL'} {rep_s}"
                        ),
                        "condition_id": f"dmso2026_{cls_slug}_{arm_tok}",
                        "control_condition_id": f"dmso2026_{cls_slug}_ctrl" if is_dmso else "",
                        "contrast_group_id": f"dmso2026_{cls_slug}_dmso_vs_ctrl",
                        "biological_replicate": rep_s,
                        "technical_replicate": rep_s,
                        "run_id": f"{cls_slug}_{arm_tok}_{rep_s}",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Homo sapiens",
                        "mhc_species": "Homo sapiens",
                        "cell_line_name": "B-LCL",
                        "source_tissue": "blood",
                        "mhc_class": mhc_cls,
                        "mhc_allele_set": allele_set,
                        "mhc_construct": "native_endogenous",
                        "measured_pool": pool,
                        "extraction_method": "whole_cell_ip",
                        "quantification_method": "PEAKS12_DDA_area_5pct_DMSO_supercharging",
                        "peptide": bare_pep.loc[idx].reset_index(drop=True),
                        "peptide_modifications_raw": mods_raw.loc[idx].reset_index(drop=True),
                        "parent_protein_raw": acc.loc[idx].reset_index(drop=True),
                        "precursor_charge": chg_s.loc[idx].reset_index(drop=True),
                        "quantity_kind": "area",
                        "quantitative_value": sub_area,
                        "quantitative_raw": sub_area.map(lambda v: f"{v:.6g}").astype("string"),
                        "value_status": "observed",
                        "measurement_unit": "peak_area",
                        "quantity_scale": "raw",
                        "normalization_method": "",
                        "eligibility_status": "admitted",
                        "source_conflict_note": "",
                        "instrument": "Q Exactive HF",
                        "fragmentation": "HCD",
                        "acquisition_mode": "DDA",
                        "ion_mobility_mode": "none",
                        "alkylation_state": "alkylated",
                        "fdr_tier": "strict_le_1pct",
                        "prep_protocol": "acid_elution_ip",
                        "ip_antibody": ip_ab,
                        "search_engine": "PEAKS 12",
                        "processing_pathway": "endogenous_whole_cell",
                        "perturbation_target": "mobile_phase_dmso_5pct" if is_dmso else "",
                        "perturbation_mode": "other" if is_dmso else "none",
                        "ms_id_evidence": "msms",
                        "quantification_level": "precursor",
                        "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                        "is_match_between_runs": pd.Series(
                            False, index=range(n_obs), dtype="boolean"
                        ),
                        "retention_time_min": rt_min.loc[idx].reset_index(drop=True),
                        "quant_metric": "ms1_area",
                        "quant_evidence_type": "msms_direct",
                    }
                )
            )

    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def _parse_spectronaut_precursor_id(raw_id: str) -> tuple[str, str, str]:
    """Parse Spectronaut ``EG.PrecursorId`` like ``'_AM[Oxidation (M)]K_.2'`` -> ``(bare, mods, charge)``."""
    s = str(raw_id or "").strip()
    if not s:
        return "", "", ""
    chg = ""
    m_chg = re.search(r"\.(\d+)$", s)
    if m_chg:
        chg = m_chg.group(1)
        s = s[: m_chg.start()]
    s = s.strip("_")
    bare = _NON_AA_RE.sub("", re.sub(r"\[[^\]]*\]|\([^)]*\)", "", s).upper())
    mods = s if ("[" in s or "(" in s) else ""
    return bare, mods, chg


def parse_venafra_2026_bv173_diapasef(source_dir: str | Path) -> pd.DataFrame:
    """Parse Venafra 2026 (PMID 42181250 / PXD076608) BV-173 timsTOF SCP dia-PASEF ± kinase inhibitors (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("venafra_2026_bv173_diapasef", {})
    pmid = int(reg.get("pmid", 42181250))
    study_label = str(
        reg.get("study_label")
        or "Venafra 2026 — BV-173 timsTOF SCP dia-PASEF ± kinase inhibitors (PXD076608)"
    )
    pq_path = root / "report.parquet"
    if not pq_path.is_file():
        return empty_quantitative_ms_frame()

    want_cols = [
        "Run",
        "Stripped.Sequence",
        "Modified.Sequence",
        "Precursor.Charge",
        "Decoy",
        "Protein.Ids",
        "Genes",
        "RT",
        "iRT",
        "Predicted.iRT",
        "IM",
        "Precursor.Quantity",
        "Q.Value",
        "PEP",
    ]
    import pyarrow.parquet as pq

    avail = set(pq.ParquetFile(pq_path).schema_arrow.names)
    raw = pd.read_parquet(pq_path, columns=[c for c in want_cols if c in avail])
    if raw.empty or "Stripped.Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    if "Decoy" in raw.columns:
        decoy_num = pd.to_numeric(raw["Decoy"], errors="coerce").fillna(0)
        raw = raw.loc[decoy_num == 0].reset_index(drop=True)
    qty = pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
    pep = (
        raw["Stripped.Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    keep = pep.str.len().ge(5) & qty.notna() & qty.gt(0.0)
    raw = raw.loc[keep].reset_index(drop=True)
    qty = qty.loc[keep].reset_index(drop=True)
    pep = pep.loc[keep].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    n_rows = len(raw)
    run_s = raw["Run"].astype("string").fillna("").str.strip()
    cond_meta: dict[str, tuple[str, str, str, str, str, str]] = {}
    arm_map = {
        "CTRL": ("venafra2026_bv173_ctrl", "", "", "none", "Control"),
        "IMA": (
            "venafra2026_bv173_imatinib",
            "venafra2026_bv173_ctrl",
            "BCR-ABL1_imatinib",
            "inhibitor",
            "Imatinib",
        ),
        "PP2": (
            "venafra2026_bv173_pp2",
            "venafra2026_bv173_ctrl",
            "SRC_pp2",
            "inhibitor",
            "PP2",
        ),
        "RAPA": (
            "venafra2026_bv173_rapamycin",
            "venafra2026_bv173_ctrl",
            "MTOR_rapamycin",
            "inhibitor",
            "Rapamycin",
        ),
        "SP100": (
            "venafra2026_bv173_sp600125",
            "venafra2026_bv173_ctrl",
            "JNK_sp600125",
            "inhibitor",
            "SP600125",
        ),
        "COPA": (
            "venafra2026_bv173_copanlisib",
            "venafra2026_bv173_ctrl",
            "PI3K_copanlisib",
            "inhibitor",
            "Copanlisib",
        ),
    }
    for r_tok in run_s.unique().tolist():
        m = re.search(r"_(CTRL|IMA|PP2|RAPA|SP100|COPA)_(\d+)", r_tok, re.IGNORECASE)
        arm = m.group(1).upper() if m else "CTRL"
        rep = f"r{m.group(2)}" if m else "r1"
        cid, ctrl_id, ptgt, pmode, nice = arm_map.get(arm, arm_map["CTRL"])
        cond_meta[r_tok] = (cid, ctrl_id, ptgt, pmode, f"BV-173 {nice} {rep}", rep)

    cid_s = run_s.map({k: v[0] for k, v in cond_meta.items()}).astype("string")
    ctrl_s = run_s.map({k: v[1] for k, v in cond_meta.items()}).astype("string")
    ptgt_s = run_s.map({k: v[2] for k, v in cond_meta.items()}).astype("string")
    pmode_s = run_s.map({k: v[3] for k, v in cond_meta.items()}).astype("string")
    lbl_s = run_s.map({k: v[4] for k, v in cond_meta.items()}).astype("string")
    rep_s = run_s.map({k: v[5] for k, v in cond_meta.items()}).astype("string")

    mod_raw = (
        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
        if "Modified.Sequence" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    mod_raw = mod_raw.where(mod_raw.ne(pep), "")
    pids = (
        raw["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    genes = (
        raw["Genes"].astype("string").fillna("").str.strip()
        if "Genes" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    parent = pids.where(genes.eq(""), pids + " (" + genes + ")")
    is_irt = pids.str.contains("biognosys|irt", case=False, regex=True) | pep.isin(
        _BIOGNOSYS_IRT_PEPTIDES
    )
    chg = (
        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor.Charge" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    qval = (
        pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
        if "Q.Value" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)
    pep_err = (
        pd.to_numeric(raw["PEP"], errors="coerce").astype("float64")
        if "PEP" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    pep_err = pep_err.where((pep_err >= 0.0) & (pep_err <= 1.0), np.nan)
    rt_min = (
        pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
        if "RT" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    rt_min = rt_min.where((rt_min >= 0.0) & (rt_min <= 500.0), np.nan)
    irt_v = (
        pd.to_numeric(raw["iRT"], errors="coerce").astype("float64")
        if "iRT" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    irt_p = (
        pd.to_numeric(raw["Predicted.iRT"], errors="coerce").astype("float64")
        if "Predicted.iRT" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    im_v = (
        pd.to_numeric(raw["IM"], errors="coerce").astype("float64")
        if "IM" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    im_v = im_v.where((im_v > 0.2) & (im_v < 3.0), np.nan)

    row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
    out = pd.DataFrame(
        {
            "measurement_id": "qms:venafra2026:bv173:" + row_nums,
            "dataset_id": "venafra_2026_bv173_diapasef",
            "pmid": pmid,
            "study_label": study_label,
            "source_accession": "PXD076608",
            "source_record_id": "report.parquet:" + row_nums,
            "source_file": "report.parquet",
            "source_locator": "file=report.parquet;row=" + row_nums,
            "sample_id": "venafra2026:bv173:" + cid_s + ":" + rep_s,
            "sample_label": lbl_s,
            "condition_id": cid_s,
            "control_condition_id": ctrl_s,
            "contrast_group_id": "venafra2026_bv173_kinase_inhibitors",
            "biological_replicate": rep_s,
            "technical_replicate": "",
            "run_id": run_s,
            "organism_name": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "mhc_species": "Homo sapiens",
            "cell_line_name": "BV-173",
            "source_tissue": "blood",
            "mhc_class": "I",
            "mhc_allele_set": _BV173_HLA1,
            "mhc_construct": "native_endogenous",
            "measured_pool": "hla_class_i_elution",
            "extraction_method": "whole_cell_ip",
            "quantification_method": "DIANN192_diaPASEF_precursor_quantity",
            "peptide": pep,
            "peptide_modifications_raw": mod_raw,
            "parent_protein_raw": parent,
            "precursor_charge": chg,
            "quantity_kind": "intensity",
            "quantitative_value": qty,
            "quantitative_raw": qty.map(lambda v: f"{v:.6g}").astype("string"),
            "value_status": "observed",
            "measurement_unit": "arbitrary_intensity",
            "quantity_scale": "raw",
            "normalization_method": "",
            "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
            "source_conflict_note": "",
            "instrument": "timsTOF SCP",
            "fragmentation": "CID",
            "acquisition_mode": "dia-PASEF",
            "ion_mobility_mode": "TIMS",
            "alkylation_state": "unalkylated",
            "fdr_tier": "strict_le_1pct",
            "prep_protocol": "acid_elution_ip",
            "ip_antibody": "W6/32",
            "search_engine": "DIA-NN 1.9.2",
            "processing_pathway": "endogenous_whole_cell",
            "perturbation_target": ptgt_s,
            "perturbation_mode": pmode_s,
            "ms_id_evidence": "msms",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "identification_qvalue": qval,
            "identification_pep": pep_err,
            "retention_time_min": rt_min,
            "irt": irt_v,
            "irt_predicted": irt_p,
            "ion_mobility_inv_k0": im_v,
            "quant_metric": "dia_precursor_quantity",
            "quant_evidence_type": "dia_library_match",
        }
    )
    return _finalize_quantitative_frame(out)


def parse_saprim_2023_mdamb231_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse SAPrIm 2023 (PMID 37334365 / PXD041046) MDA-MB-231 + IFN-gamma Spectronaut DIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("saprim_2023_mdamb231_dia", {})
    pmid = int(reg.get("pmid", 37334365))
    study_label = str(
        reg.get("study_label")
        or "SAPrIm 2023 — MDA-MB-231 (+ IFN-gamma) Q Exactive HF Spectronaut DIA titration (PXD041046)"
    )
    fpath = root / "Method_paper_final_2_Report_Peptide_Quant_Pivot.xls"
    if not fpath.is_file():
        return empty_quantitative_ms_frame()

    raw = pd.read_csv(fpath, sep="\t", low_memory=False)
    if raw.empty or "EG.PrecursorId" not in raw.columns:
        return empty_quantitative_ms_frame()

    parsed = [
        _parse_spectronaut_precursor_id(v)
        for v in raw["EG.PrecursorId"].astype("string").fillna("").tolist()
    ]
    peps = pd.Series([p[0] for p in parsed], dtype="string")
    mods = pd.Series([p[1] for p in parsed], dtype="string")
    chgs = pd.Series([p[2] for p in parsed], dtype="string")
    valid_pep = peps.str.len().ge(5)

    val_cols = [c for c in raw.columns if "TotalQuantity" in str(c)]
    parts: list[pd.DataFrame] = []
    for col in val_cols:
        m = re.search(r"(\d+e\d+)_Rep(\d+)", str(col), re.IGNORECASE)
        if not m:
            continue
        dose = m.group(1).lower()
        rep_s = f"Rep{m.group(2)}"
        qty = pd.to_numeric(raw[col], errors="coerce").astype("float64")
        obs = valid_pep & qty.notna() & qty.gt(0.0)
        if not bool(obs.any()):
            continue
        idx = raw.index[obs]
        n_obs = len(idx)
        sub_pep = peps.loc[idx].reset_index(drop=True)
        sub_qty = qty.loc[idx].reset_index(drop=True)
        is_irt = sub_pep.isin(_BIOGNOSYS_IRT_PEPTIDES)
        row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:saprim2023:{dose}:{rep_s}:" + row_nums,
                    "dataset_id": "saprim_2023_mdamb231_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD041046",
                    "source_record_id": f"{fpath.name}:{dose}:{rep_s}:" + row_nums,
                    "source_file": fpath.name,
                    "source_locator": f"file={fpath.name};col={col};idx=" + row_nums,
                    "sample_id": f"saprim2023:mdamb231:{dose}:{rep_s}",
                    "sample_label": f"MDA-MB-231 IFNg {dose} DIA {rep_s}",
                    "condition_id": f"saprim2023_mdamb231_ifng_{dose}",
                    "control_condition_id": "",
                    "contrast_group_id": "saprim2023_mdamb231_cell_input_titration",
                    "biological_replicate": rep_s,
                    "technical_replicate": "",
                    "run_id": f"MDA-MB-231_IFNg_{dose}_{rep_s}",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "MDA-MB-231",
                    "source_tissue": "breast",
                    "mhc_class": "I",
                    "mhc_allele_set": _MDAMB231_HLA1,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "Spectronaut16_DIA_EG_TotalQuantity",
                    "peptide": sub_pep,
                    "peptide_modifications_raw": mods.loc[idx].reset_index(drop=True),
                    "parent_protein_raw": "",
                    "precursor_charge": chgs.loc[idx].reset_index(drop=True),
                    "quantity_kind": "intensity",
                    "quantitative_value": sub_qty,
                    "quantitative_raw": sub_qty.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": "",
                    "instrument": "Q Exactive HF",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "unalkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "Spectronaut 16.2",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "IFNG",
                    "perturbation_mode": "cytokine",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_forster_2026_caski_directdia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Förster 2026 (PMID 42551630 / PXD074199) CaSki, W12-20861, and Goerke Exploris 480 directDIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("forster_2026_caski_directdia", {})
    pmid = int(reg.get("pmid", 42551630))
    study_label = str(
        reg.get("study_label")
        or "Förster 2026 — CaSki, W12-20861, and Goerke Exploris 480 Spectronaut directDIA (PXD074199)"
    )

    specs = (
        ("immunopeptidome_context_abcd_spectronaut.tsv", "caski", "CaSki", _CASKI_HLA1),
        ("immunopeptidome_context_e_spectronaut.tsv", "w12_20861", "W12-20861", ""),
        ("immunopeptidome_context_f_spectronaut.xls", "goerke", "Goerke", ""),
    )
    parts: list[pd.DataFrame] = []
    for fname, slug, cell_line, allele_set in specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath, sep="\t", low_memory=False)
        if raw.empty or "EG.PrecursorId" not in raw.columns:
            continue
        if "EG.IsDecoy" in raw.columns:
            is_dec = raw["EG.IsDecoy"].astype("string").str.lower().isin({"true", "1"})
            raw = raw.loc[~is_dec].reset_index(drop=True)
        parsed = [
            _parse_spectronaut_precursor_id(v)
            for v in raw["EG.PrecursorId"].astype("string").fillna("").tolist()
        ]
        peps = pd.Series([p[0] for p in parsed], dtype="string")
        mods = pd.Series([p[1] for p in parsed], dtype="string")
        chgs = pd.Series([p[2] for p in parsed], dtype="string")
        ms2 = (
            pd.to_numeric(raw["PEP.MS2Quantity"], errors="coerce").astype("float64")
            if "PEP.MS2Quantity" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        ms1 = (
            pd.to_numeric(raw["PEP.MS1Quantity"], errors="coerce").astype("float64")
            if "PEP.MS1Quantity" in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        qty = ms2.where(ms2.notna() & ms2.gt(0.0), ms1)
        keep = peps.str.len().ge(5) & qty.notna() & qty.gt(0.0)
        raw = raw.loc[keep].reset_index(drop=True)
        peps = peps.loc[keep].reset_index(drop=True)
        mods = mods.loc[keep].reset_index(drop=True)
        chgs = chgs.loc[keep].reset_index(drop=True)
        qty = qty.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        n_obs = len(raw)
        run_s = (
            raw["R.FileName"].astype("string").fillna(slug).str.strip()
            if "R.FileName" in raw.columns
            else pd.Series(slug, index=range(n_obs), dtype="string")
        )
        pg = (
            raw["PG.ProteinGroups"].astype("string").fillna("").str.strip()
            if "PG.ProteinGroups" in raw.columns
            else pd.Series("", index=range(n_obs), dtype="string")
        )
        genes = (
            raw["PG.Genes"].astype("string").fillna("").str.strip()
            if "PG.Genes" in raw.columns
            else pd.Series("", index=range(n_obs), dtype="string")
        )
        parent = pg.where(genes.eq(""), pg + " (" + genes + ")")
        orgs = (
            raw["PG.Organisms"].astype("string").fillna("").str.strip()
            if "PG.Organisms" in raw.columns
            else pd.Series("Homo sapiens", index=range(n_obs), dtype="string")
        )
        src_org = np.where(
            orgs.str.contains("papillomavirus", case=False, regex=True),
            "Human papillomavirus 16",
            "Homo sapiens",
        )
        qval = (
            pd.to_numeric(raw["EG.Qvalue"], errors="coerce").astype("float64")
            if "EG.Qvalue" in raw.columns
            else pd.Series(np.nan, index=range(n_obs), dtype="float64")
        )
        qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)
        rt_min = (
            pd.to_numeric(raw["EG.MeanApexRT"], errors="coerce").astype("float64")
            if "EG.MeanApexRT" in raw.columns
            else pd.Series(np.nan, index=range(n_obs), dtype="float64")
        )
        rt_min = rt_min.where((rt_min >= 0.0) & (rt_min <= 500.0), np.nan)
        is_irt = pg.str.contains("biognosys|irt", case=False, regex=True) | peps.isin(
            _BIOGNOSYS_IRT_PEPTIDES
        )
        row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:forster2026:{slug}:" + row_nums,
                    "dataset_id": "forster_2026_caski_directdia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD074199",
                    "source_record_id": f"{fname}:" + row_nums,
                    "source_file": fname,
                    "source_locator": f"file={fname};row=" + row_nums,
                    "sample_id": f"forster2026:{slug}:directdia",
                    "sample_label": f"{cell_line} pan-HLA-I directDIA",
                    "condition_id": f"forster2026_{slug}_baseline",
                    "control_condition_id": "",
                    "contrast_group_id": "",
                    "biological_replicate": "r1",
                    "technical_replicate": "",
                    "run_id": run_s,
                    "organism_name": "Homo sapiens",
                    "source_organism": src_org,
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": cell_line,
                    "source_tissue": "cervix",
                    "mhc_class": "I",
                    "mhc_allele_set": allele_set,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "Spectronaut17_directDIA_MS2_quantity",
                    "peptide": peps,
                    "peptide_modifications_raw": mods,
                    "parent_protein_raw": parent,
                    "precursor_charge": chgs,
                    "quantity_kind": "intensity",
                    "quantitative_value": qty,
                    "quantitative_raw": qty.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Exploris 480",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "alkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "Spectronaut 17.6",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "",
                    "perturbation_mode": "none",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "identification_qvalue": qval,
                    "retention_time_min": rt_min,
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_temponeras_2023_a375_erap1_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Temponeras 2023 (PMID 37134263 / PXD039584) A-375 WT vs ERAP1 KO/inhibitor Spectronaut directDIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("temponeras_2023_a375_erap1_dia", {})
    pmid = int(reg.get("pmid", 37134263))
    study_label = str(
        reg.get("study_label")
        or "Temponeras 2023 — A-375 WT vs ERAP1 KO / allosteric inhibitor Spectronaut directDIA (PXD039584)"
    )
    fpath = root / "Search_Results.txt"
    if not fpath.is_file():
        return empty_quantitative_ms_frame()

    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
        cond_header = fh.readline().rstrip("\r\n").split("\t")
    raw = pd.read_csv(fpath, sep="\t", header=1, low_memory=False)
    if raw.empty:
        return empty_quantitative_ms_frame()

    pep_col = raw.columns[0]
    peps = (
        raw[pep_col]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    valid_pep = peps.str.len().ge(5)

    # Optional KEY.xlsx fallback for run->condition mapping
    key_map: dict[str, str] = {}
    key_path = root / "KEY.xlsx"
    if key_path.is_file():
        kdf = pd.read_excel(key_path, header=None)
        for k_raw, v_raw in zip(kdf.iloc[:, 0].tolist(), kdf.iloc[:, 1].tolist(), strict=True):
            rk = str(k_raw or "").strip().lower().replace(".raw", "")
            rv = str(v_raw or "").strip().lower()
            if rk and rv:
                key_map[rk] = rv

    parts: list[pd.DataFrame] = []
    for ci, col in enumerate(raw.columns[1:], start=1):
        col_s = str(col)
        m_run = re.search(r"(\d+_\d+)", col_s)
        run_tok = m_run.group(1) if m_run else f"run{ci}"
        raw_cond = (
            cond_header[ci].strip().lower()
            if ci < len(cond_header) and cond_header[ci].strip()
            else key_map.get(run_tok.lower(), "")
        )
        if raw_cond in {"wt", "control"}:
            arm_slug, cid, ctrl_id, ptgt, pmode, abs_m, nice = (
                "wt",
                "temponeras2023_a375_wt",
                "",
                "",
                "none",
                "",
                "WT",
            )
        elif raw_cond in {"ko", "erap1_ko"}:
            arm_slug, cid, ctrl_id, ptgt, pmode, abs_m, nice = (
                "ko",
                "temponeras2023_a375_erap1_ko",
                "temponeras2023_a375_wt",
                "ERAP1",
                "knockout",
                "ERAP1",
                "ERAP1-KO",
            )
        else:
            arm_slug, cid, ctrl_id, ptgt, pmode, abs_m, nice = (
                "inh",
                "temponeras2023_a375_erap1_inhibitor",
                "temponeras2023_a375_wt",
                "ERAP1_allosteric_inhibitor",
                "inhibitor",
                "",
                "ERAP1-inhibitor",
            )

        qty = pd.to_numeric(raw[col], errors="coerce").astype("float64")
        obs = valid_pep & qty.notna() & qty.gt(0.0)
        if not bool(obs.any()):
            continue
        idx = raw.index[obs]
        n_obs = len(idx)
        sub_pep = peps.loc[idx].reset_index(drop=True)
        is_irt = sub_pep.isin(_BIOGNOSYS_IRT_PEPTIDES)
        row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        brep, trep = [*run_tok.split("_", 1), "1"][:2]
        # Quarantine European-locale Excel-corrupted intensities to presence-only (#1875):
        # PRIDE PXD039584 Search_Results.txt has decimal points stripped across numeric cells
        # (values up to 7.99e16 with >10,000x technical-replicate jumps). Presence/absence
        # (>0 vs 0/NaN) remains valid, while intensity values and paired contrasts are withheld.
        del ctrl_id
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:temponeras2023:{run_tok}:" + row_nums,
                    "dataset_id": "temponeras_2023_a375_erap1_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD039584",
                    "source_record_id": f"{fpath.name}:{run_tok}:" + row_nums,
                    "source_file": fpath.name,
                    "source_locator": f"file={fpath.name};run={run_tok};idx=" + row_nums,
                    "sample_id": f"temponeras2023:a375:{arm_slug}:{run_tok}",
                    "sample_label": f"A-375 {nice} directDIA {run_tok}",
                    "condition_id": cid,
                    "control_condition_id": "",
                    "contrast_group_id": "",
                    "biological_replicate": f"b{brep}",
                    "technical_replicate": f"t{trep}",
                    "run_id": f"{run_tok}.raw",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "A-375",
                    "source_tissue": "skin",
                    "mhc_class": "I",
                    "mhc_allele_set": _A375_HLA1,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "Spectronaut16_directDIA_presence_only_locale_corrupted",
                    "peptide": sub_pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": "",
                    "precursor_charge": "",
                    "quantity_kind": "other",
                    "quantitative_value": np.nan,
                    "quantitative_raw": "",
                    "value_status": "observed",
                    "measurement_unit": "unknown",
                    "quantity_scale": "unknown",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": (
                        "Intensities quarantined to presence-only (#1875): PRIDE PXD039584 "
                        "Search_Results.txt exhibits European-locale Excel decimal-point stripping "
                        "(values up to 7.99e16 with >10,000x technical-replicate jumps)."
                    ),
                    "instrument": "Q Exactive HF-X",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "unalkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "Spectronaut 16",
                    "processing_pathway": "endogenous_whole_cell",
                    "absent_machinery": abs_m,
                    "perturbation_target": ptgt,
                    "perturbation_mode": pmode,
                    "ms_id_evidence": "msms",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "quant_metric": "unknown",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_croce_2025_jurkat_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Croce 2025 (PMID 40498839 / PXD058478) Jurkat ± HLA-A*02:01 Orbitrap Eclipse Spectronaut DIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("croce_2025_jurkat_dia", {})
    pmid = int(reg.get("pmid", 40498839))
    study_label = str(
        reg.get("study_label")
        or "Croce 2025 — Jurkat ± HLA-A*02:01 Orbitrap Eclipse Spectronaut 19.2 DIA (PXD058478)"
    )
    zip_path = root / "Search_.zip"
    if not zip_path.is_file():
        return empty_quantitative_ms_frame()

    import zipfile

    sample_map: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        list_member = next((n for n in names if n.endswith("List of samples.txt")), None)
        report_member = next(
            (n for n in names if n.endswith("Pfeller_DIA_PanLib_Report.tsv")), None
        )
        if report_member is None:
            return empty_quantitative_ms_frame()
        if list_member is not None:
            with zf.open(list_member) as fh:
                sdf = pd.read_csv(fh, sep="\t")
            if "Raw file" in sdf.columns and "Sample name" in sdf.columns:
                for rf_raw, sn_raw in zip(
                    sdf["Raw file"].tolist(), sdf["Sample name"].tolist(), strict=True
                ):
                    rf = str(rf_raw or "").strip()
                    sn = str(sn_raw or "").strip()
                    if rf and sn:
                        sample_map[rf] = sn
        with zf.open(report_member) as fh:
            raw = pd.read_csv(fh, sep="\t", low_memory=False)

    if raw.empty or "PEP.StrippedSequence" not in raw.columns:
        return empty_quantitative_ms_frame()
    if "filter" in raw.columns:
        raw = raw.loc[pd.to_numeric(raw["filter"], errors="coerce") == 1].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    peps = (
        raw["PEP.StrippedSequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    valid_pep = peps.str.len().ge(5)
    prots = (
        raw["PEP.AllOccurringProteinAccessions"].astype("string").fillna("").str.strip()
        if "PEP.AllOccurringProteinAccessions" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )

    tot_cols = [c for c in raw.columns if str(c).endswith(".EG.TotalQuantity (Settings)")]
    parts: list[pd.DataFrame] = []
    for tcol in tot_cols:
        tcol_s = str(tcol)
        prefix = tcol_s[: -len(".EG.TotalQuantity (Settings)")]
        m_run = re.search(r"\]\s+(.+?)\.raw$", prefix)
        run_id = m_run.group(1) if m_run else prefix
        sname = sample_map.get(run_id, run_id)
        is_pos = "pos" in sname.lower()
        m_rep = re.search(r"(?:Neg|Pos)(\d+)", sname, re.IGNORECASE)
        brep = f"r{m_rep.group(1)}" if m_rep else "r1"
        m_tech = re.search(r"_(R\d+)$", run_id, re.IGNORECASE)
        trep = m_tech.group(1).lower() if m_tech else "r03"

        qty = pd.to_numeric(raw[tcol], errors="coerce").astype("float64")
        q_col = f"{prefix}.EG.Qvalue"
        rt_col = f"{prefix}.EG.ApexRT"
        qval = (
            pd.to_numeric(raw[q_col], errors="coerce").astype("float64")
            if q_col in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        rt_min = (
            pd.to_numeric(raw[rt_col], errors="coerce").astype("float64")
            if rt_col in raw.columns
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        obs = valid_pep & qty.notna() & qty.gt(0.0)
        if not bool(obs.any()):
            continue
        idx = raw.index[obs]
        n_obs = len(idx)
        sub_pep = peps.loc[idx].reset_index(drop=True)
        sub_prot = prots.loc[idx].reset_index(drop=True)
        sub_qty = qty.loc[idx].reset_index(drop=True)
        sub_q = qval.loc[idx].reset_index(drop=True)
        sub_q = sub_q.where((sub_q >= 0.0) & (sub_q <= 1.0), np.nan)
        sub_rt = rt_min.loc[idx].reset_index(drop=True)
        sub_rt = sub_rt.where((sub_rt >= 0.0) & (sub_rt <= 500.0), np.nan)
        is_irt = sub_prot.str.contains("biognosys|irt", case=False, regex=True) | sub_pep.isin(
            _BIOGNOSYS_IRT_PEPTIDES
        )
        row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        arm_slug = "a02_pos" if is_pos else "a02_neg"
        alleles = f"HLA-A*02:01;{_JURKAT_HLA1}" if is_pos else _JURKAT_HLA1
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:croce2025:{arm_slug}:{brep}:{trep}:" + row_nums,
                    "dataset_id": "croce_2025_jurkat_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD058478",
                    "source_record_id": f"Search_.zip:{run_id}:" + row_nums,
                    "source_file": "Search_.zip",
                    "source_locator": f"zip=Search_.zip;run={run_id};idx=" + row_nums,
                    "sample_id": f"croce2025:jurkat:{arm_slug}:{brep}_{trep}",
                    "sample_label": (
                        f"Jurkat {'+HLA-A*02:01' if is_pos else 'parental (A*02-neg)'} DIA {brep} {trep}"
                    ),
                    "condition_id": f"croce2025_jurkat_{arm_slug}",
                    "control_condition_id": "croce2025_jurkat_a02_neg" if is_pos else "",
                    "contrast_group_id": "croce2025_jurkat_a0201_transfectant",
                    "biological_replicate": brep,
                    "technical_replicate": trep,
                    "run_id": run_id,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "Jurkat",
                    "source_tissue": "blood",
                    "mhc_class": "I",
                    "mhc_allele_set": alleles,
                    "mhc_construct": "mhc_transfectant" if is_pos else "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "Spectronaut19_DIA_EG_TotalQuantity",
                    "peptide": sub_pep,
                    "peptide_modifications_raw": "",
                    "parent_protein_raw": sub_prot,
                    "precursor_charge": "",
                    "quantity_kind": "intensity",
                    "quantitative_value": sub_qty,
                    "quantitative_raw": sub_qty.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": "",
                    "instrument": "Orbitrap Eclipse",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "unalkylated",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "Spectronaut 19.2",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": "HLA-A*02:01" if is_pos else "",
                    "perturbation_mode": "transfection" if is_pos else "none",
                    "ms_id_evidence": "msms",
                    "quantification_level": "peptide",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "identification_qvalue": sub_q,
                    "retention_time_min": sub_rt,
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_stratikos_2025_a375_erap1_allotypes_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse Nikopaschou/Stratikos 2025 (PMID 41130749 / PXD066752) A-375 ERAP1 Allotype 2 vs 10 DIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("stratikos_2025_a375_erap1_allotypes_dia", {})
    pmid = int(reg.get("pmid", 41130749))
    study_label = str(
        reg.get("study_label")
        or "Nikopaschou/Stratikos 2025 — A-375 ERAP1 Allotype 2 vs 10 (+ IFN-gamma) FragPipe HLA-DIA (PXD066752)"
    )
    pr_path = root / "report.pr_matrix.tsv"
    if not pr_path.is_file():
        return empty_quantitative_ms_frame()

    key_meta: dict[str, tuple[str, str, str]] = {}
    key_path = root / "key_ERAP1_allotypes.xlsx"
    if key_path.is_file():
        kdf = pd.read_excel(key_path)
        if "Sample" in kdf.columns:
            cond_vals = kdf["Condition"].tolist() if "Condition" in kdf.columns else [""] * len(kdf)
            brep_vals = (
                kdf["Biological Replicate"].tolist()
                if "Biological Replicate" in kdf.columns
                else ["1"] * len(kdf)
            )
            trep_vals = (
                kdf["Technical Replicate"].tolist()
                if "Technical Replicate" in kdf.columns
                else ["1"] * len(kdf)
            )
            for s_raw, c_raw, b_raw, t_raw in zip(
                kdf["Sample"].tolist(), cond_vals, brep_vals, trep_vals, strict=True
            ):
                s_tok = str(s_raw or "").strip().lower()
                cond = str(c_raw or "").strip()
                brep = str(b_raw or "1").strip()
                trep = str(t_raw or "1").strip()
                if s_tok:
                    key_meta[s_tok] = (cond, f"b{brep}", f"t{trep}")

    raw = pd.read_csv(pr_path, sep="\t", low_memory=False)
    if raw.empty or "Stripped.Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    peps = (
        raw["Stripped.Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    valid_pep = peps.str.len().ge(5)
    mods = (
        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
        if "Modified.Sequence" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    mods = mods.where(mods.ne(peps), "")
    chgs = (
        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor.Charge" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    pids = (
        raw["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    genes = (
        raw["Genes"].astype("string").fillna("").str.strip()
        if "Genes" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )
    parent = pids.where(genes.eq(""), pids + " (" + genes + ")")

    run_cols = [c for c in raw.columns if str(c).lower().endswith(".raw")]
    parts: list[pd.DataFrame] = []
    for col in run_cols:
        fname_tok = str(col).replace("\\", "/").split("/")[-1]
        cond_raw, brep, trep = key_meta.get(fname_tok.lower(), ("Allotype 2", "b1", "t1"))
        is_all10 = "10" in cond_raw
        arm_slug = "allotype10" if is_all10 else "allotype2"
        qty = pd.to_numeric(raw[col], errors="coerce").astype("float64")
        obs = valid_pep & qty.notna() & qty.gt(0.0)
        if not bool(obs.any()):
            continue
        idx = raw.index[obs]
        n_obs = len(idx)
        sub_pep = peps.loc[idx].reset_index(drop=True)
        sub_qty = qty.loc[idx].reset_index(drop=True)
        is_irt = sub_pep.isin(_BIOGNOSYS_IRT_PEPTIDES)
        row_nums = pd.Series(np.arange(1, n_obs + 1), dtype="string")
        run_stem = fname_tok.rsplit(".", 1)[0]
        parts.append(
            pd.DataFrame(
                {
                    "measurement_id": f"qms:stratikos2025:{run_stem}:" + row_nums,
                    "dataset_id": "stratikos_2025_a375_erap1_allotypes_dia",
                    "pmid": pmid,
                    "study_label": study_label,
                    "source_accession": "PXD066752",
                    "source_record_id": f"report.pr_matrix.tsv:{fname_tok}:" + row_nums,
                    "source_file": "report.pr_matrix.tsv",
                    "source_locator": f"file=report.pr_matrix.tsv;run={fname_tok};idx=" + row_nums,
                    "sample_id": f"stratikos2025:a375:{arm_slug}:{run_stem}",
                    "sample_label": (
                        f"A-375 ERAP1 {'Allotype 10' if is_all10 else 'Allotype 2'} IFNg DIA {brep}_{trep}"
                    ),
                    "condition_id": f"stratikos2025_a375_erap1_{arm_slug}",
                    "control_condition_id": (
                        "stratikos2025_a375_erap1_allotype2" if is_all10 else ""
                    ),
                    "contrast_group_id": "stratikos2025_a375_erap1_allotype10_vs_2",
                    "biological_replicate": brep,
                    "technical_replicate": trep,
                    "run_id": fname_tok,
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "Homo sapiens",
                    "cell_line_name": "A-375",
                    "source_tissue": "skin",
                    "mhc_class": "I",
                    "mhc_allele_set": _A375_HLA1,
                    "mhc_construct": "native_endogenous",
                    "measured_pool": "hla_class_i_elution",
                    "extraction_method": "whole_cell_ip",
                    "quantification_method": "FragPipe22_DIANN_HLA_DIA_precursor_quantity",
                    "peptide": sub_pep,
                    "peptide_modifications_raw": mods.loc[idx].reset_index(drop=True),
                    "parent_protein_raw": parent.loc[idx].reset_index(drop=True),
                    "precursor_charge": chgs.loc[idx].reset_index(drop=True),
                    "quantity_kind": "intensity",
                    "quantitative_value": sub_qty,
                    "quantitative_raw": sub_qty.map(lambda v: f"{v:.6g}").astype("string"),
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "normalization_method": "",
                    "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
                    "source_conflict_note": "",
                    "instrument": "Q Exactive HF-X",
                    "fragmentation": "HCD",
                    "acquisition_mode": "DIA",
                    "ion_mobility_mode": "none",
                    "alkylation_state": "open_cysteinylation",
                    "fdr_tier": "strict_le_1pct",
                    "prep_protocol": "acid_elution_ip",
                    "ip_antibody": "W6/32",
                    "search_engine": "FragPipe 22.0;DIA-NN",
                    "processing_pathway": "endogenous_whole_cell",
                    "perturbation_target": (
                        "ERAP1_allotype10;IFNG" if is_all10 else "ERAP1_allotype2;IFNG"
                    ),
                    "perturbation_mode": "allotype_variant",
                    "ms_id_evidence": "msms",
                    "quantification_level": "precursor",
                    "is_imputed": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "is_match_between_runs": pd.Series(False, index=range(n_obs), dtype="boolean"),
                    "quant_metric": "dia_precursor_quantity",
                    "quant_evidence_type": "dia_library_match",
                }
            )
        )
    if not parts:
        return empty_quantitative_ms_frame()
    return _finalize_quantitative_frame(pd.concat(parts, ignore_index=True))


def parse_modc_2026_hladr_dia(source_dir: str | Path) -> pd.DataFrame:
    """Parse MoDC 2026 (PXD081004) Orbitrap Eclipse FragPipe 22 + DIA-NN HLA-DR Class II DIA (#1848)."""
    root = Path(source_dir)
    reg = load_quantitative_ms_registry().get("modc_2026_hladr_dia", {})
    study_label = str(
        reg.get("study_label")
        or "MoDC 2026 — Human monocyte-derived dendritic cell HLA-DR Class II DIA ± SK-BR-3 lysate (PXD081004)"
    )
    fpath = root / "report_original_all.xlsx"
    if not fpath.is_file():
        return empty_quantitative_ms_frame()

    usecols = [
        "Run",
        "Protein.Ids",
        "Genes",
        "Modified.Sequence",
        "Stripped.Sequence",
        "Precursor.Charge",
        "Precursor.Quantity",
        "Q.Value",
        "PEP",
        "RT",
    ]
    raw = pd.read_excel(fpath, usecols=lambda c: c in usecols)
    if raw.empty or "Stripped.Sequence" not in raw.columns:
        return empty_quantitative_ms_frame()

    qty = pd.to_numeric(raw["Precursor.Quantity"], errors="coerce").astype("float64")
    qval = (
        pd.to_numeric(raw["Q.Value"], errors="coerce").astype("float64")
        if "Q.Value" in raw.columns
        else pd.Series(np.nan, index=raw.index, dtype="float64")
    )
    # Guard Q.Value against European-locale Excel decimal-point stripping (values > 1.0 -> NaN)
    # BEFORE applying the 1% DIA-NN Q.Value cutoff so valid 1%-FDR rows with corrupted decimal
    # formatting are not silently dropped (#1875). Uncorrupted high q-values in (0.01, 1.0]
    # are still rejected.
    qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)
    pep = (
        raw["Stripped.Sequence"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.upper()
        .str.replace(_NON_AA_RE, "", regex=True)
    )
    # Enforce 1% DIA-NN precursor Q.Value cutoff and positive quantity mask.
    keep = pep.str.len().ge(5) & qty.notna() & qty.gt(0.0) & (qval.isna() | qval.le(0.01))
    raw = raw.loc[keep].reset_index(drop=True)
    qval = qval.loc[keep].reset_index(drop=True)
    pep = pep.loc[keep].reset_index(drop=True)
    if raw.empty:
        return empty_quantitative_ms_frame()

    n_rows = len(raw)
    run_s = raw["Run"].astype("string").fillna("").str.strip()
    run_meta: dict[str, tuple[str, str, str, str, str, str, str]] = {}
    for r_tok in run_s.unique().tolist():
        m = re.match(r"^(DC\d+)([CP])_(R\d+)$", r_tok, re.IGNORECASE)
        if m:
            donor = m.group(1).upper()
            is_pulsed = m.group(2).upper() == "P"
            trep = m.group(3).lower()
        else:
            donor, is_pulsed, trep = r_tok, False, "r03"
        cid = f"modc2026_{donor.lower()}_{'pulsed' if is_pulsed else 'control'}"
        # Quarantine European-locale Excel-corrupted intensities to presence-only (#1875):
        # withhold control_condition_id / contrast_group_id so corrupted Precursor.Quantity
        # values cannot generate bogus ±19 log2FC paired contrasts.
        ctrl_id = ""
        cg_id = ""
        lbl = (
            f"MoDC {donor} {'SK-BR-3 lysate pulsed' if is_pulsed else 'control'} HLA-DR DIA {trep}"
        )
        ptgt = "SKBR3_lysate_pulsing" if is_pulsed else ""
        pmode = "other" if is_pulsed else "none"
        run_meta[r_tok] = (cid, ctrl_id, cg_id, lbl, donor, trep, f"{ptgt}|{pmode}")

    cid_s = run_s.map({k: v[0] for k, v in run_meta.items()}).astype("string")
    ctrl_s = run_s.map({k: v[1] for k, v in run_meta.items()}).astype("string")
    cg_s = run_s.map({k: v[2] for k, v in run_meta.items()}).astype("string")
    lbl_s = run_s.map({k: v[3] for k, v in run_meta.items()}).astype("string")
    donor_s = run_s.map({k: v[4] for k, v in run_meta.items()}).astype("string")
    trep_s = run_s.map({k: v[5] for k, v in run_meta.items()}).astype("string")
    ptgt_s = run_s.map({k: v[6].split("|", 1)[0] for k, v in run_meta.items()}).astype("string")
    pmode_s = run_s.map({k: v[6].split("|", 1)[1] for k, v in run_meta.items()}).astype("string")

    mod_raw = (
        raw["Modified.Sequence"].astype("string").fillna("").str.strip()
        if "Modified.Sequence" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    mod_raw = mod_raw.where(mod_raw.ne(pep), "")
    pids = (
        raw["Protein.Ids"].astype("string").fillna("").str.strip()
        if "Protein.Ids" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    genes = (
        raw["Genes"].astype("string").fillna("").str.strip()
        if "Genes" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    parent = pids.where(genes.eq(""), pids + " (" + genes + ")")
    chg = (
        pd.to_numeric(raw["Precursor.Charge"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
        if "Precursor.Charge" in raw.columns
        else pd.Series("", index=range(n_rows), dtype="string")
    )
    qval = qval.where((qval >= 0.0) & (qval <= 1.0), np.nan)
    pep_err = (
        pd.to_numeric(raw["PEP"], errors="coerce").astype("float64")
        if "PEP" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    pep_err = pep_err.where((pep_err >= 0.0) & (pep_err <= 1.0), np.nan)
    # Guard RT against European-locale Excel decimal-point stripping (values > 500 min -> NaN).
    rt_min = (
        pd.to_numeric(raw["RT"], errors="coerce").astype("float64")
        if "RT" in raw.columns
        else pd.Series(np.nan, index=range(n_rows), dtype="float64")
    )
    rt_min = rt_min.where((rt_min >= 0.0) & (rt_min <= 500.0), np.nan)
    is_irt = pids.str.contains("biognosys|irt", case=False, regex=True) | pep.isin(
        _BIOGNOSYS_IRT_PEPTIDES
    )
    row_nums = pd.Series(np.arange(1, n_rows + 1), dtype="string")
    out = pd.DataFrame(
        {
            "measurement_id": "qms:modc2026:hladr:" + row_nums,
            "dataset_id": "modc_2026_hladr_dia",
            "pmid": pd.Series(pd.NA, index=range(n_rows), dtype="Int64"),
            "study_label": study_label,
            "source_accession": "PXD081004",
            "source_record_id": "report_original_all.xlsx:" + row_nums,
            "source_file": "report_original_all.xlsx",
            "source_locator": "file=report_original_all.xlsx;row=" + row_nums,
            "sample_id": "modc2026:hladr:" + run_s,
            "sample_label": lbl_s,
            "condition_id": cid_s,
            "control_condition_id": ctrl_s,
            "contrast_group_id": cg_s,
            "biological_replicate": donor_s,
            "technical_replicate": trep_s,
            "run_id": run_s,
            "organism_name": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "mhc_species": "Homo sapiens",
            "cell_line_name": "",
            "source_tissue": "blood",
            "mhc_class": "II",
            "mhc_allele_set": "",
            "mhc_construct": "native_endogenous",
            "measured_pool": "hla_class_ii_elution",
            "extraction_method": "whole_cell_ip",
            "quantification_method": "FragPipe22_DIANN_HLA_DR_DIA_presence_only_locale_corrupted",
            "peptide": pep,
            "peptide_modifications_raw": mod_raw,
            "parent_protein_raw": parent,
            "precursor_charge": chg,
            "quantity_kind": "other",
            "quantitative_value": np.nan,
            "quantitative_raw": "",
            "value_status": "observed",
            "measurement_unit": "unknown",
            "quantity_scale": "unknown",
            "normalization_method": "",
            "eligibility_status": np.where(is_irt, "technical_standard_irt", "admitted"),
            "source_conflict_note": (
                "Intensities quarantined to presence-only (#1875): PRIDE PXD081004 "
                "report_original_all.xlsx exhibits European-locale Excel decimal-point stripping "
                "across Precursor.Quantity, Q.Value, and RT; corrupted Q.Value/PEP/RT values are "
                "masked to NaN while valid 1% FDR detections are retained."
            ),
            "instrument": "Orbitrap Eclipse",
            "fragmentation": "HCD",
            "acquisition_mode": "DIA",
            "ion_mobility_mode": "none",
            "alkylation_state": "unalkylated",
            "fdr_tier": "strict_le_1pct",
            "prep_protocol": "acid_elution_ip",
            "ip_antibody": "L243",
            "search_engine": "FragPipe 22.0;DIA-NN",
            "processing_pathway": "endogenous_whole_cell",
            "perturbation_target": ptgt_s,
            "perturbation_mode": pmode_s,
            "ms_id_evidence": "msms",
            "quantification_level": "precursor",
            "is_imputed": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "is_match_between_runs": pd.Series(False, index=range(n_rows), dtype="boolean"),
            "identification_qvalue": qval,
            "identification_pep": pep_err,
            "retention_time_min": rt_min,
            "quant_metric": "unknown",
            "quant_evidence_type": "dia_library_match",
        }
    )
    return _finalize_quantitative_frame(out)


def ingest_quantitative_ms_dataset(dataset_id: str, source_dir: str | Path) -> pd.DataFrame:
    """Compile and normalize one registered quantitative MS study from verified source files."""
    src = Path(source_dir)
    if dataset_id == "shapiro_2025_hap1":
        if (src / "mmc6.csv").is_file() or (src / "mmc8.csv").is_file():
            return parse_hap1_supplement_tables(src)
        return normalize_hap1_quantitative_package(src)

    if dataset_id == "nanaware_2024_lymph_dc":
        from .mapp_evidence import _Sink
        from .nanaware_lymph import CONTRACT, SCHEMAS, _workbook_block

        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="hitlist-qms-nanaware-") as tmp:
            typed_dir = Path(tmp) / "typed"
            typed_dir.mkdir(parents=True)
            sinks = {
                name: _Sink(typed_dir, name, schema=SCHEMAS[name])
                for name in ("contexts", "samples", "source_records", "observations", "quantities")
            }
            try:
                for name in ("contexts", "samples"):
                    for row in contract[name]:
                        sinks[name].add(row)
                sample_index = {row["sample_id"]: row for row in contract["samples"]}
                for block in contract["blocks"]:
                    _workbook_block(src, block, sinks, sample_index)
            finally:
                for sink in sinks.values():
                    sink.close()
            return normalize_nanaware_lymph_package(typed_dir)

    if dataset_id == "stopfer_2020_hipmhc_tmt":
        from .perturbation_quantities import source_contract
        from .perturbation_quantity_compiler import write_perturbation_tables

        frames: list[pd.DataFrame] = []
        contract = source_contract()
        pert_assets = {a["filename"]: src / a["filename"] for a in contract["assets"]}
        if all(p.is_file() for p in pert_assets.values()):
            with tempfile.TemporaryDirectory(prefix="hitlist-qms-stopfer2020-") as tmp:
                typed_dir = Path(tmp) / "typed"
                write_perturbation_tables(src, typed_dir, contract)
                frames.append(normalize_perturbation_quantities_package(typed_dir))
        moesm4 = src / "41467_2020_16588_MOESM4_ESM.xlsx"
        if moesm4.is_file():
            frames.append(parse_stopfer_2020_absolute_table(moesm4))
        return (
            _finalize_quantitative_frame(pd.concat(frames, ignore_index=True))
            if frames
            else empty_quantitative_ms_frame()
        )

    if dataset_id == "stopfer_2021_surequant_isomhc":
        return parse_stopfer_2021_quantitative_tables(src)

    if dataset_id == "pollock_2021_tomahaq":
        return parse_pollock_2021_tomahaq_tables(src)

    if dataset_id == "wu_2019_lc_mrm":
        moesm5 = src / "41467_2019_10661_MOESM5_ESM.xlsx"
        if not moesm5.is_file():
            raise FileNotFoundError(f"Wu 2019 source workbook not found: {moesm5}")
        return parse_wu_2019_lc_mrm_table(moesm5)

    if dataset_id == "temponeras_2022_erap2i":
        peptides = src / "peptides.txt"
        if not peptides.is_file():
            raise FileNotFoundError(f"Temponeras 2022 MaxQuant peptides.txt not found: {peptides}")
        return parse_temponeras_2022_erap2i_table(peptides)

    if dataset_id == "a375_2025_erap1_ko_inh":
        mmc2 = src / "mmc2.xlsx"
        if not mmc2.is_file():
            raise FileNotFoundError(f"A-375 2025 mmc2.xlsx workbook not found: {mmc2}")
        frames = [parse_a375_2025_erap1_workbook(mmc2)]
        pg_matrix = src / "Stratikos_30431_181224_report.pg_matrix.tsv"
        key_xlsx = src / "KEY_30431.xlsx"
        if pg_matrix.is_file() and key_xlsx.is_file():
            frames.append(parse_a375_2025_bulk_proteome(pg_matrix, key_xlsx))
        return (
            frames[0]
            if len(frames) == 1
            else _finalize_quantitative_frame(pd.concat(frames, ignore_index=True))
        )

    if dataset_id == "tsao_2024_erap_hlae":
        return parse_tsao_2024_erap_hlae_tables(src)

    if dataset_id == "chen_2020_b51_erap1_kd":
        supp = src / "153410_2_supp_490789_q6zj38.xlsx"
        if not supp.is_file():
            raise FileNotFoundError(f"Chen 2020 source workbook not found: {supp}")
        return parse_chen_2020_b51_erap1_workbook(supp)

    if dataset_id == "sanz_bravo_2018b_erap2_oe":
        peptides = src / "peptides.txt"
        if not peptides.is_file():
            raise FileNotFoundError(f"Sanz-Bravo 2018b MaxQuant peptides.txt not found: {peptides}")
        return parse_sanz_bravo_2018b_erap2_table(peptides)

    if dataset_id == "kaur_2023_b44_tapasin":
        return parse_kaur_2023_b44_tapasin(src)

    if dataset_id == "pxd054743_b44_tapasin_focusing":
        mzid = src / "B44_peptides_1_1_0.mzid.gz"
        if not mzid.is_file():
            raise FileNotFoundError(f"PXD054743 mzid.gz not found: {mzid}")
        return parse_pxd054743_b44_tapasin_focusing(mzid)

    if dataset_id == "aflalo_2025_b44_tapbpr":
        table1 = src / "Table1.xlsx"
        if not table1.is_file():
            raise FileNotFoundError(f"Aflalo 2025 Table1.xlsx not found: {table1}")
        return parse_aflalo_2025_b44_tapbpr_workbook(table1)

    if dataset_id == "altenburg_2026_mouse_tapbpr":
        table1 = src / "Table1.xlsx"
        if not table1.is_file():
            raise FileNotFoundError(f"Altenburg 2026 Table1.xlsx not found: {table1}")
        return parse_altenburg_2026_mouse_tapbpr_workbook(table1)

    if dataset_id == "alvaro_benito_2018_hla_dm":
        return parse_alvaro_benito_2018_hla_dm_tables(src)

    if dataset_id == "welsh_2020_h2o_ko":
        return parse_welsh_2020_h2o_ko_tables(src)

    if dataset_id == "olsson_2022_dodm_ratio":
        mmc4 = src / "PMC10329146_mmc4.xlsx"
        if not mmc4.is_file():
            raise FileNotFoundError(f"Olsson 2022 DO:DM workbook not found: {mmc4}")
        return parse_olsson_2022_dodm_ratio_workbook(mmc4)

    if dataset_id == "bergseng_2015_dq":
        moesm3 = src / "251_2014_819_MOESM3_ESM.xlsx"
        if not moesm3.is_file():
            raise FileNotFoundError(f"Bergseng 2015 DQ workbook not found: {moesm3}")
        return parse_bergseng_2015_dq_workbook(moesm3)

    if dataset_id == "wolf_levy_2018_mapp":
        moesm10 = src / "41587_2018_BFnbt4279_MOESM10_ESM.xlsx"
        if not moesm10.is_file():
            raise FileNotFoundError(f"Wolf-Levy 2018 MAPP workbook not found: {moesm10}")
        return parse_wolf_levy_2018_mapp_workbook(moesm10)

    if dataset_id == "goldberg_2025_mapp":
        sup_zip = src / "41586_2025_8615_MOESM5_ESM.zip"
        if not sup_zip.is_file():
            raise FileNotFoundError(f"Goldberg 2025 MAPP supplement zip not found: {sup_zip}")
        return parse_goldberg_2025_mapp_zip(sup_zip)

    if dataset_id in (
        "wolf_levy_2018_mapp_epoxomicin",
        "wolf_levy_2018_mapp_cytokine_timecourse",
    ):
        peptides = src / "peptides.txt"
        if not peptides.is_file():
            raise FileNotFoundError(
                f"Wolf-Levy 2018 controlled MAPP peptides.txt not found: {peptides}"
            )
        return parse_wolf_levy_2018_controlled_mapp_table(peptides, dataset_id=dataset_id)

    if dataset_id == "meurer_2021_dp_dm":
        return parse_meurer_2021_dp_dm_supplements(src)

    if dataset_id == "nielsen_2018_bola_class1":
        return parse_nielsen_2018_bola_supplement(src)

    if dataset_id == "motz_2022_pig_sla_class1":
        return parse_motz_2022_pig_sla_supplement(src)

    if dataset_id == "gomez_zepeda_2024_pasef":
        return parse_gomez_zepeda_2024_pasef_zips(src)

    if dataset_id == "psoriatic_arthritis_2026_pasef":
        return parse_psoriatic_arthritis_2026_pasef(src)

    if dataset_id == "pxd051490_slp_dia_dda":
        return parse_pxd051490_slp_dia_dda(src)

    if dataset_id == "chong_2018_ht_immunopeptidomics":
        return parse_chong_2018_ht_immunopeptidomics_zip(src)

    if dataset_id == "de_beijer_2022_hbv_hepatocytes":
        return parse_de_beijer_2022_hbv_hepatocytes_workbook(src)

    if dataset_id == "sarkizova_2020_monoallelic_hla1":
        return parse_sarkizova_2020_monoallelic_ssv(src)

    if dataset_id == "strazar_2023_monoallelic_hla2":
        return parse_strazar_2023_monoallelic_ssv(src)

    if dataset_id == "bassani_sternberg_2016_melanoma":
        return parse_bassani_sternberg_2016_melanoma_workbook(src)

    if dataset_id == "pearson_2016_bs2017_s2":
        return parse_pearson_2016_bs2017_s2_zip(src)

    if dataset_id == "bassani_sternberg_2017_s1":
        return parse_bassani_sternberg_2017_s1_zip(src)

    if dataset_id == "mommen_2014_gr_ethcd":
        return parse_mommen_2014_gr_ethcd_workbook(src)

    if dataset_id == "wahle_2023_imbas_diapasef":
        return parse_wahle_2023_imbas_diapasef(src)

    if dataset_id == "phulphagar_2023_timstof_pasef":
        return parse_phulphagar_2023_timstof_pasef(src)

    if dataset_id == "hofer_2023_tofims_pasef":
        return parse_hofer_2023_tofims_pasef(src)

    if dataset_id == "lannan_2025_monoallelic_hladr":
        return parse_lannan_2025_monoallelic_hladr(src)

    if dataset_id == "mhc1_tip_2026_astral_mae":
        return parse_mhc1_tip_2026_astral_mae(src)

    if dataset_id == "melanoma_2026_astral_shla":
        return parse_melanoma_2026_astral_shla(src)

    if dataset_id == "uorf_2025_faims_dia":
        return parse_uorf_2025_faims_dia(src)

    if dataset_id == "torres_fernandez_2026_h1048_faims_dia":
        return parse_torres_fernandez_2026_h1048_faims_dia(src)

    if dataset_id == "willems_2025_diapasef_hela":
        return parse_willems_2025_diapasef_hela(src)

    if dataset_id == "jappe_2020_thermostability_dia":
        return parse_jappe_2020_thermostability_dia(src)

    if dataset_id == "dc24_2026_zenoswath_thermostability":
        return parse_dc24_2026_zenoswath_thermostability(src)

    if dataset_id == "dc24_2026_mrmhr_thermostability":
        return parse_dc24_2026_mrmhr_thermostability(src)

    if dataset_id == "hla_ligand_atlas_2025_dia":
        return parse_hla_ligand_atlas_2025_dia(src)

    if dataset_id == "c1r_2023_dia_purcell":
        return parse_c1r_2023_dia_purcell(src)

    if dataset_id == "santambrogio_2021_mouse_iab_dia":
        return parse_santambrogio_2021_mouse_iab_dia(src)

    if dataset_id == "excedion_2025_ethcd_hla":
        return parse_excedion_2025_ethcd_hla(src)

    if dataset_id == "panc1_2025_zenoswath_brp":
        return parse_panc1_2025_zenoswath_brp(src)

    if dataset_id == "zenotof_2026_excid_phospho":
        return parse_zenotof_2026_excid_phospho(src)

    if dataset_id == "impens_2026_micro_ip_timstof":
        return parse_impens_2026_micro_ip_timstof(src)

    if dataset_id == "dmso_2026_hla_supercharging":
        return parse_dmso_2026_hla_supercharging(src)

    if dataset_id == "venafra_2026_bv173_diapasef":
        return parse_venafra_2026_bv173_diapasef(src)

    if dataset_id == "saprim_2023_mdamb231_dia":
        return parse_saprim_2023_mdamb231_dia(src)

    if dataset_id == "forster_2026_caski_directdia":
        return parse_forster_2026_caski_directdia(src)

    if dataset_id == "temponeras_2023_a375_erap1_dia":
        return parse_temponeras_2023_a375_erap1_dia(src)

    if dataset_id == "croce_2025_jurkat_dia":
        return parse_croce_2025_jurkat_dia(src)

    if dataset_id == "stratikos_2025_a375_erap1_allotypes_dia":
        return parse_stratikos_2025_a375_erap1_allotypes_dia(src)

    if dataset_id == "modc_2026_hladr_dia":
        return parse_modc_2026_hladr_dia(src)

    raise ValueError(
        f"No quantitative MS ingestion adapter registered for dataset_id={dataset_id!r}"
    )


def build_quantitative_ms(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    out_path: str | Path | None = None,
    force: bool = False,
    fetch: bool = True,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
    samples_df: pd.DataFrame | None = None,
    link_samples: bool = True,
) -> dict[str, Any]:
    """Fetch, validate, ingest, and write the unified ``quantitative_ms.parquet`` artifact (#24)."""
    ds_ids = list(datasets) if datasets is not None else ingestible_quantitative_ms_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "quantitative_ms_sources"
    if fetch:
        source_dirs = fetch_quantitative_ms_sources(
            ds_ids,
            source_root=root,
            force=force,
            allow_unverified_checksum=allow_unverified_checksum,
            verbose=verbose,
        )
    else:
        registry = load_quantitative_ms_registry()
        source_dirs = {
            ds_id: (
                Path(__file__).parent / "data" / "supplementary"
                if (registry.get(ds_id) or {}).get("packaged_supplementary_dir")
                else root / ds_id
            )
            for ds_id in ds_ids
        }

    resolved_samples = samples_df
    if link_samples and resolved_samples is None:
        samples_p = dataset_path("samples.parquet", root=data_dir())
        if samples_p.exists():
            resolved_samples = pd.read_parquet(samples_p)

    # Stream datasets in sorted dataset_id order so peak RAM stays bounded by a single
    # cohort while preserving exact global sort order and summary metadata (#1865).
    ordered_ds_ids = sorted(dict.fromkeys(ds_ids))

    def _iter_datasets() -> Iterable[pd.DataFrame]:
        for ds_id in ordered_ds_ids:
            if verbose:
                print(f"Ingesting {ds_id} from {source_dirs[ds_id]} ...")
            df = ingest_quantitative_ms_dataset(ds_id, source_dirs[ds_id])
            if verbose:
                print(f"  -> {len(df):,} rows ({df['peptide'].nunique():,} unique peptides)")
            if not df.empty:
                yield df
            del df

    return write_quantitative_ms_parquet_stream(
        _iter_datasets(),
        out_path=out_path,
        samples_df=resolved_samples,
        already_finalized=True,
    )
