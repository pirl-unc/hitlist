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

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .curation_yaml import load_curation_yaml
from .dataset import dataset_path
from .downloads import data_dir
from .parquet_io import atomic_write_parquet

SCHEMA_VERSION: int = 1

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
    "eligibility_status",
    "source_conflict_note",
)

_FLOAT_COLUMNS: frozenset[str] = frozenset({"quantitative_value", "lod_value", "lloq_value"})
_INT_COLUMNS: frozenset[str] = frozenset({"pmid"})

_BOUND_RE = re.compile(
    r"^\s*(?:<|<=|below\s+l?lo[dq]\s*[:=]?\s*)\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*$",
    re.IGNORECASE,
)
_BELOW_LOD_TEXT_RE = re.compile(r"<\s*lod|below\s*lod|blod|nd\b|not\s+detected", re.IGNORECASE)
_BELOW_LLOQ_TEXT_RE = re.compile(r"<\s*lloq|below\s*lloq|bloq|blloq", re.IGNORECASE)


def _registry_path() -> Path:
    return Path(__file__).parent / "data" / "quantitative_ms.yaml"


def quantitative_ms_path() -> Path:
    """Default path for the shared ``quantitative_ms.parquet`` modality table."""
    return dataset_path("quantitative_ms.parquet", root=data_dir())


def quantitative_ms_meta_path() -> Path:
    """Default path for the SHA-256 manifest sidecar of ``quantitative_ms.parquet``."""
    return dataset_path("quantitative_ms_meta.json", root=data_dir())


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
        for unit in entry.get("measurement_units") or ():
            if unit not in MEASUREMENT_UNIT_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown measurement_unit {unit!r}")
        for kind in entry.get("quantity_kinds") or ():
            if kind not in QUANTITY_KIND_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown quantity_kind {kind!r}")
        for scale in entry.get("quantity_scales") or ():
            if scale not in QUANTITY_SCALE_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown quantity_scale {scale!r}")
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


def _normalize_value_status(raw_status: object, parsed_status: str) -> str:
    text = str(raw_status or "").strip().lower()
    if not text:
        return parsed_status
    mapping = {
        "observed": "observed",
        "positive": "observed",
        "present": "observed",
        "missing": "missing",
        "na": "missing",
        "empty": "missing",
        "blank": "missing",
        "zero": "zero_reported",
        "zero_reported": "zero_reported",
        "below_lod": "below_lod",
        "blod": "below_lod",
        "below_lloq": "below_lloq",
        "blloq": "below_lloq",
        "failed_qc": "failed_qc",
        "unsearched": "unsearched",
        "non_numeric": "non_numeric",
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


def empty_quantitative_ms_frame() -> pd.DataFrame:
    """Return an empty DataFrame matching :data:`QUANTITATIVE_MS_COLUMNS`."""
    data: dict[str, pd.Series] = {}
    for col in QUANTITATIVE_MS_COLUMNS:
        if col in _FLOAT_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _INT_COLUMNS:
            data[col] = pd.Series(dtype="Int64")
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

    # Invariant: copies_per_cell quantity_kind cannot carry arbitrary_intensity or peak_area unit.
    kind_s = df["quantity_kind"].astype("string").fillna("")
    unit_s = df["measurement_unit"].astype("string").fillna("")
    conflated = kind_s.eq("copies_per_cell") & unit_s.isin({"arbitrary_intensity", "peak_area"})
    if conflated.any():
        raise ValueError(
            f"{int(conflated.sum())} row(s) conflate quantity_kind='copies_per_cell' with "
            "arbitrary intensity/area measurement_unit"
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
        else:
            if col in df.columns:
                out[col] = df[col].astype("string").fillna("")
            else:
                out[col] = pd.Series("", index=df.index, dtype="string")
    out = out.reset_index(drop=True)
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


def normalize_hap1_quantitative_package(package_dir: str | Path) -> pd.DataFrame:
    """Adapt a built #726 HAP1 quantitative package into the shared ``quantitative_ms`` schema."""
    root = Path(package_dir)
    q_path = root / "quantities.parquet"
    if not q_path.is_file():
        raise FileNotFoundError(f"HAP1 quantitative package missing {q_path}")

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
                "condition_id": str(s_info.get("condition_id") or c_info.get("condition_id") or ""),
                "control_condition_id": str(c_info.get("control_condition_id") or ""),
                "biological_replicate": str(s_info.get("biological_replicate_raw") or ""),
                "technical_replicate": "",
                "run_id": "",
                "organism_name": str(c_info.get("organism_name") or "Homo sapiens"),
                "mhc_class": str(c_info.get("mhc_class") or "I"),
                "mhc_allele_set": str(c_info.get("mhc_genotype") or ""),
                "measured_pool": str(c_info.get("measured_pool") or s_info.get("modality") or ""),
                "quantification_method": "DIA_LFQ",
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
                "eligibility_status": str(row.get("eligibility_status") or ""),
                "source_conflict_note": "",
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def normalize_nanaware_lymph_package(package_dir: str | Path) -> pd.DataFrame:
    """Adapt a built #817 Nanaware 2024 lymph/DC package into the shared ``quantitative_ms`` schema."""
    root = Path(package_dir)
    q_path = root / "quantities.parquet"
    if not q_path.is_file():
        raise FileNotFoundError(f"Nanaware lymph package missing {q_path}")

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
        sid = str(row.get("sample_id") or "")
        cid = str(row.get("context_id") or "")
        oid = str(row.get("observation_id") or "")
        srec_id = str(row.get("source_record_id") or "")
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

        rows.append(
            {
                "measurement_id": str(row.get("measurement_id") or ""),
                "dataset_id": "nanaware_2024_lymph_dc",
                "pmid": pmid,
                "study_label": study_label,
                "source_accession": accession,
                "source_record_id": srec_id,
                "source_file": str(r_info.get("source_file") or ""),
                "source_locator": str(row.get("source_cell") or r_info.get("source_locator") or ""),
                "sample_id": sid,
                "sample_label": str(s_info.get("sample_label_raw") or ""),
                "condition_id": cid,
                "control_condition_id": "",
                "biological_replicate": str(s_info.get("biological_replicate_raw") or ""),
                "technical_replicate": "",
                "run_id": "",
                "organism_name": str(c_info.get("organism_name") or ""),
                "mhc_class": str(c_info.get("mhc_class") or ""),
                "mhc_allele_set": str(c_info.get("mhc_genotype") or ""),
                "measured_pool": str(c_info.get("measured_pool") or ""),
                "quantification_method": "DDA_LFQ_area",
                "peptide": str(row.get("peptide_sequence") or "").strip().upper(),
                "peptide_modifications_raw": str(o_info.get("peptide_modifications_raw") or ""),
                "parent_protein_raw": str(row.get("parent_label_raw") or ""),
                "precursor_charge": str(o_info.get("charge_raw") or ""),
                "quantity_kind": q_kind,
                "quantitative_value": q_val,
                "quantitative_raw": str(row.get("quantitative_raw") or q_raw),
                "value_status": v_status,
                "measurement_unit": q_unit,
                "quantity_scale": q_scale,
                "normalization_method": str(c_info.get("normalization_policy") or ""),
                "lod_value": lod_v,
                "lloq_value": lloq_v,
                "eligibility_status": str(row.get("eligibility_status") or ""),
                "source_conflict_note": conflict_note,
            }
        )

    return _finalize_quantitative_frame(pd.DataFrame(rows))


def write_quantitative_ms_parquet(
    frames: list[pd.DataFrame] | pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    meta_path: str | Path | None = None,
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

    sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "parquet_file": target.name,
        "sha256": sha256,
        "size_bytes": target.stat().st_size,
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
    if measured_pool is not None:
        pool_set = {measured_pool} if isinstance(measured_pool, str) else set(measured_pool)
        df = df[df["measured_pool"].isin(pool_set)]
    if measurement_unit is not None:
        unit_set = (
            {measurement_unit} if isinstance(measurement_unit, str) else set(measurement_unit)
        )
        df = df[df["measurement_unit"].isin(unit_set)]
    if observed_only:
        df = df[df["value_status"].isin({"observed", "zero_reported"})]
    return df.reset_index(drop=True)


def summarize_quantitative_ms(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-dataset, per-unit, and per-value_status summary counts."""
    if df.empty:
        return {
            "n_rows": 0,
            "n_datasets": 0,
            "n_peptides": 0,
            "n_samples": 0,
            "n_conditions": 0,
            "counts_by_value_status": {},
            "counts_by_unit": {},
            "counts_by_pool": {},
            "by_dataset": [],
        }
    by_dataset: list[dict[str, Any]] = []
    for ds_id, grp in df.groupby("dataset_id", sort=True):
        by_dataset.append(
            {
                "dataset_id": str(ds_id),
                "n_rows": len(grp),
                "n_peptides": int(grp["peptide"].nunique()),
                "n_samples": int(grp["sample_id"].nunique()),
                "n_conditions": int(grp["condition_id"].replace("", pd.NA).dropna().nunique()),
                "n_observed_rows": int(
                    grp["value_status"].isin({"observed", "zero_reported"}).sum()
                ),
                "n_missing_rows": int(grp["value_status"].eq("missing").sum()),
                "n_censored_rows": int(grp["value_status"].isin({"below_lod", "below_lloq"}).sum()),
                "measurement_units": sorted(
                    {str(u) for u in grp["measurement_unit"].dropna().unique() if str(u)}
                ),
                "measured_pools": sorted(
                    {str(p) for p in grp["measured_pool"].dropna().unique() if str(p)}
                ),
            }
        )
    return {
        "n_rows": len(df),
        "n_datasets": int(df["dataset_id"].nunique()),
        "n_peptides": int(df["peptide"].nunique()),
        "n_samples": int(df["sample_id"].nunique()),
        "n_conditions": int(df["condition_id"].replace("", pd.NA).dropna().nunique()),
        "counts_by_value_status": {
            str(k): int(v) for k, v in df["value_status"].value_counts().items()
        },
        "counts_by_unit": {
            str(k): int(v) for k, v in df["measurement_unit"].value_counts().items()
        },
        "counts_by_pool": {str(k): int(v) for k, v in df["measured_pool"].value_counts().items()},
        "by_dataset": by_dataset,
    }
