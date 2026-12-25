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

"""Canonical column conventions and normalization across Hitlist assay families.

Hitlist serves multiple biological assay modalities (MS presentation, binding
affinity, kinetic/thermal stability, T-cell immunogenicity, perturbation
contrasts, bulk proteomics, and line expression) plus raw evidence-store tables.
This module defines the canonical column names per assay family and provides a
non-destructive :func:`normalize_assay_frame` converter so consumers never have
to guess between historical synonyms (e.g. ``peptide`` vs ``peptide_sequence``,
``measurement_unit`` vs ``measurement_units``, ``pmid`` vs ``source_pmid``,
``comparator_condition_ids`` vs ``control_condition_id``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from .conditions import CONDITION_COLUMNS
from .curation_yaml import load_curation_yaml
from .parquet_io import NULLABLE_BOOLEAN_COLUMN_NAMES

PARQUET_SCHEMA_DICTIONARY_VERSION: int = 1
_SCHEMA_DICTIONARY_PATH = (
    Path(__file__).resolve().parent / "data" / "parquet_schema_dictionary.yaml"
)
_ALLOWED_DICTIONARY_ARROW_TYPES: frozenset[str] = frozenset(
    {
        "string",
        "float64",
        "float32",
        "int64",
        "int32",
        "int16",
        "bool",
        "list<int32>",
        "list<string>",
    }
)

#: Nullable boolean columns whose Arrow type must stay ``bool`` across all partitions (#1203).
NULLABLE_BOOLEAN_TRAINING_COLUMNS: frozenset[str] = NULLABLE_BOOLEAN_COLUMN_NAMES

#: Single explicit lossless native -> shared quantitative projection rename map (#1203).
NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP: MappingProxyType[str, MappingProxyType[str, str]] = (
    MappingProxyType(
        {
            "processing_assays": MappingProxyType(
                {
                    "quant_value": "measurement_value",
                    "quant_raw": "measurement_raw",
                    "endpoint": "measurement_kind",
                    "quant_unit": "measurement_unit",
                    "qualifier": "measurement_inequality",
                }
            ),
            "quantitative_ms": MappingProxyType(
                {
                    "quantitative_value": "measurement_value",
                    "quantitative_raw": "measurement_raw",
                    "quantity_kind": "measurement_kind",
                }
            ),
        }
    )
)

#: 3-field assay descriptor key keeping ``measurement_unit`` outside the key (#1203, #1436).
ASSAY_DESCRIPTOR_KEY_COLUMNS: tuple[str, str, str] = (
    "assay_method",
    "response_measured",
    "assay_ontology_code",
)

#: Structural PDB crystallization condition columns that MUST NOT leak into binding/stability
#: assay projections (#1203).
STRUCTURAL_CRYSTAL_CONDITION_COLUMNS: tuple[str, ...] = (
    "growth_temperature_k",
    "diffraction_temperature_k",
    "crystal_growth_ph",
)

#: Canonical column contracts by assay family.
ASSAY_SCHEMA_CONVENTIONS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        "presentation_ms": (
            "peptide",
            "mhc_restriction",
            "mhc_allele_set",
            "mhc_class",
            "mhc_species",
            "restriction_evidence",
            "sample_label",
            "sample_group",
            "pmid",
            "assay_method",
            "condition",
            "perturbation",
            "condition_category",
            "is_control_arm",
            *CONDITION_COLUMNS,
        ),
        "binding_affinity": (
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "mhc_species",
            "measurement_value",
            "measurement_unit",
            "measurement_inequality",
            "measurement_kind",
            "censoring_status",
            "assay_method",
            "pmid",
        ),
        "stability": (
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "mhc_species",
            "measurement_value",
            "measurement_unit",
            "measurement_inequality",
            "measurement_kind",
            "censoring_status",
            "assay_method",
            "pmid",
        ),
        "tcell": (
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "assay_family",
            "assay_method",
            "response_measured",
            "qualitative_measurement",
            "measurement_value",
            "measurement_unit",
            "measurement_inequality",
            "pmid",
        ),
        "perturbation_contrast": (
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "pmid",
            "condition_id",
            "comparator_condition_ids",
            "condition_control_for",
            "contrast_role",
            "baseline_treatment",
            "condition_vehicle",
            "condition_dose",
            "condition_dose_unit",
            "condition_duration_hours",
            "condition_baseline_engineering",
        ),
        "bulk_proteomics": (
            "peptide",
            "gene_name",
            "sample_label",
            "cell_line_name",
            "measurement_value",
            "measurement_unit",
            "pmid",
        ),
        "line_expression": (
            "gene_id",
            "gene_name",
            "cell_line_name",
            "measurement_value",
            "measurement_unit",
            "pmid",
        ),
        "binding_context_audit": (
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "mhc_species",
            "endpoint_family",
            "measurement_value",
            "measurement_unit",
            "measurement_inequality",
            "censoring_status",
            "assay_method",
            "pmid",
            "source_review_status",
            "protocol_id",
            "context_scope",
            "method_review_status",
            "censor_review_status",
            "limit_applicability_status",
            "replicate_group_id",
            "replicate_group_n_observations",
            "kd_conversion_status",
        ),
        "binding_replicate_group": (
            "replicate_group_id",
            "source_dataset",
            "study_key",
            "pmid",
            "peptide",
            "mhc_restriction",
            "assay_method",
            "endpoint_family",
            "measurement_unit",
            "n_observations",
            "n_exact_or_blank",
            "n_right_censored",
            "n_left_censored",
            "has_conflicting_qualitative",
            "has_conflicting_inequality",
            "aggregation_policy",
        ),
        "tcr_paired_functional": (
            "receptor_id",
            "receptor_pair_id",
            "assay_record_id",
            "pairing_status",
            "peptide",
            "mhc_restriction",
            "mhc_class",
            "trav",
            "traj",
            "cdr3_alpha",
            "trbv",
            "trbj",
            "cdr3_beta",
            "alpha_sequence_provenance",
            "beta_sequence_provenance",
            "assay_type",
            "validation_status",
            "non_validation_scope",
            "qc_status",
            "near_duplicate_group_id",
            "evidence_modality",
        ),
    }
)

#: Explicit synonym -> canonical column name mapping across Hitlist modules.
#: Applied only when the canonical target column is not already present (unless
#: ``keep_aliases=False`` replaces an unambiguous synonym).
COLUMN_SYNONYM_MAP: MappingProxyType[str, str] = MappingProxyType(
    {
        # Peptide sequence
        "peptide_sequence": "peptide",
        # MHC allele / restriction / candidate bag
        "mhc_allele": "mhc_restriction",
        "allele": "mhc_restriction",
        "candidate_alleles": "mhc_allele_set",
        "candidate_mhc_set": "mhc_allele_set",
        "cellular_mhc_genotype": "mhc_genotype",
        "reported_mhc_class": "mhc_class",
        # Quantitative measurements, units, inequalities, qualitative labels
        "quant_value": "measurement_value",
        "quantitative_value": "measurement_value",
        "standardized_value": "measurement_value",
        "quant_raw": "measurement_raw",
        "quantitative_raw": "measurement_raw",
        "quant_unit": "measurement_unit",
        "measurement_units": "measurement_unit",
        "standardized_unit": "measurement_unit",
        "unit": "measurement_unit",
        "raw_measurement_units": "raw_measurement_unit",
        "endpoint": "measurement_kind",
        "quantity_kind": "measurement_kind",
        "qualifier": "measurement_inequality",
        "normalized_inequality": "measurement_inequality",
        "qualitative_result": "qualitative_measurement",
        "source_qualitative_result": "qualitative_measurement",
        "response_frequency_pct": "reported_response_frequency_pct",
        # Condition / contrast / exposure parameters
        "condition_text": "condition",
        "comparator_condition_id": "comparator_condition_ids",
        "control_condition_id": "comparator_condition_ids",
        "partner_condition_id": "comparator_condition_ids",
        "is_comparator_for": "condition_control_for",
        "treatment_dose": "condition_dose",
        "treatment_dose_unit": "condition_dose_unit",
        "duration_hours": "condition_duration_hours",
        # Publication / source identity
        "source_pmid": "pmid",
        "study_pmid": "pmid",
        "reference_pmid": "pmid",
        # Cell / sample identity & expression provenance
        "sample_label_raw": "sample_label",
        "line_key": "cell_line_name",
        "expression_tier": "expression_match_tier",
        # Host / in-vivo process stage compatibility aliases (distinct from in_vitro_process_type)
        "in_vivo_process_type": "process_type",
        "host_process_type": "process_type",
    }
)


def canonical_assay_columns(assay_type: str) -> tuple[str, ...]:
    """Return the canonical column tuple for *assay_type*."""
    if assay_type not in ASSAY_SCHEMA_CONVENTIONS:
        known = sorted(ASSAY_SCHEMA_CONVENTIONS)
        raise ValueError(f"Unknown assay_type {assay_type!r}; choose from {known}")
    return ASSAY_SCHEMA_CONVENTIONS[assay_type]


@lru_cache(maxsize=4)
def load_parquet_schema_dictionary(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the versioned Parquet field/role dictionary (#1203)."""
    target = Path(path) if path is not None else _SCHEMA_DICTIONARY_PATH
    payload = load_curation_yaml(target)
    if not isinstance(payload, dict):
        raise ValueError(f"Parquet schema dictionary at {target} must be a YAML mapping")
    validate_parquet_schema_dictionary(payload)
    return payload


def validate_parquet_schema_dictionary(payload: Mapping[str, Any]) -> None:
    """Validate structure, Arrow types, non-circular aliases, and boundaries (#1203)."""
    version = payload.get("schema_dictionary_version")
    if not isinstance(version, int) or version < 1:
        raise ValueError(f"Invalid schema_dictionary_version: {version!r}")
    boundaries = payload.get("boundaries")
    if not isinstance(boundaries, Mapping):
        raise ValueError("Parquet schema dictionary missing 'boundaries' mapping")
    for req_boundary in ("assay_context_1191", "confidence_1192", "numeric_provenance_1196"):
        if req_boundary not in boundaries:
            raise ValueError(
                f"Parquet schema dictionary missing required boundary {req_boundary!r}"
            )
    fields = payload.get("fields")
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("Parquet schema dictionary missing non-empty 'fields' mapping")
    alias_owners: dict[str, str] = {}
    for name, spec in fields.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Schema dictionary field {name!r} must be a mapping")
        arrow_type = str(spec.get("arrow_type") or "").strip()
        if arrow_type not in _ALLOWED_DICTIONARY_ARROW_TYPES:
            raise ValueError(
                f"Schema dictionary field {name!r} has invalid arrow_type {arrow_type!r}"
            )
        if not isinstance(spec.get("nullable"), bool):
            raise ValueError(f"Schema dictionary field {name!r} must declare boolean 'nullable'")
        if not str(spec.get("missingness") or "").strip():
            raise ValueError(f"Schema dictionary field {name!r} missing 'missingness' description")
        if not str(spec.get("key_scope") or "").strip():
            raise ValueError(f"Schema dictionary field {name!r} missing 'key_scope'")
        aliases = spec.get("read_aliases")
        if not isinstance(aliases, list):
            raise ValueError(f"Schema dictionary field {name!r} must declare list 'read_aliases'")
        distinct_from = set(spec.get("distinct_from") or ())
        for alias in aliases:
            alias_s = str(alias).strip()
            if not alias_s:
                raise ValueError(f"Schema dictionary field {name!r} contains empty read_alias")
            if alias_s == name:
                raise ValueError(f"Schema dictionary field {name!r} lists itself in read_aliases")
            if alias_s in distinct_from:
                raise ValueError(
                    f"Schema dictionary field {name!r} lists {alias_s!r} in both read_aliases "
                    "and distinct_from"
                )
            if alias_s in alias_owners and alias_owners[alias_s] != name:
                raise ValueError(
                    f"Read alias {alias_s!r} claimed by both {alias_owners[alias_s]!r} and {name!r}"
                )
            alias_owners[alias_s] = str(name)


def coerce_nullable_boolean_series(series: pd.Series) -> pd.Series:
    """Coerce a mixed/all-null/empty Series to pandas nullable ``boolean`` dtype (#1203).

    Maps booleans, ``"true"``/``"false"``, and ``0``/``1`` cleanly while turning
    ``None``, ``np.nan``, ``pd.NA``, and blank strings into ``pd.NA`` so Parquet
    always serializes Arrow nullable ``bool`` (never all-null ``string``).
    """
    if len(series) == 0:
        return pd.Series(pd.array([], dtype="boolean"), index=series.index, dtype="boolean")
    if isinstance(series.dtype, pd.BooleanDtype):
        return series
    if series.dtype == bool or series.dtype == np.bool_:
        return series.astype("boolean")
    out_vals: list[bool | None] = []
    for val in series.tolist():
        if val is None or val is pd.NA:
            out_vals.append(None)
            continue
        if isinstance(val, (bool, np.bool_)):
            out_vals.append(bool(val))
            continue
        if isinstance(val, (float, np.floating)):
            if np.isnan(val):
                out_vals.append(None)
            elif val in (0.0, 1.0):
                out_vals.append(bool(int(val)))
            else:
                raise ValueError(f"Cannot coerce numeric value {val!r} to nullable boolean")
            continue
        if isinstance(val, (int, np.integer)):
            if val in (0, 1):
                out_vals.append(bool(int(val)))
            else:
                raise ValueError(f"Cannot coerce integer value {val!r} to nullable boolean")
            continue
        text = str(val).strip().lower()
        if not text or text in {"na", "nan", "none", "<na>", "null"}:
            out_vals.append(None)
        elif text in {"true", "t", "1", "yes"}:
            out_vals.append(True)
        elif text in {"false", "f", "0", "no"}:
            out_vals.append(False)
        else:
            raise ValueError(f"Cannot coerce string value {val!r} to nullable boolean")
    return pd.Series(pd.array(out_vals, dtype="boolean"), index=series.index, dtype="boolean")


def _normalized_non_empty_pair_strings(
    left: pd.Series, right: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return stripped strings and non-empty masks for two aligned columns."""
    l_str = left.astype("string").fillna("").str.strip()
    r_str = right.astype("string").fillna("").str.strip()
    return l_str, r_str, l_str.ne(""), r_str.ne("")


def coalesce_verified_alias_pair(
    frame: pd.DataFrame,
    canonical_col: str,
    alias_col: str,
    *,
    strict: bool = True,
    drop_alias: bool = False,
    numeric: bool = False,
) -> pd.DataFrame:
    """Validate agreement whenever *canonical_col* and *alias_col* are both populated, then coalesce (#1203).

    Raises :class:`ValueError` when ``strict=True`` and any row holds two
    non-empty/non-null disagreeing values. When one side is blank/null and the
    other is populated, fills the blank side bidirectionally (unless
    ``drop_alias=True``, which retains only *canonical_col*).
    """
    out = frame.copy()
    has_canon = canonical_col in out.columns
    has_alias = alias_col in out.columns
    if not has_canon and not has_alias:
        return out
    if not has_canon and has_alias:
        if drop_alias:
            return out.rename(columns={alias_col: canonical_col})
        out[canonical_col] = out[alias_col]
        return out
    if has_canon and not has_alias:
        return out

    if numeric:
        l_num = pd.to_numeric(out[canonical_col], errors="coerce")
        r_num = pd.to_numeric(out[alias_col], errors="coerce")
        both = l_num.notna() & r_num.notna()
        mismatch = both & (l_num != r_num)
        if strict and bool(mismatch.any()):
            bad = out.loc[mismatch, [canonical_col, alias_col]].head(5).to_dict("records")
            raise ValueError(
                f"Conflicting non-null values between {canonical_col!r} and alias "
                f"{alias_col!r} on {int(mismatch.sum())} row(s): {bad}"
            )
        coalesced = l_num.where(l_num.notna(), r_num)
        # Preserve integer dtype when inputs are integral without fractional parts
        if pd.api.types.is_integer_dtype(out[canonical_col].dtype) or pd.api.types.is_integer_dtype(
            out[alias_col].dtype
        ):
            non_na = coalesced.dropna()
            if non_na.empty or bool((non_na == non_na.round()).all()):
                coalesced = coalesced.astype("Int64")
        out[canonical_col] = coalesced
        if drop_alias:
            out = out.drop(columns=[alias_col])
        else:
            out[alias_col] = coalesced
        return out

    l_str, r_str, l_nonempty, r_nonempty = _normalized_non_empty_pair_strings(
        out[canonical_col], out[alias_col]
    )
    mismatch = l_nonempty & r_nonempty & l_str.ne(r_str)
    if strict and bool(mismatch.any()):
        bad = out.loc[mismatch, [canonical_col, alias_col]].head(5).to_dict("records")
        raise ValueError(
            f"Conflicting non-empty values between {canonical_col!r} and alias "
            f"{alias_col!r} on {int(mismatch.sum())} row(s): {bad}"
        )
    coalesced_str = l_str.where(l_nonempty, r_str)
    out[canonical_col] = coalesced_str
    if drop_alias:
        out = out.drop(columns=[alias_col])
    else:
        out[alias_col] = coalesced_str
    return out


def project_native_quantitative_frame(
    frame: pd.DataFrame,
    source_table: str,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Apply the single explicit native -> unified quantitative rename map (#1203).

    Preserves exact dtypes, null positions, and row identity across
    ``processing_assays`` and ``quantitative_ms`` while validating agreement if
    both native and projected column names are already present.
    """
    if source_table not in NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP:
        known = sorted(NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP)
        raise ValueError(f"Unknown source_table {source_table!r}; choose from {known}")
    rename_map = NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP[source_table]
    out = frame.copy(deep=False)
    simple_renames: dict[str, str] = {}
    for native_col, unified_col in rename_map.items():
        if native_col not in out.columns:
            continue
        if unified_col in out.columns:
            out = coalesce_verified_alias_pair(
                out,
                unified_col,
                native_col,
                strict=strict,
                drop_alias=True,
                numeric=(unified_col == "measurement_value"),
            )
        else:
            simple_renames[native_col] = unified_col
    if simple_renames:
        out = out.rename(columns=simple_renames)
    return out


def build_assay_descriptor_lookup(
    frames: Sequence[pd.DataFrame],
    *,
    version: str = "v1",
) -> pd.DataFrame:
    """Build a deduplicated 3-field assay descriptor lookup table (#1203, #1436).

    Keys each unique ``(assay_method, response_measured, assay_ontology_code)``
    triple to a deterministic versioned scalar ``assay_descriptor_id``, leaving
    ``measurement_unit`` explicitly outside the key.
    """
    cols = ["assay_descriptor_id", *ASSAY_DESCRIPTOR_KEY_COLUMNS]
    triples: set[tuple[str, str, str]] = set()
    for frame in frames:
        if frame.empty:
            continue
        methods = (
            frame["assay_method"].astype("string").fillna("").str.strip()
            if "assay_method" in frame.columns
            else pd.Series("", index=frame.index, dtype="string")
        )
        responses = (
            frame["response_measured"].astype("string").fillna("").str.strip()
            if "response_measured" in frame.columns
            else pd.Series("", index=frame.index, dtype="string")
        )
        codes = (
            frame["assay_ontology_code"].astype("string").fillna("").str.strip()
            if "assay_ontology_code" in frame.columns
            else pd.Series("", index=frame.index, dtype="string")
        )
        for m, r, c in zip(methods.tolist(), responses.tolist(), codes.tolist(), strict=False):
            if m or r or c:
                triples.add((m, r, c))
    rows: list[dict[str, str]] = []
    for m, r, c in sorted(triples):
        digest = hashlib.sha256(f"{version}\x1f{m}\x1f{r}\x1f{c}".encode()).hexdigest()[:12]
        rows.append(
            {
                "assay_descriptor_id": f"ad:{version}:{digest}",
                "assay_method": m,
                "response_measured": r,
                "assay_ontology_code": c,
            }
        )
    if not rows:
        return pd.DataFrame({col: pd.Series(dtype="string") for col in cols})
    out = pd.DataFrame(rows, columns=cols)
    for col in cols:
        out[col] = out[col].astype("string")
    return out


def join_assay_descriptor_lookup(
    frame: pd.DataFrame,
    lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join *lookup* onto *frame* using all three descriptor fields (#1203, #1436).

    Preserves exact record count, original method text, response, source
    ontology code, and ``measurement_unit`` (kept outside the key), leaving
    ``assay_descriptor_id`` as ``<NA>`` on unmatched legacy rows.
    """
    out = frame.copy()
    key_cols = list(ASSAY_DESCRIPTOR_KEY_COLUMNS)
    orig_n = len(out)
    if orig_n == 0:
        out["assay_descriptor_id"] = pd.Series(dtype="string")
        return out
    lk = lookup[["assay_descriptor_id", *key_cols]].copy()
    for col in key_cols:
        lk[col] = lk[col].astype("string").fillna("").str.strip()
    if lk.duplicated(subset=key_cols).any():
        raise ValueError("assay descriptor lookup contains duplicate 3-field triples")

    join_keys = pd.DataFrame(
        {
            col: (
                out[col].astype("string").fillna("").str.strip()
                if col in out.columns
                else pd.Series("", index=out.index, dtype="string")
            )
            for col in key_cols
        },
        index=out.index,
    )
    key_to_id = {
        (m, r, c): aid
        for aid, m, r, c in zip(
            lk["assay_descriptor_id"].astype("string").tolist(),
            lk["assay_method"].tolist(),
            lk["response_measured"].tolist(),
            lk["assay_ontology_code"].tolist(),
            strict=False,
        )
    }
    matched_ids = [
        key_to_id.get((m, r, c), pd.NA)
        for m, r, c in zip(
            join_keys["assay_method"].tolist(),
            join_keys["response_measured"].tolist(),
            join_keys["assay_ontology_code"].tolist(),
            strict=False,
        )
    ]
    out["assay_descriptor_id"] = pd.Series(matched_ids, index=out.index, dtype="string")
    if len(out) != orig_n:  # pragma: no cover - defensive invariant
        raise AssertionError("Assay descriptor left join changed row count")
    return out


def compute_derived_response_frequency_pct(
    n_positive: pd.Series,
    n_tested: pd.Series,
) -> pd.Series:
    """Compute percentage ``100 * n_positive / n_tested`` on demand where ``n_tested > 0`` (#1203, #1452).

    Strictly separate from ``reported_response_frequency_pct``: returns ``NaN``
    when denominator is missing, non-positive, or numerator is out of ``[0, n_tested]``.
    """
    pos = pd.to_numeric(n_positive, errors="coerce").astype("float64")
    tested = pd.to_numeric(n_tested, errors="coerce").astype("float64")
    valid = pos.notna() & tested.notna() & (tested > 0.0) & (pos >= 0.0) & (pos <= tested)
    result = pd.Series(np.nan, index=pos.index, dtype="float64")
    result.loc[valid] = (100.0 * pos.loc[valid]) / tested.loc[valid]
    return result


def assert_no_structural_conditions_in_assay_projection(
    frame: pd.DataFrame,
    *,
    table_name: str = "assay_projection",
) -> None:
    """Reject accidental leakage of PDB crystallization temp/pH into binding/stability projections (#1203)."""
    leaked = sorted(set(STRUCTURAL_CRYSTAL_CONDITION_COLUMNS) & set(frame.columns))
    if leaked:
        raise ValueError(
            f"{table_name} must not copy structural crystallization condition column(s) "
            f"{leaked}; keep PDB growth/diffraction temperature and growth pH separate from "
            "binding/stability assay conditions"
        )


def read_parquet_with_aliases(
    path: str | Path,
    columns: Sequence[str] | None = None,
    *,
    table_name: str | None = None,
    validate_alias_agreement: bool = True,
) -> pd.DataFrame:
    """Read a Parquet table while transparently resolving documented #1203 read aliases.

    Consumers may request either canonical column names (e.g. ``raw_measurement_unit``,
    ``expression_match_tier``, ``processing_species``, ``reported_response_frequency_pct``)
    or legacy read aliases (e.g. ``raw_measurement_units``, ``expression_tier``,
    ``organism_name``, ``response_frequency_pct``). When both an alias and its
    canonical column exist in the underlying file and ``validate_alias_agreement=True``,
    disagreeing non-empty values raise :class:`ValueError`.
    """
    import pyarrow.parquet as pq

    target = Path(path)
    available = pq.read_schema(target).names
    available_set = set(available)

    # Build table-aware canonical <-> alias pairs from the versioned dictionary.
    dictionary = load_parquet_schema_dictionary()
    alias_to_canon: dict[str, str] = {}
    canon_to_aliases: dict[str, list[str]] = {}
    for canon_name, spec in dictionary["fields"].items():
        if canon_name == "processing_species" and table_name not in (None, "processing_assays"):
            continue
        aliases = [str(a) for a in spec.get("read_aliases") or ()]
        canon_to_aliases[str(canon_name)] = aliases
        for alias in aliases:
            alias_to_canon[alias] = str(canon_name)

    if columns is None:
        df = pd.read_parquet(target)
        if validate_alias_agreement:
            for canon_name, aliases in canon_to_aliases.items():
                if canon_name not in df.columns:
                    continue
                for alias in aliases:
                    if alias in df.columns:
                        numeric = dictionary["fields"][canon_name]["arrow_type"] in {
                            "float64",
                            "int64",
                            "int32",
                        }
                        df = coalesce_verified_alias_pair(
                            df, canon_name, alias, strict=True, drop_alias=False, numeric=numeric
                        )
        return df

    requested = list(columns)
    read_cols: list[str] = []
    seen_read: set[str] = set()
    col_sources: dict[str, tuple[str | None, str | None]] = {}

    def _add_read(c: str) -> None:
        if c not in seen_read:
            seen_read.add(c)
            read_cols.append(c)

    for req in requested:
        if req in available_set:
            _add_read(req)
            # Also check if a paired canonical/alias exists when validating agreement
            partner: str | None = None
            if validate_alias_agreement:
                if req in alias_to_canon and alias_to_canon[req] in available_set:
                    partner = alias_to_canon[req]
                elif req in canon_to_aliases:
                    for al in canon_to_aliases[req]:
                        if al in available_set:
                            partner = al
                            break
                if partner is not None:
                    _add_read(partner)
            col_sources[req] = (req, partner)
        elif req in alias_to_canon and alias_to_canon[req] in available_set:
            canon = alias_to_canon[req]
            _add_read(canon)
            col_sources[req] = (canon, None)
        elif req in canon_to_aliases:
            found_alias = next((al for al in canon_to_aliases[req] if al in available_set), None)
            if found_alias is None:
                raise KeyError(
                    f"Column {req!r} (and aliases {canon_to_aliases[req]}) not found in {target}"
                )
            _add_read(found_alias)
            col_sources[req] = (found_alias, None)
        else:
            raise KeyError(f"Column {req!r} not found in {target}")

    raw_df = pd.read_parquet(target, columns=read_cols)
    if validate_alias_agreement:
        checked_pairs: set[tuple[str, str]] = set()
        for _req, (src_col, partner_col) in col_sources.items():
            if src_col is None or partner_col is None:
                continue
            canon_name = alias_to_canon.get(src_col, src_col)
            alias_name = partner_col if canon_name == src_col else src_col
            pair_key = (canon_name, alias_name)
            if pair_key in checked_pairs:
                continue
            checked_pairs.add(pair_key)
            numeric = dictionary["fields"].get(canon_name, {}).get("arrow_type") in {
                "float64",
                "int64",
                "int32",
            }
            raw_df = coalesce_verified_alias_pair(
                raw_df, canon_name, alias_name, strict=True, drop_alias=False, numeric=numeric
            )

    out_cols: dict[str, pd.Series] = {}
    for req in requested:
        src_col = col_sources[req][0]
        assert src_col is not None
        out_cols[req] = raw_df[src_col]
    return pd.DataFrame(out_cols, index=raw_df.index)


def normalize_assay_frame(
    frame: pd.DataFrame,
    assay_type: str | None = None,
    *,
    keep_aliases: bool = False,
    validate_alias_agreement: bool = False,
) -> pd.DataFrame:
    """Return a copy of *frame* with variant column synonyms mapped to canonical names.

    Parameters
    ----------
    frame
        Any Hitlist export, training-selection, contrast, or evidence-store DataFrame.
    assay_type
        Optional key from :data:`ASSAY_SCHEMA_CONVENTIONS`. When given, validates
        the assay family name and orders matching canonical columns first.
    keep_aliases
        When ``False`` (default), renames synonym columns to their canonical name
        when the canonical column is absent (never overwriting an existing
        canonical column). When ``True``, adds the canonical column alongside the
        original alias column.
    validate_alias_agreement
        When ``True``, validates that any row where both a synonym column and its
        canonical column are populated agrees before keeping/renaming (#1203).
    """
    if assay_type is not None:
        canonical_order = canonical_assay_columns(assay_type)
    else:
        canonical_order = ()

    out = frame.copy()
    existing = set(out.columns)
    renames: dict[str, str] = {}
    additions: dict[str, pd.Series] = {}
    numeric_targets = {
        "measurement_value",
        "expression_match_tier",
        "reported_response_frequency_pct",
    }

    for col in list(out.columns):
        target = COLUMN_SYNONYM_MAP.get(col)
        if target is None or target == col:
            continue
        if target in existing:
            if validate_alias_agreement:
                out = coalesce_verified_alias_pair(
                    out,
                    target,
                    col,
                    strict=True,
                    drop_alias=False,
                    numeric=(target in numeric_targets),
                )
            continue
        if target in renames.values() or target in additions:
            continue
        if keep_aliases:
            additions[target] = out[col]
        else:
            renames[col] = target

    if renames:
        out = out.rename(columns=renames)
    for target, series in additions.items():
        out[target] = series

    if canonical_order:
        present_canonical = [c for c in canonical_order if c in out.columns]
        rest = [c for c in out.columns if c not in set(present_canonical)]
        out = out[present_canonical + rest]
    return out
