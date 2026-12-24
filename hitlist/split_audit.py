"""Auditable partition overlap, with explicit limits on claims of independence."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .lineage import (
    _CELLULAR_APPLICABLE_PREPARATIONS,
    ASSAY_PREPARATIONS,
    AXES,
    CELLULAR_DEPENDENCY_AXES,
    LINEAGE_COLUMNS,
    STATUSES,
    attach_lineage,
    attach_lineage_applicability,
    canonical_identities,
    lineage_registry_sha256,
    load_lineage,
)

SCHEMA_VERSION = 1
_REUSE_AUDIT_AXES = (
    "observation",
    "experimental_origin",
    "specimen",
    "donor",
    "acquisition",
    "study",
)
POLICIES = {
    "report_only": (),
    "peptide_disjoint": ("peptide",),
    "il_key_disjoint": ("il_key",),
    "pmhc_disjoint": ("pmhc",),
    "independent_experiments": ("observation", "experimental_origin"),
    "specimen_disjoint": ("specimen",),
    "donor_disjoint": ("donor",),
    "whole_study": ("study",),
}


def _strings(frame, column):
    return frame.get(column, pd.Series("", index=frame.index)).astype("string").fillna("")


def _identity_values(value):
    if isinstance(value, str):
        value = json.loads(value or "[]")
    if not isinstance(value, (list, tuple)) or any(not isinstance(i, str) for i in value):
        raise ValueError("Biological identity columns must contain JSON arrays of identifiers")
    return value


def _partition_axes(frame, registry):
    canonical = canonical_identities(registry)
    entity_kinds = {e["identity_id"]: e["kind"] for e in registry["entities"]}
    evidence = _strings(frame, "evidence_row_id")
    # Count mapping alternatives once per observation. Missing IDs remain
    # separate rows rather than collapsing all unknown observations together.
    keys = evidence.where(
        evidence.ne(""),
        pd.Series([f"unresolved-row:{i}" for i in range(len(frame))], index=frame.index),
    )
    n_observations = keys.nunique()
    if "assay_preparation" in frame.columns:
        prep_series = _strings(frame, "assay_preparation").replace("", "unknown")
        invalid_preps = set(prep_series.unique()) - set(ASSAY_PREPARATIONS)
        if invalid_preps:
            raise ValueError(f"Unknown assay_preparation values: {sorted(invalid_preps)}")
    elif {"assay_method", "evidence_kind", "is_ms_observation", "generated_id"} & set(
        frame.columns
    ):
        prep_cols = [
            c
            for c in (
                "assay_method",
                "evidence_kind",
                "is_ms_observation",
                "generated_id",
                "parent_assay_contexts",
            )
            if c in frame.columns
        ]
        prep_series = (
            attach_lineage_applicability(frame[prep_cols], copy=True)["assay_preparation"]
            .astype("string")
            .fillna("unknown")
        )
    else:
        prep_series = pd.Series("unknown", index=frame.index, dtype="string")

    if n_observations:
        prep_by_key = (
            pd.DataFrame({"key": keys, "prep": prep_series})
            .groupby("key", sort=False)["prep"]
            .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "unknown")
        )
    else:
        prep_by_key = pd.Series(dtype="string")

    by_assay_preparation = {
        prep: int((prep_by_key == prep).sum())
        for prep in ASSAY_PREPARATIONS
        if int((prep_by_key == prep).sum()) > 0
    }
    data = {}

    def collect(axis, values, resolved, *, status_series=None):
        members = {}
        for key, row_values in zip(keys, values):
            for value in row_values:
                members.setdefault(value, set()).add(key)
        # All mapping alternatives of one observation must agree on resolution.
        known = pd.DataFrame({"key": keys, "resolved": resolved}).groupby("key")["resolved"].all()
        n_resolved_obs = int(known.sum())
        n_unresolved_obs = int((~known).sum())
        entry = {
            "members": members,
            "n_resolved_observations": n_resolved_obs,
            "n_unresolved_observations": n_unresolved_obs,
            "coverage_fraction": (
                float(n_resolved_obs / n_observations) if n_observations else 0.0
            ),
            "available": bool(n_observations == 0 or axis in available),
        }
        if axis in AXES:
            resolved_mask = known.to_numpy(dtype=bool)
            n_app_resolved = int(resolved_mask.sum())
            if status_series is not None and n_observations:
                obs_status = (
                    pd.DataFrame({"key": keys, "status": status_series})
                    .groupby("key", sort=False)["status"]
                    .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "ambiguous")
                )
                # Preserve exact status breakdown while honoring resolved_mask
                # (e.g., contributor uncertainty prevents claiming resolved).
                aligned_status = obs_status.reindex(known.index).fillna("unknown")
                aligned_status = aligned_status.where(
                    known | aligned_status.isin({"unknown", "pooled", "ambiguous"}),
                    "unknown",
                )
                status_counts = {
                    status: int((aligned_status == status).sum()) for status in sorted(STATUSES)
                }
            else:
                status_counts = {
                    "ambiguous": 0,
                    "pooled": 0,
                    "resolved": n_resolved_obs,
                    "unknown": n_unresolved_obs,
                }
            if axis not in CELLULAR_DEPENDENCY_AXES:
                n_app_unresolved = int((~resolved_mask).sum())
                n_not_app = 0
                n_app_unknown = 0
            else:
                unresolved_mask = ~resolved_mask
                aligned_preps = (
                    prep_by_key.reindex(known.index).fillna("unknown").to_numpy(dtype=object)
                )
                n_not_app = int((unresolved_mask & (aligned_preps == "purified_mhc")).sum())
                n_app_unresolved = int(
                    (
                        unresolved_mask
                        & np.isin(aligned_preps, list(_CELLULAR_APPLICABLE_PREPARATIONS))
                    ).sum()
                )
                n_app_unknown = int(n_observations - n_app_resolved - n_not_app - n_app_unresolved)
            entry.update(
                {
                    "n_unknown_observations": status_counts["unknown"],
                    "n_pooled_observations": status_counts["pooled"],
                    "n_ambiguous_observations": status_counts["ambiguous"],
                    "n_applicable_observations": n_app_resolved + n_app_unresolved,
                    "n_applicable_resolved_observations": n_app_resolved,
                    "n_applicable_unresolved_observations": n_app_unresolved,
                    "n_not_applicable_observations": n_not_app,
                    "n_applicability_unknown_observations": n_app_unknown,
                }
            )
        data[axis] = entry

    available = set()
    peptide = _strings(frame, "peptide")
    if "peptide" in frame:
        available.add("peptide")
        available.add("il_key")
    collect("peptide", [(p,) if p else () for p in peptide], peptide.ne(""))
    il_keys = peptide.str.replace("I", "L", regex=False)
    collect("il_key", [(k,) if k else () for k in il_keys], peptide.ne(""))
    restriction = _strings(frame, "mhc_restriction")
    if {"peptide", "mhc_restriction"} <= set(frame.columns):
        available.add("pmhc")
    # This is exact normalized restriction equality, not inferred equivalence
    # between an unresolved allele set and its individual possible presenters.
    from .curation import classify_allele_resolution

    exact = {
        value: classify_allele_resolution(value) == "four_digit" for value in restriction.unique()
    }
    complete = peptide.ne("") & restriction.map(exact).astype(bool)
    if "has_peptide_level_allele" in frame:
        complete &= frame["has_peptide_level_allele"].fillna(False).astype(bool)
    collect(
        "pmhc",
        [((p, a),) if ok else () for p, a, ok in zip(peptide, restriction, complete)],
        complete,
    )
    # Export-relative row counters are not reusable evidence identities.
    stable = evidence.ne("") & ~evidence.str.match(
        r"^(ms|binding):(?:attributed:v1:)?row:\d+(?:$|\|)"
    )
    if "assay_iri" in frame:
        stable &= _strings(frame, "assay_iri").ne("")
    if "evidence_row_id" in frame:
        available.add("observation")
    canonical_evidence = evidence.str.replace(
        r"(?<=:)https?://(?:www\.iedb\.org|iedb\.org|cedar\.iedb\.org)(?=/assay/)", "", regex=True
    )
    collect(
        "observation", [(v,) if ok else () for v, ok in zip(canonical_evidence, stable)], stable
    )
    pmids = pd.to_numeric(_strings(frame, "pmid"), errors="coerce").astype("Int64")
    if "pmid" in frame:
        available.add("study")
    if "contributor_pmids" in frame:
        papers = [_identity_values(value) for value in _strings(frame, "contributor_pmids")]
        values = [set(ids) | ({str(p)} if pd.notna(p) else set()) for ids, p in zip(papers, pmids)]
        resolved = _strings(frame, "contributor_study_status").eq("resolved") & pmids.notna()
        collect("study", values, resolved)
    else:
        collect("study", [(str(p),) if pd.notna(p) else () for p in pmids], pmids.notna())
    for axis in AXES:
        column, status = f"{axis}_ids", f"{axis}_status"
        if {column, status} <= set(frame.columns):
            available.add(axis)
        values = [_identity_values(value) for value in _strings(frame, column)]
        raw_statuses = _strings(frame, status).replace("", "unknown")
        known = []
        normalized = []
        effective_statuses = []
        for ids, resolution in zip(values, raw_statuses):
            if any(i not in canonical or entity_kinds[i] != axis for i in ids):
                raise ValueError(f"Unreviewed or wrong-kind {axis} identity")
            normalized.append(tuple(canonical[i] for i in ids))
            is_resolved = resolution == "resolved" and bool(ids)
            known.append(is_resolved)
            if resolution in STATUSES:
                effective_statuses.append(
                    resolution if (resolution != "resolved" or ids) else "unknown"
                )
            else:
                effective_statuses.append("unknown")
        status_series = pd.Series(effective_statuses, index=frame.index, dtype="string")
        if "contributor_resolution" in frame:
            captured_mask = frame.contributor_resolution.eq("captured")
            known = pd.Series(known, index=frame.index) & captured_mask
            status_series = status_series.where(
                captured_mask | status_series.isin({"unknown", "pooled", "ambiguous"}),
                "unknown",
            )
        collect(axis, normalized, known, status_series=status_series)
    return data, {
        "n_rows": len(frame),
        "n_observations": int(n_observations),
        "n_mapping_alternative_rows": int(len(frame) - n_observations),
        "n_missing_observation_ids": int(evidence.eq("").sum()),
        "by_assay_preparation": by_assay_preparation,
    }


def audit_splits(
    partitions: dict[str, pd.DataFrame], *, policy="report_only", registry=None
) -> dict:
    """Compare named partitions without constructing or changing their splits.

    A no-overlap result with unresolved required identities is inconclusive.
    ``whole_study`` is an explicitly conservative PMID grouping policy. pMHC
    overlap is exact equality of the normalized exported restriction, with
    unresolved presenters reported separately. Protein mapping alternatives
    share their observation ID and therefore cannot evade observation overlap.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown split policy: {policy}")
    if len(partitions) < 2 or any(not isinstance(name, str) or not name for name in partitions):
        raise ValueError("Provide at least two named partitions")
    registry = load_lineage() if registry is None else registry
    axes, counts = {}, {}
    for name, frame in partitions.items():
        axes[name], counts[name] = _partition_axes(frame.reset_index(drop=True), registry)
        counts[name]["coverage"] = {
            axis: {k: v for k, v in value.items() if k != "members"}
            for axis, value in axes[name].items()
        }
    pairs: list[dict[str, Any]] = []
    for left, right in itertools.combinations(sorted(partitions), 2):
        overlaps = {}
        for axis in axes[left]:
            a, b = axes[left][axis], axes[right][axis]
            common = sorted(a["members"].keys() & b["members"].keys())
            overlap_entry = {
                "n_shared_values": len(common),
                "shared_values": common,
                "n_left_observations": len(set().union(*(a["members"][v] for v in common))),
                "n_right_observations": len(set().union(*(b["members"][v] for v in common))),
                "coverage_complete": not (
                    a["n_unresolved_observations"] or b["n_unresolved_observations"]
                )
                and a["available"]
                and b["available"],
            }
            if axis in AXES:
                if not (a["available"] and b["available"]):
                    app_status = "unavailable"
                elif common:
                    app_status = "overlap_detected"
                elif (
                    a["n_applicability_unknown_observations"]
                    or b["n_applicability_unknown_observations"]
                ):
                    app_status = "applicability_unknown"
                elif (
                    a["n_applicable_unresolved_observations"]
                    or b["n_applicable_unresolved_observations"]
                ):
                    app_status = "applicable_unresolved"
                elif (a["n_applicable_observations"] + b["n_applicable_observations"]) == 0:
                    app_status = "all_not_applicable"
                else:
                    app_status = "disjoint_where_applicable"
                overlap_entry["applicability_status"] = app_status
            overlaps[axis] = overlap_entry
        required = POLICIES[policy]
        if any(overlaps[axis]["n_shared_values"] for axis in required):
            verdict = "fail"
        elif any(not overlaps[axis]["coverage_complete"] for axis in required):
            verdict = "inconclusive"
        else:
            verdict = "reported" if policy == "report_only" else "pass"
        pairs.append({"left": left, "right": right, "verdict": verdict, "overlaps": overlaps})
    verdicts = {p["verdict"] for p in pairs}
    verdict = next(v for v in ("fail", "inconclusive", "pass", "reported") if v in verdicts)
    entity_counts_by_kind = {
        axis: sum(1 for entity in registry.get("entities", []) if entity.get("kind") == axis)
        for axis in AXES
    }
    cross_partition_reuse = []
    for pair in pairs:
        for axis in _REUSE_AUDIT_AXES:
            overlap = pair["overlaps"].get(axis)
            if overlap and overlap["n_shared_values"] > 0:
                cross_partition_reuse.append(
                    {
                        "left": pair["left"],
                        "right": pair["right"],
                        "axis": axis,
                        "n_shared_values": overlap["n_shared_values"],
                        "shared_values": overlap["shared_values"],
                        "n_left_observations": overlap["n_left_observations"],
                        "n_right_observations": overlap["n_right_observations"],
                    }
                )
    return {
        "schema_version": SCHEMA_VERSION,
        "policy": policy,
        "verdict": verdict,
        "lineage_registry_sha256": lineage_registry_sha256(registry),
        "lineage_registry_summary": {
            "n_entities": len(registry.get("entities", [])),
            "n_aliases": len(registry.get("aliases", [])),
            "n_contexts": len(registry.get("contexts", [])),
            "entity_counts_by_kind": entity_counts_by_kind,
        },
        "partitions": counts,
        "pairs": pairs,
        "cross_partition_reuse": cross_partition_reuse,
        "scope": "Supplied partitions only; no claim about historical training weights.",
    }


def _safe_table_slug(name: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", str(name).strip()).strip("_").lower()
    return slug or "ref"


def _normalize_reference_peptides(
    reference_peptides_by_table: Mapping[str, Iterable[str]],
) -> dict[str, frozenset[str]]:
    if not isinstance(reference_peptides_by_table, Mapping):
        raise TypeError("reference_peptides_by_table must be a mapping of table_name -> peptides")
    normalized: dict[str, frozenset[str]] = {}
    for table_name, peps in reference_peptides_by_table.items():
        if isinstance(peps, (str, bytes)):
            raise TypeError(
                f"Reference peptides for {table_name!r} must be an iterable of peptide strings, not str"
            )
        normalized[str(table_name)] = frozenset(
            str(p).strip().upper() for p in peps if p is not None and str(p).strip()
        )
    return normalized


def filter_peptide_disjoint(
    df: pd.DataFrame,
    reference_peptides_by_table: Mapping[str, Iterable[str]],
    *,
    peptide_col: str = "peptide",
) -> pd.DataFrame:
    """Return rows of ``df`` whose peptide does not appear in any reference table (#993)."""
    if peptide_col not in df.columns:
        raise KeyError(f"Column {peptide_col!r} not found in DataFrame")
    if df.empty:
        return df.copy()
    ref_sets = _normalize_reference_peptides(reference_peptides_by_table)
    union_ref: set[str] = set().union(*ref_sets.values()) if ref_sets else set()
    if not union_ref:
        return df.copy()
    peps = df[peptide_col].astype("string").fillna("").str.strip().str.upper()
    return df[~peps.isin(union_ref)].copy()


def audit_overlap(
    df: pd.DataFrame,
    reference_peptides_by_table: Mapping[str, Iterable[str]],
    *,
    group_by: str | Sequence[str] | None = None,
    peptide_col: str = "peptide",
) -> pd.DataFrame:
    """Audit peptide overlap between ``df`` and external reference training tables (#993).

    Computes overall (``group_by=None``) or per-cohort (``group_by="sample_id"``
    or a list of grouping columns) peptide counts and overlap fractions against
    each table in ``reference_peptides_by_table`` as well as their union.
    """
    if peptide_col not in df.columns:
        raise KeyError(f"Column {peptide_col!r} not found in DataFrame")
    ref_sets = _normalize_reference_peptides(reference_peptides_by_table)
    union_ref: frozenset[str] = frozenset().union(*ref_sets.values()) if ref_sets else frozenset()

    if group_by is None:
        group_cols: list[str] = []
    elif isinstance(group_by, str):
        group_cols = [group_by]
    else:
        group_cols = [str(c) for c in group_by]

    for col in group_cols:
        if col not in df.columns:
            raise KeyError(f"group_by column {col!r} not found in DataFrame")

    slugs = {name: _safe_table_slug(name) for name in ref_sets}
    if len(set(slugs.values())) != len(slugs):
        # Disambiguate rare colliding table names deterministically.
        slugs = {name: f"{_safe_table_slug(name)}_{i}" for i, name in enumerate(ref_sets)}

    per_ref_cols: list[str] = []
    for name in ref_sets:
        s = slugs[name]
        per_ref_cols.extend([f"n_overlap_{s}_peptides", f"overlap_{s}_fraction"])

    out_cols = [
        *group_cols,
        "n_rows",
        "n_unique_peptides",
        "n_overlapping_peptides",
        "n_disjoint_peptides",
        "overlap_fraction",
        *per_ref_cols,
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    peps = df[peptide_col].astype("string").fillna("").str.strip().str.upper()

    def _summarize_group(group_keys: dict[str, object], group_peps: pd.Series) -> dict[str, object]:
        n_rows = len(group_peps)
        uniq = {p for p in group_peps.unique() if p}
        n_uniq = len(uniq)
        n_overlap = len(uniq & union_ref)
        row: dict[str, object] = {
            **group_keys,
            "n_rows": n_rows,
            "n_unique_peptides": n_uniq,
            "n_overlapping_peptides": n_overlap,
            "n_disjoint_peptides": n_uniq - n_overlap,
            "overlap_fraction": float(n_overlap / n_uniq) if n_uniq else 0.0,
        }
        for name, ref_set in ref_sets.items():
            s = slugs[name]
            n_ref = len(uniq & ref_set)
            row[f"n_overlap_{s}_peptides"] = n_ref
            row[f"overlap_{s}_fraction"] = float(n_ref / n_uniq) if n_uniq else 0.0
        return row

    rows: list[dict[str, object]] = []
    if not group_cols:
        rows.append(_summarize_group({}, peps))
    else:
        work = df[group_cols].copy()
        work["_audit_pep"] = peps
        group_key = group_cols[0] if len(group_cols) == 1 else group_cols
        for key_vals, grp in work.groupby(group_key, dropna=False, sort=True, observed=True):
            key_tuple = (
                (key_vals,)
                if len(group_cols) == 1
                else (key_vals if isinstance(key_vals, tuple) else (key_vals,))
            )
            key_dict = dict(zip(group_cols, key_tuple))
            rows.append(_summarize_group(key_dict, grp["_audit_pep"]))

    result = pd.DataFrame(rows, columns=out_cols)
    for col in (
        "n_rows",
        "n_unique_peptides",
        "n_overlapping_peptides",
        "n_disjoint_peptides",
        *(c for c in per_ref_cols if c.startswith("n_")),
    ):
        result[col] = result[col].astype("int64")
    for col in ("overlap_fraction", *(c for c in per_ref_cols if c.endswith("_fraction"))):
        result[col] = result[col].astype("float64")
    return result.sort_values(
        ["overlap_fraction", "n_overlapping_peptides"], ascending=[False, False], kind="mergesort"
    ).reset_index(drop=True)


# ── Lineage-grouped splitting & export diffing (#678, #680) ──────────────

_SOURCE_ACQUISITION_COLUMNS: frozenset[str] = frozenset(
    {
        "peptide",
        "mhc_restriction",
        "assay_method",
        "assay_type",
        "assay_iri",
        "reference_iri",
        "measurement_value",
        "measurement_inequality",
        "measurement_units",
        "qualitative_measurement",
        "quantitative_value",
        "quantitative_inequality",
        "quantitative_units",
        "ic50_nm",
        "evidence_kind",
        "evidence_source_id",
        "provenance_id",
        "source_dataset",
        "pmid",
    }
)

_MEASUREMENT_INVARIANT_COLUMNS: frozenset[str] = frozenset(
    {
        "peptide",
        "measurement_value",
        "measurement_inequality",
        "measurement_units",
        "qualitative_measurement",
        "quantitative_value",
        "quantitative_inequality",
        "quantitative_units",
        "ic50_nm",
    }
)

_ANNOTATION_CURATION_COLUMNS: frozenset[str] = frozenset(
    {
        "source_tissue",
        "tissue_category",
        "disease_state",
        "disease_category",
        "condition_id",
        "sample_attribution",
        "attributed_sample_label",
        "mhc_class",
        "mhc_species",
        "has_peptide_level_allele",
        "lineage_context_id",
        "lineage_status",
        "experimental_origin_ids",
        "experimental_origin_status",
        "specimen_ids",
        "specimen_status",
        "donor_ids",
        "donor_status",
        "acquisition_ids",
        "acquisition_status",
        "assay_preparation",
        "assay_preparation_basis",
        "experimental_origin_applicability",
        "specimen_applicability",
        "donor_applicability",
        "acquisition_applicability",
        "cell_lineage",
        "contributor_resolution",
        "contributor_pmids",
        "contributor_study_status",
        "protein_id",
        "gene_name",
    }
)


def _normalize_cell(value: Any) -> tuple[bool, str]:
    """Return ``(is_missing, canonical_text)`` for deterministic field-diff equality."""
    if value is None:
        return True, ""
    if isinstance(value, float) and pd.isna(value):
        return True, ""
    try:
        if pd.isna(value):
            return True, ""
    except (TypeError, ValueError):
        pass
    return False, str(value)


def _parse_json_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v)]
    text = str(value).strip()
    if not text or text == "nan":
        return []
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array of identity strings, got {type(parsed).__name__}")
    return [str(v) for v in parsed if str(v)]


def audit_training_release_diff(
    previous_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    id_column: str = "evidence_row_id",
    source_columns: set[str] | tuple[str, ...] | None = None,
    annotation_columns: set[str] | tuple[str, ...] | None = None,
    measurement_invariant_columns: set[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Audit row and field diffs between a historical frozen export and a refreshed candidate (#678).

    Distinguishes upstream source-acquisition updates from annotation-only
    curation changes while checking whether original observation IDs and
    measured quantitative/endpoint/censoring fields remain invariant.
    """
    if id_column not in previous_df.columns:
        raise ValueError(f"previous_df missing required id_column {id_column!r}")
    if id_column not in current_df.columns:
        raise ValueError(f"current_df missing required id_column {id_column!r}")

    prev_ids = previous_df[id_column].astype("string").fillna("")
    curr_ids = current_df[id_column].astype("string").fillna("")
    if prev_ids.eq("").any() or curr_ids.eq("").any():
        raise ValueError(f"Empty {id_column!r} values are not permitted in release diff audits")
    if prev_ids.duplicated().any():
        raise ValueError(f"Duplicate {id_column!r} values in previous_df")
    if curr_ids.duplicated().any():
        raise ValueError(f"Duplicate {id_column!r} values in current_df")

    source_set = _SOURCE_ACQUISITION_COLUMNS if source_columns is None else set(source_columns)
    annotation_set = (
        _ANNOTATION_CURATION_COLUMNS if annotation_columns is None else set(annotation_columns)
    )
    invariant_set = (
        _MEASUREMENT_INVARIANT_COLUMNS
        if measurement_invariant_columns is None
        else set(measurement_invariant_columns)
    )

    prev_indexed = previous_df.assign(_diff_id=prev_ids).set_index("_diff_id")
    curr_indexed = current_df.assign(_diff_id=curr_ids).set_index("_diff_id")

    prev_id_set = set(prev_indexed.index)
    curr_id_set = set(curr_indexed.index)
    retained_ids = sorted(prev_id_set & curr_id_set)
    added_ids = sorted(curr_id_set - prev_id_set)
    removed_ids = sorted(prev_id_set - curr_id_set)

    shared_columns = sorted((set(previous_df.columns) & set(current_df.columns)) - {id_column})
    added_columns = sorted(set(current_df.columns) - set(previous_df.columns))
    removed_columns = sorted(set(previous_df.columns) - set(current_df.columns))

    def _col_category(col: str) -> str:
        if col in source_set:
            return "source_acquisition"
        if col in annotation_set:
            return "annotation_curation"
        return "unclassified"

    prev_retained = prev_indexed.loc[retained_ids] if retained_ids else prev_indexed.iloc[0:0]
    curr_retained = curr_indexed.loc[retained_ids] if retained_ids else curr_indexed.iloc[0:0]

    changed_fields: dict[str, dict[str, Any]] = {}
    row_source_changed = pd.Series(False, index=retained_ids, dtype=bool)
    row_annotation_changed = pd.Series(False, index=retained_ids, dtype=bool)
    row_unclassified_changed = pd.Series(False, index=retained_ids, dtype=bool)
    invariant_violations: dict[str, int] = {}

    for col in shared_columns:
        left_vals = [_normalize_cell(v) for v in prev_retained[col].tolist()]
        right_vals = [_normalize_cell(v) for v in curr_retained[col].tolist()]
        diff_mask = [a != b for a, b in zip(left_vals, right_vals)]
        n_changed = int(sum(diff_mask))
        if n_changed > 0:
            category = _col_category(col)
            changed_fields[col] = {
                "category": category,
                "n_changed_rows": n_changed,
            }
            mask_series = pd.Series(diff_mask, index=retained_ids, dtype=bool)
            if category == "source_acquisition":
                row_source_changed |= mask_series
            elif category == "annotation_curation":
                row_annotation_changed |= mask_series
            else:
                row_unclassified_changed |= mask_series
            if col in invariant_set:
                invariant_violations[col] = n_changed

    n_source_only = int(
        (row_source_changed & ~row_annotation_changed & ~row_unclassified_changed).sum()
    )
    n_annotation_only = int(
        (row_annotation_changed & ~row_source_changed & ~row_unclassified_changed).sum()
    )
    n_mixed = int((row_source_changed & row_annotation_changed).sum())
    n_unclassified_only = int(
        (row_unclassified_changed & ~row_source_changed & ~row_annotation_changed).sum()
    )
    any_changed = row_source_changed | row_annotation_changed | row_unclassified_changed
    n_changed_rows = int(any_changed.sum())
    n_unchanged_rows = int(len(retained_ids) - n_changed_rows)

    has_source_changes = bool(added_ids or removed_ids or row_source_changed.any())
    has_annotation_changes = bool(
        row_annotation_changed.any()
        or any(_col_category(col) == "annotation_curation" for col in added_columns)
    )
    if (
        not has_source_changes
        and not has_annotation_changes
        and not row_unclassified_changed.any()
        and not added_columns
        and not removed_columns
    ):
        change_classification = "identical"
    elif has_source_changes and has_annotation_changes:
        change_classification = "mixed_source_and_annotation_refresh"
    elif has_source_changes:
        change_classification = "source_acquisition_refresh"
    elif has_annotation_changes:
        change_classification = "annotation_only_refresh"
    else:
        change_classification = "unclassified_field_refresh"

    return {
        "schema_version": SCHEMA_VERSION,
        "id_column": id_column,
        "n_previous_rows": len(previous_df),
        "n_current_rows": len(current_df),
        "n_retained_ids": len(retained_ids),
        "n_added_ids": len(added_ids),
        "n_removed_ids": len(removed_ids),
        "original_ids_preserved": len(removed_ids) == 0,
        "n_unchanged_rows": n_unchanged_rows,
        "n_changed_rows": n_changed_rows,
        "n_source_acquisition_updated_rows": n_source_only,
        "n_annotation_only_changed_rows": n_annotation_only,
        "n_mixed_changed_rows": n_mixed,
        "n_unclassified_changed_rows": n_unclassified_only,
        "added_columns": added_columns,
        "removed_columns": removed_columns,
        "changed_fields": changed_fields,
        "measurement_invariants_preserved": len(invariant_violations) == 0,
        "measurement_invariant_violations": invariant_violations,
        "change_classification": change_classification,
    }


def assign_lineage_grouped_splits(
    frame: pd.DataFrame,
    *,
    fractions: dict[str, float] | None = None,
    group_axes: tuple[str, ...] = ("experimental_origin", "specimen", "donor"),
    include_contributor_studies: bool = True,
    policy: str = "independent_experiments",
    registry: dict[str, Any] | None = None,
    seed: str = "hitlist-lineage-holdout-v1",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign holdout splits keeping original datasets, reanalyses, and shared donors together (#680).

    Observations sharing any reviewed canonical identity on ``group_axes`` (such
    as Abelin/Sarkizova ``origin:MSV000080527:*``, Bassani-Sternberg/Liepe
    ``origin:pmid:25576301:fibroblast_immunopeptidome``, or dual-IP donor/specimen
    entities) are placed into the same connected component and assigned to the
    same partition.

    Observations whose biological lineage is ``unknown``, ``pooled``, or
    ``ambiguous`` are never given synthetic biological identities; their native
    statuses remain intact so the attached :func:`audit_splits` verdict stays
    ``inconclusive`` whenever required biological identities cannot be recovered.
    """
    if fractions is None:
        fractions = {"train": 0.8, "val": 0.1, "test": 0.1}
    if not fractions:
        raise ValueError("Provide at least one target partition in fractions")
    if any(not isinstance(k, str) or not k for k in fractions):
        raise ValueError("Partition names must be non-empty strings")
    parsed_fractions: dict[str, float] = {}
    for k, v in fractions.items():
        if isinstance(v, bool):
            raise ValueError("All partition fractions must be finite non-negative numbers")
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError("All partition fractions must be finite non-negative numbers") from exc
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError("All partition fractions must be finite non-negative numbers")
        parsed_fractions[k] = fv
    active_part_names = [name for name, fv in parsed_fractions.items() if fv > 0.0]
    if not active_part_names:
        raise ValueError("At least one partition fraction must be positive")
    fractions = parsed_fractions
    invalid_axes = set(group_axes) - set(AXES)
    if invalid_axes:
        raise ValueError(f"Unknown lineage group_axes: {sorted(invalid_axes)}")
    if policy not in POLICIES:
        raise ValueError(f"Unknown split policy: {policy}")

    validated_registry = load_lineage() if registry is None else registry
    canonical = canonical_identities(validated_registry)
    reg_sha256 = lineage_registry_sha256(validated_registry)

    work = frame.copy().reset_index(drop=True)
    if not (set(LINEAGE_COLUMNS) <= set(work.columns)):
        work = attach_lineage(work, registry=validated_registry, copy=False)

    n_rows = len(work)
    if n_rows == 0:
        work["split_partition"] = pd.Series(dtype="string")
        work["lineage_component_id"] = pd.Series(dtype="string")
        work["lineage_group_basis"] = pd.Series(dtype="string")
        return work, {
            "schema_version": SCHEMA_VERSION,
            "lineage_registry_sha256": reg_sha256,
            "group_axes": list(group_axes),
            "include_contributor_studies": include_contributor_studies,
            "n_rows": 0,
            "n_observations": 0,
            "n_components": 0,
            "n_reviewed_lineage_observations": 0,
            "n_unresolved_fallback_observations": 0,
            "partition_observation_counts": dict.fromkeys(fractions, 0),
            "audit": None,
        }

    if "evidence_row_id" in work.columns:
        raw_ev = work["evidence_row_id"].astype("string").fillna("")
        obs_keys = [ev if ev else f"unresolved-row:{idx}" for idx, ev in enumerate(raw_ev.tolist())]
    else:
        obs_keys = [f"unresolved-row:{idx}" for idx in range(n_rows)]

    parent = list(range(n_rows))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    token_owner: dict[str, int] = {}
    row_has_reviewed = [False] * n_rows

    def bind_token(token: str, idx: int) -> None:
        prev = token_owner.get(token)
        if prev is None:
            token_owner[token] = idx
        else:
            union(prev, idx)

    for idx, obs_key in enumerate(obs_keys):
        bind_token(f"obs:{obs_key}", idx)

    for axis in group_axes:
        ids_col = f"{axis}_ids"
        if ids_col not in work.columns:
            continue
        for idx, raw_ids in enumerate(work[ids_col].tolist()):
            for entity_id in _parse_json_id_list(raw_ids):
                canon_id = canonical.get(entity_id, entity_id)
                bind_token(f"{axis}:{canon_id}", idx)
                row_has_reviewed[idx] = True

    if include_contributor_studies:
        if "provenance_id" in work.columns:
            for idx, prov_id in enumerate(
                work["provenance_id"].astype("string").fillna("").tolist()
            ):
                if prov_id:
                    bind_token(f"prov:{prov_id}", idx)
        if "contributor_pmids" in work.columns:
            for idx, raw_pmids in enumerate(work["contributor_pmids"].tolist()):
                for pmid_val in _parse_json_id_list(raw_pmids):
                    bind_token(f"contrib_pmid:{pmid_val}", idx)

    pmids_str = (
        pd.to_numeric(work["pmid"], errors="coerce").astype("Int64").astype("string").fillna("")
        if "pmid" in work.columns
        else pd.Series("", index=work.index, dtype="string")
    )
    for idx in range(n_rows):
        if not row_has_reviewed[idx]:
            pmid_val = pmids_str.iloc[idx]
            if pmid_val:
                bind_token(f"fallback_pmid:{pmid_val}", idx)

    components: dict[int, list[int]] = {}
    for idx in range(n_rows):
        components.setdefault(find(idx), []).append(idx)

    comp_entries: list[dict[str, Any]] = []
    for root_idx, member_indices in components.items():
        comp_obs_keys = sorted({obs_keys[i] for i in member_indices})
        comp_reviewed = any(row_has_reviewed[i] for i in member_indices)
        comp_tokens: set[str] = set()
        for axis in group_axes:
            ids_col = f"{axis}_ids"
            if ids_col in work.columns:
                for i in member_indices:
                    for eid in _parse_json_id_list(work[ids_col].iloc[i]):
                        comp_tokens.add(f"{axis}:{canonical.get(eid, eid)}")
        stable_key = "|".join(sorted(comp_tokens)) if comp_tokens else comp_obs_keys[0]
        comp_hash = hashlib.sha256(f"{seed}:{stable_key}".encode()).hexdigest()
        comp_entries.append(
            {
                "root": root_idx,
                "component_id": f"comp:{comp_hash[:16]}",
                "hash": comp_hash,
                "indices": member_indices,
                "n_observations": len(comp_obs_keys),
                "has_reviewed_lineage": comp_reviewed,
            }
        )

    total_obs = sum(c["n_observations"] for c in comp_entries)
    total_weight = sum(float(fractions[name]) for name in active_part_names)
    part_names = list(fractions.keys())
    targets = {
        name: total_obs * (float(fractions[name]) / total_weight) for name in active_part_names
    }
    assigned_obs = dict.fromkeys(part_names, 0)
    comp_entries.sort(key=lambda c: (-c["n_observations"], c["hash"]))

    split_col = [""] * n_rows
    comp_id_col = [""] * n_rows
    basis_col = [""] * n_rows
    n_reviewed_obs = 0
    n_fallback_obs = 0

    for entry in comp_entries:
        best_part = max(
            active_part_names,
            key=lambda name: (
                (targets[name] - assigned_obs[name]) / max(targets[name], 1e-9),
                fractions[name],
                name,
            ),
        )
        assigned_obs[best_part] += entry["n_observations"]
        basis = (
            "reviewed_lineage_component"
            if entry["has_reviewed_lineage"]
            else "unresolved_fallback_pmid"
        )
        if entry["has_reviewed_lineage"]:
            n_reviewed_obs += entry["n_observations"]
        else:
            n_fallback_obs += entry["n_observations"]
        for i in entry["indices"]:
            split_col[i] = best_part
            comp_id_col[i] = entry["component_id"]
            basis_col[i] = basis

    work["split_partition"] = pd.Series(split_col, index=work.index, dtype="string")
    work["lineage_component_id"] = pd.Series(comp_id_col, index=work.index, dtype="string")
    work["lineage_group_basis"] = pd.Series(basis_col, index=work.index, dtype="string")

    non_empty_partitions = {
        name: work.loc[work["split_partition"] == name]
        for name in part_names
        if (work["split_partition"] == name).any()
    }
    audit_report = (
        audit_splits(non_empty_partitions, policy=policy, registry=validated_registry)
        if len(non_empty_partitions) >= 2
        else None
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "lineage_registry_sha256": reg_sha256,
        "group_axes": list(group_axes),
        "include_contributor_studies": include_contributor_studies,
        "n_rows": n_rows,
        "n_observations": int(total_obs),
        "n_components": len(comp_entries),
        "n_reviewed_lineage_observations": int(n_reviewed_obs),
        "n_unresolved_fallback_observations": int(n_fallback_obs),
        "partition_observation_counts": assigned_obs,
        "audit": audit_report,
    }
    return work, summary


_AMBIGUOUS_KIM2014_OVERLAP_STATUSES: frozenset[str] = frozenset(
    {
        "iedb_multiple_candidates",
        "iedb_operator_unresolved",
        "rounded_alternative",
        "iedb_provenance_unresolved",
    }
)
_CONFIRMED_KIM2014_OVERLAP_STATUSES: frozenset[str] = frozenset(
    {
        "confirmed_iedb_exact_match",
        "confirmed_iedb_rounded_match",
    }
)


def _split_semicolon_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text or text == "nan":
        return []
    return [tok.strip() for tok in text.split(";") if tok.strip()]


def audit_benchmark_contributor_splits(
    affinity_df: pd.DataFrame,
    *,
    contributors_df: pd.DataFrame | None = None,
    contributors_path: str | Path | None = None,
    benchmark_dataset: str = "kim2014",
    benchmark_partition: str = "kim2014_public_training",
    partition_column: str = "split_partition",
    provenance_column: str = "provenance_id",
    max_sample_groups: int = 50,
) -> dict[str, Any]:
    """Audit benchmark contributor reuse across affinity split partitions (#1625).

    Kept strictly separate from :func:`audit_splits` because shared measurement
    content in a compiled benchmark (such as Kim et al. 2014) does not establish
    that matched assays share a biological origin, donor, or specimen.

    Inspects both ``observation_contributors.parquet`` (filtered to
    ``source_dataset == benchmark_dataset``) and inline reverse-link columns
    (``benchmark_partition``, ``kim2014_overlap_status``, ``kim2014_source_lines``,
    ``source_line_number``) without modifying ``affinity_df`` or any frozen
    artifact. Distinguishes ambiguous multi-target/operator-unresolved matches
    from confirmed redirects and verifies whether inline benchmark exclusion
    columns cover every contributor-linked observation.
    """
    if max_sample_groups < 0:
        raise ValueError("max_sample_groups must be non-negative")
    if partition_column not in affinity_df.columns:
        raise ValueError(f"affinity_df missing required partition_column {partition_column!r}")

    n_rows = len(affinity_df)
    work = affinity_df.reset_index(drop=True)
    partitions = work[partition_column].astype("string").fillna("").str.strip().tolist()
    prov_ids = (
        work[provenance_column].astype("string").fillna("").str.strip().tolist()
        if provenance_column in work.columns
        else [""] * n_rows
    )
    assay_iris = (
        work["assay_iri"].astype("string").fillna("").str.strip().tolist()
        if "assay_iri" in work.columns
        else [""] * n_rows
    )
    bench_parts = (
        work["benchmark_partition"].astype("string").fillna("").str.strip().tolist()
        if "benchmark_partition" in work.columns
        else [""] * n_rows
    )
    overlap_statuses_col = (
        work["kim2014_overlap_status"].astype("string").fillna("").str.strip().tolist()
        if "kim2014_overlap_status" in work.columns
        else [""] * n_rows
    )
    source_lines_col = (
        work["kim2014_source_lines"].astype("string").fillna("").str.strip().tolist()
        if "kim2014_source_lines" in work.columns
        else [""] * n_rows
    )
    source_line_num_col = (
        pd.to_numeric(work["source_line_number"], errors="coerce").tolist()
        if "source_line_number" in work.columns
        else [float("nan")] * n_rows
    )
    has_inline_cols = any(
        c in work.columns
        for c in ("benchmark_partition", "kim2014_overlap_status", "kim2014_source_lines")
    )

    # Map provenance_id -> list of affinity row indices for fast contributor joins.
    prov_to_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(prov_ids):
        if pid:
            prov_to_indices.setdefault(pid, []).append(idx)

    linkage_sources_used: list[str] = []
    # (source_row, row_idx) -> metadata sets
    group_rows: dict[int, dict[int, dict[str, set[str]]]] = {}

    def _add_link(
        source_row: int,
        row_idx: int,
        *,
        rel_status: str = "",
        rel_kind: str = "",
        overlap_tokens: Iterable[str] = (),
        link_source: str,
    ) -> None:
        entry = group_rows.setdefault(source_row, {}).setdefault(
            row_idx,
            {
                "relationship_statuses": set(),
                "relationships": set(),
                "overlap_statuses": set(),
                "link_sources": set(),
            },
        )
        if rel_status:
            entry["relationship_statuses"].add(rel_status)
        if rel_kind:
            entry["relationships"].add(rel_kind)
        for tok in overlap_tokens:
            if tok:
                entry["overlap_statuses"].add(tok)
        entry["link_sources"].add(link_source)

    # 1. Load observation_contributors filtered to benchmark_dataset.
    contrib_frame: pd.DataFrame | None = None
    if contributors_df is not None:
        if "source_dataset" in contributors_df.columns:
            contrib_frame = contributors_df[
                contributors_df["source_dataset"].astype("string").fillna("").eq(benchmark_dataset)
            ]
        else:
            contrib_frame = contributors_df
    elif contributors_path is not None:
        cpath = Path(contributors_path)
        if cpath.exists():
            import pyarrow.parquet as pq

            avail = set(pq.read_schema(cpath).names)
            read_cols = [
                c
                for c in (
                    "provenance_id",
                    "source_dataset",
                    "source_row",
                    "relationships",
                    "relationship_status",
                )
                if c in avail
            ]
            if {"provenance_id", "source_dataset", "source_row"} <= set(read_cols):
                contrib_frame = pd.read_parquet(
                    cpath,
                    columns=read_cols,
                    filters=[("source_dataset", "==", benchmark_dataset)],
                )

    contributor_linked_indices: set[int] = set()
    if contrib_frame is not None:
        linkage_sources_used.append("observation_contributors")
        if not contrib_frame.empty and prov_to_indices:
            c_pids = contrib_frame["provenance_id"].astype("string").fillna("").str.strip()
            c_rows = pd.to_numeric(contrib_frame["source_row"], errors="coerce")
            c_rel_status = (
                contrib_frame["relationship_status"].astype("string").fillna("").str.strip()
                if "relationship_status" in contrib_frame.columns
                else pd.Series("", index=contrib_frame.index, dtype="string")
            )
            c_rels = (
                contrib_frame["relationships"].astype("string").fillna("").str.strip()
                if "relationships" in contrib_frame.columns
                else pd.Series("", index=contrib_frame.index, dtype="string")
            )
            for pid, srow, rstat, rkind in zip(
                c_pids.tolist(),
                c_rows.tolist(),
                c_rel_status.tolist(),
                c_rels.tolist(),
                strict=True,
            ):
                if not pid or pd.isna(srow):
                    continue
                indices = prov_to_indices.get(pid)
                if not indices:
                    continue
                srow_int = int(srow)
                for row_idx in indices:
                    contributor_linked_indices.add(row_idx)
                    _add_link(
                        srow_int,
                        row_idx,
                        rel_status=str(rstat),
                        rel_kind=str(rkind),
                        overlap_tokens=_split_semicolon_tokens(overlap_statuses_col[row_idx]),
                        link_source="observation_contributors",
                    )

    # 2. Scan inline columns (direct benchmark_partition + post-#1622 reverse links).
    direct_indices: set[int] = set()
    inline_overlap_indices: set[int] = set()
    if has_inline_cols:
        linkage_sources_used.append("inline_columns")
        for row_idx in range(n_rows):
            is_direct = bench_parts[row_idx] == benchmark_partition
            ov_tokens = _split_semicolon_tokens(overlap_statuses_col[row_idx])
            line_tokens = _split_semicolon_tokens(source_lines_col[row_idx])
            if is_direct:
                direct_indices.add(row_idx)
                sline = source_line_num_col[row_idx]
                if pd.notna(sline) and int(sline) >= 2:
                    _add_link(
                        int(sline) - 1,
                        row_idx,
                        rel_status="source_record",
                        overlap_tokens=ov_tokens,
                        link_source="inline_columns",
                    )
                else:
                    for tok in line_tokens:
                        if tok.isdigit() and int(tok) >= 2:
                            _add_link(
                                int(tok) - 1,
                                row_idx,
                                rel_status="source_record",
                                overlap_tokens=ov_tokens,
                                link_source="inline_columns",
                            )
            elif ov_tokens or line_tokens:
                inline_overlap_indices.add(row_idx)
                for tok in line_tokens:
                    if tok.isdigit() and int(tok) >= 2:
                        _add_link(
                            int(tok) - 1,
                            row_idx,
                            overlap_tokens=ov_tokens,
                            link_source="inline_columns",
                        )

    # 3. Classify every benchmark source_row group and compute cross-partition stats.
    n_source_rows_by_category: dict[str, int] = {}
    n_multi_by_category: dict[str, int] = {}
    n_multi_by_pair: dict[str, int] = {}
    multi_groups: list[dict[str, Any]] = []
    linked_affinity_indices: set[int] = set()
    multi_affinity_indices: set[int] = set()
    n_multi_link_records = 0

    for source_row, idx_map in group_rows.items():
        row_indices = sorted(idx_map)
        linked_affinity_indices.update(row_indices)
        all_rel_statuses: set[str] = set()
        all_overlap_statuses: set[str] = set()
        for meta in idx_map.values():
            all_rel_statuses.update(meta["relationship_statuses"])
            all_overlap_statuses.update(meta["overlap_statuses"])

        all_direct = all(i in direct_indices for i in row_indices) and not all_overlap_statuses
        has_ambiguous_token = bool(all_overlap_statuses & _AMBIGUOUS_KIM2014_OVERLAP_STATUSES)
        has_confirmed_token = bool(all_overlap_statuses & _CONFIRMED_KIM2014_OVERLAP_STATUSES)
        distinct_assays = sorted({assay_iris[i] for i in row_indices if assay_iris[i]})
        distinct_provs = sorted({prov_ids[i] for i in row_indices if prov_ids[i]})
        n_distinct_targets = max(len(row_indices), len(distinct_assays), len(distinct_provs))

        if all_direct and (not all_rel_statuses or all_rel_statuses == {"source_record"}):
            category = "direct_benchmark_record"
        elif has_ambiguous_token or n_distinct_targets > 1:
            category = "ambiguous_match"
        elif has_confirmed_token:
            category = "confirmed_redirect"
        else:
            category = "unverified_single_target_overlap"

        n_source_rows_by_category[category] = n_source_rows_by_category.get(category, 0) + 1

        group_parts = sorted({partitions[i] for i in row_indices if partitions[i]})
        if len(group_parts) > 1:
            multi_affinity_indices.update(row_indices)
            n_multi_link_records += len(row_indices)
            n_multi_by_category[category] = n_multi_by_category.get(category, 0) + 1
            pair_key = "+".join(group_parts)
            n_multi_by_pair[pair_key] = n_multi_by_pair.get(pair_key, 0) + 1
            multi_groups.append(
                {
                    "source_row": int(source_row),
                    "source_line_number": int(source_row) + 1,
                    "match_category": category,
                    "partitions": group_parts,
                    "n_affinity_rows": len(row_indices),
                    "assay_iris": distinct_assays,
                    "provenance_ids": distinct_provs,
                    "relationship_statuses": sorted(all_rel_statuses),
                    "overlap_statuses": sorted(all_overlap_statuses),
                }
            )

    multi_groups.sort(
        key=lambda g: (-len(g["partitions"]), -int(g["n_affinity_rows"]), int(g["source_row"]))
    )

    covered_inline = direct_indices | inline_overlap_indices
    total_linked = covered_inline | contributor_linked_indices
    uncovered_contributor = contributor_linked_indices - covered_inline
    inline_complete = len(uncovered_contributor) == 0

    if not total_linked:
        verdict = "no_benchmark_links"
    elif multi_groups:
        verdict = "multi_partition_overlap_detected"
    elif not inline_complete:
        verdict = "exclusion_incomplete"
    else:
        verdict = "clean"

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_dataset": benchmark_dataset,
        "benchmark_partition": benchmark_partition,
        "linkage_sources_used": linkage_sources_used,
        "verdict": verdict,
        "n_affinity_rows_audited": int(n_rows),
        "n_benchmark_source_rows": len(group_rows),
        "n_linked_affinity_rows": len(linked_affinity_indices),
        "n_source_rows_by_category": dict(sorted(n_source_rows_by_category.items())),
        "n_multi_partition_source_rows": len(multi_groups),
        "n_multi_partition_link_records": int(n_multi_link_records),
        "n_multi_partition_affinity_rows": len(multi_affinity_indices),
        "n_multi_partition_by_category": dict(sorted(n_multi_by_category.items())),
        "n_multi_partition_by_partition_pair": dict(sorted(n_multi_by_pair.items())),
        "multi_partition_groups_sample": multi_groups[:max_sample_groups],
        "benchmark_exclusion_coverage": {
            "n_total_linked_affinity_rows": len(total_linked),
            "n_direct_benchmark_partition_rows": len(direct_indices),
            "n_inline_overlap_marked_rows": len(inline_overlap_indices),
            "n_contributor_linked_rows": len(contributor_linked_indices),
            "n_covered_by_inline_exclusion": len(covered_inline),
            "n_uncovered_contributor_linked_rows": len(uncovered_contributor),
            "inline_exclusion_complete": inline_complete,
        },
        "scope": (
            "Benchmark contributor overlap audit only; kept separate from biological "
            "lineage audit and does not establish shared biological origin across matched assays."
        ),
    }
