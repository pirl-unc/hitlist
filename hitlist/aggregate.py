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

"""Aggregation of per-row MS evidence into per-peptide and per-pMHC summaries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .curation import MHC_ALLELE_PROVENANCE_VALUES, classify_tissue_anatomy, is_cancer_specific
from .perturbation_schema import (
    OBSERVATION_ARM_LINKAGE_COLUMNS,
    PERTURBED_INTERVENTION_TYPES,
    resolve_observation_arm_linkage,
)

_MISSING_TOKENS: frozenset[str] = frozenset({"", "nan", "<na>", "none", "null"})


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    try:
        res = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(res) if not hasattr(res, "__len__") else False


def _clean_tokens(series) -> list[str]:
    out: list[str] = []
    for v in series:
        if _is_missing_scalar(v):
            continue
        text = str(v).strip()
        if text.lower() not in _MISSING_TOKENS:
            out.append(text)
    return out


def _join_unique(series) -> str:
    return ";".join(sorted(set(_clean_tokens(series))))


def _count_unique(series) -> int:
    return len(set(_clean_tokens(series)))


def _parse_allele_tokens(value: object) -> list[str]:
    if _is_missing_scalar(value):
        return []
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return []
    return [
        tok.strip()
        for tok in text.split(";")
        if tok.strip() and tok.strip().lower() not in _MISSING_TOKENS
    ]


def _join_unique_alleles(series) -> str:
    """Deduplicate individual alleles parsed from single-allele and semicolon donor-set rows (#957)."""
    alleles: set[str] = set()
    for val in series:
        alleles.update(_parse_allele_tokens(val))
    return ";".join(sorted(alleles))


def _count_unique_alleles(series) -> int:
    """Count distinct individual alleles across single-allele and donor-set rows (#957)."""
    alleles: set[str] = set()
    for val in series:
        alleles.update(_parse_allele_tokens(val))
    return len(alleles)


def _join_exact_alleles(series) -> str:
    """Join distinct exact single-allele restrictions (excluding multi-allelic donor sets) (#957)."""
    exact: set[str] = set()
    for val in series:
        tokens = _parse_allele_tokens(val)
        if len(tokens) == 1:
            exact.add(tokens[0])
    return ";".join(sorted(exact))


def _join_restriction_sets(series) -> str:
    """Join distinct raw restriction strings with '|' to preserve donor-set boundaries (#957)."""
    return "|".join(sorted(set(_clean_tokens(series))))


def _clean_pmid(value: object) -> str:
    if _is_missing_scalar(value):
        return ""
    text = _clean_str(value)
    if not text or text.lower() in _MISSING_TOKENS:
        return ""
    try:
        num = float(text)
    except ValueError:
        return text
    if num.is_integer():
        return str(int(num))
    return text


def _clean_pmid_tokens(series) -> list[str]:
    out: list[str] = []
    for v in series:
        cleaned = _clean_pmid(v)
        if cleaned:
            out.append(cleaned)
    return out


def _count_unique_pmids(series) -> int:
    return len(set(_clean_pmid_tokens(series)))


def _join_unique_pmids(series) -> str:
    return ";".join(sorted(set(_clean_pmid_tokens(series))))


def _join_unique_numeric(series) -> str:
    """Like :func:`_join_unique` but sorts numerically — use for integer
    identifiers like PMIDs so a 9-digit PMID doesn't land before an 8-digit
    one under lexicographic ordering."""
    values: set[int] = set()
    for cleaned in _clean_pmid_tokens(series):
        try:
            values.add(int(cleaned))
        except (TypeError, ValueError):
            continue
    return ";".join(str(x) for x in sorted(values))


def _normalize_pmhc_group_keys(hits_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize missing ``mhc_restriction`` values to ``""`` so unassigned evidence is preserved (#1764)."""
    df = hits_df.copy()
    df["mhc_restriction"] = [
        "" if _is_missing_scalar(v) or str(v).strip().lower() in _MISSING_TOKENS else str(v).strip()
        for v in df["mhc_restriction"]
    ]
    return df


def _sort_pmhc_by_evidence(result: pd.DataFrame) -> pd.DataFrame:
    """Sort pMHC summary rows within each peptide by evidence strength (#957, #1764, #1765).

    Within each peptide (ascending):
    1. Assigned restrictions ahead of unassigned (``""``) rows
    2. Exact single-allele restriction ahead of multi-allelic donor sets (containing ';')
    3. Mono-allelic evidence ahead of poly-allelic-only rows
    4. Distinct reference count descending (falling back to PMID count), then PMID count descending
    5. Hit count descending
    6. ``mhc_restriction`` ascending for deterministic tie-breaking
    """
    if result.empty:
        return result
    df = result.copy()
    df["_sort_is_unassigned"] = df["mhc_restriction"].fillna("").astype(str).str.strip().eq("")
    df["_sort_is_donor_set"] = df["mhc_restriction"].str.contains(";", regex=False, na=False)
    if "ms_pmhc_has_mono_evidence" in df.columns:
        df["_sort_no_mono"] = ~df["ms_pmhc_has_mono_evidence"].fillna(False).astype(bool)
    elif "ms_pmhc_mono_hit_count" in df.columns:
        df["_sort_no_mono"] = df["ms_pmhc_mono_hit_count"].fillna(0) <= 0
    else:
        df["_sort_no_mono"] = False

    if "ms_pmhc_ref_count" in df.columns:
        df["_sort_neg_refs"] = -df["ms_pmhc_ref_count"].fillna(0).astype(int)
    elif "ms_pmhc_pmid_count" in df.columns:
        df["_sort_neg_refs"] = -df["ms_pmhc_pmid_count"].fillna(0).astype(int)
    else:
        df["_sort_neg_refs"] = 0

    if "ms_pmhc_pmid_count" in df.columns:
        df["_sort_neg_pmids"] = -df["ms_pmhc_pmid_count"].fillna(0).astype(int)
    else:
        df["_sort_neg_pmids"] = 0

    df["_sort_neg_hits"] = -df["ms_pmhc_hit_count"].fillna(0).astype(int)
    df = df.sort_values(
        by=[
            "peptide",
            "_sort_is_unassigned",
            "_sort_is_donor_set",
            "_sort_no_mono",
            "_sort_neg_refs",
            "_sort_neg_pmids",
            "_sort_neg_hits",
            "mhc_restriction",
        ],
        ascending=[True, True, True, True, True, True, True, True],
        kind="mergesort",
    )
    return df.drop(
        columns=[
            "_sort_is_unassigned",
            "_sort_is_donor_set",
            "_sort_no_mono",
            "_sort_neg_refs",
            "_sort_neg_pmids",
            "_sort_neg_hits",
        ]
    ).reset_index(drop=True)


def aggregate_per_peptide(hits_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-row MS evidence into per-peptide summary.

    Parameters
    ----------
    hits_df
        DataFrame from :func:`hitlist.scanner.scan` with ``classify_source=True``.

    Returns
    -------
    pd.DataFrame
        One row per peptide with: hit count, ref/PMID/allele counts,
        deduplicated individual alleles (``ms_alleles``), exact single-allele
        restrictions (``ms_exact_alleles``), pipe-delimited raw restriction sets
        (``ms_restriction_sets``), source flags (``found_in_*``), tissue/disease/cell
        line lists, and ``is_cancer_specific`` flag.
    """
    if hits_df.empty:
        return pd.DataFrame()

    agg: dict = {
        "ms_hit_count": ("peptide", "size"),
        "ms_alleles": ("mhc_restriction", _join_unique_alleles),
        "ms_allele_count": ("mhc_restriction", _count_unique_alleles),
        "ms_exact_alleles": ("mhc_restriction", _join_exact_alleles),
        "ms_restriction_sets": ("mhc_restriction", _join_restriction_sets),
    }
    if "reference_iri" in hits_df.columns:
        agg["ms_ref_count"] = ("reference_iri", _count_unique)
    if "pmid" in hits_df.columns:
        agg["ms_pmid_count"] = ("pmid", _count_unique_pmids)
        agg["ms_pmids"] = ("pmid", _join_unique_pmids)

    for flag in [
        "src_cancer",
        "src_adjacent_to_tumor",
        "src_activated_apc",
        "src_healthy_tissue",
        "src_healthy_thymus",
        "src_healthy_reproductive",
        "src_healthy_reproductive_female",
        "src_healthy_reproductive_male",
        "src_cell_line",
        "src_ebv_lcl",
    ]:
        if flag in hits_df.columns:
            agg[f"found_in_{flag.removeprefix('src_')}"] = (flag, "any")

    if "is_monoallelic" in hits_df.columns:
        agg["mono_allelic_hit_count"] = ("is_monoallelic", "sum")
        agg["has_mono_allelic_evidence"] = ("is_monoallelic", "any")

    if "source_tissue" in hits_df.columns:
        agg["ms_tissues"] = ("source_tissue", _join_unique)
    if "disease" in hits_df.columns:
        agg["ms_diseases"] = ("disease", _join_unique)
    if "cell_line_name" in hits_df.columns:
        agg["ms_cell_lines"] = ("cell_line_name", _join_unique)

    result = hits_df.groupby("peptide", as_index=False).agg(**agg)
    result["is_cancer_specific"] = result.apply(lambda r: is_cancer_specific(r.to_dict()), axis=1)
    return result


def aggregate_per_pmhc(hits_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-row MS evidence into per-(peptide, allele) summary.

    Missing ``mhc_restriction`` values are normalized to ``""`` so unassigned
    evidence is kept as a distinct group rather than silently dropped (#1764).
    Rows within each peptide are sorted by evidence strength so exact
    single-allele and mono-allelic hits lead multi-allelic donor sets (#957).
    """
    if hits_df.empty or "mhc_restriction" not in hits_df.columns:
        return pd.DataFrame()

    df = _normalize_pmhc_group_keys(hits_df)
    agg: dict = {
        "ms_pmhc_hit_count": ("peptide", "size"),
    }
    if "reference_iri" in df.columns:
        agg["ms_pmhc_ref_count"] = ("reference_iri", _count_unique)
    if "pmid" in df.columns:
        agg["ms_pmhc_pmid_count"] = ("pmid", _count_unique_pmids)
        agg["ms_pmhc_pmids"] = ("pmid", _join_unique_pmids)
    if "is_monoallelic" in df.columns:
        agg["ms_pmhc_mono_hit_count"] = ("is_monoallelic", "sum")
        agg["ms_pmhc_has_mono_evidence"] = ("is_monoallelic", "any")

    result = df.groupby(["peptide", "mhc_restriction"], as_index=False).agg(**agg)
    return _sort_pmhc_by_evidence(result)


def aggregate_per_pmhc_with_refs(hits_df: pd.DataFrame) -> pd.DataFrame:
    """Per-(peptide, allele) aggregation with full provenance (#1764, #1765).

    When ``reference_iri`` is present, ``ms_pmhc_ref_count`` counts distinct
    non-missing ``reference_iri`` values (matching :func:`aggregate_per_pmhc`)
    and ``ms_pmhc_pmid_count`` exposes the distinct PMID count separately.
    When ``reference_iri`` is absent and ``pmid`` is present, ``ms_pmhc_ref_count``
    falls back to the distinct PMID count. Missing ``mhc_restriction`` values
    are preserved as a distinct unassigned ``""`` group.

    Rows within each peptide are sorted by evidence strength so exact
    single-allele and mono-allelic hits lead multi-allelic donor sets (#957).
    """
    canonical_columns = [
        "peptide",
        "length",
        "mhc_restriction",
        "ms_pmhc_hit_count",
        "ms_pmhc_ref_count",
        "ms_pmhc_pmid_count",
        "ms_pmhc_pmids",
        "ms_pmhc_tissues",
        "ms_pmhc_diseases",
        "ms_pmhc_cell_lines",
        "ms_pmhc_in_cancer",
        "ms_pmhc_in_healthy_tissue",
        "ms_pmhc_mono_hit_count",
    ]
    if hits_df.empty or "mhc_restriction" not in hits_df.columns:
        return pd.DataFrame(columns=canonical_columns)

    df = _normalize_pmhc_group_keys(hits_df)
    agg: dict = {"ms_pmhc_hit_count": ("peptide", "size")}
    if "reference_iri" in df.columns:
        agg["ms_pmhc_ref_count"] = ("reference_iri", _count_unique)
    elif "pmid" in df.columns:
        agg["ms_pmhc_ref_count"] = ("pmid", _count_unique_pmids)
    if "pmid" in df.columns:
        agg["ms_pmhc_pmid_count"] = ("pmid", _count_unique_pmids)
        agg["ms_pmhc_pmids"] = ("pmid", _join_unique_numeric)
    if "source_tissue" in df.columns:
        agg["ms_pmhc_tissues"] = ("source_tissue", _join_unique)
    if "disease" in df.columns:
        agg["ms_pmhc_diseases"] = ("disease", _join_unique)
    if "cell_line_name" in df.columns:
        agg["ms_pmhc_cell_lines"] = ("cell_line_name", _join_unique)
    if "src_cancer" in df.columns:
        agg["ms_pmhc_in_cancer"] = ("src_cancer", "any")
    if "src_healthy_tissue" in df.columns:
        agg["ms_pmhc_in_healthy_tissue"] = ("src_healthy_tissue", "any")
    if "is_monoallelic" in df.columns:
        agg["ms_pmhc_mono_hit_count"] = ("is_monoallelic", "sum")

    result = df.groupby(["peptide", "mhc_restriction"], as_index=False).agg(**agg)
    result.insert(1, "length", result["peptide"].str.len())
    return _sort_pmhc_by_evidence(result)


# ── Restriction-aware MS attribution & per-peptide summary (#1015) ───────────

EXACT_REQUESTED_MHC = "exact_requested_mhc"
DONOR_SET_AMBIGUOUS = "donor_set_ambiguous"
PREDICTED_RESTRICTION = "predicted_restriction"
CLASS_OR_SEROTYPE_ONLY = "class_or_serotype_only"
ANY_MHC_PEPTIDE = "any_mhc_peptide"
NO_MS_MATCH = "no_ms_match"
EVIDENCE_UNAVAILABLE = "evidence_unavailable"

ATTRIBUTION_TIER_ORDER: tuple[str, ...] = (
    EXACT_REQUESTED_MHC,
    DONOR_SET_AMBIGUOUS,
    PREDICTED_RESTRICTION,
    CLASS_OR_SEROTYPE_ONLY,
    ANY_MHC_PEPTIDE,
    NO_MS_MATCH,
    EVIDENCE_UNAVAILABLE,
)
_TIER_RANK: dict[str, int] = {tier: idx for idx, tier in enumerate(ATTRIBUTION_TIER_ORDER)}
VALID_EVIDENCE_SCOPES: frozenset[str] = frozenset({"all", "requested_mhc", "any_mhc"})

_EXACT_ONLY_PROVENANCES: frozenset[str] = frozenset({"exact", "unmatched"})
_LEGACY_MULTIALLELIC_PROVENANCES: frozenset[str] = frozenset(
    {
        "donor_set",
        "multiallelic",
        "multiallelic_sample",
        "pooled_sample",
    }
)
_MULTIALLELIC_PROVENANCES: frozenset[str] = (
    frozenset(MHC_ALLELE_PROVENANCE_VALUES) - _EXACT_ONLY_PROVENANCES
) | _LEGACY_MULTIALLELIC_PROVENANCES
_POOLED_COMPLETENESS_VALUES: frozenset[str] = frozenset(
    {"pooled_or_over_diploid", "study_pool_over_diploid"}
)

_ATTRIBUTION_COLUMNS: tuple[str, ...] = (
    "ms_evidence_status",
    "ms_attribution_tier",
    "matched_requested_alleles",
    "mhc_restriction_raw",
    "mhc_restriction_normalized",
    "mhc_resolution",
    "mhc_allele_provenance",
    "mhc_allele_set_completeness",
    "mhc_typing_resolution",
    "donor_set_alleles",
    "observed_mhc_species",
    "mhc_species",
    "assay_modality",
    "ms_outcome_status",
    "is_ms_observation",
    "is_monoallelic",
    "is_predicted_restriction",
    "restriction_evidence",
    "mhc_restriction_evidence_code",
    "source_tissue",
    "antigen_expression_mode",
    "epitope_mutation_raw",
    "canonical_organ",
    "is_vital_organ",
    "disease",
    "attributed_sample_label",
    "sample_id",
    "arm_id",
    "condition_id",
    "supported_condition_ids",
    "arm_condition_linkage",
    "intervention_type",
    "intervention_types",
    "is_control_arm",
    "control_role",
    "condition_status",
    "profiled",
    "src_cancer",
    "src_adjacent_to_tumor",
    "src_activated_apc",
    "src_healthy_tissue",
    "src_healthy_thymus",
    "src_healthy_reproductive",
    "src_healthy_reproductive_female",
    "src_healthy_reproductive_male",
    "src_cell_line",
    "src_ebv_lcl",
    "src_ex_vivo",
    "pmid",
    "assay_iri",
    "provenance_id",
    "source",
    "dataset_version",
)


def _is_truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def _clean_str(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


@lru_cache(maxsize=4096)
def parse_mhc_token(token: str) -> tuple[str, str, str, str]:
    """Parse one MHC label via MHCgnomes.

    Returns ``(normalized, resolution, species_latin, mhc_prefix)`` where
    ``resolution`` is one of ``exact_allele``, ``gene``, ``serotype``,
    ``class_only``, ``haplotype``, or ``unknown``.
    """
    import mhcgnomes

    cleaned = token.strip()
    if not cleaned or cleaned.lower() in {"unknown", "none", "nan", "n/a"}:
        return "", "unknown", "", ""

    parsed = mhcgnomes.parse(cleaned, raise_on_error=False)
    if parsed is None:
        return cleaned, "unknown", "", ""

    sp = getattr(parsed, "species", None)
    species_latin = str(getattr(sp, "latin_name", "") or "")
    prefix = str(getattr(sp, "mhc_prefix", "") or "")
    norm = parsed.to_string()
    cls_name = type(parsed).__name__

    if cls_name in {"Allele", "Pair"}:
        resolution = "exact_allele"
    elif cls_name == "Serotype":
        resolution = "serotype"
    elif cls_name in {"MhcClass", "Class2Locus", "Species"}:
        resolution = "class_only"
    elif cls_name == "Haplotype":
        resolution = "haplotype"
    elif cls_name == "Gene":
        resolution = "gene"
    else:
        resolution = "unknown"
    return norm, resolution, species_latin, prefix


def filter_positive_ms(
    hits: pd.DataFrame,
    *,
    include_binding: bool = False,
    include_other: bool = False,
) -> pd.DataFrame:
    """Enforce Hitlist's positive-MS admission contract on any observation DataFrame (#1015).

    Uses ``is_ms_observation`` when present; otherwise computes admission through
    :func:`hitlist.assays.annotate_assays` when assay metadata columns exist.
    Binding, structural, unknown, conflicting, and negative-MS records are
    excluded by default.
    """
    if hits.empty or (include_binding and include_other):
        return hits

    from .assays import ASSAY_COLUMNS, annotate_assays

    has_assay_cols = bool(set(ASSAY_COLUMNS) & set(hits.columns))
    annotated = annotate_assays(hits.reindex(columns=ASSAY_COLUMNS)) if has_assay_cols else None

    if "is_ms_observation" in hits.columns:
        ms_mask = hits["is_ms_observation"].fillna(False).astype(bool)
    elif annotated is not None:
        ms_mask = annotated["is_ms_observation"].astype(bool)
    elif "is_binding_assay" in hits.columns:
        ms_mask = ~hits["is_binding_assay"].fillna(False).astype(bool)
    else:
        ms_mask = pd.Series(True, index=hits.index)

    if annotated is not None:
        binding_mask = annotated["is_binding_assay"].astype(bool)
    elif "is_binding_assay" in hits.columns:
        binding_mask = hits["is_binding_assay"].fillna(False).astype(bool)
    else:
        binding_mask = pd.Series(False, index=hits.index)

    if include_binding:
        keep = ms_mask | binding_mask
    elif include_other:
        keep = ms_mask | ~binding_mask
    else:
        keep = ms_mask
    return hits[keep].copy()


def _normalize_requested_alleles(alleles: Iterable[str] | None) -> dict[str, str]:
    if alleles is None:
        return {}
    mapping: dict[str, str] = {}
    for raw in alleles:
        token = _clean_str(raw)
        if not token:
            continue
        norm, resolution, _, _ = parse_mhc_token(token)
        key = norm if resolution == "exact_allele" and norm else token
        mapping.setdefault(key, token)
    return mapping


def _parse_token_field(raw: str) -> list[tuple[str, str, str]]:
    if not raw:
        return []
    out: list[tuple[str, str, str]] = []
    for chunk in raw.replace(",", ";").split(";"):
        piece = chunk.strip()
        if not piece:
            continue
        norm, res, sp, _ = parse_mhc_token(piece)
        out.append((norm or piece, res, sp))
    return out


def _inspect_observation_mhc(row: Mapping[Any, Any]) -> dict[str, Any]:
    raw_restriction = _clean_str(row.get("mhc_restriction", ""))
    raw_allele_set = _clean_str(row.get("mhc_allele_set", ""))
    raw_host_mhc = _clean_str(row.get("host_mhc_types", ""))
    provenance = _clean_str(row.get("mhc_allele_provenance", "")).lower()
    completeness = (
        _clean_str(row.get("mhc_allele_set_completeness", ""))
        or _clean_str(row.get("mhc_bag_completeness", ""))
    ).lower()
    if completeness == "study_pool_over_diploid":
        completeness = "pooled_or_over_diploid"
    typing_resolution = (
        _clean_str(row.get("mhc_typing_resolution", ""))
        or _clean_str(row.get("mhc_allele_cardinality", ""))
    ).lower()
    is_mono = _is_truthy(row.get("is_monoallelic", False))
    restriction_evidence = _clean_str(row.get("restriction_evidence", "")).lower()
    raw_ev_code = _clean_str(row.get("mhc_restriction_evidence_code", ""))
    raw_ev_lower = raw_ev_code.lower()
    is_predicted = (
        _is_truthy(row.get("is_predicted_restriction", False))
        or restriction_evidence == "predicted"
        or "prediction" in restriction_evidence
        or "statistically inferred" in restriction_evidence
        or (
            not is_mono
            and restriction_evidence in {"", "unknown"}
            and ("statistically inferred" in raw_ev_lower or "prediction" in raw_ev_lower)
        )
    )
    if is_mono and restriction_evidence in {"monoallelic", "experimental"}:
        is_predicted = False

    restriction_tokens = _parse_token_field(raw_restriction)
    allele_set_tokens = _parse_token_field(raw_allele_set)
    host_mhc_tokens = _parse_token_field(raw_host_mhc)

    exact_from_restriction = [t[0] for t in restriction_tokens if t[1] == "exact_allele"]
    exact_from_set = [t[0] for t in allele_set_tokens if t[1] == "exact_allele"]
    exact_from_host = [t[0] for t in host_mhc_tokens if t[1] == "exact_allele"]
    non_exact_tokens = [
        (t[0], t[1])
        for t in restriction_tokens
        if t[1] in {"serotype", "class_only", "haplotype", "gene"}
    ]
    observed_species = sorted({t[2] for t in (*restriction_tokens, *allele_set_tokens) if t[2]})

    is_pooled = completeness in _POOLED_COMPLETENESS_VALUES
    is_multiallelic_context = (
        provenance in _MULTIALLELIC_PROVENANCES
        or len(set(exact_from_restriction)) > 1
        or (len(set(exact_from_set)) > 1 and not is_mono)
        or is_pooled
    )

    exact_measured: set[str] = set()
    donor_set: set[str] = set()
    if is_predicted and not is_mono:
        # Upstream predicted restriction (#1062 / #1064): never trust the single
        # predicted allele as exact_measured. Only promote to donor_set when a
        # usable non-pooled single-sample donor genotype is available.
        if not is_pooled:
            set_unique = set(exact_from_set)
            host_unique = set(exact_from_host)
            rest_unique = set(exact_from_restriction)
            if len(set_unique) > 1 or (
                set_unique and provenance in _MULTIALLELIC_PROVENANCES and set_unique != rest_unique
            ):
                donor_set = set_unique
            elif len(host_unique) > 1:
                donor_set = host_unique
    elif (is_mono and len(set(exact_from_restriction)) == 1) or (
        not is_multiallelic_context and len(set(exact_from_restriction)) == 1
    ):
        exact_measured = set(exact_from_restriction)
    elif not is_pooled:
        donor_set = set(exact_from_restriction) | set(exact_from_set)

    if exact_measured:
        resolution = "exact_allele"
        normalized = ";".join(sorted(exact_measured))
    elif donor_set:
        resolution = "donor_set"
        normalized = ";".join(sorted(donor_set))
    elif non_exact_tokens:
        resolutions = {r for _, r in non_exact_tokens}
        if "serotype" in resolutions:
            resolution = "serotype"
        elif "class_only" in resolutions:
            resolution = "class_only"
        elif "haplotype" in resolutions:
            resolution = "haplotype"
        else:
            resolution = "gene"
        normalized = ";".join(sorted({n for n, _ in non_exact_tokens}))
    else:
        resolution = "unknown"
        normalized = ""

    return {
        "raw_restriction": raw_restriction,
        "normalized": normalized,
        "resolution": resolution,
        "provenance": provenance,
        "completeness": completeness,
        "typing_resolution": typing_resolution,
        "is_predicted_restriction": is_predicted,
        "restriction_evidence": restriction_evidence,
        "mhc_restriction_evidence_code": raw_ev_code,
        "exact_measured": exact_measured,
        "donor_set": donor_set,
        "observed_mhc_species": ";".join(observed_species),
    }


def _extract_predicted_map(
    predicted_assignments: pd.DataFrame | None,
    requested_norm_map: dict[str, str],
) -> dict[str, set[str]]:
    if predicted_assignments is None or predicted_assignments.empty:
        return {}
    if "peptide" not in predicted_assignments.columns:
        raise ValueError("predicted_assignments must include a 'peptide' column")
    allele_col = (
        "allele"
        if "allele" in predicted_assignments.columns
        else "best_allele"
        if "best_allele" in predicted_assignments.columns
        else None
    )
    if allele_col is None:
        raise ValueError("predicted_assignments must include an 'allele' or 'best_allele' column")

    out: dict[str, set[str]] = {}
    for row in predicted_assignments[["peptide", allele_col]].itertuples(index=False):
        pep = _clean_str(row[0])
        raw_allele = _clean_str(row[1])
        if not pep or not raw_allele:
            continue
        norm, res, _, _ = parse_mhc_token(raw_allele)
        key = norm if res == "exact_allele" and norm else raw_allele
        if requested_norm_map and key not in requested_norm_map:
            continue
        out.setdefault(pep, set()).add(key)
    return out


def _load_sibling_samples_for_linkage(observations: pd.DataFrame) -> pd.DataFrame | None:
    """Load minimal linkage columns from sibling ``samples.parquet`` on pre-v13 bundles (#1570)."""
    candidates: list[Path] = []
    ds_path = observations.attrs.get("dataset_path")
    if ds_path:
        candidates.append(Path(str(ds_path)) / "samples.parquet")
    pkg_path = observations.attrs.get("evidence_package_path")
    if pkg_path:
        candidates.append(Path(str(pkg_path)) / "native" / "samples.parquet")
        candidates.append(Path(str(pkg_path)) / "samples.parquet")

    import pyarrow.parquet as pq

    want = ("sample_id", "condition_id", "supported_condition_ids", "sample_attribution")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            avail = set(pq.read_schema(path).names)
            cols = [c for c in want if c in avail]
            if "sample_id" in cols and len(cols) > 1:
                return pd.read_parquet(path, columns=cols)
        except Exception:
            continue
    return None


def _clean_nullable_id(value: object) -> object:
    text = _clean_str(value)
    return text if text else pd.NA


def _normalize_tristate_profiled(series: pd.Series) -> pd.Series:
    """Normalize caller-supplied ``profiled`` / ``arm_profiled`` values to ``'true'``/``'false'``/``''``."""
    out: list[str] = []
    for val in series.tolist():
        if val is None or pd.isna(val):
            out.append("")
        elif isinstance(val, bool):
            out.append("true" if val else "false")
        else:
            low = str(val).strip().lower()
            if low in {"true", "1", "yes"}:
                out.append("true")
            elif low in {"false", "0", "no"}:
                out.append("false")
            else:
                out.append(low)
    return pd.Series(out, index=series.index, dtype="string")


def _coalesce_caller_arm_linkage(obs: pd.DataFrame, resolved: pd.DataFrame) -> None:
    """Merge ``resolve_observation_arm_linkage`` output into ``obs`` without clobbering caller values (#1605)."""
    nullable_cols = {"arm_id", "condition_id"}
    caller_itype_supplied = False
    for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
        res_ser = resolved[col]
        if col == "is_control_arm":
            if col in obs.columns:
                raw_vals = obs[col].tolist()
                res_vals = res_ser.fillna(False).astype(bool).tolist()
                merged_bool = [
                    bool(_is_truthy(raw_v)) if (raw_v is not None and not pd.isna(raw_v)) else res_v
                    for raw_v, res_v in zip(raw_vals, res_vals)
                ]
                obs[col] = pd.Series(merged_bool, index=obs.index, dtype=bool)
            else:
                obs[col] = res_ser.fillna(False).astype(bool).to_numpy(dtype=bool)
            continue

        if col == "profiled":
            res_str = res_ser.astype("string").fillna("").str.strip()
            caller_prof = (
                _normalize_tristate_profiled(obs["profiled"])
                if "profiled" in obs.columns
                else pd.Series("", index=obs.index, dtype="string")
            )
            if "arm_profiled" in obs.columns:
                alias_prof = _normalize_tristate_profiled(obs["arm_profiled"])
                caller_prof = caller_prof.where(caller_prof.ne(""), alias_prof)
            obs[col] = caller_prof.where(caller_prof.ne(""), res_str)
            continue

        if col in nullable_cols:
            res_nullable = res_ser.astype("string")
            if col in obs.columns:
                caller_str = obs[col].astype("string").str.strip()
                has_caller = caller_str.notna() & caller_str.ne("")
                obs[col] = caller_str.where(has_caller, res_nullable)
            else:
                obs[col] = res_nullable.to_numpy(dtype=object)
            continue

        res_str = res_ser.astype("string").fillna("").str.strip()
        if col in obs.columns:
            caller_str = obs[col].astype("string").fillna("").str.strip()
            has_caller = caller_str.ne("")
            if col == "intervention_type" and bool(has_caller.any()):
                caller_itype_supplied = True
            obs[col] = caller_str.where(has_caller, res_str)
        else:
            obs[col] = res_str.to_numpy(dtype=object)

    # Keep intervention_types consistent when caller passed intervention_type without intervention_types.
    if caller_itype_supplied and "intervention_types" in obs.columns:
        itypes_str = obs["intervention_types"].astype("string").fillna("").str.strip()
        itype_str = obs["intervention_type"].astype("string").fillna("").str.strip()
        obs["intervention_types"] = itypes_str.where(itypes_str.ne(""), itype_str)


def attribute_peptides(
    candidates: pd.DataFrame | Iterable[str],
    observations: pd.DataFrame | None = None,
    *,
    requested_alleles: Iterable[str] | None = None,
    predicted_assignments: pd.DataFrame | None = None,
    evidence_scope: str = "all",
    evidence_loaded: bool = True,
    mhc_class: str | None = "I",
    mhc_species: str | None = "Homo sapiens",
    summarize: bool = False,
    group_cols: tuple[str, ...] = ("peptide",),
    dataset_version: str | None = None,
    samples: pd.DataFrame | None = None,
    contrasts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attribute positive MS observations to candidate peptides with explicit MHC tiers (#1015).

    Matches **exact peptides only** (longer ligands never transfer to nested
    unobserved peptides), enforces Hitlist's positive-MS admission contract,
    classifies tissue safety via :func:`hitlist.curation.classify_tissue_anatomy`
    (``canonical_organ`` and ``is_vital_organ``, #1016), and strictly separates:

    1. ``exact_requested_mhc`` — measured single/mono-allelic match to a requested allele
    2. ``donor_set_ambiguous`` — multi-allelic sample/donor set containing a requested allele
    3. ``predicted_restriction`` — explicit computational assignment when measured match is absent
    4. ``class_or_serotype_only`` — coarse class/serotype/haplotype restriction
    5. ``any_mhc_peptide`` — positive exact-peptide MS match on other/unknown MHC
    6. ``no_ms_match`` — queried with zero matching positive MS observations
    7. ``evidence_unavailable`` — ``evidence_loaded=False`` (skipped/not loaded)

    When ``observations`` is ``None`` and ``evidence_loaded=True``, queries
    :func:`hitlist.observations.load_observations` automatically for the
    candidate peptide set.  Pass ``summarize=True`` to collapse directly via
    :func:`summarize_peptide_attribution`.
    """
    if evidence_scope not in VALID_EVIDENCE_SCOPES:
        raise ValueError(
            f"evidence_scope must be one of {sorted(VALID_EVIDENCE_SCOPES)}, got {evidence_scope!r}"
        )

    requested_norm_map = _normalize_requested_alleles(requested_alleles)
    if evidence_scope == "requested_mhc" and not requested_norm_map:
        raise ValueError("evidence_scope='requested_mhc' requires non-empty requested_alleles")

    if isinstance(candidates, pd.DataFrame):
        if "peptide" not in candidates.columns:
            raise ValueError("candidates DataFrame must contain a 'peptide' column")
        cand_df = candidates.copy().reset_index(drop=True)
    else:
        peps = [_clean_str(p) for p in candidates if _clean_str(p)]
        cand_df = pd.DataFrame({"peptide": peps})

    cand_cols = list(cand_df.columns)
    all_cols = cand_cols + [c for c in _ATTRIBUTION_COLUMNS if c not in cand_cols]

    # Auto-load from local observations parquet when caller passes observations=None.
    if observations is None and evidence_loaded and not cand_df.empty:
        from .observations import load_observations

        unique_peptides = sorted({_clean_str(p) for p in cand_df["peptide"] if _clean_str(p)})
        observations = load_observations(
            peptide=unique_peptides,
            mhc_class=mhc_class,
            species=mhc_species,
        )

    # Optionally preserve species-axis columns when present on input observations (#1031).
    optional_species_cols = tuple(
        c
        for c in ("source_species", "host_organism")
        if observations is not None and c in observations.columns and c not in all_cols
    )
    all_cols = all_cols + list(optional_species_cols)

    resolved_dataset_version = dataset_version
    if resolved_dataset_version is None and observations is not None:
        resolved_dataset_version = str(
            observations.attrs.get("dataset_version")
            or observations.attrs.get("evidence_store_package_id")
            or observations.attrs.get("hitlist_version")
            or ""
        )

    def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.reindex(columns=all_cols).reset_index(drop=True)
        for nullable_col in ("arm_id", "condition_id"):
            if nullable_col in out.columns:
                out[nullable_col] = out[nullable_col].astype("string")
        out.attrs.update(
            {
                "evidence_scope": evidence_scope,
                "evidence_loaded": bool(evidence_loaded and observations is not None),
                "requested_alleles": list(requested_norm_map.values()),
                "dataset_version": resolved_dataset_version or "",
            }
        )
        if summarize:
            return summarize_peptide_attribution(out, group_cols=group_cols)
        return out

    if cand_df.empty:
        return _finalize(pd.DataFrame(columns=all_cols))

    def _empty_attr_row(status: str, tier: str) -> dict[str, object]:
        return {
            "ms_evidence_status": status,
            "ms_attribution_tier": tier,
            "matched_requested_alleles": "",
            "mhc_restriction_raw": "",
            "mhc_restriction_normalized": "",
            "mhc_resolution": "",
            "mhc_allele_provenance": "",
            "mhc_allele_set_completeness": "",
            "mhc_typing_resolution": "",
            "is_predicted_restriction": False,
            "restriction_evidence": "",
            "mhc_restriction_evidence_code": "",
            "donor_set_alleles": "",
            "observed_mhc_species": "",
            "mhc_species": mhc_species or "",
            "assay_modality": "",
            "ms_outcome_status": "",
            "is_ms_observation": False,
            "is_monoallelic": False,
            "source_tissue": "",
            "antigen_expression_mode": "unknown",
            "epitope_mutation_raw": "",
            "canonical_organ": "unspecified",
            **dict.fromkeys(optional_species_cols, ""),
            "is_vital_organ": False,
            "disease": "",
            "attributed_sample_label": "",
            "sample_id": "",
            "arm_id": pd.NA,
            "condition_id": pd.NA,
            "supported_condition_ids": "",
            "arm_condition_linkage": "",
            "intervention_type": "",
            "intervention_types": "",
            "is_control_arm": False,
            "control_role": "",
            "condition_status": "",
            "profiled": "",
            "src_cancer": False,
            "src_adjacent_to_tumor": False,
            "src_activated_apc": False,
            "src_healthy_tissue": False,
            "src_healthy_thymus": False,
            "src_healthy_reproductive": False,
            "src_healthy_reproductive_female": False,
            "src_healthy_reproductive_male": False,
            "src_cell_line": False,
            "src_ebv_lcl": False,
            "src_ex_vivo": False,
            "pmid": "",
            "assay_iri": "",
            "provenance_id": "",
            "source": "",
            "dataset_version": resolved_dataset_version or "",
        }

    if not evidence_loaded or observations is None:
        if evidence_scope != "all":
            return _finalize(pd.DataFrame(columns=all_cols))
        rows = [
            {**rec, **_empty_attr_row("not_loaded", EVIDENCE_UNAVAILABLE)}
            for rec in cand_df.to_dict("records")
        ]
        return _finalize(pd.DataFrame(rows))

    obs = filter_positive_ms(observations, include_binding=False, include_other=False)
    if not obs.empty and "peptide" in obs.columns:
        cand_peptides = set(cand_df["peptide"].astype(str))
        obs = obs[obs["peptide"].astype(str).isin(cand_peptides)].copy()

    if not obs.empty:
        from .assays import ASSAY_COLUMNS, annotate_assays

        if (
            "assay_modality" not in obs.columns
            or "ms_outcome_status" not in obs.columns
            or "is_ms_observation" not in obs.columns
        ):
            has_assay_cols = bool(set(ASSAY_COLUMNS) & set(obs.columns))
            if has_assay_cols:
                ann = annotate_assays(obs.reindex(columns=ASSAY_COLUMNS))
                for col in ("assay_modality", "ms_outcome_status", "is_ms_observation"):
                    if col not in obs.columns:
                        obs[col] = ann[col].values
            else:
                if "assay_modality" not in obs.columns:
                    obs["assay_modality"] = "ms"
                if "ms_outcome_status" not in obs.columns:
                    obs["ms_outcome_status"] = "positive_result"
                if "is_ms_observation" not in obs.columns:
                    obs["is_ms_observation"] = True

        # Attach arm-level perturbation linkage when absent on pre-v13 or synthetic frames (#1570).
        has_native_linkage = (
            set(OBSERVATION_ARM_LINKAGE_COLUMNS) <= set(obs.columns)
            and obs["arm_condition_linkage"].astype("string").fillna("").str.strip().ne("").all()
        )
        if not has_native_linkage:
            linkage_samples = samples
            if linkage_samples is None and "sample_id" in obs.columns:
                linkage_samples = _load_sibling_samples_for_linkage(observations)
            resolved_linkage = resolve_observation_arm_linkage(
                obs,
                samples=linkage_samples,
                contrasts=contrasts,
            )
            _coalesce_caller_arm_linkage(obs, resolved_linkage)

    predicted_map = _extract_predicted_map(predicted_assignments, requested_norm_map)

    obs_by_peptide: dict[str, list[dict[Any, Any]]] = {}
    if not obs.empty and "peptide" in obs.columns:
        for rec in obs.to_dict("records"):
            pep = _clean_str(rec.get("peptide", ""))
            if pep:
                obs_by_peptide.setdefault(pep, []).append(rec)

    requested_keys = set(requested_norm_map.keys())
    out_rows: list[dict[Any, Any]] = []

    for cand in cand_df.to_dict("records"):
        pep = _clean_str(cand.get("peptide", ""))
        matched_obs = obs_by_peptide.get(pep, [])
        if not matched_obs:
            if evidence_scope == "all":
                out_rows.append({**cand, **_empty_attr_row("no_match", NO_MS_MATCH)})
            continue

        pred_alleles = predicted_map.get(pep, set())
        emitted_for_cand = False
        for rec in matched_obs:
            mhc_info = _inspect_observation_mhc(rec)
            exact_hits = mhc_info["exact_measured"] & requested_keys if requested_keys else set()
            donor_hits = mhc_info["donor_set"] & requested_keys if requested_keys else set()

            if exact_hits:
                tier = EXACT_REQUESTED_MHC
                matched_req = sorted(exact_hits)
            elif donor_hits:
                tier = DONOR_SET_AMBIGUOUS
                matched_req = sorted(donor_hits)
            elif requested_keys and pred_alleles:
                tier = PREDICTED_RESTRICTION
                matched_req = sorted(pred_alleles)
            elif mhc_info["resolution"] in {"serotype", "class_only", "haplotype"}:
                tier = CLASS_OR_SEROTYPE_ONLY
                matched_req = []
            else:
                tier = ANY_MHC_PEPTIDE
                matched_req = []

            if evidence_scope == "requested_mhc" and tier not in {
                EXACT_REQUESTED_MHC,
                DONOR_SET_AMBIGUOUS,
                PREDICTED_RESTRICTION,
            }:
                continue

            emitted_for_cand = True
            tissue_str = _clean_str(rec.get("source_tissue", ""))
            tissue_info = classify_tissue_anatomy(tissue_str)
            row_dataset_version = (
                _clean_str(rec.get("dataset_version", "")) or resolved_dataset_version or ""
            )
            out_rows.append(
                {
                    **cand,
                    "ms_evidence_status": "matched",
                    "ms_attribution_tier": tier,
                    "matched_requested_alleles": ";".join(matched_req),
                    "mhc_restriction_raw": mhc_info["raw_restriction"],
                    "mhc_restriction_normalized": mhc_info["normalized"],
                    "mhc_resolution": mhc_info["resolution"],
                    "mhc_allele_provenance": mhc_info["provenance"],
                    "mhc_allele_set_completeness": mhc_info["completeness"],
                    "mhc_typing_resolution": mhc_info["typing_resolution"],
                    "is_predicted_restriction": bool(mhc_info["is_predicted_restriction"]),
                    "restriction_evidence": mhc_info["restriction_evidence"],
                    "mhc_restriction_evidence_code": mhc_info["mhc_restriction_evidence_code"],
                    "donor_set_alleles": ";".join(sorted(mhc_info["donor_set"])),
                    "observed_mhc_species": mhc_info["observed_mhc_species"],
                    "mhc_species": _clean_str(rec.get("mhc_species", "")) or (mhc_species or ""),
                    "assay_modality": _clean_str(rec.get("assay_modality", "")),
                    "ms_outcome_status": _clean_str(rec.get("ms_outcome_status", "")),
                    "is_ms_observation": bool(_is_truthy(rec.get("is_ms_observation", True))),
                    "is_monoallelic": bool(_is_truthy(rec.get("is_monoallelic", False))),
                    "source_tissue": tissue_str,
                    "antigen_expression_mode": _clean_str(rec.get("antigen_expression_mode"))
                    or "unknown",
                    "epitope_mutation_raw": _clean_str(rec.get("epitope_mutation_raw", "")),
                    "canonical_organ": str(tissue_info["canonical_organ"]),
                    "is_vital_organ": bool(tissue_info["is_vital_organ"]),
                    **{col: _clean_str(rec.get(col, "")) for col in optional_species_cols},
                    "disease": _clean_str(rec.get("disease", "")),
                    "attributed_sample_label": _clean_str(rec.get("attributed_sample_label", "")),
                    "sample_id": _clean_str(rec.get("sample_id", "")),
                    "arm_id": _clean_nullable_id(rec.get("arm_id", pd.NA)),
                    "condition_id": _clean_nullable_id(rec.get("condition_id", pd.NA)),
                    "supported_condition_ids": _clean_str(rec.get("supported_condition_ids", "")),
                    "arm_condition_linkage": _clean_str(rec.get("arm_condition_linkage", "")),
                    "intervention_type": _clean_str(rec.get("intervention_type", "")),
                    "intervention_types": _clean_str(rec.get("intervention_types", "")),
                    "is_control_arm": _is_truthy(rec.get("is_control_arm", False)),
                    "control_role": _clean_str(rec.get("control_role", "")),
                    "condition_status": _clean_str(rec.get("condition_status", "")),
                    "profiled": _clean_str(rec.get("profiled", "")),
                    "src_cancer": _is_truthy(rec.get("src_cancer", False)),
                    "src_adjacent_to_tumor": _is_truthy(rec.get("src_adjacent_to_tumor", False)),
                    "src_activated_apc": _is_truthy(rec.get("src_activated_apc", False)),
                    "src_healthy_tissue": _is_truthy(rec.get("src_healthy_tissue", False)),
                    "src_healthy_thymus": _is_truthy(rec.get("src_healthy_thymus", False)),
                    "src_healthy_reproductive": _is_truthy(
                        rec.get("src_healthy_reproductive", False)
                    ),
                    "src_healthy_reproductive_female": _is_truthy(
                        rec.get("src_healthy_reproductive_female", False)
                    ),
                    "src_healthy_reproductive_male": _is_truthy(
                        rec.get("src_healthy_reproductive_male", False)
                    ),
                    "src_cell_line": _is_truthy(rec.get("src_cell_line", False)),
                    "src_ebv_lcl": _is_truthy(rec.get("src_ebv_lcl", False)),
                    "src_ex_vivo": _is_truthy(rec.get("src_ex_vivo", False)),
                    "pmid": _clean_pmid(rec.get("pmid", "")),
                    "assay_iri": _clean_str(rec.get("assay_iri", "")),
                    "provenance_id": _clean_str(rec.get("provenance_id", "")),
                    "source": _clean_str(rec.get("source", "")),
                    "dataset_version": row_dataset_version,
                }
            )
        if not emitted_for_cand and evidence_scope == "all":
            out_rows.append({**cand, **_empty_attr_row("no_match", NO_MS_MATCH)})

    return _finalize(pd.DataFrame(out_rows))


def summarize_peptide_attribution(
    attributed: pd.DataFrame,
    *,
    group_cols: tuple[str, ...] = ("peptide",),
) -> pd.DataFrame:
    """Summarize observation-level attributed MS evidence to one row per target key (#1015)."""
    summary_cols = [
        *group_cols,
        "ms_evidence_status",
        "ms_attribution_tier",
        "n_ms_observations",
        "n_exact_mhc_observations",
        "ms_exact_mhc_alleles",
        "n_donor_set_observations",
        "ms_donor_set_alleles",
        "ms_predicted_restriction_alleles",
        "ms_class_or_serotype_labels",
        "n_endogenous_observations",
        "n_engineered_antigen_observations",
        "n_monoallelic_observations",
        "n_predicted_restriction_observations",
        "has_predicted_restriction",
        "restriction_evidence_values",
        "mhc_allele_set_completeness_values",
        "mhc_typing_resolution_values",
        "ms_alleles",
        "n_alleles",
        "n_pmids",
        "ms_pmids",
        "ms_in_cancer",
        "ms_in_adjacent_to_tumor",
        "ms_in_activated_apc",
        "ms_in_healthy_tissue",
        "ms_in_vital_organ",
        "n_healthy_vital_organ_observations",
        "ms_vital_organs",
        "ms_in_healthy_thymus",
        "ms_in_healthy_reproductive",
        "ms_in_healthy_reproductive_female",
        "ms_in_healthy_reproductive_male",
        "ms_in_cell_line",
        "ms_in_ebv_lcl",
        "ms_in_ex_vivo",
        "arm_ids",
        "supported_condition_ids",
        "arm_condition_linkages",
        "intervention_types",
        "n_control_arm_observations",
        "n_unperturbed_control_observations",
        "n_perturbed_observations",
        "n_shared_multi_arm_observations",
        "n_ambiguous_arm_observations",
        "is_cedar_mutant",
        "cedar_mutation_raw",
    ]
    if attributed.empty:
        out = pd.DataFrame(columns=summary_cols)
        out.attrs.update(attributed.attrs)
        return out

    def _split_set(series: pd.Series) -> set[str]:
        vals: set[str] = set()
        for item in series:
            text = _clean_str(item)
            if text:
                vals.update(p.strip() for p in text.split(";") if p.strip())
        return vals

    def _all_tokens_perturbed(value: object) -> bool:
        text = _clean_str(value)
        if not text:
            return False
        tokens = [tok.strip() for tok in text.split(";") if tok.strip()]
        return bool(tokens) and all(tok in PERTURBED_INTERVENTION_TYPES for tok in tokens)

    rows: list[dict[str, object]] = []
    for keys, grp in attributed.groupby(list(group_cols), sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))

        matched = grp[grp["ms_evidence_status"].eq("matched")]
        if matched.empty:
            statuses = set(grp["ms_evidence_status"].astype(str))
            status = "not_loaded" if "not_loaded" in statuses else "no_match"
            tier = EVIDENCE_UNAVAILABLE if status == "not_loaded" else NO_MS_MATCH
            rows.append(
                {
                    **key_dict,
                    "ms_evidence_status": status,
                    "ms_attribution_tier": tier,
                    "n_ms_observations": 0,
                    "n_exact_mhc_observations": 0,
                    "ms_exact_mhc_alleles": "",
                    "n_donor_set_observations": 0,
                    "ms_donor_set_alleles": "",
                    "ms_predicted_restriction_alleles": "",
                    "ms_class_or_serotype_labels": "",
                    "n_endogenous_observations": 0,
                    "n_engineered_antigen_observations": 0,
                    "n_monoallelic_observations": 0,
                    "n_predicted_restriction_observations": 0,
                    "has_predicted_restriction": False,
                    "restriction_evidence_values": "",
                    "mhc_allele_set_completeness_values": "",
                    "mhc_typing_resolution_values": "",
                    "ms_alleles": "",
                    "n_alleles": 0,
                    "n_pmids": 0,
                    "ms_pmids": "",
                    "ms_in_cancer": False,
                    "ms_in_adjacent_to_tumor": False,
                    "ms_in_activated_apc": False,
                    "ms_in_healthy_tissue": False,
                    "ms_in_vital_organ": False,
                    "n_healthy_vital_organ_observations": 0,
                    "ms_vital_organs": "",
                    "ms_in_healthy_thymus": False,
                    "ms_in_healthy_reproductive": False,
                    "ms_in_healthy_reproductive_female": False,
                    "ms_in_healthy_reproductive_male": False,
                    "ms_in_cell_line": False,
                    "ms_in_ebv_lcl": False,
                    "ms_in_ex_vivo": False,
                    "arm_ids": "",
                    "supported_condition_ids": "",
                    "arm_condition_linkages": "",
                    "intervention_types": "",
                    "n_control_arm_observations": 0,
                    "n_unperturbed_control_observations": 0,
                    "n_perturbed_observations": 0,
                    "n_shared_multi_arm_observations": 0,
                    "n_ambiguous_arm_observations": 0,
                    "is_cedar_mutant": False,
                    "cedar_mutation_raw": "",
                }
            )
            continue

        from .curation import ENGINEERED_ANTIGEN_MODES

        modes = matched.get("antigen_expression_mode", pd.Series(dtype=str))
        tiers = list(matched["ms_attribution_tier"].astype(str))
        best_tier = min(tiers, key=lambda t: _TIER_RANK.get(t, 999))

        exact_rows = matched[matched["ms_attribution_tier"].eq(EXACT_REQUESTED_MHC)]
        donor_rows = matched[matched["ms_attribution_tier"].eq(DONOR_SET_AMBIGUOUS)]
        pred_rows = matched[matched["ms_attribution_tier"].eq(PREDICTED_RESTRICTION)]
        coarse_rows = matched[matched["ms_attribution_tier"].eq(CLASS_OR_SEROTYPE_ONLY)]

        exact_alleles = _split_set(exact_rows["matched_requested_alleles"])
        donor_alleles = _split_set(donor_rows["matched_requested_alleles"])
        pred_alleles = _split_set(pred_rows["matched_requested_alleles"])
        coarse_labels = _split_set(coarse_rows["mhc_restriction_normalized"])

        all_alleles: set[str] = set()
        for row in matched.itertuples(index=False):
            if row.mhc_resolution in {"exact_allele", "donor_set"}:
                all_alleles.update(
                    p.strip()
                    for p in _clean_str(row.mhc_restriction_normalized).split(";")
                    if p.strip()
                )
            all_alleles.update(
                p.strip() for p in _clean_str(row.donor_set_alleles).split(";") if p.strip()
            )

        pmids_str = _join_unique_numeric(matched["pmid"])
        n_pmids = len(pmids_str.split(";")) if pmids_str else 0

        if "is_vital_organ" in matched.columns and "src_healthy_tissue" in matched.columns:
            healthy_vital = matched[
                matched["src_healthy_tissue"].astype(bool) & matched["is_vital_organ"].astype(bool)
            ]
        else:
            healthy_vital = matched.iloc[:0]
        if "canonical_organ" in healthy_vital.columns:
            vital_organs = sorted(
                {
                    _clean_str(o)
                    for o in healthy_vital["canonical_organ"]
                    if _clean_str(o) and _clean_str(o) != "unspecified"
                }
            )
        else:
            vital_organs = []

        if "epitope_mutation_raw" in matched.columns:
            cedar_claims = sorted(
                {_clean_str(val) for val in matched["epitope_mutation_raw"] if _clean_str(val)}
            )
            cedar_mutation_raw = ";".join(cedar_claims)
        else:
            cedar_mutation_raw = ""

        if "is_predicted_restriction" in matched.columns:
            n_predicted_obs = int(matched["is_predicted_restriction"].astype(bool).sum())
        else:
            n_predicted_obs = 0

        restriction_ev_vals = (
            ";".join(
                sorted(
                    {_clean_str(val) for val in matched["restriction_evidence"] if _clean_str(val)}
                )
            )
            if "restriction_evidence" in matched.columns
            else ""
        )
        completeness_vals = (
            ";".join(
                sorted(
                    {
                        _clean_str(val)
                        for val in matched["mhc_allele_set_completeness"]
                        if _clean_str(val)
                    }
                )
            )
            if "mhc_allele_set_completeness" in matched.columns
            else ""
        )
        typing_res_vals = (
            ";".join(
                sorted(
                    {_clean_str(val) for val in matched["mhc_typing_resolution"] if _clean_str(val)}
                )
            )
            if "mhc_typing_resolution" in matched.columns
            else ""
        )

        arm_id_vals = _split_set(matched["arm_id"]) if "arm_id" in matched.columns else set()
        supported_cond_vals = set(arm_id_vals)
        if "supported_condition_ids" in matched.columns:
            supported_cond_vals.update(_split_set(matched["supported_condition_ids"]))
        linkage_vals = (
            _split_set(matched["arm_condition_linkage"])
            if "arm_condition_linkage" in matched.columns
            else set()
        )
        intervention_type_vals: set[str] = set()
        if "intervention_types" in matched.columns:
            intervention_type_vals.update(_split_set(matched["intervention_types"]))
        if "intervention_type" in matched.columns:
            intervention_type_vals.update(_split_set(matched["intervention_type"]))

        n_control_arm_obs = (
            int(matched["is_control_arm"].fillna(False).astype(bool).sum())
            if "is_control_arm" in matched.columns
            else 0
        )
        profiled_clean = (
            matched["profiled"].astype("string").fillna("").str.strip().str.lower()
            if "profiled" in matched.columns
            else pd.Series("", index=matched.index, dtype="string")
        )
        modes_clean = (
            matched["antigen_expression_mode"].astype("string").fillna("").str.strip()
            if "antigen_expression_mode" in matched.columns
            else pd.Series("", index=matched.index, dtype="string")
        )
        if "intervention_type" in matched.columns:
            itype_clean = matched["intervention_type"].astype("string").fillna("").str.strip()
            unperturbed_ctrl_mask = (
                itype_clean.eq("unperturbed_control")
                & ~profiled_clean.eq("false")
                & ~modes_clean.isin(ENGINEERED_ANTIGEN_MODES)
            )
            n_unperturbed_ctrl_obs = int(unperturbed_ctrl_mask.sum())
            ambig_itype_mask = itype_clean.isin({"mixed", "unresolved"})
        else:
            itype_clean = pd.Series("", index=matched.index, dtype="string")
            n_unperturbed_ctrl_obs = 0
            ambig_itype_mask = pd.Series(False, index=matched.index)

        if "intervention_types" in matched.columns:
            all_perturbed_itypes_mask = pd.Series(
                [_all_tokens_perturbed(val) for val in matched["intervention_types"]],
                index=matched.index,
                dtype=bool,
            )
        else:
            all_perturbed_itypes_mask = pd.Series(False, index=matched.index, dtype=bool)
        # Count rows whose scalar intervention_type is perturbed, plus shared_multi_arm
        # rows whose member arms are unanimously perturbed across distinct intervention
        # classes (scalar intervention_type == "", all intervention_types tokens perturbed)
        # (#1611).
        perturbed_mask = itype_clean.isin(PERTURBED_INTERVENTION_TYPES) | (
            itype_clean.eq("") & all_perturbed_itypes_mask
        )
        n_perturbed_obs = int(perturbed_mask.sum())

        if "arm_condition_linkage" in matched.columns:
            link_clean = matched["arm_condition_linkage"].astype("string").fillna("").str.strip()
            n_shared_multi_arm_obs = int(link_clean.eq("shared_multi_arm").sum())
            ambig_link_mask = (
                link_clean.isin({"multi_arm_ambiguous", "statement_excluded", "unregistered_pmid"})
                & itype_clean.eq("")
                & ~all_perturbed_itypes_mask
            )
            n_ambiguous_arm_obs = int((ambig_link_mask | ambig_itype_mask).sum())
        else:
            n_shared_multi_arm_obs = 0
            n_ambiguous_arm_obs = int(ambig_itype_mask.sum())

        rows.append(
            {
                **key_dict,
                "ms_evidence_status": "matched",
                "ms_attribution_tier": best_tier,
                "n_ms_observations": len(matched),
                "n_exact_mhc_observations": len(exact_rows),
                "ms_exact_mhc_alleles": ";".join(sorted(exact_alleles)),
                "n_donor_set_observations": len(donor_rows),
                "ms_donor_set_alleles": ";".join(sorted(donor_alleles)),
                "ms_predicted_restriction_alleles": ";".join(sorted(pred_alleles)),
                "ms_class_or_serotype_labels": ";".join(sorted(coarse_labels)),
                "n_monoallelic_observations": int(matched["is_monoallelic"].astype(bool).sum())
                if "is_monoallelic" in matched.columns
                else 0,
                "n_predicted_restriction_observations": n_predicted_obs,
                "has_predicted_restriction": bool(n_predicted_obs > 0),
                "restriction_evidence_values": restriction_ev_vals,
                "mhc_allele_set_completeness_values": completeness_vals,
                "mhc_typing_resolution_values": typing_res_vals,
                "ms_alleles": ";".join(sorted(all_alleles)),
                "n_alleles": len(all_alleles),
                "n_endogenous_observations": int(modes.eq("endogenous").sum()),
                "n_engineered_antigen_observations": int(
                    modes.isin(ENGINEERED_ANTIGEN_MODES).sum()
                ),
                "n_pmids": n_pmids,
                "ms_pmids": pmids_str,
                "ms_in_cancer": bool(matched["src_cancer"].astype(bool).any()),
                "ms_in_adjacent_to_tumor": bool(matched["src_adjacent_to_tumor"].astype(bool).any())
                if "src_adjacent_to_tumor" in matched.columns
                else False,
                "ms_in_activated_apc": bool(matched["src_activated_apc"].astype(bool).any())
                if "src_activated_apc" in matched.columns
                else False,
                "ms_in_healthy_tissue": bool(matched["src_healthy_tissue"].astype(bool).any()),
                "ms_in_vital_organ": bool(not healthy_vital.empty),
                "n_healthy_vital_organ_observations": len(healthy_vital),
                "ms_vital_organs": ";".join(vital_organs),
                "ms_in_healthy_thymus": bool(matched["src_healthy_thymus"].astype(bool).any())
                if "src_healthy_thymus" in matched.columns
                else False,
                "ms_in_healthy_reproductive": bool(
                    matched["src_healthy_reproductive"].astype(bool).any()
                ),
                "ms_in_healthy_reproductive_female": bool(
                    matched["src_healthy_reproductive_female"].astype(bool).any()
                )
                if "src_healthy_reproductive_female" in matched.columns
                else False,
                "ms_in_healthy_reproductive_male": bool(
                    matched["src_healthy_reproductive_male"].astype(bool).any()
                )
                if "src_healthy_reproductive_male" in matched.columns
                else False,
                "ms_in_cell_line": bool(matched["src_cell_line"].astype(bool).any()),
                "ms_in_ebv_lcl": bool(matched["src_ebv_lcl"].astype(bool).any())
                if "src_ebv_lcl" in matched.columns
                else False,
                "ms_in_ex_vivo": bool(matched["src_ex_vivo"].astype(bool).any()),
                "arm_ids": ";".join(sorted(arm_id_vals)),
                "supported_condition_ids": ";".join(sorted(supported_cond_vals)),
                "arm_condition_linkages": ";".join(sorted(linkage_vals)),
                "intervention_types": ";".join(sorted(intervention_type_vals)),
                "n_control_arm_observations": n_control_arm_obs,
                "n_unperturbed_control_observations": n_unperturbed_ctrl_obs,
                "n_perturbed_observations": n_perturbed_obs,
                "n_shared_multi_arm_observations": n_shared_multi_arm_obs,
                "n_ambiguous_arm_observations": n_ambiguous_arm_obs,
                "is_cedar_mutant": bool(cedar_mutation_raw),
                "cedar_mutation_raw": cedar_mutation_raw,
            }
        )

    out = pd.DataFrame(rows, columns=summary_cols)
    out.attrs.update(attributed.attrs)
    return out
