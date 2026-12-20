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

"""Compact bundle dimension tables, modality narrowing, and canonical allele-set helpers (#990, #992).

Provides:

- ``samples.parquet`` — lightweight (<1 MB) cohort/sample index keyed by
  deterministic ``sample_id``, carrying repeated study/sample metadata and
  precomputed peptide/flank counts.
- ``alleles.parquet`` — lightweight (<100 KB) per-allele dimension table keyed
  by canonical ``mhcgnomes`` allele string with class, species, gene,
  resolution, ``mhcseqs`` accessioned status, and modality peptide/study counts.
- Canonical ``mhc_allele_set`` serialization contract: sorted, deduplicated
  canonical ``mhcgnomes`` strings joined by ``";"`` (chosen over Parquet
  ``list<string>`` to preserve pandas hashability in ``groupby`` /
  ``drop_duplicates`` and Parquet row-group min/max predicate pushdown).
- Modality-specific column narrowing and row-group sorting constants used by
  :mod:`hitlist.builder`.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, SupportsInt

import numpy as np
import pandas as pd

from .conditions import ARM_SPECIFIC_CONDITION_COLUMNS, CONDITION_COLUMNS
from .dataset import bundle_path, dataset_path, dataset_snapshot
from .downloads import data_dir
from .ligand_types import single_chain_exclusion_mask
from .parquet_io import atomic_write_parquet
from .species_contexts import (
    ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS,
    SPECIES_CONTEXT_COLUMNS,
)

#: Single documented canonical delimiter for ``mhc_allele_set`` across all bundle tables (#992).
ALLELE_SET_DELIMITER: str = ";"

#: Row-group sort key for fast Parquet predicate pushdown (#990).
MODALITY_SORT_COLUMNS: tuple[str, ...] = (
    "mhc_class",
    "mhc_species",
    "mhc_allele_set",
    "peptide",
)

#: Default Parquet row-group size for sorted modality tables (#990).
MODALITY_ROW_GROUP_SIZE: int = 250_000

#: Binding-only columns elided from ``observations.parquet`` when empty/NA/False (#990).
BINDING_ONLY_COLUMNS: tuple[str, ...] = (
    "quantitative_measurement",
    "quantitative_value",
    "measurement_units",
    "measurement_inequality",
    "is_binding_assay",
)

#: MS-only columns elided from ``binding.parquet`` when empty/NA/False (#990).
#: Note: ``is_binding_assay`` is deliberately retained on ``binding.parquet``
#: because ``hitlist.assays.assay_expression`` reads it for legacy heuristics.
MS_ONLY_COLUMNS: tuple[str, ...] = (
    "ms_outcome_status",
    "ms_confidence_tier",
    "ms_id_evidence",
    "ms_psm_count",
    "ms_qvalue",
    "ms_pep",
    "ms_confidence_source",
    "is_potential_contaminant",
    "contaminant_basis",
    "ptm_category",
    "attributed_sample_label",
    "peptide_modifications_raw",
    "has_ptm_raw",
    "peptidoform_review_status",
    "peptidoform_evidence",
    "supplementary_file",
    "antigen_processing_comments",
    "is_ms_observation",
    "src_adjacent_to_tumor",
    "src_activated_apc",
    "src_healthy_tissue",
    "src_healthy_thymus",
    "src_healthy_reproductive",
    "src_healthy_reproductive_female",
    "src_healthy_reproductive_male",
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
)

#: Sample/cohort grouping columns used to construct deterministic ``sample_id`` values.
SAMPLE_KEY_COLUMNS: tuple[str, ...] = (
    "pmid",
    "source",
    "mhc_class",
    "mhc_species",
    "mhc_allele_set",
    "cell_line_name",
    "cell_type",
    "source_tissue",
    "disease",
    "attributed_sample_label",
)

SRC_FLAG_COLUMNS: tuple[str, ...] = (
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
)

#: Curated condition, perturbation, APM, and species-context columns stored on ``samples.parquet``.
SAMPLE_CONDITION_COLUMNS: tuple[str, ...] = (
    "sample_label",
    "sample_group",
    "condition",
    "perturbation",
    "condition_category",
    "is_control_arm",
    "sample_attribution",
    "apm_perturbed",
    "apm_genes_perturbed",
    "study_apm_perturbed",
    "study_apm_genes",
    "quantification_method",
    "instrument",
    "instrument_type",
    "instrument_family",
    "ms1_resolution_tier",
    "fragmentation",
    "acquisition_mode",
    "ion_mobility_mode",
    "faims_cv_voltages",
    "prep_protocol",
    "ip_antibody",
    "labeling",
    "search_engine",
    "search_engine_family",
    "search_mode",
    "search_modifications",
    "alkylation_state",
    "fdr",
    "fdr_min_pct",
    "fdr_max_pct",
    "fdr_tier",
    "fdr_level",
    "proteomics_accessions",
    "search_database_scope",
    "genomics_accessions",
    "supported_condition_ids",
    "excluded_condition_ids",
    *CONDITION_COLUMNS,
    *SPECIES_CONTEXT_COLUMNS,
)

#: Cross-modality and anatomical/species context columns stored on ``samples.parquet``.
SAMPLE_CONTEXT_EXTRA_COLUMNS: tuple[str, ...] = (
    "study_id",
    "species_taxon_id",
    "canonical_organ",
    "is_vital_organ",
    "host_species",
    "is_chimeric_mhc_host",
    "process_type",
    "in_vitro_process_type",
    "line_key",
    "expression_match_tier",
    "expression_backend",
    "expression_parent_key",
    "has_line_expression",
    "has_bulk_proteomics",
    "mhc_locus_set",
    "mhc_typing_resolution",
    "mhc_allele_set_completeness",
    "allele_pairing_status",
    "has_predicted_restriction",
    "n_class_label_implausible_rows",
    "class_label_implausible_fraction",
    "n_ptm_rows",
    "n_ptm_unknown_rows",
    "n_contaminant_flagged_rows",
)

_SAMPLE_CONDITION_BOOL_COLUMNS: frozenset[str] = frozenset({"study_apm_perturbed"})
_SAMPLE_CONDITION_FLOAT_COLUMNS: frozenset[str] = frozenset({"fdr_min_pct", "fdr_max_pct"})
_SAMPLE_CONDITION_UNKNOWN_DEFAULT_COLUMNS: frozenset[str] = frozenset(
    {
        "ms1_resolution_tier",
        "instrument_family",
        "prep_protocol",
        "search_mode",
        "search_engine_family",
        "alkylation_state",
        "ion_mobility_mode",
        "fdr_tier",
        "fdr_level",
    }
)
_SAMPLE_CONSENSUS_CLEAR_COLUMNS: frozenset[str] = frozenset(
    {
        *ARM_SPECIFIC_CONDITION_COLUMNS,
        *ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS,
    }
)
_ALNUM_LINE_RE = re.compile(r"[^a-z0-9]+")

_CANONICAL_PEPTIDE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_SPLIT_ALLELE_RE = re.compile(r"[;,|]")


def parse_allele_set(raw: object) -> tuple[str, ...]:
    """Parse a canonical ``;``-delimited ``mhc_allele_set`` (or list/tuple) into sorted unique tokens."""
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set, frozenset, np.ndarray)):
        tokens = [str(item).strip() for item in raw if item is not None and str(item).strip()]
        return tuple(sorted(set(tokens)))
    try:
        if pd.isna(raw):
            return ()
    except (TypeError, ValueError):
        pass
    text = str(raw).strip()
    if not text:
        return ()
    tokens = [tok.strip() for tok in _SPLIT_ALLELE_RE.split(text) if tok.strip()]
    return tuple(sorted(set(tokens)))


def format_allele_set(alleles: Iterable[str]) -> str:
    """Serialize an iterable of allele names into the canonical sorted ``;``-delimited string."""
    cleaned = sorted({str(a).strip() for a in alleles if a is not None and str(a).strip()})
    return ALLELE_SET_DELIMITER.join(cleaned)


def _column_is_vacuous(series: pd.Series) -> bool:
    """True if every value in ``series`` is NA, False (for bool), or empty whitespace string."""
    if series.empty:
        return True
    if series.isna().all():
        return True
    if pd.api.types.is_bool_dtype(series):
        return bool((~series.fillna(False)).all())
    if (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
        or series.dtype == object
    ):
        return bool(series.astype("string").fillna("").str.strip().eq("").all())
    return False


def narrow_modality_frame(df: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Drop cross-modality columns that are vacuous for ``modality`` (``"ms"`` or ``"binding"``) (#990).

    Never drops a column that contains non-empty / non-False values, so
    unexpected real evidence is never silently lost.
    """
    if modality == "ms":
        candidates = BINDING_ONLY_COLUMNS
    elif modality == "binding":
        candidates = MS_ONLY_COLUMNS
    else:
        raise ValueError(f"Unsupported modality for narrowing: {modality!r}")
    to_drop = [col for col in candidates if col in df.columns and _column_is_vacuous(df[col])]
    if modality == "ms" and {"serotype", "serotypes"} <= set(df):
        primary = df["serotypes"].astype("string").str.extract(r"^([^;]*)", expand=False)
        if primary.equals(df["serotype"].astype("string")):
            to_drop.append("serotype")
    if not to_drop:
        return df
    return df.drop(columns=to_drop)


_CEDAR_REF_ID_RE = re.compile(r"^https?://cedar\.iedb\.org/reference/(\d+)/?$", re.IGNORECASE)


def _canonical_null_pmid_reference_key(
    ref_iri: str = "",
    submission_id: str = "",
    source: str = "",
) -> str:
    """Return a stable source-qualified reference key when ``pmid`` is absent (#1189)."""
    ref_clean = str(ref_iri or "").strip()
    if ref_clean:
        cedar_m = _CEDAR_REF_ID_RE.match(ref_clean)
        if cedar_m:
            return f"cedar_ref:{cedar_m.group(1)}"
        from .binding_assay_context import _canonical_study_id_from_ref

        return _canonical_study_id_from_ref(ref_clean)
    sub_clean = str(submission_id or "").strip()
    if sub_clean:
        src_clean = str(source or "").strip().lower()
        prefix = "cedar_submission" if src_clean == "cedar" else "iedb_submission"
        return f"{prefix}:{sub_clean}"
    return ""


def _null_pmid_reference_key_series(obs: pd.DataFrame, pmid_str: pd.Series) -> pd.Series:
    """Derive per-row source-qualified reference key ONLY for null-PMID rows (#1189).

    Rows with a valid integer PMID always return ``""`` so existing
    ``pmid<N>:<digest>`` sample IDs stay byte-identical.
    """
    n_rows = len(obs)
    if n_rows == 0:
        return pd.Series(dtype="string", index=obs.index)
    missing_pmid = pmid_str.eq("").to_numpy(dtype=bool)
    if not missing_pmid.any():
        return pd.Series("", index=obs.index, dtype="string")

    out = np.full(n_rows, "", dtype=object)
    pos = np.flatnonzero(missing_pmid)
    refs = (
        _str_series(obs, "reference_iri").iloc[pos].to_numpy(dtype=object)
        if "reference_iri" in obs.columns
        else np.full(len(pos), "", dtype=object)
    )
    subs = (
        _str_series(obs, "submission_id").iloc[pos].to_numpy(dtype=object)
        if "submission_id" in obs.columns
        else np.full(len(pos), "", dtype=object)
    )
    srcs = (
        _str_series(obs, "source").iloc[pos].to_numpy(dtype=object)
        if "source" in obs.columns
        else np.full(len(pos), "", dtype=object)
    )
    cache: dict[tuple[str, str, str], str] = {}
    resolved = np.empty(len(pos), dtype=object)
    for i, (r, s, src) in enumerate(zip(refs, subs, srcs, strict=False)):
        key = (str(r), str(s), str(src))
        val = cache.get(key)
        if val is None:
            val = _canonical_null_pmid_reference_key(*key)
            cache[key] = val
        resolved[i] = val
    out[pos] = resolved
    return pd.Series(out, index=obs.index, dtype="string")


def derive_sample_id(
    pmid: object,
    source: str = "",
    mhc_class: str = "",
    mhc_species: str = "",
    mhc_allele_set: str = "",
    cell_line_name: str = "",
    cell_type: str = "",
    source_tissue: str = "",
    disease: str = "",
    attributed_sample_label: str = "",
    *,
    condition_id: str = "",
    reference_key: str = "",
) -> str:
    """Compute a deterministic cohort/sample ID from the canonical sample key tuple.

    When ``condition_id`` is empty (uncurated or arm-ambiguous observations),
    the digest hashes only :data:`SAMPLE_KEY_COLUMNS` for byte-identical
    backward compatibility. When ``condition_id`` identifies a resolved curated
    arm, it is included so distinct experimental arms sharing identical
    ``SAMPLE_KEY_COLUMNS`` receive distinct ``sample_id`` values. When ``pmid``
    is absent and ``reference_key`` carries a source-qualified reference ID
    (e.g. ``iedb_ref:1027271`` or ``iedb_submission:1000565``), it is included
    so unrelated null-PMID submissions never collide (#1189).
    """
    pmid_str = ""
    if pmid is not None:
        try:
            if not pd.isna(pmid):
                pmid_str = (
                    str(int(pmid)) if isinstance(pmid, (SupportsInt, str)) else str(pmid).strip()
                )
        except (TypeError, ValueError):
            pmid_str = str(pmid).strip()
    parts: tuple[str, ...] = (
        pmid_str,
        str(source or "").strip(),
        str(mhc_class or "").strip(),
        str(mhc_species or "").strip(),
        str(mhc_allele_set or "").strip(),
        str(cell_line_name or "").strip(),
        str(cell_type or "").strip(),
        str(source_tissue or "").strip(),
        str(disease or "").strip(),
        str(attributed_sample_label or "").strip(),
    )
    ref_str = str(reference_key or "").strip() if not pmid_str else ""
    if ref_str:
        parts = (*parts, f"reference_key={ref_str}")
    cond_str = str(condition_id or "").strip()
    if cond_str:
        parts = (*parts, cond_str)
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    prefix = f"pmid{pmid_str}" if pmid_str else "unpub"
    return f"{prefix}:{digest}"


def _compute_sample_ids_with_patterns(
    obs: pd.DataFrame,
    *,
    include_curated_conditions: bool = True,
    _precomputed_patterns: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> tuple[pd.Series, pd.Series, pd.DataFrame, np.ndarray]:
    """Compute deterministic ``sample_id`` values and curated condition patterns once."""
    if obs.empty:
        empty_str = pd.Series(dtype="string", index=obs.index)
        return empty_str, empty_str, pd.DataFrame(), np.empty(0, dtype=np.int32)

    if include_curated_conditions:
        if _precomputed_patterns is not None:
            patterns_df, pattern_codes = _precomputed_patterns
        else:
            from .export import attribute_observation_condition_patterns

            patterns_df, pattern_codes = attribute_observation_condition_patterns(obs)
        if not patterns_df.empty and "condition_id" in patterns_df.columns:
            pat_cond = (
                patterns_df["condition_id"]
                .astype("string")
                .fillna("")
                .str.strip()
                .to_numpy(dtype=object)
            )
            cond_arr = pat_cond[pattern_codes]
            cond_series = pd.Series(cond_arr, index=obs.index, dtype="string")
        else:
            cond_series = pd.Series("", index=obs.index, dtype="string")
    else:
        patterns_df = pd.DataFrame()
        pattern_codes = np.empty(0, dtype=np.int32)
        cond_series = pd.Series("", index=obs.index, dtype="string")

    key_df = pd.DataFrame(index=obs.index)
    if "pmid" in obs.columns:
        pmid_num = pd.to_numeric(obs["pmid"], errors="coerce").astype("Int64")
    else:
        pmid_num = pd.Series(pd.NA, index=obs.index, dtype="Int64")
    key_df["pmid"] = pmid_num.astype("string").fillna("")
    for col in SAMPLE_KEY_COLUMNS[1:]:
        key_df[col] = _str_series(obs, col)
    key_df["_reference_key"] = _null_pmid_reference_key_series(obs, key_df["pmid"])
    key_df["_condition_id"] = cond_series

    key_cols = [*SAMPLE_KEY_COLUMNS, "_reference_key", "_condition_id"]
    grp_codes = (
        key_df.groupby(key_cols, sort=False, dropna=False, observed=True)
        .ngroup()
        .to_numpy(dtype=np.int32)
    )
    _, first_pos = np.unique(grp_codes, return_index=True)
    unique_keys = key_df.iloc[first_pos]
    unique_sids = np.array(
        [
            derive_sample_id(*row[:-2], reference_key=row[-2], condition_id=row[-1])
            for row in unique_keys.itertuples(index=False, name=None)
        ],
        dtype=object,
    )
    sample_ids = pd.Series(unique_sids[grp_codes], index=obs.index, dtype="string")
    return sample_ids, cond_series, patterns_df, pattern_codes


def compute_sample_ids(
    obs: pd.DataFrame,
    *,
    condition_ids: pd.Series | None = None,
    include_curated_conditions: bool = True,
) -> pd.Series:
    """Compute deterministic ``sample_id`` values aligned with ``samples.parquet``."""
    if obs.empty:
        return pd.Series(dtype="string", index=obs.index)
    if condition_ids is None:
        sample_ids, _, _, _ = _compute_sample_ids_with_patterns(
            obs,
            include_curated_conditions=include_curated_conditions,
        )
        return sample_ids

    key_df = pd.DataFrame(index=obs.index)
    if "pmid" in obs.columns:
        pmid_num = pd.to_numeric(obs["pmid"], errors="coerce").astype("Int64")
    else:
        pmid_num = pd.Series(pd.NA, index=obs.index, dtype="Int64")
    key_df["pmid"] = pmid_num.astype("string").fillna("")
    for col in SAMPLE_KEY_COLUMNS[1:]:
        key_df[col] = _str_series(obs, col)
    key_df["_reference_key"] = _null_pmid_reference_key_series(obs, key_df["pmid"])
    key_df["_condition_id"] = condition_ids.astype("string").fillna("").str.strip()

    key_cols = [*SAMPLE_KEY_COLUMNS, "_reference_key", "_condition_id"]
    grp_codes = (
        key_df.groupby(key_cols, sort=False, dropna=False, observed=True)
        .ngroup()
        .to_numpy(dtype=np.int32)
    )
    _, first_pos = np.unique(grp_codes, return_index=True)
    unique_keys = key_df.iloc[first_pos]
    unique_sids = np.array(
        [
            derive_sample_id(*row[:-2], reference_key=row[-2], condition_id=row[-1])
            for row in unique_keys.itertuples(index=False, name=None)
        ],
        dtype=object,
    )
    return pd.Series(unique_sids[grp_codes], index=obs.index, dtype="string")


def _str_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    s = df[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = s.cat.categories.astype("string").str.strip()
        if not cats.has_duplicates:
            out = s.cat.rename_categories(cats.tolist())
            if out.isna().any():
                if "" not in out.cat.categories:
                    out = out.cat.add_categories([""])
                out = out.fillna("")
            return out
    return s.astype("string").fillna("").str.strip()


def _bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    return df[col].fillna(False).astype(bool)


def _first_non_empty(series: pd.Series) -> str:
    for val in series:
        if val:
            return str(val)
    return ""


_UNKNOWN_ORGANISM_TOKENS = frozenset({"", "unknown", "unidentified"})


def _clean_species_column(df: pd.DataFrame, col: str) -> pd.Series:
    cand = df[col].astype("string").fillna("").str.strip()
    return cand.mask(cand.str.lower().isin(_UNKNOWN_ORGANISM_TOKENS), "")


def _encode_str_codes(
    s: pd.Series | None,
    n_rows: int,
    *,
    blank_unknown_tokens: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a string/categorical Series to dense int32 codes + stripped unique array (#63)."""
    if s is None:
        return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)

    def _clean_values(idx: pd.Index) -> np.ndarray:
        vals = idx.astype("string").fillna("").str.strip()
        arr = np.asarray(vals, dtype=object)
        if blank_unknown_tokens:
            arr = np.where(vals.str.lower().isin(_UNKNOWN_ORGANISM_TOKENS), "", arr)
        return arr

    if isinstance(s.dtype, pd.CategoricalDtype):
        raw_cats = s.cat.categories
        if len(raw_cats) == 0:
            return np.zeros(len(s), dtype=np.int32), np.array([""], dtype=object)
        clean_cats = _clean_values(raw_cats)
        cat_codes, uniq = pd.factorize(pd.Index(clean_cats, dtype=object), sort=False)
        uniq_arr = np.asarray(uniq, dtype=object)
        raw_codes = s.cat.codes.to_numpy()
        if (raw_codes < 0).any():
            empty_hits = np.flatnonzero(uniq_arr == "")
            if empty_hits.size > 0:
                empty_code = int(empty_hits[0])
            else:
                empty_code = len(uniq_arr)
                uniq_arr = np.append(uniq_arr, "")
            codes = np.where(
                raw_codes >= 0,
                cat_codes[np.maximum(raw_codes, 0)],
                empty_code,
            ).astype(np.int32, copy=False)
        else:
            codes = cat_codes[raw_codes].astype(np.int32, copy=False)
        return codes, uniq_arr

    cleaned = s.astype("string").fillna("").str.strip()
    if blank_unknown_tokens:
        cleaned = cleaned.mask(cleaned.str.lower().isin(_UNKNOWN_ORGANISM_TOKENS), "")
    codes, uniq = pd.factorize(cleaned, sort=False)
    return codes.astype(np.int32, copy=False), np.asarray(uniq, dtype=object)


def _mode_non_empty_by_code(
    group_codes: np.ndarray,
    n_groups: int,
    series_codes: np.ndarray,
    series_uniq: np.ndarray,
) -> np.ndarray:
    """Return the order-invariant mode non-empty string per group (ties broken alphabetically; #1262)."""
    out = np.full(n_groups, "", dtype=object)
    if len(group_codes) == 0 or len(series_uniq) == 0:
        return out
    non_empty_u = np.array([bool(v) for v in series_uniq], dtype=bool)
    if not non_empty_u.any():
        return out
    nz_pos = np.flatnonzero(non_empty_u[series_codes])
    if nz_pos.size == 0:
        return out
    packed = (group_codes[nz_pos].astype(np.uint64) << np.uint64(32)) | series_codes[nz_pos].astype(
        np.uint32
    ).astype(np.uint64)
    uniq_pairs, counts = np.unique(packed, return_counts=True)
    g_arr = (uniq_pairs >> np.uint64(32)).astype(np.int32)
    v_arr = (uniq_pairs & np.uint64(0xFFFFFFFF)).astype(np.int32)
    best_count = np.zeros(n_groups, dtype=np.int64)
    for g, v_idx, cnt in zip(g_arr.tolist(), v_arr.tolist(), counts.tolist(), strict=False):
        val = str(series_uniq[v_idx])
        cur = out[g]
        if cnt > best_count[g] or (cnt == best_count[g] and (not cur or val < cur)):
            best_count[g] = cnt
            out[g] = val
    return out


def _union_delimited_tokens_by_code(
    group_codes: np.ndarray,
    n_groups: int,
    series_codes: np.ndarray,
    series_uniq: np.ndarray,
    *,
    sep: str = ";",
) -> np.ndarray:
    """Return the order-invariant sorted union of ``sep``-delimited tokens per group (#1262)."""
    out = np.full(n_groups, "", dtype=object)
    if len(group_codes) == 0 or len(series_uniq) == 0:
        return out
    non_empty_u = np.array([bool(v) for v in series_uniq], dtype=bool)
    if not non_empty_u.any():
        return out
    nz_pos = np.flatnonzero(non_empty_u[series_codes])
    if nz_pos.size == 0:
        return out
    packed = (group_codes[nz_pos].astype(np.uint64) << np.uint64(32)) | series_codes[nz_pos].astype(
        np.uint32
    ).astype(np.uint64)
    uniq_pairs = np.unique(packed)
    g_arr = (uniq_pairs >> np.uint64(32)).astype(np.int32)
    v_arr = (uniq_pairs & np.uint64(0xFFFFFFFF)).astype(np.int32)
    split_cache: list[tuple[str, ...]] = [
        tuple(tok for part in str(v).split(sep) if (tok := part.strip()))
        for v in series_uniq.tolist()
    ]
    buckets: dict[int, set[str]] = {}
    for g, v_idx in zip(g_arr.tolist(), v_arr.tolist(), strict=False):
        toks = split_cache[v_idx]
        if toks:
            buckets.setdefault(g, set()).update(toks)
    for g, toks_set in buckets.items():
        if toks_set:
            out[g] = sep.join(sorted(toks_set))
    return out


def _host_preferring_proteome_by_code(
    group_codes: np.ndarray,
    n_groups: int,
    prot_codes: np.ndarray,
    prot_uniq: np.ndarray,
    host_species_arr: Sequence[str],
    mhc_species_arr: Sequence[str],
) -> np.ndarray:
    """Resolve an order-invariant sample ``proteome_id``, preferring host/presenting species (#1262).

    When a sample contains observations from only one canonical proteome, returns
    that proteome. When a sample mixes host and pathogen peptides (e.g. human
    cells infected with a bacterial pathogen, PMID 33731925), prefers the
    canonical proteome matching the sample's resolved ``host_species`` (then
    ``mhc_species``) when observed in the sample, and otherwise falls back to
    the deterministic row-count mode with alphabetical tie-breaking.
    """
    out = np.full(n_groups, "", dtype=object)
    if len(group_codes) == 0 or len(prot_uniq) == 0:
        return out
    non_empty_u = np.array([bool(v) for v in prot_uniq], dtype=bool)
    if not non_empty_u.any():
        return out
    nz_pos = np.flatnonzero(non_empty_u[prot_codes])
    if nz_pos.size == 0:
        return out
    packed = (group_codes[nz_pos].astype(np.uint64) << np.uint64(32)) | prot_codes[nz_pos].astype(
        np.uint32
    ).astype(np.uint64)
    uniq_pairs, counts = np.unique(packed, return_counts=True)
    g_arr = (uniq_pairs >> np.uint64(32)).astype(np.int32)
    v_arr = (uniq_pairs & np.uint64(0xFFFFFFFF)).astype(np.int32)

    group_counts: dict[int, dict[str, int]] = {}
    for g, v_idx, cnt in zip(g_arr.tolist(), v_arr.tolist(), counts.tolist(), strict=False):
        val = str(prot_uniq[v_idx])
        bucket = group_counts.setdefault(g, {})
        bucket[val] = bucket.get(val, 0) + cnt

    from .curation import normalize_species
    from .downloads import lookup_proteome

    species_prot_cache: dict[str, str] = {}

    def _canonical_species_proteome(sp_val: str) -> str:
        s = str(sp_val or "").strip()
        if not s:
            return ""
        cached = species_prot_cache.get(s)
        if cached is not None:
            return cached
        norm = normalize_species(s) or s
        try:
            reg = lookup_proteome(norm)
        except Exception:
            reg = None
        res = str(reg.get("canonical_species") or norm) if isinstance(reg, dict) else norm
        species_prot_cache[s] = res
        return res

    for g, p_counts in group_counts.items():
        if len(p_counts) == 1:
            out[g] = next(iter(p_counts))
            continue
        chosen = ""
        for sp_candidate in (host_species_arr[g], mhc_species_arr[g]):
            pref = _canonical_species_proteome(sp_candidate)
            if pref and pref in p_counts:
                chosen = pref
                break
        if not chosen:
            chosen = min(p_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        out[g] = chosen
    return out


def _resolve_row_proteome_species_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(codes, unique_proteome_ids)`` for canonical host/source ``proteome_id`` (#63)."""
    from .curation import normalize_species
    from .downloads import lookup_proteome

    n_rows = len(df)
    if n_rows == 0:
        return np.empty(0, dtype=np.int32), np.array([""], dtype=object)

    cols = ("source_species", "source_organism", "species", "mhc_species")
    present = [col for col in cols if col in df.columns]
    if not present:
        return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)

    col_codes: list[np.ndarray] = []
    col_uniqs: list[np.ndarray] = []
    for col in present:
        c, u = _encode_str_codes(df[col], n_rows, blank_unknown_tokens=True)
        col_codes.append(c)
        col_uniqs.append(u)

    if len(col_codes) == 1:
        grp_codes = col_codes[0]
        n_groups = len(col_uniqs[0])
        first_pos = np.empty(n_groups, dtype=np.int64)
        first_pos[grp_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)
    else:
        mat = np.ascontiguousarray(np.column_stack(col_codes))
        view = mat.view(np.dtype((np.void, mat.shape[1] * 4))).ravel()
        grp_codes_raw, uniq_void = pd.factorize(view, sort=False)
        grp_codes = grp_codes_raw.astype(np.int32, copy=False)
        n_groups = len(uniq_void)
        first_pos = np.empty(n_groups, dtype=np.int64)
        first_pos[grp_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    token_cache: dict[str, tuple[str, str | None]] = {}

    def _resolve_token(val: str) -> tuple[str, str | None]:
        if val in token_cache:
            return token_cache[val]
        norm = normalize_species(val) or val
        try:
            reg = lookup_proteome(norm)
        except Exception:
            reg = None
        registered = str(reg.get("canonical_species") or norm) if isinstance(reg, dict) else None
        token_cache[val] = (norm, registered)
        return norm, registered

    def _resolve_tuple(src_sp: str, src_org: str, sp: str, mhc_sp: str) -> str:
        source_vals = (src_sp, src_org, sp)
        if any(source_vals):
            for val in source_vals:
                if not val:
                    continue
                _, registered = _resolve_token(val)
                if registered:
                    return registered
            for val in (src_sp, sp, src_org):
                if not val:
                    continue
                norm, _ = _resolve_token(val)
                if norm:
                    return norm
            return ""
        if mhc_sp:
            norm, registered = _resolve_token(mhc_sp)
            return registered or norm
        return ""

    col_idx = {col: i for i, col in enumerate(present)}
    u_src_sp = (
        col_uniqs[col_idx["source_species"]][col_codes[col_idx["source_species"]][first_pos]]
        if "source_species" in col_idx
        else np.full(n_groups, "", dtype=object)
    )
    u_src_org = (
        col_uniqs[col_idx["source_organism"]][col_codes[col_idx["source_organism"]][first_pos]]
        if "source_organism" in col_idx
        else np.full(n_groups, "", dtype=object)
    )
    u_sp = (
        col_uniqs[col_idx["species"]][col_codes[col_idx["species"]][first_pos]]
        if "species" in col_idx
        else np.full(n_groups, "", dtype=object)
    )
    u_mhc_sp = (
        col_uniqs[col_idx["mhc_species"]][col_codes[col_idx["mhc_species"]][first_pos]]
        if "mhc_species" in col_idx
        else np.full(n_groups, "", dtype=object)
    )

    resolved_per_group = [
        _resolve_tuple(str(a), str(b), str(c), str(d))
        for a, b, c, d in zip(u_src_sp, u_src_org, u_sp, u_mhc_sp, strict=False)
    ]
    res_codes_g, res_uniq = pd.factorize(pd.Index(resolved_per_group, dtype=object), sort=False)
    return res_codes_g[grp_codes].astype(np.int32, copy=False), np.asarray(res_uniq, dtype=object)


def _resolve_row_proteome_species(df: pd.DataFrame) -> pd.Series:
    """Resolve canonical host/source ``proteome_id`` per row without mutating ``df``.

    Uses ``normalize_species`` followed by ``lookup_proteome`` canonical species
    mapping so subspecies like ``Canis lupus familiaris`` match the exact
    ``proteome`` label (``Canis lupus``) written into ``peptide_mappings.parquet``.
    When ``source_organism`` is an unregistered strain string (e.g.
    ``ZIKV/H.sapiens/Brazil/KU365771/2015``), falls back to species-rank
    ``species`` (e.g. ``Zika virus``) so registered proteomes still resolve (#1000).
    Never falls back to ``mhc_species`` when an explicit source organism/species
    is present.
    """
    if len(df) == 0:
        return pd.Series(dtype="string", index=df.index)
    codes, uniq = _resolve_row_proteome_species_codes(df)
    return pd.Series(uniq[codes], index=df.index, dtype="string")


def _normalize_line_token(value: object) -> str:
    """Normalize a cell-line label to lowercase alphanumerics for bulk-proteomics matching."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return _ALNUM_LINE_RE.sub("", text)


@lru_cache(maxsize=2048)
def _is_chimeric_mhc_host(host_species: str, mhc_species: str) -> bool:
    """True when both host and MHC species resolve to distinct non-nested vertebrate taxa."""
    h = str(host_species or "").strip()
    m = str(mhc_species or "").strip()
    if not h or not m or h == m:
        return False
    import mhcgnomes

    sp_h = mhcgnomes.Species.get(h)
    sp_m = mhcgnomes.Species.get(m)
    if sp_h is None or sp_m is None:
        return False
    if sp_h == sp_m:
        return False
    return not (sp_h.is_ancestor_of(sp_m) or sp_m.is_ancestor_of(sp_h))


def _resolve_row_host_species_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(codes, unique_host_species)`` normalized from ``host`` / ``host_organism`` (#63)."""
    from .curation import normalize_species
    from .mhc_genotypes import infer_host_species

    n_rows = len(df)
    col = (
        "host"
        if "host" in df.columns
        else ("host_organism" if "host_organism" in df.columns else None)
    )
    if col is None or n_rows == 0:
        return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)
    raw_codes, raw_uniq = _encode_str_codes(df[col], n_rows)
    resolved_uniq = np.empty(len(raw_uniq), dtype=object)
    for idx, val in enumerate(raw_uniq):
        text = str(val or "").strip()
        if not text or text.lower() in _UNKNOWN_ORGANISM_TOKENS:
            resolved_uniq[idx] = ""
            continue
        inferred = infer_host_species(text)
        if inferred:
            resolved_uniq[idx] = inferred
            continue
        norm = normalize_species(text)
        resolved_uniq[idx] = "" if not norm or norm.lower() in _UNKNOWN_ORGANISM_TOKENS else norm
    return raw_codes, resolved_uniq


def _resolve_row_host_species(df: pd.DataFrame) -> pd.Series:
    """Normalize per-row host species from ``host`` / ``host_organism`` without mutating ``df``."""
    if df.empty:
        return pd.Series("", index=df.index, dtype="string")
    codes, uniq = _resolve_row_host_species_codes(df)
    return pd.Series(uniq[codes], index=df.index, dtype="string")


def _bulk_proteomics_lookup(
    bulk_proteomics: pd.DataFrame | None,
) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    """Build normalized ``(line_token, species)`` and ``line_token`` sets from ``bulk_proteomics``."""
    if bulk_proteomics is None or bulk_proteomics.empty:
        return frozenset(), frozenset()
    from .curation import normalize_species

    line_col = (
        "cell_line_name"
        if "cell_line_name" in bulk_proteomics.columns
        else ("cell_line" if "cell_line" in bulk_proteomics.columns else None)
    )
    if line_col is None:
        return frozenset(), frozenset()
    lines = _str_series(bulk_proteomics, line_col)
    if "species" in bulk_proteomics.columns:
        species = _str_series(bulk_proteomics, "species")
        pairs_df = pd.DataFrame({"line": lines, "species": species}).drop_duplicates()
    else:
        pairs_df = pd.DataFrame({"line": lines, "species": ""}).drop_duplicates()

    with_species: set[tuple[str, str]] = set()
    any_species: set[str] = set()
    for line_val, sp_val in pairs_df.itertuples(index=False, name=None):
        tok = _normalize_line_token(line_val)
        if not tok:
            continue
        any_species.add(tok)
        norm_sp = normalize_species(str(sp_val or "").strip()) if sp_val else ""
        if norm_sp:
            with_species.add((tok, norm_sp))
    return frozenset(with_species), frozenset(any_species)


def _consensus_condition_record(
    pattern_rows: Sequence[Mapping[Any, Any]],
) -> dict[str, Any]:
    """Combine attributed condition metadata across patterns sharing one ``sample_id``."""

    def _default_val(col: str) -> object:
        if col in _SAMPLE_CONDITION_BOOL_COLUMNS:
            return False
        if col in _SAMPLE_CONDITION_FLOAT_COLUMNS:
            return np.nan
        if col in _SAMPLE_CONDITION_UNKNOWN_DEFAULT_COLUMNS:
            return "unknown"
        return ""

    if not pattern_rows:
        return {col: _default_val(col) for col in SAMPLE_CONDITION_COLUMNS}
    if len(pattern_rows) == 1:
        row = pattern_rows[0]
        out: dict[str, object] = {}
        for col in SAMPLE_CONDITION_COLUMNS:
            val = row.get(col, _default_val(col))
            if col in _SAMPLE_CONDITION_BOOL_COLUMNS:
                out[col] = bool(val) if not pd.isna(val) else False
            elif col in _SAMPLE_CONDITION_FLOAT_COLUMNS:
                try:
                    fval = float(val)
                    out[col] = np.nan if np.isnan(fval) else fval
                except (TypeError, ValueError):
                    out[col] = np.nan
            else:
                text = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val)
                if not text and col in _SAMPLE_CONDITION_UNKNOWN_DEFAULT_COLUMNS:
                    text = "unknown"
                out[col] = text
        return out

    out = {}
    any_arm_disagreement = False
    for col in SAMPLE_CONDITION_COLUMNS:
        if col in _SAMPLE_CONDITION_BOOL_COLUMNS:
            vals = {bool(r.get(col, False)) for r in pattern_rows}
            out[col] = (
                any(vals)
                if col == "study_apm_perturbed"
                else (next(iter(vals)) if len(vals) == 1 else False)
            )
            continue
        if col in _SAMPLE_CONDITION_FLOAT_COLUMNS:
            fvals: set[float] = set()
            has_na = False
            for r in pattern_rows:
                raw_v = r.get(col, np.nan)
                try:
                    fv = float(raw_v)
                except (TypeError, ValueError):
                    fv = np.nan
                if np.isnan(fv):
                    has_na = True
                else:
                    fvals.add(fv)
            if len(fvals) == 1 and not has_na:
                out[col] = next(iter(fvals))
            else:
                out[col] = np.nan
                if len(fvals) > 1 or (fvals and has_na):
                    any_arm_disagreement = True
            continue
        vals_str = {
            ("unknown" if col in _SAMPLE_CONDITION_UNKNOWN_DEFAULT_COLUMNS else "")
            if (val := r.get(col)) is None
            or (isinstance(val, float) and np.isnan(val))
            or str(val) == ""
            else str(val)
            for r in pattern_rows
        }
        if len(vals_str) == 1:
            out[col] = next(iter(vals_str))
        else:
            out[col] = _default_val(col)
            if col != "sample_attribution":
                any_arm_disagreement = True

    if any_arm_disagreement:
        for col in _SAMPLE_CONSENSUS_CLEAR_COLUMNS:
            if col in out:
                out[col] = ""
        if not out.get("sample_attribution"):
            out["sample_attribution"] = (
                "group_ambiguous" if out.get("sample_group") else "pmid_ambiguous"
            )
    return out


def build_samples_table(
    obs: pd.DataFrame,
    *,
    primary_flanks: pd.DataFrame | None = None,
    bulk_proteomics: pd.DataFrame | None = None,
    line_expression: pd.DataFrame | None = None,
    include_curated_conditions: bool = True,
    _precomputed_attribution: tuple[pd.Series, pd.Series, pd.DataFrame, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Build the compact cohort/sample index table (``samples.parquet``) from MS observations (#990).

    One row per unique ``(*SAMPLE_KEY_COLUMNS, condition_id)`` cohort/arm,
    carrying study/sample metadata, ``src_*`` flags, curated experimental
    condition/perturbation/APM/species-context fields, anatomical organ and
    host-species context, expression/bulk-proteomics availability, resolved
    ``proteome_id``, and explicit-unit peptide and flank counts.
    """
    base_cols = [
        "sample_id",
        "pmid",
        "reference_title",
        "source",
        "mhc_species",
        "mhc_class",
        "mhc_allele_set",
        "is_monoallelic",
        "cell_line_name",
        "cell_type",
        "source_tissue",
        "disease",
        "attributed_sample_label",
        *SRC_FLAG_COLUMNS,
        "antigen_expression_mode",
        "proteome_id",
        "n_rows",
        "n_unique_peptides",
        "n_clean_peptides",
        "n_mapped_peptides",
        "n_flanked_peptides",
        "flank_coverage",
        *SAMPLE_CONDITION_COLUMNS,
        *SAMPLE_CONTEXT_EXTRA_COLUMNS,
    ]
    if obs.empty:
        empty = pd.DataFrame(columns=base_cols)
        for col in _SAMPLE_CONDITION_BOOL_COLUMNS | {
            "is_monoallelic",
            *SRC_FLAG_COLUMNS,
            "is_vital_organ",
            "is_chimeric_mhc_host",
            "has_line_expression",
            "has_bulk_proteomics",
            "has_predicted_restriction",
        }:
            empty[col] = empty[col].astype(bool)
        empty["pmid"] = empty["pmid"].astype("Int64")
        empty["species_taxon_id"] = empty["species_taxon_id"].astype("Int64")
        empty["expression_match_tier"] = empty["expression_match_tier"].astype("int64")
        for col in (
            "n_rows",
            "n_unique_peptides",
            "n_clean_peptides",
            "n_mapped_peptides",
            "n_flanked_peptides",
            "n_class_label_implausible_rows",
            "n_ptm_rows",
            "n_ptm_unknown_rows",
            "n_contaminant_flagged_rows",
        ):
            empty[col] = empty[col].astype("int64")
        empty["flank_coverage"] = empty["flank_coverage"].astype("float64")
        empty["class_label_implausible_fraction"] = empty[
            "class_label_implausible_fraction"
        ].astype("float64")
        for col in _SAMPLE_CONDITION_FLOAT_COLUMNS:
            empty[col] = empty[col].astype("float64")
        return empty

    if _precomputed_attribution is not None:
        sample_ids, cond_series, patterns_df, pattern_codes = _precomputed_attribution
    else:
        sample_ids, cond_series, patterns_df, pattern_codes = _compute_sample_ids_with_patterns(
            obs,
            include_curated_conditions=include_curated_conditions,
        )

    n_rows = len(obs)
    if "pmid" in obs.columns:
        pmid_series = pd.to_numeric(obs["pmid"], errors="coerce").astype("Int64")
    else:
        pmid_series = pd.Series(pd.NA, index=obs.index, dtype="Int64")

    sid_codes_raw, sid_uniq = pd.factorize(sample_ids.astype("string"), sort=False)
    sid_codes = sid_codes_raw.astype(np.int32, copy=False)
    n_samples = len(sid_uniq)
    first_pos = np.empty(n_samples, dtype=np.int64)
    first_pos[sid_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    cond_codes, cond_uniq = _encode_str_codes(cond_series, n_rows)
    pmid_str_series = pmid_series.astype("string").fillna("")
    ref_key_series = _null_pmid_reference_key_series(obs, pmid_str_series)
    pmid_first = pmid_str_series.iloc[first_pos].to_numpy(dtype=object)
    ref_key_first = ref_key_series.iloc[first_pos].to_numpy(dtype=object)
    grouped_data: dict[str, object] = {
        "_pmid_key": pmid_first,
        "sample_id": np.asarray(sid_uniq, dtype=object),
        "pmid": pmid_series.iloc[first_pos].to_numpy(),
        "_condition_id": cond_uniq[cond_codes[first_pos]],
    }
    key_col_codes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for col in SAMPLE_KEY_COLUMNS[1:]:
        c_codes, c_uniq = _encode_str_codes(obs[col] if col in obs.columns else None, n_rows)
        key_col_codes[col] = (c_codes, c_uniq)
        grouped_data[col] = c_uniq[c_codes[first_pos]]

    src_first = grouped_data["source"]
    grouped_data["study_id"] = np.array(
        [
            f"pmid:{p}" if p else (rk if rk else (f"source:{s}" if s else "unknown_study"))
            for p, rk, s in zip(
                pmid_first.tolist(),
                ref_key_first.tolist(),
                np.asarray(src_first, dtype=object).tolist(),
                strict=False,
            )
        ],
        dtype=object,
    )

    mode_codes, mode_uniq = _encode_str_codes(
        obs["antigen_expression_mode"] if "antigen_expression_mode" in obs.columns else None,
        n_rows,
    )
    mode_uniq_filled = np.where(mode_uniq == "", "unknown", mode_uniq)
    mode_first_code = mode_codes[first_pos]
    mode_disagree = (
        np.bincount(
            sid_codes,
            weights=(mode_codes != mode_first_code[sid_codes]).astype(np.int8),
            minlength=n_samples,
        )
        > 0
    )
    mode_out = mode_uniq_filled[mode_first_code].copy()
    mode_out[mode_disagree] = "unknown"
    grouped_data["antigen_expression_mode"] = mode_out

    # Project host ``process_type`` and ``in_vitro_process_type`` onto samples
    # ONLY when every row in the sample agrees on one non-empty value; mixed or
    # partially blank samples stay ``""`` so host "No immunization" never masks
    # an in vitro exposure stage and heterogeneous in vitro rows are never
    # collapsed to an arbitrary scalar (#1198, #1384).
    for stage_col in ("process_type", "in_vitro_process_type"):
        st_codes, st_uniq = _encode_str_codes(
            obs[stage_col] if stage_col in obs.columns else None, n_rows
        )
        st_first = st_codes[first_pos]
        st_disagree = (
            np.bincount(
                sid_codes,
                weights=(st_codes != st_first[sid_codes]).astype(np.int8),
                minlength=n_samples,
            )
            > 0
        )
        st_out = st_uniq[st_first].copy()
        st_out[st_disagree] = ""
        grouped_data[stage_col] = st_out

    ref_codes, ref_uniq = _encode_str_codes(
        obs["reference_title"] if "reference_title" in obs.columns else None, n_rows
    )
    grouped_data["reference_title"] = _mode_non_empty_by_code(
        sid_codes, n_samples, ref_codes, ref_uniq
    )

    prot_codes, prot_uniq = _resolve_row_proteome_species_codes(obs)
    host_codes, host_uniq = _resolve_row_host_species_codes(obs)
    grouped_data["host_species"] = _mode_non_empty_by_code(
        sid_codes, n_samples, host_codes, host_uniq
    )
    grouped_data["proteome_id"] = np.full(n_samples, "", dtype=object)

    for out_col, src_col in (
        ("_sample_mhc_prov", "mhc_allele_provenance"),
        ("_sample_mhc_rest", "mhc_restriction"),
    ):
        c_codes, c_uniq = _encode_str_codes(
            obs[src_col] if src_col in obs.columns else None, n_rows
        )
        grouped_data[out_col] = _mode_non_empty_by_code(sid_codes, n_samples, c_codes, c_uniq)

    for out_col, src_col in (
        ("_sample_serotypes", "serotypes"),
        ("mhc_locus_set", "mhc_locus_set"),
    ):
        c_codes, c_uniq = _encode_str_codes(
            obs[src_col] if src_col in obs.columns else None, n_rows
        )
        grouped_data[out_col] = _union_delimited_tokens_by_code(
            sid_codes, n_samples, c_codes, c_uniq
        )

    if (
        include_curated_conditions
        and not patterns_df.empty
        and len(pattern_codes) == n_rows
        and "mhc_basis" in patterns_df.columns
    ):
        bvals = (
            patterns_df["mhc_basis"].astype("string").fillna("").str.strip().to_numpy(dtype=object)
        )
        grouped_data["_sample_mhc_basis"] = _mode_non_empty_by_code(
            sid_codes, n_samples, pattern_codes.astype(np.int32, copy=False), bvals
        )
    else:
        b_codes, b_uniq = _encode_str_codes(
            obs["mhc_basis"] if "mhc_basis" in obs.columns else None, n_rows
        )
        grouped_data["_sample_mhc_basis"] = _mode_non_empty_by_code(
            sid_codes, n_samples, b_codes, b_uniq
        )

    is_mono_arr = _bool_series(obs, "is_monoallelic").to_numpy(dtype=bool)
    grouped_data["is_monoallelic"] = (
        np.bincount(sid_codes, weights=is_mono_arr.astype(np.int8), minlength=n_samples) > 0
    )
    for flag in SRC_FLAG_COLUMNS:
        flag_arr = _bool_series(obs, flag).to_numpy(dtype=bool)
        grouped_data[flag] = (
            np.bincount(sid_codes, weights=flag_arr.astype(np.int8), minlength=n_samples) > 0
        )

    if "is_predicted_restriction" in obs.columns:
        pred_arr = _bool_series(obs, "is_predicted_restriction").to_numpy(dtype=bool)
    elif "restriction_evidence" in obs.columns:
        ev_codes, ev_uniq = _encode_str_codes(obs["restriction_evidence"], n_rows)
        ev_pred_u = np.array(
            [(low := str(v).lower()) == "predicted" or "prediction" in low for v in ev_uniq],
            dtype=bool,
        )
        pred_arr = ev_pred_u[ev_codes]
    else:
        pred_arr = np.zeros(n_rows, dtype=bool)
    grouped_data["has_predicted_restriction"] = (
        np.bincount(sid_codes, weights=pred_arr.astype(np.int8), minlength=n_samples) > 0
    )

    pep_codes, pep_uniq = _encode_str_codes(
        obs["peptide"] if "peptide" in obs.columns else None, n_rows
    )
    pep_uniq_s = pd.Series(pep_uniq, dtype="string")
    pep_canon_u = pep_uniq_s.str.match(_CANONICAL_PEPTIDE_RE, na=False).to_numpy(dtype=bool)
    clean_mask_arr = (
        pep_canon_u[pep_codes]
        & ~_bool_series(obs, "has_ptm").to_numpy(dtype=bool)
        & ~single_chain_exclusion_mask(obs).to_numpy(dtype=bool)
        & ~_bool_series(obs, "is_potential_contaminant").to_numpy(dtype=bool)
    )

    # Length-vs-class implausibility flag matching hitlist.observations (#182, #201):
    # Class I <=7 or >=18 aa; Class II <=4 or >=45 aa (bare peptide length).
    bare_len_u = (
        pep_uniq_s.str.split(" + ", n=1, regex=False)
        .str[0]
        .str.len()
        .fillna(0)
        .to_numpy(dtype=np.int32)
    )
    bare_len = bare_len_u[pep_codes]
    cls_codes, cls_uniq = key_col_codes["mhc_class"]
    cls_is_i = np.array([v == "I" for v in cls_uniq], dtype=bool)[cls_codes]
    cls_is_ii = np.array([v == "II" for v in cls_uniq], dtype=bool)[cls_codes]
    implausible_arr = (cls_is_i & ((bare_len >= 18) | (bare_len <= 7))) | (
        cls_is_ii & ((bare_len >= 45) | (bare_len <= 4))
    )
    grouped_data["n_class_label_implausible_rows"] = np.bincount(
        sid_codes, weights=implausible_arr.astype(np.int64), minlength=n_samples
    ).astype(np.int64)

    if "ptm_category" in obs.columns:
        ptm_codes, ptm_uniq = _encode_str_codes(obs["ptm_category"], n_rows)
        is_ptm_u = np.array([v not in {"", "none", "unknown"} for v in ptm_uniq], dtype=bool)
        is_unk_u = np.array([v == "unknown" for v in ptm_uniq], dtype=bool)
        is_ptm_arr = is_ptm_u[ptm_codes]
        is_ptm_unk_arr = is_unk_u[ptm_codes]
    elif "has_ptm" in obs.columns:
        hp = obs["has_ptm"].astype("boolean")
        is_ptm_arr = hp.fillna(False).to_numpy(dtype=bool)
        is_ptm_unk_arr = hp.isna().to_numpy(dtype=bool)
    else:
        is_ptm_arr = np.zeros(n_rows, dtype=bool)
        is_ptm_unk_arr = np.zeros(n_rows, dtype=bool)

    grouped_data["n_ptm_rows"] = np.bincount(
        sid_codes, weights=is_ptm_arr.astype(np.int64), minlength=n_samples
    ).astype(np.int64)
    grouped_data["n_ptm_unknown_rows"] = np.bincount(
        sid_codes, weights=is_ptm_unk_arr.astype(np.int64), minlength=n_samples
    ).astype(np.int64)
    contam_arr = _bool_series(obs, "is_potential_contaminant").to_numpy(dtype=bool)
    grouped_data["n_contaminant_flagged_rows"] = np.bincount(
        sid_codes, weights=contam_arr.astype(np.int64), minlength=n_samples
    ).astype(np.int64)
    grouped_data["n_rows"] = np.bincount(sid_codes, minlength=n_samples).astype(np.int64)

    # Deduplicate (sample_code, peptide_code) ONCE via uint64 packing for all peptide counts (#63).
    pair_keys = (sid_codes.astype(np.uint64) << np.uint64(32)) | pep_codes.astype(np.uint64)
    pair_codes_raw, uniq_pair_keys_raw = pd.factorize(pair_keys, sort=False)
    uniq_pair_keys = np.asarray(uniq_pair_keys_raw, dtype=np.uint64)
    pair_codes = pair_codes_raw.astype(np.int64, copy=False)
    n_pairs = len(uniq_pair_keys)
    pair_sid = (uniq_pair_keys >> np.uint64(32)).astype(np.int32)
    grouped_data["n_unique_peptides"] = np.bincount(pair_sid, minlength=n_samples).astype(np.int64)

    clean_pair = (
        np.bincount(pair_codes, weights=clean_mask_arr.astype(np.int8), minlength=n_pairs) > 0
    )
    grouped_data["n_clean_peptides"] = np.bincount(
        pair_sid[clean_pair], minlength=n_samples
    ).astype(np.int64)

    has_flanks = primary_flanks is not None and not primary_flanks.empty
    if has_flanks:
        prot_col = "proteome_id" if "proteome_id" in primary_flanks.columns else "proteome"
        pf_peps = primary_flanks["peptide"].astype("string").fillna("").str.strip()
        pf_prots = primary_flanks[prot_col].astype("string").fillna("").str.strip()
        pf_has_flank = (
            primary_flanks.get("n_flank", pd.Series("", index=primary_flanks.index))
            .astype("string")
            .fillna("")
            .str.strip()
            .ne("")
            | primary_flanks.get("c_flank", pd.Series("", index=primary_flanks.index))
            .astype("string")
            .fillna("")
            .str.strip()
            .ne("")
        ).to_numpy(dtype=bool)
        pep_index = pd.Index(pep_uniq, dtype=object)
        prot_index = pd.Index(prot_uniq, dtype=object)
        pf_pep_idx = pep_index.get_indexer(pd.Index(pf_peps.to_numpy(dtype=object), dtype=object))
        pf_prot_idx = prot_index.get_indexer(
            pd.Index(pf_prots.to_numpy(dtype=object), dtype=object)
        )
        pf_valid = (pf_pep_idx >= 0) & (pf_prot_idx >= 0)
        if pf_valid.any():
            pf_pp = (pf_prot_idx[pf_valid].astype(np.uint64) << np.uint64(32)) | pf_pep_idx[
                pf_valid
            ].astype(np.uint64)
            pf_hf = pf_has_flank[pf_valid]
            # Preserve drop_duplicates(keep="first") semantics via stable mergesort.
            order = np.argsort(pf_pp, kind="mergesort")
            pf_pp_sorted = pf_pp[order]
            pf_hf_sorted = pf_hf[order]
            keep_first = np.empty(len(pf_pp_sorted), dtype=bool)
            keep_first[0] = True
            if len(pf_pp_sorted) > 1:
                keep_first[1:] = pf_pp_sorted[1:] != pf_pp_sorted[:-1]
            pf_pp_uniq = pf_pp_sorted[keep_first]
            pf_hf_uniq = pf_hf_sorted[keep_first]

            row_pp = (prot_codes.astype(np.uint64) << np.uint64(32)) | pep_codes.astype(np.uint64)
            pp_codes_raw, uniq_row_pp = pd.factorize(row_pp, sort=False)
            pos_in_pf = np.searchsorted(pf_pp_uniq, uniq_row_pp)
            in_bounds = pos_in_pf < len(pf_pp_uniq)
            safe_pos = np.where(in_bounds, pos_in_pf, 0)
            uniq_is_mapped = in_bounds & (pf_pp_uniq[safe_pos] == uniq_row_pp)
            uniq_is_flanked = uniq_is_mapped & pf_hf_uniq[safe_pos]
            row_mapped = uniq_is_mapped[pp_codes_raw]
            row_flanked = uniq_is_flanked[pp_codes_raw]
            mapped_pair = (
                np.bincount(pair_codes, weights=row_mapped.astype(np.int8), minlength=n_pairs) > 0
            )
            flanked_pair = (
                np.bincount(pair_codes, weights=row_flanked.astype(np.int8), minlength=n_pairs) > 0
            )
            grouped_data["n_mapped_peptides"] = np.bincount(
                pair_sid[mapped_pair], minlength=n_samples
            ).astype(np.int64)
            grouped_data["n_flanked_peptides"] = np.bincount(
                pair_sid[flanked_pair], minlength=n_samples
            ).astype(np.int64)
        else:
            grouped_data["n_mapped_peptides"] = np.zeros(n_samples, dtype=np.int64)
            grouped_data["n_flanked_peptides"] = np.zeros(n_samples, dtype=np.int64)
    else:
        grouped_data["n_mapped_peptides"] = np.zeros(n_samples, dtype=np.int64)
        grouped_data["n_flanked_peptides"] = np.zeros(n_samples, dtype=np.int64)

    grouped = pd.DataFrame(grouped_data)
    grouped["pmid"] = pd.to_numeric(grouped["pmid"], errors="coerce").astype("Int64")
    for str_col in (
        "_pmid_key",
        "sample_id",
        "study_id",
        "_condition_id",
        *SAMPLE_KEY_COLUMNS[1:],
        "antigen_expression_mode",
        "reference_title",
        "proteome_id",
        "host_species",
        "_sample_mhc_prov",
        "_sample_mhc_rest",
        "_sample_serotypes",
        "_sample_mhc_basis",
        "mhc_locus_set",
    ):
        grouped[str_col] = grouped[str_col].astype("string").fillna("")

    if not has_flanks:
        grouped["flank_coverage"] = np.nan
    else:
        denom = grouped["n_unique_peptides"].to_numpy(dtype=np.float64)
        numer = grouped["n_flanked_peptides"].to_numpy(dtype=np.float64)
        grouped["flank_coverage"] = np.where(denom > 0, numer / denom, np.nan)

    # Attach curated condition/perturbation/APM/species-context columns via compact pattern map.
    if include_curated_conditions and not patterns_df.empty and len(pattern_codes) == n_rows:
        sid_to_pats: dict[int, list[int]] = {}
        sp_keys = (sid_codes.astype(np.uint64) << np.uint64(32)) | pattern_codes.astype(
            np.uint32
        ).astype(np.uint64)
        uniq_sp = np.unique(sp_keys)
        sp_sids = (uniq_sp >> np.uint64(32)).astype(np.int32)
        sp_pats = (uniq_sp & np.uint64(0xFFFFFFFF)).astype(np.int32)
        for sid_idx, pat_idx in zip(sp_sids.tolist(), sp_pats.tolist(), strict=False):
            sid_to_pats.setdefault(sid_idx, []).append(pat_idx)
        pat_cols = [c for c in SAMPLE_CONDITION_COLUMNS if c in patterns_df.columns]
        pat_records = patterns_df[pat_cols].to_dict(orient="records")
        cond_records = [
            _consensus_condition_record([pat_records[i] for i in sid_to_pats.get(sid_idx, ())])
            for sid_idx in range(n_samples)
        ]
        cond_frame = pd.DataFrame(cond_records, index=grouped.index)
        for col in SAMPLE_CONDITION_COLUMNS:
            grouped[col] = cond_frame[col]
    else:
        for col in SAMPLE_CONDITION_COLUMNS:
            grouped[col] = (
                False
                if col in _SAMPLE_CONDITION_BOOL_COLUMNS
                else (
                    np.nan
                    if col in _SAMPLE_CONDITION_FLOAT_COLUMNS
                    else ("unknown" if col in _SAMPLE_CONDITION_UNKNOWN_DEFAULT_COLUMNS else "")
                )
            )

    for col in _SAMPLE_CONDITION_BOOL_COLUMNS:
        grouped[col] = grouped[col].astype("boolean").fillna(False).astype(bool)
    for col in _SAMPLE_CONDITION_FLOAT_COLUMNS:
        grouped[col] = pd.to_numeric(grouped[col], errors="coerce").astype("float64")

    # Fallback host_species from curated species-context when raw obs host is blank.
    for fallback_col in ("in_vivo_host_species", "presenting_species"):
        if fallback_col in grouped.columns:
            fb = grouped[fallback_col].astype("string").fillna("").str.strip()
            grouped["host_species"] = grouped["host_species"].where(
                grouped["host_species"].ne(""), fb
            )

    # Order-invariant host-preferring proteome resolution (#1262): uses the
    # finalized host_species (including curated species-context fallbacks).
    grouped["proteome_id"] = pd.Series(
        _host_preferring_proteome_by_code(
            sid_codes,
            n_samples,
            prot_codes,
            prot_uniq,
            grouped["host_species"].astype("string").fillna("").tolist(),
            grouped["mhc_species"].astype("string").fillna("").tolist(),
        ),
        index=grouped.index,
        dtype="string",
    )

    # Anatomical organ + vital-organ classification (#1016).
    from .conditions import engineered_material_mask
    from .curation import classify_tissue_anatomy, normalize_species
    from .line_expression import (
        _ENGINEERED,
        _UNRESOLVED,
        _curated_engineering,
        _reference_line,
        _resolve_single_line_anchor,
        resolve_sample_expression_anchor,
    )

    tissue_cache: dict[str, tuple[str, bool]] = {}
    organs: list[str] = []
    vitals: list[bool] = []
    for raw_tissue in grouped["source_tissue"].astype("string").fillna("").tolist():
        if raw_tissue not in tissue_cache:
            anat = classify_tissue_anatomy(raw_tissue)
            tissue_cache[raw_tissue] = (
                str(anat.get("canonical_organ") or ""),
                bool(anat.get("is_vital_organ", False)),
            )
        org, vit = tissue_cache[raw_tissue]
        organs.append(org)
        vitals.append(vit)
    grouped["canonical_organ"] = pd.Series(organs, index=grouped.index, dtype="string")
    grouped["is_vital_organ"] = pd.Series(vitals, index=grouped.index, dtype=bool)

    grouped["is_chimeric_mhc_host"] = pd.Series(
        [
            _is_chimeric_mhc_host(h, m)
            for h, m in zip(
                grouped["host_species"].astype("string").fillna("").tolist(),
                grouped["mhc_species"].astype("string").fillna("").tolist(),
            )
        ],
        index=grouped.index,
        dtype=bool,
    )

    # Expression anchor & bulk proteomics cross-modality flags (#1586).
    # When a ``line_expression`` index is supplied, require a match against its
    # indexed ``(line_key, backend)`` pairs (or ``line_key`` when the fixture
    # omits ``backend``) before emitting a non-empty join key.
    has_supplied_line_expr = line_expression is not None
    avail_line_keys: frozenset[str] = frozenset()
    avail_line_pairs: frozenset[tuple[str, str]] | None = None
    if line_expression is not None:
        if not line_expression.empty and "line_key" in line_expression.columns:
            lk_series = line_expression["line_key"].astype("string").fillna("").str.strip()
            avail_line_keys = frozenset(lk_series.unique().tolist()) - {""}
            if "backend" in line_expression.columns:
                be_series = line_expression["backend"].astype("string").fillna("").str.strip()
                avail_line_pairs = frozenset(
                    (k, b)
                    for k, b in zip(lk_series.tolist(), be_series.tolist(), strict=False)
                    if k and b
                )
        elif "backend" in line_expression.columns:
            avail_line_pairs = frozenset()
    bulk_pairs, bulk_lines = _bulk_proteomics_lookup(bulk_proteomics)
    eng_mask = engineered_material_mask(grouped)

    line_keys: list[str] = []
    expr_tiers: list[int] = []
    expr_backends: list[str] = []
    expr_parents: list[str] = []
    has_line_expr: list[bool] = []
    has_bulk_prot: list[bool] = []
    for pmid_val, s_lbl, attr_lbl, cl_name, c_type, s_tissue, mhc_sp, host_sp, is_eng in zip(
        grouped["pmid"].tolist(),
        grouped["sample_label"].astype("string").fillna("").tolist(),
        grouped["attributed_sample_label"].astype("string").fillna("").tolist(),
        grouped["cell_line_name"].astype("string").fillna("").tolist(),
        grouped["cell_type"].astype("string").fillna("").tolist(),
        grouped["source_tissue"].astype("string").fillna("").tolist(),
        grouped["mhc_species"].astype("string").fillna("").tolist(),
        grouped["host_species"].astype("string").fillna("").tolist(),
        eng_mask.tolist(),
    ):
        pmid_int = None if pd.isna(pmid_val) else int(pmid_val)
        sp_hint = normalize_species(host_sp or mhc_sp) if (host_sp or mhc_sp) else ""
        # Expression anchors (DepMap/ENCODE/GTEx/HPA) are strictly human;
        # never attach human tissue/cell-line expression proxies to non-human
        # species such as Bos taurus or Sus scrofa (#1239).
        if sp_hint and sp_hint != "Homo sapiens":
            lk = ""
            tier = 6
            backend = "none"
            parent_key = ""
        else:
            eff_label = s_lbl or attr_lbl or cl_name
            eff_cell = cl_name or c_type or None
            eng_arg = True if is_eng else None
            anchor = resolve_sample_expression_anchor(
                sample_label=eff_label,
                cell_name=eff_cell,
                pmid=pmid_int,
                engineered=eng_arg,
                lineage_tissue=s_tissue or None,
                available_profiles=avail_line_pairs,
            )
            lk = str(anchor.expression_key or "")
            tier = int(anchor.expression_match_tier)
            backend = str(anchor.expression_backend or "none")
            parent_key = str(anchor.expression_parent_key or "")
            if (
                avail_line_pairs is None
                and avail_line_keys
                and lk not in avail_line_keys
                and tier >= 3
            ):
                matched_entry, _ = _resolve_single_line_anchor(
                    sample_label=eff_label,
                    cell_name=eff_cell,
                )
                if matched_entry is not None:
                    entry_key = str(matched_entry[0].get("expression_key") or "")
                    if entry_key and entry_key in avail_line_keys:
                        if eng_arg is True:
                            demoted = True
                        else:
                            eng_state, eng_lines = _curated_engineering(pmid_int, eff_label)
                            demoted = eng_state == _ENGINEERED or (
                                eng_state == _UNRESOLVED
                                and _reference_line(matched_entry[0]) in eng_lines
                            )
                        entry_name = str(matched_entry[0].get("name") or entry_key)
                        lk = entry_key
                        tier = 2 if demoted else 1
                        backend = str(matched_entry[0].get("expression_backend") or backend)
                        parent_key = entry_name if demoted else ""
            if has_supplied_line_expr and lk:
                matched_in_index = (
                    (lk, backend) in avail_line_pairs
                    if avail_line_pairs is not None
                    else (lk in avail_line_keys)
                )
                if not matched_in_index:
                    lk = ""
                    tier = 6
                    backend = "none"
                    parent_key = ""
        line_keys.append(lk)
        expr_tiers.append(tier)
        expr_backends.append(backend)
        expr_parents.append(parent_key)
        has_line_expr.append(
            bool(
                lk
                and (
                    (lk, backend) in avail_line_pairs
                    if avail_line_pairs is not None
                    else lk in avail_line_keys
                )
            )
        )

        cand_toks = [
            tok for tok in (_normalize_line_token(cl_name), _normalize_line_token(lk)) if tok
        ]
        matched_bulk = False
        for tok in cand_toks:
            if tok in bulk_lines and (
                not sp_hint or not bulk_pairs or (tok, sp_hint) in bulk_pairs
            ):
                matched_bulk = True
                break
        has_bulk_prot.append(matched_bulk)

    grouped["line_key"] = pd.Series(line_keys, index=grouped.index, dtype="string")
    grouped["expression_match_tier"] = pd.Series(expr_tiers, index=grouped.index, dtype="int64")
    grouped["expression_backend"] = pd.Series(expr_backends, index=grouped.index, dtype="string")
    grouped["expression_parent_key"] = pd.Series(expr_parents, index=grouped.index, dtype="string")
    grouped["has_line_expression"] = pd.Series(has_line_expr, index=grouped.index, dtype=bool)
    grouped["has_bulk_proteomics"] = pd.Series(has_bulk_prot, index=grouped.index, dtype=bool)

    # Allele-set quality, locus-tier, and pairing status summary on each sample row.
    from .mhc_genotypes import _classify_allele_set_quality

    grouped["mhc_locus_set"] = grouped["mhc_locus_set"].astype("string").fillna("")
    sample_prov = grouped.pop("_sample_mhc_prov").astype("string").fillna("")
    sample_rest = grouped.pop("_sample_mhc_rest").astype("string").fillna("")
    sample_sero = grouped.pop("_sample_serotypes").astype("string").fillna("")
    sample_basis = grouped.pop("_sample_mhc_basis").astype("string").fillna("")
    resolutions: list[str] = []
    comps: list[str] = []
    pairs: list[str] = []
    for aset_v, prov_v, locus_v, cls_v, rest_v, sero_v, basis_v in zip(
        grouped["mhc_allele_set"].astype("string").fillna("").tolist(),
        sample_prov.tolist(),
        grouped["mhc_locus_set"].tolist(),
        grouped["mhc_class"].astype("string").fillna("").tolist(),
        sample_rest.tolist(),
        sample_sero.tolist(),
        sample_basis.tolist(),
    ):
        res_v, comp, pair = _classify_allele_set_quality(
            aset_v,
            prov_v,
            "",
            locus_v,
            mhc_class=cls_v,
            mhc_restriction=rest_v,
            serotypes=sero_v,
            mhc_basis=basis_v,
        )
        resolutions.append(res_v)
        comps.append(comp)
        pairs.append(pair)
    grouped["mhc_typing_resolution"] = pd.Series(resolutions, index=grouped.index, dtype="string")
    grouped["mhc_allele_set_completeness"] = pd.Series(comps, index=grouped.index, dtype="string")
    grouped["allele_pairing_status"] = pd.Series(pairs, index=grouped.index, dtype="string")
    grouped["has_predicted_restriction"] = grouped["has_predicted_restriction"].astype(bool)

    grouped["n_class_label_implausible_rows"] = grouped["n_class_label_implausible_rows"].astype(
        "int64"
    )
    grouped["n_ptm_rows"] = grouped["n_ptm_rows"].astype("int64")
    grouped["n_ptm_unknown_rows"] = grouped["n_ptm_unknown_rows"].astype("int64")
    grouped["n_contaminant_flagged_rows"] = grouped["n_contaminant_flagged_rows"].astype("int64")
    row_denom = grouped["n_rows"].to_numpy(dtype=np.float64)
    impl_numer = grouped["n_class_label_implausible_rows"].to_numpy(dtype=np.float64)
    grouped["class_label_implausible_fraction"] = np.where(
        row_denom > 0, impl_numer / row_denom, np.nan
    )

    from .curation import canonical_species_taxon_id

    taxon_keys = grouped["proteome_id"].astype("string").fillna("")
    mhc_sp_keys = grouped["mhc_species"].astype("string").fillna("")
    eff_sp = taxon_keys.where(taxon_keys.ne(""), mhc_sp_keys)
    tax_map = {sp: canonical_species_taxon_id(sp) for sp in eff_sp.unique().tolist()}
    grouped["species_taxon_id"] = pd.Series(eff_sp.map(tax_map), index=grouped.index, dtype="Int64")
    grouped["pmid"] = pd.to_numeric(grouped["pmid"], errors="coerce").astype("Int64")
    for int_col in (
        "n_rows",
        "n_unique_peptides",
        "n_clean_peptides",
        "n_mapped_peptides",
        "n_flanked_peptides",
    ):
        grouped[int_col] = grouped[int_col].astype("int64")

    result = grouped[base_cols].sort_values(
        ["mhc_class", "mhc_species", "pmid", "sample_id"],
        kind="mergesort",
        na_position="last",
    )
    return result.reset_index(drop=True)


class CatalogUnavailableError(RuntimeError):
    """Raised when ``mhcseqs`` AlleleCatalog verification is required but unavailable (#1147)."""


@lru_cache(maxsize=8)
def _load_mhcseqs_catalog_state(mhcseqs_data_env: str) -> tuple[object | None, str]:
    """Load the ``mhcseqs`` ``AlleleCatalog`` for ``mhcseqs_data_env``, recording any failure (#1147)."""
    _ = mhcseqs_data_env  # explicit cache-key discriminator across MHCSEQS_DATA changes
    try:
        import mhcseqs

        catalog = mhcseqs.load_catalog()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if catalog is None:
        return None, "mhcseqs.load_catalog() returned None"
    if hasattr(catalog, "__len__") and len(catalog) == 0:
        return None, "mhcseqs AlleleCatalog is empty (0 alleles)"
    return catalog, ""


def _mhcseqs_catalog():
    """Return the cached ``mhcseqs`` ``AlleleCatalog``, or None if unavailable (#1078, #1147)."""
    return _load_mhcseqs_catalog_state(os.environ.get("MHCSEQS_DATA", ""))[0]


def mhcseqs_catalog_status() -> tuple[object | None, str]:
    """Return ``(catalog, unavailable_reason)`` with explicit failure reporting (#1147).

    Never silently treats a missing, unreadable, corrupt, or empty ``mhcseqs``
    catalog as verified. Respects test monkeypatches on :func:`_mhcseqs_catalog`.
    """
    catalog = _mhcseqs_catalog()
    if catalog is not None:
        if hasattr(catalog, "__len__") and len(catalog) == 0:
            return None, "mhcseqs AlleleCatalog is empty (0 alleles)"
        return catalog, ""
    _, err = _load_mhcseqs_catalog_state(os.environ.get("MHCSEQS_DATA", ""))
    return None, err or "mhcseqs AlleleCatalog is unavailable"


def clear_mhcseqs_catalog_caches() -> None:
    """Clear cached ``mhcseqs`` catalog state and allele lookup caches (#1147)."""
    _load_mhcseqs_catalog_state.cache_clear()
    inspect_allele_accession.cache_clear()
    _parse_allele_metadata.cache_clear()


def _inspect_chain_accession(
    obj,
    catalog,
    *,
    allow_unverified_fallback: bool = False,
) -> tuple[bool, str]:
    """Return ``(is_accessioned, mutation_error)`` for a parsed allele or pair (#1077, #1078, #1147).

    Distinguishes ``mhcseqs`` mutation ``ValueError`` (wild-type residue mismatch
    or out-of-range coordinate) from missing-allele lookup misses (``None``) so
    upstream mutant defects surface loudly in QC rather than silently turning
    into ``is_accessioned=False``.

    When ``catalog is None``, raises :class:`CatalogUnavailableError` unless
    ``allow_unverified_fallback=True`` (used only for offline bundle metadata).
    """
    import mhcgnomes

    from .curation import classify_allele_resolution

    if isinstance(obj, mhcgnomes.Pair):
        ok_a, err_a = _inspect_chain_accession(
            obj.alpha, catalog, allow_unverified_fallback=allow_unverified_fallback
        )
        ok_b, err_b = _inspect_chain_accession(
            obj.beta, catalog, allow_unverified_fallback=allow_unverified_fallback
        )
        errs = [e for e in (err_a, err_b) if e]
        return (ok_a and ok_b), "; ".join(errs)
    if not isinstance(obj, mhcgnomes.Allele):
        return False, ""
    s = obj.to_string()
    if catalog is None:
        if allow_unverified_fallback:
            return classify_allele_resolution(s) == "four_digit", ""
        raise CatalogUnavailableError("mhcseqs AlleleCatalog is unavailable")
    try:
        rec = catalog.get(s)
    except ValueError as exc:
        return False, f"{s}: {exc}"
    return bool(rec is not None and getattr(rec, "sequence", "")), ""


@lru_cache(maxsize=8192)
def inspect_allele_accession(token: str, *, require_catalog: bool = False) -> tuple[bool, str]:
    """Check whether ``token`` is accessioned in ``mhcseqs`` and report any mutation error (#1147).

    Never silently treats an unavailable catalog as accessioned: raises
    :class:`CatalogUnavailableError` when ``require_catalog=True`` or returns
    ``(False, "catalog_unavailable: ...")`` when ``require_catalog=False``.
    """
    import mhcgnomes

    catalog, catalog_err = mhcseqs_catalog_status()
    if catalog is None:
        if require_catalog:
            raise CatalogUnavailableError(catalog_err)
        return False, f"catalog_unavailable: {catalog_err}"
    parsed = mhcgnomes.parse(token, raise_on_error=False)
    if parsed is None:
        return False, ""
    return _inspect_chain_accession(parsed, catalog, allow_unverified_fallback=False)


@lru_cache(maxsize=8192)
def _parse_allele_metadata(token: str) -> dict[str, object]:
    """Canonicalize an allele token and compute metadata for ``alleles.parquet`` (#992)."""
    import mhcgnomes

    from .curation import (
        canonical_binomial_species,
        canonical_species_taxon_id,
        classify_allele_resolution,
        mhc_class_of,
    )

    parsed = mhcgnomes.parse(token, raise_on_error=False)
    canonical = parsed.to_string() if parsed is not None else token
    species_name = ""
    species = getattr(parsed, "species", None) if parsed is not None else None
    if species is not None:
        species_name = canonical_binomial_species(str(species.name or ""))
    taxon_id = canonical_species_taxon_id(species_name)

    raw_class = mhc_class_of(canonical) or ""
    if not raw_class and parsed is not None:
        mc = getattr(parsed, "mhc_class", None) or ""
        if mc.startswith("II"):
            raw_class = "II"
        elif mc in {"I", "Ia"}:
            raw_class = "I"
        elif mc in {"Ib", "Ic", "Id"}:
            raw_class = "non classical"

    gene_name = ""
    if isinstance(parsed, mhcgnomes.Pair):
        alpha_gene = getattr(parsed.alpha, "gene_name", "") or ""
        beta_gene = getattr(parsed.beta, "gene_name", "") or ""
        gene_name = f"{alpha_gene}/{beta_gene}".strip("/")
    elif parsed is not None:
        gene_name = str(getattr(parsed, "gene_name", "") or "")

    resolution = classify_allele_resolution(canonical) or "unknown"

    catalog = _mhcseqs_catalog()
    is_acc, mutation_err = (
        _inspect_chain_accession(parsed, catalog, allow_unverified_fallback=True)
        if parsed is not None
        else (False, "")
    )
    return {
        "allele": canonical,
        "mhc_species": species_name,
        "species_taxon_id": int(taxon_id) if taxon_id is not None else pd.NA,
        "mhc_class": raw_class,
        "gene": gene_name,
        "allele_resolution": resolution,
        "is_accessioned": is_acc,
        "mutation_error": mutation_err,
    }


def _collect_allele_stats(
    frame: pd.DataFrame | None,
    *,
    mode: str,
    peptides_by_allele: dict[str, list[np.ndarray]],
    mono_peptides_by_allele: dict[str, list[np.ndarray]],
    multi_peptides_by_allele: dict[str, list[np.ndarray]],
    studies_by_allele: dict[str, set[int]],
) -> None:
    """Accumulate per-allele peptide-code chunks and study counts from one modality (#63)."""
    if frame is None or frame.empty or "peptide" not in frame.columns:
        return

    n_rows = len(frame)
    pep_codes, pep_uniq = _encode_str_codes(frame["peptide"], n_rows)
    aset_codes, aset_uniq = _encode_str_codes(
        frame["mhc_allele_set"] if "mhc_allele_set" in frame.columns else None, n_rows
    )
    rest_codes, rest_uniq = _encode_str_codes(
        frame["mhc_restriction"] if "mhc_restriction" in frame.columns else None, n_rows
    )

    aset_nonempty = np.array([bool(v) for v in aset_uniq], dtype=bool)[aset_codes]
    rest_nonempty = np.array([bool(v) for v in rest_uniq], dtype=bool)[rest_codes]
    pep_nonempty = np.array([bool(v) for v in pep_uniq], dtype=bool)[pep_codes]

    valid = pep_nonempty & (aset_nonempty | rest_nonempty)
    if not valid.any():
        return

    v_pos = np.flatnonzero(valid)
    v_pep = pep_codes[v_pos]
    # Encode combined pool code cleanly: 0..len(aset_uniq)-1 for aset, shifted for fallback rest.
    n_aset = len(aset_uniq)
    v_aset_ok = aset_nonempty[v_pos]
    v_pool_raw = np.where(v_aset_ok, aset_codes[v_pos], rest_codes[v_pos] + n_aset)
    pool_codes_raw, pool_uniq_idx = pd.factorize(v_pool_raw, sort=False)
    pool_codes = pool_codes_raw.astype(np.int32, copy=False)
    pool_strings = [
        str(aset_uniq[idx]) if idx < n_aset else str(rest_uniq[idx - n_aset])
        for idx in pool_uniq_idx.tolist()
    ]

    # Pre-parse each distinct pool string once.
    pool_parsed: list[list[tuple[str, bool, str]]] = []
    for pool_str in pool_strings:
        tokens = parse_allele_set(pool_str)
        parsed_toks: list[tuple[str, bool, str]] = []
        is_single = len(tokens) == 1
        for tok in tokens:
            meta = _parse_allele_metadata(tok)
            parsed_toks.append((str(meta["allele"]), is_single, str(meta["allele_resolution"])))
        pool_parsed.append(parsed_toks)

    if mode == "ms":
        v_mono = _bool_series(frame, "is_monoallelic").to_numpy(dtype=bool)[v_pos]
        pm_key = (pool_codes.astype(np.uint64) << np.uint64(1)) | v_mono.astype(np.uint64)
        packed = (pm_key << np.uint64(32)) | v_pep.astype(np.uint64)
        uniq_packed = np.unique(packed)
        u_pm = uniq_packed >> np.uint64(32)
        u_pep = (uniq_packed & np.uint64(0xFFFFFFFF)).astype(np.int32)
        splits = np.flatnonzero(np.diff(u_pm)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(u_pm)]))
        for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
            pm_val = int(u_pm[s_idx])
            p_idx = pm_val >> 1
            mono_flag = bool(pm_val & 1)
            toks = pool_parsed[p_idx]
            if not toks:
                continue
            chunk = u_pep[s_idx:e_idx]
            for canon, is_single, res in toks:
                is_specific = res in {"four_digit", "two_digit"}
                is_mono_entry = is_single and is_specific and (mono_flag or res == "four_digit")
                target = mono_peptides_by_allele if is_mono_entry else multi_peptides_by_allele
                target.setdefault(canon, []).append(chunk)
    else:
        packed = (pool_codes.astype(np.uint64) << np.uint64(32)) | v_pep.astype(np.uint64)
        uniq_packed = np.unique(packed)
        u_pool = (uniq_packed >> np.uint64(32)).astype(np.int32)
        u_pep = (uniq_packed & np.uint64(0xFFFFFFFF)).astype(np.int32)
        splits = np.flatnonzero(np.diff(u_pool)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(u_pool)]))
        for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
            toks = pool_parsed[int(u_pool[s_idx])]
            if not toks:
                continue
            chunk = u_pep[s_idx:e_idx]
            for canon, _, _ in toks:
                peptides_by_allele.setdefault(canon, []).append(chunk)

    if "pmid" in frame.columns:
        pmids_num = pd.to_numeric(frame["pmid"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )[v_pos]
        has_pmid = np.isfinite(pmids_num)
        if has_pmid.any():
            p_pool = pool_codes[has_pmid]
            p_pmid = pmids_num[has_pmid].astype(np.int64)
            pmid_codes_raw, pmid_uniq = pd.factorize(p_pmid, sort=False)
            sp_packed = (p_pool.astype(np.uint64) << np.uint64(32)) | pmid_codes_raw.astype(
                np.uint64
            )
            uniq_sp = np.unique(sp_packed)
            sp_pool = (uniq_sp >> np.uint64(32)).astype(np.int32)
            sp_pmid = pmid_uniq[(uniq_sp & np.uint64(0xFFFFFFFF)).astype(np.int64)]
            splits = np.flatnonzero(np.diff(sp_pool)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [len(sp_pool)]))
            for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
                toks = pool_parsed[int(sp_pool[s_idx])]
                if not toks:
                    continue
                unique_pmids = {int(v) for v in sp_pmid[s_idx:e_idx].tolist()}
                for canon, _, _ in toks:
                    studies_by_allele.setdefault(canon, set()).update(unique_pmids)


def _count_unique_int_chunks(chunks: list[np.ndarray] | None) -> int:
    if not chunks:
        return 0
    if len(chunks) == 1:
        return len(chunks[0])
    return len(np.unique(np.concatenate(chunks)))


def build_alleles_table(
    obs: pd.DataFrame | None = None,
    binding: pd.DataFrame | None = None,
    other: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the compact per-allele dimension table (``alleles.parquet``) (#992).

    One row per canonical ``mhcgnomes`` allele across MS, binding, and other
    assay tables.
    """
    columns = [
        "allele",
        "mhc_species",
        "species_taxon_id",
        "mhc_class",
        "gene",
        "allele_resolution",
        "is_accessioned",
        "n_ms_monoallelic_peptides",
        "n_ms_multiallelic_peptides",
        "n_binding_peptides",
        "n_other_assay_peptides",
        "n_studies",
    ]
    ms_mono: dict[str, list[np.ndarray]] = {}
    ms_multi: dict[str, list[np.ndarray]] = {}
    bd_peps: dict[str, list[np.ndarray]] = {}
    other_peps: dict[str, list[np.ndarray]] = {}
    studies: dict[str, set[int]] = {}

    _collect_allele_stats(
        obs,
        mode="ms",
        peptides_by_allele={},
        mono_peptides_by_allele=ms_mono,
        multi_peptides_by_allele=ms_multi,
        studies_by_allele=studies,
    )
    _collect_allele_stats(
        binding,
        mode="binding",
        peptides_by_allele=bd_peps,
        mono_peptides_by_allele={},
        multi_peptides_by_allele={},
        studies_by_allele=studies,
    )
    _collect_allele_stats(
        other,
        mode="other",
        peptides_by_allele=other_peps,
        mono_peptides_by_allele={},
        multi_peptides_by_allele={},
        studies_by_allele=studies,
    )

    all_alleles = sorted(
        set(ms_mono) | set(ms_multi) | set(bd_peps) | set(other_peps) | set(studies)
    )
    if not all_alleles:
        return pd.DataFrame(columns=columns)

    rows = []
    mutation_errors: list[str] = []
    for canon in all_alleles:
        meta = _parse_allele_metadata(canon)
        mut_err = str(meta.get("mutation_error") or "")
        if mut_err:
            mutation_errors.append(f"{canon} ({mut_err})")
        rows.append(
            {
                **{k: v for k, v in meta.items() if k != "mutation_error"},
                "n_ms_monoallelic_peptides": _count_unique_int_chunks(ms_mono.get(canon)),
                "n_ms_multiallelic_peptides": _count_unique_int_chunks(ms_multi.get(canon)),
                "n_binding_peptides": _count_unique_int_chunks(bd_peps.get(canon)),
                "n_other_assay_peptides": _count_unique_int_chunks(other_peps.get(canon)),
                "n_studies": len(studies.get(canon, ())),
            }
        )
    if mutation_errors:
        import warnings

        warnings.warn(
            "Invalid MHC mutation(s) rejected by mhcseqs while building alleles.parquet: "
            + "; ".join(mutation_errors),
            UserWarning,
            stacklevel=2,
        )
    df = pd.DataFrame(rows, columns=columns)
    for col in (
        "n_ms_monoallelic_peptides",
        "n_ms_multiallelic_peptides",
        "n_binding_peptides",
        "n_other_assay_peptides",
        "n_studies",
    ):
        df[col] = df[col].astype("int64")
    df["species_taxon_id"] = pd.to_numeric(df["species_taxon_id"], errors="coerce").astype("Int64")
    df["is_accessioned"] = df["is_accessioned"].astype(bool)
    return df.sort_values(
        ["mhc_class", "mhc_species", "allele"], kind="mergesort", na_position="last"
    ).reset_index(drop=True)


class AlleleStatsAccumulator:
    """Streaming per-allele peptide & study counter across all 5 hitlist modalities.

    Accumulates deduplicated 64-bit peptide hashes per canonical ``mhcgnomes``
    allele across chunked/streamed fact tables (MS presentation, binding/stability,
    processing assays, quantitative MS, and optional other assays) so memory
    stays bounded while ``alleles.parquet`` covers 100% of canonical allele tokens.
    """

    COLUMNS: tuple[str, ...] = (
        "allele",
        "mhc_species",
        "species_taxon_id",
        "mhc_class",
        "gene",
        "allele_resolution",
        "is_accessioned",
        "n_ms_monoallelic_peptides",
        "n_ms_multiallelic_peptides",
        "n_binding_peptides",
        "n_other_assay_peptides",
        "n_processing_assay_peptides",
        "n_quantitative_ms_peptides",
        "n_studies",
    )

    def __init__(self) -> None:
        self._ms_mono: dict[str, list[np.ndarray]] = {}
        self._ms_multi: dict[str, list[np.ndarray]] = {}
        self._binding: dict[str, list[np.ndarray]] = {}
        self._other: dict[str, list[np.ndarray]] = {}
        self._processing_assays: dict[str, list[np.ndarray]] = {}
        self._quantitative_ms: dict[str, list[np.ndarray]] = {}
        self._studies: dict[str, set[str]] = {}
        self._seen_alleles: set[str] = set()

    def update(self, frame: pd.DataFrame | None, *, mode: str) -> None:
        """Accumulate per-allele stats from a single fact-table chunk."""
        if frame is None or frame.empty:
            return
        from .curation import STRINGIFIED_NULL_ALLELE_TOKENS

        n_rows = len(frame)
        pep_ser = (
            frame["peptide"].astype("string").fillna("").str.strip()
            if "peptide" in frame.columns
            else pd.Series("", index=frame.index, dtype="string")
        )
        pep_nonempty = pep_ser.ne("").to_numpy(dtype=bool)
        aset_codes, aset_uniq = _encode_str_codes(
            frame["mhc_allele_set"] if "mhc_allele_set" in frame.columns else None, n_rows
        )
        rest_codes, rest_uniq = _encode_str_codes(
            frame["mhc_restriction"] if "mhc_restriction" in frame.columns else None, n_rows
        )
        aset_nonempty = np.array([bool(v) for v in aset_uniq], dtype=bool)[aset_codes]
        rest_nonempty = np.array([bool(v) for v in rest_uniq], dtype=bool)[rest_codes]
        valid = aset_nonempty | rest_nonempty
        if not valid.any():
            return

        v_pos = np.flatnonzero(valid)
        n_aset = len(aset_uniq)
        v_aset_ok = aset_nonempty[v_pos]
        v_pool_raw = np.where(v_aset_ok, aset_codes[v_pos], rest_codes[v_pos] + n_aset)
        pool_codes_raw, pool_uniq_idx = pd.factorize(v_pool_raw, sort=False)
        pool_codes = pool_codes_raw.astype(np.int32, copy=False)
        pool_strings = [
            str(aset_uniq[idx]) if idx < n_aset else str(rest_uniq[idx - n_aset])
            for idx in pool_uniq_idx.tolist()
        ]

        pool_parsed: list[list[tuple[str, bool, str]]] = []
        for pool_str in pool_strings:
            tokens = [
                tok
                for tok in parse_allele_set(pool_str)
                if tok.casefold() not in STRINGIFIED_NULL_ALLELE_TOKENS
            ]
            parsed_toks: list[tuple[str, bool, str]] = []
            is_single = len(tokens) == 1
            for tok in tokens:
                meta = _parse_allele_metadata(tok)
                canon = str(meta["allele"])
                if canon and canon.casefold() not in STRINGIFIED_NULL_ALLELE_TOKENS:
                    self._seen_alleles.add(canon)
                    parsed_toks.append((canon, is_single, str(meta["allele_resolution"])))
            pool_parsed.append(parsed_toks)

        v_has_pep = pep_nonempty[v_pos]
        if v_has_pep.any():
            vp_idx = np.flatnonzero(v_has_pep)
            vp_frame_pos = v_pos[vp_idx]
            vp_pool = pool_codes[vp_idx]
            pep_local_raw, pep_local_uniq_raw = pd.factorize(pep_ser.iloc[vp_frame_pos], sort=False)
            pep_local = pep_local_raw.astype(np.int32, copy=False)
            pep_local_uniq_str = np.asarray(pep_local_uniq_raw, dtype=object)
            pep_local_uniq = np.fromiter(
                (
                    int.from_bytes(
                        hashlib.blake2b(str(p).encode("utf-8"), digest_size=8).digest(), "little"
                    )
                    for p in pep_local_uniq_str.tolist()
                ),
                dtype=np.uint64,
                count=len(pep_local_uniq_str),
            )
            if mode == "ms":
                v_mono = _bool_series(frame, "is_monoallelic").to_numpy(dtype=bool)[vp_frame_pos]
                pm_key = (vp_pool.astype(np.uint64) << np.uint64(1)) | v_mono.astype(np.uint64)
                packed = (pm_key << np.uint64(32)) | pep_local.astype(np.uint64)
                uniq_packed = np.unique(packed)
                u_pm = uniq_packed >> np.uint64(32)
                u_pep_idx = (uniq_packed & np.uint64(0xFFFFFFFF)).astype(np.int32)
                splits = np.flatnonzero(np.diff(u_pm)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(u_pm)]))
                for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
                    pm_val = int(u_pm[s_idx])
                    p_idx = pm_val >> 1
                    mono_flag = bool(pm_val & 1)
                    toks = pool_parsed[p_idx]
                    if not toks:
                        continue
                    chunk = pep_local_uniq[u_pep_idx[s_idx:e_idx]]
                    for canon, is_single, res in toks:
                        is_specific = res in {"four_digit", "two_digit"}
                        is_mono_entry = (
                            is_single and is_specific and (mono_flag or res == "four_digit")
                        )
                        target = self._ms_mono if is_mono_entry else self._ms_multi
                        target.setdefault(canon, []).append(chunk)
            else:
                mode_targets = {
                    "binding": self._binding,
                    "stability": self._binding,
                    "other": self._other,
                    "processing_assays": self._processing_assays,
                    "quantitative_ms": self._quantitative_ms,
                }
                if mode not in mode_targets:
                    raise ValueError(f"Unsupported allele stats mode: {mode!r}")
                target = mode_targets[mode]
                packed = (vp_pool.astype(np.uint64) << np.uint64(32)) | pep_local.astype(np.uint64)
                uniq_packed = np.unique(packed)
                u_pool = (uniq_packed >> np.uint64(32)).astype(np.int32)
                u_pep_idx = (uniq_packed & np.uint64(0xFFFFFFFF)).astype(np.int32)
                splits = np.flatnonzero(np.diff(u_pool)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(u_pool)]))
                for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
                    toks = pool_parsed[int(u_pool[s_idx])]
                    if not toks:
                        continue
                    chunk = pep_local_uniq[u_pep_idx[s_idx:e_idx]]
                    for canon, _, _ in toks:
                        target.setdefault(canon, []).append(chunk)

        if "study_id" in frame.columns:
            st_ser = frame["study_id"].iloc[v_pos].astype("string").fillna("").str.strip()
            has_st = st_ser.ne("").to_numpy(dtype=bool)
            if has_st.any():
                s_pool = pool_codes[has_st]
                s_codes_raw, s_uniq = pd.factorize(
                    st_ser.to_numpy(dtype=object)[has_st], sort=False
                )
                s_uniq_arr = np.asarray(s_uniq, dtype=object)
                sp_packed = (s_pool.astype(np.uint64) << np.uint64(32)) | s_codes_raw.astype(
                    np.uint64
                )
                uniq_sp = np.unique(sp_packed)
                sp_pool = (uniq_sp >> np.uint64(32)).astype(np.int32)
                sp_st = s_uniq_arr[(uniq_sp & np.uint64(0xFFFFFFFF)).astype(np.int64)]
                splits = np.flatnonzero(np.diff(sp_pool)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(sp_pool)]))
                for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
                    toks = pool_parsed[int(sp_pool[s_idx])]
                    if not toks:
                        continue
                    unique_studies = {str(v) for v in sp_st[s_idx:e_idx].tolist() if v}
                    for canon, _, _ in toks:
                        self._studies.setdefault(canon, set()).update(unique_studies)
        elif "pmid" in frame.columns:
            pmids_num = pd.to_numeric(frame["pmid"], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )[v_pos]
            has_pmid = np.isfinite(pmids_num)
            if has_pmid.any():
                p_pool = pool_codes[has_pmid]
                p_pmid = pmids_num[has_pmid].astype(np.int64)
                pmid_codes_raw, pmid_uniq = pd.factorize(p_pmid, sort=False)
                sp_packed = (p_pool.astype(np.uint64) << np.uint64(32)) | pmid_codes_raw.astype(
                    np.uint64
                )
                uniq_sp = np.unique(sp_packed)
                sp_pool = (uniq_sp >> np.uint64(32)).astype(np.int32)
                sp_pmid = pmid_uniq[(uniq_sp & np.uint64(0xFFFFFFFF)).astype(np.int64)]
                splits = np.flatnonzero(np.diff(sp_pool)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(sp_pool)]))
                for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
                    toks = pool_parsed[int(sp_pool[s_idx])]
                    if not toks:
                        continue
                    unique_studies = {f"pmid:{int(v)}" for v in sp_pmid[s_idx:e_idx].tolist()}
                    for canon, _, _ in toks:
                        self._studies.setdefault(canon, set()).update(unique_studies)

    def to_dataframe(
        self,
        base_alleles: pd.DataFrame | None = None,
        *,
        preserve_unseen_base: bool = False,
    ) -> pd.DataFrame:
        """Finalize the unified 5-modality ``alleles.parquet`` dimension table."""
        base_other_peps: dict[str, int] = {}
        base_n_studies: dict[str, int] = {}
        base_canons: set[str] = set()
        if base_alleles is not None and not base_alleles.empty and "allele" in base_alleles.columns:
            other_vals = (
                pd.to_numeric(base_alleles["n_other_assay_peptides"], errors="coerce")
                .fillna(0)
                .astype(int)
                .tolist()
                if "n_other_assay_peptides" in base_alleles.columns
                else [0] * len(base_alleles)
            )
            study_vals = (
                pd.to_numeric(base_alleles["n_studies"], errors="coerce")
                .fillna(0)
                .astype(int)
                .tolist()
                if "n_studies" in base_alleles.columns
                else [0] * len(base_alleles)
            )
            for raw_a, n_oth, n_st in zip(
                base_alleles["allele"].astype("string").fillna("").tolist(),
                other_vals,
                study_vals,
                strict=False,
            ):
                tok = str(raw_a).strip()
                if not tok:
                    continue
                canon = str(_parse_allele_metadata(tok)["allele"])
                base_canons.add(canon)
                base_other_peps[canon] = max(base_other_peps.get(canon, 0), int(n_oth))
                base_n_studies[canon] = max(base_n_studies.get(canon, 0), int(n_st))

        all_alleles = set(
            set(self._seen_alleles)
            | set(self._ms_mono)
            | set(self._ms_multi)
            | set(self._binding)
            | set(self._other)
            | set(self._processing_assays)
            | set(self._quantitative_ms)
            | set(self._studies)
        )
        if preserve_unseen_base:
            all_alleles |= base_canons

        sorted_alleles = sorted(all_alleles)
        if not sorted_alleles:
            df_empty = pd.DataFrame(columns=list(self.COLUMNS))
            for col in (
                "n_ms_monoallelic_peptides",
                "n_ms_multiallelic_peptides",
                "n_binding_peptides",
                "n_other_assay_peptides",
                "n_processing_assay_peptides",
                "n_quantitative_ms_peptides",
                "n_studies",
            ):
                df_empty[col] = df_empty[col].astype("int64")
            df_empty["species_taxon_id"] = df_empty["species_taxon_id"].astype("Int64")
            df_empty["is_accessioned"] = df_empty["is_accessioned"].astype(bool)
            return df_empty

        rows: list[dict[str, object]] = []
        mutation_errors: list[str] = []
        for canon in sorted_alleles:
            meta = _parse_allele_metadata(canon)
            mut_err = str(meta.get("mutation_error") or "")
            if mut_err:
                mutation_errors.append(f"{canon} ({mut_err})")
            n_other = _count_unique_int_chunks(self._other.get(canon))
            if n_other == 0 and canon in base_other_peps:
                n_other = base_other_peps[canon]
            n_st = len(self._studies.get(canon, ()))
            if preserve_unseen_base and canon in base_n_studies:
                n_st = max(n_st, base_n_studies[canon])
            rows.append(
                {
                    **{k: v for k, v in meta.items() if k != "mutation_error"},
                    "n_ms_monoallelic_peptides": _count_unique_int_chunks(self._ms_mono.get(canon)),
                    "n_ms_multiallelic_peptides": _count_unique_int_chunks(
                        self._ms_multi.get(canon)
                    ),
                    "n_binding_peptides": _count_unique_int_chunks(self._binding.get(canon)),
                    "n_other_assay_peptides": n_other,
                    "n_processing_assay_peptides": _count_unique_int_chunks(
                        self._processing_assays.get(canon)
                    ),
                    "n_quantitative_ms_peptides": _count_unique_int_chunks(
                        self._quantitative_ms.get(canon)
                    ),
                    "n_studies": n_st,
                }
            )
        if mutation_errors:
            import warnings

            warnings.warn(
                "Invalid MHC mutation(s) rejected by mhcseqs while building alleles.parquet: "
                + "; ".join(mutation_errors),
                UserWarning,
                stacklevel=2,
            )
        df = pd.DataFrame(rows, columns=list(self.COLUMNS))
        for col in (
            "n_ms_monoallelic_peptides",
            "n_ms_multiallelic_peptides",
            "n_binding_peptides",
            "n_other_assay_peptides",
            "n_processing_assay_peptides",
            "n_quantitative_ms_peptides",
            "n_studies",
        ):
            df[col] = df[col].astype("int64")
        df["species_taxon_id"] = pd.to_numeric(df["species_taxon_id"], errors="coerce").astype(
            "Int64"
        )
        df["is_accessioned"] = df["is_accessioned"].astype(bool)
        return df.sort_values(
            ["mhc_class", "mhc_species", "allele"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)


def samples_index_path(*, root=None, bundle: str | Path | None = None) -> Path:
    """Path to ``samples.parquet`` in the active or specified bundle."""
    if bundle is not None:
        return bundle_path("samples", bundle=bundle)
    return dataset_path("samples.parquet", root=data_dir() if root is None else root)


def alleles_path(*, root=None, bundle: str | Path | None = None) -> Path:
    """Path to ``alleles.parquet`` in the active or specified bundle."""
    if bundle is not None:
        return bundle_path("alleles", bundle=bundle)
    return dataset_path("alleles.parquet", root=data_dir() if root is None else root)


@dataset_snapshot()
def load_samples_index(
    *,
    bundle: str | Path | None = None,
    root=None,
    mhc_class: str | None = None,
    species: str | None = None,
    compute_if_missing: bool = False,
) -> pd.DataFrame:
    """Load the compact ``samples.parquet`` cohort summary table (#990)."""
    path = samples_index_path(root=root, bundle=bundle)
    if path.exists():
        df = pd.read_parquet(path)
    elif compute_if_missing:
        obs_p = (
            bundle_path("observations", bundle=bundle)
            if bundle is not None
            else dataset_path("observations.parquet", root=data_dir() if root is None else root)
        )
        base_dir = obs_p.parent
        pf_df = (
            pd.read_parquet(base_dir / "primary_flanks.parquet")
            if (base_dir / "primary_flanks.parquet").exists()
            else None
        )
        bulk_df = (
            pd.read_parquet(base_dir / "bulk_proteomics.parquet")
            if (base_dir / "bulk_proteomics.parquet").exists()
            else None
        )
        expr_df = (
            pd.read_parquet(base_dir / "line_expression.parquet")
            if (base_dir / "line_expression.parquet").exists()
            else None
        )
        df = build_samples_table(
            pd.read_parquet(obs_p),
            primary_flanks=pf_df,
            bulk_proteomics=bulk_df,
            line_expression=expr_df,
        )
    else:
        raise FileNotFoundError(
            f"{path} does not exist. Rebuild with `hitlist build` or run "
            "`hitlist.bundle_tables.build_bundle_tables(publish=True)` (or pass compute_if_missing=True)."
        )
    if "antigen_expression_mode" not in df:
        df["antigen_expression_mode"] = "unknown"
    if mhc_class is not None and not df.empty:
        df = df[df["mhc_class"] == mhc_class]
    if species is not None and not df.empty:
        from .curation import normalize_species

        df = df[df["mhc_species"] == normalize_species(species)]
    return df.reset_index(drop=True)


@dataset_snapshot()
def load_alleles(
    *,
    bundle: str | Path | None = None,
    root=None,
    mhc_class: str | None = None,
    species: str | None = None,
    accessioned_only: bool = False,
    compute_if_missing: bool = False,
) -> pd.DataFrame:
    """Load the compact ``alleles.parquet`` per-allele dimension table (#992)."""
    path = alleles_path(root=root, bundle=bundle)
    if path.exists():
        df = pd.read_parquet(path)
    elif compute_if_missing:
        base = (
            bundle_path(None, bundle=bundle)
            if bundle is not None
            else dataset_path(
                "observations.parquet", root=data_dir() if root is None else root
            ).parent
        )
        obs_path = bundle_path("ms", bundle=base)
        obs = pd.read_parquet(obs_path) if obs_path.exists() else None
        binding = (
            pd.read_parquet(base / "binding.parquet")
            if (base / "binding.parquet").exists()
            else None
        )
        other = (
            pd.read_parquet(base / "other_assays.parquet")
            if (base / "other_assays.parquet").exists()
            else None
        )
        df = build_alleles_table(obs, binding=binding, other=other)
    else:
        raise FileNotFoundError(
            f"{path} does not exist. Rebuild with `hitlist build` or run "
            "`hitlist.bundle_tables.build_bundle_tables(publish=True)` (or pass compute_if_missing=True)."
        )
    if mhc_class is not None and not df.empty:
        df = df[df["mhc_class"] == mhc_class]
    if species is not None and not df.empty:
        from .curation import normalize_species

        df = df[df["mhc_species"] == normalize_species(species)]
    if accessioned_only and not df.empty:
        df = df[df["is_accessioned"].astype(bool)]
    return df.reset_index(drop=True)


@dataset_snapshot()
def attach_sample_context(
    obs: pd.DataFrame,
    *,
    bundle: str | Path | None = None,
    root=None,
    samples: pd.DataFrame | None = None,
    columns: Iterable[str] | None = None,
    compute_if_missing: bool = False,
) -> pd.DataFrame:
    """Join sample/cohort condition & context columns from ``samples.parquet`` onto ``obs``.

    Joins via ``sample_id``. On ``v2.54.0+`` bundles ``obs`` already carries
    ``sample_id`` as a foreign key; on pre-``v2.54.0`` frames lacking
    ``sample_id``, computes it deterministically via :func:`compute_sample_ids`
    (matching legacy ``samples.parquet`` automatically when ``condition_id`` is
    absent from ``samples``).

    When ``columns`` is ``None``, attaches every sample-context column from
    ``samples`` that is not already present on ``obs`` (avoiding duplicate
    ``_x``/``_y`` columns). Preserves exact row count and order of ``obs``.
    """
    if samples is None:
        samples_df = load_samples_index(
            bundle=bundle,
            root=root,
            compute_if_missing=compute_if_missing,
        )
    else:
        samples_df = samples

    if obs.empty:
        out = obs.copy()
        if "sample_id" not in out.columns:
            out["sample_id"] = pd.Series(dtype="string", index=out.index)
        requested = (
            [c for c in columns if c != "sample_id" and c in samples_df.columns]
            if columns is not None
            else [c for c in samples_df.columns if c != "sample_id" and c not in out.columns]
        )
        for col in requested:
            out[col] = pd.Series(dtype=samples_df[col].dtype, index=out.index)
        return out

    out = obs.copy()
    has_sid = "sample_id" in out.columns and _str_series(out, "sample_id").ne("").all()
    if not has_sid:
        use_curated = "condition_id" in samples_df.columns
        out["sample_id"] = compute_sample_ids(out, include_curated_conditions=use_curated)
    else:
        out["sample_id"] = out["sample_id"].astype("string")

    if samples_df.empty or "sample_id" not in samples_df.columns:
        return out

    if columns is None:
        join_cols = [c for c in samples_df.columns if c != "sample_id" and c not in out.columns]
    else:
        seen: set[str] = set()
        join_cols = []
        for col in columns:
            if col == "sample_id" or col in seen or col not in samples_df.columns:
                continue
            seen.add(col)
            join_cols.append(col)
        # Drop any explicitly requested columns already on obs so right-hand values win cleanly.
        overlap = [c for c in join_cols if c in out.columns]
        if overlap:
            out = out.drop(columns=overlap)

    if not join_cols:
        return out

    right = samples_df[["sample_id", *join_cols]].drop_duplicates(
        subset=["sample_id"], keep="first"
    )
    right["sample_id"] = right["sample_id"].astype("string")
    merged = out.merge(right, on="sample_id", how="left", sort=False, validate="many_to_one")
    merged.index = obs.index
    return merged


def write_bundle_summary_tables(
    obs: pd.DataFrame,
    binding: pd.DataFrame | None = None,
    other: pd.DataFrame | None = None,
    *,
    samples_out: Path,
    alleles_out: Path,
    primary_flanks: pd.DataFrame | None = None,
    bulk_proteomics: pd.DataFrame | None = None,
    line_expression: pd.DataFrame | None = None,
    _precomputed_attribution: tuple[pd.Series, pd.Series, pd.DataFrame, np.ndarray] | None = None,
) -> dict[str, Path]:
    """Build and atomically write ``samples.parquet`` and ``alleles.parquet``."""
    samples_df = build_samples_table(
        obs,
        primary_flanks=primary_flanks,
        bulk_proteomics=bulk_proteomics,
        line_expression=line_expression,
        _precomputed_attribution=_precomputed_attribution,
    )
    alleles_df = build_alleles_table(obs, binding=binding, other=other)
    atomic_write_parquet(samples_df, samples_out)
    atomic_write_parquet(alleles_df, alleles_out)
    return {"samples": samples_out, "alleles": alleles_out}


def build_bundle_tables(
    *,
    bundle: str | Path | None = None,
    root=None,
    output_dir: str | Path | None = None,
    publish: bool = False,
) -> dict[str, Path]:
    """Materialize bundle summary tables from an existing bundle (#990, #991, #992).

    Writes ``samples.parquet`` and ``alleles.parquet``, plus ``proteomes.parquet``
    and ``primary_flanks.parquet`` whenever ``peptide_mappings.parquet`` exists in
    the bundle. Published datacache bundles are immutable: pass ``output_dir`` to
    write sidecars outside the bundle, or ``publish=True`` to publish a new
    generation via :func:`hitlist.dataset.update_dataset`.
    """
    import json

    from .dataset import update_dataset
    from .host_flanks import build_primary_flanks_table, build_proteomes_registry

    base = bundle_path(None, root=root, bundle=bundle)
    obs = pd.read_parquet(bundle_path("ms", bundle=base))
    binding = (
        pd.read_parquet(base / "binding.parquet") if (base / "binding.parquet").exists() else None
    )
    other = (
        pd.read_parquet(base / "other_assays.parquet")
        if (base / "other_assays.parquet").exists()
        else None
    )
    bulk_proteomics = (
        pd.read_parquet(base / "bulk_proteomics.parquet")
        if (base / "bulk_proteomics.parquet").exists()
        else None
    )
    line_expression = (
        pd.read_parquet(base / "line_expression.parquet")
        if (base / "line_expression.parquet").exists()
        else None
    )
    mappings_file = base / "peptide_mappings.parquet"
    has_mappings = mappings_file.exists()
    proteomes_df = None
    primary_flanks = None
    if has_mappings:
        mappings_df = pd.read_parquet(mappings_file)
        meta_file = base / "peptide_mappings_meta.json"
        m_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        resolved_root = data_dir() if root is None else Path(root)
        proteomes_df = build_proteomes_registry(
            mappings_df,
            mappings_meta=m_meta,
            root=resolved_root,
        )
        primary_flanks = build_primary_flanks_table(mappings_df)
    elif (base / "primary_flanks.parquet").exists():
        primary_flanks = pd.read_parquet(base / "primary_flanks.parquet")

    if publish:
        if bundle is not None:
            raise ValueError("Cannot combine explicit bundle= with publish=True")
        resolved_root = data_dir() if root is None else Path(root)
        names = ["samples.parquet", "alleles.parquet"]
        if has_mappings:
            names.extend(["proteomes.parquet", "primary_flanks.parquet"])

        def _write():
            written = write_bundle_summary_tables(
                obs,
                binding=binding,
                other=other,
                samples_out=dataset_path("samples.parquet", root=resolved_root),
                alleles_out=dataset_path("alleles.parquet", root=resolved_root),
                primary_flanks=primary_flanks,
                bulk_proteomics=bulk_proteomics,
                line_expression=line_expression,
            )
            if has_mappings and proteomes_df is not None and primary_flanks is not None:
                p_out = dataset_path("proteomes.parquet", root=resolved_root)
                f_out = dataset_path("primary_flanks.parquet", root=resolved_root)
                atomic_write_parquet(proteomes_df, p_out)
                atomic_write_parquet(
                    primary_flanks,
                    f_out,
                    sort_by=("proteome_id", "peptide"),
                    row_group_size=MODALITY_ROW_GROUP_SIZE,
                )
                written["proteomes"] = p_out
                written["primary_flanks"] = f_out
            return written

        return update_dataset(tuple(names), _write, root=resolved_root)

    if output_dir is None:
        raise ValueError(
            "Published bundles are immutable; pass output_dir=... to write standalone tables "
            "or publish=True to publish a new dataset generation."
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = write_bundle_summary_tables(
        obs,
        binding=binding,
        other=other,
        samples_out=out / "samples.parquet",
        alleles_out=out / "alleles.parquet",
        primary_flanks=primary_flanks,
        bulk_proteomics=bulk_proteomics,
        line_expression=line_expression,
    )
    if has_mappings and proteomes_df is not None and primary_flanks is not None:
        p_out = out / "proteomes.parquet"
        f_out = out / "primary_flanks.parquet"
        atomic_write_parquet(proteomes_df, p_out)
        atomic_write_parquet(
            primary_flanks,
            f_out,
            sort_by=("proteome_id", "peptide"),
            row_group_size=MODALITY_ROW_GROUP_SIZE,
        )
        written["proteomes"] = p_out
        written["primary_flanks"] = f_out
    return written
