"""License-free allele pool audit, narrowing, and mono-allelic motif deconvolution (#37).

Provides three composable, source-preserving tools for ``pmid_class_pool`` and
multi-allelic candidate sets without ever overwriting native ``mhc_restriction``,
``sample_mhc``, or ``mhc_allele_set`` columns:

1. :func:`audit_pmid_class_pools`: Quantifies pool sizes and per-PMID burden.
2. :func:`narrow_candidate_pools`: Computes minimal sufficient candidate pools
   within a PMID when corroborated by sample-level genotypes (Option B).
3. :func:`build_monoallelic_motif_models` and :func:`deconvolve_allele_pools`:
   License-free position-specific log-odds (PSSM/PWM) scoring built directly
   from mono-allelic MS ligands, emitting ``predicted_allele_rank1`` and score
   margins while preserving native pools and abstaining whenever a candidate
   pool has incomplete motif coverage (#574) (Options A & C).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
_TOKEN_SPLIT_RE = re.compile(r"[;,\s]+")
_CORROBORATING_PROVENANCES = frozenset({"exact", "sample_allele_match", "peptide_attribution"})


def parse_allele_pool(raw_pool: object) -> tuple[str, ...]:
    """Split a semicolon/comma/whitespace-delimited allele pool into sorted unique tokens."""
    if raw_pool is None:
        return ()
    if isinstance(raw_pool, (list, tuple, set, frozenset)):
        tokens = [str(v).strip() for v in raw_pool if str(v).strip()]
    else:
        try:
            if pd.isna(raw_pool):
                return ()
        except (TypeError, ValueError):
            pass
        text = str(raw_pool).strip()
        if not text:
            return ()
        tokens = [tok.strip() for tok in _TOKEN_SPLIT_RE.split(text) if tok.strip()]
    return tuple(sorted(set(tokens)))


def audit_pmid_class_pools(
    obs_df: pd.DataFrame,
    *,
    pmid_col: str = "pmid",
    peptide_col: str = "peptide",
    pool_col: str = "mhc_allele_set",
    provenance_col: str = "mhc_allele_provenance",
    mhc_class_col: str = "mhc_class",
) -> dict[str, Any]:
    """Audit ``pmid_class_pool`` observations by PMID and pool cardinality (#37)."""
    if provenance_col not in obs_df.columns:
        raise ValueError(f"obs_df missing required column {provenance_col!r}")
    if peptide_col not in obs_df.columns:
        raise ValueError(f"obs_df missing required column {peptide_col!r}")

    prov = obs_df[provenance_col].astype("string").fillna("")
    pool_df = obs_df.loc[prov.eq("pmid_class_pool")].copy()
    if pool_df.empty:
        return {
            "schema_version": SCHEMA_VERSION,
            "n_total_observations": len(obs_df),
            "n_pool_observations": 0,
            "n_pool_peptides": 0,
            "n_pool_pmids": 0,
            "n_singleton_pool_observations": 0,
            "mean_pool_size": 0.0,
            "median_pool_size": 0.0,
            "by_pmid": [],
        }

    if pool_col in pool_df.columns:
        pool_sizes = pool_df[pool_col].map(lambda v: len(parse_allele_pool(v)))
    elif "mhc_allele_set_size" in pool_df.columns:
        pool_sizes = (
            pd.to_numeric(pool_df["mhc_allele_set_size"], errors="coerce").fillna(0).astype(int)
        )
    else:
        pool_sizes = pd.Series(0, index=pool_df.index, dtype=int)
    pool_df["_pool_size"] = pool_sizes

    by_pmid: list[dict[str, Any]] = []
    if pmid_col in pool_df.columns:
        for pmid_val, grp in pool_df.groupby(pmid_col, sort=False):
            classes = (
                sorted({str(v) for v in grp[mhc_class_col].dropna() if str(v)})
                if mhc_class_col in grp.columns
                else []
            )
            by_pmid.append(
                {
                    "pmid": int(float(str(pmid_val))) if pd.notna(pmid_val) else None,
                    "n_observations": len(grp),
                    "n_peptides": int(grp[peptide_col].nunique()),
                    "n_singleton_observations": int((grp["_pool_size"] == 1).sum()),
                    "mean_pool_size": float(grp["_pool_size"].mean()),
                    "max_pool_size": int(grp["_pool_size"].max()),
                    "mhc_classes": classes,
                }
            )
        by_pmid.sort(key=lambda row: (-row["n_observations"], str(row["pmid"])))

    return {
        "schema_version": SCHEMA_VERSION,
        "n_total_observations": len(obs_df),
        "n_pool_observations": len(pool_df),
        "n_pool_peptides": int(pool_df[peptide_col].nunique()),
        "n_pool_pmids": len(by_pmid),
        "n_singleton_pool_observations": int((pool_df["_pool_size"] == 1).sum()),
        "mean_pool_size": float(pool_df["_pool_size"].mean()),
        "median_pool_size": float(pool_df["_pool_size"].median()),
        "by_pmid": by_pmid,
    }


def narrow_candidate_pools(
    obs_df: pd.DataFrame,
    *,
    pmid_col: str = "pmid",
    peptide_col: str = "peptide",
    pool_col: str = "mhc_allele_set",
    provenance_col: str = "mhc_allele_provenance",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute minimal sufficient candidate pools per observation without mutating native columns (#37).

    Within each ``(pmid, peptide)`` group:
    - Non-pool observations keep their existing allele set.
    - ``pmid_class_pool`` observations with a single allele in ``pool_col`` are
      marked ``singleton_pool``.
    - ``pmid_class_pool`` observations whose ``(pmid, peptide)`` also appears
      with corroborated sample-level/exact genotypes in the same PMID narrow
      their candidate pool to the non-empty intersection of the original pool
      and the corroborated genotype sets (Option B).
    """
    required = {pmid_col, peptide_col, pool_col, provenance_col}
    missing = required - set(obs_df.columns)
    if missing:
        raise ValueError(f"obs_df missing required columns: {sorted(missing)}")

    result = obs_df.copy()
    if result.empty:
        result["narrowed_allele_pool"] = pd.Series(dtype="string")
        result["n_narrowed_alleles"] = pd.Series(dtype="int64")
        result["pool_narrowing_basis"] = pd.Series(dtype="string")
        return result, {
            "schema_version": SCHEMA_VERSION,
            "n_rows": 0,
            "n_pool_rows": 0,
            "n_narrowed_rows": 0,
            "n_singleton_pool_rows": 0,
            "counts_by_basis": {},
        }

    # Build corroborated minimal intersection per (pmid, peptide) from exact /
    # sample_allele_match / peptide_attribution rows within the same study.
    corroborated: dict[tuple[Any, str], set[str]] = {}
    prov_vals = result[provenance_col].astype("string").fillna("").tolist()
    pmid_vals = result[pmid_col].tolist()
    pep_vals = result[peptide_col].astype("string").fillna("").tolist()
    parsed_pools = [parse_allele_pool(v) for v in result[pool_col].tolist()]

    for pmid_v, pep_v, prov_v, alleles in zip(pmid_vals, pep_vals, prov_vals, parsed_pools):
        if prov_v in _CORROBORATING_PROVENANCES and alleles and pep_v:
            key = (pmid_v, pep_v)
            allele_set = set(alleles)
            if key not in corroborated:
                corroborated[key] = allele_set
            else:
                inter = corroborated[key] & allele_set
                if inter:
                    corroborated[key] = inter

    narrowed_col: list[str] = []
    narrowed_sizes: list[int] = []
    basis_col: list[str] = []
    n_pool_rows = 0
    n_narrowed_rows = 0
    n_singleton_rows = 0

    for pmid_v, pep_v, prov_v, alleles in zip(pmid_vals, pep_vals, prov_vals, parsed_pools):
        if prov_v != "pmid_class_pool":
            narrowed_col.append(";".join(alleles))
            narrowed_sizes.append(len(alleles))
            basis_col.append("not_class_pool")
            continue

        n_pool_rows += 1
        if not alleles:
            narrowed_col.append("")
            narrowed_sizes.append(0)
            basis_col.append("empty_pool")
            continue
        if len(alleles) == 1:
            narrowed_col.append(alleles[0])
            narrowed_sizes.append(1)
            basis_col.append("singleton_pool")
            n_singleton_rows += 1
            continue

        corr = corroborated.get((pmid_v, pep_v))
        if corr:
            inter = sorted(set(alleles) & corr)
            if inter and len(inter) < len(alleles):
                narrowed_col.append(";".join(inter))
                narrowed_sizes.append(len(inter))
                basis_col.append("within_pmid_sample_intersection")
                n_narrowed_rows += 1
                continue

        narrowed_col.append(";".join(alleles))
        narrowed_sizes.append(len(alleles))
        basis_col.append("unchanged_pool")

    result["narrowed_allele_pool"] = pd.Series(narrowed_col, index=result.index, dtype="string")
    result["n_narrowed_alleles"] = pd.Series(narrowed_sizes, index=result.index, dtype="int64")
    result["pool_narrowing_basis"] = pd.Series(basis_col, index=result.index, dtype="string")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "n_rows": len(result),
        "n_pool_rows": n_pool_rows,
        "n_narrowed_rows": n_narrowed_rows,
        "n_singleton_pool_rows": n_singleton_rows,
        "counts_by_basis": dict(Counter(basis_col)),
    }
    return result, summary


def build_monoallelic_motif_models(
    monoallelic_df: pd.DataFrame,
    *,
    peptide_col: str = "peptide",
    allele_col: str = "mhc_restriction",
    lengths: tuple[int, ...] = (8, 9, 10, 11),
    min_peptides: int = 20,
    pseudocount: float = 0.5,
) -> dict[str, Any]:
    """Build license-free log-odds PSSM/PWM motif models from mono-allelic MS ligands (#37).

    Parameters
    ----------
    monoallelic_df
        DataFrame of single-allele peptides (e.g. mono-allelic 721.221/C1R MS
        ligands). Duplicate ``(allele, peptide)`` pairs are collapsed once.
    lengths
        Peptide lengths to model.
    min_peptides
        Minimum unique canonical-AA peptides required per ``(allele, length)``.
    pseudocount
        Dirichlet pseudocount added to each of the 20 canonical amino acids.
    """
    if peptide_col not in monoallelic_df.columns or allele_col not in monoallelic_df.columns:
        raise ValueError(f"monoallelic_df must contain {peptide_col!r} and {allele_col!r}")
    if min_peptides < 1:
        raise ValueError("min_peptides must be >= 1")
    if pseudocount <= 0:
        raise ValueError("pseudocount must be > 0")

    allowed_lengths = set(lengths)
    valid_aa = set(AMINO_ACIDS)
    dedup = (
        monoallelic_df[[allele_col, peptide_col]]
        .dropna()
        .assign(
            _allele=lambda d: d[allele_col].astype("string").str.strip(),
            _pep=lambda d: d[peptide_col].astype("string").str.strip().str.upper(),
        )
    )
    dedup = dedup.loc[
        dedup["_allele"].ne("")
        & dedup["_pep"].str.len().isin(allowed_lengths)
        & dedup["_pep"].map(lambda s: isinstance(s, str) and set(s) <= valid_aa)
    ][["_allele", "_pep"]].drop_duplicates()

    # Empirical background across all valid training peptides (smoothed with uniform floor).
    bg_counts = np.full(len(AMINO_ACIDS), 1.0, dtype=np.float64)
    for pep in dedup["_pep"].tolist():
        for ch in pep:
            bg_counts[_AA_INDEX[ch]] += 1.0
    bg_freqs = bg_counts / bg_counts.sum()

    models: dict[tuple[str, int], dict[str, Any]] = {}
    for (allele, pep_len), grp in dedup.groupby(
        [dedup["_allele"], dedup["_pep"].str.len()], sort=True
    ):
        peps = grp["_pep"].tolist()
        if len(peps) < min_peptides:
            continue
        length = int(str(pep_len))
        counts = np.full((length, len(AMINO_ACIDS)), float(pseudocount), dtype=np.float64)
        for pep in peps:
            for pos, ch in enumerate(pep):
                counts[pos, _AA_INDEX[ch]] += 1.0
        probs = counts / counts.sum(axis=1, keepdims=True)
        log_odds = np.log2(probs / bg_freqs[np.newaxis, :])
        models[(str(allele), length)] = {
            "allele": str(allele),
            "length": length,
            "n_peptides": len(peps),
            "log_odds": log_odds,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "amino_acids": AMINO_ACIDS,
        "lengths": sorted(allowed_lengths),
        "min_peptides": int(min_peptides),
        "pseudocount": float(pseudocount),
        "background_frequencies": bg_freqs.tolist(),
        "n_models": len(models),
        "n_alleles": len({allele for allele, _ in models}),
        "models": models,
    }


def _score_peptide_with_matrix(peptide: str, log_odds: np.ndarray) -> float:
    total = 0.0
    for pos, ch in enumerate(peptide):
        idx = _AA_INDEX.get(ch)
        if idx is None:
            return float("nan")
        total += float(log_odds[pos, idx])
    return total


def deconvolve_allele_pools(
    pool_df: pd.DataFrame,
    motif_models: dict[str, Any],
    *,
    pool_col: str = "mhc_allele_set",
    peptide_col: str = "peptide",
    min_log_odds_margin: float = 1.5,
    min_rank1_score: float = 0.0,
    max_pool_size: int = 24,
    require_complete_pool: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deconvolve multi-allelic pools using internal PWM motifs while preserving native pools (#37).

    Always preserves native ``pool_col`` / ``mhc_restriction`` / ``sample_mhc``
    untouched and writes computed predictions into explicit ``predicted_allele_*``
    and ``motif_score_*`` columns (Option C).

    When ``require_complete_pool=True`` (default, enforcing #574), abstains with
    ``deconvolution_status="incomplete_motif_coverage"`` whenever ANY candidate
    in a row's pool lacks a motif model for that peptide length.
    """
    if pool_col not in pool_df.columns or peptide_col not in pool_df.columns:
        raise ValueError(f"pool_df must contain {pool_col!r} and {peptide_col!r}")
    models: dict[tuple[str, int], dict[str, Any]] = motif_models.get("models", {})
    allowed_lengths = set(motif_models.get("lengths", ()))

    result = pool_df.copy()
    if result.empty:
        for col, dtype in (
            ("predicted_allele_rank1", "string"),
            ("predicted_allele_rank2", "string"),
            ("motif_score_rank1", "float64"),
            ("motif_score_rank2", "float64"),
            ("motif_score_margin", "float64"),
            ("n_alleles_scored", "int64"),
            ("deconvolution_status", "string"),
        ):
            result[col] = pd.Series(dtype=dtype)
        return result, {
            "schema_version": SCHEMA_VERSION,
            "n_rows": 0,
            "n_assigned_rows": 0,
            "n_abstained_rows": 0,
            "counts_by_status": {},
        }

    valid_aa = set(AMINO_ACIDS)
    rank1_alleles: list[str] = []
    rank2_alleles: list[str] = []
    rank1_scores: list[float] = []
    rank2_scores: list[float] = []
    margins: list[float] = []
    n_scored_list: list[int] = []
    statuses: list[str] = []

    peps = result[peptide_col].astype("string").fillna("").str.strip().str.upper().tolist()
    pools = [parse_allele_pool(v) for v in result[pool_col].tolist()]

    # Cache (peptide, pool) scoring for repeated contexts across rows.
    cache: dict[tuple[str, tuple[str, ...]], tuple[str, str, float, float, float, int, str]] = {}

    for pep, alleles in zip(peps, pools):
        key = (pep, alleles)
        cached = cache.get(key)
        if cached is None:
            if not alleles:
                cached = ("", "", math.nan, math.nan, math.nan, 0, "empty_pool")
            elif len(alleles) == 1:
                allele0 = alleles[0]
                model = models.get((allele0, len(pep)))
                s0 = (
                    _score_peptide_with_matrix(pep, model["log_odds"])
                    if model is not None and set(pep) <= valid_aa
                    else math.nan
                )
                cached = (
                    allele0,
                    "",
                    s0,
                    math.nan,
                    math.nan,
                    1 if model is not None else 0,
                    "singleton_pool",
                )
            elif len(alleles) > max_pool_size:
                cached = ("", "", math.nan, math.nan, math.nan, 0, "pool_too_large")
            elif len(pep) not in allowed_lengths or not (set(pep) <= valid_aa):
                cached = ("", "", math.nan, math.nan, math.nan, 0, "unsupported_length")
            else:
                available = [a for a in alleles if (a, len(pep)) in models]
                if require_complete_pool and len(available) != len(alleles):
                    cached = (
                        "",
                        "",
                        math.nan,
                        math.nan,
                        math.nan,
                        len(available),
                        "incomplete_motif_coverage",
                    )
                elif not available:
                    cached = ("", "", math.nan, math.nan, math.nan, 0, "incomplete_motif_coverage")
                else:
                    scored = [
                        (_score_peptide_with_matrix(pep, models[(a, len(pep))]["log_odds"]), a)
                        for a in available
                    ]
                    scored.sort(key=lambda pair: (-pair[0], pair[1]))
                    s1, a1 = scored[0]
                    if len(scored) >= 2:
                        s2, a2 = scored[1]
                        margin = s1 - s2
                    else:
                        s2, a2 = math.nan, ""
                        margin = math.inf
                    if s1 < min_rank1_score:
                        cached = ("", a2, s1, s2, margin, len(available), "below_min_score")
                    elif len(scored) >= 2 and margin < min_log_odds_margin:
                        cached = ("", a2, s1, s2, margin, len(available), "ambiguous_margin")
                    else:
                        cached = (a1, a2, s1, s2, margin, len(available), "assigned")
            cache[key] = cached

        a1, a2, s1, s2, margin, n_sc, st = cached
        rank1_alleles.append(a1)
        rank2_alleles.append(a2)
        rank1_scores.append(s1)
        rank2_scores.append(s2)
        margins.append(margin)
        n_scored_list.append(n_sc)
        statuses.append(st)

    result["predicted_allele_rank1"] = pd.Series(rank1_alleles, index=result.index, dtype="string")
    result["predicted_allele_rank2"] = pd.Series(rank2_alleles, index=result.index, dtype="string")
    result["motif_score_rank1"] = pd.Series(rank1_scores, index=result.index, dtype="float64")
    result["motif_score_rank2"] = pd.Series(rank2_scores, index=result.index, dtype="float64")
    result["motif_score_margin"] = pd.Series(margins, index=result.index, dtype="float64")
    result["n_alleles_scored"] = pd.Series(n_scored_list, index=result.index, dtype="int64")
    result["deconvolution_status"] = pd.Series(statuses, index=result.index, dtype="string")

    counts = dict(Counter(statuses))
    n_assigned = counts.get("assigned", 0) + counts.get("singleton_pool", 0)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "n_rows": len(result),
        "n_assigned_rows": n_assigned,
        "n_abstained_rows": len(result) - n_assigned,
        "counts_by_status": counts,
    }
    return result, summary


# ---------------------------------------------------------------------------
# Exploratory sample-level HLA genotype deconvolution (#1057)
# ---------------------------------------------------------------------------

#: Strict provenance tag isolating motif-inferred genotypes from experimental typing (#1057).
INFERRED_GENOTYPE_PROVENANCE: str = "motif_inferred_genotype"

#: Strict completeness tag ensuring inferred genotypes are NEVER promoted to ``"complete"`` (#1057).
INFERRED_GENOTYPE_COMPLETENESS: str = "inferred_untyped"

_AA_ASCII_LUT = np.full(256, -1, dtype=np.int16)
for _aa_idx, _aa_ch in enumerate(AMINO_ACIDS):
    _AA_ASCII_LUT[ord(_aa_ch)] = _aa_idx

_LOCUS_RE = re.compile(r"^([A-Za-z0-9]+-[A-Za-z0-9]+)\*")
_TWO_DIGIT_RE = re.compile(r"^([A-Za-z0-9]+-[A-Za-z0-9]+\*[0-9]+)")


def _allele_locus(allele: str) -> str:
    m = _LOCUS_RE.match(str(allele).strip())
    return m.group(1) if m else ""


def _allele_two_digit(allele: str) -> str:
    m = _TWO_DIGIT_RE.match(str(allele).strip())
    return m.group(1) if m else str(allele).strip()


def _score_peptides_against_panel(
    peptides: list[str],
    motif_models: dict[str, Any],
    candidate_alleles: list[str],
) -> tuple[list[str], np.ndarray]:
    """Compute vectorized (n_peptides, n_alleles) log2-odds score matrix (#1057).

    Returns ``(scored_peptides, log2_odds_matrix)`` where missing ``(allele, length)``
    entries are filled with ``-inf`` so an allele without a motif for length ``L``
    never absorbs peptides of length ``L``.
    """
    models: dict[tuple[str, int], dict[str, Any]] = motif_models.get("models", {})
    allowed_lengths = set(motif_models.get("lengths", ()))
    if not peptides or not candidate_alleles or not models:
        return [], np.empty((0, len(candidate_alleles)), dtype=np.float64)

    by_len: dict[int, list[str]] = {}
    for pep in peptides:
        lp = len(pep)
        if lp in allowed_lengths and pep.isascii():
            by_len.setdefault(lp, []).append(pep)

    scored_peps: list[str] = []
    score_blocks: list[np.ndarray] = []
    n_alleles = len(candidate_alleles)

    for length, len_peps in sorted(by_len.items()):
        buf = np.frombuffer("".join(len_peps).encode("ascii"), dtype=np.uint8).reshape(
            len(len_peps), length
        )
        aa_idx = _AA_ASCII_LUT[buf]
        valid = (aa_idx >= 0).all(axis=1)
        if not valid.any():
            continue
        aa_valid = aa_idx[valid]
        valid_peps = [len_peps[int(i)] for i in np.flatnonzero(valid)]

        block = np.full((len(valid_peps), n_alleles), -np.inf, dtype=np.float64)
        avail_indices: list[int] = []
        mats: list[np.ndarray] = []
        for j, allele in enumerate(candidate_alleles):
            m = models.get((allele, length))
            if m is not None:
                avail_indices.append(j)
                mats.append(m["log_odds"])
        if not avail_indices:
            continue
        # tensor: (n_avail, length, 20); aa_valid: (n_valid, length)
        tensor = np.stack(mats, axis=0)
        pos_idx = np.arange(length, dtype=np.int64)[np.newaxis, :]
        # Vectorized lookup -> (n_avail, n_valid, length) summed over length -> (n_valid, n_avail)
        scored_avail = tensor[:, pos_idx, aa_valid].sum(axis=-1).T
        block[:, avail_indices] = scored_avail
        scored_peps.extend(valid_peps)
        score_blocks.append(block)

    if not score_blocks:
        return [], np.empty((0, n_alleles), dtype=np.float64)
    return scored_peps, np.vstack(score_blocks)


def _em_refine_mixture(
    log_lik_selected: np.ndarray,
    *,
    n_iters: int = 20,
    bg_prior_weight: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run EM on a ``(n_peptides, k + 1)`` natural log-likelihood matrix (col 0 = background).

    Returns ``(weights, responsibilities, total_log_likelihood)``.
    """
    _n_peps, n_comp = log_lik_selected.shape
    weights = np.full(n_comp, (1.0 - bg_prior_weight) / max(1, n_comp - 1), dtype=np.float64)
    weights[0] = bg_prior_weight
    if n_comp == 1:
        weights[0] = 1.0

    eps = 1e-12
    resp = np.empty_like(log_lik_selected)
    total_ll = 0.0
    for _ in range(n_iters):
        log_w = np.log(np.maximum(weights, eps))
        joint = log_lik_selected + log_w[np.newaxis, :]
        row_max = np.max(joint, axis=1, keepdims=True)
        shifted = np.exp(joint - row_max)
        row_sum = shifted.sum(axis=1, keepdims=True)
        resp = shifted / np.maximum(row_sum, eps)
        total_ll = float(np.sum(row_max[:, 0] + np.log(np.maximum(row_sum[:, 0], eps))))
        weights = np.maximum(resp.mean(axis=0), eps)
        weights /= weights.sum()
    return weights, resp, total_ll


DEFAULT_LOCUS_MIN_ALLELE_FRACTION: dict[str, float] = {
    "HLA-C": 0.012,
}

DEFAULT_LOCUS_MIN_DELTA_LL: dict[str, float] = {
    "HLA-C": 0.015,
}


def infer_sample_hla_genotype(
    peptides: list[str] | set[str] | pd.Series,
    motif_models: dict[str, Any],
    *,
    candidate_alleles: list[str] | tuple[str, ...] | None = None,
    min_peptides: int = 100,
    max_alleles: int = 6,
    max_per_locus: int = 2,
    enforce_diploid_loci: bool = True,
    min_allele_fraction: float = 0.03,
    min_mean_log_odds: float = 2.5,
    min_delta_ll_per_peptide: float = 0.04,
    locus_min_allele_fraction: dict[str, float] | None = None,
    locus_min_delta_ll: dict[str, float] | None = None,
    refine_swaps: bool = True,
    em_iters: int = 20,
) -> dict[str, Any]:
    """Infer advisory sample-level HLA genotype from eluted peptides via mixture-of-PWMs (#1057).

    Strictly exploratory and non-circular:
    - Uses only empirical mono-allelic PSSM/PWM models built by
      :func:`build_monoallelic_motif_models` (no external black-box predictor).
    - NEVER mutates native allele columns and ALWAYS stamps
      ``inferred_mhc_provenance="motif_inferred_genotype"``,
      ``inferred_mhc_completeness="inferred_untyped"``,
      ``is_predicted_restriction=True``, and ``training_eligible=False``.
    """
    models: dict[tuple[str, int], dict[str, Any]] = motif_models.get("models", {})
    if candidate_alleles is None:
        panel = sorted({allele for allele, _ in models})
    else:
        available_set = {allele for allele, _ in models}
        panel = sorted(
            {str(a).strip() for a in candidate_alleles if str(a).strip() in available_set}
        )

    clean_peps = sorted(
        {
            str(p).strip().upper()
            for p in peptides
            if p is not None and not (isinstance(p, float) and math.isnan(p)) and str(p).strip()
        }
    )

    def _abstain(status: str, n_scored: int = 0) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "inference_status": status,
            "inferred_mhc_allele_set": "",
            "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
            "inferred_mhc_completeness": INFERRED_GENOTYPE_COMPLETENESS,
            "is_predicted_restriction": True,
            "training_eligible": False,
            "sample_ploidy_flag": "undetermined",
            "n_input_peptides": len(clean_peps),
            "n_peptides_scored": n_scored,
            "n_alleles_inferred": 0,
            "n_panel_alleles": len(panel),
            "background_weight": 1.0,
            "total_log_likelihood": 0.0,
            "per_allele": [],
        }

    if not panel:
        return _abstain("empty_panel")

    scored_peps, log2_scores = _score_peptides_against_panel(clean_peps, motif_models, panel)
    n_scored = len(scored_peps)
    if n_scored < min_peptides:
        return _abstain("insufficient_peptides", n_scored=n_scored)

    # Convert log2-odds to natural log-likelihood ratios relative to background (0.0).
    ln2 = math.log(2.0)
    cand_ll = log2_scores * ln2  # shape (n_scored, n_panel)
    bg_ll = np.zeros((n_scored, 1), dtype=np.float64)

    eff_locus_min_frac = (
        dict(DEFAULT_LOCUS_MIN_ALLELE_FRACTION)
        if locus_min_allele_fraction is None
        else dict(locus_min_allele_fraction)
    )
    eff_locus_min_delta = (
        dict(DEFAULT_LOCUS_MIN_DELTA_LL) if locus_min_delta_ll is None else dict(locus_min_delta_ll)
    )
    panel_loci = [_allele_locus(a) for a in panel]
    panel_min_frac = np.array(
        [
            min(min_allele_fraction, eff_locus_min_frac.get(loc, min_allele_fraction))
            for loc in panel_loci
        ],
        dtype=np.float64,
    )
    panel_min_delta = np.array(
        [
            min(min_delta_ll_per_peptide, eff_locus_min_delta.get(loc, min_delta_ll_per_peptide))
            for loc in panel_loci
        ],
        dtype=np.float64,
    )

    selected_idx: list[int] = []
    selected_gains: list[float] = []
    locus_counts: dict[str, int] = {}

    cur_ll_mat = bg_ll
    cur_weights, cur_resp, cur_total_ll = _em_refine_mixture(cur_ll_mat, n_iters=1)
    # Current per-peptide mixture log-likelihood: log(sum_k w_k exp(ll_ik))
    cur_mix_ll = np.zeros(n_scored, dtype=np.float64)
    # Multi-scale probe weights: 0.15 catches dominant HLA-A/B components while 0.04
    # recovers low-expression HLA-C alleles (~1-4% of eluted peptides) without losing power.
    probe_alphas = (0.15, 0.04)
    probe_params = [(math.log(1.0 - a), math.log(a)) for a in probe_alphas]
    log_1ma, log_a = probe_params[0]

    def _compute_mix_ll(ll_mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
        log_w = np.log(np.maximum(weights, 1e-12))
        joint = ll_mat + log_w[np.newaxis, :]
        rmax = np.max(joint, axis=1)
        return rmax + np.log(np.maximum(np.exp(joint - rmax[:, np.newaxis]).sum(axis=1), 1e-12))

    def _eligible_mask(rejected: set[int]) -> np.ndarray:
        mask = np.ones(len(panel), dtype=bool)
        for idx_s in selected_idx:
            mask[idx_s] = False
        for idx_r in rejected:
            mask[idx_r] = False
        if enforce_diploid_loci:
            for j, loc in enumerate(panel_loci):
                if not mask[j]:
                    continue
                if loc and locus_counts.get(loc, 0) >= max_per_locus:
                    mask[j] = False
        return mask

    rejected_idx: set[int] = set()
    while len(selected_idx) < max_alleles:
        elig = _eligible_mask(rejected_idx)
        if not elig.any():
            break
        elig_indices = np.flatnonzero(elig)
        cand_slice = cand_ll[:, elig_indices]  # (n_scored, n_elig)
        base_sum = float(cur_mix_ll.sum())
        gains = np.full(len(elig_indices), -np.inf, dtype=np.float64)
        for l_1ma, l_a in probe_params:
            proposed = np.logaddexp(cur_mix_ll[:, np.newaxis] + l_1ma, cand_slice + l_a)
            g = (proposed.sum(axis=0) - base_sum) / float(n_scored)
            gains = np.maximum(gains, g)

        # Normalize against each candidate's locus-specific delta-LL floor so an eligible
        # low-abundance HLA-C motif isn't stopped by a flat HLA-A/B threshold.
        req_deltas = panel_min_delta[elig_indices]
        passing = gains >= req_deltas
        if not passing.any():
            break
        passing_pos = np.flatnonzero(passing)
        best_pos = int(passing_pos[int(np.argmax(gains[passing_pos]))])
        best_gain = float(gains[best_pos])
        best_j = int(elig_indices[best_pos])

        trial_idx = [*selected_idx, best_j]
        trial_ll_mat = np.hstack([bg_ll, cand_ll[:, trial_idx]])
        trial_weights, trial_resp, trial_total_ll = _em_refine_mixture(
            trial_ll_mat, n_iters=em_iters
        )

        # Verify the newly added allele earns sufficient mixture weight AND anchor enrichment.
        new_comp = len(trial_idx)  # 0 is bg; 1..k are selected alleles
        new_weight = float(trial_weights[new_comp])
        hard_assign = np.argmax(trial_resp, axis=1)
        assigned_mask = hard_assign == new_comp
        n_assigned = int(assigned_mask.sum())
        req_frac = float(panel_min_frac[best_j])
        # Low-abundance components (<min_allele_fraction) require slightly stronger anchor bits
        # so trace noise peptides do not trigger false HLA-C calls.
        req_bits = min_mean_log_odds + (0.4 if new_weight < min_allele_fraction else 0.0)
        mean_bits = (
            float(np.mean(log2_scores[assigned_mask, best_j])) if n_assigned > 0 else -np.inf
        )
        if n_assigned == 0 or new_weight < req_frac or mean_bits < req_bits:
            rejected_idx.add(best_j)
            continue

        selected_idx = trial_idx
        selected_gains.append(best_gain)
        loc = panel_loci[best_j]
        if loc:
            locus_counts[loc] = locus_counts.get(loc, 0) + 1
        cur_ll_mat = trial_ll_mat
        cur_weights = trial_weights
        cur_resp = trial_resp
        cur_total_ll = trial_total_ll
        cur_mix_ll = _compute_mix_ll(cur_ll_mat, cur_weights)

    if not selected_idx:
        return _abstain("no_enriched_motif", n_scored=n_scored)

    # Prune any earlier allele whose final refined weight fell below its locus threshold.
    keep_positions = [
        pos
        for pos, j in enumerate(selected_idx)
        if float(cur_weights[pos + 1]) >= float(panel_min_frac[j])
    ]
    if len(keep_positions) < len(selected_idx) and keep_positions:
        selected_idx = [selected_idx[p] for p in keep_positions]
        selected_gains = [selected_gains[p] for p in keep_positions]
        cur_ll_mat = np.hstack([bg_ll, cand_ll[:, selected_idx]])
        cur_weights, cur_resp, cur_total_ll = _em_refine_mixture(cur_ll_mat, n_iters=em_iters)
        cur_mix_ll = _compute_mix_ll(cur_ll_mat, cur_weights)

    # Optional 1-swap refinement pass: tests replacing each selected allele with close
    # same-locus alternatives to eliminate greedy sub-allelic lock-in (e.g. A*02:01 vs A*02:06).
    if refine_swaps and len(selected_idx) >= 1:
        selected_set = set(selected_idx)
        for pos in range(len(selected_idx)):
            cur_j = selected_idx[pos]
            cur_loc = panel_loci[cur_j]
            same_locus_alts = [
                j for j, loc in enumerate(panel_loci) if loc == cur_loc and j not in selected_set
            ]
            if not same_locus_alts:
                continue
            other_idx = [selected_idx[p] for p in range(len(selected_idx)) if p != pos]
            base_mat = np.hstack([bg_ll, cand_ll[:, other_idx]]) if other_idx else bg_ll
            base_w, _, _ = _em_refine_mixture(base_mat, n_iters=max(5, em_iters // 2))
            base_mix_ll = _compute_mix_ll(base_mat, base_w)
            alt_arr = np.array(same_locus_alts, dtype=np.int64)
            alt_prop = np.logaddexp(
                base_mix_ll[:, np.newaxis] + log_1ma, cand_ll[:, alt_arr] + log_a
            )
            alt_scores = alt_prop.sum(axis=0)
            # Evaluate the top-3 same-locus alternatives with exact EM.
            top_k = np.argsort(alt_scores)[::-1][:3]
            best_swap_j = cur_j
            best_swap_ll = cur_total_ll
            best_swap_state = None
            for k_idx in top_k:
                cand_j = int(alt_arr[int(k_idx)])
                trial = list(selected_idx)
                trial[pos] = cand_j
                t_mat = np.hstack([bg_ll, cand_ll[:, trial]])
                t_w, t_r, t_ll = _em_refine_mixture(t_mat, n_iters=em_iters)
                if t_ll > best_swap_ll + 1e-3 and float(t_w[pos + 1]) >= float(
                    panel_min_frac[cand_j]
                ):
                    t_hard = np.argmax(t_r, axis=1)
                    t_mask = t_hard == (pos + 1)
                    if (
                        int(t_mask.sum()) > 0
                        and float(np.mean(log2_scores[t_mask, cand_j])) >= min_mean_log_odds
                    ):
                        best_swap_j = cand_j
                        best_swap_ll = t_ll
                        best_swap_state = (trial, t_mat, t_w, t_r, t_ll)
            if best_swap_state is not None and best_swap_j != cur_j:
                selected_set.discard(cur_j)
                selected_set.add(best_swap_j)
                selected_idx, cur_ll_mat, cur_weights, cur_resp, cur_total_ll = best_swap_state
                cur_mix_ll = _compute_mix_ll(cur_ll_mat, cur_weights)

    # Multi-donor / pooled sample diagnostic: after reaching max_alleles, test whether
    # unselected alleles still yield strong residual log-likelihood gain.
    ploidy_flag = "diploid_compatible"
    if len(selected_idx) >= max_alleles:
        rem_mask = np.ones(len(panel), dtype=bool)
        for idx_s in selected_idx:
            rem_mask[idx_s] = False
        if rem_mask.any():
            rem_idx = np.flatnonzero(rem_mask)
            rem_prop = np.logaddexp(
                cur_mix_ll[:, np.newaxis] + log_1ma, cand_ll[:, rem_idx] + log_a
            )
            rem_max_gain = float(
                np.max((rem_prop.sum(axis=0) - cur_mix_ll.sum()) / float(n_scored))
            )
            if rem_max_gain >= min_delta_ll_per_peptide * 1.5:
                ploidy_flag = "multi_donor_or_pooled"

    hard_assign = np.argmax(cur_resp, axis=1)
    per_allele: list[dict[str, Any]] = []
    for pos, j in enumerate(selected_idx):
        comp_id = pos + 1
        assigned_mask = hard_assign == comp_id
        n_assigned = int(assigned_mask.sum())
        mean_bits = float(np.mean(log2_scores[assigned_mask, j])) if n_assigned > 0 else math.nan
        allele_name = panel[j]
        per_allele.append(
            {
                "allele": allele_name,
                "locus": _allele_locus(allele_name),
                "two_digit": _allele_two_digit(allele_name),
                "mixture_weight": float(cur_weights[comp_id]),
                "n_assigned_peptides": n_assigned,
                "mean_log_odds": mean_bits,
                "delta_log_likelihood_per_peptide": float(selected_gains[pos]),
            }
        )
    per_allele.sort(key=lambda r: (-r["mixture_weight"], r["allele"]))
    inferred_alleles = sorted(r["allele"] for r in per_allele)

    return {
        "schema_version": SCHEMA_VERSION,
        "inference_status": "inferred",
        "inferred_mhc_allele_set": ";".join(inferred_alleles),
        "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
        "inferred_mhc_completeness": INFERRED_GENOTYPE_COMPLETENESS,
        "is_predicted_restriction": True,
        "training_eligible": False,
        "sample_ploidy_flag": ploidy_flag,
        "n_input_peptides": len(clean_peps),
        "n_peptides_scored": n_scored,
        "n_alleles_inferred": len(inferred_alleles),
        "n_panel_alleles": len(panel),
        "background_weight": float(cur_weights[0]),
        "total_log_likelihood": float(cur_total_ll),
        "per_allele": per_allele,
    }


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "n_tp": tp, "n_fp": fp, "n_fn": fn}


def benchmark_sample_genotype_deconvolution(
    samples_peptides: list[dict[str, Any]],
    motif_models: dict[str, Any],
    *,
    candidate_alleles: list[str] | tuple[str, ...] | None = None,
    **infer_kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Benchmark :func:`infer_sample_hla_genotype` on ground-truth typed diploid samples (#1057).

    Each item in ``samples_peptides`` must provide:
    - ``sample_id`` (str)
    - ``true_alleles`` (str or iterable of canonical alleles)
    - ``peptides`` (iterable of eluted peptide sequences)
    """
    panel = set(
        candidate_alleles
        if candidate_alleles is not None
        else {allele for allele, _ in motif_models.get("models", {})}
    )

    tp4 = fp4 = fn4 = 0
    tp2 = fp2 = fn2 = 0
    locus_counts: dict[str, list[int]] = {}
    rows: list[dict[str, Any]] = []

    for item in samples_peptides:
        sid = str(item["sample_id"])
        true_all = set(parse_allele_pool(item["true_alleles"]))
        true_in_panel = true_all & panel
        res = infer_sample_hla_genotype(
            item["peptides"],
            motif_models,
            candidate_alleles=sorted(panel),
            **infer_kwargs,
        )
        pred_all = set(parse_allele_pool(res["inferred_mhc_allele_set"]))

        s_tp4 = len(pred_all & true_all)
        s_fp4 = len(pred_all - true_all)
        s_fn4 = len(true_all - pred_all)
        tp4 += s_tp4
        fp4 += s_fp4
        fn4 += s_fn4

        true_2d = {_allele_two_digit(a) for a in true_all}
        pred_2d = {_allele_two_digit(a) for a in pred_all}
        s_tp2 = len(pred_2d & true_2d)
        s_fp2 = len(pred_2d - true_2d)
        s_fn2 = len(true_2d - pred_2d)
        tp2 += s_tp2
        fp2 += s_fp2
        fn2 += s_fn2

        for loc in sorted({_allele_locus(a) for a in (true_all | pred_all)} - {""}):
            t_loc = {a for a in true_all if _allele_locus(a) == loc}
            p_loc = {a for a in pred_all if _allele_locus(a) == loc}
            c = locus_counts.setdefault(loc, [0, 0, 0])
            c[0] += len(t_loc & p_loc)
            c[1] += len(p_loc - t_loc)
            c[2] += len(t_loc - p_loc)

        rows.append(
            {
                "sample_id": sid,
                "inference_status": res["inference_status"],
                "sample_ploidy_flag": res["sample_ploidy_flag"],
                "n_peptides_scored": res["n_peptides_scored"],
                "n_true_alleles": len(true_all),
                "n_true_alleles_in_panel": len(true_in_panel),
                "n_inferred_alleles": len(pred_all),
                "true_mhc_allele_set": ";".join(sorted(true_all)),
                "inferred_mhc_allele_set": res["inferred_mhc_allele_set"],
                "precision_4digit": _prf(s_tp4, s_fp4, s_fn4)["precision"],
                "recall_4digit": _prf(s_tp4, s_fp4, s_fn4)["recall"],
                "f1_4digit": _prf(s_tp4, s_fp4, s_fn4)["f1"],
                "precision_2digit": _prf(s_tp2, s_fp2, s_fn2)["precision"],
                "recall_2digit": _prf(s_tp2, s_fp2, s_fn2)["recall"],
                "f1_2digit": _prf(s_tp2, s_fp2, s_fn2)["f1"],
                "training_eligible": False,
            }
        )

    per_sample_df = pd.DataFrame(rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "n_samples": len(rows),
        "n_inferred_samples": sum(1 for r in rows if r["inference_status"] == "inferred"),
        "four_digit": _prf(tp4, fp4, fn4),
        "two_digit": _prf(tp2, fp2, fn2),
        "by_locus_4digit": {loc: _prf(*counts) for loc, counts in sorted(locus_counts.items())},
        "training_eligible": False,
    }
    return per_sample_df, summary


def audit_sample_genotype_concordance(
    peptides: list[str] | set[str] | pd.Series,
    reported_alleles: str | list[str] | tuple[str, ...] | set[str],
    motif_models: dict[str, Any],
    *,
    candidate_alleles: list[str] | tuple[str, ...] | None = None,
    min_peptides: int = 100,
    min_unexplained_weight: float = 0.08,
    min_explained_fraction_concordant: float = 0.65,
    **infer_kwargs: Any,
) -> dict[str, Any]:
    """QC concordance audit comparing a typed sample's eluted repertoire vs reported HLA typing (#1057).

    Strictly non-circular QC diagnostic (never mutates curated ``mhc_allele_set``;
    always stamps ``is_predicted_restriction=True`` and ``training_eligible=False``):
    - Detects incomplete typing (e.g. a sample listing only 1 allele whose eluted
      repertoire carries strong unexplained motifs from additional HLA alleles).
    - Detects cell-line misidentification or allele swap errors (when reported
      alleles fail to explain the eluted repertoire and distinct motifs dominate).
    """
    reported_set = set(parse_allele_pool(reported_alleles))
    models: dict[tuple[str, int], dict[str, Any]] = motif_models.get("models", {})
    panel = (
        sorted({allele for allele, _ in models})
        if candidate_alleles is None
        else sorted({str(a).strip() for a in candidate_alleles if str(a).strip()})
    )
    panel_set = set(panel)
    reported_in_panel = sorted(reported_set & panel_set)

    inferred = infer_sample_hla_genotype(
        peptides,
        motif_models,
        candidate_alleles=panel,
        min_peptides=min_peptides,
        **infer_kwargs,
    )
    if inferred["inference_status"] != "inferred":
        return {
            "schema_version": SCHEMA_VERSION,
            "concordance_status": inferred["inference_status"],
            "reported_mhc_allele_set": ";".join(sorted(reported_set)),
            "inferred_mhc_allele_set": inferred["inferred_mhc_allele_set"],
            "n_peptides_scored": inferred["n_peptides_scored"],
            "n_reported_alleles": len(reported_set),
            "n_reported_in_panel": len(reported_in_panel),
            "reported_explained_fraction": 0.0,
            "matched_4digit_alleles": [],
            "matched_2digit_alleles": [],
            "unexplained_inferred_alleles": [],
            "missing_reported_alleles": sorted(reported_in_panel),
            "sample_ploidy_flag": inferred["sample_ploidy_flag"],
            "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
            "is_predicted_restriction": True,
            "training_eligible": False,
        }

    # Measure what fraction of scored peptides are explained by reported_in_panel alone.
    clean_peps = sorted(
        {
            str(p).strip().upper()
            for p in peptides
            if p is not None and not (isinstance(p, float) and math.isnan(p)) and str(p).strip()
        }
    )
    reported_explained_fraction = 0.0
    if reported_in_panel:
        scored_peps, rep_log2 = _score_peptides_against_panel(
            clean_peps, motif_models, reported_in_panel
        )
        if scored_peps:
            rep_ll = np.hstack(
                [np.zeros((len(scored_peps), 1), dtype=np.float64), rep_log2 * math.log(2.0)]
            )
            rep_w, _, _ = _em_refine_mixture(rep_ll, n_iters=20)
            reported_explained_fraction = float(1.0 - rep_w[0])

    inferred_per = inferred["per_allele"]
    inferred_set = {r["allele"] for r in inferred_per}
    reported_2d = {_allele_two_digit(a) for a in reported_set}

    matched_4d = sorted(inferred_set & reported_set)
    matched_2d = sorted(a for a in inferred_set if _allele_two_digit(a) in reported_2d)
    unexplained = [
        r
        for r in inferred_per
        if _allele_two_digit(r["allele"]) not in reported_2d
        and float(r["mixture_weight"]) >= min_unexplained_weight
    ]
    missing_reported = sorted(
        a
        for a in reported_in_panel
        if _allele_two_digit(a) not in {_allele_two_digit(x) for x in inferred_set}
    )

    if not reported_in_panel:
        status = "reported_alleles_not_in_panel"
    elif not matched_2d and unexplained:
        status = "mismatch_suspected"
    elif unexplained and (
        reported_explained_fraction < min_explained_fraction_concordant or len(unexplained) >= 2
    ):
        status = "incomplete_typing_suspected" if matched_2d else "mismatch_suspected"
    elif not unexplained and (
        reported_explained_fraction >= min_explained_fraction_concordant or len(matched_2d) > 0
    ):
        status = "concordant"
    else:
        status = "partial_concordance"

    return {
        "schema_version": SCHEMA_VERSION,
        "concordance_status": status,
        "reported_mhc_allele_set": ";".join(sorted(reported_set)),
        "inferred_mhc_allele_set": inferred["inferred_mhc_allele_set"],
        "n_peptides_scored": inferred["n_peptides_scored"],
        "n_reported_alleles": len(reported_set),
        "n_reported_in_panel": len(reported_in_panel),
        "reported_explained_fraction": reported_explained_fraction,
        "matched_4digit_alleles": matched_4d,
        "matched_2digit_alleles": matched_2d,
        "unexplained_inferred_alleles": [r["allele"] for r in unexplained],
        "missing_reported_alleles": missing_reported,
        "sample_ploidy_flag": inferred["sample_ploidy_flag"],
        "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
        "is_predicted_restriction": True,
        "training_eligible": False,
    }


def disambiguate_serotype_sample(
    peptides: list[str] | set[str] | pd.Series,
    serotype_group: str,
    motif_models: dict[str, Any],
    *,
    min_peptides: int = 50,
    min_mean_log_odds: float = 2.0,
) -> dict[str, Any]:
    """Advisory 2-digit / serotype -> 4-digit subtype ranking for ``serotype_only`` samples (#1057).

    Constrains candidate scoring strictly to panel alleles matching ``serotype_group``
    (e.g. ``"HLA-B*44"`` or ``"HLA-A*02"``) and ranks subtypes by per-peptide natural
    log-likelihood and log-likelihood margin against the runner-up. Strictly advisory:
    always sets ``is_predicted_restriction=True`` and ``training_eligible=False``.
    """
    target_2d = _allele_two_digit(str(serotype_group).strip())
    models: dict[tuple[str, int], dict[str, Any]] = motif_models.get("models", {})
    matching_alleles = sorted(
        {allele for allele, _ in models if _allele_two_digit(allele) == target_2d}
    )

    clean_peps = sorted(
        {
            str(p).strip().upper()
            for p in peptides
            if p is not None and not (isinstance(p, float) and math.isnan(p)) and str(p).strip()
        }
    )
    if not matching_alleles:
        return {
            "schema_version": SCHEMA_VERSION,
            "disambiguation_status": "no_matching_panel_subtypes",
            "serotype_group": target_2d,
            "n_peptides_scored": 0,
            "n_candidate_subtypes": 0,
            "top_subtype": "",
            "runner_up_subtype": "",
            "margin_ll_per_peptide": 0.0,
            "ranked_subtypes": [],
            "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
            "inferred_mhc_completeness": INFERRED_GENOTYPE_COMPLETENESS,
            "is_predicted_restriction": True,
            "training_eligible": False,
        }

    scored_peps, log2_scores = _score_peptides_against_panel(
        clean_peps, motif_models, matching_alleles
    )
    n_scored = len(scored_peps)
    if n_scored < min_peptides:
        return {
            "schema_version": SCHEMA_VERSION,
            "disambiguation_status": "insufficient_peptides",
            "serotype_group": target_2d,
            "n_peptides_scored": n_scored,
            "n_candidate_subtypes": len(matching_alleles),
            "top_subtype": "",
            "runner_up_subtype": "",
            "margin_ll_per_peptide": 0.0,
            "ranked_subtypes": [],
            "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
            "inferred_mhc_completeness": INFERRED_GENOTYPE_COMPLETENESS,
            "is_predicted_restriction": True,
            "training_eligible": False,
        }

    ln2 = math.log(2.0)
    bg_ll = np.zeros((n_scored, 1), dtype=np.float64)
    ranked: list[dict[str, Any]] = []
    for j, allele in enumerate(matching_alleles):
        col_ll = log2_scores[:, j : j + 1] * ln2
        mat = np.hstack([bg_ll, col_ll])
        w, resp, total_ll = _em_refine_mixture(mat, n_iters=20)
        hard = np.argmax(resp, axis=1) == 1
        mean_bits = float(np.mean(log2_scores[hard, j])) if int(hard.sum()) > 0 else -np.inf
        ranked.append(
            {
                "allele": allele,
                "ll_per_peptide": float(total_ll) / float(n_scored),
                "mixture_weight": float(w[1]),
                "n_assigned_peptides": int(hard.sum()),
                "mean_log_odds": mean_bits,
            }
        )
    ranked.sort(key=lambda r: (-r["ll_per_peptide"], r["allele"]))

    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = (
        float(top["ll_per_peptide"] - runner_up["ll_per_peptide"])
        if runner_up is not None
        else float(top["ll_per_peptide"])
    )
    status = (
        "disambiguated"
        if top["mean_log_odds"] >= min_mean_log_odds and top["mixture_weight"] >= 0.05
        else "no_enriched_subtype"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "disambiguation_status": status,
        "serotype_group": target_2d,
        "n_peptides_scored": n_scored,
        "n_candidate_subtypes": len(matching_alleles),
        "top_subtype": top["allele"] if status == "disambiguated" else "",
        "runner_up_subtype": runner_up["allele"] if runner_up is not None else "",
        "margin_ll_per_peptide": margin,
        "ranked_subtypes": ranked,
        "inferred_mhc_provenance": INFERRED_GENOTYPE_PROVENANCE,
        "inferred_mhc_completeness": INFERRED_GENOTYPE_COMPLETENESS,
        "is_predicted_restriction": True,
        "training_eligible": False,
    }
