# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""Retro-predictor: reassign class-only peptides to their best-scoring
HLA allele using MHCflurry (primary) or NetMHCpan (optional binary).

Class-only peptides are those annotated in IEDB with
``mhc_restriction == "HLA class I"`` (or "HLA class II") — the paper
authors knew the class but did not commit to a specific allele.  For
peptides from multi-allelic samples, we can often recover the likely
allele by running a binding predictor against the sample's experimental
MHC candidates. Independently reported cellular typing is preserved as
metadata; excluded background alleles do not enter the prediction.

Recovery needs a candidate space we actually have.  Two conditions gate it:
the row must belong to an identified sample rather than a study-wide pool
(#520, #563), and every class-I candidate that sample reported must name a
protein a backend can score (#574).  Where either fails the reassignment
abstains — no prediction and no best allele — because the best of a
knowingly incomplete candidate set is not the best.

The TLAKFSPYL example from our audit: IEDB class-only, sample contains
A*02:01 and A*24:02 (among others).  MHCflurry gives A*02:01 a rank
of 0.03 (strong binder) vs A*24:02 at 2.65 — the peptide is almost
certainly an A*02:01 ligand.

Usage::

    hitlist reassign-alleles -o reassigned.csv
    hitlist reassign-alleles --method netmhcpan --mhc-class I
"""

from __future__ import annotations

import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .curation import MHC_TYPING_COLUMNS, class_i_prediction_scope
from .pandas_utils import fillna_scalar_safe

#: The context a prediction belongs to.
#:
#: ``mhc_basis`` stays in the key. #564's review proposed removing it, on the
#: grounds that the exporter rewrites it per row and could split one context in
#: two; under the ``sample_mhc_origin`` guard below it cannot, because the
#: exporter blanks ``mhc_basis`` exactly where ``mhc`` was empty before the pool
#: fill -- rows this function already excludes as ``class_pool`` or drops for
#: having no candidates. Dropping it from the key is not neutral either: two
#: rows of one context that genuinely disagree would be deduplicated to
#: whichever landed first, making the reported basis depend on row order.
_CONTEXT_COLUMNS = ["peptide", "pmid", "sample_label", "sample_mhc", *MHC_TYPING_COLUMNS]
_RESULT_COLUMNS = [
    *_CONTEXT_COLUMNS,
    "n_alleles_tested",
    "best_allele",
    "best_affinity_nM",
    "best_presentation_percentile",
    "is_strong_binder",
    "is_weak_binder",
]


def _predictable_class_i_alleles(sample_mhc: str | None) -> list[str]:
    """Class-I candidates to score for one sample, or none if it must abstain.

    The rule itself lives in :func:`hitlist.curation.class_i_prediction_scope`,
    beside the parse it depends on; this is only the adapter that turns an
    ineligible scope into "no candidates" for the row filter below.
    """
    scope = class_i_prediction_scope(sample_mhc)
    return list(scope.scorable) if scope.is_eligible else []


def _abstention_reason(sample_mhc, max_alleles_per_sample: int) -> str:
    """Why this candidate list yields no prediction, or ``""`` if it does.

    Every reason is named.  A context that disappears for one of them looks
    exactly like a study with no class-only peptides, which is the failure mode
    the tally exists to prevent (#574).
    """
    scope = class_i_prediction_scope(sample_mhc)
    if scope.is_eligible:
        if len(scope.scorable) > max_alleles_per_sample:
            return "more candidates than max_alleles_per_sample"
        return ""
    if scope.unscorable:
        return "unresolved class-I candidates"
    return "no class-I candidate that could present a peptide"


def _warn_about_abstentions(target: pd.DataFrame, max_alleles_per_sample: int) -> None:
    """Report contexts that reach the predictor boundary and get no prediction.

    Counted after the peptide-length and allele-count filters, so the tally is
    of contexts that would otherwise have been predicted -- counting before
    them reported rows that were never candidates in the first place.  Both a
    context count and an observation count are given: contexts are the unit of
    the result, observations the unit of the input.
    """
    if target.empty:
        return
    reasons = target["sample_mhc"].map(
        lambda field: _abstention_reason(field, max_alleles_per_sample)
    )
    skipped = target[reasons.ne("")]
    if skipped.empty:
        return
    n_observations = len(skipped)
    n_contexts = len(skipped[_CONTEXT_COLUMNS].drop_duplicates())
    by_reason = reasons[reasons.ne("")].value_counts()
    detail = "; ".join(
        f"{reason} ({count:,} observations, e.g. "
        f"{', '.join(sorted(_scope_designations(skipped, reasons, str(reason)))[:4])})"
        for reason, count in by_reason.items()
    )
    warnings.warn(
        f"Reassignment abstained on {n_contexts:,} peptide/sample contexts "
        f"({n_observations:,} observations): {detail} (#574)",
        stacklevel=3,
    )


def _scope_designations(skipped: pd.DataFrame, reasons: pd.Series, reason: str) -> set[str]:
    """Designations responsible for one abstention reason, for the message."""
    fields = skipped.loc[reasons[reasons.eq(reason)].index, "sample_mhc"].unique()
    names: set[str] = set()
    for field in fields:
        scope = class_i_prediction_scope(field)
        names.update(scope.unscorable or scope.scorable or {str(field)})
    return names


def _predict_mhcflurry(pairs: pd.DataFrame) -> pd.DataFrame:
    """Run MHCflurry on a (peptide, allele) cross-product DataFrame.

    Returns per-row score: affinity_nM, presentation_percentile.  Keeps
    the caller's index.
    """
    import importlib

    try:
        mhcflurry = importlib.import_module("mhcflurry")
        Class1PresentationPredictor = mhcflurry.Class1PresentationPredictor
    except ImportError as e:
        raise RuntimeError(
            "mhcflurry not installed.  Install with: pip install mhcflurry && "
            "mhcflurry-downloads fetch"
        ) from e

    predictor = Class1PresentationPredictor.load()
    pairs = pairs.reset_index(drop=True).copy()
    pairs["affinity_nM"] = np.nan
    pairs["presentation_percentile"] = np.nan

    # MHCflurry's affinity model only handles a fixed peptide-length range
    # (currently 5-15); anything outside it raises rather than returning a
    # score. One atypical-length MS hit shouldn't abort scoring the rest of
    # the batch -- leave it NaN, same as a predictor failure, rather than
    # crashing the whole query (#488).
    min_len, max_len = predictor.affinity_predictor.supported_peptide_lengths
    scorable = pairs["peptide"].str.len().between(min_len, max_len)
    if not scorable.any():
        return pairs

    # Class1PresentationPredictor.predict()'s `alleles` only accepts a flat
    # list of <=6 allele strings (one shared genotype tried against every
    # peptide) or a dict of sample_name -> alleles paired with
    # `sample_names` saying which peptide goes with which sample (#488).
    # Each row here wants its own specific allele, not a shared genotype, so
    # key the dict by allele (a one-allele "sample") and use each row's own
    # allele as its sample_names entry -- a flat list of one-element lists
    # looks like neither shape and silently gets treated as the first,
    # capping at 6 *rows* rather than 6 alleles per genotype.
    scored_rows = pairs[scorable]
    unique_alleles = scored_rows["allele"].unique()
    out = predictor.predict(
        peptides=scored_rows["peptide"].tolist(),
        alleles={a: [a] for a in unique_alleles},
        sample_names=scored_rows["allele"].tolist(),
        verbose=0,
    )
    # MHCflurry returns one row per (peptide, allele) pair in input order.
    out = out.reset_index(drop=True)
    pairs.loc[scorable, "affinity_nM"] = out["affinity"].values
    pairs.loc[scorable, "presentation_percentile"] = out["presentation_percentile"].values
    return pairs


def _netmhcpan_allele_arg(a: str) -> str:
    """NetMHCpan class-I allele string (strip the asterisk)."""
    return a.replace("*", "")


def _predict_netmhcpan(pairs: pd.DataFrame) -> pd.DataFrame:
    """Run NetMHCpan 4.x on a (peptide, allele) cross-product.

    Requires the ``netMHCpan`` binary on PATH (install separately from
    DTU; licensed for academic use).  Returns the same two score
    columns as MHCflurry so the best-allele logic is uniform.
    """
    from .curation import resolve_allele_identity

    # One netMHCpan invocation per allele is simplest; batch peptides.
    rows: list[dict] = []
    for allele, grp in pairs.groupby("allele"):
        allele_str = str(allele)
        peps = grp["peptide"].drop_duplicates().tolist()
        with TemporaryDirectory(prefix="hitlist_netmhcpan_") as directory:
            pep_file = Path(directory) / "peptides.txt"
            pep_file.write_text("\n".join(peps) + "\n")
            result = subprocess.run(
                ["netMHCpan", "-p", str(pep_file), "-a", _netmhcpan_allele_arg(allele_str), "-BA"],
                capture_output=True,
                text=True,
                timeout=600,
                check=True,
            )
        for line in result.stdout.splitlines():
            if "PEPLIST" not in line:
                continue
            parts = line.split()
            if len(parts) < 16:
                continue
            if resolve_allele_identity(parts[1]) != resolve_allele_identity(allele_str):
                raise RuntimeError(
                    f"NetMHCpan returned allele {parts[1]!r} for requested allele {allele_str!r}"
                )
            try:
                rows.append(
                    {
                        "peptide": parts[2],
                        # This invocation scores one requested allele. Keep
                        # its input spelling so scores join back to candidates.
                        "allele": allele,
                        "rank_EL": float(parts[12]),
                        "affinity_nM": float(parts[15]),
                    }
                )
            except (ValueError, IndexError):
                continue
    out = pd.DataFrame(rows, columns=["peptide", "allele", "rank_EL", "affinity_nM"])
    # Normalise to the same column names MHCflurry produces.  Use rank_EL
    # as the presentation proxy (lower = better, <= 0.5 = strong, <= 2 = weak).
    out["presentation_percentile"] = out["rank_EL"]
    return out[["peptide", "allele", "affinity_nM", "presentation_percentile"]]


def reassign_class_only_alleles(
    method: str = "mhcflurry",
    mhc_class: str = "I",
    max_alleles_per_sample: int = 6,
) -> pd.DataFrame:
    """Reassign class-only peptides to their best-scoring allele.

    Loads the observations table, restricts to rows where
    ``mhc_restriction`` is class-only ("HLA class I" / "HLA class II")
    and a named sample has reported experimental candidates that
    :func:`class_i_prediction_scope` finds fully resolved, runs the
    requested predictor against those candidates, and returns the
    best allele per peptide/sample context. A context whose candidates are
    not all scorable is omitted entirely rather than scored on the
    resolved subset (#574). Shared peptides retain a separate
    result for each PMID, sample label and typing context; predictions may be reused
    across samples, but the selected allele must belong to that sample.

    Parameters
    ----------
    method
        ``"mhcflurry"`` (pip-installable, default) or ``"netmhcpan"``
        (requires DTU binary on PATH).
    mhc_class
        ``"I"`` or ``"II"``.  MHCflurry currently supports class I only;
        class II support via NetMHCpan requires netMHCIIpan (not yet
        wired).
    max_alleles_per_sample
        Skip samples whose candidate set has more distinct alleles than this (likely
        a pooled-donor curation artifact; see
        tasks/per_sample_allele_curation_audit.md).  Such samples can
        produce misleading "best allele" calls because the pool does
        not represent any one donor. The conservative default is six for the
        classical human class-I genotype; the explicit limit remains configurable
        for separately justified experimental systems. Genotypes are never truncated.

    Returns
    -------
    pd.DataFrame, one row per distinct peptide/sample context, with columns:
        peptide, pmid, sample_label, sample_mhc, n_alleles_tested,
        best_allele, best_affinity_nM, best_presentation_percentile,
        is_strong_binder, is_weak_binder, plus the independent cellular-typing
        columns from the observation export. When no candidate has a finite rank,
        prediction fields are null and both binder flags are false.
    """
    if mhc_class != "I":
        raise NotImplementedError("Only class I reassignment is supported in v1.8.0.")

    from .export import generate_observations_table

    df = generate_observations_table(mhc_class=mhc_class)
    # A study-wide candidate union is not a biological sample, even when it
    # happens to fit under the allele-count limit (#520).
    class_only_mask = fillna_scalar_safe(df["mhc_restriction"], "").str.startswith("HLA class")
    multi_mask = df["is_monoallelic"].fillna(False).eq(False)
    # A named sample is not enough: the class-pool fallback fills ``sample_mhc``
    # with the study's class-wide union on rows it could not resolve to one
    # arm's own candidates, and such a row keeps its curated label, so the union
    # would be scored as that sample's genotype and the winning allele
    # attributed to a cell that may never have carried it.
    #
    # ``sample_match_type`` is the wrong way to ask. It reports whether the
    # study *has* a class pool, not whether this row took it, so it excluded
    # 14,532 class-only rows that carry their own arm's candidate list and zero
    # rows carrying a union -- all of the cost, none of the protection (#564).
    # ``sample_mhc_origin`` is the fact itself.
    identified = fillna_scalar_safe(df["sample_label"], "").ne("") & fillna_scalar_safe(
        df["sample_mhc_origin"], ""
    ).ne("class_pool")
    target = df[class_only_mask & multi_mask & identified].copy()
    # The experiment's candidates remain the prediction scope. Independently
    # reported cellular background alleles do not become peptide restrictions,
    # and cannot resolve a scope the experiment left unresolved (#563).
    #
    # An identified sample is necessary but not sufficient: the guards above
    # settle *whose* candidates these are, and this settles whether they name
    # proteins to score.  Six one-field allele groups pass every check up to
    # here and still describe no genotype a predictor can rank (#574).
    # Filter before the empty-input return; no predictor needs an empty batch.
    target = target[target["peptide"].str.len().between(8, 12)]
    # Tally after the length filter and before the candidate filter, so it
    # counts exactly the contexts that would otherwise have been predicted.
    _warn_about_abstentions(target, max_alleles_per_sample)
    target["_alleles"] = target["sample_mhc"].map(_predictable_class_i_alleles)
    target = target[target["_alleles"].map(len).between(1, max_alleles_per_sample)]
    if target.empty:
        return pd.DataFrame(columns=_RESULT_COLUMNS)

    target = target[[*_CONTEXT_COLUMNS, "_alleles"]].drop_duplicates(_CONTEXT_COLUMNS)
    target = target.reset_index(drop=True)
    target["_context_id"] = target.index
    candidates = target[["_context_id", "peptide", "_alleles"]].explode("_alleles")
    candidates = candidates.rename(columns={"_alleles": "allele"})
    # Score shared pairs once, retaining each context's own candidate membership.
    pair_df = candidates[["peptide", "allele"]].drop_duplicates().reset_index(drop=True)

    if method == "mhcflurry":
        scored = _predict_mhcflurry(pair_df)
    elif method == "netmhcpan":
        scored = _predict_netmhcpan(pair_df)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    scored = scored[["peptide", "allele", "affinity_nM", "presentation_percentile"]].copy()
    scored["presentation_percentile"] = pd.to_numeric(
        scored["presentation_percentile"], errors="coerce"
    )
    scored = scored[np.isfinite(scored["presentation_percentile"].to_numpy(dtype=float))]
    ranked = candidates.merge(scored, on=["peptide", "allele"], validate="many_to_one")
    best = ranked.sort_values(["_context_id", "presentation_percentile", "allele"]).drop_duplicates(
        "_context_id"
    )
    best = best[["_context_id", "allele", "affinity_nM", "presentation_percentile"]].rename(
        columns={
            "allele": "best_allele",
            "affinity_nM": "best_affinity_nM",
            "presentation_percentile": "best_presentation_percentile",
        }
    )
    result = target.merge(best, on="_context_id", how="left", validate="one_to_one", sort=False)

    # Thresholds are the community conventions MHCflurry and NetMHCpan
    # both use: strong binder = rank/percentile <= 0.5, weak <= 2.0.
    result["is_strong_binder"] = result["best_presentation_percentile"] <= 0.5
    result["is_weak_binder"] = result["best_presentation_percentile"] <= 2.0
    result["n_alleles_tested"] = result["_alleles"].map(len)
    result = result.drop(columns=["_alleles"])

    return result[_RESULT_COLUMNS]
