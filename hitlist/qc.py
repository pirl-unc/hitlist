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

"""Corpus + curation QC checks.

Independent diagnostics, each returning a DataFrame so consumers can
print, write to CSV, or feed into a notebook:

- :func:`resolution_histogram` — count rows per (mhc_class, source,
  allele_resolution) bucket.  Tells you what fraction of the corpus is
  4-digit / 2-digit / serotype / class-only / unresolved.
- :func:`normalization_drift` — alleles in ``pmid_overrides.yaml`` whose
  ``normalize_allele`` output differs from the curated input.  Catches
  silent normalization changes.
- :func:`cross_reference` — alleles listed in YAML sample genotypes that
  never appear as ``mhc_restriction`` in the data for that PMID, and the
  reverse: data alleles for a PMID never listed in any sample.  Catches
  curation/data divergence.
- :func:`mhc_token_audit` — unparseable restriction, host-typing, serotype,
  and curated-sample tokens across MS and binding, classified as source
  defects, known parser gaps, or new unrecognized values.
- :func:`sample_attribution_audit` — curated arms that were profiled but
  reach zero observation rows.  Catches curation that describes something
  the corpus cannot see.
- :func:`engineering_drift_audit` — curated arms silent on an engineering
  column that a same-material sibling asserts.  Catches the per-arm gap that
  costs an expression-anchor tier (#586).

Each function returns the same shape: a DataFrame with one row per
finding plus a ``severity`` column (``info`` / ``warn`` / ``error``) so
:func:`run_all` can produce a unified summary.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .conditions import (
    CONDITION_COLUMNS,
    ENGINEERING_CONDITION_COLUMNS,
    MATERIAL_IDENTITY_COLUMNS,
    MULTI_VALUE_CONDITION_COLUMNS,
    NONE_PERMITTED_CONDITION_COLUMNS,
    TOKENIZED_MATERIAL_IDENTITY_COLUMNS,
    asserts_condition,
    condition_columns_for_sample,
    is_engineered_material,
    split_condition_tokens,
)
from .curation import (
    _cached_parse,
    _flatten_hla_alleles,
    allele_resolution_rank,
    is_class_only_token,
    load_pmid_overrides,
    ms_excluded_pmids,
    normalize_allele,
)
from .dataset import dataset_snapshot
from .pandas_utils import fillna_scalar_safe

_MHC_AUDIT_COLUMNS = [
    "evidence_kind",
    "field",
    "token",
    "status",
    "reason",
    "pmid",
    "n_records",
    "severity",
]

# These are source-data defects, not parser failures. Keep them visible even
# if a future mhcgnomes release becomes permissive enough to parse them.
_KNOWN_INVALID_MHC_TOKENS: dict[str, str] = {
    "HLA-B23": "not a recognized HLA-B serological specificity; source intent is unrecoverable",
    "HLA-DR7A": "IEDB token is not a valid HLA gene, allele, serotype, or class designation",
    "HLA-DR3A": "IEDB token is not a valid HLA gene, allele, serotype, or class designation",
    "HLA-DR1B": "IEDB token is not a valid HLA gene, allele, serotype, or class designation",
    "HLA-A3/11": (
        "Kim 2014 ambiguous cross-reactive HLA-A3/HLA-A11 label; cannot be attributed "
        "to a single allele or serotype (#1219)"
    ),
}

# A valid historical HLA-C serotype spelling that mhcgnomes does not yet
# recognize. If the parser learns it, the normal parse path wins and this
# finding disappears, making the allowlist self-expiring.
_KNOWN_MHC_PARSER_GAPS: dict[str, str] = {
    "HLA-Cw16": "valid HLA-Cw16 serotype spelling not recognized by mhcgnomes",
}

_MHC_TOKEN_SENTINELS = frozenset({"", "unknown", "mutant", "not typed", "n/a", "na"})
_MHC_DESIGNATION_TYPES = frozenset(
    {
        "Allele",
        "AlleleWithoutGene",
        "Gene",
        "Pair",
        "Serotype",
        "Class2Locus",
        "MhcClass",
        "Haplotype",
    }
)


def _split_mhc_audit_tokens(value: object, *, curated: bool = False) -> list[str]:
    """Split one MHC field without breaking multi-word class designations."""
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text.lower() in _MHC_TOKEN_SENTINELS:
        return []
    if is_class_only_token(text):
        return [text]
    tokens = []
    for component in re.split(r"[;,]+", text):
        component = component.strip()
        if not component:
            continue
        # Unknown class-I typing can accompany a typed class-II allele.
        # Recognize each complete designation before splitting the space-
        # joined allele lists used by curation (#561).
        if curated and not is_class_only_token(component):
            tokens.extend(component.split())
        else:
            tokens.append(component)
    return tokens


@dataset_snapshot()
def _default_mhc_audit_frames() -> dict[str, pd.DataFrame]:
    """Read only audit columns that exist in each built evidence parquet."""
    import pyarrow.parquet as pq

    from .observations import binding_path, observations_path

    wanted = ["pmid", "mhc_restriction", "host_mhc_types", "serotype", "serotypes"]
    frames: dict[str, pd.DataFrame] = {}
    for evidence_kind, path in (("ms", observations_path()), ("binding", binding_path())):
        if not path.exists():
            continue
        available = set(pq.read_schema(path).names)
        columns = [column for column in wanted if column in available]
        frames[evidence_kind] = pd.read_parquet(path, columns=columns)
    return frames


def _default_curated_mhc_samples() -> pd.DataFrame:
    """Flatten PMID ``ms_samples`` into the fields needed by the token audit.

    Skips ``exclude_from_ms`` studies (#444, #471): their curated samples
    describe a system that never reaches the MS index, so their tokens have
    nothing in ``evidence_frames["ms"]`` to reconcile against.
    """
    excluded = ms_excluded_pmids()
    rows = []
    for pmid, entry in load_pmid_overrides().items():
        if pmid in excluded:
            continue
        for sample in entry.get("ms_samples", []) or []:
            rows.append(
                {
                    "pmid": pmid,
                    "sample_label": sample.get("sample_label", ""),
                    "mhc": sample.get("mhc", ""),
                    "mhc_genotype": sample.get("mhc_genotype", ""),
                }
            )
    return pd.DataFrame(rows, columns=["pmid", "sample_label", "mhc", "mhc_genotype"])


def mhc_token_audit(
    evidence_frames: Mapping[str, pd.DataFrame] | None = None,
    curated_samples: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Report unparseable MHC tokens across every catalogued modality.

    Parameters
    ----------
    evidence_frames
        Optional mapping such as ``{"ms": observations, "binding": binding}``.
        Each frame may contain ``mhc_restriction``, ``host_mhc_types``,
        ``serotype``, and ``serotypes`` plus ``pmid``. When omitted, the
        corresponding columns are read from whichever built artifacts exist.
    curated_samples
        Optional frame containing curated ``pmid``, ``sample_label``, and
        free-text ``mhc`` and ``mhc_genotype`` fields. When omitted, these are flattened from
        ``pmid_overrides.yaml``.

    Returns
    -------
    pd.DataFrame
        One row per modality/field/token/PMID finding. ``status`` distinguishes
        upstream-invalid source values, known parser gaps, and wholly new
        unrecognized tokens. Valid designations and exact sentinel values are
        omitted. ``n_records`` records repeated evidence without hiding its
        provenance.
    """
    if evidence_frames is None:
        evidence_frames = _default_mhc_audit_frames()
    if curated_samples is None:
        curated_samples = _default_curated_mhc_samples()

    findings: list[dict] = []

    def inspect(
        evidence_kind: str,
        field: str,
        token: str,
        pmid: object,
        n_records: int,
    ) -> None:
        if token.lower() in _MHC_TOKEN_SENTINELS:
            return
        if token in _KNOWN_INVALID_MHC_TOKENS:
            status = "invalid_source"
            reason = _KNOWN_INVALID_MHC_TOKENS[token]
            severity = "error"
        else:
            parsed = _cached_parse(token)
            if type(parsed).__name__ in _MHC_DESIGNATION_TYPES:
                return
            if token in _KNOWN_MHC_PARSER_GAPS:
                status = "parser_gap"
                reason = _KNOWN_MHC_PARSER_GAPS[token]
                severity = "warn"
            else:
                status = "unrecognized"
                reason = "not recognized as an MHC designation and not in the reviewed allowlist"
                severity = "error"
        findings.append(
            {
                "evidence_kind": evidence_kind,
                "field": field,
                "token": token,
                "status": status,
                "reason": reason,
                "pmid": pmid,
                "n_records": n_records,
                "severity": severity,
            }
        )

    def inspect_series(
        evidence_kind: str,
        field: str,
        frame: pd.DataFrame,
        *,
        curated: bool = False,
    ) -> None:
        if field not in frame.columns or frame.empty:
            return
        # Aggregate (pmid, raw_field_value) counts BEFORE splitting tokens (#63).
        # Collapses ~4.5M rows to ~10-30K unique (pmid, value) pairs, avoiding
        # 20M+ Python lambda calls and multi-GB DataFrame.explode() copies while
        # producing identical per-(pmid, token) counts.
        split_cache: dict[object, list[str]] = {}
        if "pmid" in frame.columns:
            pair_counts = frame.groupby(
                ["pmid", field], dropna=False, observed=True, sort=False
            ).size()
            na_sentinel = object()
            token_counts: dict[tuple[object, str], int] = {}
            original_na: dict[object, object] = {}
            for (pmid_val, raw_value), n_rows in zip(
                pair_counts.index.tolist(), pair_counts.tolist(), strict=True
            ):
                raw_key = na_sentinel if pd.isna(raw_value) else raw_value
                tokens = split_cache.get(raw_key)
                if tokens is None:
                    tokens = _split_mhc_audit_tokens(raw_value, curated=curated)
                    split_cache[raw_key] = tokens
                if not tokens:
                    continue
                if pd.isna(pmid_val):
                    pmid_key: object = na_sentinel
                    original_na.setdefault(na_sentinel, pmid_val)
                else:
                    pmid_key = pmid_val
                n_int = int(n_rows)
                for tok in tokens:
                    key = (pmid_key, tok)
                    token_counts[key] = token_counts.get(key, 0) + n_int
            for (pmid_key, tok), n_records in token_counts.items():
                pmid_out = original_na[na_sentinel] if pmid_key is na_sentinel else pmid_key
                inspect(evidence_kind, field, tok, pmid_out, n_records)
        else:
            val_counts = frame[field].value_counts(dropna=False)
            token_counts_no_pmid: dict[str, int] = {}
            for raw_value, n_rows in val_counts.items():
                tokens = _split_mhc_audit_tokens(raw_value, curated=curated)
                if not tokens:
                    continue
                n_int = int(n_rows)
                for tok in tokens:
                    token_counts_no_pmid[tok] = token_counts_no_pmid.get(tok, 0) + n_int
            for tok, n_records in token_counts_no_pmid.items():
                inspect(evidence_kind, field, tok, "", n_records)

    evidence_fields = ("mhc_restriction", "host_mhc_types", "serotype", "serotypes")
    for evidence_kind, frame in evidence_frames.items():
        for field in evidence_fields:
            inspect_series(evidence_kind, field, frame)

    if not curated_samples.empty:
        for field in ("mhc", "mhc_genotype"):
            inspect_series("curation", field, curated_samples, curated=True)
        for finding in findings:
            if finding["evidence_kind"] == "curation" and finding["field"] == "mhc":
                finding["field"] = "sample_mhc"

    if not findings:
        return pd.DataFrame(columns=_MHC_AUDIT_COLUMNS)
    return (
        pd.DataFrame(findings)
        .groupby(
            [
                "evidence_kind",
                "field",
                "token",
                "status",
                "reason",
                "pmid",
                "severity",
            ],
            dropna=False,
            as_index=False,
        )["n_records"]
        .sum()
        .reset_index()[_MHC_AUDIT_COLUMNS]
        .sort_values(["severity", "status", "token", "evidence_kind", "pmid"], kind="stable")
        .reset_index(drop=True)
    )


#: A diploid genome carries at most two alleles at one locus.  Anything above
#: this in one curated sample's ``mhc`` or ``mhc_genotype`` is a union across
#: several donors, transfectants, or mono-allelic constructs rather than one
#: sample's own molecules (#564).
MAX_ALLELES_PER_LOCUS = 2

#: Biological diploid per-prefix allele ceilings for documented multi-copy or
#: multi-locus vertebrate MHC class I families where a single diploid genome
#: legitimately carries >2 alleles under one IPD-MHC prefix (#980):
#: - ``SLA-1`` (Sus scrofa): duplicated SLA-1 haplotypes (e.g. Lr-Hp 35.0,
#:   Lr-Hp 24.0; Ho et al. 2009 / PMC9502253) carry 2 SLA-1 genes per chromosome
#:   (up to 4 alleles per diploid pig).
#: - ``Saha-I`` (Sarcophilus harrisii): unassigned multi-locus classical class I
#:   prefix spanning duplicated UA/UB/UC/UD/UK loci (Gastaldello et al. 2021,
#:   PMC8114214).
#: - ``Mamu-A`` / ``Mamu-B`` / ``Mafa-A`` / ``Mafa-B`` / ``BoLA-N``: multi-copy
#:   macaque and bovine classical class I gene families.
MAX_ALLELES_BY_LOCUS: Mapping[str, int] = {
    "SLA-1": 4,
    "Saha-I": 10,
    "Mamu-A": 6,
    "Mamu-B": 16,
    "Mafa-A": 6,
    "Mafa-B": 16,
    "BoLA-N": 6,
}

_PLOIDY_AUDIT_COLUMNS = [
    "pmid",
    "sample_label",
    "field",
    "locus",
    "n_alleles",
    "alleles",
    "n_alleles_total",
    "reason",
]


def sample_ploidy_audit(overrides: Mapping[int, dict] | None = None) -> pd.DataFrame:
    """Flag curated samples carrying more alleles at a locus than a genome can.

    Both ``mhc`` and ``mhc_genotype`` are audited (#564).  A diploid donor has
    at most two alleles at any locus, so three or more is proof the field pools
    several donors, transfectants, or mono-allelic constructs into one entry.

    ``mhc_genotype`` is where that invariant now literally holds -- it is
    defined as one cell's or donor's typing -- and it had no enforcement:
    :func:`hitlist.curation.sample_mhc_metadata` validates completeness and
    provenance and never counts alleles per locus, so pooling two donors'
    typing onto one sample loaded cleanly.  ``mhc`` is still audited because a
    selected ligand restriction is a subset of one cell's molecules, so three
    at a locus means a union there too; what #520 changed is that a clean
    ``mhc`` no longer implies the field *is* a genotype.

    That pooling is not cosmetic.  The allele-level join treats every
    listed allele as a candidate for every peptide in the sample, so a
    union of ten mono-allelic MAPTAC constructs asserts that any of the
    ten could have presented any peptide — the same false-widening bug
    class as #392, where a study-level perturbation panel marked every
    arm as perturbed for every gene.

    Locus is species-qualified (:func:`hitlist.curation.allele_locus`), so
    ``HLA-DRB3`` and ``BoLA-DRB3`` are counted apart.  Class-II
    heterodimer pairs are decomposed into their chains first, and each
    chain is charged to its own locus.

    Deliberately **not** flagged:

    - Serotype and locus/class designations, which name no allele.
    - Multiple loci on one sample.  A donor legitimately carries
      ``HLA-DRB1`` x2 plus a linked ``HLA-DRB3``/``DRB4``/``DRB5``.

    Returns
    -------
    pd.DataFrame
        One row per offending (sample, field, locus), empty when the corpus is
        clean.  ``n_alleles_total`` gives the audited field's whole allele count
        for context, since a badly pooled sample usually breaks several
        loci at once.

    Notes
    -----
    Aneuploid lines are the one real source of false positives: HeLa is
    hypertriploid and could in principle carry three alleles at a locus.
    Such a sample still warrants a curation note explaining why it is
    exempt, so it is reported rather than special-cased here.
    """
    from .curation import (
        allele_locus,
        expand_allele_components,
        load_pmid_overrides,
        sample_mhc_candidates,
    )

    if overrides is None:
        overrides = load_pmid_overrides()

    findings: list[dict] = []
    for pmid, entry in overrides.items():
        for sample in entry.get("ms_samples") or []:
            for field in ("mhc", "mhc_genotype"):
                candidates = sample_mhc_candidates(sample.get(field))
                if not candidates.exact:
                    continue
                by_locus: dict[str, set[str]] = {}
                for allele in candidates.exact:
                    # A pair spans two loci; charge each chain to its own.
                    components = expand_allele_components(allele)
                    chains = [c for c in components if allele_locus(c)] or [allele]
                    for chain in chains:
                        locus = allele_locus(chain)
                        if locus:
                            by_locus.setdefault(locus, set()).add(chain)
                for locus, alleles in sorted(by_locus.items()):
                    max_allowed = MAX_ALLELES_BY_LOCUS.get(locus, MAX_ALLELES_PER_LOCUS)
                    if len(alleles) <= max_allowed:
                        continue
                    findings.append(
                        {
                            "pmid": pmid,
                            "sample_label": sample.get("sample_label", ""),
                            "field": field,
                            "locus": locus,
                            "n_alleles": len(alleles),
                            "alleles": " ".join(sorted(alleles)),
                            "n_alleles_total": len(candidates.exact),
                            "reason": (
                                f"{len(alleles)} alleles at {locus}; a diploid sample carries at "
                                f"most {max_allowed}, so this {field} field pools "
                                "several samples"
                            ),
                        }
                    )
    if not findings:
        return pd.DataFrame(columns=_PLOIDY_AUDIT_COLUMNS)
    return (
        pd.DataFrame(findings)
        .sort_values(
            ["n_alleles", "pmid", "sample_label", "locus"], ascending=[False, True, True, True]
        )
        .reset_index(drop=True)[_PLOIDY_AUDIT_COLUMNS]
    )


_ENGINEERING_DRIFT_AUDIT_COLUMNS = [
    "pmid",
    "condition_id",
    "sample_label",
    "column",
    "asserted_by",
    "asserted_values",
    "n_silent_arms",
    "n_asserting_arms",
    "tier_at_risk",
    "severity",
    "reason",
]

#: Arms whose ``condition_status`` says a blank engineering cell is deliberate.
#: ``unreported`` states that nothing was recorded; ``mixed`` fills only facts
#: true of *every* contributing condition, so a blank is what the contract asks
#: for.  Flagging either would fail CI for a PR that curated correctly.
_ENGINEERING_DRIFT_EXEMPT_STATUSES = frozenset({"unreported", "mixed"})


def _material_identity(sample: Mapping[str, object]) -> tuple:
    """Which material an arm is, over :data:`~hitlist.conditions.MATERIAL_IDENTITY_COLUMNS`.

    Multi-token columns compare as unordered sets, so a genotype written in a
    different order is not a different material.  Condition cells read the same
    from the record as from :func:`condition_columns_for_sample`, which is only
    a strip, so one lookup serves both kinds of column.
    """
    identity = []
    for column in MATERIAL_IDENTITY_COLUMNS:
        value = str(sample.get(column) or "").strip()
        if column in TOKENIZED_MATERIAL_IDENTITY_COLUMNS:
            identity.append(tuple(sorted(value.split())))
        elif column in MULTI_VALUE_CONDITION_COLUMNS:
            identity.append(tuple(sorted(split_condition_tokens(value))))
        else:
            identity.append((value,))
    return tuple(identity)


def _engineering_remedy(column: str) -> str:
    """What a curator can *truthfully write* to resolve a finding on ``column``.

    Branching matters because ``condition_mhc_context`` is the one engineering
    column :data:`~hitlist.conditions.NONE_PERMITTED_CONDITION_COLUMNS` excludes.
    Prescribing ``none`` there would tell a curator to write a token the loader
    rejects, breaking the package for everyone — so where the vocabulary cannot
    state absence, this says so instead of inventing a remedy.
    """
    # Every branch below has to be something the loader accepts, or a curator
    # following it stops the package loading.  `sample_group` is opt-in per
    # study, all-or-none, and rejects a one-to-one group/arm mapping, so on a
    # two-arm study it cannot separate them at all; `mhc_genotype_cell` alone
    # is rejected without the rest of the trio (#587 review 3).
    separate = (
        "if these are different materials, say so with mhc_genotype + "
        "mhc_genotype_cell + mhc_genotype_source together -- all three are required, "
        "and mhc_genotype is audited for ploidy and against mhc_genotype_complete_loci "
        "-- or with sample_group, which must be set on every arm of the study and must "
        "not give each arm its own group, so it cannot separate a two-arm study"
    )
    if column in NONE_PERMITTED_CONDITION_COLUMNS:
        return (
            f"record the real value; or 'none' if this arm genuinely lacks {column}; or {separate}"
        )
    return (
        f"record the real value (or 'endogenous_mhc' if MHC is strictly endogenous); or {separate}.  "
        f"'none' is NOT permitted in {column}, so use 'endogenous_mhc' when the sampled MHC is "
        f"strictly endogenous rather than introduced"
    )


def engineering_drift_audit(overrides: Mapping[int, dict] | None = None) -> pd.DataFrame:
    """Flag arms silent on an engineering column a same-material sibling asserts.

    ``condition_mhc_context``, the knockout/knockdown/overexpression/variant
    columns and the transfection/transduction columns say the profiled material
    is not the parental line.  Since #576 that is per arm: an arm whose
    engineering block is blank does not satisfy
    :func:`hitlist.conditions.is_engineered_material`, so
    :func:`hitlist.line_expression.resolve_sample_expression_anchor` reports its
    reference line's RNA at tier 1 — as RNA measured in the sample — while an
    identically-engineered sibling correctly resolves at tier 2.  #586 is that
    defect on five of ten arms of PMID 26768311.

    ``""`` is *not established*, which is why silence is what this looks for.
    ``none`` is a positive claim of absence and passes, so a genuine wild-type
    arm beside a knockout sibling is annotated rather than flagged.  An arm
    whose ``condition_status`` is ``unreported`` or ``mixed`` is exempt: both
    are documented ways for a blank to be the right answer.

    This is an **audit, not a load-time rule**.  It ran inside
    ``load_pmid_overrides`` in the first cut of #587, where a single false
    positive would make the installed package unimportable for every consumer
    — a catastrophic failure mode to buy a per-arm tier correction.  Here a
    disagreement fails CI for whoever makes the edit, who can adjudicate it.

    Deliberately **not** flagged:

    - A column no asserting sibling actually *engineers*.  A sibling asserting
      only ``soluble_mhc`` is not engineered either, so there is no tier to
      differ and nothing this audit is about (#587 review 3).
    - Two arms that both assert, but differ (``B2M`` beside ``B2M;TAP1``).
      Both are engineered, both resolve at tier 2, and which genes a study
      knocked out per arm is the experiment.
    - Arms of different materials, per
      :data:`~hitlist.conditions.MATERIAL_IDENTITY_COLUMNS`.
    - Studies excluded from MS (``exclude_from_ms``), whose arms reach zero
      observation rows, so no anchor is ever resolved for them.
    - Studies that curate no condition block at all, which
      :func:`hitlist.conditions.validate_study_conditions` also skips.
    - A ``condition_mhc_context`` naming only non-engineered tokens
      (``soluble_mhc``, ``refolded_mhc``, ``endogenous_mhc``) beside an
      engineered sibling.  Silence here is an empty cell, not "no engineering
      token"; an arm whose cellular MHC is strictly endogenous records
      ``endogenous_mhc`` (since ``none`` is not permitted in this column), and
      an arm whose MHC was only captured records ``soluble_mhc`` or
      ``refolded_mhc``.  The cost is a known miss: a transfectant curated
      ``soluble_mhc`` alone reads as unengineered and is not flagged.

    Material identity is thin in practice — ``sample_group`` is set on a
    minority of arms — so arms of one study often group together on the
    strength of blank columns.  That is why this reports rather than raises,
    and why every finding is adjudicated rather than auto-remedied: ``none``
    is a positive claim about an experiment, which someone must verify.

    Parameters
    ----------
    overrides
        Curated studies, defaulting to the packaged ``pmid_overrides.yaml``.

    Returns
    -------
    pd.DataFrame
        One row per (silent arm, engineering column), empty when the corpus is
        clean.  ``asserted_by`` and ``asserted_values`` are *lists* rendered as
        text, never ``;``-joined: ``;`` separates tokens **within** one cell, so
        a join of two cells would read as one combination nobody performed.
    """
    if overrides is None:
        overrides = load_pmid_overrides()
    engineering_columns = sorted(ENGINEERING_CONDITION_COLUMNS)
    excluded = ms_excluded_pmids()

    findings: list[dict] = []
    for pmid, entry in sorted(overrides.items()):
        if pmid in excluded:
            continue
        samples = entry.get("ms_samples") or []
        if not any(column in sample for sample in samples for column in CONDITION_COLUMNS):
            continue  # uncurated study; the loader opts it out too
        groups: dict[tuple, list[tuple[Mapping[str, object], Mapping[str, str]]]] = {}
        for sample in samples:
            cells = condition_columns_for_sample(sample)
            groups.setdefault(_material_identity(sample), []).append((sample, cells))
        for arms in groups.values():
            if len(arms) < 2:
                continue
            for column in engineering_columns:
                # Three-way, per the conditions module's missing-value contract:
                # a named intervention asserts, ``none`` is a curated claim of
                # absence and is neither, and only ``""`` is silence.
                asserting = [(s, c) for s, c in arms if asserts_condition(c[column])]
                silent = [
                    (s, c)
                    for s, c in arms
                    if not c[column]
                    and str(s.get("condition_status") or "").strip()
                    not in _ENGINEERING_DRIFT_EXEMPT_STATUSES
                ]
                if not asserting or not silent:
                    continue
                # A sibling asserting a capture-only mhc_context is not
                # engineered either, so no tier differs and this is not
                # engineering drift (#587 review 3).
                if not any(is_engineered_material({column: c[column]}) for _, c in asserting):
                    continue
                asserted_by = repr(sorted(str(s.get("condition_id") or "?") for s, _ in asserting))
                asserted_values = repr(sorted({c[column] for _, c in asserting}))
                remedy = _engineering_remedy(column)
                for sample, cells in silent:
                    # The tier consequence is real only where nothing else in
                    # the block engineers this arm; otherwise the cost is an
                    # under-recorded column, not a wrong anchor.
                    tier_at_risk = not is_engineered_material(cells)
                    consequence = (
                        "Blank reads as 'not established', so this arm does not count as "
                        "engineered material and takes its reference line's RNA at tier 1 "
                        "while the sibling takes it at tier 2."
                        if tier_at_risk
                        else "Another engineering column still marks this arm engineered, so "
                        "the anchor is unaffected; what is lost is which intervention it was."
                    )
                    findings.append(
                        {
                            "pmid": pmid,
                            "condition_id": str(sample.get("condition_id") or "?"),
                            "sample_label": str(sample.get("sample_label") or ""),
                            "column": column,
                            "asserted_by": asserted_by,
                            "asserted_values": asserted_values,
                            "n_silent_arms": len(silent),
                            "n_asserting_arms": len(asserting),
                            "tier_at_risk": tier_at_risk,
                            "severity": "error" if tier_at_risk else "warn",
                            "reason": (
                                f"{column} is blank here but asserted on same-material "
                                f"sibling(s) {asserted_by} as {asserted_values}.  "
                                f"{consequence}  To resolve: {remedy}"
                            ),
                        }
                    )
    if not findings:
        return pd.DataFrame(columns=_ENGINEERING_DRIFT_AUDIT_COLUMNS)
    return (
        pd.DataFrame(findings)
        .sort_values(["pmid", "condition_id", "column"])
        .reset_index(drop=True)[_ENGINEERING_DRIFT_AUDIT_COLUMNS]
    )


_SAMPLE_ATTRIBUTION_AUDIT_COLUMNS = [
    "pmid",
    "study_label",
    "sample_label",
    "mhc_class",
    "condition",
    "bucket",
    "arm_resolution",
    "n_study_arms",
    "n_attributed_arms",
    "reason",
    "severity",
]


@dataset_snapshot()
def sample_attribution_audit(
    samples: pd.DataFrame | None = None,
    observations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Curated arms that were profiled but reach zero observation rows.

    A curated ``ms_samples`` entry describes an experimental arm. If no
    evidence row is ever attributed to it, the curation is describing
    something the corpus cannot see — and today a curator adding an arm
    gets no signal about whether it landed. 232 of 684 profiled arms are
    in that state (#442).

    Arms explicitly curated as unprofiled are excluded: they have no MS
    data by construction and are supposed to reach no row (#437). The
    predicate comes from :func:`hitlist.export._observation_eligible_samples`
    so this check and the join agree on what "joinable" means.

    Findings are bucketed, because the two shapes need different triage:

    ``label_mismatch_candidate``
        The study has other arms that *do* attribute, so the mechanism
        demonstrably works here and this arm's label is the suspect.
        PMID 31844290 attributes 86 of its 107 arms; the 21 that fail
        are the interesting ones.
    ``study_unattributed``
        No arm in the study attributes at all. That is a different
        failure — possibly a study whose evidence cannot be resolved to
        an arm at all — and is triaged per study, not per label (#366).

    The ``arm_resolution`` column carries the study's recorded verdict, so a
    finding in a study already known to be unresolvable can be separated from
    one nobody has looked at. Only ``curation_gap`` and a blank marks work.

    Parameters
    ----------
    samples
        Curated sample frame; defaults to
        :func:`hitlist.export.generate_ms_samples_table`.
    observations
        Enriched observation frame carrying ``pmid`` and ``sample_label``;
        defaults to :func:`hitlist.export.generate_observations_table`.

    Returns
    -------
    pd.DataFrame
        One row per orphaned arm, ordered by study size then PMID.

    Notes
    -----
    Deliberately **not** wired into :func:`run_all` or
    :func:`curation_plan`. ``sample_label`` is synthesized by the export
    join and is not a column of ``observations.parquet``, so this is the
    only check that needs the full enriched table rather than a narrow
    ``load_observations`` projection. Wiring it into either rollup would
    make every ``hitlist qc`` invocation pay that build.
    :func:`sample_ploidy_audit` and :func:`species_axis_audit` are the
    precedent for a check that ships standalone.
    """
    from .export import (
        _observation_eligible_samples,
        generate_ms_samples_table,
        generate_observations_table,
    )

    if samples is None:
        samples = generate_ms_samples_table()
    if observations is None:
        observations = generate_observations_table(columns=["pmid", "sample_label"])

    overrides = load_pmid_overrides()
    eligible = _observation_eligible_samples(samples)
    if eligible.empty or observations.empty:
        return pd.DataFrame(columns=_SAMPLE_ATTRIBUTION_AUDIT_COLUMNS)

    obs = observations[observations["pmid"].notna()]
    obs_pmids = set(obs["pmid"].astype(int))
    # Both series come from one frame and have the same length.
    attributed = {
        (int(pmid), str(label))
        for pmid, label in zip(obs["pmid"], obs["sample_label"].astype(str))
        if str(label)
    }

    # An arm in a PMID with no rows at all is not an attribution failure —
    # the study simply is not in this corpus build.
    in_scope = eligible[eligible["pmid"].notna()]
    in_scope = in_scope[in_scope["pmid"].astype(int).isin(obs_pmids)]

    in_scope_records = in_scope.to_dict("records")
    attributed_per_pmid: dict[int, int] = {}
    arms_per_pmid: dict[int, int] = {}
    for row in in_scope_records:
        pmid = int(row["pmid"])
        arms_per_pmid[pmid] = arms_per_pmid.get(pmid, 0) + 1
        if (pmid, str(row["sample_label"])) in attributed:
            attributed_per_pmid[pmid] = attributed_per_pmid.get(pmid, 0) + 1

    findings = []
    for row in in_scope_records:
        pmid = int(row["pmid"])
        if (pmid, str(row["sample_label"])) in attributed:
            continue
        n_attributed = attributed_per_pmid.get(pmid, 0)
        if n_attributed:
            bucket, severity = "label_mismatch_candidate", "warn"
            reason = (
                f"{n_attributed} of {arms_per_pmid[pmid]} arms in this study do attribute, "
                f"so the join works here and this arm's label is the suspect"
            )
        else:
            bucket, severity = "study_unattributed", "info"
            reason = (
                f"no arm of this study attributes ({arms_per_pmid[pmid]} curated); triage per "
                f"study rather than per label"
            )
        findings.append(
            {
                "pmid": pmid,
                "study_label": str(row.get("study_label", "") or ""),
                "sample_label": str(row["sample_label"]),
                "mhc_class": str(row.get("mhc_class", "") or ""),
                "condition": str(row.get("condition", "") or ""),
                "bucket": bucket,
                # The study's recorded arm-resolution verdict (#366), so a
                # reader can tell "nobody has looked at this" from "this was
                # investigated and the deposit cannot answer it".
                "arm_resolution": str(overrides.get(pmid, {}).get("arm_resolution", "") or ""),
                "n_study_arms": arms_per_pmid[pmid],
                "n_attributed_arms": n_attributed,
                "reason": reason,
                "severity": severity,
            }
        )

    if not findings:
        return pd.DataFrame(columns=_SAMPLE_ATTRIBUTION_AUDIT_COLUMNS)
    return (
        pd.DataFrame(findings)
        .sort_values(["n_study_arms", "pmid", "sample_label"], ascending=[False, True, True])
        .reset_index(drop=True)[_SAMPLE_ATTRIBUTION_AUDIT_COLUMNS]
    )


def resolution_histogram(
    mhc_class: str | None = None,
    species: str | None = None,
    source: str | None = None,
) -> pd.DataFrame:
    """Count observations per ``(mhc_class, source, allele_resolution)``.

    Parameters
    ----------
    mhc_class, species, source
        Optional filters passed through to ``load_observations``.

    Returns
    -------
    pd.DataFrame
        Columns: ``mhc_class``, ``source``, ``allele_resolution``,
        ``n_observations``, ``pct_within_class``.  Sorted by class then
        bucket so the most-resolved row in each class is first.
    """
    from .observations import is_built, load_observations

    if not is_built():
        raise FileNotFoundError(
            "observations.parquet has not been built. Run 'hitlist build observations' first."
        )

    df = load_observations(
        mhc_class=mhc_class,
        species=species,
        source=source,
        columns=["mhc_class", "source", "allele_resolution"],
    )
    if df.empty:
        return pd.DataFrame(
            columns=[
                "mhc_class",
                "source",
                "allele_resolution",
                "n_observations",
                "pct_within_class",
            ]
        )

    # ``observed=True``: all three keys arrive from the parquet as dictionary-
    # encoded categoricals, and the default takes their Cartesian product. On
    # the built corpus that is 112 rows of which 84 are combinations that never
    # occur, plus an all-NaN block for a class with no rows -- and two pandas
    # FutureWarnings. The frame this function documents is one row per observed
    # combination (#597).
    counts = (
        df.groupby(["mhc_class", "source", "allele_resolution"], dropna=False, observed=True)
        .size()
        .reset_index(name="n_observations")
    )
    class_totals = counts.groupby("mhc_class", observed=True)["n_observations"].transform("sum")
    counts["pct_within_class"] = (counts["n_observations"] / class_totals * 100).round(2)

    # Order buckets most-resolved to least so output is readable. The ordering
    # comes from :func:`hitlist.curation.allele_resolution_rank` rather than a
    # literal copy of it: the copy this replaced predated ``donor_set`` and
    # never gained it, so the second-most-specific tier -- the one covering
    # every row narrowed to a donor's typing -- fell to a ``fillna(99)``
    # default and sorted *below* ``unresolved`` (#597).
    #
    # ``.astype("int64")`` is load-bearing, not tidying. ``allele_resolution``
    # is categorical here, and ``Categorical.map`` returns a *Categorical* when
    # the mapping is total -- whose categories keep the original alphabetical
    # order, so ``sort_values`` would order by allele_resolution's spelling and
    # put ``class_only`` first. The literal dict this replaced escaped that
    # only by accident: leaving ``donor_set`` unmapped forced a NaN, which
    # forced the float64 fallback, which sorted numerically.
    counts["_bucket_rank"] = counts["allele_resolution"].map(allele_resolution_rank).astype("int64")
    counts = counts.sort_values(["mhc_class", "_bucket_rank", "source"], kind="stable").drop(
        columns="_bucket_rank"
    )
    return counts.reset_index(drop=True)


@dataset_snapshot()
def normalization_drift() -> pd.DataFrame:
    """Find alleles in pmid_overrides whose normalized form differs from input.

    Walks every ``hla_alleles`` value in every PMID, runs each 4-digit
    string through ``normalize_allele``, and emits a row whenever the
    output differs from the input.

    Returns
    -------
    pd.DataFrame
        Columns: ``pmid``, ``study_label``, ``allele_raw``,
        ``allele_normalized``, ``severity``.  Empty if no drift exists.
    """
    overrides = load_pmid_overrides()
    rows: list[dict] = []
    for pmid_int, entry in sorted(overrides.items()):
        study_label = entry.get("study_label", "")
        hla_alleles = entry.get("hla_alleles", {})
        if not hla_alleles:
            continue
        # _flatten_hla_alleles handles flat list, dict-of-lists, and
        # dict-of-strings shapes uniformly.
        for allele_raw in sorted(_flatten_hla_alleles(hla_alleles)):
            allele_norm = normalize_allele(allele_raw)
            if allele_norm and allele_norm != allele_raw:
                rows.append(
                    {
                        "pmid": pmid_int,
                        "study_label": study_label,
                        "allele_raw": allele_raw,
                        "allele_normalized": allele_norm,
                        "severity": "warn",
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "pmid",
            "study_label",
            "allele_raw",
            "allele_normalized",
            "severity",
        ],
    )


@dataset_snapshot()
def species_axis_audit() -> pd.DataFrame:
    """Audit the #46 multi-axis species columns for chimeric / suspicious rows.

    Loads the observations index with the load-time-derived axis columns
    (``host_organism``, ``source_species``, ``mhc_species``, ``is_chimeric``,
    ``is_engineered_mhc``, ``xenograft``), keeps the chimeric rows, and groups
    them by the (host, source, MHC) triple so each distinct cross-species
    system surfaces once with its row/PMID counts.

    A ``severity`` column flags combinations that warrant manual review or a
    per-PMID override:

    - ``review`` — host species is populated but the MHC genus differs from
      the host genus *and* the source genus also differs from the host
      (neither the engineered-MHC nor the native-MHC reading is obvious;
      e.g. a human-host row carrying a mouse MHC, often a data-entry error).
    - ``info`` — a recognized engineered-MHC system (host genus == source
      genus, MHC heterologous: HLA-transgenic rat, allogeneic transfectant).

    Returns
    -------
    pd.DataFrame
        Columns: ``host_organism``, ``source_species``, ``mhc_species``,
        ``is_engineered_mhc``, ``xenograft``, ``n_rows``, ``n_pmids``,
        ``example_pmids``, ``severity``. Empty if the index has no chimeric
        rows. Sorted by ``n_rows`` descending.
    """
    from .observations import load_observations

    cols = [
        "pmid",
        "host_organism",
        "source_species",
        "mhc_species",
        "is_chimeric",
        "is_engineered_mhc",
        "xenograft",
    ]
    df = load_observations(columns=cols)
    df = df[df["is_chimeric"]]
    out_columns = [
        "host_organism",
        "source_species",
        "mhc_species",
        "is_engineered_mhc",
        "xenograft",
        "n_rows",
        "n_pmids",
        "example_pmids",
        "severity",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_columns)

    rows: list[dict] = []
    group_keys = [
        "host_organism",
        "source_species",
        "mhc_species",
        "is_engineered_mhc",
        "xenograft",
    ]
    # ``observed=True``: the group keys are categoricals off the parquet, and
    # the default walks their Cartesian product, inventing empty groups and
    # emitting a FutureWarning per call (#597).
    for key, grp in df.groupby(group_keys, dropna=False, observed=True):
        host_org, src_sp, mhc_sp, engineered, xeno = key
        pmids = sorted({int(p) for p in grp["pmid"].dropna().unique()})
        # ``review`` = chimeric with a populated host whose genus matches
        # neither a clean engineered-MHC nor a native-MHC reading.
        if host_org and not engineered and not xeno:
            severity = "review"
        else:
            severity = "info"
        rows.append(
            {
                "host_organism": host_org,
                "source_species": src_sp,
                "mhc_species": mhc_sp,
                "is_engineered_mhc": bool(engineered),
                "xenograft": bool(xeno),
                "n_rows": len(grp),
                "n_pmids": len(pmids),
                "example_pmids": ";".join(str(p) for p in pmids[:5]),
                "severity": severity,
            }
        )
    return (
        pd.DataFrame(rows, columns=out_columns)
        .sort_values("n_rows", ascending=False)
        .reset_index(drop=True)
    )


@dataset_snapshot()
def chimeric_curation_audit(min_chimeric_rows: int = 1) -> pd.DataFrame:
    """Audit per-PMID cross-species / chimeric rows against ``species_contexts.yaml`` (#46).

    Surfaces every study in the observations index that carries chimeric,
    engineered-MHC, or xenograft rows and cross-references it against the
    primary-literature registry (:func:`hitlist.species_contexts.load_species_contexts`):

    - ``reviewed_linked`` (``severity="info"``): PMID is reviewed in
      ``species_contexts.yaml`` with at least one exact ``condition_id`` link.
    - ``reviewed_unlinked`` (``severity="review"``): PMID is reviewed in
      ``species_contexts.yaml`` but not yet linked to a curated arm.
    - ``queued`` (``severity="review"``): PMID is in the explicit review queue.
    - ``unreviewed`` (``severity="warn"`` when ``n_chimeric_rows >= 10`` else
      ``"review"``): PMID has chimeric rows and is absent from both
      ``reviewed_pmids`` and ``review_queue_pmids``.

    Returns
    -------
    pd.DataFrame
        Sorted by ``n_chimeric_rows`` descending, then ``pmid`` ascending.
    """
    from .curation import load_pmid_overrides
    from .observations import load_observations
    from .species_contexts import load_species_contexts

    out_columns = [
        "pmid",
        "study_label",
        "n_chimeric_rows",
        "n_engineered_mhc_rows",
        "n_xenograft_rows",
        "host_organisms",
        "source_species",
        "mhc_species",
        "species_context_status",
        "n_species_contexts",
        "n_linked_conditions",
        "severity",
    ]
    cols = [
        "pmid",
        "host_organism",
        "source_species",
        "mhc_species",
        "is_chimeric",
        "is_engineered_mhc",
        "xenograft",
    ]
    df = load_observations(columns=cols)
    mask = df["is_chimeric"] | df["is_engineered_mhc"] | df["xenograft"]
    df = df[mask & df["pmid"].notna()]
    if df.empty:
        return pd.DataFrame(columns=out_columns)

    payload = load_species_contexts()
    queued_pmids = set(payload["inventory"].get("review_queue_pmids", []))
    contexts_by_pmid: dict[int, list[dict]] = {}
    for record in payload["records"]:
        contexts_by_pmid.setdefault(int(record["pmid"]), []).append(record)
    overrides = load_pmid_overrides()

    rows: list[dict] = []
    for pmid_val, grp in df.groupby("pmid", observed=True):
        n_chimeric = len(grp)
        if n_chimeric < min_chimeric_rows:
            continue
        pmid = int(pmid_val)
        records = contexts_by_pmid.get(pmid, [])
        n_contexts = len(records)
        n_linked = sum(len(r.get("condition_ids", [])) for r in records)
        if n_contexts > 0 and n_linked > 0:
            status = "reviewed_linked"
            severity = "info"
        elif n_contexts > 0:
            status = "reviewed_unlinked"
            severity = "review"
        elif pmid in queued_pmids:
            status = "queued"
            severity = "review"
        else:
            status = "unreviewed"
            severity = "warn" if n_chimeric >= 10 else "review"
        entry = overrides.get(pmid, {})
        rows.append(
            {
                "pmid": pmid,
                "study_label": str(entry.get("study_label", "") or ""),
                "n_chimeric_rows": n_chimeric,
                "n_engineered_mhc_rows": int(grp["is_engineered_mhc"].sum()),
                "n_xenograft_rows": int(grp["xenograft"].sum()),
                "host_organisms": ";".join(
                    sorted({str(v) for v in grp["host_organism"].dropna().unique() if str(v)})
                ),
                "source_species": ";".join(
                    sorted({str(v) for v in grp["source_species"].dropna().unique() if str(v)})
                ),
                "mhc_species": ";".join(
                    sorted({str(v) for v in grp["mhc_species"].dropna().unique() if str(v)})
                ),
                "species_context_status": status,
                "n_species_contexts": n_contexts,
                "n_linked_conditions": n_linked,
                "severity": severity,
            }
        )
    if not rows:
        return pd.DataFrame(columns=out_columns)
    return (
        pd.DataFrame(rows, columns=out_columns)
        .sort_values(["n_chimeric_rows", "pmid"], ascending=[False, True])
        .reset_index(drop=True)
    )


@dataset_snapshot()
def lineage_coverage(
    species: str | None = None,
    min_rows: int = 1,
    observations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-PMID audit of ``specimen_lineage.yaml`` coverage over the observations index (#680).

    Emits a flat table ranked by observation count showing which studies are
    already curated in ``specimen_lineage.yaml`` vs still uncovered, along with
    per-axis context resolution counts (experimental_origin, donor, specimen,
    acquisition). Never invents biological IDs or runs synthetic splits.
    """
    from .curation import load_pmid_overrides
    from .lineage import load_lineage
    from .observations import load_observations

    out_columns = [
        "pmid",
        "study_label",
        "n_observations",
        "n_curated_arms",
        "n_lineage_contexts",
        "n_origin_resolved_contexts",
        "n_donor_resolved_contexts",
        "n_specimen_resolved_contexts",
        "n_acquisition_resolved_contexts",
        "lineage_status",
    ]
    df = (
        load_observations(species=species, columns=["pmid"])
        if observations is None
        else observations
    )
    if df.empty or "pmid" not in df.columns:
        return pd.DataFrame(columns=out_columns)

    work = df[df["pmid"].notna()]
    if "evidence_row_id" in work.columns:
        work = work.drop_duplicates(subset=["evidence_row_id"], keep="first")
    counts = work.groupby("pmid", observed=True).size()
    if counts.empty:
        return pd.DataFrame(columns=out_columns)

    overrides = load_pmid_overrides()
    registry = load_lineage()
    contexts_by_pmid: dict[int, list[dict]] = {}
    for ctx in registry.get("contexts", []):
        contexts_by_pmid.setdefault(int(ctx["pmid"]), []).append(ctx)

    rows: list[dict] = []
    for pmid_val, n_obs in zip(counts.index.tolist(), counts.tolist(), strict=True):
        n_obs_int = int(n_obs)
        if n_obs_int < min_rows:
            continue
        pmid = int(pmid_val)
        entry = overrides.get(pmid, {})
        n_arms = sum(1 for s in entry.get("ms_samples", []) if s.get("profiled", True) is not False)
        ctxs = contexts_by_pmid.get(pmid, [])
        n_ctx = len(ctxs)
        n_origin = sum(
            1 for c in ctxs if c.get("experimental_origin", {}).get("status") == "resolved"
        )
        n_donor = sum(1 for c in ctxs if c.get("donor", {}).get("status") == "resolved")
        n_specimen = sum(1 for c in ctxs if c.get("specimen", {}).get("status") == "resolved")
        n_acq = sum(1 for c in ctxs if c.get("acquisition", {}).get("status") == "resolved")
        if n_ctx == 0:
            status = "uncovered"
        elif n_arms > 0 and n_ctx < n_arms:
            status = "partial"
        else:
            status = "covered"
        rows.append(
            {
                "pmid": pmid,
                "study_label": str(entry.get("study_label", "") or ""),
                "n_observations": n_obs_int,
                "n_curated_arms": n_arms,
                "n_lineage_contexts": n_ctx,
                "n_origin_resolved_contexts": n_origin,
                "n_donor_resolved_contexts": n_donor,
                "n_specimen_resolved_contexts": n_specimen,
                "n_acquisition_resolved_contexts": n_acq,
                "lineage_status": status,
            }
        )
    if not rows:
        return pd.DataFrame(columns=out_columns)
    return (
        pd.DataFrame(rows, columns=out_columns)
        .sort_values(["n_observations", "pmid"], ascending=[False, True])
        .reset_index(drop=True)
    )


@dataset_snapshot()
def cross_reference(mhc_class: str | None = None) -> pd.DataFrame:
    """Find allele/data mismatches between curation YAML and observations.

    Three divergence directions:

    - **yaml_only**: an allele is listed in a YAML sample's ``mhc`` block
      but no observation row for that PMID has that ``mhc_restriction``.
      Likely a typo in curation, or genotype curated from the paper text
      but no measurements actually attributed to that allele.
    - **data_only**: a 4-digit allele appears as ``mhc_restriction`` for
      a PMID but no YAML sample for that PMID lists it.  Likely a curation
      gap (sample present in data but not yet added to YAML).
    - **needs_deconvolution**: PMID has YAML alleles but ZERO 4-digit
      observation rows (data is 100% class-only / serotype). Emitted as
      a single row per PMID rather than per-allele — the gap is
      structural (paper says class-I, IEDB lost the per-peptide allele)
      so listing every YAML allele under ``yaml_only`` would balloon
      the report with non-actionable rows. The discrepancies report's
      ``class_pool_n`` and ``monoallelic_class_only_n`` columns surface
      the same studies with row counts attached.

    Parameters
    ----------
    mhc_class
        Filter to ``"I"`` or ``"II"``.

    Returns
    -------
    pd.DataFrame
        Columns: ``pmid``, ``study_label``, ``allele``, ``direction``,
        ``severity``. ``direction`` is one of ``"yaml_only"``,
        ``"data_only"``, or ``"needs_deconvolution"``.
    """
    from .observations import is_built, load_observations

    if not is_built():
        raise FileNotFoundError(
            "observations.parquet has not been built. Run 'hitlist build observations' first."
        )

    obs = load_observations(
        mhc_class=mhc_class,
        columns=["pmid", "mhc_restriction", "allele_resolution"],
    )
    # Only 4-digit data alleles are comparable to curated YAML alleles.
    obs_4d = obs[obs["allele_resolution"] == "four_digit"]
    data_by_pmid: dict[int, set[str]] = (
        obs_4d.groupby("pmid")["mhc_restriction"]
        .apply(lambda s: set(s.dropna().astype(str)))
        .to_dict()
    )
    # PMIDs whose data exists but has zero 4-digit alleles (100% class-
    # only / serotype). Cached so we can route those into the
    # needs_deconvolution bucket rather than spamming yaml_only.
    pmids_with_any_data = set(obs["pmid"].dropna().astype(int).unique().tolist())
    pmids_with_4digit_data = {int(p) for p in data_by_pmid if pd.notna(p)}

    overrides = load_pmid_overrides()
    excluded = ms_excluded_pmids()
    rows: list[dict] = []
    for pmid_int, entry in sorted(overrides.items()):
        if pmid_int in excluded:
            # exclude_from_ms studies never reach ``obs`` (#444), so every
            # curated allele here would otherwise read as yaml_only — a
            # false gap, not a real one (#471).
            continue
        study_label = entry.get("study_label", "")
        # YAML-curated alleles for this PMID (sample-level + paper-level pool).
        yaml_alleles = _flatten_hla_alleles(entry.get("hla_alleles", {}))
        ms_samples = entry.get("ms_samples", []) or []
        for sample in ms_samples:
            yaml_alleles |= _flatten_hla_alleles(sample.get("mhc", []))

        data_alleles = data_by_pmid.get(pmid_int, set())

        # Special case: data exists for the PMID but it's 100% class-
        # only. Per-allele yaml_only rows aren't actionable here — emit
        # a single needs_deconvolution sentinel instead.
        if (
            yaml_alleles
            and not data_alleles
            and int(pmid_int) in pmids_with_any_data
            and int(pmid_int) not in pmids_with_4digit_data
        ):
            rows.append(
                {
                    "pmid": pmid_int,
                    "study_label": study_label,
                    "allele": f"({len(yaml_alleles)} YAML alleles)",
                    "direction": "needs_deconvolution",
                    "severity": "info",
                }
            )
            continue

        for allele in sorted(yaml_alleles - data_alleles):
            rows.append(
                {
                    "pmid": pmid_int,
                    "study_label": study_label,
                    "allele": allele,
                    "direction": "yaml_only",
                    "severity": "warn",
                }
            )
        for allele in sorted(data_alleles - yaml_alleles):
            rows.append(
                {
                    "pmid": pmid_int,
                    "study_label": study_label,
                    "allele": allele,
                    "direction": "data_only",
                    "severity": "info",
                }
            )

    return pd.DataFrame(
        rows,
        columns=["pmid", "study_label", "allele", "direction", "severity"],
    )


@dataset_snapshot()
def discrepancies(
    mhc_class: str | None = None,
    min_rows: int = 50,
    by: str = "pmid",
) -> pd.DataFrame:
    """Per-PMID (or per-sample) rate of biologically suspicious patterns.

    A scan over ``observations.parquet`` that surfaces curation issues
    visible from the data alone — without re-reading any papers. One
    output row per bucket, sorted by suspect-row score so a curator
    picks targets from the top.

    Detected patterns:

    - **suspect_class_label_n / _rate** — rows where the curated
      class disagrees with the peptide length. Equivalent to the
      ``mhc_class_label_suspect`` boolean flag (severity in
      {suspect, implausible}).
    - **borderline_class_label_n / implausible_class_label_n** —
      finer-grained breakdown of the same signal using
      ``mhc_class_label_severity``. Borderline = bulged class-I
      (13-14aa) or short class-II (8-10aa) — uncommon-but-real
      biology, often legitimate. Implausible = class-I ≥18aa or
      ≤7aa, class-II ≤4 or ≥45aa — almost always curation drift.
    - **length_p50 / _p99** — peptide length median + 99th percentile
      per bucket. Class I should have p50 ≈ 9 and a thin upper tail
      (p99 ≤ 12); class II should have p50 ≈ 14-15. Outliers on
      either tail are usually IEDB curation drift.
    - **monoallelic_class_only_n** — mono-allelic rows whose
      ``mhc_restriction`` is the class sentinel ("HLA class I/II")
      rather than a 4-digit allele. These are #45 candidates: the
      paper knows the allele, IEDB lost it.
    - **class_pool_n / _rate** — rows whose ``mhc_allele_provenance``
      came down the pmid_class_pool fallback (no per-peptide allele
      resolution, the #37 problem).
    - **nonstandard_aa_n** — peptides containing ``X`` / ``B`` /
      ``Z`` / ``U`` / ``O`` / ``*`` / lowercase / digits. Either
      ambiguous IDs from MS or upstream string corruption.

    Parameters
    ----------
    mhc_class
        Optional class filter.
    min_rows
        Drop buckets with fewer than this many rows — small buckets
        produce noisy length percentiles. Default 50.
    by
        Aggregation level. ``"pmid"`` (default) groups by
        (pmid, mhc_class) — one row per study/class. ``"sample"``
        groups by (pmid, mhc_class, cell_name) so a curator can spot
        per-sample issues like "the K562-A0201 transfectant has 30%
        suspect rows but K562-B0702 has 0%". Falls back to
        ``"(no cell_name)"`` for rows without a sample identifier.

    Returns
    -------
    pd.DataFrame
        One row per bucket. Sorted descending by
        ``suspect_class_label_n + monoallelic_class_only_n +
        nonstandard_aa_n`` — the rougher cuts, useful for picking a
        triage target.
    """
    import re

    from .observations import is_built, load_observations

    if by not in ("pmid", "sample"):
        raise ValueError(f"by must be 'pmid' or 'sample', got {by!r}")

    if not is_built():
        raise FileNotFoundError(
            "observations.parquet has not been built. Run 'hitlist build observations' first."
        )

    cols = [
        "pmid",
        "peptide",
        "mhc_class",
        "mhc_restriction",
        "is_monoallelic",
        "mhc_class_label_suspect",
        "mhc_class_label_severity",
    ]
    if by == "sample":
        cols.append("cell_name")
    # mhc_allele_provenance is only present in indexes built since #137
    # (v1.23.0); degrade gracefully on older parquets.
    try:
        sample = load_observations(columns=["mhc_allele_provenance"])
        if "mhc_allele_provenance" in sample.columns:
            cols.append("mhc_allele_provenance")
    except Exception:
        pass

    df = load_observations(mhc_class=mhc_class, columns=cols)
    output_cols = [
        "pmid",
        "study_label",
        "mhc_class",
    ]
    if by == "sample":
        output_cols.append("cell_name")
    output_cols.extend(
        [
            "n_rows",
            "suspect_class_label_n",
            "suspect_class_label_rate",
            "borderline_class_label_n",
            "implausible_class_label_n",
            "length_p50",
            "length_p99",
            "monoallelic_class_only_n",
            "class_pool_n",
            "class_pool_rate",
            "nonstandard_aa_n",
            "severity",
        ]
    )
    if df.empty:
        return pd.DataFrame(columns=output_cols)

    # Compute per-row diagnostics in one pass to avoid groupby overhead
    # on the 4.4M-row corpus.
    df = df.copy()
    df["_len"] = df["peptide"].str.len()
    nonstandard_re = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]")
    df["_nonstandard"] = df["peptide"].astype(str).str.contains(nonstandard_re)
    df["_class_only"] = fillna_scalar_safe(df["mhc_restriction"], "").str.startswith("HLA class")
    df["_mono_class_only"] = df["is_monoallelic"].fillna(False) & df["_class_only"]
    # Borderline (bulged class-I 13-14aa or short class-II 8-10aa) is
    # uncommon-but-real biology and doesn't fire the binary suspect
    # flag, but it's still worth a per-bucket count so curators can
    # spot studies dominated by borderline rows.
    if "mhc_class_label_severity" in df.columns:
        sev = df["mhc_class_label_severity"].fillna("ok")
        df["_borderline"] = sev == "borderline"
        df["_implausible"] = sev == "implausible"
    else:
        df["_borderline"] = False
        df["_implausible"] = False
    if "mhc_allele_provenance" in df.columns:
        df["_class_pool"] = df["mhc_allele_provenance"] == "pmid_class_pool"
    else:
        df["_class_pool"] = False

    if by == "sample":
        cell_names = fillna_scalar_safe(df["cell_name"], "(no cell_name)")
        df["cell_name"] = cell_names.mask(cell_names.eq(""), "(no cell_name)")
        group_keys = ["pmid", "mhc_class", "cell_name"]
    else:
        group_keys = ["pmid", "mhc_class"]

    # ``observed=True`` -- see the note in ``species_axis_audit`` (#597).
    grouped = df.groupby(group_keys, dropna=False, observed=True)
    out = grouped.agg(
        n_rows=("peptide", "size"),
        suspect_class_label_n=("mhc_class_label_suspect", "sum"),
        borderline_class_label_n=("_borderline", "sum"),
        implausible_class_label_n=("_implausible", "sum"),
        length_p50=("_len", lambda s: int(s.median()) if len(s) else 0),
        length_p99=("_len", lambda s: int(s.quantile(0.99)) if len(s) else 0),
        monoallelic_class_only_n=("_mono_class_only", "sum"),
        class_pool_n=("_class_pool", "sum"),
        nonstandard_aa_n=("_nonstandard", "sum"),
    ).reset_index()
    out = out[out["n_rows"] >= min_rows].copy()
    out["suspect_class_label_rate"] = out["suspect_class_label_n"] / out["n_rows"]
    out["class_pool_rate"] = out["class_pool_n"] / out["n_rows"]

    # Attach study labels from pmid_overrides.yaml.
    overrides = load_pmid_overrides()
    out["study_label"] = out["pmid"].map(
        lambda p: overrides.get(int(p), {}).get("study_label", "") if pd.notna(p) else ""
    )

    # Severity heuristic — pick the worst signal per row.
    def _severity(row) -> str:
        if (
            row["suspect_class_label_rate"] >= 0.05
            or row["monoallelic_class_only_n"] > 0
            or row["nonstandard_aa_n"] > 0
        ):
            return "warn"
        if row["class_pool_rate"] >= 0.5:
            return "info"
        return "info"

    out["severity"] = out.apply(_severity, axis=1)
    out["_score"] = (
        out["suspect_class_label_n"] + out["monoallelic_class_only_n"] + out["nonstandard_aa_n"]
    )
    out = out.sort_values(["_score", "n_rows"], ascending=[False, False], kind="stable").drop(
        columns=["_score"]
    )

    return out[output_cols].reset_index(drop=True)


_BLANK_TISSUE_AUDIT_COLUMNS = [
    "pmid",
    "n_observations",
    "species",
    "cell_names",
    "diseases",
    "cell_types",
    "has_pmid_provenance",
    "status",
    "note",
    "severity",
]

# Reviewed multi-line / non-single-tissue systems explicitly audited under #314
# that must not be force-fit to a single anatomical source_tissue.
_REVIEWED_NON_SINGLE_TISSUE_PMIDS: dict[int, str] = {
    31495665: "Abelin 2019 9-line HLA-II MAPTAC transfectant panel (cell-line mixture)",
    28628042: "Chang 2017 synthetic-precursor proteasome digestion + TCRm antibody study (not cellular elution)",
    29712860: "Guillaume 2018 meta-analysis of ~7 prior peptidomics datasets (no single source line)",
    40008881: "HCC in-silico prediction validated on donor/patient PBMCs (not liver/HCC elution)",
    28422163: "Kim 2017 cell-free antigen processing system (not cellular/tissue elution)",
    32218997: "Ascaris spp. in vitro antigen processing system (not cellular/tissue elution)",
}
_UNRESOLVED_TISSUE_VALUES = frozenset({"", "other", "unidentified", "unknown", "n/a", "na"})


@dataset_snapshot()
def _default_blank_tissue_frame() -> pd.DataFrame:
    import pyarrow.parquet as pq

    from .observations import observations_path

    path = observations_path()
    if not path.exists():
        return pd.DataFrame()
    wanted = [
        "pmid",
        "species",
        "source_tissue",
        "cell_name",
        "cell_type",
        "disease",
        "src_cancer",
        "src_cell_line",
    ]
    available = set(pq.read_schema(path).names)
    cols = [c for c in wanted if c in available]
    return pd.read_parquet(path, columns=cols)


def blank_tissue_provenance_audit(
    observations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """List PMIDs with unresolved ``source_tissue`` despite cancer/cell-line/context fields (#314).

    Distinguishes reviewed multi-line or cell-free systems (``status='reviewed_non_single_tissue'``,
    ``severity='info'``) from unreviewed blank-tissue PMIDs (``status='missing_source_tissue'``,
    ``severity='warn'``) so curators can target per-PMID ``pmid_provenance`` overrides cleanly.
    """
    if observations is None:
        observations = _default_blank_tissue_frame()
    if observations.empty or "source_tissue" not in observations.columns:
        return pd.DataFrame(columns=_BLANK_TISSUE_AUDIT_COLUMNS)

    tissue_norm = (
        observations["source_tissue"].astype("string").fillna("").str.strip().str.casefold()
    )
    unresolved_mask = tissue_norm.isin(_UNRESOLVED_TISSUE_VALUES)
    if not unresolved_mask.any():
        return pd.DataFrame(columns=_BLANK_TISSUE_AUDIT_COLUMNS)

    sub = observations.loc[unresolved_mask]
    context_mask = pd.Series(False, index=sub.index)
    for bool_col in ("src_cancer", "src_cell_line"):
        if bool_col in sub.columns:
            context_mask |= sub[bool_col].fillna(False).astype(bool)
    for text_col in ("cell_name", "disease", "cell_type"):
        if text_col in sub.columns:
            context_mask |= sub[text_col].astype("string").fillna("").str.strip().ne("")
    sub = sub.loc[context_mask]
    if sub.empty:
        return pd.DataFrame(columns=_BLANK_TISSUE_AUDIT_COLUMNS)

    overrides = load_pmid_overrides()
    rows: list[dict] = []
    pmid_col = sub["pmid"] if "pmid" in sub.columns else pd.Series(pd.NA, index=sub.index)
    for pmid_val, grp in sub.groupby(pmid_col, dropna=False, sort=False):
        pmid_int: int | None = None
        if not pd.isna(pmid_val):
            try:
                pmid_int = int(pmid_val)
            except (TypeError, ValueError):
                pmid_int = None

        entry = overrides.get(pmid_int, {}) if pmid_int is not None else {}
        has_prov = bool(
            entry.get("source_tissue")
            or entry.get("cell_name")
            or entry.get("disease")
            or entry.get("culture_condition")
        )
        if pmid_int in _REVIEWED_NON_SINGLE_TISSUE_PMIDS:
            status = "reviewed_non_single_tissue"
            note = _REVIEWED_NON_SINGLE_TISSUE_PMIDS[pmid_int]
            severity = "info"
        else:
            status = "missing_source_tissue"
            note = (
                "pmid_overrides has partial provenance without source_tissue"
                if has_prov
                else "blank/unresolved source_tissue with populated cancer/cell-line/context fields"
            )
            severity = "warn"

        def _join_unique(col_name: str, frame: pd.DataFrame = grp) -> str:
            if col_name not in frame.columns:
                return ""
            vals = sorted(
                {v for v in frame[col_name].astype("string").fillna("").str.strip().unique() if v}
            )
            return "; ".join(vals)

        rows.append(
            {
                "pmid": pmid_val,
                "n_observations": len(grp),
                "species": _join_unique("species"),
                "cell_names": _join_unique("cell_name"),
                "diseases": _join_unique("disease"),
                "cell_types": _join_unique("cell_type"),
                "has_pmid_provenance": has_prov,
                "status": status,
                "note": note,
                "severity": severity,
            }
        )

    return (
        pd.DataFrame(rows, columns=_BLANK_TISSUE_AUDIT_COLUMNS)
        .sort_values(["severity", "n_observations"], ascending=[False, False], kind="stable")
        .reset_index(drop=True)
    )


_CLASSICAL_HLA_GENES = frozenset({"A", "B", "C", "DRB1", "DQA1", "DQB1", "DPA1", "DPB1"})

_ALLELE_ACCESSION_AUDIT_COLUMNS = [
    "source",
    "allele",
    "chain",
    "status",
    "detail",
    "severity",
]


def _check_allele_token_accession(
    token: str,
    *,
    source: str,
    findings: list[dict[str, object]],
    seen: set[tuple[str, str, str, str]],
) -> None:
    """Validate one allele/pair token against ``mhcseqs`` (#1076, #1077)."""
    import mhcgnomes

    from .bundle_tables import inspect_allele_accession
    from .curation import classify_allele_resolution

    text = str(token or "").strip()
    if not text:
        return
    is_acc, mut_err = inspect_allele_accession(text)
    if mut_err:
        key = (source, text, text, "invalid_mutation")
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "source": source,
                    "allele": text,
                    "chain": text,
                    "status": "invalid_mutation",
                    "detail": mut_err,
                    "severity": "error",
                }
            )
        return
    if is_acc:
        return

    parsed = mhcgnomes.parse(text, raise_on_error=False)
    if parsed is None:
        return
    chains = (
        [parsed.alpha, parsed.beta]
        if isinstance(parsed, mhcgnomes.Pair)
        else ([parsed] if isinstance(parsed, mhcgnomes.Allele) else [])
    )
    for ch in chains:
        if not isinstance(ch, mhcgnomes.Allele):
            continue
        if getattr(getattr(ch, "species", None), "prefix", "") != "HLA":
            continue
        if getattr(ch, "gene_name", "") not in _CLASSICAL_HLA_GENES:
            continue
        chain_str = ch.to_string()
        if classify_allele_resolution(chain_str) != "four_digit":
            continue
        ch_acc, ch_mut_err = inspect_allele_accession(chain_str)
        if ch_mut_err:
            key = (source, text, chain_str, "invalid_mutation")
            if key not in seen:
                seen.add(key)
                findings.append(
                    {
                        "source": source,
                        "allele": text,
                        "chain": chain_str,
                        "status": "invalid_mutation",
                        "detail": ch_mut_err,
                        "severity": "error",
                    }
                )
        elif not ch_acc:
            key = (source, text, chain_str, "unaccessioned_classical_hla")
            if key not in seen:
                seen.add(key)
                findings.append(
                    {
                        "source": source,
                        "allele": text,
                        "chain": chain_str,
                        "status": "unaccessioned_classical_hla",
                        "detail": (
                            f"{chain_str} is a 4-digit classical HLA allele absent from "
                            f"mhcseqs / IPD-IMGT/HLA"
                        ),
                        "severity": "error",
                    }
                )


def allele_accession_audit(
    *,
    bundle: str | Path | None = None,
    root: str | Path | None = None,
    include_curated_yaml: bool = True,
    require_catalog: bool = False,
) -> pd.DataFrame:
    """Audit ``alleles.parquet`` and curated YAML for invalid mutants or nonexistent classical HLA (#1076, #1077, #1147).

    Flags three hard data-integrity errors:
    - ``catalog_unavailable``: ``mhcseqs`` ``AlleleCatalog`` is missing, unreadable,
      corrupt, or empty — an unavailable check never reports success (raises
      :class:`hitlist.bundle_tables.CatalogUnavailableError` when ``require_catalog=True``).
    - ``invalid_mutation``: ``mhcseqs.load_catalog().get()`` raised ``ValueError``
      (e.g., wild-type residue mismatch like ``HLA-DRB1*03:01 Q74R mutant``).
    - ``unaccessioned_classical_hla``: a 4-digit classical human HLA allele
      (``HLA-A/B/C/DRB1/DQA1/DQB1/DPA1/DPB1``) absent from ``mhcseqs`` / IPD-IMGT/HLA
      (e.g., ``HLA-B*43:01``, ``HLA-DPB1*02:12``, ``HLA-DQA1*02:02``).
    """
    from importlib.resources import files

    from .bundle_tables import CatalogUnavailableError, mhcseqs_catalog_status
    from .curation_yaml import load_curation_yaml
    from .dataset import bundle_path, dataset_path
    from .downloads import data_dir

    catalog, catalog_err = mhcseqs_catalog_status()
    if catalog is None:
        if require_catalog:
            raise CatalogUnavailableError(
                f"Cannot run allele_accession_audit without mhcseqs AlleleCatalog: {catalog_err}"
            )
        return pd.DataFrame(
            [
                {
                    "source": "mhcseqs_catalog",
                    "allele": "",
                    "chain": "",
                    "status": "catalog_unavailable",
                    "detail": f"mhcseqs AlleleCatalog unavailable: {catalog_err}",
                    "severity": "error",
                }
            ]
        )

    findings: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, str]] = set()

    alleles_p: Path | None = None
    try:
        if bundle is not None:
            base_dir = bundle_path(None, bundle=bundle, root=root, allow_legacy=True)
            cand = base_dir / "alleles.parquet"
        else:
            resolved_root = data_dir() if root is None else Path(root)
            cand = dataset_path("alleles.parquet", root=resolved_root)
        if cand.exists():
            alleles_p = cand
    except Exception:
        alleles_p = None

    if alleles_p is not None:
        adf = pd.read_parquet(alleles_p, columns=["allele"])
        for tok in adf["allele"].astype("string").dropna().unique():
            _check_allele_token_accession(
                str(tok), source="alleles.parquet", findings=findings, seen=seen
            )

    if include_curated_yaml:
        for pmid, entry in load_pmid_overrides().items():
            for tok in _flatten_hla_alleles(entry.get("hla_alleles")):
                _check_allele_token_accession(
                    tok, source=f"pmid_overrides:{pmid}:hla_alleles", findings=findings, seen=seen
                )
            for s in entry.get("ms_samples") or []:
                lbl = s.get("sample_label", "")
                raw_mhc = s.get("mhc")
                if raw_mhc:
                    for tok in re.split(r"[;,\s]+", str(raw_mhc).strip()):
                        if tok:
                            _check_allele_token_accession(
                                tok,
                                source=f"pmid_overrides:{pmid}:{lbl}",
                                findings=findings,
                                seen=seen,
                            )
                for a in s.get("alleles") or []:
                    _check_allele_token_accession(
                        str(a),
                        source=f"pmid_overrides:{pmid}:{lbl}",
                        findings=findings,
                        seen=seen,
                    )
            for dst in (entry.get("mhc_restriction_rewrites") or {}).values():
                _check_allele_token_accession(
                    str(dst),
                    source=f"pmid_overrides:{pmid}:mhc_restriction_rewrites",
                    findings=findings,
                    seen=seen,
                )

        ref_data = load_curation_yaml(
            files("hitlist").joinpath("data/reference_mhc_genotypes.yaml")
        )
        cl_map = ref_data.get("cell_lines", ref_data) if isinstance(ref_data, dict) else {}
        items = (
            cl_map.items()
            if isinstance(cl_map, dict)
            else [
                (item.get("name", "?"), item) for item in (cl_map or []) if isinstance(item, dict)
            ]
        )
        for name, entry in items:
            if not isinstance(entry, dict):
                continue
            for key in ("class_i_alleles", "class_ii_alleles", "alleles"):
                for tok in entry.get(key) or []:
                    _check_allele_token_accession(
                        str(tok),
                        source=f"reference_mhc_genotypes:{name}:{key}",
                        findings=findings,
                        seen=seen,
                    )

    if not findings:
        return pd.DataFrame(columns=_ALLELE_ACCESSION_AUDIT_COLUMNS)
    return (
        pd.DataFrame(findings, columns=_ALLELE_ACCESSION_AUDIT_COLUMNS)
        .sort_values(["status", "allele", "source"], kind="mergesort")
        .reset_index(drop=True)
    )


@dataset_snapshot()
def run_all(mhc_class: str | None = None) -> dict[str, pd.DataFrame]:
    """Run every QC check and return a name → DataFrame mapping.

    The CLI ``hitlist qc`` (no subcommand) calls this and prints a summary
    table per check. ``curation_plan`` is intentionally absent — it's a
    pure rollup of the other checks, so including it would double-count
    every signal in the summary.
    """
    return {
        "resolution": resolution_histogram(mhc_class=mhc_class),
        "normalization": normalization_drift(),
        "mhc_tokens": mhc_token_audit(),
        "allele_accession": allele_accession_audit(),
        "cross_reference": cross_reference(mhc_class=mhc_class),
        "discrepancies": discrepancies(mhc_class=mhc_class),
        "proteome_coverage": proteome_coverage(),
        "engineering_drift": engineering_drift_audit(),
        "blank_tissue_provenance": blank_tissue_provenance_audit(),
    }


#: Numeric metric columns of the curation plan, in report order.
#:
#: Listed once.  Three consumers derive from it: the column list built
#: by :func:`_curation_plan_columns`, the numeric-fill loop, and the
#: int-cast loop.  They used to be four hand-maintained copies, so a new
#: metric had to be added in four places and missing one produced a
#: dropped column, an unfilled NaN, or a float truncated to int.
_CURATION_PLAN_METRIC_COLUMNS = (
    "n_rows",
    "suspect_class_label_n",
    "suspect_class_label_rate",
    "borderline_class_label_n",
    "implausible_class_label_n",
    "monoallelic_class_only_n",
    "class_pool_n",
    "nonstandard_aa_n",
    "yaml_only_alleles_n",
    "data_only_alleles_n",
    "normalization_drifts_n",
)

#: Metrics an older ``discrepancies`` frame may simply not have.  Every
#: other metric column is always produced, so "is it available?" is a
#: question only these two can answer.
_OPTIONAL_METRIC_COLUMNS = (
    "borderline_class_label_n",
    "implausible_class_label_n",
)

#: Metrics that are ratios, not counts.  Declared rather than inferred
#: from the column name: an int-cast driven by a ``_rate`` suffix would
#: silently truncate a future ``*_fraction`` / ``*_pct`` metric to zero.
_CURATION_PLAN_FLOAT_METRICS = frozenset({"suspect_class_label_rate"})


def _available_optional_metrics(source_columns) -> list[str]:
    """Which optional metric columns this run actually has.

    ``curation_plan`` asks this same question in three places — when
    building the aggregation, the empty-frame schema and the report
    column list — and used to answer it with a pair of booleans named
    ``has_borderline`` / ``has_implausible``, threaded through a
    string-keyed flag mapping.  Naming the question once removes the
    flags, the mapping and the possibility of a new optional metric
    silently inheriting another tier's answer.
    """
    present = set(source_columns)
    return [c for c in _OPTIONAL_METRIC_COLUMNS if c in present]


def _curation_plan_columns(available_optional: list[str]) -> list[str]:
    """Full curation-plan column list, in report order.

    ``curation_plan`` built this list four separate times — the
    empty-frame schema, the numeric-fill loop, the int-cast loop and the
    final output projection.  This helper serves the two that need the
    *full* list; the fill and cast loops iterate
    :data:`_CURATION_PLAN_METRIC_COLUMNS` directly.
    """
    included = set(available_optional)
    return [
        "pmid",
        "study_label",
        *(
            c
            for c in _CURATION_PLAN_METRIC_COLUMNS
            if c not in _OPTIONAL_METRIC_COLUMNS or c in included
        ),
        "priority_score",
        "severity",
    ]


@dataset_snapshot()
def curation_plan(
    mhc_class: str | None = None,
    min_rows: int = 50,
) -> pd.DataFrame:
    """Per-PMID curation roadmap — joins every other qc signal.

    Combines :func:`discrepancies`, :func:`cross_reference`, and
    :func:`normalization_drift` into one ranked table answering
    "which study should I curate next?". One row per PMID with
    columns:

    - ``study_label`` — friendly study name from
      ``pmid_overrides.yaml``.
    - ``n_rows`` — total observation rows in the corpus for this PMID
      (sum across class I/II buckets).
    - ``suspect_class_label_n`` / ``suspect_class_label_rate`` —
      summed across class buckets (#182). Counts rows whose
      ``mhc_class_label_severity`` is ``suspect`` or ``implausible``.
    - ``borderline_class_label_n`` / ``implausible_class_label_n`` —
      finer-grained breakdown of the same signal. Borderline (bulged
      class-I 13-14aa, short class-II 8-10aa) is uncommon-but-real
      biology and does NOT count toward suspect; implausible is
      almost always curation drift and DOES.
    - ``monoallelic_class_only_n`` — rows where the paper knows the
      allele but IEDB lost it (#45 candidates).
    - ``class_pool_n`` — rows that fell back to per-PMID class pool
      (#37 deconvolution candidates).
    - ``nonstandard_aa_n`` — peptides with X / B / Z / lowercase /
      digits.
    - ``yaml_only_alleles_n`` — alleles in YAML samples but not in
      data — likely curation typo or unmeasured allele.
    - ``data_only_alleles_n`` — 4-digit alleles in data but not in
      any YAML sample — gap in YAML curation.
    - ``normalization_drifts_n`` — alleles in YAML whose
      ``normalize_allele`` output differs from the curated string.
    - ``priority_score`` — sum of the action signals weighted by
      curator-time-cost; higher = more impactful to fix.
    - ``severity`` — propagated worst severity across all signals.

    Sort: descending by ``priority_score``. Use this to pick the
    next study to curate without bouncing between three reports.

    Parameters
    ----------
    mhc_class
        Optional class filter (passed through to ``discrepancies``
        and ``cross_reference``). YAML signals are class-agnostic.
    min_rows
        Drop PMID buckets with fewer than this many rows in the
        discrepancies pass — small buckets give noisy
        percentile-based metrics.
    """
    disc = discrepancies(mhc_class=mhc_class, min_rows=min_rows)
    xref = cross_reference(mhc_class=mhc_class)
    drift = normalization_drift()

    # ── Discrepancies: roll up across class I/II per PMID ────────────
    # A caller fixturing an older discrepancies DataFrame may not have
    # the severity-tier columns, so ask once which of them are here and
    # carry that answer through the three places that need it.
    available_optional = _available_optional_metrics(disc.columns)
    if not disc.empty:
        summed = [
            "n_rows",
            "suspect_class_label_n",
            "monoallelic_class_only_n",
            "class_pool_n",
            "nonstandard_aa_n",
            *available_optional,
        ]
        agg_kwargs: dict = {"study_label": ("study_label", "first")}
        agg_kwargs.update({col: (col, "sum") for col in summed})
        disc_pmid = disc.groupby("pmid", as_index=False).agg(**agg_kwargs).copy()
        disc_pmid["suspect_class_label_rate"] = disc_pmid["suspect_class_label_n"] / disc_pmid[
            "n_rows"
        ].clip(lower=1)
    else:
        disc_pmid = pd.DataFrame(
            columns=[
                "pmid",
                "study_label",
                "n_rows",
                "suspect_class_label_n",
                "monoallelic_class_only_n",
                "class_pool_n",
                "nonstandard_aa_n",
                "suspect_class_label_rate",
                *available_optional,
            ]
        )

    # ── Cross-reference: per-PMID counts of yaml_only / data_only ────
    if not xref.empty:
        xref_pmid = (
            xref.assign(
                _yaml_only=(xref["direction"] == "yaml_only").astype(int),
                _data_only=(xref["direction"] == "data_only").astype(int),
            )
            .groupby("pmid", as_index=False)
            .agg(
                yaml_only_alleles_n=("_yaml_only", "sum"),
                data_only_alleles_n=("_data_only", "sum"),
            )
        )
    else:
        xref_pmid = pd.DataFrame(columns=["pmid", "yaml_only_alleles_n", "data_only_alleles_n"])

    # ── Normalization drift: per-PMID drift count ────────────────────
    if not drift.empty:
        drift_pmid = (
            drift.groupby("pmid", as_index=False)
            .size()
            .rename(columns={"size": "normalization_drifts_n"})
        )
    else:
        drift_pmid = pd.DataFrame(columns=["pmid", "normalization_drifts_n"])

    # ── Outer-merge on pmid ──────────────────────────────────────────
    plan = disc_pmid.merge(xref_pmid, on="pmid", how="outer").merge(
        drift_pmid, on="pmid", how="outer"
    )
    if plan.empty:
        return pd.DataFrame(columns=_curation_plan_columns(available_optional))

    # Backfill study_label for PMIDs that came in via xref/drift only.
    overrides = load_pmid_overrides()
    needs_label = plan["study_label"].isna() | (plan["study_label"] == "")
    plan.loc[needs_label, "study_label"] = plan.loc[needs_label, "pmid"].map(
        lambda p: overrides.get(int(p), {}).get("study_label", "") if pd.notna(p) else ""
    )

    for c in _CURATION_PLAN_METRIC_COLUMNS:
        if c in plan.columns:
            # Avoid the pandas 3.0 FutureWarning about implicit
            # downcast-on-fillna by going through numeric coercion.
            plan[c] = pd.to_numeric(plan[c], errors="coerce").fillna(0)

    # Priority score — weights chosen so each signal contributes a
    # comparable share when present at typical scale (rows per study
    # are O(10-100K), allele divergences O(1-10), so multiplying allele
    # counts by a constant aligns them with rate-style row signals).
    plan["priority_score"] = (
        plan["suspect_class_label_n"]
        + plan["monoallelic_class_only_n"]
        + plan["nonstandard_aa_n"]
        + 1000 * plan["yaml_only_alleles_n"]
        + 100 * plan["data_only_alleles_n"]
        + 10000 * plan["normalization_drifts_n"]
    )

    def _severity(row) -> str:
        if (
            row["normalization_drifts_n"] > 0
            or row["yaml_only_alleles_n"] > 0
            or (row["suspect_class_label_rate"] >= 0.05 and row["suspect_class_label_n"] > 0)
            or row["monoallelic_class_only_n"] > 0
            or row["nonstandard_aa_n"] > 0
        ):
            return "warn"
        if row["data_only_alleles_n"] > 0 or row["class_pool_n"] > 0:
            return "info"
        return "info"

    plan["severity"] = plan.apply(_severity, axis=1)
    plan = plan.sort_values(["priority_score", "n_rows"], ascending=[False, False], kind="stable")

    # Cast counts to int (groupby + outer merge may have promoted them
    # to float64 via NaN fills).
    int_cols = [
        c
        for c in _curation_plan_columns(available_optional)
        if c in _CURATION_PLAN_METRIC_COLUMNS and c not in _CURATION_PLAN_FLOAT_METRICS
    ]
    for c in int_cols:
        if c in plan.columns:
            plan[c] = plan[c].astype(int)

    output_cols = _curation_plan_columns(available_optional)
    return plan[output_cols].reset_index(drop=True)


@dataset_snapshot()
def proteome_coverage(
    min_rows: int = 1,
    use_uniprot: bool = False,
) -> pd.DataFrame:
    """Per-source-organism proteome registry coverage.

    Buckets observation rows by ``source_organism`` and reports whether
    a reference proteome is registered in
    :data:`hitlist.downloads.SPECIES_PROTEOMES` /
    :data:`hitlist.downloads.VIRAL_PROTEOMES`. Surfaces the gap that
    blocks downstream features needing a per-organism proteome — flank
    extraction, gene-name lookup, source-protein audits — without
    actually fetching anything (#39).

    Parameters
    ----------
    min_rows
        Drop organisms with fewer than this many rows (default ``1``;
        the long-tail of singleton organisms is uninteresting for
        coverage decisions).
    use_uniprot
        Forwarded to :func:`hitlist.downloads.lookup_proteome`. When
        ``True``, the resolver will hit UniProt's REST endpoint for
        organisms not in the curated registry — slower but more
        permissive. Default ``False`` so this report is offline.

    Returns
    -------
    pd.DataFrame
        Sorted descending by ``n_rows``. Columns:

        - ``source_organism`` — IEDB / supplement organism string
        - ``n_rows`` — observation rows for that organism
        - ``n_pmids`` — distinct PMIDs in that bucket
        - ``has_proteome`` — ``True`` iff
          :func:`lookup_proteome` resolves it
        - ``proteome_kind`` — ``"ensembl"`` / ``"uniprot"`` / ``""``
        - ``proteome_id`` — UPID or Ensembl species name
        - ``severity`` — ``"warn"`` if no proteome and ``n_rows >= 100``
          (curation-priority cluster), ``"info"`` otherwise

    Examples
    --------
    >>> from hitlist.qc import proteome_coverage
    >>> df = proteome_coverage(min_rows=100)
    >>> df[~df.has_proteome].head()
    """
    from .downloads import lookup_proteome
    from .observations import is_built, load_observations

    if not is_built():
        raise FileNotFoundError(
            "observations.parquet has not been built. Run 'hitlist build observations' first."
        )

    df = load_observations(columns=["source_organism", "pmid"])
    if df.empty:
        return pd.DataFrame(
            columns=[
                "source_organism",
                "n_rows",
                "n_pmids",
                "has_proteome",
                "proteome_kind",
                "proteome_id",
                "severity",
            ]
        )

    df["source_organism"] = fillna_scalar_safe(df["source_organism"], "")
    # ``observed=True`` -- ``source_organism`` is categorical (#597).
    grouped = df.groupby("source_organism", as_index=False, observed=True).agg(
        n_rows=("source_organism", "size"),
        n_pmids=("pmid", "nunique"),
    )
    grouped = grouped[grouped["n_rows"] >= min_rows].copy()

    # Resolve each unique organism string once (lookup is @cache'd at
    # the species-name layer but the substring fallback is not, so
    # hoisting per-row to per-unique avoids re-scanning VIRAL_PROTEOMES
    # for every row).
    def _resolve(org: str) -> tuple[bool, str, str]:
        if not org:
            return (False, "", "")
        entry = lookup_proteome(org, use_uniprot=use_uniprot)
        if entry is None:
            return (False, "", "")
        kind = str(entry.get("kind", ""))
        if kind == "ensembl":
            pid = str(entry.get("species", ""))
        else:
            pid = str(entry.get("proteome_id", ""))
        return (True, kind, pid)

    # Iterate rather than ``Series.map``: ``source_organism`` is one of
    # ``builder._CATEGORICAL_BUILD_COLUMNS``, so ``load_observations`` hands it
    # over as a ``category``, and ``Categorical.map`` tries to build new
    # *categories* out of ``_resolve``'s tuples -- which raises
    # ``NotImplementedError: initializing a Series from a MultiIndex``. That
    # made ``qc.proteome_coverage()`` fail outright on the built corpus; the
    # tests missed it because the fixture wrote plain strings, a dtype
    # production never has (#597).
    resolved = [_resolve(organism) for organism in grouped["source_organism"]]
    grouped["has_proteome"] = [r[0] for r in resolved]
    grouped["proteome_kind"] = [r[1] for r in resolved]
    grouped["proteome_id"] = [r[2] for r in resolved]

    # Curation-priority severity: a missing-proteome organism with >=100
    # rows is a real gap; <100 rows is the long tail and not worth
    # registering one-at-a-time.
    grouped["severity"] = "info"
    warn_mask = (~grouped["has_proteome"]) & (grouped["n_rows"] >= 100)
    grouped.loc[warn_mask, "severity"] = "warn"

    grouped = grouped.sort_values(["n_rows", "source_organism"], ascending=[False, True])
    return grouped.reset_index(drop=True)


def _value_counts_dict(series: pd.Series, *, default: str = "") -> dict[str, int]:
    """Return deterministic string-keyed value counts summing to ``len(series)``."""
    s = series.astype("string").fillna(default).str.strip()
    if default:
        s = s.mask(s.eq(""), default)
    counts = s.value_counts(dropna=False)
    return {
        str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    }


def presto_readiness_audit(
    *,
    bundle: str | Path | None = None,
    root=None,
) -> dict[str, object]:
    """Zero-drop completeness & provenance audit for Presto training readiness.

    Verifies that 100% of MS ligand rows in a bundle are accounted for across
    every stratification axis (MHC class, allele cardinality, bag completeness,
    allele pairing, sample attribution, PTM category, contaminant basis),
    checks that zero positive MS rows leaked into ``other_assays.parquet``,
    checks ``samples.parquet`` FK row-sum integrity, and summarizes proteome /
    reference-protein / cross-modality coverage.

    Works on both fresh bundles (reading persisted columns directly) and older
    bundles (deriving missing annotation columns on the fly).
    """
    import pyarrow.parquet as pq

    from .bundle_tables import build_samples_table
    from .dataset import bundle_path, dataset_path
    from .downloads import data_dir
    from .host_flanks import (
        _HOST_TAXON_IDS,
        HOST_PROTEIN_FILE,
        primary_flanks_path,
        proteomes_path,
    )
    from .mhc_genotypes import annotate_allele_set_quality
    from .observations import observations_path, other_assays_path
    from .peptide_modifications import annotate_ptm_and_contaminant_provenance

    if bundle is not None:
        base_dir = bundle_path(None, bundle=bundle, root=root, allow_legacy=True)
        obs_p = bundle_path("observations", bundle=base_dir)
        other_p = bundle_path("other_assays", bundle=base_dir)
        samp_p = bundle_path("samples", bundle=base_dir)
        prot_p = proteomes_path(bundle=base_dir)
        pf_p = primary_flanks_path(bundle=base_dir)
        host_prot_p = base_dir / HOST_PROTEIN_FILE
    else:
        resolved_root = data_dir() if root is None else Path(root)
        obs_p = (
            dataset_path("observations.parquet", root=resolved_root)
            if root is not None
            else observations_path()
        )
        other_p = (
            dataset_path("other_assays.parquet", root=resolved_root)
            if root is not None
            else other_assays_path()
        )
        samp_p = dataset_path("samples.parquet", root=resolved_root)
        prot_p = proteomes_path(root=resolved_root)
        pf_p = primary_flanks_path(root=resolved_root)
        host_prot_p = dataset_path(HOST_PROTEIN_FILE, root=resolved_root)

    if not obs_p.exists():
        raise FileNotFoundError(f"{obs_p} does not exist. Run 'hitlist build' or specify --bundle.")

    obs_schema = set(pq.read_schema(obs_p).names)
    wanted_obs = [
        "peptide",
        "pmid",
        "source",
        "mhc_class",
        "mhc_species",
        "mhc_allele_set",
        "mhc_restriction",
        "serotypes",
        "host_mhc_types",
        "mhc_allele_provenance",
        "mhc_allele_set_size",
        "is_monoallelic",
        "mhc_locus_set",
        "mhc_typing_resolution",
        "mhc_allele_cardinality",
        "mhc_allele_set_completeness",
        "mhc_bag_completeness",
        "allele_pairing_status",
        "is_predicted_restriction",
        "restriction_evidence",
        "mhc_restriction_evidence_code",
        "host_sex",
        "host_geolocation",
        "n_subjects_tested",
        "n_subjects_responded",
        "response_frequency_pct",
        "pdb_id",
        "reference_year",
        "epitope_start_pos",
        "epitope_end_pos",
        "iedb_modifications",
        "source_molecule",
        "sample_id",
        "cell_line_name",
        "cell_type",
        "source_tissue",
        "disease",
        "attributed_sample_label",
        "has_ptm",
        "peptide_modifications",
        "peptide_modifications_raw",
        "ptm_category",
        "is_potential_contaminant",
        "supplementary_file",
        "contaminant_basis",
        "ms_confidence_tier",
        "ms_id_evidence",
        "ms_psm_count",
        "ms_qvalue",
        "ms_pep",
        "ms_localization_probability",
    ]
    obs_cols = [c for c in wanted_obs if c in obs_schema]
    obs = pd.read_parquet(obs_p, columns=obs_cols)
    n_ms_rows = len(obs)
    n_unique_peptides = (
        int(obs["peptide"].nunique()) if n_ms_rows and "peptide" in obs.columns else 0
    )

    # Derive allele-set quality columns on the fly for older bundles (supporting
    # legacy mhc_allele_cardinality / mhc_bag_completeness transparently).
    if "mhc_typing_resolution" not in obs.columns and "mhc_allele_cardinality" in obs.columns:
        obs["mhc_typing_resolution"] = obs["mhc_allele_cardinality"]
    if "mhc_allele_set_completeness" not in obs.columns and "mhc_bag_completeness" in obs.columns:
        obs["mhc_allele_set_completeness"] = obs["mhc_bag_completeness"]
    allele_set_cols = (
        "mhc_typing_resolution",
        "mhc_allele_set_completeness",
        "allele_pairing_status",
        "is_predicted_restriction",
    )
    if any(c not in obs.columns for c in allele_set_cols):
        obs = annotate_allele_set_quality(obs)

    # Derive PTM & contaminant provenance on the fly for older bundles.
    if "ptm_category" not in obs.columns or "contaminant_basis" not in obs.columns:
        obs = annotate_ptm_and_contaminant_provenance(obs)

    by_mhc_class = (
        _value_counts_dict(obs["mhc_class"], default="unknown")
        if "mhc_class" in obs.columns
        else {"unknown": n_ms_rows}
    )
    by_typing_resolution = _value_counts_dict(obs["mhc_typing_resolution"], default="unknown")
    by_allele_set_completeness = _value_counts_dict(
        obs["mhc_allele_set_completeness"], default="unknown"
    )
    by_allele_pairing_status = _value_counts_dict(
        obs["allele_pairing_status"], default="not_applicable"
    )
    by_ptm_category = _value_counts_dict(obs["ptm_category"], default="unknown")
    by_contaminant_basis = _value_counts_dict(obs["contaminant_basis"], default="none")
    n_predicted_restriction_rows = int(
        obs["is_predicted_restriction"].astype("boolean").fillna(False).sum()
    )

    # Class-label length implausibility count (same contract as observations/bundle_tables).
    if n_ms_rows and "peptide" in obs.columns and "mhc_class" in obs.columns:
        bare_len = (
            obs["peptide"].astype("string").str.split(" + ", n=1, regex=False).str[0].str.len()
        )
        cls_s = obs["mhc_class"].astype("string").fillna("")
        n_class_label_implausible_rows = int(
            (
                ((cls_s == "I") & ((bare_len >= 18) | (bare_len <= 7)))
                | ((cls_s == "II") & ((bare_len >= 45) | (bare_len <= 4)))
            )
            .fillna(False)
            .sum()
        )
    else:
        n_class_label_implausible_rows = 0

    # Sample context & attribution accounting.
    samples_df: pd.DataFrame | None = None
    if samp_p.exists():
        samples_df = pd.read_parquet(samp_p)
    elif n_ms_rows:
        samples_df = build_samples_table(obs)

    by_sample_attribution: dict[str, int] = {}
    sample_context: dict[str, object] = {
        "n_samples": 0,
        "n_sample_rows_sum": 0,
        "sample_fk_complete": True,
        "n_rows_with_condition_id": 0,
        "n_rows_with_line_expression": 0,
        "n_rows_with_bulk_proteomics": 0,
        "n_rows_vital_organ": 0,
        "n_rows_chimeric_mhc_host": 0,
        "mean_sample_flank_coverage": None,
    }
    if samples_df is not None and not samples_df.empty:
        n_samples = len(samples_df)
        row_counts = (
            pd.to_numeric(samples_df["n_rows"], errors="coerce").fillna(0).astype("int64")
            if "n_rows" in samples_df.columns
            else pd.Series(0, index=samples_df.index, dtype="int64")
        )
        n_sample_rows_sum = int(row_counts.sum())
        fk_ok = n_sample_rows_sum == n_ms_rows
        if "sample_id" in obs.columns and "sample_id" in samples_df.columns and n_ms_rows:
            obs_sids = set(obs["sample_id"].astype("string").dropna().unique())
            samp_sids = set(samples_df["sample_id"].astype("string").dropna().unique())
            fk_ok = fk_ok and obs_sids <= samp_sids
        if "sample_attribution" in samples_df.columns:
            sa_s = samples_df["sample_attribution"].astype("string").fillna("").str.strip()
            sa_s = sa_s.mask(sa_s.eq(""), "uncurated")
            agg_sa = row_counts.groupby(sa_s).sum()
            by_sample_attribution = {
                str(k): int(v)
                for k, v in sorted(agg_sa.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
            }
        else:
            by_sample_attribution = {"uncurated": n_sample_rows_sum}

        def _row_sum_where(col: str, *, non_empty: bool = False) -> int:
            if col not in samples_df.columns:
                return 0
            if non_empty:
                mask = samples_df[col].astype("string").fillna("").str.strip().ne("")
            else:
                mask = samples_df[col].astype("boolean").fillna(False).astype(bool)
            return int(row_counts[mask].sum())

        mean_flank_cov = None
        if "flank_coverage" in samples_df.columns:
            valid_cov = pd.to_numeric(samples_df["flank_coverage"], errors="coerce").dropna()
            if not valid_cov.empty:
                mean_flank_cov = round(float(valid_cov.mean()), 6)

        sample_context = {
            "n_samples": n_samples,
            "n_sample_rows_sum": n_sample_rows_sum,
            "sample_fk_complete": bool(fk_ok),
            "n_rows_with_condition_id": _row_sum_where("condition_id", non_empty=True),
            "n_rows_with_line_expression": _row_sum_where("has_line_expression"),
            "n_rows_with_bulk_proteomics": _row_sum_where("has_bulk_proteomics"),
            "n_rows_vital_organ": _row_sum_where("is_vital_organ"),
            "n_rows_chimeric_mhc_host": _row_sum_where("is_chimeric_mhc_host"),
            "mean_sample_flank_coverage": mean_flank_cov,
        }
    elif n_ms_rows == 0:
        by_sample_attribution = {}
    else:
        by_sample_attribution = {"uncurated": n_ms_rows}

    # Audit other_assays.parquet for zero leaked positive MS observations.
    other_summary: dict[str, object] = {
        "n_other_rows": 0,
        "n_measured_negative_ms_rows": 0,
        "n_positive_non_ms_rows": 0,
        "n_leaked_positive_ms_rows": 0,
        "by_assay_group": {},
    }
    if other_p.exists():
        o_schema = set(pq.read_schema(other_p).names)
        o_cols = [
            c
            for c in (
                "is_ms_observation",
                "ms_outcome_status",
                "qualitative_measurement",
                "assay_group",
                "assay_method",
            )
            if c in o_schema
        ]
        other_df = pd.read_parquet(other_p, columns=o_cols or None)
        n_other = len(other_df)
        if n_other:
            is_ms_pos = (
                other_df["is_ms_observation"].astype("boolean").fillna(False)
                if "is_ms_observation" in other_df.columns
                else pd.Series(False, index=other_df.index)
            )
            ms_status = (
                other_df["ms_outcome_status"].astype("string").fillna("").str.lower()
                if "ms_outcome_status" in other_df.columns
                else pd.Series("", index=other_df.index, dtype="string")
            )
            qual = (
                other_df["qualitative_measurement"].astype("string").fillna("").str.lower()
                if "qualitative_measurement" in other_df.columns
                else pd.Series("", index=other_df.index, dtype="string")
            )
            is_neg_ms = ms_status.eq("negative") | (
                ms_status.eq("") & qual.str.startswith("negative")
            )
            is_pos_non_ms = (~is_neg_ms) & (~is_ms_pos) & qual.str.startswith("positive")
            leaked = is_ms_pos | ms_status.eq("positive")
            grp_col = "assay_group" if "assay_group" in other_df.columns else "assay_method"
            by_grp = (
                _value_counts_dict(other_df[grp_col], default="unknown")
                if grp_col in other_df.columns
                else {"unknown": n_other}
            )
            other_summary = {
                "n_other_rows": n_other,
                "n_measured_negative_ms_rows": int(is_neg_ms.sum()),
                "n_positive_non_ms_rows": int(is_pos_non_ms.sum()),
                "n_leaked_positive_ms_rows": int(leaked.sum()),
                "by_assay_group": by_grp,
            }

    # Proteome & reference-protein coverage (vertebrate host vs non-host/pathogen).
    n_proteomes = 0
    n_host_proteomes = 0
    n_non_host_proteomes = 0
    if prot_p.exists():
        prot_df = pd.read_parquet(prot_p, columns=["proteome_id"])
        pids = prot_df["proteome_id"].astype("string").fillna("").tolist()
        n_proteomes = len(pids)
        n_host_proteomes = sum(1 for p in pids if p in _HOST_TAXON_IDS)
        n_non_host_proteomes = n_proteomes - n_host_proteomes

    n_ref_proteins = 0
    n_host_ref_proteins = 0
    n_non_host_ref_proteins = 0
    if host_prot_p.exists():
        hp_df = pd.read_parquet(host_prot_p, columns=["proteome_id"])
        hp_pids = hp_df["proteome_id"].astype("string").fillna("")
        n_ref_proteins = len(hp_pids)
        n_host_ref_proteins = int(hp_pids.isin(_HOST_TAXON_IDS).sum())
        n_non_host_ref_proteins = n_ref_proteins - n_host_ref_proteins

    n_primary_flank_pairs = 0
    if pf_p.exists():
        n_primary_flank_pairs = int(pq.read_metadata(pf_p).num_rows)

    proteomes_summary = {
        "n_proteomes": n_proteomes,
        "n_vertebrate_host_proteomes": n_host_proteomes,
        "n_non_host_proteomes": n_non_host_proteomes,
        "n_reference_proteins": n_ref_proteins,
        "n_vertebrate_host_reference_proteins": n_host_ref_proteins,
        "n_non_host_reference_proteins": n_non_host_ref_proteins,
        "n_primary_flank_pairs": n_primary_flank_pairs,
    }

    # IEDB metadata sanity checks & coverage (#1064, #1071).
    # Mirror _predicted_restriction_mask() in hitlist/mhc_genotypes.py, which
    # explicitly excludes curated monoallelic rows (is_monoallelic=True).
    n_unflagged_inferred_restrictions = 0
    if n_ms_rows and "mhc_restriction_evidence_code" in obs.columns:
        raw_ev_s = obs["mhc_restriction_evidence_code"].astype("string").fillna("").str.lower()
        rev_s = (
            obs["restriction_evidence"].astype("string").fillna("").str.lower()
            if "restriction_evidence" in obs.columns
            else pd.Series("", index=obs.index, dtype="string")
        )
        pred_b = obs["is_predicted_restriction"].astype("boolean").fillna(False)
        mono_b = (
            obs["is_monoallelic"].astype("boolean").fillna(False)
            if "is_monoallelic" in obs.columns
            else pd.Series(False, index=obs.index, dtype="boolean")
        )
        n_unflagged_inferred_restrictions = int(
            (
                raw_ev_s.str.contains("statistically inferred", regex=False, na=False)
                & rev_s.isin(["", "unknown"])
                & (~pred_b)
                & (~mono_b)
            ).sum()
        )

    n_invalid_metadata_values = 0
    if n_ms_rows:
        if "host_sex" in obs.columns:
            sex_s = obs["host_sex"].astype("string").fillna("")
            n_invalid_metadata_values += int((~sex_s.isin(["", "M", "F"])).sum())
        if "n_subjects_tested" in obs.columns and "n_subjects_responded" in obs.columns:
            nt = pd.to_numeric(obs["n_subjects_tested"], errors="coerce")
            nr = pd.to_numeric(obs["n_subjects_responded"], errors="coerce")
            n_invalid_metadata_values += int(((nt < 0) | (nr < 0) | (nr > nt)).fillna(False).sum())
        if "response_frequency_pct" in obs.columns:
            rf = pd.to_numeric(obs["response_frequency_pct"], errors="coerce")
            n_invalid_metadata_values += int(((rf < 0.0) | (rf > 100.0)).fillna(False).sum())
        if "epitope_start_pos" in obs.columns and "epitope_end_pos" in obs.columns:
            sp = pd.to_numeric(obs["epitope_start_pos"], errors="coerce")
            ep = pd.to_numeric(obs["epitope_end_pos"], errors="coerce")
            n_invalid_metadata_values += int(((sp < 1) | (ep < 1) | (sp > ep)).fillna(False).sum())
        if "ms_confidence_tier" in obs.columns:
            from .curation import MS_CONFIDENCE_TIER_VALUES

            ct_s = obs["ms_confidence_tier"].astype("string").fillna("")
            n_invalid_metadata_values += int(
                (ct_s.ne("") & (~ct_s.isin(MS_CONFIDENCE_TIER_VALUES))).sum()
            )
        if "ms_id_evidence" in obs.columns:
            from .curation import MS_ID_EVIDENCE_VALUES

            ie_s = obs["ms_id_evidence"].astype("string").fillna("")
            n_invalid_metadata_values += int(
                (ie_s.ne("") & (~ie_s.isin(MS_ID_EVIDENCE_VALUES))).sum()
            )
        if "ms_psm_count" in obs.columns:
            pc_s = pd.to_numeric(obs["ms_psm_count"], errors="coerce")
            n_invalid_metadata_values += int((pc_s < 1).fillna(False).sum())
        for prob_col in ("ms_qvalue", "ms_pep", "ms_localization_probability"):
            if prob_col in obs.columns:
                pv = pd.to_numeric(obs[prob_col], errors="coerce")
                n_invalid_metadata_values += int(((pv < 0.0) | (pv > 1.0)).fillna(False).sum())
    if samples_df is not None and not samples_df.empty:
        from .curation import (
            ALKYLATION_STATE_VALUES,
            FDR_LEVEL_VALUES,
            FDR_TIER_VALUES,
            INSTRUMENT_FAMILY_VALUES,
            SEARCH_ENGINE_FAMILY_VALUES,
        )

        for enum_col, allowed_vals in (
            ("fdr_tier", FDR_TIER_VALUES),
            ("fdr_level", FDR_LEVEL_VALUES),
            ("alkylation_state", ALKYLATION_STATE_VALUES),
            ("instrument_family", INSTRUMENT_FAMILY_VALUES),
            ("search_engine_family", SEARCH_ENGINE_FAMILY_VALUES),
        ):
            if enum_col in samples_df.columns:
                ev_col = samples_df[enum_col].astype("string").fillna("")
                n_invalid_metadata_values += int(
                    (ev_col.ne("") & (~ev_col.isin(allowed_vals))).sum()
                )
        if "fdr_min_pct" in samples_df.columns and "fdr_max_pct" in samples_df.columns:
            fmin = pd.to_numeric(samples_df["fdr_min_pct"], errors="coerce")
            fmax = pd.to_numeric(samples_df["fdr_max_pct"], errors="coerce")
            n_invalid_metadata_values += int(
                ((fmin < 0.0) | (fmin > 100.0) | (fmax < 0.0) | (fmax > 100.0) | (fmin > fmax))
                .fillna(False)
                .sum()
            )

    n_collapsed_predicted_restrictions = 0
    if (
        n_ms_rows
        and "is_predicted_restriction" in obs.columns
        and "mhc_allele_provenance" in obs.columns
    ):
        pred_b2 = obs["is_predicted_restriction"].astype("boolean").fillna(False)
        mono_b2 = (
            obs["is_monoallelic"].astype("boolean").fillna(False)
            if "is_monoallelic" in obs.columns
            else pd.Series(False, index=obs.index, dtype="boolean")
        )
        prov_s2 = obs["mhc_allele_provenance"].astype("string").fillna("")
        if "mhc_allele_set_size" in obs.columns:
            sz_s2 = pd.to_numeric(obs["mhc_allele_set_size"], errors="coerce").fillna(0)
            size1_mask = sz_s2.eq(1)
        elif "mhc_allele_set" in obs.columns:
            aset_s2 = obs["mhc_allele_set"].astype("string").fillna("")
            size1_mask = aset_s2.ne("") & (~aset_s2.str.contains(";", regex=False))
        else:
            size1_mask = pd.Series(True, index=obs.index)
        n_collapsed_predicted_restrictions = int(
            (pred_b2 & (~mono_b2) & prov_s2.eq("exact") & size1_mask).sum()
        )

    iedb_metadata_coverage = {
        "n_rows_with_mhc_evidence_code": (
            int(obs["mhc_restriction_evidence_code"].astype("string").fillna("").ne("").sum())
            if n_ms_rows and "mhc_restriction_evidence_code" in obs.columns
            else 0
        ),
        "n_rows_with_host_sex": (
            int(obs["host_sex"].astype("string").fillna("").ne("").sum())
            if n_ms_rows and "host_sex" in obs.columns
            else 0
        ),
        "n_rows_with_host_geolocation": (
            int(obs["host_geolocation"].astype("string").fillna("").ne("").sum())
            if n_ms_rows and "host_geolocation" in obs.columns
            else 0
        ),
        "n_rows_with_subject_counts": (
            int(obs["n_subjects_tested"].notna().sum())
            if n_ms_rows and "n_subjects_tested" in obs.columns
            else 0
        ),
        "n_rows_with_pdb_id": (
            int(obs["pdb_id"].astype("string").fillna("").ne("").sum())
            if n_ms_rows and "pdb_id" in obs.columns
            else 0
        ),
        "n_rows_with_source_molecule": (
            int(obs["source_molecule"].astype("string").fillna("").ne("").sum())
            if n_ms_rows and "source_molecule" in obs.columns
            else 0
        ),
        "n_unflagged_inferred_restrictions": n_unflagged_inferred_restrictions,
        "n_collapsed_predicted_restrictions": n_collapsed_predicted_restrictions,
        "n_invalid_metadata_values": n_invalid_metadata_values,
    }

    # Allele accession & mutation validation audit on alleles.parquet (#1076, #1077).
    alleles_p = (
        base_dir / "alleles.parquet"
        if bundle is not None
        else dataset_path("alleles.parquet", root=resolved_root)
    )
    n_invalid_mhc_mutations = 0
    n_unaccessioned_classical_hla = 0
    n_catalog_unavailable = 0
    if alleles_p.exists():
        acc_audit = allele_accession_audit(
            bundle=base_dir if bundle is not None else None,
            root=None if bundle is not None else resolved_root,
            include_curated_yaml=False,
        )
        if not acc_audit.empty:
            n_catalog_unavailable = int((acc_audit["status"] == "catalog_unavailable").sum())
            n_invalid_mhc_mutations = int((acc_audit["status"] == "invalid_mutation").sum())
            n_unaccessioned_classical_hla = int(
                (acc_audit["status"] == "unaccessioned_classical_hla").sum()
            )

    checks = {
        "mhc_class_sums_to_ms_rows": sum(by_mhc_class.values()) == n_ms_rows,
        "typing_resolution_sums_to_ms_rows": sum(by_typing_resolution.values()) == n_ms_rows,
        "allele_set_completeness_sums_to_ms_rows": sum(by_allele_set_completeness.values())
        == n_ms_rows,
        "allele_pairing_status_sums_to_ms_rows": sum(by_allele_pairing_status.values())
        == n_ms_rows,
        "ptm_category_sums_to_ms_rows": sum(by_ptm_category.values()) == n_ms_rows,
        "contaminant_basis_sums_to_ms_rows": sum(by_contaminant_basis.values()) == n_ms_rows,
        "sample_attribution_sums_to_ms_rows": (
            sum(by_sample_attribution.values()) == n_ms_rows
            if sample_context["n_samples"]
            else n_ms_rows == 0
        ),
        "sample_fk_complete": bool(sample_context["sample_fk_complete"]),
        "zero_leaked_positive_ms_in_other_assays": other_summary["n_leaked_positive_ms_rows"] == 0,
        "zero_unflagged_statistically_inferred_restrictions": (
            n_unflagged_inferred_restrictions == 0
        ),
        "zero_collapsed_predicted_restrictions": n_collapsed_predicted_restrictions == 0,
        "valid_iedb_metadata_ranges": n_invalid_metadata_values == 0,
        "mhcseqs_catalog_available": n_catalog_unavailable == 0,
        "zero_invalid_mhc_mutations": n_invalid_mhc_mutations == 0,
        "zero_unaccessioned_classical_hla": n_unaccessioned_classical_hla == 0,
    }

    return {
        "n_ms_rows": n_ms_rows,
        "n_unique_peptides": n_unique_peptides,
        "n_samples": int(sample_context["n_samples"]),
        "n_predicted_restriction_rows": n_predicted_restriction_rows,
        "n_class_label_implausible_rows": n_class_label_implausible_rows,
        "n_invalid_mhc_mutations": n_invalid_mhc_mutations,
        "n_unaccessioned_classical_hla": n_unaccessioned_classical_hla,
        "by_mhc_class": by_mhc_class,
        "by_typing_resolution": by_typing_resolution,
        "by_allele_set_completeness": by_allele_set_completeness,
        "by_allele_pairing_status": by_allele_pairing_status,
        "by_sample_attribution": by_sample_attribution,
        "by_ptm_category": by_ptm_category,
        "by_contaminant_basis": by_contaminant_basis,
        "other_assays": other_summary,
        "proteomes": proteomes_summary,
        "sample_context": sample_context,
        "iedb_metadata_coverage": iedb_metadata_coverage,
        "invariants": {
            "all_passed": all(checks.values()),
            "checks": checks,
        },
    }


def presto_readiness_table(audit: dict[str, Any]) -> pd.DataFrame:
    """Flatten :func:`presto_readiness_audit` output into a tidy CSV-friendly DataFrame."""
    n_ms = int(audit.get("n_ms_rows") or 0)
    rows: list[dict[str, object]] = []

    def _add(section: str, metric: str, value: object, *, as_fraction: bool = False) -> None:
        frac = (
            round(float(value) / n_ms, 6)
            if as_fraction and n_ms > 0 and isinstance(value, (int, float))
            else pd.NA
        )
        rows.append(
            {
                "section": section,
                "metric": metric,
                "value": value,
                "fraction_of_ms_rows": frac,
            }
        )

    _add("totals", "n_ms_rows", n_ms, as_fraction=True)
    _add("totals", "n_unique_peptides", audit.get("n_unique_peptides", 0))
    _add("totals", "n_samples", audit.get("n_samples", 0))
    _add(
        "totals",
        "n_predicted_restriction_rows",
        audit.get("n_predicted_restriction_rows", 0),
        as_fraction=True,
    )
    _add(
        "totals",
        "n_class_label_implausible_rows",
        audit.get("n_class_label_implausible_rows", 0),
        as_fraction=True,
    )

    for section in (
        "by_mhc_class",
        "by_typing_resolution",
        "by_allele_set_completeness",
        "by_allele_pairing_status",
        "by_sample_attribution",
        "by_ptm_category",
        "by_contaminant_basis",
    ):
        for k, v in (audit.get(section) or {}).items():
            _add(section, str(k), int(v), as_fraction=True)

    for k, v in (audit.get("sample_context") or {}).items():
        _add("sample_context", str(k), v, as_fraction=str(k).startswith("n_rows_"))

    other = audit.get("other_assays") or {}
    for k, v in other.items():
        if k == "by_assay_group" and isinstance(v, dict):
            for gk, gv in v.items():
                _add("other_assays_by_group", str(gk), int(gv))
        else:
            _add("other_assays", str(k), v)

    for k, v in (audit.get("proteomes") or {}).items():
        _add("proteomes", str(k), v)

    inv = audit.get("invariants") or {}
    _add("invariants", "all_passed", bool(inv.get("all_passed", False)))
    for k, v in (inv.get("checks") or {}).items():
        _add("invariants", str(k), bool(v))

    return pd.DataFrame(rows, columns=["section", "metric", "value", "fraction_of_ms_rows"])


#: Built-in non-author resource, journal, database, and consortium prefixes allowed in
#: registry ``study_label`` values without triggering an author mismatch (#1255).
DEFAULT_STUDY_LABEL_CONSORTIUM_NAMES: frozenset[str] = frozenset(
    {
        "arms",
        "cedar",
        "depmap",
        "gtex",
        "hla ligand atlas",
        "hpa",
        "iedb",
        "j virol",
        "jbc",
        "merops",
        "proteometools",
        "sci rep",
        "systemhc",
        "systemhc atlas",
        "tcga",
    }
)

_NON_AUTHOR_STUDY_LABEL_KINDS: frozenset[str] = frozenset(
    {"consortium", "resource", "journal", "cell_line", "cohort", "accession"}
)
_NOBILIARY_PARTICLES: tuple[str, ...] = (
    "van der ",
    "van den ",
    "de la ",
    "de los ",
    "de ",
    "del ",
    "della ",
    "di ",
    "la ",
    "le ",
    "van ",
    "von ",
)
_YEAR_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b", re.IGNORECASE)
_ACCESSION_TOKEN_RE = re.compile(r"^(?:pxd|msv|gse|prjna|pdb|pass)\d+$", re.IGNORECASE)
_STUDY_LABEL_CONSISTENCY_COLUMNS: list[str] = [
    "registry",
    "dataset_id",
    "pmid",
    "study_label",
    "lead_surnames",
    "first_author",
    "status",
    "reason",
    "severity",
]


def _normalize_citation_text(value: object) -> str:
    """Fold Unicode accents, case, and whitespace for citation/surname matching."""
    text = str(value or "").strip()
    if not text:
        return ""
    folded = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).lower().strip()


def _strip_nobiliary_prefix(norm_surname: str) -> str:
    for prefix in _NOBILIARY_PARTICLES:
        if norm_surname.startswith(prefix) and len(norm_surname) > len(prefix):
            return norm_surname[len(prefix) :].strip()
    return norm_surname


def _surname_match_keys(norm_surname: str) -> set[str]:
    cleaned = re.sub(r"['\u2019`]+", "'", norm_surname).strip()
    if not cleaned:
        return set()
    keys = {cleaned, cleaned.replace("-", " "), cleaned.replace("'", "")}
    bare = _strip_nobiliary_prefix(cleaned)
    if bare and bare != cleaned:
        keys.update({bare, bare.replace("-", " "), bare.replace("'", "")})
    return {k for k in keys if k}


def _extract_pubmed_surname(author: str) -> str:
    """Extract normalized surname from a PubMed/IEDB author string (e.g. ``'Chikata T'``)."""
    text = str(author or "").strip()
    if not text:
        return ""
    if "," in text:
        return _normalize_citation_text(text.split(",", 1)[0])
    parts = [p for p in re.split(r"\s+", text) if p]
    if len(parts) == 1:
        return _normalize_citation_text(parts[0])
    while len(parts) > 1 and parts[-1].rstrip(".").lower() in {"jr", "sr", "ii", "iii", "iv"}:
        parts.pop()
    if len(parts) > 1:
        tail = parts[-1].replace(".", "").replace("-", "")
        if tail and len(tail) <= 4 and tail.isalpha() and tail.isupper():
            parts.pop()
    return _normalize_citation_text(" ".join(parts))


def extract_study_label_lead_surnames(
    study_label: str,
    *,
    study_label_kind: str = "",
    consortium_names: Collection[str] | None = None,
) -> list[str]:
    """Extract author lead surname(s) from a registry ``study_label`` (#1255).

    Returns an empty list for non-author labels (consortia, databases/resources,
    journal names, PRIDE/MassIVE accessions, cell lines, or descriptive cohorts).
    """
    kind_norm = str(study_label_kind or "").strip().lower()
    if kind_norm in _NON_AUTHOR_STUDY_LABEL_KINDS:
        return []
    label = str(study_label or "").strip()
    if not label:
        return []

    prefix = re.split(r"\s*[\u2014\u2013]\s*|\s+-\s+", label, maxsplit=1)[0].strip()
    prefix = re.sub(r"\([^)]*\)", " ", prefix).strip()
    year_match = _YEAR_TOKEN_RE.search(prefix)
    if year_match is None:
        return []
    author_slot = prefix[: year_match.start()].strip(" ,;:/-")
    author_slot = re.sub(r"\bet\s+al\.?$", "", author_slot, flags=re.IGNORECASE).strip(" ,;:/-")
    if not author_slot:
        return []

    allowed_non_authors = {
        _normalize_citation_text(x) for x in DEFAULT_STUDY_LABEL_CONSORTIUM_NAMES
    }
    if consortium_names:
        allowed_non_authors.update(_normalize_citation_text(x) for x in consortium_names if x)

    slot_norm = _normalize_citation_text(author_slot)
    if (
        not slot_norm
        or slot_norm in allowed_non_authors
        or _ACCESSION_TOKEN_RE.fullmatch(slot_norm) is not None
        or any(ch.isdigit() for ch in slot_norm)
    ):
        return []

    raw_parts = re.split(r"\s*(?:/|&|,|\band\b)\s*", author_slot, flags=re.IGNORECASE)
    surnames: list[str] = []
    for part in raw_parts:
        cleaned = part.strip(" .;:/-")
        cleaned = re.sub(r"\bet\s+al\.?$", "", cleaned, flags=re.IGNORECASE).strip(" .;:/-")
        if not cleaned:
            continue
        part_norm = _normalize_citation_text(cleaned)
        if (
            not part_norm
            or part_norm in allowed_non_authors
            or _ACCESSION_TOKEN_RE.fullmatch(part_norm) is not None
            or any(ch.isdigit() for ch in part_norm)
        ):
            continue
        if cleaned not in surnames:
            surnames.append(cleaned)
    return surnames


def _default_study_registries() -> dict[str, dict[str, dict[str, Any]]]:
    from .processing_assays import load_processing_assays_registry
    from .quantitative_ms import load_quantitative_ms_registry

    return {
        "processing_assays": load_processing_assays_registry(),
        "quantitative_ms": load_quantitative_ms_registry(),
    }


def find_registry_studies_by_label(
    query: str,
    *,
    registries: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Search processing-assay and quantitative-MS registries by label, alias, ID, or PMID (#1255)."""
    cols = [
        "registry",
        "dataset_id",
        "pmid",
        "study_label",
        "study_label_aliases",
        "matched_field",
        "matched_value",
    ]
    needle = _normalize_citation_text(query)
    if not needle:
        return pd.DataFrame(columns=cols)
    reg_map = registries if registries is not None else _default_study_registries()
    rows: list[dict[str, Any]] = []
    for reg_name, entries in reg_map.items():
        for ds_id, entry in entries.items():
            label = str(entry.get("study_label") or "").strip()
            aliases = [
                str(a).strip() for a in (entry.get("study_label_aliases") or ()) if str(a).strip()
            ]
            pmid_raw = entry.get("pmid")
            pmid_val: int | object = int(pmid_raw) if pmid_raw not in (None, "") else pd.NA
            matched_field = ""
            matched_value = ""
            if needle in _normalize_citation_text(label):
                matched_field = "study_label"
                matched_value = label
            else:
                for alias in aliases:
                    if needle in _normalize_citation_text(alias):
                        matched_field = "study_label_aliases"
                        matched_value = alias
                        break
            if not matched_field and needle in _normalize_citation_text(ds_id):
                matched_field = "dataset_id"
                matched_value = str(ds_id)
            if not matched_field and pmid_raw not in (None, "") and needle == str(int(pmid_raw)):
                matched_field = "pmid"
                matched_value = str(int(pmid_raw))
            if matched_field:
                rows.append(
                    {
                        "registry": str(reg_name),
                        "dataset_id": str(ds_id),
                        "pmid": pmid_val,
                        "study_label": label,
                        "study_label_aliases": ";".join(aliases),
                        "matched_field": matched_field,
                        "matched_value": matched_value,
                    }
                )
    return pd.DataFrame(rows, columns=cols)


def check_study_label_author_consistency(
    author_lists_by_pmid: Mapping[int, Sequence[str]],
    *,
    registries: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    consortium_names: Collection[str] | None = None,
    documented_aliases: Mapping[str | int, Collection[str]] | None = None,
    warn_non_first_author: bool = False,
) -> pd.DataFrame:
    """Verify registry ``study_label`` lead surnames against indexed PubMed authors (#1255).

    Distinguishes verified first-author matches, verified later co-author citations
    (such as ``Altenburg 2026`` on ``PMID 42064070`` where ``Aggio JB`` is first author
    and ``Altenburg AF`` is a co-author), non-author consortium/resource/journal labels,
    documented surname aliases, and absent lead surnames (``severity="error"``).
    """
    reg_map = registries if registries is not None else _default_study_registries()
    alias_lookup = documented_aliases or {}
    rows: list[dict[str, Any]] = []

    for reg_name, entries in reg_map.items():
        for ds_id, entry in entries.items():
            pmid_raw = entry.get("pmid")
            if pmid_raw in (None, ""):
                continue
            pmid = int(pmid_raw)
            label = str(entry.get("study_label") or "").strip()
            kind = str(entry.get("study_label_kind") or "").strip()
            lead_surnames = extract_study_label_lead_surnames(
                label,
                study_label_kind=kind,
                consortium_names=consortium_names,
            )
            authors = [
                str(a).strip() for a in (author_lists_by_pmid.get(pmid) or ()) if str(a).strip()
            ]
            first_author = authors[0] if authors else ""

            if not lead_surnames:
                rows.append(
                    {
                        "registry": str(reg_name),
                        "dataset_id": str(ds_id),
                        "pmid": pmid,
                        "study_label": label,
                        "lead_surnames": "",
                        "first_author": first_author,
                        "status": "consortium_or_non_author_label",
                        "reason": "Non-author consortium, resource, journal, or cohort study_label",
                        "severity": "info",
                    }
                )
                continue

            if not authors:
                rows.append(
                    {
                        "registry": str(reg_name),
                        "dataset_id": str(ds_id),
                        "pmid": pmid,
                        "study_label": label,
                        "lead_surnames": ";".join(lead_surnames),
                        "first_author": "",
                        "status": "missing_author_metadata",
                        "reason": f"No indexed author list supplied for PMID {pmid}",
                        "severity": "info",
                    }
                )
                continue

            author_keys_list = [_surname_match_keys(_extract_pubmed_surname(a)) for a in authors]
            first_keys = author_keys_list[0]
            all_author_keys: set[str] = set().union(*author_keys_list)
            lead_keys_list = [
                _surname_match_keys(_normalize_citation_text(s)) for s in lead_surnames
            ]

            doc_alias_keys: set[str] = set()
            for raw_alias in entry.get("author_surname_aliases") or ():
                doc_alias_keys.update(_surname_match_keys(_normalize_citation_text(raw_alias)))
            for lookup_key in (ds_id, pmid, str(pmid)):
                if lookup_key in alias_lookup:
                    for raw_alias in alias_lookup[lookup_key]:
                        doc_alias_keys.update(
                            _surname_match_keys(_normalize_citation_text(raw_alias))
                        )

            if lead_keys_list[0] & first_keys:
                status = "first_author_match"
                reason = f"Lead surname {lead_surnames[0]!r} matches indexed first author {first_author!r}"
                severity = "info"
            elif any(keys & all_author_keys for keys in lead_keys_list):
                matched_coauthor = next(
                    s for s, keys in zip(lead_surnames, lead_keys_list) if keys & all_author_keys
                )
                status = "coauthor_match"
                reason = (
                    f"Lead surname {matched_coauthor!r} is a verified non-first co-author on "
                    f"PMID {pmid} (first author: {first_author!r})"
                )
                severity = "warn" if warn_non_first_author else "info"
            elif any(keys & doc_alias_keys for keys in lead_keys_list):
                status = "documented_alias_match"
                reason = f"Lead surname(s) {lead_surnames} matched documented surname alias for PMID {pmid}"
                severity = "info"
            else:
                status = "author_not_in_pubmed_list"
                reason = (
                    f"Lead surname(s) {lead_surnames} absent from indexed author list for "
                    f"PMID {pmid} (first author: {first_author!r})"
                )
                severity = "error"

            rows.append(
                {
                    "registry": str(reg_name),
                    "dataset_id": str(ds_id),
                    "pmid": pmid,
                    "study_label": label,
                    "lead_surnames": ";".join(lead_surnames),
                    "first_author": first_author,
                    "status": status,
                    "reason": reason,
                    "severity": severity,
                }
            )

    return pd.DataFrame(rows, columns=_STUDY_LABEL_CONSISTENCY_COLUMNS)
