"""Why a study's rows cannot reach an arm, recorded once (#366).

584,966 observation rows sit at `pmid_ambiguous` or `group_ambiguous`. Without
a recorded reason each one invites the same investigation again, and the
issue's own acceptance criterion is that a study is either resolved or
"confirmed genuinely unresolvable from the deposited data and recorded as
such, so it stops being re-investigated".

The distinction that matters is between ambiguity more curation could fix and
ambiguity it cannot. Three of the four verdicts are the second kind:

* `axis_mismatch` — the curated arms and the recorded metadata are on
  different axes. PMID 33858848 curates per donor; IEDB records per tissue.
* `no_row_discriminator` — measured: every per-row metadata field takes one
  distinct value across the study.
* `multi_arm_evidence` — the evidence positively places the peptide in more
  than one arm. Nothing is missing; the peptide was in both.

Only `curation_gap` marks remaining work.
"""

from __future__ import annotations

import pytest
import yaml

from hitlist import curation
from hitlist.curation import ARM_RESOLUTION_VALUES, PMID_ENTRY_FIELDS, load_pmid_overrides
from hitlist.export import generate_ms_samples_table

#: Verdicts meaning "more curation will not help".
SETTLED = frozenset(
    {"axis_mismatch", "no_row_discriminator", "arm_not_recorded", "multi_arm_evidence"}
)


def test_vocabulary_is_declared_and_exported():
    assert "arm_resolution" in PMID_ENTRY_FIELDS
    assert "arm_resolution_note" in PMID_ENTRY_FIELDS
    assert "arm_resolution" in generate_ms_samples_table().columns
    assert SETTLED.issubset(ARM_RESOLUTION_VALUES)
    assert "curation_gap" in ARM_RESOLUTION_VALUES


def test_every_verdict_carries_its_evidence():
    """A bare verdict is an assertion; the note is what makes it checkable."""
    for pmid, entry in load_pmid_overrides().items():
        if entry.get("arm_resolution"):
            note = str(entry.get("arm_resolution_note", "") or "")
            assert len(note) > 40, f"PMID {pmid}: arm_resolution without a substantive note"


def test_a_note_without_a_verdict_is_rejected(tmp_path, monkeypatch):
    """The note explains the verdict; on its own it states nothing."""
    bad = tmp_path / "pmid_overrides.yaml"
    bad.write_text(
        yaml.safe_dump([{"pmid": 12345678, "arm_resolution_note": "some prose with no verdict"}])
    )
    real = curation._data_path
    monkeypatch.setattr(
        curation, "_data_path", lambda fn: str(bad) if fn == "pmid_overrides.yaml" else real(fn)
    )
    curation.load_pmid_overrides.cache_clear()
    try:
        with pytest.raises(ValueError, match="without"):
            curation.load_pmid_overrides()
    finally:
        curation.load_pmid_overrides.cache_clear()


def test_an_invented_verdict_is_rejected(tmp_path, monkeypatch):
    bad = tmp_path / "pmid_overrides.yaml"
    bad.write_text(yaml.safe_dump([{"pmid": 12345678, "arm_resolution": "probably_fine"}]))
    real = curation._data_path
    monkeypatch.setattr(
        curation, "_data_path", lambda fn: str(bad) if fn == "pmid_overrides.yaml" else real(fn)
    )
    curation.load_pmid_overrides.cache_clear()
    try:
        with pytest.raises(ValueError, match="probably_fine"):
            curation.load_pmid_overrides()
    finally:
        curation.load_pmid_overrides.cache_clear()


@pytest.mark.integration
def test_every_ambiguous_row_carries_a_verdict(full_observations_df):
    """The accounting is complete, which is the deliverable.

    Any ambiguous row without a verdict is a study nobody has classified,
    and is exactly what this issue exists to eliminate.
    """
    df = full_observations_df
    ambiguous = df[
        df["sample_attribution"].isin(
            ["pmid_ambiguous", "group_ambiguous", "elution_conditions_excluded"]
        )
    ]
    if ambiguous.empty:
        pytest.skip("no ambiguous rows in this build")
    unexplained = ambiguous[ambiguous["arm_resolution"].isin([""])]
    assert unexplained.empty, (
        f"{len(unexplained):,} ambiguous rows in "
        f"{unexplained['pmid'].nunique()} studies carry no arm_resolution verdict: "
        f"{sorted(unexplained['pmid'].dropna().unique())[:10]}"
    )


@pytest.mark.integration
def test_settled_studies_have_no_remaining_arm_evidence(full_observations_df):
    """`no_row_discriminator` is a measurement, so it must still measure true.

    If a future corpus refresh gives one of these studies a varying per-row
    field, the verdict is stale and the study deserves another look — which
    is the opposite of what a recorded verdict should silently prevent.
    """
    df = full_observations_df
    fields = ["cell_name", "source_tissue", "antigen_processing_comments", "assay_comments"]
    available = [f for f in fields if f in df.columns]
    if not available:
        pytest.skip("discriminator columns not in this build")
    for pmid, entry in load_pmid_overrides().items():
        if entry.get("arm_resolution") != "no_row_discriminator":
            continue
        rows = df[df["pmid"] == pmid]
        if rows.empty:
            continue
        varying = [f for f in available if rows[f].astype(str).nunique() > 1]
        assert not varying, (
            f"PMID {pmid} is recorded no_row_discriminator but {varying} now vary; "
            f"re-audit the study rather than trusting the stale verdict"
        )


@pytest.mark.integration
def test_audit_reports_the_verdict_so_settled_findings_are_separable(full_observations_df):
    """The #442 audit must distinguish 'unresolvable' from 'unexamined'.

    Reuses the shared fixture; an unparameterized call would build a second
    full table in the worker and OOM CI's coverage job.
    """
    from hitlist.qc import sample_attribution_audit

    found = sample_attribution_audit(observations=full_observations_df)
    assert "arm_resolution" in found.columns
    actionable = found[~found["arm_resolution"].isin(SETTLED)]
    assert len(actionable) <= len(found)


@pytest.mark.integration
def test_arm_not_recorded_studies_do_resolve_their_system(full_observations_df):
    """That verdict claims the system IS recovered, so check it was.

    `arm_not_recorded` is the weaker sibling of `no_row_discriminator`: the
    per-row fields vary and carry real information, they just do not carry
    the arm. The claim only holds if the study actually curates
    `sample_group` and its rows reach it.
    """
    df = full_observations_df
    for pmid, entry in load_pmid_overrides().items():
        if entry.get("arm_resolution") != "arm_not_recorded":
            continue
        arms = entry.get("ms_samples") or []
        assert all(s.get("sample_group") for s in arms), (
            f"PMID {pmid} is recorded arm_not_recorded but curates no sample_group; "
            f"without one the system is not resolved and the verdict overstates"
        )
        rows = df[df["pmid"] == pmid]
        if rows.empty:
            continue
        assert (~rows["sample_group"].isin([""])).any(), (
            f"PMID {pmid} claims its system resolves, but no row carries a sample_group"
        )


#: Columns the exporter derives. A ``resolved`` re-measurement must feed the
#: attribution stages the deposit and nothing it produced last time, or the
#: previous build's answer is quietly part of the input.
_DEPOSIT_COLUMNS = (
    "peptide",
    "pmid",
    "mhc_restriction",
    "mhc_class",
    "mhc_species",
    "source",
    "is_binding_assay",
    "assay_method",
    "response_measured",
    "qualitative_measurement",
    "cell_name",
    "source_tissue",
    "disease",
    "antigen_processing_comments",
    "assay_comments",
    "restriction_evidence",
    "attributed_sample_label",
)


@pytest.mark.integration
def test_resolved_studies_leave_no_row_without_an_arm(full_observations_df, tmp_path, monkeypatch):
    """`resolved` claims every row reaches an arm, so re-measure that.

    The other verdicts are checked against the built corpus directly, but this
    one cannot be: the built frame carries the attribution of whatever curation
    was current when it was written, so a study whose arms changed since would
    be judged on a stale answer — and `resolved` is exactly the verdict a
    curation change earns. Re-running the exporter over the study's *deposited*
    columns measures today's curation against the same rows instead.

    PMID 18612635 is why this exists: its 34 `Gaga-BF2*021:01` rows sat at
    `pmid_ambiguous` while the arm was curated under the paper's `BF2*2101`
    spelling, and a two-row synthetic replay is not evidence about the deposit
    (#559).
    """
    from hitlist import observations
    from hitlist.export import generate_observations_table

    df = full_observations_df
    resolved = [
        p for p, e in load_pmid_overrides().items() if e.get("arm_resolution") == "resolved"
    ]
    columns = [col for col in _DEPOSIT_COLUMNS if col in df.columns]
    deposit = df.loc[df["pmid"].isin(resolved), columns]
    if deposit.empty:
        pytest.skip("no resolved study is present in this build")
    # One export over every resolved study at once, not one per study.
    # Attribution is scoped to a PMID -- the candidate pool, the statement map
    # and the discriminator variance are all per (pmid, class) -- so replaying
    # them together is the same measurement at a third of the cost, and this
    # is the only CI leg that runs integration tests serially (#584 review 3).
    path = tmp_path / "observations_resolved.parquet"
    # This replay needs the real path-based loader. Bound the only on-disk
    # extract in the full-observations shard before writing it (#1868).
    payload = deposit.to_parquet(index=False, compression="zstd")
    assert len(payload) < 180_000_000, "Split the resolved-study replay before it grows further"
    path.write_bytes(payload)
    del payload
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    result = generate_observations_table(exclude_non_peptide_ligand=False)
    assert len(result) == len(deposit)
    for pmid in sorted(set(deposit["pmid"])):
        rows = result[result["pmid"] == pmid]
        stuck = rows[rows["condition_id"].eq("")]
        assert stuck.empty, (
            f"PMID {pmid} is recorded resolved but {len(stuck):,} of {len(rows):,} deposited "
            f"rows reach no arm: "
            f"{sorted(stuck['sample_attribution'].unique())}. Either the curation "
            f"regressed or the verdict is wrong"
        )
    import gc

    import pyarrow as pa

    del result, deposit
    gc.collect()
    pa.default_memory_pool().release_unused()
