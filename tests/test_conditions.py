"""The flat experimental-condition columns (#450).

Three layers, and the corpus ones are the point.  A validator that rejects a
bad cell proves the shape is enforceable; it does not prove the 761 curated
records are annotated, that the columns survive the observation join, or that
an unresolved row refuses to name an arm.  The audits below assert those
directly against the packaged curation.
"""

from __future__ import annotations

import csv
import pathlib
import re
from itertools import combinations

import pandas as pd
import pytest
import yaml

from hitlist import curation
from hitlist.bundle_tables import build_samples_table
from hitlist.conditions import (
    ARM_SPECIFIC_CONDITION_COLUMNS,
    CLOSED_CONDITION_VOCABULARIES,
    CONDITION_COLUMNS,
    CONDITION_MHC_CONTEXT_VALUES,
    CONDITION_STATUS_VALUES,
    ENGINEERED_MHC_CONTEXT_VALUES,
    ENGINEERING_CONDITION_COLUMNS,
    INTERVENTION_CONDITION_COLUMNS,
    MATERIAL_IDENTITY_COLUMNS,
    MULTI_VALUE_CONDITION_COLUMNS,
    NONE_PERMITTED_CONDITION_COLUMNS,
    asserts_condition,
    audit_publication_dois,
    audit_publication_links,
    canonical_condition_token,
    engineered_material_mask,
    extract_publication_dois,
    is_engineered_material,
    load_condition_vocabulary,
    parse_reference_publication_dois,
    parse_reference_publication_links,
    split_condition_tokens,
)
from hitlist.curation import MS_SAMPLE_FIELDS, load_pmid_overrides
from hitlist.export import (
    _empty_ms_samples_columns,
    generate_ms_samples_table,
    generate_sample_expression_table,
)
from hitlist.lineage import load_lineage
from hitlist.perturbation_schema import extract_structured_perturbation_contrasts
from hitlist.species_contexts import load_species_contexts


def _load_with(tmp_path, monkeypatch, entries):
    """Load a synthetic overrides file through the real loader."""
    path = tmp_path / "pmid_overrides.yaml"
    path.write_text(yaml.safe_dump(entries))
    real = curation._data_path
    monkeypatch.setattr(
        curation,
        "_data_path",
        lambda fn: str(path) if fn == "pmid_overrides.yaml" else real(fn),
    )
    curation.load_pmid_overrides.cache_clear()
    return curation.load_pmid_overrides


def _arm(**kwargs):
    arm = {
        "sample_label": "arm",
        "condition": "unperturbed",
        "condition_id": "arm",
        "condition_status": "annotated",
        "condition_evidence": "curated_text",
    }
    arm.update(kwargs)
    return arm


# ── contract ────────────────────────────────────────────────────────────────


def test_registry_is_the_only_declaration():
    """One ordered registry, spliced everywhere — not four hand-kept copies."""
    exported = list(generate_ms_samples_table().columns)
    for column in CONDITION_COLUMNS:
        assert column in MS_SAMPLE_FIELDS, f"{column} is not accepted by the loader"
        assert column in exported, f"{column} reaches no exported column"
    assert _empty_ms_samples_columns() == exported, (
        "the empty-frame schema is hand-mirrored from the row dict; a zero-match "
        "filter must return the same columns as a matching one"
    )


def test_declared_fields_describe_what_reads_them():
    for column in CONDITION_COLUMNS:
        assert MS_SAMPLE_FIELDS[column].strip(), f"{column} has no description"


def test_expression_anchor_export_carries_the_block():
    """The anchors variant is one CLI flag from the plain samples export.

    That tuple has already drifted twice, and each time a flag changed which
    curation a user got back.
    """
    anchors = set(generate_sample_expression_table().columns)
    assert set(CONDITION_COLUMNS) <= anchors


def test_vocabulary_is_yaml_not_python():
    """Gene, drug and organism names are curation data (AGENTS.md)."""
    vocab = load_condition_vocabulary()
    assert vocab, "condition_vocabulary.yaml resolved to nothing"
    assert canonical_condition_token("condition_cytokines", "IFN-gamma") == "IFNG"
    assert canonical_condition_token("condition_knockout_genes", "ERAAP") == "ERAP1"
    # An unknown reported entity survives rather than being dropped for
    # missing a list — that is the whole reason these columns are open.
    assert canonical_condition_token("condition_drugs", "novelcompound") == "novelcompound"


def test_ifn_stays_coarse_when_the_source_was_coarse():
    """`IFN treatment` names a class, not a member.

    Aliasing it to IFNG would manufacture a fact the source did not state,
    which is the failure mode the whole evidence/status split exists for.
    """
    assert canonical_condition_token("condition_cytokines", "IFN") == "IFN"


# ── validation ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "arm,expected",
    [
        (_arm(condition_status="fully_annotated"), "condition_status"),
        (_arm(condition_id="Arm One"), "malformed"),
        (_arm(condition_cytokines="TNF;IFNG"), "sorted and unique"),
        (_arm(condition_cytokines="IFNG;IFNG"), "sorted and unique"),
        (_arm(condition_cytokines="IFNG;"), "empty token"),
        (_arm(condition_cytokines="IFN-gamma"), "alias"),
        # condition_culture is the one open-vocabulary *single-valued* column,
        # so its aliases were declared and unenforceable until the check moved
        # out of the multi-value branch.
        (_arm(condition_culture="RPMI"), "alias"),
        (_arm(condition_culture="standard culture"), "alias"),
        (_arm(condition_knockout_genes="ERAP1 KO"), "not a gene designation"),
        (_arm(condition_material="cryopreserved"), "condition_material"),
        (_arm(condition_culture="none"), "does not support"),
        (_arm(condition_drugs="none;DMSO"), "mixes 'none'"),
        (_arm(condition_evidence="primary_source"), "no condition_reference"),
        (_arm(condition_reference="doi:10/x Methods"), "condition_reference but"),
        (_arm(condition_status="unreported", condition_evidence="curated_text"), "unreported"),
        (_arm(condition_control_for="ghost"), "not a condition_id in this study"),
        (
            _arm(condition_combination="simultaneous"),
            "names no intervention",
        ),
        (_arm(condition_control_for="arm"), "its own condition_id"),
    ],
)
def test_malformed_condition_curation_is_rejected(tmp_path, monkeypatch, arm, expected):
    load = _load_with(tmp_path, monkeypatch, [{"pmid": 42, "ms_samples": [arm]}])
    try:
        with pytest.raises(ValueError, match=expected):
            load()
    finally:
        curation.load_pmid_overrides.cache_clear()


def test_status_without_evidence_is_rejected(tmp_path, monkeypatch):
    """Normalizing curated wording and reading the paper are different claims."""
    arm = _arm()
    del arm["condition_evidence"]
    load = _load_with(tmp_path, monkeypatch, [{"pmid": 42, "ms_samples": [arm]}])
    try:
        with pytest.raises(ValueError, match="without condition_evidence"):
            load()
    finally:
        curation.load_pmid_overrides.cache_clear()


def test_duplicate_condition_id_within_a_study_is_rejected(tmp_path, monkeypatch):
    """`(pmid, condition_id)` is the identity; two arms sharing one are one arm."""
    load = _load_with(
        tmp_path,
        monkeypatch,
        [
            {
                "pmid": 42,
                "ms_samples": [
                    _arm(sample_label="a", condition_id="dup"),
                    _arm(sample_label="b", condition_id="dup"),
                ],
            }
        ],
    )
    try:
        with pytest.raises(ValueError, match="is used by ms_samples"):
            load()
    finally:
        curation.load_pmid_overrides.cache_clear()


def test_copied_assay_condition_rejected_across_pmids(tmp_path, monkeypatch):
    arm = _arm(condition_evidence="primary_source", condition_reference="PMC123; IEDB assay/876")
    entries = [{"pmid": pmid, "ms_samples": [arm.copy()]} for pmid in (42, 43)]
    load = _load_with(tmp_path, monkeypatch, entries)
    with pytest.raises(ValueError, match=r"42.*43.*arm.*assay/876"):
        load()
    with pytest.raises(ValueError, match=r"42.*43.*arm.*assay/876"):
        extract_structured_perturbation_contrasts(pmids=[43])


def test_study_local_condition_names_can_repeat(tmp_path, monkeypatch):
    def study(pmid, reference, **fields):
        arm = _arm(condition_evidence="primary_source", condition_reference=reference, **fields)
        return {"pmid": pmid, "ms_samples": [arm]}

    entries = [
        study(42, "PMC123; IEDB assay/876"),
        study(43, "PMC123; IEDB assay/877"),
        study(44, "PMC123; IEDB assay/876", condition_material="cultured"),
        study(45, "Methods"),
        study(46, "Methods"),
    ]
    load = _load_with(tmp_path, monkeypatch, entries)
    try:
        assert len(load()) == len(entries)
        assert len(extract_structured_perturbation_contrasts()) == len(entries)
    finally:
        load.cache_clear()


def test_condition_curation_is_all_or_none_within_a_study(tmp_path, monkeypatch):
    """Half-curated exports blanks indistinguishable from "nobody could tell"."""
    load = _load_with(
        tmp_path,
        monkeypatch,
        [
            {
                "pmid": 42,
                "ms_samples": [
                    _arm(sample_label="a", condition_id="a"),
                    {"sample_label": "b", "condition": "unperturbed"},
                ],
            }
        ],
    )
    try:
        with pytest.raises(ValueError, match="all or none"):
            load()
    finally:
        curation.load_pmid_overrides.cache_clear()


def test_a_study_may_opt_out_entirely(tmp_path, monkeypatch):
    load = _load_with(
        tmp_path,
        monkeypatch,
        [{"pmid": 42, "ms_samples": [{"sample_label": "a", "condition": "unperturbed"}]}],
    )
    try:
        assert 42 in load()
    finally:
        curation.load_pmid_overrides.cache_clear()


# ── material identity, the audit's grouping vocabulary (#586) ──────────────
#
# The rule itself lives in hitlist.qc.engineering_drift_audit and is tested in
# tests/test_qc.py: it is an audit, not a load-time validator, so that a false
# positive fails CI for whoever makes the edit rather than making the installed
# package unimportable for every consumer (#587 review).


def test_duplicate_yaml_keys_are_rejected(tmp_path, monkeypatch):
    """PyYAML keeps the last and discards the first, silently."""
    path = tmp_path / "pmid_overrides.yaml"
    path.write_text(
        "- pmid: 42\n"
        "  ms_samples:\n"
        '    - sample_label: "a"\n'
        '      mhc: "HLA-A*02:01"\n'
        '      mhc: "HLA-B*07:02"\n'
    )
    real = curation._data_path
    monkeypatch.setattr(
        curation,
        "_data_path",
        lambda fn: str(path) if fn == "pmid_overrides.yaml" else real(fn),
    )
    curation.load_pmid_overrides.cache_clear()
    try:
        with pytest.raises(Exception, match="duplicate key"):
            curation.load_pmid_overrides()
    finally:
        curation.load_pmid_overrides.cache_clear()


# ── the corpus ──────────────────────────────────────────────────────────────


def test_every_curated_arm_carries_an_annotated_context():
    """Every curated record carries a persistent id and an explicit status."""
    records = [
        (pmid, sample)
        for pmid, entry in load_pmid_overrides().items()
        for sample in (entry.get("ms_samples") or [])
    ]
    assert records, "the curation audit must examine a nonempty corpus"
    missing = [
        (pmid, s.get("sample_label"))
        for pmid, s in records
        if not s.get("condition_id") or not s.get("condition_status")
    ]
    assert missing == [], f"arms with no condition context: {missing[:5]}"


def test_condition_ids_are_unique_within_each_study():
    for pmid, entry in load_pmid_overrides().items():
        ids = [s.get("condition_id") for s in (entry.get("ms_samples") or [])]
        assert len(ids) == len(set(ids)), f"PMID {pmid} reuses a condition_id"


def test_neumann_arms_belong_only_to_the_lung_tumor_study():
    expected = {
        (23817722, "neumann_2013_nsclc_class_i", "I"),
        (23817722, "neumann_2013_nsclc_class_ii", "II"),
        (23817722, "neumann_2013_nsclc_non_classical", "non-classical"),
    }
    arms = [
        (pmid, sample)
        for pmid, study in load_pmid_overrides().items()
        for sample in study.get("ms_samples", [])
        if sample["condition_id"].startswith("neumann_") or pmid == 23817722
    ]
    assert {(p, s["condition_id"], s["mhc_class"]) for p, s in arms} == expected
    (hla_e,) = [s for _, s in arms if s["mhc"] == "HLA-E"]
    assert "PMC11028602" in hla_e["condition_reference"]
    assert "IEDB assay/28531545" in hla_e["condition_reference"]

    contrasts = extract_structured_perturbation_contrasts()
    actual = contrasts[contrasts.arm_id.str.startswith("neumann_") | contrasts.pmid.eq(23817722)]
    assert set(actual[["pmid", "arm_id", "mhc_class"]].itertuples(index=False)) == expected


def test_every_multi_value_cell_is_canonical():
    """Sorted, unique and alias-free — otherwise equality is not comparable."""
    for pmid, entry in load_pmid_overrides().items():
        for sample in entry.get("ms_samples") or []:
            for column in MULTI_VALUE_CONDITION_COLUMNS:
                tokens = split_condition_tokens(str(sample.get(column) or ""))
                if not tokens or tokens == ["none"]:
                    continue
                assert tokens == sorted(set(tokens)), f"PMID {pmid} {column}={tokens}"
                for token in tokens:
                    assert canonical_condition_token(column, token) == token, (
                        f"PMID {pmid} {column} token {token!r} is an alias"
                    )


def test_every_closed_vocabulary_value_is_declared():
    for pmid, entry in load_pmid_overrides().items():
        for sample in entry.get("ms_samples") or []:
            for column, allowed in CLOSED_CONDITION_VOCABULARIES.items():
                for token in split_condition_tokens(str(sample.get(column) or "")):
                    assert token in allowed, f"PMID {pmid} {column}={token!r}"


def test_none_appears_only_where_absence_is_a_claim():
    for pmid, entry in load_pmid_overrides().items():
        for sample in entry.get("ms_samples") or []:
            for column in CONDITION_COLUMNS:
                if str(sample.get(column) or "") == "none":
                    assert column in NONE_PERMITTED_CONDITION_COLUMNS, (
                        f"PMID {pmid} {column} claims 'none' for a context field"
                    )


def test_unreported_arms_never_claim_a_condition():
    """The four arms that record why they were never run state no experiment.

    An unreported condition must not become untreated: that is the one
    direction that turns a silence into a control arm.
    """
    df = generate_ms_samples_table()
    unreported = df[df["condition_status"] == "unreported"]
    assert len(unreported) == 4, f"expected 4 unreported arms, found {len(unreported)}"
    for column in CONDITION_COLUMNS:
        if column in ("condition_id", "condition_status"):
            continue
        assert (unreported[column].astype(str) == "").all(), f"an unreported arm asserts {column}"
    assert (unreported["profiled"].astype(str) == "false").all()


def test_mixed_arms_assert_no_agent():
    """ "various combinations" establishes no agent for every contributing arm."""
    df = generate_ms_samples_table()
    mixed = df[df["condition_status"] == "mixed"]
    assert not mixed.empty
    # Every intervention column, not a hand-picked subset: `mixed` means the
    # alternatives are unseparated, and a union in any of them reads as a
    # combination nobody performed. `condition_genetic_variants` was missing
    # here and was carrying `ERAP1 unspecified;ERAP2 unspecified`.
    for column in sorted(INTERVENTION_CONDITION_COLUMNS):
        assert (mixed[column].astype(str) == "").all(), (
            f"a mixed arm claims {column} for alternatives the source does not separate"
        )
    # ...nor a control, nor a claim that several interventions happened.
    assert mixed["condition_control"].isin([""]).all()
    assert mixed["condition_combination"].isin([""]).all()


def test_status_vocabulary_is_pinned():
    df = generate_ms_samples_table()
    assert set(df["condition_status"].unique()) <= set(CONDITION_STATUS_VALUES)


# ── what the columns are for ────────────────────────────────────────────────


def _arm_row(df, pmid, condition_id):
    rows = df[(df["pmid"] == pmid) & (df["condition_id"] == condition_id)]
    assert len(rows) == 1, f"PMID {pmid} {condition_id!r} matched {len(rows)} rows"
    return rows.iloc[0]


def test_two_cytokines_survive_in_one_row():
    """Both factors, in one cell, without inferring either one's effect."""
    row = _arm_row(generate_ms_samples_table(), 30833945, "a549_lung_cancer_tnfa_ifng")
    assert split_condition_tokens(row["condition_cytokines"]) == ["IFNG", "TNF"]
    assert row["condition_combination"] == "simultaneous"


def test_knockout_and_infection_are_separate_axes():
    """`condition_category` collapses this pair to TAP_perturbation.

    The infection reaches no legacy column at all, which is the loss the
    block exists to stop.
    """
    df = generate_ms_samples_table()
    row = df[
        (df["pmid"] == 39438697)
        & (df["condition_knockout_genes"] == "TAP1")
        & (df["condition_infection"] != "")
    ]
    assert len(row) == 1
    row = row.iloc[0]
    assert row["condition_infection"] == "Mycobacterium tuberculosis"
    assert row["condition_combination"] == "simultaneous"
    assert row["condition_category"] == "TAP_perturbation"  # legacy value unchanged


def test_a_knockdown_does_not_become_a_knockout():
    df = generate_ms_samples_table()
    knockdowns = df[df["condition_knockdown_genes"] != ""]
    assert not knockdowns.empty
    for _, row in knockdowns.iterrows():
        assert "ERAP1" not in split_condition_tokens(row["condition_knockout_genes"]) or (
            "ERAP1" not in split_condition_tokens(row["condition_knockdown_genes"])
        ), "the same gene is both knocked down and knocked out on one arm"
    shrna = df[df["condition"] == "ERAP1 shRNA knockdown"]
    assert (shrna["condition_knockdown_genes"] == "ERAP1").all()
    assert (shrna["condition_knockout_genes"] == "").all()


def test_intrinsic_background_stays_distinct_from_an_intervention():
    """A Hap10 ERAP1 background is not an ERAP1 knockout."""
    df = generate_ms_samples_table()
    hap10 = df[df["condition_background"] == "ERAP1_hap10"]
    assert not hap10.empty
    assert (hap10["condition_knockout_genes"] == "").all()
    assert (hap10["condition_control"] == "untreated").all()


def test_a_vehicle_keeps_both_the_vehicle_and_the_control_role():
    row = _arm_row(generate_ms_samples_table(), 34497125, "skmel5_melanoma_dmso_control")
    assert row["condition_control"] == "vehicle"
    assert row["condition_vehicle"] == "DMSO"
    assert row["condition_drugs"] == "none"


def test_explicit_absence_is_not_silence():
    """The arms curated as "no HLA-DM co-transfection" against the 42 with it.

    All 46 are one `condition_category`, because `simplify_condition` blanks
    everything after `unperturbed — `.  The block separates them.
    """
    df = generate_ms_samples_table()
    with_dm = df[df["condition"] == "unperturbed — HLA-DM co-transfected"]
    without_dm = df[df["condition"] == "unperturbed — mono-allelic; no HLA-DM co-transfection"]
    assert len(with_dm) == 42 and len(without_dm) == 4
    assert (with_dm["condition_transfection"] == "HLA-DM").all()
    assert (without_dm["condition_transfection"] == "none").all()
    # The legacy column cannot tell the two apart, which is the point: both
    # sides of a real experimental contrast read as one unperturbed bucket.
    assert set(with_dm["condition_category"]) == {"unperturbed"}
    assert set(without_dm["condition_category"]) == {"unperturbed"}


def test_condition_id_survives_a_display_label_change(monkeypatch):
    """Ids are curated and frozen, never re-derived from a mutable label.

    A label is free to change — several already have.  If the id moved with
    it, an observation attributed to `(pmid, condition_id)` would silently
    point at a different arm after a rename.
    """
    from hitlist import export

    overrides = {
        7: {
            "study_label": "renamed",
            "ms_samples": [
                {
                    "sample_label": "a completely different display name",
                    "condition": "ERAP2 CRISPR KO",
                    "condition_id": "erap2_ko",
                    "condition_status": "annotated",
                    "condition_evidence": "curated_text",
                    "condition_knockout_genes": "ERAP2",
                    "mhc_class": "I",
                }
            ],
        }
    }
    monkeypatch.setattr("hitlist.export.load_pmid_overrides", lambda: overrides)
    row = export.generate_ms_samples_table().iloc[0]
    assert row["condition_id"] == "erap2_ko"
    assert row["condition_knockout_genes"] == "ERAP2"


# ── the join ────────────────────────────────────────────────────────────────


def test_only_a_resolved_row_names_an_arm(full_observations_df):
    """`condition_id` names one arm, so an ambiguous row must not carry one.

    This is the invariant that keeps the block honest across 4.4M rows: a
    consumer filtering `(pmid, condition_id) == (40113210, "hap1_erap1_ko")`
    gets peptides the join actually placed in that arm, not peptides from a
    study that merely has one.

    The pair, not the bare id: ids are unique *within* a study and 37 of them
    recur across studies (`jy_ebv_lcl` is curated in four), so filtering on
    the id alone pools unrelated studies' arms.
    """
    df = full_observations_df
    # `.isin` on the Categorical, never `.astype(str)`: materializing one of
    # these columns as Python strings costs hundreds of MB on 4.4M rows, which
    # is the overhead the categorical dtype exists to avoid (#263) and enough
    # to OOM the 2-worker integration runner.
    has_id = ~df["condition_id"].isin([""])
    ambiguous = df["sample_attribution"].isin(
        ["pmid_ambiguous", "group_ambiguous", "elution_conditions_excluded"]
    )
    assert not (has_id & ambiguous).any(), "an ambiguous row asserts a condition_id"
    resolved = df["sample_attribution"].isin(
        [
            "discriminated",
            "single_sample_pmid",
            "curated_sample_label",
            "elution_conditions",
            "serotype_expansion",
        ]
    )
    # Scoped to studies that curate the block, because opting out is legal:
    # `validate_study_conditions` returns early for a study with no condition
    # keys at all (all-or-none, #359's rule). Asserting over every study would
    # make a sanctioned opt-out a guaranteed failure.
    curated = {
        pmid
        for pmid, entry in load_pmid_overrides().items()
        if any(s.get("condition_id") for s in (entry.get("ms_samples") or []))
    }
    in_curated = df["pmid"].isin(curated)
    assert not (resolved & in_curated & ~has_id).any(), (
        "a row attributed to one arm of a condition-curated study carries no condition_id"
    )


def test_an_arms_own_record_does_not_outlive_the_arm(full_observations_df):
    """An unattributed row must not claim its condition was annotated.

    `condition_status` / `condition_evidence` / `condition_reference` describe
    *one arm's* record, and candidate arms agree on them routinely — all 12
    Shapiro HAP1 arms are `annotated` from the same `primary_source`. So the
    consensus rule keeps them while blanking the agent columns the arms
    disagree on, and the row exports "fully annotated from the paper, no
    knockout": a disagreement laundered into an established absence.

    Facts about the *material* are a different case and do survive — if every
    candidate was cultured in RPMI-1640 then so was this peptide's arm.
    """
    df = full_observations_df
    ambiguous = df[
        df["sample_attribution"].isin(
            ["pmid_ambiguous", "group_ambiguous", "elution_conditions_excluded"]
        )
    ]
    assert not ambiguous.empty
    for column in sorted(ARM_SPECIFIC_CONDITION_COLUMNS):
        offenders = ambiguous[~ambiguous[column].isin([""])]
        assert offenders.empty, (
            f"{len(offenders):,} unattributed rows assert {column}={offenders[column].iloc[0]!r}"
        )


def test_condition_columns_are_categorical_on_observations(full_observations_df):
    """23 object columns on 4.4M rows is hundreds of MB of str overhead (#263).

    Every value comes from one of 761 arms, so the category sets are tiny.
    """
    import pandas as pd

    for column in CONDITION_COLUMNS:
        dtype = full_observations_df[column].dtype
        assert isinstance(dtype, pd.CategoricalDtype), (
            f"{column} arrived as {dtype}, not a Categorical"
        )


def test_a_study_panel_does_not_reach_its_own_control_arm(full_observations_df):
    """The #353 failure, asked of the new columns.

    The Shapiro panel knocks out 11 genes. Its wild-type arm must carry none
    of them — a model that featurizes the study union as if it were per-sample
    inverts its own control.
    """
    df = full_observations_df
    hap1 = df[df["pmid"] == 40113210]
    if hap1.empty:
        pytest.skip("Shapiro HAP1 panel not present in this build")
    wildtype = hap1[hap1["condition_id"].isin(["hap1_wildtype"])]
    if wildtype.empty:
        pytest.skip("no rows reached the wildtype arm in this build")
    # `none` (the primary-source claim that this arm has no knockout) and ""
    # both satisfy the invariant; a panel gene does not.
    assert set(wildtype["condition_knockout_genes"].unique()) <= {"", "none"}
    erap1 = hap1[hap1["condition_id"].isin(["hap1_erap1_ko"])]
    if not erap1.empty:
        assert erap1["condition_knockout_genes"].eq("ERAP1").all()


def test_binding_rows_get_blanks_not_an_untreated_arm():
    """Predicted binders have no MS sample and so no experimental condition.

    Any non-blank default would assert an untreated arm for every binding row
    in the training table — the direction that cancels the perturbed-vs-control
    contrast.
    """
    from hitlist.export import _TRAINING_DEFAULTS

    for column in CONDITION_COLUMNS:
        assert column in _TRAINING_DEFAULTS, f"{column} has no training default"
        assert _TRAINING_DEFAULTS[column] == "", (
            f"{column} defaults to {_TRAINING_DEFAULTS[column]!r} on binding rows"
        )


# ── keeping categoricals categorical ────────────────────────────────────────


def test_declared_categorical_columns_arrive_as_categoricals(full_observations_df):
    """Every column the exporter declares low-cardinality must actually be one.

    `_CATEGORICAL_EXPORT_METADATA_COLS` is the memory contract for a 4.4M-row
    frame. A column that silently stops being converted — renamed, dropped
    from the join, arriving as a dtype the loop skips — costs hundreds of MB
    with nothing to say so.
    """
    import pandas as pd

    from hitlist.export import _CATEGORICAL_EXPORT_METADATA_COLS

    df = full_observations_df
    renamed = {"mhc": "sample_mhc", "note": "sample_note"}
    missing = []
    for column in _CATEGORICAL_EXPORT_METADATA_COLS:
        name = renamed.get(column, column)
        if name not in df.columns:
            continue
        if not isinstance(df[name].dtype, pd.CategoricalDtype):
            missing.append(f"{name} ({df[name].dtype})")
    assert missing == [], f"declared categorical but exported otherwise: {missing}"


def test_no_source_calls_astype_str_on_a_categorical_column():
    """`.astype(str)` on a Categorical rebuilds the object array it replaced.

    On the observations frame that is hundreds of MB per call, and it is what
    OOM-killed the 2-worker integration job in CI: three such calls in one
    test. The categorical-safe idioms mean the same thing and allocate
    nothing — `.eq(v)`, `.isin([...])`, `.unique()`, `.str.*` all work
    directly on a Categorical.

    Scanned rather than reviewed, because the wrong form is easy to write and
    invisible until the frame is large.
    """
    import ast

    from hitlist.export import _CATEGORICAL_EXPORT_METADATA_COLS

    declared = set(_CATEGORICAL_EXPORT_METADATA_COLS) | {"sample_mhc", "sample_note"}
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = []
    for path in sorted([*(root / "hitlist").rglob("*.py"), *(root / "tests").rglob("*.py")]):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "astype"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "str"
            ):
                continue
            target = node.func.value
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value in declared
            ):
                offenders.append(
                    f"{path.relative_to(root)}:{node.lineno} [{target.slice.value!r}].astype(str)"
                )
    assert offenders == [], (
        "these convert a declared-categorical column back to Python strings:\n  "
        + "\n  ".join(offenders)
        + "\nUse .eq(value), .isin([...]), .unique() or .str.* instead."
    )


# ── Engineered material (#576) ───────────────────────────────────────────────


@pytest.mark.parametrize("value", [None, float("nan"), pd.NA, "", "  ", "none"])
def test_missing_blank_and_none_assert_nothing(value):
    """Missing is not-established, never an intervention — NaN and pd.NA included."""
    assert not asserts_condition(value)
    assert not is_engineered_material({"condition_knockout_genes": value})


def test_unspecified_still_asserts_an_intervention():
    assert asserts_condition("unspecified")
    assert is_engineered_material({"condition_transfection": "unspecified"})


@pytest.mark.parametrize(
    ("context", "engineered"),
    [
        ("monoallelic", True),
        ("mhc_transfectant;monoallelic", True),
        ("mhc_transgenic", True),
        ("mhc_coexpression", True),
        ("monoallelic;soluble_mhc", True),
        ("soluble_mhc", False),
        ("refolded_mhc", False),
    ],
)
def test_introduced_mhc_is_engineered_material(context, engineered):
    """A transfected or mono-allelic host is not the line it was made from."""
    assert is_engineered_material({"condition_mhc_context": context}) is engineered


@pytest.mark.parametrize(
    ("pmid", "n_arms"),
    [(26768311, 10), (23543059, 1), (26783342, 5)],
)
def test_source_backed_soluble_hla_capture_context(pmid, n_arms):
    """Supernatant-purified sHLA carries both material and capture context (#588)."""
    samples = load_pmid_overrides()[pmid]["ms_samples"]
    assert len(samples) == n_arms
    for sample in samples:
        assert sample["condition_mhc_context"] == "monoallelic;soluble_mhc"
        assert is_engineered_material(sample)


def test_mask_agrees_with_the_record_predicate():
    records = [
        {"condition_mhc_context": "refolded_mhc", "condition_transduction": ""},
        {"condition_mhc_context": "mhc_transfectant;monoallelic", "condition_transduction": None},
        {"condition_mhc_context": None, "condition_transduction": "CIITA"},
        {"condition_mhc_context": float("nan"), "condition_transduction": "none"},
    ]
    frame = pd.DataFrame(records)
    frame["condition_mhc_context"] = frame["condition_mhc_context"].astype("category")
    assert engineered_material_mask(frame).tolist() == [
        is_engineered_material(record) for record in records
    ]
    assert engineered_material_mask(frame).tolist() == [False, True, True, False]


def test_engineered_mhc_contexts_are_declared_vocabulary():
    """A token outside the vocabulary could never match a curated arm."""
    assert set(ENGINEERED_MHC_CONTEXT_VALUES) <= set(CONDITION_MHC_CONTEXT_VALUES)
    assert "endogenous_mhc" in CONDITION_MHC_CONTEXT_VALUES
    assert "endogenous_mhc" not in ENGINEERED_MHC_CONTEXT_VALUES


def test_endogenous_mhc_context_is_unengineered():
    """``endogenous_mhc`` states absence of MHC engineering without demoting tiers (#593)."""
    rec = {"condition_mhc_context": "endogenous_mhc", "condition_transduction": "none"}
    assert is_engineered_material(rec) is False
    frame = pd.DataFrame([rec, {"condition_mhc_context": "monoallelic"}])
    assert engineered_material_mask(frame).tolist() == [False, True]

    overrides = load_pmid_overrides()
    for pmid, cid in [
        (30778243, "c1r_class_ii_lcl_endogenous_dr_dq_dp"),
        (34006841, "c1r_class_ii_lcl_endogenous_dr_dq_dp"),
        (34428180, "skin_grafts_7_days_post_transplant"),
    ]:
        arm = next(s for s in overrides[pmid]["ms_samples"] if s["condition_id"] == cid)
        assert arm["condition_mhc_context"] == "endogenous_mhc"
        assert is_engineered_material(arm) is False

    saos_ctrl = next(
        s
        for s in overrides[36010968]["ms_samples"]
        if s["condition_id"] == "saos_2_osteosarcoma_tp53_null_vector_control"
    )
    assert saos_ctrl["condition_transfection"] == "empty_vector"
    assert saos_ctrl["condition_genetic_variants"] == "none"
    assert is_engineered_material(saos_ctrl) is True


#: Condition columns the sibling guard deliberately gives no role: they
#: describe the annotation's shape rather than what the material is or what was
#: done to it.  Asserted by *equality* below, so this cannot quietly become a
#: dumping ground for a column nobody classified.
_GUARD_NEUTRAL_CONDITION_COLUMNS = {"condition_control", "condition_combination"}


def test_every_condition_column_has_exactly_one_declared_role():
    """A new condition column cannot silently join neither side of the guard."""
    roles = {
        "material": set(MATERIAL_IDENTITY_COLUMNS) & set(CONDITION_COLUMNS),
        # Interventions that act on a material without changing what it is.
        # Pinned by name: the audit does not read them, so nothing else would
        # notice a column silently joining or leaving this set.
        "treatment": {
            "condition_antigen_exposure",
            "condition_cytokines",
            "condition_drugs",
            "condition_vehicle",
            "condition_dose",
            "condition_dose_unit",
            "condition_duration_hours",
            "condition_infection",
            "condition_stimulation",
        },
        "engineering": set(ENGINEERING_CONDITION_COLUMNS),
        "arm_specific": set(ARM_SPECIFIC_CONDITION_COLUMNS),
        "neutral": _GUARD_NEUTRAL_CONDITION_COLUMNS,
    }
    for left, right in combinations(sorted(roles), 2):
        overlap = roles[left] & roles[right]
        assert not overlap, f"{left} and {right} both claim {sorted(overlap)}"
    assert set().union(*roles.values()) == set(CONDITION_COLUMNS)


def test_material_identity_columns_are_real_ms_sample_fields():
    """A typo degrades grouping silently instead of failing.

    Four entries (``sample_group``, ``mhc_genotype``, ``mhc_genotype_cell``,
    ``species``) are not condition columns, so the registry contract test above
    does not reach them.
    """
    for column in MATERIAL_IDENTITY_COLUMNS:
        assert column in MS_SAMPLE_FIELDS, f"{column} is not accepted by the loader"


@pytest.mark.parametrize(
    ("pmid", "sample_label"),
    [
        (26768311, "HeLa-sHLA-HLA-A*01:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-A*02:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*07:02 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*35:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*45:01 + vaccinia (VACV)"),
        (23543059, "HeLa-sClass I + vaccinia (VACV)"),
    ],
)
def test_infected_shla_arms_are_engineered_material(pmid, sample_label):
    """Infecting a transfectant does not remove the transfected HLA (#586).

    These six arms left ``condition_mhc_context`` blank, so they read as
    unengineered and claimed their parental line's RNA at tier 1 while their
    engineered siblings resolved at tier 2.
    """
    arms = {s["sample_label"]: s for s in load_pmid_overrides()[pmid]["ms_samples"]}
    assert is_engineered_material(arms[sample_label])


# ── Publication link verification (#1194) ────────────────────────────────────


_PUB_IDS_FIXTURE = (
    pathlib.Path(__file__).resolve().parent / "data" / "condition_publication_ids_1194.csv"
)


def _load_pinned_publication_ids() -> tuple[
    dict[int, str], dict[str, int | None], dict[int, dict[str, str]]
]:
    primary_by_pmid: dict[int, str] = {}
    pmid_by_pmcid: dict[str, int | None] = {}
    meta_by_pmid: dict[int, dict[str, str]] = {}
    with _PUB_IDS_FIXTURE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            pmid = int(row["pmid"])
            pmcid = row["primary_pmcid"].strip()
            primary_by_pmid[pmid] = pmcid
            meta_by_pmid[pmid] = {
                "primary_pmcid": pmcid,
                "doi": row["doi"].strip(),
                "journal": row["journal"].strip(),
            }
            if pmcid:
                pmid_by_pmcid[pmcid] = pmid
    return primary_by_pmid, pmid_by_pmcid, meta_by_pmid


def test_parse_and_audit_publication_links_positive_and_negative_cases():
    """Primary vs supporting PMC parsing and forward/reverse audit guards (#1194)."""
    primary_by_pmid = {
        32265295: "PMC7261815",
        32897882: "PMC7566711",
        41903651: "PMC13156753",
        39111711: "PMC11405902",
        28123878: "PMC5215250",
        32928873: "",
        30078552: "",
    }
    pmid_by_pmcid: dict[str, int | None] = {
        "PMC7261815": 32265295,
        "PMC7261818": 32398347,
        "PMC7566711": 32897882,
        "PMC13156753": 41903651,
        "PMC11405902": 39111711,
        "PMC5215250": 28123878,
    }

    # Valid primary, valid supporting with role + paired PMID, DOI-only no-PMC,
    # and prose mentioning "Supporting Information" without a role clause.
    valid_records = [
        (32265295, "arm_a", "PMID 32265295 / PMC7261815 (Methods; Supporting Information S2)"),
        (
            32897882,
            "jmn",
            "PMC7566711; supporting (JMN HLA-I genotype corroboration): PMID 41903651 / PMC13156753",
        ),
        (
            32928873,
            "ecn90",
            "PMID 32928873 / doi:10.2337/db20-0013; supporting (ECN90 origin): PMID 30078552 / doi:10.1016/j.cmet.2018.07.007",
        ),
    ]
    assert (
        audit_publication_links(
            valid_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )

    parsed_supp = parse_reference_publication_links(valid_records[1][2])
    assert parsed_supp.primary_pmcs == ("PMC7566711",)
    assert len(parsed_supp.supporting_pmcs) == 1
    assert parsed_supp.supporting_pmcs[0].role == "JMN HLA-I genotype corroboration"
    assert parsed_supp.supporting_pmcs[0].pmid == 41903651
    assert parsed_supp.supporting_pmcs[0].pmcid == "PMC13156753"

    # Negative cases: each failure class must be flagged explicitly.
    bad_cases = [
        (32265295, "wrong_primary", "PMID 32265295 / PMC7261818", "expected PMC7261815"),
        (32928873, "no_pmc_study", "PMID 32928873 / PMC7507731", "has no PMC record"),
        (32897882, "unmarked_secondary", "PMC7566711; PMC13156753", "expected PMC7566711"),
        (
            32897882,
            "empty_role",
            "PMC7566711; supporting (): PMID 41903651 / PMC13156753",
            "empty role",
        ),
        (
            32897882,
            "missing_supp_pmid",
            "PMC7566711; supporting (genotype): PMC13156753",
            "must name its paired PMID",
        ),
        (
            32897882,
            "parent_repeated_as_supp",
            "PMC7566711; supporting (genotype): PMID 32897882 / PMC13156753",
            "repeats parent PMID",
        ),
        (
            32897882,
            "wrong_supp_pmid",
            "PMC7566711; supporting (genotype): PMID 28123878 / PMC13156753",
            "reverse-maps to PMID 41903651",
        ),
        (
            99999991,
            "unpinned_parent",
            "PMID 99999991 / PMC9999999",
            "missing from pinned PMID->PMCID map",
        ),
        (
            32897882,
            "unpinned_supp_pmc",
            "PMC7566711; supporting (genotype): PMID 41903651 / PMC9999999",
            "missing from pinned PMCID->PMID map",
        ),
    ]
    for pmid, locator, ref, expected_fragment in bad_cases:
        issues = audit_publication_links(
            [(pmid, locator, ref)],
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        assert any(expected_fragment in msg for msg in issues), (
            f"expected {expected_fragment!r} for {locator}, got {issues}"
        )

    # Reverse-map omission and disagreement must also fail even when forward map matches.
    missing_reverse = {k: v for k, v in pmid_by_pmcid.items() if k != "PMC7261815"}
    missing_rev_issues = audit_publication_links(
        [(32265295, "rev_missing", "PMC7261815")],
        primary_pmcid_by_pmid=primary_by_pmid,
        pmid_by_pmcid=missing_reverse,
    )
    assert any("missing from pinned PMCID->PMID map" in msg for msg in missing_rev_issues)

    poisoned_reverse = {**pmid_by_pmcid, "PMC7261815": 99999999}
    rev_issues = audit_publication_links(
        [(32265295, "rev_mismatch", "PMC7261815")],
        primary_pmcid_by_pmid=primary_by_pmid,
        pmid_by_pmcid=poisoned_reverse,
    )
    assert any("reverse lookup maps PMC7261815 to PMID 99999999" in msg for msg in rev_issues)


def test_all_curated_condition_and_species_references_match_pinned_ncbi_ids():
    """Every packaged primary and supporting PMC link agrees with pinned NCBI lookups (#1194)."""
    primary_by_pmid, pmid_by_pmcid, meta_by_pmid = _load_pinned_publication_ids()
    overrides = load_pmid_overrides()

    cond_records = [
        (int(pmid), str(sample["condition_id"]), str(sample.get("condition_reference") or ""))
        for pmid, entry in sorted(overrides.items())
        if isinstance(pmid, int)
        for sample in (entry.get("ms_samples") or [])
    ]
    assert (
        audit_publication_links(
            cond_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )

    species_records = [
        (
            int(rec["pmid"]),
            str(rec["species_context_id"]),
            str(rec.get("species_context_reference") or ""),
        )
        for rec in load_species_contexts()["records"]
    ]
    assert (
        audit_publication_links(
            species_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )

    # Study notes: every PMC token must be the parent study's verified primary PMCID,
    # except the two explicitly comparative/nomenclature note cross-references.
    explicit_comparative_note_pmcs = {
        (18612635, "PMC6971145"),  # Afrache/Tregaskes/Kaufman 2020 nomenclature reference
        (19776016, "PMC7819272"),  # cf. Tomer lab methods in PMID 31980336
    }
    pmc_re = re.compile(r"\bPMC\d+\b")
    note_mismatches = []
    for pmid, entry in sorted(overrides.items()):
        if not isinstance(pmid, int):
            continue
        note = str(entry.get("note") or "")
        for pmc in pmc_re.findall(note):
            if (pmid, pmc) in explicit_comparative_note_pmcs:
                continue
            expected = primary_by_pmid.get(pmid, "")
            if not expected or pmc != expected or pmid_by_pmcid.get(pmc) != pmid:
                note_mismatches.append((pmid, pmc, expected, pmid_by_pmcid.get(pmc)))
    assert note_mismatches == [], f"Study note PMC mismatches: {note_mismatches}"

    # The three no-PMC studies in the #1194 queue must carry no PMC token anywhere
    # and must carry their verified NCBI DOIs.
    for no_pmc_pmid in (39232399, 18802091, 32928873):
        entry = overrides[no_pmc_pmid]
        expected_doi = meta_by_pmid[no_pmc_pmid]["doi"]
        assert expected_doi in entry["note"]
        assert not pmc_re.search(entry["note"])
        for sample in entry["ms_samples"]:
            ref = sample["condition_reference"]
            assert not pmc_re.search(ref)
            assert expected_doi in ref

    # Distinct supporting paper on 32928873 remains explicitly role-marked.
    azoury_ref = overrides[32928873]["ms_samples"][0]["condition_reference"]
    assert "supporting (ECN90 beta-cell genotype and prior elution): PMID 30078552" in azoury_ref
    assert "10.1016/j.cmet.2018.07.007" in azoury_ref

    # All 11 repaired DOIs and 5 repaired journal names in affected study notes.
    repaired_note_journals = {
        19892989: "Science 2009",
        39232399: "Vaccine 2024",
        27058226: "Blood Cancer J 2016",
        39693359: "PLoS Pathog 2024",
        32928873: "Diabetes 2020",
        39475096: "eLife 2024",
        23933335: "Vaccine 2013",
        14722359: "Proc Natl Acad Sci USA 2004",
        35008270: "Cancers 2021",
        33649389: "Commun Biol 2021",
        39140726: "J Infect Dis 2024",
    }
    for pmid, journal_year in repaired_note_journals.items():
        note = overrides[pmid]["note"]
        expected_doi = meta_by_pmid[pmid]["doi"]
        expected_pmcid = meta_by_pmid[pmid]["primary_pmcid"]
        assert journal_year in note, f"PMID {pmid} note missing {journal_year!r}"
        assert expected_doi in note, f"PMID {pmid} note missing {expected_doi!r}"
        if expected_pmcid:
            assert expected_pmcid in note, f"PMID {pmid} note missing {expected_pmcid!r}"

    # Related #1194 study-note and cross-registry agreement checks.
    assert "PMC8173604" in overrides[34171305]["note"]
    assert "PMC8106687" not in overrides[34171305]["note"]
    assert all("PMC6941960" in s["condition_reference"] for s in overrides[31908851]["ms_samples"])
    assert "PMC5808925" in overrides[28329770]["note"]
    assert all("PMC1180544" in s["condition_reference"] for s in overrides[16075062]["ms_samples"])

    # Specimen lineage and condition evidence agree on Lorente 2020 (PMID 32265295 -> PMC7261815).
    lineage_32265295 = [ctx for ctx in load_lineage()["contexts"] if int(ctx["pmid"]) == 32265295]
    assert lineage_32265295
    assert all("PMC7261815" in str(ctx.get("evidence_reference") or "") for ctx in lineage_32265295)
    assert all("PMC7261815" in s["condition_reference"] for s in overrides[32265295]["ms_samples"])

    # Already-repaired #1194 contracts agree with pinned NCBI publication IDs.
    import json

    ev_dir = (
        pathlib.Path(__file__).resolve().parent.parent / "hitlist" / "data" / "evidence_revisions"
    )
    kim = json.loads((ev_dir / "kim2014_binding.json").read_text())
    assert kim["source"]["pmid"] == 25017736
    assert kim["source"]["pmcid"] == meta_by_pmid[25017736]["primary_pmcid"] == "PMC4111843"
    sysmhc = json.loads((ev_dir / "systemhc_atlas_180409.json").read_text())
    assert sysmhc["source"]["atlas_pmid"] == 28985418
    assert sysmhc["source"]["atlas_doi"] == meta_by_pmid[28985418]["doi"] == "10.1093/nar/gkx664"

    # Primary-vs-deposited distinctions remain explicit across reconciled #1687 arms.
    assert "whole C57BL/6 thymi" in overrides[11581311]["ms_samples"][0]["condition_reference"]
    assert (
        "MM BMNCs"
        in next(
            s
            for s in overrides[28159928]["ms_samples"]
            if s["condition_id"] == "backert_2017_mm_bmnc_and_lines"
        )["condition_reference"]
    )
    assert (
        "C. trachomatis serovar D"
        in (
            next(
                s
                for s in overrides[25738816]["ms_samples"]
                if s["condition_id"] == "pmid_25738816_b6_bmdc_iab"
            )["condition_reference"]
        )
    )
    assert (
        "Kbm3 Con A blast cells"
        in (
            next(
                s
                for s in overrides[9064319]["ms_samples"]
                if s["condition_id"] == "pmid_9064319_t2_kbm3"
            )["condition_reference"]
        )
    )


def test_both_sample_projections_preserve_verified_publication_links():
    """Both generate_ms_samples_table() and build_samples_table() pass the link audit (#1194)."""
    primary_by_pmid, pmid_by_pmcid, _ = _load_pinned_publication_ids()

    # Projection 1: curated registry table (includes zero-match arms).
    registry = generate_ms_samples_table()
    reg_cond_records = [
        (int(row.pmid), str(row.condition_id), str(row.condition_reference or ""))
        for row in registry[["pmid", "condition_id", "condition_reference"]].itertuples(index=False)
    ]
    assert (
        audit_publication_links(
            reg_cond_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )
    reg_sc_records = [
        (int(row.pmid), str(row.condition_id), str(row.species_context_reference or ""))
        for row in registry[["pmid", "condition_id", "species_context_reference"]].itertuples(
            index=False
        )
    ]
    assert (
        audit_publication_links(
            reg_sc_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )

    # Zero-match arms in December 17 archives still carry repaired primary references in registry.
    zero_match_expected = {
        (21296978, "pmid_21296978_b6_bmdc_live_cmur"): "PMC3072838",
        (21296978, "pmid_21296978_b6_bmdc_dead_cmur"): "PMC3072838",
        (21913724, "pmid_21913724_splenic_bcell_iad"): "PMC3270889",
        (33649389, "pmid_33649389_mca205_untreated"): "PMC7921396",
        (33649389, "pmid_33649389_mca205_ip2"): "PMC7921396",
        (39140726, "pmid_39140726_b6_wt_ln_bburg"): "PMC11322890",
        (39140726, "pmid_39140726_b6_il10ko_ln_bburg"): "PMC11322890",
        (39475096, "pmid_39475096_a20_mpla"): "PMC11524579",
        (39475096, "pmid_39475096_a20_cpg"): "PMC11524579",
    }
    for (pmid, cid), expected_pmc in zero_match_expected.items():
        row = _arm_row(registry, pmid, cid)
        assert expected_pmc in row["condition_reference"]

    # Projection 2: bundle samples table built from MS observations, spanning
    # repaired primary PMCs, no-PMC DOI arms, supporting citations, and ambiguous arms.
    obs = pd.DataFrame(
        [
            {
                "pmid": 16075062,
                "source": "iedb",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-DQA1*03:01/DQB1*03:02",
                "mhc_restriction": "HLA-DQA1*03:01/DQB1*03:02",
                "peptide": "AAKVVLLPEKAA",
                "is_ms_observation": True,
            },
            {
                "pmid": 28329770,
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "SLYNTVATL",
                "is_ms_observation": True,
            },
            {
                "pmid": 32897882,
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-B*08:01",
                "mhc_restriction": "HLA-B*08:01",
                "cell_line_name": "JMN",
                "assay_comments": (
                    "The epitope was eluted from JMN cells using each of the following "
                    "concentrations of acetonitrile: 30%."
                ),
                "peptide": "ELRSRYWAI",
                "is_ms_observation": True,
            },
            {
                "pmid": 32928873,
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "NLVPMVATV",
                "is_ms_observation": True,
            },
            {
                "pmid": 39232399,
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Mus musculus",
                "mhc_allele_set": "H2-K*b",
                "mhc_restriction": "H2-K*b",
                "peptide": "SIINFEKL",
                "is_ms_observation": True,
            },
            {
                "pmid": 21296978,
                "source": "iedb",
                "mhc_class": "II",
                "mhc_species": "Mus musculus",
                "mhc_allele_set": "H2-AA*b/AB*b",
                "mhc_restriction": "H2-AA*b/AB*b",
                "peptide": "AAKVVLLPEKAAK",
                "is_ms_observation": True,
            },
        ]
    )
    samples = build_samples_table(obs)
    assert len(samples) == 6
    by_pmid = samples.set_index("pmid")

    assert "PMC1180544" in by_pmid.loc[16075062, "condition_reference"]
    assert "PMC1180544" in by_pmid.loc[16075062, "species_context_reference"]
    assert "PMC5808925" in by_pmid.loc[28329770, "condition_reference"]
    assert "PMC7566711" in by_pmid.loc[32897882, "condition_reference"]
    assert "supporting (JMN HLA-I genotype" in by_pmid.loc[32897882, "condition_reference"]
    assert "10.2337/db20-0013" in by_pmid.loc[32928873, "condition_reference"]
    assert not re.search(r"\bPMC\d+\b", by_pmid.loc[32928873, "condition_reference"])
    assert "10.1016/j.vaccine.2024.126266" in by_pmid.loc[39232399, "condition_reference"]
    assert not re.search(r"\bPMC\d+\b", by_pmid.loc[39232399, "condition_reference"])
    # Ambiguous multi-arm study clears arm-specific condition_reference.
    assert by_pmid.loc[21296978, "condition_reference"] == ""

    sample_cond_records = [
        (int(row.pmid), str(row.sample_id), str(row.condition_reference or ""))
        for row in samples[["pmid", "sample_id", "condition_reference"]].itertuples(index=False)
    ]
    sample_sc_records = [
        (int(row.pmid), str(row.sample_id), str(row.species_context_reference or ""))
        for row in samples[["pmid", "sample_id", "species_context_reference"]].itertuples(
            index=False
        )
    ]
    assert (
        audit_publication_links(
            sample_cond_records + sample_sc_records,
            primary_pmcid_by_pmid=primary_by_pmid,
            pmid_by_pmcid=pmid_by_pmcid,
        )
        == []
    )


def test_parse_and_audit_publication_dois_positive_and_negative_cases():
    """DOI extraction (including SICI/parenthesized DOIs) and audit guards (#1688)."""
    doi_by_pmid = {
        10368978: "10.1002/(SICI)1097-0231(19990615)13:11<1024::AID-RCM601>3.0.CO;2-3",
        10930627: "10.1016/s0161-5890(00)00048-1",
        30484775: "10.7554/eLife.40126",
        32502341: "10.1021/acs.analchem.0c01545",
        32928873: "10.2337/db20-0013",
        30078552: "10.1016/j.cmet.2018.07.007",
        99999992: "",
    }

    # Balanced parentheses, Wiley SICI internal semicolons, trailing punctuation/delimiters.
    assert extract_publication_dois(
        "(Brockman et al., Rapid Commun Mass Spectrom 1999, "
        "doi:10.1002/(SICI)1097-0231(19990615)13:11<1024::AID-RCM601>3.0.CO;2-3)."
    ) == ("10.1002/(SICI)1097-0231(19990615)13:11<1024::AID-RCM601>3.0.CO;2-3",)
    assert extract_publication_dois("<https://doi.org/10.1016/s0161-5890(00)00048-1>;") == (
        "10.1016/s0161-5890(00)00048-1",
    )

    valid_records = [
        (
            10368978,
            "sici",
            "doi:10.1002/(SICI)1097-0231(19990615)13:11<1024::AID-RCM601>3.0.CO;2-3",
        ),
        (10930627, "parens", "doi:10.1016/S0161-5890(00)00048-1"),
        (32502341, "supplement", "https://doi.org/10.1021/acs.analchem.0c01545.s001"),
        (30484775, "dryad", "Dryad doi:10.5061/dryad.p5k0156"),
        (
            32928873,
            "supporting",
            "PMID 32928873 / doi:10.2337/db20-0013; "
            "supporting (ECN90 origin): PMID 30078552 / doi:10.1016/j.cmet.2018.07.007",
        ),
    ]
    assert (
        audit_publication_dois(
            valid_records,
            doi_by_pmid=doi_by_pmid,
            allowed_non_parent_dois={(30484775, "10.5061/dryad.p5k0156"): "Dryad deposit"},
        )
        == []
    )
    parsed = parse_reference_publication_dois(valid_records[4][2])
    assert parsed.primary_dois == ("10.2337/db20-0013",)
    assert len(parsed.supporting_dois) == 1
    assert parsed.supporting_dois[0].pmid == 30078552
    assert parsed.supporting_dois[0].doi == "10.1016/j.cmet.2018.07.007"

    # Negative cases cover every guard branch.
    bad_cases = [
        (10930627, "wrong_doi", "doi:10.4049/jimmunol.165.4.1971", "expected 10.1016/s0161-5890"),
        (99999991, "unpinned_parent", "doi:10.1000/test", "missing from pinned PMID->DOI map"),
        (99999992, "no_doi_parent", "doi:10.1000/test", "has no DOI in pinned NCBI map"),
        (
            32928873,
            "empty_supp_role",
            "doi:10.2337/db20-0013; supporting (): PMID 30078552 / doi:10.1016/j.cmet.2018.07.007",
            "has an empty role",
        ),
        (
            32928873,
            "missing_supp_pmid",
            "doi:10.2337/db20-0013; supporting (origin): doi:10.1016/j.cmet.2018.07.007",
            "must name its paired PMID",
        ),
        (
            32928873,
            "parent_repeated_supp",
            "doi:10.2337/db20-0013; supporting (origin): PMID 32928873 / doi:10.2337/db20-0013",
            "repeats parent PMID",
        ),
        (
            32928873,
            "unpinned_supp_pmid",
            "doi:10.2337/db20-0013; supporting (origin): PMID 88888888 / doi:10.1000/other",
            "missing from pinned PMID->DOI map",
        ),
        (
            32928873,
            "wrong_supp_doi",
            "doi:10.2337/db20-0013; supporting (origin): PMID 30078552 / doi:10.1000/wrong",
            "maps to DOI '10.1016/j.cmet.2018.07.007'",
        ),
    ]
    for pmid, locator, ref, expected_fragment in bad_cases:
        issues = audit_publication_dois([(pmid, locator, ref)], doi_by_pmid=doi_by_pmid)
        assert any(expected_fragment in msg for msg in issues), (
            f"expected {expected_fragment!r} for {locator}, got {issues}"
        )


def test_all_curated_registry_dois_match_pinned_ncbi_records():
    """Every packaged DOI across pmid_overrides, species_contexts, and specimen_lineage matches NCBI (#1688)."""
    _, _, meta_by_pmid = _load_pinned_publication_ids()
    doi_by_pmid = {pmid: meta["doi"] for pmid, meta in meta_by_pmid.items()}
    allowed_note_dois = {
        (30484775, "10.5061/dryad.p5k0156"): "Dryad dataset deposit DOI",
        (32928873, "10.1016/j.cmet.2018.07.007"): "supporting PMID 30078552 ECN90 cell line origin",
    }

    overrides = load_pmid_overrides()
    note_records = [
        (int(pmid), "note", str(entry.get("note") or ""))
        for pmid, entry in sorted(overrides.items())
        if isinstance(pmid, int)
    ]
    assert (
        audit_publication_dois(
            note_records,
            doi_by_pmid=doi_by_pmid,
            allowed_non_parent_dois=allowed_note_dois,
        )
        == []
    )

    cond_records = [
        (int(pmid), str(sample["condition_id"]), str(sample.get("condition_reference") or ""))
        for pmid, entry in sorted(overrides.items())
        if isinstance(pmid, int)
        for sample in (entry.get("ms_samples") or [])
    ]
    assert audit_publication_dois(cond_records, doi_by_pmid=doi_by_pmid) == []

    species_records = [
        (
            int(rec["pmid"]),
            str(rec["species_context_id"]),
            str(rec.get("species_context_reference") or ""),
        )
        for rec in load_species_contexts()["records"]
    ]
    assert audit_publication_dois(species_records, doi_by_pmid=doi_by_pmid) == []

    lineage = load_lineage()
    lineage_records = [
        (
            int(ctx["pmid"]),
            str(ctx.get("condition_id") or ""),
            str(ctx.get("evidence_reference") or ""),
        )
        for ctx in lineage["contexts"]
    ]
    assert audit_publication_dois(lineage_records, doi_by_pmid=doi_by_pmid) == []

    # Every entity-level DOI in specimen_lineage.yaml must also match a verified NCBI DOI.
    valid_doi_set = {doi.casefold() for doi in doi_by_pmid.values() if doi}
    bad_entity_dois = [
        (entity.get("id"), doi)
        for entity in lineage["entities"]
        for doi in extract_publication_dois(str(entity.get("evidence_reference") or ""))
        if doi.casefold() not in valid_doi_set
    ]
    assert bad_entity_dois == [], f"Unverified specimen_lineage entity DOIs: {bad_entity_dois}"

    # Verify all 23 repaired study notes (including 8 corrected journal names and 4 added PMCIDs).
    repaired_journals = {
        10368978: "Rapid Commun Mass Spectrom 1999",
        10930627: "Mol Immunol 2000",
        11801660: "J Immunol 2002",
        12682304: "Proc Natl Acad Sci U S A 2003",
        12750860: "Immunogenetics 2003",
        15944288: "J Immunol 2005",
        31276466: "PLoS Negl Trop Dis 2019",
        37429053: "Immunobiology 2023",
    }
    for pmid, journal_year in repaired_journals.items():
        note = overrides[pmid]["note"]
        assert journal_year in note, f"PMID {pmid} note missing {journal_year!r}"
        assert meta_by_pmid[pmid]["doi"] in note
        if meta_by_pmid[pmid]["primary_pmcid"]:
            assert meta_by_pmid[pmid]["primary_pmcid"] in note

    # Also verify registry sample projection passes DOI audit.
    registry = generate_ms_samples_table()
    reg_doi_records = [
        (int(row.pmid), str(row.condition_id), str(row.species_context_reference or ""))
        for row in registry[["pmid", "condition_id", "species_context_reference"]].itertuples(
            index=False
        )
    ]
    assert audit_publication_dois(reg_doi_records, doi_by_pmid=doi_by_pmid) == []
