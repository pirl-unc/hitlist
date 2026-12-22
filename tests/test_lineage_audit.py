import copy
import json

import pandas as pd
import pytest

from hitlist.lineage import (
    APPLICABILITY_COLUMNS,
    attach_lineage,
    attach_lineage_applicability,
    axis_applicability_status,
    classify_assay_preparation,
    load_lineage,
    validate_lineage,
)
from hitlist.split_audit import (
    assign_lineage_grouped_splits,
    audit_splits,
    audit_training_release_diff,
)


@pytest.fixture
def registry():
    entities = []
    for kind, ids in {
        "specimen": ["s1", "s2", "renamed-s1"],
        "donor": ["d1"],
        "experimental_origin": ["o1", "o2"],
        "acquisition": ["a1"],
    }.items():
        for value in ids:
            entities.append(
                {
                    "identity_id": value,
                    "kind": kind,
                    "namespace": "fixture:study",
                    "reported_id": value,
                    "evidence_reference": "fixture:table-S1",
                    "evidence_note": "Explicit sample inventory and reuse statement",
                }
            )
    contexts = []
    for pmid, specimen, origin in [(1, "s1", "o1"), (2, "s2", "o2"), (3, "renamed-s1", "o1")]:
        contexts.append(
            {
                "pmid": pmid,
                "condition_id": "arm",
                "evidence_reference": "fixture:S1",
                "specimen": {"ids": [specimen], "status": "resolved"},
                "donor": {"ids": ["d1"], "status": "resolved"},
                "experimental_origin": {"ids": [origin], "status": "resolved"},
            }
        )
    contexts.append(
        {
            "pmid": 4,
            "condition_id": "arm",
            "evidence_reference": "fixture:S1",
            "specimen": {"ids": ["s1", "s2"], "status": "pooled"},
        }
    )
    return {
        "schema_version": 1,
        "entities": entities,
        "contexts": contexts,
        "aliases": [
            {
                "identity_id": "renamed-s1",
                "canonical_id": "s1",
                "evidence_reference": "fixture:S2",
                "evidence_note": "The paper explicitly names the earlier specimen",
            }
        ],
    }


def _observations(pmids, registry, peptides=None):
    return attach_lineage(
        pd.DataFrame(
            {
                "pmid": pmids,
                "condition_id": "arm",
                "sample_attribution": "curated_sample_label",
                "evidence_kind": "ms",
                "evidence_row_id": [f"ms:assay:{p}" for p in pmids],
                "peptide": peptides or [f"PEPTIDE{p}" for p in pmids],
                "mhc_restriction": "HLA-A*02:01",
                "has_peptide_level_allele": True,
            }
        ),
        registry,
    )


def test_specimens_are_separate_from_donors_and_peptides(registry):
    rows = _observations([1, 2], registry, ["SLYNTVATL"] * 2)
    partitions = {"train": rows.iloc[:1], "test": rows.iloc[1:]}
    assert (
        audit_splits(partitions, policy="specimen_disjoint", registry=registry)["verdict"] == "pass"
    )
    assert audit_splits(partitions, policy="donor_disjoint", registry=registry)["verdict"] == "fail"
    assert (
        audit_splits(partitions, policy="peptide_disjoint", registry=registry)["verdict"] == "fail"
    )
    assert audit_splits(partitions, policy="pmhc_disjoint", registry=registry)["verdict"] == "fail"
    report = audit_splits(partitions, policy="independent_experiments", registry=registry)
    assert report["verdict"] == "pass"
    assert report["pairs"][0]["overlaps"]["pmhc"]["n_shared_values"] == 1


def test_reviewed_aliases_and_mapping_alternatives_cross_partitions(registry):
    rows = _observations([1, 3], registry)
    partitions = {"train": pd.concat([rows.iloc[:1]] * 3), "test": rows.iloc[1:]}
    report = audit_splits(partitions, policy="specimen_disjoint", registry=registry)
    assert report["verdict"] == "fail"
    assert report["partitions"]["train"]["n_observations"] == 1
    assert report["partitions"]["train"]["n_mapping_alternative_rows"] == 2
    assert report["pairs"][0]["overlaps"]["specimen"]["shared_values"] == ["s1"]
    duplicated = {"train": rows.iloc[:1], "test": rows.iloc[:1]}
    assert (
        audit_splits(duplicated, policy="independent_experiments", registry=registry)["verdict"]
        == "fail"
    )


def test_unknown_and_pooled_never_certify_independence(registry):
    rows = _observations([2, 4, 5], registry)
    pooled = {"train": rows.iloc[:1], "test": rows.iloc[1:2]}
    # Known pooled membership is still overlap; pooled is not an independent specimen.
    assert audit_splits(pooled, policy="specimen_disjoint", registry=registry)["verdict"] == "fail"
    unknown = {"train": rows.iloc[:1], "test": rows.iloc[2:]}
    report = audit_splits(unknown, policy="specimen_disjoint", registry=registry)
    assert report["verdict"] == "inconclusive"
    assert report["partitions"]["test"]["coverage"]["specimen"]["n_unresolved_observations"] == 1
    assert audit_splits(unknown, policy="whole_study", registry=registry)["verdict"] == "pass"
    # Matching labels and cell lines cannot fill the absent registry context.
    assert rows.iloc[2].specimen_ids == "[]"


def test_missing_columns_and_unresolved_mhc_are_inconclusive(registry):
    frames = {
        "train": pd.DataFrame({"peptide": ["AAA"]}),
        "test": pd.DataFrame({"peptide": ["BBB"]}),
    }
    report = audit_splits(frames, policy="independent_experiments", registry=registry)
    assert report["verdict"] == "inconclusive"
    assert not report["partitions"]["test"]["coverage"]["specimen"]["available"]
    for frame in frames.values():
        frame["mhc_restriction"] = "HLA class I"
    assert (
        audit_splits(frames, policy="pmhc_disjoint", registry=registry)["verdict"] == "inconclusive"
    )


def test_ambiguous_arm_cannot_inherit_resolved_specimen(registry):
    rows = _observations([1], registry)
    rows["sample_attribution"] = "group_ambiguous"
    result = attach_lineage(rows, registry)
    assert result.iloc[0].specimen_ids == "[]"
    assert result.iloc[0].lineage_context_id == ""


def test_registry_rejects_unsupported_aliases_and_kinds(registry):
    broken = copy.deepcopy(registry)
    broken["aliases"][0]["canonical_id"] = "d1"
    with pytest.raises(ValueError, match="alias"):
        validate_lineage(broken)
    broken = copy.deepcopy(registry)
    broken["contexts"][0]["donor"]["ids"] = ["s1"]
    with pytest.raises(ValueError, match="donor identity"):
        validate_lineage(broken)


def test_shipped_origin_links_have_precise_contexts_without_specimen_inference():
    registry = load_lineage()
    rows = pd.DataFrame(
        {
            "pmid": [28228285, 31844290, 25576301, 27846572],
            "condition_id": ["721_221_hla_a_02_01"] * 2
            + ["fib_primary_fibroblasts", "primary_fibroblasts"],
            "sample_attribution": "allele_exact",
            "evidence_kind": "ms",
        }
    )
    rows = attach_lineage(rows, registry)
    assert rows.experimental_origin_ids.iloc[0] == rows.experimental_origin_ids.iloc[1]
    assert rows.experimental_origin_ids.iloc[2] == rows.experimental_origin_ids.iloc[3]
    assert all(json.loads(value) for value in rows.experimental_origin_ids)
    assert set(rows.specimen_status) == {"unknown"}
    assert set(rows.donor_status) == {"unknown"}
    sarkizova_contexts = [c for c in registry["contexts"] if c["pmid"] == 31844290]
    sarkizova_abelin = [
        c
        for c in sarkizova_contexts
        if any(oid.startswith("origin:MSV000080527:") for oid in c["experimental_origin"]["ids"])
    ]
    sarkizova_new = [
        c
        for c in sarkizova_contexts
        if any(oid.startswith("origin:MSV000084172:") for oid in c["experimental_origin"]["ids"])
    ]
    assert len(sarkizova_abelin) == 16
    assert len(sarkizova_new) == 91
    assert len(sarkizova_contexts) == 107


def test_contributor_uncertainty_and_original_publications_are_audited(registry):
    rows = _observations([1, 2], registry)
    rows["contributor_resolution"] = ["captured", "overlap_unresolved"]
    rows["contributor_pmids"] = ['["1", "99"]', '["2", "99"]']
    rows["contributor_study_status"] = "resolved"
    partitions = {"train": rows.iloc[:1], "test": rows.iloc[1:]}
    report = audit_splits(partitions, policy="independent_experiments", registry=registry)
    assert report["verdict"] == "inconclusive"
    assert report["pairs"][0]["overlaps"]["study"]["shared_values"] == ["99"]
    assert audit_splits(partitions, policy="whole_study", registry=registry)["verdict"] == "fail"


def test_donor_sets_are_not_exact_pmhcs(registry):
    rows = _observations([1, 2], registry)
    rows["mhc_restriction"] = "HLA-A*02:01;HLA-A*03:01"
    partitions = {"train": rows.iloc[:1], "test": rows.iloc[1:]}
    report = audit_splits(partitions, policy="pmhc_disjoint", registry=registry)
    assert report["verdict"] == "inconclusive"
    assert report["pairs"][0]["overlaps"]["pmhc"]["n_shared_values"] == 0


def test_assay_identity_normalizes_database_copies(registry):
    rows = _observations([1, 2], registry)
    rows["evidence_row_id"] = [
        "ms:http://www.iedb.org/assay/123",
        "ms:https://cedar.iedb.org/assay/123",
    ]
    report = audit_splits(
        {"train": rows.iloc[:1], "test": rows.iloc[1:]},
        policy="independent_experiments",
        registry=registry,
    )
    assert report["verdict"] == "fail"
    assert report["pairs"][0]["overlaps"]["observation"]["n_shared_values"] == 1


def test_classify_assay_preparation_distinguishes_preparations_and_conflicts():
    assert classify_assay_preparation("purified MHC/competitive/radioactivity", "binding") == (
        "purified_mhc",
        "explicit_purified_mhc_method",
    )
    assert classify_assay_preparation("cellular MHC/competitive/fluorescence", "binding") == (
        "cellular_mhc",
        "explicit_cellular_mhc_method",
    )
    assert classify_assay_preparation("lysate MHC/direct/radioactivity", "binding") == (
        "lysate_mhc",
        "explicit_lysate_mhc_method",
    )
    assert classify_assay_preparation("mass spectrometry", "ms") == (
        "cell_associated_ms",
        "native_elution_evidence",
    )
    # Numeric assay phrasing without an explicit preparation clause never implies purified MHC.
    assert classify_assay_preparation("competitive radioactivity IC50", "binding") == (
        "unknown",
        "unspecified_assay_preparation",
    )
    assert classify_assay_preparation("not purified MHC clause", "binding") == (
        "unknown",
        "unspecified_assay_preparation",
    )
    assert classify_assay_preparation(
        "purified MHC; cellular MHC/competitive/fluorescence", "binding"
    ) == ("unknown", "conflicting_assay_preparation")
    assert classify_assay_preparation("purified MHC/direct/mass spectrometry", "ms") == (
        "unknown",
        "conflicting_assay_preparation",
    )
    with pytest.raises(ValueError, match="Unknown lineage axis"):
        axis_applicability_status("invalid_axis", "unknown", "purified_mhc")
    with pytest.raises(ValueError, match="Unknown assay preparation"):
        axis_applicability_status("donor", "unknown", "invented_prep")


def test_attach_lineage_applicability_preserves_native_status_and_handles_generated_rows(registry):
    empty = attach_lineage_applicability(pd.DataFrame())
    assert set(APPLICABILITY_COLUMNS) <= set(empty.columns)

    frame = pd.DataFrame(
        {
            "pmid": [900, 901, 1, 902, 903, 904],
            "condition_id": ["", "", "arm", "", "", ""],
            "sample_attribution": ["", "", "curated_sample_label", "", "", ""],
            "evidence_kind": ["binding", "binding", "ms", "binding", "ms", "binding"],
            "assay_method": [
                "purified MHC/competitive/radioactivity",
                "cellular MHC/competitive/fluorescence",
                "mass spectrometry",
                "",
                "",
                "",
            ],
            "generated_id": ["", "", "", "gen:purified", "gen:cell", "gen:mixed"],
            "parent_assay_contexts": [
                "",
                "",
                "",
                json.dumps(
                    [{"method": "purified MHC/direct/fluorescence", "evidence_kind": "binding"}]
                ),
                json.dumps(
                    [
                        {"method": "cellular MHC/direct/fluorescence", "evidence_kind": "binding"},
                        {"method": "mass spectrometry", "evidence_kind": "ms"},
                    ]
                ),
                json.dumps(
                    [
                        {"method": "purified MHC/direct/fluorescence", "evidence_kind": "binding"},
                        {"method": "cellular MHC/direct/fluorescence", "evidence_kind": "binding"},
                    ]
                ),
            ],
        }
    )
    enriched = attach_lineage(frame, registry, include_applicability=True)
    # Native <axis>_status values are never rewritten by applicability.
    assert list(enriched["donor_status"]) == [
        "unknown",
        "unknown",
        "resolved",
        "unknown",
        "unknown",
        "unknown",
    ]
    assert list(enriched["assay_preparation"]) == [
        "purified_mhc",
        "cellular_mhc",
        "cell_associated_ms",
        "purified_mhc",
        "generated_cellular_consensus",
        "unknown",
    ]
    assert list(enriched["donor_applicability"]) == [
        "not_applicable",
        "applicable_unresolved",
        "applicable_resolved",
        "not_applicable",
        "applicable_unresolved",
        "applicability_unknown",
    ]
    # Experimental origin and acquisition remain applicable even for purified recombinant MHC.
    assert enriched.loc[0, "experimental_origin_applicability"] == "applicable_unresolved"
    assert enriched.loc[0, "acquisition_applicability"] == "applicable_unresolved"

    bad_parent = frame.iloc[[3]].copy()
    bad_parent["parent_assay_contexts"] = '[{"method": "purified MHC"}]'
    with pytest.raises(ValueError, match="parent_assay_contexts"):
        attach_lineage_applicability(bad_parent)


def test_split_audit_reports_applicability_denominators_without_false_pass(registry):
    purified = attach_lineage(
        pd.DataFrame(
            {
                "pmid": [101, 102],
                "condition_id": ["", ""],
                "sample_attribution": ["", ""],
                "evidence_kind": ["binding", "binding"],
                "assay_method": [
                    "purified MHC/competitive/radioactivity",
                    "purified MHC/direct/fluorescence",
                ],
                "evidence_row_id": [
                    "binding:http://iedb.org/assay/101",
                    "binding:http://iedb.org/assay/102",
                ],
                "peptide": ["AAAAAAAAA", "BBBBBBBBB"],
                "mhc_restriction": ["HLA-A*02:01", "HLA-A*03:01"],
                "has_peptide_level_allele": [True, True],
            }
        ),
        registry,
        include_applicability=True,
    )
    report = audit_splits(
        {"train": purified.iloc[:1], "test": purified.iloc[1:]},
        policy="donor_disjoint",
        registry=registry,
    )
    # Non-applicable donor axes must NEVER turn an unreviewed split into "pass".
    assert report["verdict"] == "inconclusive"
    assert report["partitions"]["train"]["by_assay_preparation"] == {"purified_mhc": 1}
    donor_cov = report["partitions"]["train"]["coverage"]["donor"]
    assert donor_cov["n_unresolved_observations"] == 1
    assert donor_cov["n_not_applicable_observations"] == 1
    assert donor_cov["n_applicable_observations"] == 0
    assert report["pairs"][0]["overlaps"]["donor"]["applicability_status"] == "all_not_applicable"
    assert (
        report["pairs"][0]["overlaps"]["experimental_origin"]["applicability_status"]
        == "applicable_unresolved"
    )

    resolved_ms = _observations([1], registry, ["CCCCCCCCC"])
    resolved_ms["assay_method"] = "mass spectrometry"
    mixed_report = audit_splits(
        {
            "train": pd.concat([resolved_ms, purified.iloc[:1]], ignore_index=True),
            "test": purified.iloc[1:],
        },
        policy="donor_disjoint",
        registry=registry,
    )
    assert mixed_report["verdict"] == "inconclusive"
    assert (
        mixed_report["pairs"][0]["overlaps"]["donor"]["applicability_status"]
        == "disjoint_where_applicable"
    )

    cellular_unresolved = purified.iloc[1:].copy()
    cellular_unresolved["assay_method"] = "cellular MHC/competitive/fluorescence"
    cellular_unresolved = attach_lineage_applicability(cellular_unresolved)
    cell_report = audit_splits(
        {"train": resolved_ms, "test": cellular_unresolved},
        policy="donor_disjoint",
        registry=registry,
    )
    assert (
        cell_report["partitions"]["test"]["coverage"]["donor"][
            "n_applicable_unresolved_observations"
        ]
        == 1
    )
    assert (
        cell_report["pairs"][0]["overlaps"]["donor"]["applicability_status"]
        == "applicable_unresolved"
    )


def test_assign_lineage_grouped_splits_keeps_reanalyses_and_matched_donors_together():
    """#680: Abelin/Sarkizova, Bassani-Sternberg/Liepe, canine Lola dual-IP, and
    Chong 2020 matched tumor/normal lung donors must never split across partitions."""
    rows = pd.DataFrame(
        {
            "evidence_row_id": [
                "ms:abelin:a0201",
                "ms:sarkizova:a0201",
                "ms:bassani:fib",
                "ms:liepe:fib",
                "ms:miyamae:lola_h58a",
                "ms:miyamae:lola_bb76",
                "ms:chong2020:c3n_02289_tumor",
                "ms:chong2020:c3n_02289_normal",
                "ms:khazan:p1",
                "ms:bai2026:ipf",
                "ms:debeijer:hcc",
                "ms:nelde:aml",
            ],
            "pmid": [
                28228285,
                31844290,
                25576301,
                27846572,
                42199926,
                42199926,
                32157095,
                32157095,
                35580925,
                42010059,
                36185575,
                35239002,
            ],
            "condition_id": [
                "721_221_hla_a_02_01",
                "721_221_hla_a_02_01",
                "fib_primary_fibroblasts",
                "primary_fibroblasts",
                "lola_h58a",
                "lola_bb7_6",
                "c3n_02289_lung_tumor_scc",
                "c3n_02289_matched_normal_lung",
                "p1_pleural_effusion_heart_failure",
                "bai_2026_human_ipf_lung",
                "de_beijer_2022_hcc_hepatocytes",
                "nelde_2022_aml_pbmc",
            ],
            "sample_attribution": "curated_sample_label",
            "evidence_kind": "ms",
            "peptide": [f"PEPTIDE{i:02d}A" for i in range(12)],
            "mhc_restriction": "HLA-A*02:01",
            "has_peptide_level_allele": True,
        }
    )
    attached = attach_lineage(rows, load_lineage())
    assert set(attached["experimental_origin_status"]) == {"resolved"}
    # Never fabricate physical specimen or acquisition IDs for Wave 2 cohorts.
    wave2 = attached.iloc[6:]
    assert set(wave2["specimen_status"]) == {"unknown"}
    assert set(wave2["acquisition_status"]) == {"unknown"}
    # Matched lung tumor + normal from patient C3N-02289 share canonical donor identity.
    assert json.loads(attached.iloc[6]["donor_ids"]) == ["donor:PXD013649:c3n_02289"]
    assert attached.iloc[6]["donor_ids"] == attached.iloc[7]["donor_ids"]
    # Named Khazan-Kost patient P1 has canonical donor identity.
    assert json.loads(attached.iloc[8]["donor_ids"]) == ["donor:PXD027766:p1"]

    assigned, summary = assign_lineage_grouped_splits(
        rows,
        fractions={"train": 0.6, "val": 0.2, "test": 0.2},
        group_axes=("experimental_origin", "specimen", "donor"),
        policy="independent_experiments",
    )
    by_id = assigned.set_index("evidence_row_id")["split_partition"].to_dict()
    assert by_id["ms:abelin:a0201"] == by_id["ms:sarkizova:a0201"]
    assert by_id["ms:bassani:fib"] == by_id["ms:liepe:fib"]
    assert by_id["ms:miyamae:lola_h58a"] == by_id["ms:miyamae:lola_bb76"]
    assert by_id["ms:chong2020:c3n_02289_tumor"] == by_id["ms:chong2020:c3n_02289_normal"]
    assert summary["n_reviewed_lineage_observations"] == 12
    assert summary["n_unresolved_fallback_observations"] == 0
    assert summary["audit"]["verdict"] == "pass"


def test_assign_lineage_grouped_splits_keeps_unknown_lineage_inconclusive():
    """Missing biological identities must stay unknown and yield verdict='inconclusive'."""
    rows = pd.DataFrame(
        {
            "evidence_row_id": ["obs:1", "obs:2"],
            "pmid": [99990001, 99990002],
            "condition_id": ["arm_a", "arm_b"],
            "sample_attribution": "curated_sample_label",
            "evidence_kind": "ms",
            "peptide": ["AAAAAAAAA", "BBBBBBBBB"],
            "mhc_restriction": "HLA-A*02:01",
            "has_peptide_level_allele": True,
        }
    )
    assigned, summary = assign_lineage_grouped_splits(
        rows, fractions={"train": 0.5, "test": 0.5}, policy="independent_experiments"
    )
    assert set(assigned["experimental_origin_status"]) == {"unknown"}
    assert set(assigned["lineage_group_basis"]) == {"unresolved_fallback_pmid"}
    assert summary["audit"]["verdict"] == "inconclusive"


def test_audit_training_release_diff_distinguishes_annotation_vs_source_updates():
    previous = pd.DataFrame(
        {
            "evidence_row_id": ["obs:1", "obs:2", "obs:3"],
            "peptide": ["SLYNTVATL", "GILGFVFTL", "NLVPMVATV"],
            "measurement_value": [12.5, 50.0, 500.0],
            "measurement_units": ["nM", "nM", "nM"],
            "source_tissue": ["", "Blood", "Skin"],
            "condition_id": ["", "c2", "c3"],
        }
    )
    annotation_refresh = previous.copy()
    annotation_refresh.loc[0, "source_tissue"] = "Pancreas"
    annotation_refresh.loc[0, "condition_id"] = "pdac_primary"
    diff_ann = audit_training_release_diff(previous, annotation_refresh)
    assert diff_ann["original_ids_preserved"] is True
    assert diff_ann["measurement_invariants_preserved"] is True
    assert diff_ann["n_annotation_only_changed_rows"] == 1
    assert diff_ann["change_classification"] == "annotation_only_refresh"

    source_refresh = pd.concat(
        [
            previous,
            pd.DataFrame(
                {
                    "evidence_row_id": ["obs:4"],
                    "peptide": ["YLEPGPVTA"],
                    "measurement_value": [25.0],
                    "measurement_units": ["nM"],
                    "source_tissue": ["Skin"],
                    "condition_id": ["melanoma_1"],
                }
            ),
        ],
        ignore_index=True,
    )
    source_refresh.loc[1, "measurement_value"] = 55.0
    diff_src = audit_training_release_diff(previous, source_refresh)
    assert diff_src["n_added_ids"] == 1
    assert diff_src["measurement_invariants_preserved"] is False
    assert diff_src["measurement_invariant_violations"] == {"measurement_value": 1}
    assert diff_src["change_classification"] == "source_acquisition_refresh"


def test_wave3_specimen_lineage_coverage_zero_fabricated_ids_and_reanalysis_grouping():
    """#680 Wave 3: 24 primary-source cohorts, zero fabricated specimen/acquisition IDs,
    named Bassani-Sternberg 2017 donors, and Mei 2020 <-> Pearson/Chong reanalysis grouping."""
    from hitlist.curation import load_pmid_overrides

    registry = load_lineage()
    overrides = load_pmid_overrides()
    wave3_pmids = {
        29557506,
        31154438,
        28832583,
        28188227,
        38684663,
        33592498,
        30315122,
        35251023,
        32387766,
        29393594,
        42155283,
        32357974,
        40689854,
        27412690,
        26992070,
        32983136,
        33298915,
        33912179,
        30429286,
        34260243,
        31848261,
        40906332,
        32897882,
        27841757,
    }
    wave3_ctxs = [c for c in registry["contexts"] if int(c["pmid"]) in wave3_pmids]
    assert {int(c["pmid"]) for c in wave3_ctxs} == wave3_pmids
    assert (
        len(wave3_ctxs) == 131
    )  # 113 original Wave 3 contexts + 18 Pearson 2016 donor contexts (#1170)

    for ctx in wave3_ctxs:
        pmid = int(ctx["pmid"])
        valid_cids = {
            s["condition_id"]
            for s in overrides[pmid].get("ms_samples", [])
            if s.get("profiled", True) is not False
        }
        assert ctx["condition_id"] in valid_cids
        assert ctx.get("specimen", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("acquisition", {"status": "unknown"})["status"] == "unknown"

    rows = pd.DataFrame(
        {
            "evidence_row_id": [
                "ms:mei:ebv",
                "ms:pearson:ebv",
                "ms:chong:blcl",
                "ms:bs2017:til1",
                "ms:klatt:aml14",
                "ms:menon:b0702",
            ],
            "pmid": [32357974, 27841757, 29242379, 28832583, 32897882, 38684663],
            "condition_id": [
                "ebv_lcls_healthy_donors",
                "ebv_lcls_multiple_donors",
                "b_lcls_jy_cd165_pd42_cm467_ra957_untreated",
                "til1_melanoma_til_expanded",
                "aml14_leukemia",
                "menon_2024_c1r_b0702",
            ],
            "sample_attribution": "curated_sample_label",
            "evidence_kind": "ms",
            "peptide": [f"WAVE3PEP{i}K" for i in range(6)],
            "mhc_restriction": "HLA-A*02:01",
            "has_peptide_level_allele": True,
        }
    )
    attached = attach_lineage(rows, registry)
    assert set(attached["specimen_status"]) == {"unknown"}
    assert set(attached["acquisition_status"]) == {"unknown"}
    assert attached.iloc[0]["experimental_origin_status"] == "pooled"
    assert json.loads(attached.iloc[3]["donor_ids"]) == ["donor:PXD005231:til1"]

    assigned, _ = assign_lineage_grouped_splits(
        rows,
        fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        group_axes=("experimental_origin", "specimen", "donor"),
        policy="independent_experiments",
    )
    by_id = assigned.set_index("evidence_row_id")["split_partition"].to_dict()
    assert by_id["ms:mei:ebv"] == by_id["ms:pearson:ebv"] == by_id["ms:chong:blcl"]


def test_lineage_coverage_counts_profiled_arms_only():
    """Unprofiled documentation arms (profiled: false) must not mark fully covered
    studies like Nicholas 2022 (35051231) or Abelin 2017 (28228285) as partial."""
    from hitlist.qc import lineage_coverage

    obs = pd.DataFrame(
        {
            "pmid": [35051231, 35051231, 28228285, 29557506],
            "evidence_row_id": ["r1", "r2", "r3", "r4"],
        }
    )
    cov = lineage_coverage(observations=obs).set_index("pmid")
    assert cov.loc[35051231, "n_curated_arms"] == 12
    assert cov.loc[35051231, "lineage_status"] == "covered"
    assert cov.loc[28228285, "n_curated_arms"] == 16
    assert cov.loc[28228285, "lineage_status"] == "covered"
    assert cov.loc[29557506, "n_curated_arms"] == 7
    assert cov.loc[29557506, "lineage_status"] == "covered"


def test_wave4_specimen_lineage_coverage_and_scull_pandey_reanalysis_link():
    """#680 Wave 4: 30 primary-source cohorts (zero partial studies remaining), zero
    fabricated specimen/acquisition IDs, named Leddy 2025 & Pfammatter 2020 donors,
    and Scull 2021 (34509645) <-> Pandey 2020 (32387766) PXD015039 reanalysis link."""
    from hitlist.curation import load_pmid_overrides
    from hitlist.qc import lineage_coverage

    registry = load_lineage()
    overrides = load_pmid_overrides()
    wave4_pmids = {
        28904123,
        35154160,
        29786170,
        33936100,
        41440022,
        25576301,
        32502341,
        36010968,
        41191777,
        34932366,
        42228098,
        27846572,
        34171305,
        25502872,
        36241641,
        34509645,
        36656713,
        32488085,
        26783342,
        25418920,
        27920218,
        36215666,
        23481700,
        36284347,
        26154972,
        29493099,
        29632711,
        29508533,
        37938771,
        28834231,
    }
    wave4_ctxs = [c for c in registry["contexts"] if int(c["pmid"]) in wave4_pmids]
    assert {int(c["pmid"]) for c in wave4_ctxs} == wave4_pmids

    for ctx in wave4_ctxs:
        pmid = int(ctx["pmid"])
        valid_cids = {
            s["condition_id"]
            for s in overrides[pmid].get("ms_samples", [])
            if s.get("profiled", True) is not False
        }
        assert ctx["condition_id"] in valid_cids
        assert ctx.get("specimen", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("acquisition", {"status": "unknown"})["status"] == "unknown"

    # Both previously partial cohorts (25576301, 27846572) are now fully covered.
    obs = pd.DataFrame(
        {
            "pmid": [25576301, 27846572, 34509645, 32387766, 41191777, 32502341],
            "evidence_row_id": [f"w4:{i}" for i in range(6)],
        }
    )
    cov = lineage_coverage(observations=obs).set_index("pmid")
    assert set(cov["lineage_status"]) == {"covered"}

    # Scull 2021 (34509645) reanalyzes Pandey 2020 PRIDE PXD015039 (32387766) ->
    # split grouping must keep both studies in the same partition.
    rows = pd.DataFrame(
        {
            "evidence_row_id": [
                "ms:pandey:thp1",
                "ms:scull:thp1",
                "ms:leddy:d1",
                "ms:pfammatter:10h080",
                "ms:dimarco:c0602",
                "ms:stopfer:skmel5",
            ],
            "pmid": [32387766, 34509645, 41191777, 32502341, 28904123, 32488085],
            "condition_id": [
                "thp_1_aml",
                "thp_1_aml",
                "leddy_2025_modc_donor1_mtb",
                "b_all_10h080_xenograft",
                "c1r_hla_c_06_02",
                "sk_mel_5_dmso",
            ],
            "sample_attribution": "curated_sample_label",
            "evidence_kind": "ms",
            "peptide": [f"WAVE4PEP{i}K" for i in range(6)],
            "mhc_restriction": "HLA-A*02:01",
            "has_peptide_level_allele": True,
        }
    )
    attached = attach_lineage(rows, registry)
    assert json.loads(attached.iloc[0]["experimental_origin_ids"]) == ["origin:PXD015039:thp_1_aml"]
    assert json.loads(attached.iloc[1]["experimental_origin_ids"]) == ["origin:PXD015039:thp_1_aml"]
    assert json.loads(attached.iloc[2]["donor_ids"]) == ["donor:PXD055952:donor1"]
    assert json.loads(attached.iloc[3]["donor_ids"]) == ["donor:PXD017918:10H080"]

    assigned, _ = assign_lineage_grouped_splits(
        rows,
        fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        group_axes=("experimental_origin", "specimen", "donor"),
        policy="independent_experiments",
    )
    by_id = assigned.set_index("evidence_row_id")["split_partition"].to_dict()
    assert by_id["ms:pandey:thp1"] == by_id["ms:scull:thp1"]


def test_atlas_lineage_cites_the_atlas_for_both_classes_and_their_shared_donors():
    from hitlist.study_qualifications import load_study_contract

    atlas = load_study_contract("hla_ligand_atlas_33858848")
    assert (atlas["pmid"], atlas["pmcid"]) == (33858848, "PMC8054196")
    registry = load_lineage()
    contexts = [c for c in registry["contexts"] if c["pmid"] == atlas["pmid"]]
    entities = {e["identity_id"]: e for e in registry["entities"]}
    assert len(contexts) == 42
    donor_classes = {}
    origins = set()
    for context in contexts:
        arm = context["condition_id"]
        donor_key, _, _, mhc_class = arm.rsplit("_", 3)
        donor = "donor:PXD019643:" + donor_key
        origin = "origin:PXD019643:" + arm
        assert context["donor"] == {"status": "resolved", "ids": [donor]}
        assert context["experimental_origin"] == {"status": "resolved", "ids": [origin]}
        donor_classes.setdefault(donor, set()).add(mhc_class)
        origins.add(origin)
    assert len(origins) == 42
    assert len(donor_classes) == 21
    assert all(classes == {"i", "ii"} for classes in donor_classes.values())
    linked = origins | donor_classes.keys()
    for record in contexts + [entities[key] for key in linked]:
        reference = record["evidence_reference"]
        assert f"https://pmc.ncbi.nlm.nih.gov/articles/{atlas['pmcid']}/" in reference
        assert "PXD019643" in reference and "Table S1" in reference
        assert "PMC8047010" not in reference


def test_wave5_specimen_lineage_coverage():
    """#680 Wave 5: next 30 uncovered human MS cohorts, zero
    fabricated donor/specimen/acquisition IDs, and verified PRIDE/MassIVE origins."""
    from hitlist.curation import load_pmid_overrides
    from hitlist.qc import lineage_coverage

    registry = load_lineage()
    overrides = load_pmid_overrides()
    wave5_pmids = {
        25645385,
        34087483,
        33141586,
        29314611,
        32161166,
        28218747,
        24715725,
        33043033,
        33981976,
        30524438,
        31217245,
        27600516,
        31530632,
        30410026,
        33392160,
        39617188,
        28514659,
        29632046,
        42069060,
        29437277,
        30779550,
        40684438,
        26375851,
        33717175,
        27862975,
        28467828,
        40466865,
        30833945,
        33691108,
        35561310,
    }
    wave5_ctxs = [c for c in registry["contexts"] if int(c["pmid"]) in wave5_pmids]
    assert {int(c["pmid"]) for c in wave5_ctxs} == wave5_pmids
    # 87 original arms + IFN split + deposited LTA arm - misplaced lung tumor (#1571).
    assert len(wave5_ctxs) == 88

    for ctx in wave5_ctxs:
        pmid = int(ctx["pmid"])
        valid_cids = {
            s["condition_id"]
            for s in overrides[pmid].get("ms_samples", [])
            if s.get("profiled", True) is not False
        }
        assert ctx["condition_id"] in valid_cids
        assert ctx.get("donor", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("specimen", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("acquisition", {"status": "unknown"})["status"] == "unknown"

    obs = pd.DataFrame(
        {
            "pmid": sorted(wave5_pmids),
            "evidence_row_id": [f"w5:{pmid}" for pmid in sorted(wave5_pmids)],
        }
    )
    cov = lineage_coverage(observations=obs).set_index("pmid")
    assert set(cov["lineage_status"]) == {"covered"}

    entities_by_id = {e["identity_id"]: e for e in registry["entities"]}
    nanaware = {
        f"nanaware_2025_{material}_class{mhc}"
        for material in ("islets_cytokines", "spleen_healthy")
        for mhc in (1, 2)
    }
    assert {c["condition_id"] for c in wave5_ctxs if c["pmid"] == 40684438} == nanaware
    assert {i for i in entities_by_id if i.startswith("origin:MSV000093843:")} == {
        f"origin:MSV000093843:{arm}" for arm in nanaware
    }
    expected_namespaces = {
        33691108: "PRIDE:PXD020620",
        42069060: "MassIVE:MSV000099922",
        40684438: "MassIVE:MSV000093843",
        40466865: "MassIVE:MSV000095860",
        24715725: "PRIDE:PXD009801",
        31530632: "PRIDE:PXD014804",
        39617188: "PRIDE:PXD069058",
        29632046: "PRIDE:PXD008500",
        29437277: "PRIDE:PXD004471",
    }
    for pmid, expected_ns in expected_namespaces.items():
        pmid_ctxs = [c for c in wave5_ctxs if int(c["pmid"]) == pmid]
        assert pmid_ctxs
        for ctx in pmid_ctxs:
            for oid in ctx["experimental_origin"]["ids"]:
                assert entities_by_id[oid]["namespace"] == expected_ns


def test_wave6_specimen_lineage_coverage():
    """#680 Wave 6: 34 primary non-human + human MS cohorts (92 profiled arms), zero
    fabricated donor/specimen/acquisition IDs, and verified PRIDE/MassIVE origins."""
    from hitlist.curation import load_pmid_overrides
    from hitlist.qc import lineage_coverage

    registry = load_lineage()
    overrides = load_pmid_overrides()
    wave6_pmids = {
        34428180,
        33789985,
        29115832,
        30084848,
        33460454,
        33901176,
        40505327,
        25428506,
        29615400,
        30573663,
        35318648,
        42809615,
        26495903,
        39147027,
        32265295,
        40051755,
        41534530,
        37759700,
        42273698,
        31219806,
        42735508,
        37828378,
        41540279,
        34561969,
        41315082,
        31998317,
        25892735,
        27452731,
        28011936,
        34433824,
        29789417,
        29769354,
        25880248,
        24714562,
    }
    wave6_ctxs = [c for c in registry["contexts"] if int(c["pmid"]) in wave6_pmids]
    assert {int(c["pmid"]) for c in wave6_ctxs} == wave6_pmids
    assert len(wave6_ctxs) == 92

    # Multi-cohort reanalysis PMID 32561536 (Erhard 2020) remains intentionally unlinked
    assert 32561536 not in {int(c["pmid"]) for c in registry["contexts"]}

    for ctx in wave6_ctxs:
        pmid = int(ctx["pmid"])
        valid_cids = {
            s["condition_id"]
            for s in overrides[pmid].get("ms_samples", [])
            if s.get("profiled", True) is not False
        }
        assert ctx["condition_id"] in valid_cids
        assert ctx.get("donor", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("specimen", {"status": "unknown"})["status"] == "unknown"
        assert ctx.get("acquisition", {"status": "unknown"})["status"] == "unknown"

    obs = pd.DataFrame(
        {
            "pmid": sorted(wave6_pmids),
            "evidence_row_id": [f"w6:{pmid}" for pmid in sorted(wave6_pmids)],
        }
    )
    cov = lineage_coverage(observations=obs).set_index("pmid")
    assert set(cov["lineage_status"]) == {"covered"}

    entities_by_id = {e["identity_id"]: e for e in registry["entities"]}
    expected_namespaces = {
        33789985: "PRIDE:PXD024053",
        29115832: "PRIDE:PXD008151",
        30084848: "PRIDE:PXD008733",
        33460454: "PRIDE:PXD020614",
        33901176: "PRIDE:PXD023954",
        30573663: "MassIVE:MSV000082570",
        35318648: "PRIDE:PXD025345",
        42809615: "PRIDE:PXD066780",
        39147027: "PRIDE:PXD047750",
        37759700: "PRIDE:PXD044235",
        42273698: "PRIDE:PXD041578",
        37828378: "PRIDE:PXD045025",
        41540279: "PRIDE:PXD058775",
        41315082: "MassIVE:MSV000096258",
        34433824: "PRIDE:PXD019466",
        29789417: "PRIDE:PXD009602",
        29769354: "PRIDE:PXD007679",
    }
    for pmid, expected_ns in expected_namespaces.items():
        pmid_ctxs = [c for c in wave6_ctxs if int(c["pmid"]) == pmid]
        assert pmid_ctxs
        for ctx in pmid_ctxs:
            for oid in ctx["experimental_origin"]["ids"]:
                assert entities_by_id[oid]["namespace"] == expected_ns
