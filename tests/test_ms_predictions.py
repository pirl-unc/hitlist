"""Independent source controls for sample-level MS prediction evidence."""

from pathlib import Path

import pandas as pd
import pytest

from hitlist import ms_predictions
from hitlist.model_training import prepare_ms_training_data
from hitlist.ms_predictions import expand_ms_prediction_evidence, load_ms_prediction_evidence
from hitlist.scanner import scan_partitioned_tables

_FIXTURE = Path(__file__).parent / "data/iedb_prediction_controls.csv"


@pytest.fixture(scope="module")
def facts():
    table = scan_partitioned_tables("iedb", _FIXTURE, chunk_size=3)[0]
    frame = table.to_pandas()
    frame["provenance_id"] = "iedb:" + frame.assay_iri
    return frame


@pytest.fixture(scope="module")
def reviews(facts):
    return expand_ms_prediction_evidence(facts)


def _assay(frame, number):
    return frame[frame.assay_iri.eq(f"http://www.iedb.org/assay/{number}")]


def test_archived_review_counts_and_membership_grain():
    # Verify source-wide conservation without a download or a rebuilt MS corpus.
    study = ms_predictions._reviews()[35494241]
    raw = ms_predictions._table(study["assays"], "assay_iri")
    df = pd.DataFrame.from_dict(raw, orient="index")
    df["assay_iri"] = df.index
    df["pmid"] = 35494241
    for field in ("source", "reference_iri", "mhc_class", "mhc_species"):
        df[field] = study[field]
    view = expand_ms_prediction_evidence(df)
    assert len(df) == view.assay_iri.nunique() == 3957
    assert view.drop_duplicates("assay_iri").match_status.value_counts().to_dict() == {
        "site_matched": 3734,
        "ambiguous_base": 18,
        "base_only": 205,
    }
    assert not view.duplicated(["assay_iri", "source_sample", "prediction_id"]).any()
    assert view.sample_prediction.notna().equals(view.sample_compatibility.eq("listed"))
    assert (
        view.loc[view.prediction_id.notna()]
        .groupby("prediction_id")
        .predicted_molecule.nunique()
        .eq(1)
        .all()
    )
    paired = view[view.matches_reported_chain.fillna(False)]
    assert paired.assay_iri.nunique() == 557 and paired.observation_row.nunique() == 517
    assert len(paired.drop_duplicates(["observation_row", "source_sample"])) == 710
    listed = paired.dropna(subset=["sample_prediction"])
    for prefix, n_assays, n_listed_assays in [("HLA-DPA", 397, 320), ("HLA-DQA", 160, 36)]:
        assert (
            paired[paired.reported_mhc_name_raw.str.startswith(prefix)].assay_iri.nunique()
            == n_assays
        )
        assert (
            listed[listed.reported_mhc_name_raw.str.startswith(prefix)].assay_iri.nunique()
            == n_listed_assays
        )
    assert listed.apply(
        lambda r: r.prediction_raw in r.predictor_list_raw.split(", "), axis=1
    ).all()
    assert (
        paired.groupby("assay_iri").sample_compatibility.apply(
            lambda x: (x != "missing_chain").any()
        )
    ).all()


def test_single_prediction_and_provenance(reviews):
    (row,) = _assay(reviews, 21531059).itertuples()
    assert row.reported_mhc_name_raw == row.mhc_restriction == "HLA-DPA1*01:03"
    assert row.prediction_raw == "DPA1_01_03__DPB1_02_01"
    assert row.predicted_molecule == row.sample_prediction == "HLA-DPA1*01:03/DPB1*02:01"
    assert row.prediction_method == "MixMHC2pred v1.2"
    assert row.source_sample == "BP455_HLA-II" and row.source_relation == "same_name"
    assert row.matches_reported_chain and row.is_predicted_restriction
    assert (row.typing_row, row.observation_row, row.prediction_row) == (26, 1010, 1215)
    assert row.typing_sheet == "Multiallelic samples"
    # Racle, Supplementary Table 1, printed p. 24. No DQA1*02:01 or DQA1*03:03.
    assert set(row.typing_raw.split(", ")) == {
        "DRB1_10_01",
        "DRB1_13_01",
        "DRB3_01_01",
        "DPA1_01_03",
        "DPB1_02_01",
        "DQA1_01_05",
        "DQA1_01_10",
        "DQB1_05_01",
        "DQB1_06_03",
    }


def test_shared_source_checks_are_local_to_the_published_sample(reviews):
    first = _assay(reviews, 21530925)
    second = _assay(reviews, 21530472)
    for cells, n_samples, n_calls, s2, s3 in [(first, 2, 2, 887, 646), (second, 3, 3, 456, 844)]:
        assert cells.observation_row.eq(s2).all() and cells.prediction_row.eq(s3).all()
        assert cells.source_sample.nunique() == n_samples
        assert cells.prediction_id.nunique() == n_calls
        assert len(cells) == n_samples * n_calls
        assert cells.cell_name.eq("BP455 cell (B cell)").all()
        bp = cells[cells.source_relation.eq("same_name")]
        assert bp[bp.matches_reported_chain].sample_compatibility.item() == "missing_chain"
        assert bp[bp.matches_reported_chain].sample_prediction.isna().all()
        assert bp.sample_prediction.dropna().tolist() == ["HLA-DRB1*10:01"]
    gd = first[first.source_sample.eq("GD149_HLA-II") & first.matches_reported_chain]
    assert gd.sample_prediction.item() == "HLA-DQA1*02:01/DQB1*02:02"
    assert gd.source_relation.item() == "other_source"
    ra = second[second.source_sample.eq("RA957_HLA-II") & second.matches_reported_chain]
    assert (
        ra.sample_compatibility.item() == "typed_not_listed" and ra.sample_prediction.isna().all()
    )
    # A three-chain name in GD149's S1 list cannot resolve this two-chain call.
    dp = second[
        second.source_sample.eq("GD149_HLA-II") & second.prediction_raw.str.startswith("DP")
    ]
    assert dp.sample_compatibility.item() == "typed_not_listed"
    assert set(second.prediction_id) == set(_assay(reviews, 21530471).prediction_id)


def test_same_alpha_two_predictions_and_other_modifications(reviews):
    pairs = _assay(reviews, 21532489)
    assert pairs.matches_reported_chain.all() and len(pairs) == 4
    assert pairs.dropna(subset=["sample_prediction"]).set_index(
        "source_sample"
    ).sample_prediction.to_dict() == {
        "3865DM_HLA-II": "HLA-DPA1*01:03/DPB1*20:01",
        "TIL3_HLA-II": "HLA-DPA1*01:03/DPB1*03:01",
    }
    assert pairs.source_form.eq("GRRKSRQGsLAMEELK").all()
    assert pairs.prediction_row.eq(469).all()
    (modified,) = _assay(reviews, 21533166).itertuples()
    assert modified.peptide_modifications == "MULT:M3;MULT:T15"
    assert modified.source_modified_sequence == "_AGM(ox)SPWAPQVPVSPT(ph)PP_"
    assert modified.source_form == "AGMSPWAPQVPVSPtPP"
    (conflict,) = _assay(reviews, 21533048).itertuples()
    assert conflict.cell_name.startswith("CM467 ") and conflict.source_sample == "CM647_HLA-II"
    assert conflict.source_relation == "name_conflict"


def test_weak_matches_have_no_source_or_assignment(reviews):
    for number, status in [(21533338, "base_only"), (21530382, "ambiguous_base")]:
        row = _assay(reviews, number)
        assert row.match_status.item() == status
        assert (
            row[
                [
                    "source_sample",
                    "observation_row",
                    "prediction_row",
                    "sample_prediction",
                    "prediction_id",
                    "predicted_molecule",
                ]
            ]
            .isna()
            .all()
            .all()
        )
    mono = _assay(reviews, 21529992)
    assert mono.sample_compatibility.item() == "no_prediction"
    assert mono.typing_sheet.item() == "Monoallelic samples"
    assert mono.source_sample.item() == "DRB10405" and mono.prediction_id.isna().all()


def test_require_matched_source_and_sites(facts):
    control = _assay(facts, 21531059)
    bad = pd.concat(
        [
            control.assign(**{field: value})
            for field, value in [
                ("source", "cedar"),
                ("pmid", 1),
                ("assay_iri", "other"),
                ("reference_iri", "other"),
                ("peptide", "OTHER"),
                ("peptide_modifications", "PHOS:S3"),
                ("cell_name", "GD149"),
                ("mhc_restriction", "HLA-DPA1*02:01"),
                ("reported_mhc_name_raw", "HLA class II"),
                ("assay_method", "other"),
                ("qualitative_measurement", "Negative"),
                ("assay_location_in_reference", "Table S2"),
                ("mhc_restriction_evidence_code", None),
                ("mhc_class", "I"),
                ("mhc_species", "Mus musculus"),
            ]
        ]
    )
    assert expand_ms_prediction_evidence(bad).empty
    assert expand_ms_prediction_evidence(control.drop(columns="peptide_modifications")).empty
    assert expand_ms_prediction_evidence(control.assign(is_predicted_restriction=False)).empty
    assert expand_ms_prediction_evidence(control.assign(restriction_evidence="experimental")).empty
    with pytest.raises(ValueError, match="checksum"):
        ms_predictions._table(
            {"file": "ms_prediction_samples_35494241.csv", "sha256": "bad"}, "source_sample"
        )
    with pytest.raises(ValueError, match="molecule"):
        ms_predictions._molecule("DPA1_01_03__DQB1_02_01")


def test_no_training_inflation_or_genotype_rewrite(facts, reviews, tmp_path):
    archive = facts.drop(columns=["reported_mhc_name_raw", "cell_name"]).assign(
        sample_id="parent",
        split_partition="train",
        mhc_allele_set="",
        mhc_allele_provenance="unmatched",
    )
    saved = archive.copy(deep=True)
    path = tmp_path / "mhc_ligand_ms_observations.parquet"
    archive.to_parquet(path, index=False)
    loaded = load_ms_prediction_evidence(bundle=tmp_path, pmid=35494241)
    assert load_ms_prediction_evidence(bundle=tmp_path, pmid=1).empty
    repeated = pd.concat([archive, archive]).assign(reported_mhc_name_raw=pd.NA)
    expanded = expand_ms_prediction_evidence(repeated)
    pd.testing.assert_frame_equal(archive, saved)
    assert loaded.assay_iri.nunique() == len(facts) == 15
    assert len(loaded) == len(expanded) == len(reviews)
    assert loaded.split_partition.eq("train").all() and loaded.sample_id.eq("parent").all()
    assert not loaded.training_eligible.any()
    assert not loaded.duplicated(["assay_iri", "source_sample", "prediction_id"]).any()
    assert not {"mhc_allele_set", "host_mhc_types"} & set(expanded)
    assert set(_assay(loaded, 21532241).reported_mhc_name_raw) == {"HLA class II"}
    keys = [
        "assay_iri",
        "source_sample",
        "prediction_id",
        "sample_prediction",
        "sample_compatibility",
    ]
    for table in (reviews, expanded):
        pd.testing.assert_frame_equal(table[keys], loaded[keys], check_dtype=False)
    selection = prepare_ms_training_data(
        loaded,
        allow_modified_peptides=True,
        allow_predicted_restrictions=True,
        allow_unpaired_class_ii_chains=True,
    )
    assert selection.accepted.empty and selection.excluded.empty


def test_source_grain_and_acquisition_scope():
    discovery = ms_predictions.load_ms_source_memberships(35494241)
    assert discovery.role.eq("discovery").all() and not discovery.training_eligible.any()
    assert len(discovery) == 4868 and discovery.source_sample.nunique() == 59
    assert discovery.observation_row.nunique() == discovery.source_form.nunique() == 3717
    assert discovery.source_form.str.upper().nunique() == 3670
    assert discovery.groupby("observation_row").size().gt(1).sum() == 559
    assert discovery.groupby("observation_row").source_pep.nunique().eq(1).all()
    assert discovery.typing_row.notna().all()
    assert not discovery.duplicated(["observation_row", "source_sample"]).any()
    assert not discovery.below_delta_min.any()
    assert set(discovery.original_project) == {"PXD012308", "MSV000083991"}
    assert discovery.reanalysis_software.eq("MaxQuant 1.5.5.1 / Andromeda").all()
    assert discovery.source_localization_probability.gt(0.75).all()
    assert discovery.source_pep.min() == 9.7395e-82
    assert discovery.drop_duplicates("observation_row").source_pep.gt(0.05).sum() == 2741

    (bp,) = discovery.loc[discovery.observation_row.eq(1010)].itertuples()
    assert bp.source_sample == "BP455_HLA-II" and bp.typing_row == 26
    assert bp.capture_scope == "pan-HLA-II" and bp.capture_clone == "IVA12"
    assert bp.capture_catalog == "HB-145" and bp.original_pmid == 31611696
    assert bp.instrument == "Q Exactive" and bp.instrument_scope == "arm_inventory"
    assert bp.peptide_fdr_pct == 5 and bp.localization_exclusive_min == 0.75
    assert (bp.source_score, bp.source_delta_score) == (58.592, 25.646)
    assert (bp.source_pep, bp.source_localization_probability) == (0.056611, 0.77888)

    arms = discovery.drop_duplicates("source_sample").set_index("source_sample")
    assert arms.loc["CD165_HLA-DR", "capture_clone"] == "LB3.1"
    assert arms.loc["CD165_HLA-II", "capture_clone"] == "IVA12"
    assert arms.loc["DRB10405", "instrument_scope"] == "project"
    assert arms.loc["DRB10405", "project_alias"] == "PXD014293"
    assert pd.isna(arms.loc["DRB10405", "capture_clone"])
    # Verified cross-study alias (#1672) and PRIDE raw recovery (#1674):
    assert arms.loc["CM647_HLA-DR", "capture_clone"] == "LB3.1"
    assert arms.loc["CM647_HLA-II", "capture_clone"] == "IVA12"
    assert arms.loc["CM647_HLA-DR", "instrument"] == "Q Exactive"
    assert arms.loc["CM647_HLA-II", "instrument"] == "Q Exactive"
    assert arms.loc["CM647_HLA-DR", "canonical_individual"] == "CM467"
    assert arms.loc["CM647_HLA-II", "canonical_individual"] == "CM467"
    assert (
        arms.loc["CM647_HLA-DR", "inventory_audit_status"]
        == arms.loc["CM647_HLA-II", "inventory_audit_status"]
        == "sdrf_individual_alias_verified"
    )
    assert arms.loc["3947GA_HLA-DR", "capture_scope"] == "HLA-DR"
    assert arms.loc["3947GA_HLA-DR", "capture_clone"] == "LB3.1"
    assert arms.loc["3947GA_HLA-DR", "instrument"] == "Q Exactive"
    assert arms.loc["3947GA_HLA-DR", "canonical_individual"] == "3947-GA"
    assert (
        arms.loc["3947GA_HLA-DR", "inventory_audit_status"] == "pride_raw_verified_sdrf_misassigned"
    )
    assert arms.loc["3947GA_HLA-II", "instrument"] == "Q Exactive"
    assert arms.loc["3971ORA_HLA-DR", "capture_clone"] == "LB3.1"
    assert arms.loc["3971ORA_HLA-DR", "canonical_individual"] == "3971-ORA"
    assert (
        arms.loc["3971ORA_HLA-DR", "inventory_audit_status"] == "dr_only_in_reanalysis_pan_unused"
    )
    assert "3971ORA_HLA-II" not in arms.index
    assert discovery.typing_status.eq("resolved").all()
    assert discovery.delta_cutoff_status.eq("meets_stated_cutoff").all()


def test_validation_labels_stay_in_their_own_sheet(reviews):
    discovery = ms_predictions.load_ms_source_memberships(35494241)
    external = ms_predictions.load_ms_source_memberships(35494241, role="validation")
    assert len(external) == 159 and external.source_sample.nunique() == 7
    assert external.observation_row.nunique() == 136
    assert external.original_project.eq("PXD004746").all()
    assert external.instrument.eq("LTQ Orbitrap Elite").all()
    assert external.original_pmid.eq(28329770).all()
    assert external[external.below_delta_min].observation_row.nunique() == 14
    assert external.delta_cutoff_status.eq("below_stated_cutoff").equals(external.below_delta_min)
    assert external.typing_row.isna().equals(external.source_sample.str.startswith("MCL034_rep"))
    assert external.typing_status.eq("duplicate_label_hold").equals(
        external.source_sample.str.startswith("MCL034_rep")
    )
    assert external.loc[external.source_sample.eq("MCL034_rep1"), "observation_row"].nunique() == 15
    assert external.loc[external.source_sample.eq("MCL034_rep2"), "observation_row"].nunique() == 15
    shared = set(external.source_form.str.upper()) & set(discovery.source_form.str.upper())
    assert len(shared) == 8
    assert reviews.role.dropna().eq("discovery").all()
    with pytest.raises(ValueError, match="discovery or validation"):
        ms_predictions.load_ms_source_memberships(35494241, role="all")


def test_solleder_predictor_catalog_and_grouped_token_audit_1671():
    """All 33 S3 alleles are supported in MixMHC2pred v1.2, without relaxing S1 listing (#1671)."""
    study = ms_predictions._reviews()[35494241]
    raw = ms_predictions._table(study["assays"], "assay_iri")
    df = pd.DataFrame.from_dict(raw, orient="index")
    df["assay_iri"] = df.index
    df["pmid"] = 35494241
    for field in ("source", "reference_iri", "mhc_class", "mhc_species"):
        df[field] = study[field]
    view = expand_ms_prediction_evidence(df)

    # Every S3 call (including the 201 paired typed_not_listed assays) is in
    # MixMHC2pred v1.2 Alleles_list.txt, while sample_prediction stays strict.
    with_pred = view[view.prediction_id.notna()]
    assert with_pred.predictor_catalog_supported.all()
    paired = view[view.matches_reported_chain.fillna(False)]
    unlisted_iris = set(paired.assay_iri) - set(
        paired[paired.sample_compatibility.eq("listed")].assay_iri
    )
    assert len(unlisted_iris) == 201
    unlisted = paired[
        paired.assay_iri.isin(unlisted_iris) & paired.sample_compatibility.eq("typed_not_listed")
    ]
    assert unlisted.predictor_catalog_supported.all()
    assert unlisted.sample_prediction.isna().all()
    # The 16 DPA1_01_03__DPB1_03_01 rows on 3808HMC_HLA-II / GD149_HLA-II carry
    # the 3-chain token in S1 without splitting it into assumed heterodimers.
    grouped = unlisted[unlisted.s1_grouped_token_match.fillna(False)]
    assert len(grouped) == 16
    assert set(grouped.prediction_raw) == {"DPA1_01_03__DPB1_03_01"}
    assert set(grouped.source_sample) == {"3808HMC_HLA-II", "GD149_HLA-II"}
    # Control assay 21533094 (3830NJF_HLA-II, S1 row 7, S2 row 2906, S3 row 1431)
    ctrl = _assay(view, 21533094)
    assert len(ctrl) == 1
    assert ctrl.source_sample.item() == "3830NJF_HLA-II"
    assert ctrl.prediction_raw.item() == "DQA1_03_01__DQB1_03_01"
    assert ctrl.sample_compatibility.item() == "typed_not_listed"
    assert bool(ctrl.predictor_catalog_supported.item()) is True
    assert bool(ctrl.s1_grouped_token_match.item()) is False
    assert ctrl.sample_prediction.isna().all()


def test_solleder_terminal_acetylation_mismatch_reason_1676():
    """All 15 Abelin-origin (ac) forms keep S2 confidence separate and flag the omission (#1676)."""
    study = ms_predictions._reviews()[35494241]
    raw = ms_predictions._table(study["assays"], "assay_iri")
    df = pd.DataFrame.from_dict(raw, orient="index")
    df["assay_iri"] = df.index
    df["pmid"] = 35494241
    for field in ("source", "reference_iri", "mhc_class", "mhc_species"):
        df[field] = study[field]
    view = expand_ms_prediction_evidence(df)
    mismatch = view[view.material_mismatch_reason.notna()]
    assert mismatch.assay_iri.nunique() == 15
    assert mismatch.material_mismatch_reason.eq("unrepresented_protein_nterm_acetylation").all()
    assert (~mismatch.material_match).all()
    assert mismatch.source_pep.notna().all()
    expected_ids = {f"http://www.iedb.org/assay/{n}" for n in study["terminal_acetylation_holds"]}
    assert set(mismatch.assay_iri) == expected_ids
    # Every full material match has null material_mismatch_reason.
    assert view[view.material_match].material_mismatch_reason.isna().all()


def test_full_material_required_for_direct_confidence():
    study = ms_predictions._reviews()[35494241]
    raw = ms_predictions._table(study["assays"], "assay_iri")
    frame = pd.DataFrame.from_dict(raw, orient="index")
    frame["assay_iri"] = frame.index
    frame["pmid"] = "35494241"
    for field in ("source", "reference_iri", "mhc_class", "mhc_species"):
        frame[field] = study[field]
    ms_predictions.attach_ms_confidence(frame)
    expected = frame.match_status.eq("site_matched") & ~frame.source_modified_sequence.str.contains(
        "(ac)", regex=False
    )
    assert expected.sum() == 3719
    assert frame.ms_pep.notna().equals(expected)
    assert frame.ms_localization_probability.notna().equals(expected)
    assert frame.ms_id_evidence.eq("msms").equals(expected)
    assert frame.ms_confidence_source.ne("").equals(expected)
    acetyl = _assay(frame, 21530796)
    assert acetyl.ms_pep.isna().all()
    source = expand_ms_prediction_evidence(acetyl)
    assert source.source_pep.notna().all() and not source.material_match.any()


def test_confidence_projection_and_duplicate_indices(facts, tmp_path):
    from hitlist.dataset import dataset_snapshot
    from hitlist.observations import load_ms_observations

    bp = _assay(facts, 21531059).drop(columns="reported_mhc_name_raw")
    records = pd.concat(
        [bp, bp.assign(cell_name="other"), bp.assign(peptide_modifications="PHOS:S3"), bp]
    )
    records["ms_id_evidence"] = records.ms_id_evidence.astype("category")
    records.to_parquet(tmp_path / "mhc_ligand_ms_observations.parquet", index=False)
    with dataset_snapshot(directory=tmp_path):
        narrow = load_ms_observations(columns=["ms_localization_probability"])
        assert list(narrow) == ["ms_localization_probability"]
        assert narrow.ms_localization_probability.dropna().tolist() == [0.77888, 0.77888]
    for _ in range(2):
        ms_predictions.attach_ms_confidence(records)
        assert records.ms_pep.notna().tolist() == [True, False, False, True]
        assert records.ms_pep.dropna().eq(0.056611).all()
        assert records.ms_confidence_source.iloc[0] == "35494241:S2:discovery:1010"
        assert records.ms_qvalue.isna().all() and records.ms_confidence_tier.eq("unreported").all()


def test_stored_and_fresh_acquisition_agree():
    from hitlist.export import generate_ms_samples_table
    from hitlist.ms_capture import scope_sample_captures

    samples = generate_ms_samples_table()
    fresh = samples[samples.pmid.eq(35494241)].iloc[0]
    assert fresh.search_engine == "MaxQuant;Andromeda"
    assert "S/T/Y:Phosphorylation" in fresh.search_modifications
    assert fresh.fdr_level == "peptide" and fresh.fdr_min_pct == fresh.fdr_max_pct == 5
    assert fresh.instrument == fresh.ip_antibody == fresh.proteomics_accessions == ""
    stale = {
        "instrument": "LTQ Orbitrap Elite",
        "instrument_type": "Orbitrap",
        "instrument_family": "orbitrap",
        "ms1_resolution_tier": "high_res",
        "ip_antibody": "anti-FLAG",
        "proteomics_accessions": "PXD004746",
        "search_mode": "hybrid",
        "search_engine": "SEQUEST;PEAKS;MaxQuant",
        "search_engine_family": "mixed",
        "search_modifications": "M:Oxidation;N-term:Acetylation",
        "fdr_level": "unknown",
    }
    old = pd.DataFrame([stale, stale]).astype("category").assign(pmid=[35494241, 1])
    scope_sample_captures(old)
    for name, value in stale.items():
        assert old[name].tolist() == [fresh[name], value]
