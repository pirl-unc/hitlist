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
