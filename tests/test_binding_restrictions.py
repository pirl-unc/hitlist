"""Public IEDB binding snapshot and independent Table 6 checks for #1322."""

from pathlib import Path

import pandas as pd
import pytest

from hitlist import load_binding_dataset, prepare_affinity_training_data
from hitlist.model_training import qualify_binding_measurements
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_DR15 = [3805446, 3805462, 3805471, 3805480, 3805489]
_DR04 = [3805439, 3805455, 3805464, 3805473, 3805482]


def _source():
    # v12 and v13 agree on all 92 assays. Keep the varied Figure/Table
    # locators, including "Supplental", as supplied in the original CSV.
    path = Path(__file__).parent / "data/binding_restrictions_1322.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.index = df.assay_id.astype(int)
    return df.assign(
        source="iedb",
        pmid=29444872,
        reference_iri="http://www.iedb.org/reference/1032897",
        assay_iri="http://www.iedb.org/assay/" + df.assay_id,
        provenance_id="iedb:" + df.assay_id,
        assay_method="purified MHC/competitive/fluorescence",
        response_measured=df.measurement_units.map(
            {"nM": "half maximal inhibitory concentration (IC50)", "": "qualitative binding"}
        ),
        quantitative_value=pd.to_numeric(df.quantitative_measurement, errors="coerce"),
        mhc_species="Homo sapiens",
        mhc_class_reported=df.mhc_class,
        mhc_class_corrected=False,
        mhc_allele_set=df.mhc_restriction,
        allele_resolution="four_digit",
        has_ptm=False,
        is_binding_assay=True,
    )


def test_reconcile_all_restrictions_and_signed_values():
    raw = _source()
    raw["mhc_restriction"] = raw.mhc_restriction.astype("category")
    raw["serotype"] = pd.Categorical([""] * len(raw))
    before = raw.copy(deep=True)
    q = qualify_binding_measurements(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert q.index.equals(raw.index)
    assert q.reported_mhc_restriction.tolist() == raw.mhc_restriction.tolist()
    assert q.mhc_class_reported.tolist() == raw.mhc_class.tolist()
    assert q.mhc_class.eq("II").all()
    assert q.index[q.mhc_class_corrected].tolist() == _DR15
    assert q.loc[_DR15, "serotype"].eq("HLA-DR15").all()
    assert q.mhc_allele_set.tolist() == q.mhc_restriction.tolist()
    assert q.restriction_review_status.value_counts().to_dict() == {"": 82, "corrected": 10}
    for field in (
        "measurement_inequality",
        "quantitative_value",
        "qualitative_measurement",
        "measurement_units",
        "assay_location_in_reference",
    ):
        pd.testing.assert_series_equal(q[field], raw[field])
    control_ids = q.index.difference(_DR04 + _DR15)
    pd.testing.assert_frame_equal(
        q.loc[control_ids, raw.columns], raw.loc[control_ids], check_categorical=False
    )
    t6 = q[q.assay_location_in_reference.str.contains("Table 6")]
    assert len(t6) == 50 and len(q) - len(t6) == 42
    # Publication Table 6 in micromolar, excluding the reference column.
    # List only the exact values. The remaining cells are printed as >50.
    expected = {
        "01:01": [0.3, 39.8],
        "03:01": [28.5],
        "04:01": [36.3],
        "04:04": [39.1],
        "07:01": [],
        "09:01": [3.5, 42.0],
        "10:01": [7.3],
        "11:01": [],
        "11:04": [],
        "15:01": [5.8],
    }
    assert t6.standardized_unit.eq("nM").all()
    assert t6.binding_endpoint_family.eq("ic50").all()
    for allele, exact in expected.items():
        group = t6[t6.mhc_restriction == "HLA-DRB1*" + allele]
        assert group.epitope_id.nunique() == len(group) == 5
        signed = sorted(zip(group.normalized_inequality, group.standardized_value, strict=True))
        assert signed == [("=", round(v * 1000)) for v in exact] + [(">", 50000)] * (5 - len(exact))


@pytest.mark.parametrize("prequalified", [False, True])
def test_restrictions_precede_class_selection_and_handle_duplicate_indexes(prequalified):
    raw = _source().reset_index(drop=True)
    raw.index = [0] * len(raw)
    qualified = qualify_binding_measurements(raw) if prequalified else None
    ci = prepare_affinity_training_data(raw, mhc_class="I", prequalified=qualified)
    assert ci.accepted.empty
    assert len(ci.excluded) == 92
    moved = ci.excluded[ci.excluded.reported_mhc_restriction == "HLA-B*15:01"]
    assert len(moved) == 5 and moved.mhc_class.eq("II").all()
    assert moved.exclusion_reason.eq("mhc_class_mismatch").all()
    cii = prepare_affinity_training_data(raw, mhc_class="II", prequalified=qualified).accepted
    assert cii.assay_iri.nunique() == len(cii) == 51
    assert cii.allele.equals(cii.mhc_restriction)
    assert cii.allele.equals(cii.mhc_allele_set)
    assert cii.mhc_class.eq("II").all()
    assert cii.allele_completeness.eq("single_chain_class_ii_dr").all()
    for ids, reported, resolved in (
        (_DR15, "HLA-B*15:01", "HLA-DRB1*15:01"),
        (_DR04, "HLA-DRB1*04:02", "HLA-DRB1*04:01"),
    ):
        rows = cii[cii.assay_iri.isin(_source().loc[ids].assay_iri)]
        assert rows.reported_mhc_restriction.eq(reported).all()
        assert rows.allele.eq(resolved).all()
        assert rows.measurement_inequality.value_counts().to_dict() == {">": 4, "=": 1}
        assert rows.raw_measurement_inequality.tolist() == rows.measurement_inequality.tolist()


def test_scope_drift_and_upstream_correction():
    raw = _source().loc[[_DR15[0]] * 11].reset_index(drop=True)
    raw.loc[0, "assay_location_in_reference"] = "Figures 1, 4, and Table 6 and Supplemental Table 2"
    raw.loc[1, "assay_location_in_reference"] = "Table 60"
    raw.loc[2, "mhc_class"] = "II"
    raw.loc[3, "mhc_restriction"] = "HLA-A*02:01"
    raw.loc[4, "measurement_inequality"] = ">="
    raw.loc[5, "quantitative_value"] = 42
    raw.loc[6, "pmid"] = 999
    raw.loc[7, "reference_iri"] = "http://www.iedb.org/reference/1"
    raw.loc[8, "source"] = "other"
    raw.loc[9, "assay_iri"] = "http://www.iedb.org/assay/1"
    raw.loc[10, ["mhc_restriction", "mhc_class", "mhc_class_reported"]] = [
        "HLA-DRB1*15:01",
        "II",
        "II",
    ]
    q = qualify_binding_measurements(raw)
    assert q.loc[0, "restriction_review_status"] == "corrected"
    assert q.loc[1:6, "restriction_review_status"].eq("comparison_mismatch").all()
    assert q.loc[7:9, "restriction_review_status"].eq("").all()
    assert q.loc[1:9, "mhc_restriction"].equals(raw.loc[1:9, "mhc_restriction"])
    assert q.loc[10, "restriction_review_status"] == "upstream_corrected"
    assert q.loc[10, "reported_mhc_restriction"] == q.loc[10, "mhc_allele_set"] == "HLA-DRB1*15:01"
    assert not q.loc[10, "mhc_class_corrected"]
    q.loc[0, "normalized_inequality"] = "<"
    sel = prepare_affinity_training_data(q, prequalified=q)
    assert sel.excluded.exclusion_reason.tolist() == ["restriction_review_mismatch"] * 7
    assert sel.accepted.restriction_review_status.tolist() == ["", "", "", "upstream_corrected"]


@pytest.mark.parametrize("cls", ["I", "II"])
def test_dataset_and_joint_split_see_the_reviewed_class(tmp_path, cls):
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    path = bundle / "binding.parquet"
    panel = _source().reset_index(drop=True)
    pd.concat([pd.read_parquet(path), panel], ignore_index=True).to_parquet(path, index=False)
    narrow = load_binding_dataset(bundle=bundle, mhc_class=cls, species="Homo sapiens")
    picked = narrow[narrow.pmid == 29444872]
    assert len(picked) == (92 if cls == "II" else 0)
    assert picked.allele.str.startswith("HLA-DRB1*").all()

    export_training_corpus(
        tmp_path / "out",
        bundle_dir=bundle,
        processing_assays_file=pa,
        quantitative_ms_file=qms,
        mhc_class=cls,
        split_fractions=(0.05, 0.05, 0.90),
    )
    affinity = pd.read_parquet(tmp_path / "out/binding_affinity.parquet")
    facts = affinity[affinity.pmid == 29444872]
    if cls == "I":
        assert facts.empty
        return
    assert len(facts) == 51 and facts.split_partition.eq("test").all()
    assert facts.mhc_class.eq("II").all()
    assert facts.mhc_allele_set.tolist() == facts.allele.tolist()
    assert facts.restriction_review_status.eq("corrected").sum() == 10
    assert facts.reported_mhc_restriction.eq("HLA-B*15:01").sum() == 5
