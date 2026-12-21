"""Review source typing separately from the target and measurement (#1330)."""

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from hitlist import load_binding_dataset, prepare_affinity_training_data
from hitlist.model_training import qualify_binding_measurements
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_COLUMNS = {
    "HLA-DR1": ("HLA-DRB1*01:01", ""),
    "HLA-DR3": ("HLA-DRB1*03:01", "DRB3"),
    "HLA-DR7": ("HLA-DRB1*07:01", "DRB4"),
    "HLA-DR13": ("HLA-DRB1*13:02", "DRB3"),
}
_UPPER = [1356270, 1356327, 1356329, 1356330, 1356331, 1356334, 1356335]
_POINTS = [1356328, 1356351]


def _source():
    # Indexed publication text in micromolar, aligned to IEDB IDs. The CSV
    # retains only the > signs. A common test peptide ensures a sequence
    # alone cannot transfer the typed source between assays.
    path = Path(__file__).parent / "data/binding_restrictions_1330.csv"
    records = []
    for row in pd.read_csv(path, dtype=str).to_dict("records"):
        for label in _COLUMNS:
            token = row[label + "_uM"]
            records.append(
                (
                    int(row[label + "_id"]),
                    label,
                    row["locator"],
                    ">" if token.startswith(">") else "",
                    float(Decimal(token.lstrip("<>")) * 1000),
                )
            )
    df = pd.DataFrame(
        records,
        columns=[
            "id",
            "mhc_restriction",
            "assay_location_in_reference",
            "measurement_inequality",
            "quantitative_value",
        ],
    ).set_index("id")
    return df.assign(
        source="iedb",
        pmid=15915462,
        reference_iri="http://www.iedb.org/reference/1003504",
        assay_iri="http://www.iedb.org/assay/" + df.index.astype(str),
        provenance_id="iedb:" + df.index.astype(str),
        peptide="AAAAAAAAAAAAAAA",
        has_ptm=False,
        mhc_class="II",
        mhc_species="Homo sapiens",
        mhc_allele_set="",
        mhc_allele_provenance="unmatched",
        mhc_allele_set_size=0,
        allele_resolution="serological",
        assay_method="purified MHC/competitive/fluorescence",
        response_measured="half maximal inhibitory concentration (IC50)",
        measurement_units="nM",
        is_binding_assay=True,
    )


def test_table_columns_source_loci_and_detector():
    raw = _source()
    before = raw.copy()
    q = qualify_binding_measurements(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert q.assay_iri.nunique() == len(q) == 308
    assert q.restriction_review_status.value_counts().to_dict() == {
        "source_supported": 77,
        "source_typing_only": 231,
    }
    assert q.reported_mhc_restriction.equals(raw.mhc_restriction)
    assert q.assay_method.equals(raw.assay_method)
    assert q.method_review_status.eq("source_detector_conflict_study_scope").all()
    assert q.reviewed_detector.eq("colorimetric_absorbance").all()
    assert q.assay_calibration_group.eq(
        "purified_mhc_competitive_absorbance_ic50_pmid_15915462"
    ).all()
    for label, (typed, secondary) in _COLUMNS.items():
        group = q[q.reported_mhc_restriction == label]
        assert len(group) == 77 and group.restriction_source_allele.eq(typed).all()
        assert group.possible_secondary_drb_locus.eq(secondary).all()
        assert group.mhc_restriction.eq(label if secondary else typed).all()
        assert group.mhc_allele_set.eq("" if secondary else typed).all()
        assert group.mhc_allele_set_size.eq(0 if secondary else 1).all()
        expected = "unmatched" if secondary else "sample_serotype_match"
        assert group.mhc_allele_provenance.eq(expected).all()
    assert q.measurement_inequality.equals(raw.measurement_inequality)
    assert q.standardized_value.tolist() == raw.quantitative_value.tolist()
    assert q.normalized_inequality.tolist() == raw.measurement_inequality.tolist()
    for table, count, lower in [("Tables 3", 128, 79), ("Tables 4", 180, 131)]:
        rows = q[q.assay_location_in_reference.str.contains(table)]
        assert len(rows) == count and rows.normalized_inequality.eq(">").sum() == lower
    assert set(q.index[q.provider_measurement_inequality == "<"]) == set(_UPPER)
    assert q.loc[_UPPER, "operator_review_status"].eq("provider_only").all()
    assert q.loc[_POINTS, "operator_review_status"].eq("control").all()
    assert q.loc[_POINTS, "provider_measurement_inequality"].eq("").all()
    assert q.loc[_POINTS, "standardized_value"].tolist() == [50, 500]
    assert q.loc[_UPPER + _POINTS, "measurement_relation"].eq("unreported").all()


@pytest.mark.parametrize("prequalified", [False, True])
def test_class_ii_admission_preserves_missing_and_bound_operators(prequalified):
    raw = _source()
    prepared = qualify_binding_measurements(raw) if prequalified else None
    sel = prepare_affinity_training_data(raw, mhc_class="II", prequalified=prepared)
    assert len(sel.accepted) == 77 and len(sel.excluded) == 231
    assert sel.excluded.exclusion_reason.eq("unresolved_allele_restriction").all()
    assert sel.excluded.restriction_review_status.eq("source_typing_only").all()
    assert sel.excluded.provider_measurement_inequality.eq("<").sum() == 7
    assert sel.accepted.allele.eq("HLA-DRB1*01:01").all()
    assert sel.accepted.reported_mhc_restriction.eq("HLA-DR1").all()
    assert sel.accepted.measurement_relation.value_counts().to_dict() == {
        "lower_bound": 52,
        "unreported": 25,
    }
    assert (
        len(
            prepare_affinity_training_data(
                raw, prequalified=prepared, blank_inequality_policy="exclude"
            ).accepted
        )
        == 52
    )
    assert prepare_affinity_training_data(
        raw, prequalified=prepared, allow_censored=False
    ).accepted.empty
    assert prepare_affinity_training_data(raw, prequalified=prepared, mhc_class="I").accepted.empty


def test_review_does_not_expand_a_serotype_or_trust_a_stale_measurement():
    raw = _source().loc[[1356328] * 10].reset_index(drop=True)
    raw.loc[1, "assay_iri"] = "http://www.iedb.org/assay/1"
    raw.loc[2, "reference_iri"] = "http://www.iedb.org/reference/2"
    raw.loc[3, "source"] = "other"
    raw.loc[4, "measurement_inequality"] = "="
    raw.loc[5, "quantitative_value"] = 500
    raw.loc[6, "assay_location_in_reference"] = "Tables 30 and 5"
    raw.loc[7, "assay_method"] = "other"
    raw.loc[8, "mhc_restriction"] = "HLA-DRB1*01:01"
    raw.loc[9, "response_measured"] = "dissociation constant KD"
    raw.index = [0] * len(raw)
    q = qualify_binding_measurements(raw)
    assert q.restriction_review_status.tolist() == [
        "source_supported",
        "",
        "",
        "",
        *["comparison_mismatch"] * 4,
        "upstream_corrected",
        "comparison_mismatch",
    ]
    assert q.restriction_source_allele.iloc[1:8].eq("").all()
    assert q.mhc_restriction.iloc[1:8].eq("HLA-DR1").all()
    assert q.method_review_status.iloc[[2, 3]].eq("not_source_reviewed").all()
    assert q.method_review_status.iloc[[7, 9]].eq("upstream_tag_changed_requires_rereview").all()
    assert q.reviewed_detector.iloc[[2, 3, 7, 9]].eq("").all()
    q.iloc[0, q.columns.get_loc("standardized_value")] = 51
    sel = prepare_affinity_training_data(q, prequalified=q)
    assert sel.accepted.restriction_review_status.tolist() == ["upstream_corrected"]


def test_clean_class_ii_loader_and_new_fact_table(tmp_path):
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    source = _source()
    source.to_parquet(bundle / "binding.parquet", index=False)
    narrow = load_binding_dataset(bundle, mhc_class="II")
    assert len(narrow) == 77 and narrow.allele.eq("HLA-DRB1*01:01").all()
    assert len(load_binding_dataset(bundle, mhc_class="II", clean=False)) == 308
    export_training_corpus(
        tmp_path / "out",
        bundle_dir=bundle,
        processing_assays_file=pa,
        quantitative_ms_file=qms,
        mhc_class="II",
    )
    facts = pd.read_parquet(tmp_path / "out/binding_affinity.parquet")
    assert facts.assay_iri.nunique() == len(facts) == 77
    assert facts.split_partition.nunique() == 1
    assert facts.mhc_allele_set.eq("HLA-DRB1*01:01").all()
    assert facts.restriction_source_allele.eq("HLA-DRB1*01:01").all()
    assert facts.raw_measurement_inequality.tolist() == facts.measurement_inequality.tolist()
    assert facts.reviewed_detector.eq("colorimetric_absorbance").all()
