"""Panel membership never substitutes for a verified measurement (#1646)."""

import pandas as pd
import pytest

from hitlist import prepare_affinity_training_data, prepare_stability_training_data
from hitlist.binding_panels import PANEL_REVIEW_COLUMNS, _panel_reviews
from hitlist.model_training import qualify_binding_measurements


def _inputs():
    # Round-trip every expected deposit, without copying any review result.
    rows = _panel_reviews()
    fields = [
        "pmid",
        "reference_iri",
        "epitope_iri",
        "peptide",
        "peptide_modifications",
        "mhc_class",
        "mhc_restriction",
        "source",
        "assay_method",
        "response_measured",
        "assay_location_in_reference",
        "measurement_units",
        "measurement_inequality",
        "qualitative_measurement",
        "quantitative_measurement",
    ]
    df = rows[fields].copy()
    df["assay_iri"] = rows.index
    df["quantitative_value"] = pd.to_numeric(df.quantitative_measurement, errors="coerce")
    df["has_ptm"] = df.peptide_modifications.ne("")
    df.index = rows.assay_id.astype(int)
    return df


def test_panel_inventory_and_publication_context():
    df = _inputs()
    q = qualify_binding_measurements(df)
    pd.testing.assert_frame_equal(q[df.columns], df)
    assert len(q) == q.assay_iri.nunique() == 666
    assert q.is_short_class_ii_binding.sum() == 137
    assert q.panel_source_locator.ne("").all()
    dr = q[q.pmid == "14688358"]
    assert dr.groupby("peptide").mhc_restriction.nunique().tolist() == [13] * 6
    assert dr.binding_endpoint_family.value_counts().to_dict() == {"kd_approx_ic50": 57, "ic50": 21}
    assert dr.panel_endpoint.eq("ic50").all()
    short = dr[dr.is_short_class_ii_binding]
    assert short.measurement_inequality.value_counts().to_dict() == {"=": 23, ">": 16}
    assert (short.quantitative_value < 1000).sum() == 14
    pair = dr.loc[[1274499, 1274510]]
    assert pair.panel_call.tolist() == ["binder", "nonbinder"]
    assert pair.qualitative_measurement.tolist() == ["Positive-Intermediate", "Positive-Low"]
    assert pair.panel_value.tolist() == ["927", "7954"]
    assert dr.panel_review_status.eq("table_image_needed").sum() == 76

    mouse = q[q.pmid == "10510360"]
    assert mouse.loc[205899:205902].measurement_relation.eq("unreported").all()
    dashes = mouse[mouse.panel_review_status == "nonbinder_only"]
    assert len(dashes) == 18 and dashes.panel_value.eq("").all()
    assert dashes.normalized_inequality.eq(">").all()
    assert dashes.quantitative_value.eq(50000).all()
    assert (mouse.panel_review_status == "magnitude_only").sum() == 14

    half = q[q.pmid == "10352259"]
    assert (half.panel_review_status == "figure_image_needed").sum() == 9
    assert (half.quantitative_value == 16200).sum() == 6
    assert half.loc[1680964, "panel_review_status"] == "value_conflict"
    assert half.loc[1680964, "panel_value"] == "300"
    assert half.loc[1680964, "standardized_value"] == 1800
    rat = q[q.pmid == "12161025"]
    assert rat.panel_review_status.eq("method_conflict").all()
    assert rat.panel_method.str.contains("immunoblot").all()
    assert rat.loc[1772385, "measurement_relation"] == "lower_bound"
    assert rat.loc[1772385, "qualitative_measurement"] == "Negative"
    assert rat.loc[1772385, "quantitative_value"] == 256000

    figure = q[q.pmid == "11327311"]
    assert figure.panel_cell_line.eq("L929-B1*0405").all()
    assert figure.panel_method.str.contains("FACScalibur").all()
    assert figure.panel_call.value_counts().to_dict() == {"negative": 5, "positive": 4}
    cell = q[q.pmid == "36549363"]
    assert cell.groupby("panel_cell_line").epitope_iri.nunique().tolist() == [123] * 4
    assert not cell.panel_cell_line.str.contains("09368|01089").any()
    assert cell[cell.is_short_class_ii_binding].qualitative_measurement.eq("Negative").sum() == 34
    assert cell.panel_review_status.eq("coordinate_conflict").sum() == 4
    assert "238-247" in cell.loc[22333010, "panel_source_locator"]
    assert cell.loc[22333206, "qualitative_measurement"] == "Positive-High"


def test_only_verified_short_cells_clear_length_hold():
    rows = _inputs()
    short = rows[rows.peptide.str.len() < 12]
    affinity = prepare_affinity_training_data(short, species=None)
    assert affinity.accepted.assay_iri.tolist() == [rows.loc[1274510, "assay_iri"]]
    assert affinity.accepted.measurement_kind.tolist() == ["kd_approx_ic50"]
    assert affinity.accepted.measurement_inequality.tolist() == ["="]
    assert set(PANEL_REVIEW_COLUMNS) <= set(affinity.excluded) & set(affinity.accepted)
    assert prepare_affinity_training_data(short, endpoints=("ic50",)).accepted.empty
    assert prepare_affinity_training_data(short, min_peptide_length=12).accepted.empty
    assert prepare_stability_training_data(short).accepted.empty
    stability = prepare_stability_training_data(short, species=None)
    expected = [
        1680950,
        1680951,
        1680952,
        1680953,
        1680954,
        1680959,
        1680960,
        1680961,
        1680962,
        1680963,
        1680966,
        1680968,
    ]
    assert set(stability.accepted.assay_iri) == set(rows.loc[expected].assay_iri)
    assert stability.accepted.is_short_class_ii_binding.all()
    assert stability.accepted.panel_review_status.eq("verified_numeric").all()
    assert stability.accepted.panel_unit.eq("h").all()
    assert (
        stability.accepted.panel_value.astype(float)
        .mul(60)
        .eq(stability.accepted.measurement_value)
        .all()
    )
    assert len(stability.accepted) + len(stability.excluded) == len(short)


def test_panel_upper_bounds_remain_provider_only_even_under_imputation():
    rows = _inputs()
    upper = rows[rows.pmid.isin(["12161025", "10352259"]) & rows.measurement_inequality.eq("")]
    assert len(upper) == 13
    for selector, pmid in (
        (prepare_affinity_training_data, "12161025"),
        (prepare_stability_training_data, "10352259"),
    ):
        subset = upper[upper.pmid == pmid]
        result = selector(
            subset,
            species=None,
            blank_inequality_policy="treat_as_exact",
            reviewed_short_class_ii_assay_iris=subset.assay_iri,
        )
        assert len(result.accepted) == len(subset)
        assert result.accepted.provider_measurement_inequality.eq("<").all()
        assert result.accepted.operator_review_status.eq("provider_only").all()
        assert result.accepted.measurement_inequality.eq("").all()
        assert result.accepted.measurement_relation.eq("unreported").all()


@pytest.mark.parametrize("prequalified", [False, True])
def test_projected_class_cannot_bypass_known_short_review(prequalified):
    frame = _inputs().loc[[1274463, 1274466, 1274510, 1274510]].reset_index(drop=True)
    if prequalified:
        frame = qualify_binding_measurements(frame).drop(columns="is_short_class_ii_binding")
    frame["mhc_class"] = ["", pd.NA, "I", "II"]
    frame.index = [0] * len(frame)
    sel = prepare_affinity_training_data(frame, prequalified=frame if prequalified else None)
    assert sel.accepted.assay_iri.tolist() == ["http://www.iedb.org/assay/1274510"]
    assert len(sel.excluded) == 3
    assert sel.excluded.panel_review_status.eq("comparison_mismatch").all()
    assert sel.excluded.exclusion_reason.eq("short_class_ii_binding_review").all()


@pytest.mark.parametrize("prequalified", [False, True])
def test_review_identity_and_duplicate_indexes(prequalified):
    changes = {
        "source": "other",
        "pmid": "0",
        "reference_iri": "other",
        "epitope_iri": "other",
        "mhc_restriction": "HLA-DRB1*03:01",
        "peptide": "AAAAAAAAAA",
        "has_ptm": True,
        "measurement_inequality": ">",
        "measurement_units": "uM",
        "quantitative_value": 500,
        "response_measured": "dissociation constant KD",
        "assay_method": "other",
        "qualitative_measurement": "Negative",
        "assay_location_in_reference": "different panel",
    }
    if prequalified:
        changes.update(standardized_value=42, normalized_inequality=">")
    frame = _inputs().loc[[1274510] * (len(changes) + 2)].reset_index(drop=True)
    if prequalified:
        frame = qualify_binding_measurements(frame)
    for i, (field, value) in enumerate(changes.items()):
        frame.loc[i, field] = value
    frame.index = [0] * len(frame)
    sel = prepare_affinity_training_data(frame, prequalified=frame if prequalified else None)
    assert len(sel.accepted) == 2
    assert sel.excluded.panel_review_status.eq("comparison_mismatch").all()
    assert sel.excluded.panel_source_locator.eq("").all()
    assert prepare_affinity_training_data(
        frame.tail(1).drop(columns=["epitope_iri"])
    ).accepted.empty
    assert prepare_affinity_training_data(
        _inputs().loc[[1274510]].drop(columns="mhc_class")
    ).accepted.empty
