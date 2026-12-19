"""Cardinality, tested form and explicit panel requirements for material leads."""

import pandas as pd
import pytest

from hitlist.related_objects import annotate_related_objects, reference_measurement


def _row(key, form, *, linked=None, **extra):
    return {
        "provenance_id": key,
        "assay_iri": "assay/" + key,
        "assay_method": "method",
        "response_measured": "response",
        "reference_iri": "reference",
        "reported_mhc_name_raw": "target A",
        "epitope_name_raw": form,
        "related_object_name": linked,
        "related_object_epitope_relation": "variant" if linked is not None else None,
        "related_object_iri": None,
        "epitope_object_iri": None,
        **extra,
    }


def test_material_leads_preserve_rows_and_distinguish_full_form_and_context():
    frame = pd.DataFrame(
        [
            _row("one", "a", linked="parent + modification"),
            _row("many", "b", linked="parent"),
            _row("none", "c", linked="c"),
            _row("blank", "d", linked="   "),
            _row("unknown", "e", linked="parent", assay_method=None),
            _row("modified", "parent + modification", peptide="parent"),
            _row("unmodified", "parent", peptide="parent", epitope_reference_name="a"),
            _row("repeat", "parent", peptide="parent", epitope_reference_name="b"),
            _row("other-target", "parent + modification", reported_mhc_name_raw="target B"),
            _row("other-method", "parent + modification", assay_method="method 2"),
            _row("other-study", "parent + modification", reference_iri="second"),
            _row("other-response", "parent + modification", response_measured="other"),
            _row("same-assay", "parent + modification", assay_iri="assay/one"),
        ]
    )
    frame.index = [8] * len(frame)
    out = annotate_related_objects(frame)
    pd.testing.assert_frame_equal(out[frame.columns], frame)
    assert out.related_object_match_status.tolist() == [
        "one",
        "many",
        "none",
        "missing_name",
        "incomplete_context",
        *(["no_relation"] * 8),
    ]
    assert out.n_related_candidates.iloc[:3].tolist() == [1, 2, 0]
    assert out.n_related_candidates.iloc[3:].isna().all()
    assert out.related_candidate_provenance_id.dropna().tolist() == ["modified"]
    assert out.related_candidate_assay_iri.dropna().tolist() == ["assay/modified"]
    assert annotate_related_objects(frame.iloc[:0]).empty


def test_matching_rejects_conflicting_object_iris_and_preserves_incomplete_context():
    frame = pd.DataFrame(
        [
            _row("a", "query", linked="parent", related_object_iri="obj1"),
            _row("b", "parent", epitope_object_iri="obj2"),
            _row("c", "parent", epitope_object_iri="obj1", epitope_iri="other-namespace"),
        ]
    )
    assert annotate_related_objects(frame).related_candidate_provenance_id.iloc[0] == "c"
    unknown = annotate_related_objects(frame.assign(reference_iri=""))
    assert unknown.related_object_match_status.iloc[0] == "incomplete_context"
    assert unknown.n_related_candidates.isna().all()


def test_reference_measurement_requires_explicit_panel_and_one_numeric_result():
    frame = pd.DataFrame(
        [
            _row("a", "comparison", linked="parent", assay_location_in_reference="Table 2"),
            _row(
                "b",
                "parent",
                response_measured="numeric",
                assay_location_in_reference="Table 1",
                quantitative_value=7,
                measurement_inequality="<",
            ),
            _row(
                "c",
                "parent",
                response_measured="numeric",
                assay_location_in_reference="Table 1",
                reported_mhc_name_raw="target B",
                quantitative_value=12,
            ),
        ]
    )
    assert annotate_related_objects(frame).n_related_candidates.iloc[0] == 0
    leads = annotate_related_objects(frame, match_response=False)
    assert leads.related_candidate_provenance_id.iloc[0] == "b"
    assert pd.isna(leads.quantitative_value.iloc[0])
    with pytest.raises(ValueError, match="explicit"):
        reference_measurement(frame, "a")
    with pytest.raises(ValueError, match="one reference"):
        reference_measurement(frame, "a", panel="Table 2")
    result = reference_measurement(frame, "a", panel="Table 1")
    assert result["quantitative_value"] == 7
    assert result["measurement_inequality"] == "<"
    with pytest.raises(ValueError, match="reported measurement"):
        reference_measurement(frame.assign(quantitative_value="unknown"), "a", panel="Table 1")
    with pytest.raises(ValueError, match="one reference"):
        reference_measurement(frame.assign(reported_mhc_name_raw="target A"), "a", panel="Table 1")
