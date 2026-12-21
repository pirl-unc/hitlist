"""Binding comparators are independent of magnitude, units and split (#1392)."""

import pandas as pd
import pytest

from hitlist import (
    measurement_operators,
    prepare_affinity_training_data,
    prepare_stability_training_data,
)
from hitlist.measurement_operators import _operator_reviews
from hitlist.model_training import _ENDPOINT_MAP, qualify_binding_measurements


def _rows(*ids: str) -> pd.DataFrame:
    _, evidence = _operator_reviews()
    records = evidence.loc[list(ids)] if ids else evidence
    responses = {family: label for label, family in _ENDPOINT_MAP.items()}
    return pd.DataFrame(
        {
            "evidence_row_id": records.index,
            "assay_iri": "http://www.iedb.org/assay/" + records.index,
            "reference_iri": "http://www.iedb.org/reference/" + records.reference_id,
            "source": "iedb",
            "pmid": records.pmid,
            "response_measured": records.measurement_kind.map(responses),
            "measurement_inequality": records.csv_operator,
            "quantitative_value": records.csv_value.astype(float),
            "measurement_units": records.csv_unit,
            "evidence_kind": "binding",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "peptide": "SIINFEKL",
            "mhc_restriction": "HLA-A*02:01",
        }
    ).reset_index(drop=True)


def test_comparison_scope_and_held_out_rows():
    revision, evidence = _operator_reviews()
    raw = _rows()
    q = qualify_binding_measurements(raw).set_index("evidence_row_id")
    assert q.operator_review_revision.eq(revision).all()
    assert q.measurement_inequality.eq(evidence.csv_operator).all()
    assert q.standardized_value.eq(evidence.csv_value.astype(float)).all()
    assert q.standardized_unit.eq(evidence.csv_unit.replace({"°C": "celsius"})).all()
    assert q.provider_measurement_inequality.eq(evidence.api_operator).all()
    assert q.reviewed_measurement_inequality.eq(evidence.reviewed_operator).all()
    # Distinguish the frozen v12 comparison from additional source receipts
    # (#1470, #1330). Never invent a v12 value or split.
    recovered = evidence.v12_split.eq("")
    assert recovered.sum() == 19
    assert evidence.loc[recovered, ["v12_operator", "v12_value", "v12_unit"]].eq("").all().all()
    bounds = recovered & evidence.review_status.eq("provider_only")
    assert bounds.sum() == 17
    assert q.loc[bounds, "provider_measurement_inequality"].eq("<").all()
    assert set(q[recovered & ~bounds].index) == {"1356328", "1356351"}
    assert q.loc[recovered & ~bounds, "operator_review_status"].eq("control").all()
    assert q.loc[recovered, "normalized_inequality"].eq("").all()
    q = q.loc[~recovered]
    evidence = evidence.loc[~recovered]
    assert q.standardized_value.eq(evidence.v12_value.astype(float)).all()
    assert q.standardized_unit.eq(evidence.v12_unit).all()
    differences = evidence.api_operator.isin(["<", "<="])
    affected = evidence[differences]
    assert len(affected) == 1847
    assert affected.reference_id.nunique() == 103
    assert affected.csv_operator.eq("").all()
    assert affected.v12_operator.eq("=").all()
    assert affected.api_operator.value_counts().to_dict() == {"<": 1809, "<=": 38}
    assert affected.v12_split.value_counts().to_dict() == {"train": 1400, "val": 227, "test": 220}
    assert not q.loc[differences, "normalized_inequality"].eq("=").any()
    assert q.loc[differences, "operator_review_status"].value_counts().to_dict() == {
        "reviewed": 89,
        "interval": 119,
        "conflict": 1,
        "provider_only": 1638,
    }
    assert affected.loc[q.normalized_inequality.eq("<"), "v12_split"].value_counts().to_dict() == {
        "train": 85,
        "val": 3,
        "test": 1,
    }
    assert q.loc["1621117", "measurement_relation"] == "conflict"
    assert q.loc["1360415", "measurement_relation"] == "interval"
    assert q.loc["1360415", "normalized_inequality"] == ""
    assert q.loc[q.pmid.eq("16210659"), "normalized_inequality"].value_counts().to_dict() == {
        "<": 56,
        "=": 21,
        ">": 28,
    }


@pytest.mark.parametrize("policy", ["preserve", "exclude", "treat_as_exact"])
def test_review_precedes_policy_for_both_tasks(policy):
    stability = _rows(
        "1953300", "1953301", "1953302", "1953303", "1779877", "1779878", "1779879", "1621117"
    )
    s = prepare_stability_training_data(stability, blank_inequality_policy=policy)
    accepted = s.accepted
    assert accepted.measurement_inequality.tolist()[:7] == [">", "<", "<", ">", "=", "<", "="]
    assert accepted.raw_measurement_inequality.tolist()[:7] == [">", "", "", ">", "=", "", "="]
    assert accepted.measurement_value.tolist()[:7] == [120, 120, 120, 240, 120, 60, 360]
    assert accepted.censoring_status.iloc[1] == "left_censored_lt"
    assert s.summary["by_measurement_relation"]["upper_bound"] == 3
    assert accepted.operator_evidence.iloc[1].startswith("Table 2")
    held = s.excluded if policy == "exclude" else accepted
    assert held.iloc[-1].operator_review_status == "conflict"
    assert held.iloc[-1].measurement_inequality == ""
    affinity = _rows("1270309", "1270319", "1270327", "1410520")
    a = prepare_affinity_training_data(affinity, blank_inequality_policy=policy)
    assert a.accepted.measurement_inequality.tolist()[:3] == ["=", "<", ">"]
    assert a.accepted.measurement_relation.tolist()[:3] == ["exact", "upper_bound", "lower_bound"]
    pending = (a.excluded if policy == "exclude" else a.accepted).iloc[-1]
    assert pending.assay_iri.endswith("/1410520")
    assert pending.provider_measurement_inequality == "<="
    assert pending.reviewed_measurement_inequality == pending.measurement_inequality == ""
    assert pending.operator_review_status == "provider_only"
    exact = prepare_affinity_training_data(
        affinity, blank_inequality_policy=policy, allow_censored=False
    )
    assert exact.accepted.evidence_row_id.tolist() == ["1270309"]


def test_inclusive_bounds_unreported_values_and_explicit_imputation():
    signs = ["=", "<", "<=", "≤", ">", ">=", "≥", ""]
    frame = _rows(*(["1270319"] * len(signs)))
    frame["assay_iri"] = ""
    frame["measurement_inequality"] = signs
    frame["measurement_units"] = "µM"
    frame["quantitative_value"] = 0.5
    q = qualify_binding_measurements(frame)
    expected = ["=", "<", "<=", "<=", ">", ">=", ">=", ""]
    assert q.normalized_inequality.tolist() == expected
    assert q.standardized_value.eq(500).all()
    acc = prepare_affinity_training_data(frame).accepted
    assert acc.measurement_inequality.tolist() == expected
    assert acc.raw_measurement_inequality.tolist() == signs
    assert acc.measurement_relation.tolist() == [
        "exact",
        "upper_bound",
        "upper_bound",
        "upper_bound",
        "lower_bound",
        "lower_bound",
        "lower_bound",
        "unreported",
    ]
    imputed = prepare_affinity_training_data(
        frame, blank_inequality_policy="treat_as_exact"
    ).accepted
    assert imputed.iloc[-1].measurement_inequality == "="
    assert imputed.iloc[-1].measurement_relation == "unreported"
    assert imputed.iloc[-1].raw_measurement_inequality == ""
    assert len(prepare_affinity_training_data(frame, allow_censored=False).accepted) == 1


def test_review_rejects_identity_drift_and_duplicate_indices():
    changes = {
        "measurement_units": "h",
        "quantitative_value": 121,
        "response_measured": "half maximal inhibitory concentration (IC50)",
        "reference_iri": "http://www.iedb.org/reference/1",
        "pmid": "1",
        "measurement_inequality": "=",
    }
    frame = _rows(*(["1953301"] * (len(changes) + 2)))
    for idx, (col, value) in enumerate(changes.items()):
        frame.loc[idx, col] = value
    frame.loc[len(changes), "source"] = "other"
    frame.index = [7] * len(frame)
    q = qualify_binding_measurements(frame)
    assert q.normalized_inequality.tolist() == [""] * (len(frame) - 1) + ["<"]
    assert q.operator_review_status.tolist() == ["comparison_mismatch"] * len(changes) + [
        "",
        "reviewed",
    ]
    assert q.reviewed_measurement_inequality.iloc[:-1].eq("").all()
    assert q.measurement_inequality.tolist() == frame.measurement_inequality.tolist()


def test_inconsistent_provider_unit_cannot_restore_a_bound(monkeypatch):
    raw = _rows("1953301")
    revision, evidence = _operator_reviews()
    changed = evidence.copy()
    changed.loc["1953301", "api_unit"] = "h"
    monkeypatch.setattr(measurement_operators, "_operator_reviews", lambda: (revision, changed))
    row = prepare_stability_training_data(
        raw, blank_inequality_policy="treat_as_exact"
    ).accepted.iloc[0]
    assert row.operator_review_status == "comparison_mismatch"
    assert row.reviewed_measurement_inequality == row.measurement_inequality == ""
    assert row.raw_measurement_inequality == "" and row.raw_measurement_unit == "min"
