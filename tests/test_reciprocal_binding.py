"""Published bounds, raw assay signs and training admission are independent (#1459)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hitlist.builder import _drop_short_mhc2_rows
from hitlist.measurements import deduplicate_measurements
from hitlist.ml_datasets import load_binding_dataset
from hitlist.model_training import prepare_affinity_training_data, qualify_binding_measurements
from hitlist.ms_capture import attach_ms_captures
from hitlist.scanner import scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_SOURCE = Path(__file__).parent / "data/iedb_dq_reciprocal.csv"
_A2 = "http://www.iedb.org/assay/3202190"


@pytest.fixture(scope="module")
def binding():
    _, table, _, _, sizes = scan_partitioned_tables("iedb", _SOURCE, chunk_size=2)
    assert sizes == (1, 5, 0)
    frame = table.to_pandas()
    frame["provenance_id"] = "observation:" + frame.assay_iri
    return frame


def test_dq_elution_stays_separate():
    table, *_ = scan_partitioned_tables("iedb", _SOURCE)
    ms = table.to_pandas()
    attach_ms_captures(ms)
    assert ms.assay_iri.tolist() == ["http://www.iedb.org/assay/3198373"]
    assert ms.mhc_restriction.tolist() == ["HLA-DQ"]
    assert ms.peptide_modifications.tolist() == ["OX:M1"]
    assert ms.capture_clone.tolist() == ["SPV-L3"]
    assert ms.capture_instrument.tolist() == ["Q Exactive"]
    assert ms.capture_search_engine.tolist() == ["Proteome Discoverer 1.4;Mascot 2.4"]
    assert _drop_short_mhc2_rows(ms, "ms").empty


def test_reciprocal_plot_preserves_reported_values_and_operators(binding):
    assert len(deduplicate_measurements(binding)) == 5
    q = qualify_binding_measurements(binding)
    pd.testing.assert_frame_equal(q[binding.columns], binding)
    dq = q[q.mhc_class.eq("II")].sort_values("assay_iri")
    assert dq.peptide_modifications.eq("OX:M1").all() and dq.has_ptm.all()
    assert dq.mhc_restriction.tolist() == [
        "HLA-DQA1*03:01/DQB1*03:02",
        "HLA-DQA1*05:01/DQB1*03:02",
        "HLA-DQA1*05:01/DQB1*02:01",
        "HLA-DQA1*03:01/DQB1*02:01",
    ]
    assert dq.quantitative_measurement.tolist() == ["42", "32", "0.01", "0.01"]
    assert dq.measurement_units.eq("nM").all()
    assert (
        dq.measurement_inequality.tolist()
        == dq.normalized_inequality.tolist()
        == ["=", "=", "", ""]
    )
    assert dq.measurement_relation.tolist() == ["exact", "exact", "unreported", "unreported"]
    assert dq.panel_endpoint.eq("reciprocal_ic50").all() and dq.panel_unit.eq("µM⁻¹").all()
    assert dq.panel_review_status.tolist() == ["plot_only"] * 2 + ["plot_limit"] * 2
    assert dq.panel_source_locator.str.split(", ").str[-1].tolist() == [
        "DQ8 cis",
        "DQ8 trans",
        "DQ2 cis",
        "DQ2 trans",
    ]
    assert dq.panel_call.tolist() == ["binder", "binder", "nonbinder", "nonbinder"]
    assert dq.panel_value.tolist() == ["", "", "0.01", "0.01"]
    assert dq.panel_inequality.tolist() == ["", "", "<=", "<="]
    assert dq.unit_qc_flag.eq("reciprocal_scale_conflict").all()
    assert dq.standardized_value.isna().all() and dq.standardized_unit.eq("").all()
    control = q[q.assay_iri.eq(_A2)].iloc[0]
    assert control.standardized_value == 2.3 and control.normalized_inequality == "="
    assert (
        control.standardized_unit == "nM" and control.unit_qc_flag == control.panel_endpoint == ""
    )


@pytest.mark.parametrize("stale", [False, True])
def test_short_review_cannot_turn_reciprocals_into_concentrations(binding, stale):
    previous = None
    if stale:
        previous = qualify_binding_measurements(binding).assign(
            standardized_unit="nM",
            standardized_value=binding.quantitative_value,
            unit_conversion_status="canonical_unit",
            unit_qc_flag="",
            panel_review_status="verified_numeric",
        )
    selection = prepare_affinity_training_data(
        binding,
        prequalified=previous,
        allow_modified_peptides=True,
        reviewed_short_class_ii_assay_iris=binding.assay_iri,
        blank_inequality_policy="treat_as_exact",
    )
    assert selection.accepted.assay_iri.tolist() == [_A2]
    assert selection.accepted.measurement_value.tolist() == [2.3]
    assert selection.excluded.exclusion_reason.tolist() == ["reciprocal_scale_conflict"] * 4
    assert selection.excluded.normalized_inequality.tolist() == ["=", "=", "", ""]
    if previous is not None:
        assert previous.standardized_value.notna().all()


def test_plot_evidence_requires_identity(binding):
    item = binding[binding.assay_iri.str.endswith("/3202191")]
    changed = pd.concat(
        [
            item,
            item.assign(has_ptm=False),
            item.assign(peptide_modifications=""),
            item.assign(measurement_inequality="="),
            item.assign(mhc_restriction="HLA-DQ"),
        ]
    )
    q = qualify_binding_measurements(changed)
    assert q.panel_review_status.tolist() == ["plot_limit"] + ["comparison_mismatch"] * 4
    assert q.panel_inequality.tolist() == ["<=", "", "", "", ""]
    projected = qualify_binding_measurements(item.drop(columns=["epitope_iri", "has_ptm"]))
    assert projected.panel_review_status.eq("comparison_mismatch").all()
    assert projected.standardized_value.isna().all()


def test_narrow_and_training_exports(binding, tmp_path):
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    binding.to_parquet(bundle / "binding.parquet", index=False)
    brief = load_binding_dataset(bundle, mhc_class="II", clean=False, deduplicate=True)
    assert len(brief) == 4 and brief.value_nm.isna().all()
    assert brief.qualitative.value_counts().to_dict() == {"Positive-High": 2, "Negative": 2}
    assert load_binding_dataset(bundle, mhc_class="II").empty
    out = tmp_path / "export"
    export_training_corpus(
        out, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    accepted = pd.read_parquet(out / "binding_affinity.parquet")
    assert accepted.assay_iri.tolist() == [_A2]
    assert accepted.measurement_value.tolist() == [2.3]
    assert accepted.measurement_inequality.tolist() == ["="]
    summary = json.loads((out / "exclusion_summary.json").read_text())["binding_affinity"]
    assert summary["by_exclusion_reason"] == {"reciprocal_scale_conflict": 4}
