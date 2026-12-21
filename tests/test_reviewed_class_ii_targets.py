"""Cross-check the IEDB parent, reviewed target and patient evidence separately."""

from pathlib import Path

import pandas as pd
import pytest

from hitlist import observations
from hitlist.bundle_tables import build_samples_table, compute_sample_ids, load_samples_index
from hitlist.ml_datasets import load_binding_dataset, load_ms_dataset
from hitlist.model_training import (
    prepare_affinity_training_data,
    prepare_ms_training_data,
    qualify_binding_measurements,
)
from hitlist.ms_targets import apply_ms_targets, expand_ms_target_memberships, ms_acquisition_paths
from hitlist.scanner import scan, scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_SOURCE = Path(__file__).parent / "data/iedb_targets_1415_1390.csv"


@pytest.fixture(scope="module")
def facts():
    ms, binding, _, _, sizes = scan_partitioned_tables("iedb", _SOURCE, chunk_size=3)
    assert sizes == (12, 12, 0)
    frames = ms.to_pandas(), binding.to_pandas()
    for frame in frames:
        frame["provenance_id"] = "iedb:" + frame.assay_iri
    return frames


def test_before_class_filter_and_sample_key(facts):
    ms, _ = facts
    narrow = scan(iedb_path=_SOURCE, mhc_class="II")
    assert len(narrow) == 15
    assert len(scan(iedb_path=_SOURCE, mhc_class="I")) == 9
    for frame in (ms, narrow[narrow.pmid.eq(41547362)]):
        assert frame.mhc_class_reported.eq("I").all()
        assert frame.reported_mhc_name_raw.eq("HLA class I").all()
        corrected = frame[frame.mhc_class_corrected]
        assert len(corrected) == 3
        assert corrected.mhc_restriction.eq("HLA class II").all()
        assert corrected.mhc_class_source.eq("reviewed_target").all()
        assert corrected.mhc_allele_set.fillna("").eq("").all()
        assert corrected.mhc_restriction_evidence_code.str.endswith("Tu39").all()
    dims = build_samples_table(ms).set_index("mhc_class")
    assert dims.n_rows.to_dict() == {"I": 9, "II": 3}
    assert not dims.n_class_label_implausible_rows.any()
    assert dims.ip_antibody.to_dict() == {"I": "W6/32", "II": "Tü39;L243"}
    assert dims.proteomics_accessions.eq("PXD059004").all()
    paths = ms_acquisition_paths(41547362)
    assert paths.groupby("mhc_class").fdr_pct.apply(list).to_dict() == {"I": [5, 1], "II": [1, 1]}
    assert ms_acquisition_paths(1).empty


def test_plot_cells_and_controls(facts):
    ms, _ = facts
    grid = expand_ms_target_memberships(pd.concat([ms, ms]).sample(frac=1, random_state=42))
    assert len(grid) == 120 and grid.assay_iri.nunique() == 12
    assert not grid.duplicated(["patient_id", "target_id"]).any()
    assert grid.patient_id.nunique() == 20
    assert grid.detection_status.value_counts().to_dict() == {
        "detected": 59,
        "unmarked": 37,
        "unavailable": 24,
    }
    assert set(grid.loc[~grid.ms_performed, "patient_id"]) == {"UPN01", "UPN03", "UPN05", "UPN10"}
    detected = grid[grid.detection_status.eq("detected")]
    counts = detected.groupby("target_id").size()
    # Figure S1E denominators and frequencies independently confirm the plotted calls.
    assert counts[["P1II", "P2II", "P3II"]].tolist() == [6, 8, 3]
    assert counts[
        [f"P{i}{group}" for group in ("A*02", "A*24", "B*07") for i in (1, 2, 3)]
    ].tolist() == [6, 7, 5, 4, 3, 2, 5, 5, 5]
    assert set(detected.loc[detected.patient_id.eq("UPN15"), "target_id"]) == {"P1A*24", "P2A*24"}
    assert set(detected.loc[detected.patient_id.eq("UPN17"), "target_id"]) == {
        "P1A*02",
        "P2A*02",
        "P3A*02",
        "P2II",
        "P3II",
    }
    mismatch = grid.target_sequence.str.len().ne(grid.printed_length)
    assert set(grid.loc[mismatch, "target_id"]) == {"P1II", "P3II"}


def _legacy(ms):
    return ms.drop(columns="reported_mhc_name_raw").assign(
        mhc_class="I",
        mhc_restriction="HLA class I",
        mhc_class_corrected=False,
        mhc_class_source="export",
    )


def test_review_requires_the_matching_source(facts):
    ms, _ = facts
    old = _legacy(ms[ms.mhc_class.eq("II")])
    bad = pd.concat(
        [
            old.assign(**{field: value})
            for field, value in [
                ("pmid", 1),
                ("source", "cedar"),
                ("assay_location_in_reference", "Figure S5"),
                ("mhc_restriction_evidence_code", None),
                ("peptide", "OTHER"),
                ("peptide_modifications", "modified"),
                ("iedb_modifications", "modified"),
                ("qualitative_measurement", "Negative"),
            ]
        ]
    )
    apply_ms_targets(bad)
    assert bad.mhc_class.eq("I").all() and expand_ms_target_memberships(bad).empty
    assert expand_ms_target_memberships(old.drop(columns="qualitative_measurement")).empty
    assert compute_sample_ids(_legacy(ms)).equals(compute_sample_ids(ms))
    stale = old.assign(pmid=41547362.0, capture_status="antibody", capture_clone="W6/32")
    stale["capture_clone"] = stale.capture_clone.astype("category")
    apply_ms_targets(stale)
    assert stale.capture_clone.eq("Tü39;L243").all()


def test_legacy_class_queries_and_foreign_keys(facts, tmp_path, monkeypatch):
    ms, _ = facts
    old = _legacy(ms)
    # Pre-review sample dimension with all 12 targets in a single parent.
    raw = old.drop(columns="assay_iri")
    old["sample_id"] = compute_sample_ids(raw)
    samples = build_samples_table(raw)
    assert samples.n_class_label_implausible_rows.tolist() == [3]
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    path = bundle / "mhc_ligand_ms_observations.parquet"
    old.to_parquet(path, index=False, row_group_size=4)
    samples.to_parquet(bundle / "samples.parquet", index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    assert len(observations.load_observations(mhc_class="I", columns=["peptide"])) == 9
    assert len(observations.load_observations(mhc_restriction="HLA class I")) == 9
    cols = [
        "mhc_class",
        "mhc_class_reported",
        "reported_mhc_name_raw",
        "sample_id",
        "mhc_class_label_suspect",
    ]
    narrow = observations.load_observations(
        mhc_class="II", mhc_restriction="HLA class II", columns=cols
    )
    assert len(narrow) == 3 and narrow.reported_mhc_name_raw.eq("HLA class I").all()
    assert not narrow.mhc_class_label_suspect.any()
    assert len(load_ms_dataset(bundle, mhc_class="II", with_flanks=False, clean=False)) == 3
    assert load_ms_dataset(bundle, mhc_class="II", with_flanks=False).empty
    dims = load_samples_index(bundle=bundle, mhc_class="II")
    assert len(dims) == 1 and dims.n_rows.item() == 3 and dims.ip_antibody.item() == "Tü39;L243"
    assert narrow.sample_id.eq(dims.sample_id.item()).all()
    dest = tmp_path / "corpus"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms, mhc_class="II"
    )
    exported = pd.read_parquet(dest / "ms_presentation.parquet")
    assert len(exported) == 3 and exported.sample_id.eq(dims.sample_id.item()).all()
    assert exported.mhc_class_reported.eq("I").all()
    assert exported.qualitative_measurement.eq("Positive").all()
    assert len(expand_ms_target_memberships(exported)) == 60
    selection = prepare_ms_training_data(exported, mhc_class="II")
    assert selection.accepted.empty
    assert selection.excluded.exclusion_reason.eq("unresolved_mhc_candidates").all()
    assert selection.excluded.mhc_class.eq("II").all()


def test_null_typed_assay_ids_keep_stored_classes(facts, tmp_path, monkeypatch):
    ms, binding = facts
    path = tmp_path / "mhc_ligand_ms_observations.parquet"
    _legacy(ms).assign(assay_iri=None).to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    assert len(observations.load_observations(mhc_class="I", columns=["peptide"])) == 12
    assert observations.load_observations(mhc_class="II", columns=["peptide"]).empty
    assert load_ms_dataset(tmp_path, mhc_class="II", with_flanks=False, clean=False).empty
    binding.assign(assay_iri=None).to_parquet(tmp_path / "binding.parquet", index=False)
    loaded = load_binding_dataset(tmp_path, mhc_class="II", clean=False)
    assert len(loaded) == 12 and not loaded.allele.str.contains("DQA1").any()


def test_soluble_targets_are_assay_specific_and_round_trip(facts, tmp_path):
    _, binding = facts
    raw = binding.sample(frac=1, random_state=42)
    q = qualify_binding_measurements(raw)
    assert q.restriction_review_status.eq("corrected").all()
    assert q.reported_mhc_restriction.equals(raw.mhc_restriction)
    assert q.mhc_allele_provenance.eq("exact").all()
    assert q.mhc_restriction.value_counts().to_dict() == {
        "HLA-DQA1*05:01/DQB1*02:01": 5,
        "HLA-DQA1*03:01/DQB1*03:02": 5,
        "HLA-DQA1*01:02/DQB1*06:02": 2,
    }
    assert q.mhc_allele_set.eq(q.mhc_restriction).all()
    assert q.mhc_allele_set_size.eq(1).all()
    assert (
        q.loc[q.assay_iri.str.endswith("/1409330"), "restriction_review_locator"]
        .item()
        .endswith("Figures 2 and 3")
    )
    qualitative = q[q.pmid.eq(10426278)]
    assert qualitative.standardized_value.isna().all()
    assert qualitative.normalized_inequality.eq("").all()
    dq6 = q[q.pmid.eq(10754321)]
    assert sorted(dq6.standardized_value) == [400.0, 2000.0]
    assert dq6.normalized_inequality.eq("=").all()
    assert dq6.unit_qc_flag.eq("unit_prefix_unverified").all()
    selection = prepare_affinity_training_data(raw, mhc_class="II")
    assert selection.accepted.empty
    assert (
        selection.excluded.exclusion_reason.eq("unit_qc_flagged:unit_prefix_unverified").sum() == 2
    )
    stale = q.assign(unit_qc_flag="")
    repeated = prepare_affinity_training_data(raw, mhc_class="II", prequalified=stale)
    assert repeated.accepted.empty
    assert stale.unit_qc_flag.eq("").all()
    path = tmp_path / "binding.parquet"
    q.to_parquet(path, index=False)
    restored = qualify_binding_measurements(pd.read_parquet(path))
    assert restored.mhc_restriction.tolist() == q.mhc_restriction.tolist()
    assert restored.reported_mhc_restriction.tolist() == raw.mhc_restriction.tolist()
    raw.to_parquet(path, index=False)
    clean = load_binding_dataset(tmp_path, mhc_class="II")
    assert len(clean) == 10 and clean.allele.str.contains("/DQB1").all()


def test_soluble_targets_reject_mismatched_comparisons(facts):
    _, binding = facts
    row = binding[binding.assay_iri.str.endswith("/1409330")]
    controls = pd.concat(
        [
            row.assign(**{field: value})
            for field, value in [
                ("reference_iri", "another"),
                ("assay_iri", "another"),
                ("source", "cedar"),
                ("pmid", 1234),
                ("assay_method", "cellular MHC/direct/fluorescence"),
                ("assay_location_in_reference", "Figure 3"),
                ("peptide", "OTHER"),
                ("quantitative_value", 7.0),
                ("qualitative_measurement", "Negative"),
                ("mhc_restriction", "HLA-DQB1*03:02"),
            ]
        ]
    )
    q = qualify_binding_measurements(controls)
    assert not q.mhc_restriction.str.contains("DQA1").any()
    assert q.restriction_review_status.tolist() == [""] * 3 + ["comparison_mismatch"] * 7
