"""Unit tests for Kim 2014 benchmark contributor split audit & exclusions (#1625)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hitlist.kim2014 import BENCHMARK_PARTITION
from hitlist.model_training import prepare_affinity_training_data
from hitlist.split_audit import audit_benchmark_contributor_splits
from hitlist.training_corpus import export_training_corpus, verify_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle


def test_audit_benchmark_contributor_splits_distinguishes_ambiguous_vs_confirmed() -> None:
    """Separates ambiguous multi-target/unresolved matches from confirmed redirects (#1625)."""
    affinity = pd.DataFrame(
        [
            # Kim source_row 160662 (physical line 160663) ambiguously linked across test + train
            {
                "provenance_id": "iedb:1720991",
                "assay_iri": "http://www.iedb.org/assay/1720991",
                "split_partition": "test",
                "benchmark_partition": "",
                "kim2014_overlap_status": "iedb_multiple_candidates",
                "kim2014_source_lines": "160663",
                "source_line_number": pd.NA,
            },
            {
                "provenance_id": "iedb:2130782",
                "assay_iri": "http://www.iedb.org/assay/2130782",
                "split_partition": "train",
                "benchmark_partition": "",
                "kim2014_overlap_status": "iedb_multiple_candidates",
                "kim2014_source_lines": "160663",
                "source_line_number": pd.NA,
            },
            # Single-target confirmed redirect in train
            {
                "provenance_id": "iedb:confirmed",
                "assay_iri": "http://www.iedb.org/assay/9001",
                "split_partition": "train",
                "benchmark_partition": "",
                "kim2014_overlap_status": "confirmed_iedb_exact_match",
                "kim2014_source_lines": "101",
                "source_line_number": pd.NA,
            },
            # Direct retained Kim row in val
            {
                "provenance_id": "kim:direct",
                "assay_iri": "https://example.org/kim#line=201",
                "split_partition": "val",
                "benchmark_partition": BENCHMARK_PARTITION,
                "kim2014_overlap_status": "",
                "kim2014_source_lines": "201",
                "source_line_number": 201,
            },
            # Operator-unresolved match across train + val
            {
                "provenance_id": "iedb:op_a",
                "assay_iri": "http://www.iedb.org/assay/9002",
                "split_partition": "train",
                "benchmark_partition": "",
                "kim2014_overlap_status": "iedb_operator_unresolved",
                "kim2014_source_lines": "301",
                "source_line_number": pd.NA,
            },
            {
                "provenance_id": "iedb:op_b",
                "assay_iri": "http://www.iedb.org/assay/9003",
                "split_partition": "val",
                "benchmark_partition": "",
                "kim2014_overlap_status": "iedb_operator_unresolved",
                "kim2014_source_lines": "301",
                "source_line_number": pd.NA,
            },
            # Unrelated IEDB row
            {
                "provenance_id": "iedb:unrelated",
                "assay_iri": "http://www.iedb.org/assay/9999",
                "split_partition": "test",
                "benchmark_partition": "",
                "kim2014_overlap_status": "",
                "kim2014_source_lines": "",
                "source_line_number": pd.NA,
            },
        ]
    )
    contributors = pd.DataFrame(
        [
            {
                "provenance_id": "iedb:confirmed",
                "source_dataset": "kim2014",
                "source_row": 100,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "kim:direct",
                "source_dataset": "kim2014",
                "source_row": 200,
                "relationships": '["retained"]',
                "relationship_status": "source_record",
            },
            # Unrelated contributor dataset ignored
            {
                "provenance_id": "iedb:unrelated",
                "source_dataset": "iedb",
                "source_row": 5,
                "relationships": '["retained"]',
                "relationship_status": "source_record",
            },
        ]
    )

    report = audit_benchmark_contributor_splits(affinity, contributors_df=contributors)
    assert report["verdict"] == "multi_partition_overlap_detected"
    assert report["n_benchmark_source_rows"] == 4
    assert report["n_linked_affinity_rows"] == 6
    assert report["n_multi_partition_source_rows"] == 2
    assert report["n_multi_partition_link_records"] == 4
    assert report["n_multi_partition_affinity_rows"] == 4
    assert report["n_source_rows_by_category"] == {
        "ambiguous_match": 2,
        "confirmed_redirect": 1,
        "direct_benchmark_record": 1,
    }
    assert report["n_multi_partition_by_category"] == {"ambiguous_match": 2}
    assert report["n_multi_partition_by_partition_pair"] == {"test+train": 1, "train+val": 1}
    assert "does not establish shared biological origin" in report["scope"]

    cov = report["benchmark_exclusion_coverage"]
    assert cov["n_total_linked_affinity_rows"] == 6
    assert cov["n_direct_benchmark_partition_rows"] == 1
    assert cov["n_inline_overlap_marked_rows"] == 5
    assert cov["n_uncovered_contributor_linked_rows"] == 0
    assert cov["inline_exclusion_complete"] is True

    by_row = {g["source_row"]: g for g in report["multi_partition_groups_sample"]}
    assert by_row[160662]["partitions"] == ["test", "train"]
    assert by_row[160662]["match_category"] == "ambiguous_match"
    assert by_row[160662]["assay_iris"] == [
        "http://www.iedb.org/assay/1720991",
        "http://www.iedb.org/assay/2130782",
    ]


def test_audit_detects_legacy_bundle_uncovered_contributor_links_and_excludes_them(
    tmp_path: Path,
) -> None:
    """Legacy bundles lacking kim2014_overlap_status still audit and exclude all linked rows."""
    # Simulate a pre-#1622 bundle where IEDB rows carry empty benchmark_partition and no
    # kim2014_overlap_status column, linked only via observation_contributors.parquet.
    binding_legacy = pd.DataFrame(
        [
            {
                "provenance_id": "iedb:1720991",
                "source": "iedb",
                "pmid": 1001,
                "assay_iri": "http://www.iedb.org/assay/1720991",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "GILGFVFTL",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 12.5,
                "benchmark_partition": "",
                "split_partition": "test",
            },
            {
                "provenance_id": "iedb:2130782",
                "source": "iedb",
                "pmid": 1002,
                "assay_iri": "http://www.iedb.org/assay/2130782",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "GILGFVFTL",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 12.5,
                "benchmark_partition": "",
                "split_partition": "train",
            },
            {
                "provenance_id": "iedb:single_overlap",
                "source": "iedb",
                "pmid": 1003,
                "assay_iri": "http://www.iedb.org/assay/3000",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "NLVPMVATV",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 50.0,
                "benchmark_partition": "",
                "split_partition": "train",
            },
            {
                "provenance_id": "kim:direct_row",
                "source": "kim2014",
                "pmid": 25017736,
                "assay_iri": "https://example.org/kim#line=10",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "FLPSDFFPSV",
                "response_measured": "molar binding affinity (mixed IC50/EC50/KD)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 80.0,
                "benchmark_partition": BENCHMARK_PARTITION,
                "split_partition": "val",
            },
            {
                "provenance_id": "iedb:clean_row",
                "source": "iedb",
                "pmid": 1004,
                "assay_iri": "http://www.iedb.org/assay/4000",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "SLYNTVATL",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 25.0,
                "benchmark_partition": "",
                "split_partition": "test",
            },
        ]
    )
    contrib_path = tmp_path / "observation_contributors.parquet"
    pd.DataFrame(
        [
            {
                "provenance_id": "iedb:1720991",
                "source_dataset": "kim2014",
                "source_row": 160662,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "iedb:2130782",
                "source_dataset": "kim2014",
                "source_row": 160662,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "iedb:single_overlap",
                "source_dataset": "kim2014",
                "source_row": 500,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "kim:direct_row",
                "source_dataset": "kim2014",
                "source_row": 9,
                "relationships": '["retained"]',
                "relationship_status": "source_record",
            },
        ]
    ).to_parquet(contrib_path, index=False)

    report = audit_benchmark_contributor_splits(binding_legacy, contributors_path=contrib_path)
    assert report["verdict"] == "multi_partition_overlap_detected"
    assert report["n_multi_partition_source_rows"] == 1
    assert report["n_multi_partition_link_records"] == 2
    assert report["n_source_rows_by_category"] == {
        "ambiguous_match": 1,
        "direct_benchmark_record": 1,
        "unverified_single_target_overlap": 1,
    }
    cov = report["benchmark_exclusion_coverage"]
    assert cov["n_total_linked_affinity_rows"] == 4
    assert cov["n_direct_benchmark_partition_rows"] == 1
    assert cov["n_uncovered_contributor_linked_rows"] == 3
    assert cov["inline_exclusion_complete"] is False

    # Passing benchmark_contributors_path excludes ALL 4 Kim-linked rows, leaving only clean_row.
    sel = prepare_affinity_training_data(
        binding_legacy,
        species=None,
        exclude_benchmark_partitions=[BENCHMARK_PARTITION],
        benchmark_contributors_path=contrib_path,
    )
    assert sel.accepted["provenance_id"].tolist() == ["iedb:clean_row"]
    assert set(sel.excluded["provenance_id"]) == {
        "iedb:1720991",
        "iedb:2130782",
        "iedb:single_overlap",
        "kim:direct_row",
    }
    assert (
        sel.excluded["exclusion_reason"] == f"benchmark_partition_excluded:{BENCHMARK_PARTITION}"
    ).all()


def test_export_training_corpus_reports_separate_benchmark_audit_and_supports_exclusion(
    tmp_path: Path,
) -> None:
    """split_audit.json reports benchmark contributor reuse separately from lineage reuse."""
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    binding_path = bundle / "binding.parquet"
    bdf = pd.read_parquet(binding_path)
    # Add two IEDB rows in different PMIDs linked to the same Kim source_row (ambiguous tie)
    # plus one direct Kim row, so the benchmark contributor audit fires cleanly while biological
    # lineage cross_partition_reuse stays empty.
    extra = bdf.iloc[[0, 0, 0]].copy().reset_index(drop=True)
    extra["pmid"] = [910001, 910002, 25017736]
    extra["provenance_id"] = ["prov:kim_tie_a", "prov:kim_tie_b", "prov:kim_direct"]
    extra["assay_iri"] = [
        "http://www.iedb.org/assay/910001",
        "http://www.iedb.org/assay/910002",
        "https://example.org/kim#line=42",
    ]
    extra["peptide"] = ["GILGFVFTL", "GILGFVFTL", "NLVPMVATV"]
    extra["benchmark_partition"] = ["", "", BENCHMARK_PARTITION]
    extra["kim2014_overlap_status"] = [
        "iedb_multiple_candidates",
        "iedb_multiple_candidates",
        "",
    ]
    extra["kim2014_source_lines"] = ["160663", "160663", "42"]
    extra["source_line_number"] = [pd.NA, pd.NA, 42]
    bdf["benchmark_partition"] = ""
    bdf["kim2014_overlap_status"] = ""
    bdf["kim2014_source_lines"] = ""
    bdf["source_line_number"] = pd.NA
    pd.concat([bdf, extra], ignore_index=True).to_parquet(binding_path, index=False)

    pd.DataFrame(
        [
            {
                "provenance_id": "prov:kim_tie_a",
                "source_dataset": "kim2014",
                "source_row": 160662,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "prov:kim_tie_b",
                "source_dataset": "kim2014",
                "source_row": 160662,
                "relationships": '["supplementary_overlap"]',
                "relationship_status": "overlap_unresolved",
            },
            {
                "provenance_id": "prov:kim_direct",
                "source_dataset": "kim2014",
                "source_row": 41,
                "relationships": '["retained"]',
                "relationship_status": "source_record",
            },
        ]
    ).to_parquet(bundle / "observation_contributors.parquet", index=False)

    out_included = tmp_path / "corpus_included"
    export_training_corpus(
        out_included,
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    receipt_inc = verify_training_corpus(out_included)
    assert receipt_inc["verified"] is True
    assert receipt_inc["n_cross_partition_reuse"] == 0
    assert receipt_inc["benchmark_inline_exclusion_complete"] is True

    audit_inc = json.loads((out_included / "split_audit.json").read_text())
    assert audit_inc["cross_partition_reuse"] == []
    bench = audit_inc["benchmark_contributor_audit"]
    assert bench["n_benchmark_source_rows"] == 2
    assert bench["n_linked_affinity_rows"] == 3
    assert bench["benchmark_exclusion_coverage"]["inline_exclusion_complete"] is True

    # Exporting with exclude_benchmark_partitions excludes all 3 Kim-linked rows and verifies clean.
    out_excluded = tmp_path / "corpus_excluded"
    manifest_ex = export_training_corpus(
        out_excluded,
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
        exclude_benchmark_partitions=[BENCHMARK_PARTITION],
    )
    assert manifest_ex["options"]["exclude_benchmark_partitions"] == [BENCHMARK_PARTITION]
    receipt_ex = verify_training_corpus(out_excluded)
    assert receipt_ex["verified"] is True
    assert receipt_ex["n_benchmark_multi_partition_groups"] == 0
    aff_ex = pd.read_parquet(out_excluded / "binding_affinity.parquet")
    assert set(aff_ex["provenance_id"]).isdisjoint(
        {"prov:kim_tie_a", "prov:kim_tie_b", "prov:kim_direct"}
    )
    audit_ex = json.loads((out_excluded / "split_audit.json").read_text())
    assert audit_ex["benchmark_contributor_audit"]["verdict"] == "no_benchmark_links"
    assert (
        audit_ex["benchmark_contributor_audit"]["benchmark_exclusion_coverage"][
            "n_total_linked_affinity_rows"
        ]
        == 0
    )


def test_audit_benchmark_contributor_splits_validates_inputs() -> None:
    with pytest.raises(ValueError, match="missing required partition_column"):
        audit_benchmark_contributor_splits(pd.DataFrame({"provenance_id": ["a"]}))
    with pytest.raises(ValueError, match="max_sample_groups must be non-negative"):
        audit_benchmark_contributor_splits(
            pd.DataFrame({"split_partition": ["train"]}), max_sample_groups=-1
        )
