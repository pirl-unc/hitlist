"""Regression tests for aligned training corpus & lineage split validation (#1651)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from hitlist.cli import main as cli_main
from hitlist.split_audit import assign_lineage_grouped_splits
from hitlist.training_corpus import (
    FACT_TABLES,
    export_training_corpus,
    verify_training_corpus,
)
from tests.test_training_corpus import _write_synthetic_bundle


@pytest.mark.parametrize(
    "split_fractions,expected_active,expected_verdict",
    [
        ((0.0, 0.0, 1.0), {"test"}, "single_partition_only"),
        ((1.0, 0.0, 0.0), {"train"}, "single_partition_only"),
        ((0.0, 1.0, 0.0), {"val"}, "single_partition_only"),
        ((0.8, 0.0, 0.2), {"train", "test"}, "inconclusive"),
        ((0.9, 0.1, 0.0), {"train", "val"}, "inconclusive"),
        ((0.0, 0.3, 0.7), {"val", "test"}, "inconclusive"),
    ],
)
def test_export_training_corpus_allows_inactive_zero_weight_partitions(
    tmp_path: Path,
    split_fractions: tuple[float, float, float],
    expected_active: set[str],
    expected_verdict: str,
) -> None:
    """Zero-weight partitions remain inactive across all fact tables, samples, and audit files."""
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "exported"

    manifest = export_training_corpus(
        out_dir,
        split_fractions=split_fractions,
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    assert manifest["options"]["split_fractions"] == list(split_fractions)

    receipt = verify_training_corpus(out_dir)
    assert receipt["verified"] is True
    assert receipt["n_cross_partition_reuse"] == 0

    inactive = {"train", "val", "test"} - expected_active
    audit = json.loads((out_dir / "split_audit.json").read_text())
    assert audit["cross_partition_reuse"] == []
    assert audit["lineage_registry_sha256"]
    for part in inactive:
        assert audit["n_units_by_partition"][part] == 0
    if len(expected_active) == 1:
        assert audit["verdict"] == expected_verdict
        only_part = next(iter(expected_active))
        assert audit["n_units_by_partition"][only_part] == audit["n_units"]
    else:
        assert audit["verdict"] in {"pass", "inconclusive"}

    for fact_name in FACT_TABLES:
        fdf = pd.read_parquet(out_dir / fact_name)
        seen = set(fdf["split_partition"].dropna().unique())
        assert seen <= expected_active, (fact_name, seen, expected_active)
        assert seen.isdisjoint(inactive), (fact_name, seen, inactive)
        if len(expected_active) == 1:
            assert seen == expected_active

    samples = pd.read_parquet(out_dir / "samples.parquet")
    sample_parts = set(samples["split_partition"].dropna().unique())
    assert sample_parts <= expected_active
    assert sample_parts.isdisjoint(inactive)


def test_verify_training_corpus_rejects_rows_in_inactive_partition(tmp_path: Path) -> None:
    """Tampering a fact row into a 0.0-weight partition fails verification."""
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "exported"
    export_training_corpus(
        out_dir,
        split_fractions=(0.0, 0.0, 1.0),
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    ms_path = out_dir / "ms_presentation.parquet"
    tampered = pd.read_parquet(ms_path)
    tampered.loc[0, "split_partition"] = "train"
    tampered.to_parquet(ms_path, index=False)

    mf_path = out_dir / "manifest.json"
    mf = json.loads(mf_path.read_text())
    raw = ms_path.read_bytes()
    mf["files"]["ms_presentation.parquet"]["sha256"] = hashlib.sha256(raw).hexdigest()
    mf["files"]["ms_presentation.parquet"]["size_bytes"] = len(raw)
    mf_path.write_text(json.dumps(mf, indent=2) + "\n")

    with pytest.raises(ValueError, match="inactive or unknown split_partition"):
        verify_training_corpus(out_dir)


@pytest.mark.parametrize(
    "bad_fractions",
    [
        (-0.1, 0.5, 0.6),
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5),
        (0.25, 0.25, 0.25, 0.25),
        (float("nan"), 0.5, 0.5),
        (float("inf"), 0.0, 0.0),
        (True, False, False),
        "0.8,0.1,0.1",
    ],
)
def test_export_training_corpus_rejects_invalid_split_fractions_before_building(
    tmp_path: Path, bad_fractions
) -> None:
    """Invalid split_fractions fail upfront before touching bundle tables or output_dir."""
    out_dir = tmp_path / "never_created"
    with pytest.raises(
        ValueError,
        match=r"split_fractions must be 3 finite non-negative floats \(train, val, test\) summing to 1\.0",
    ):
        export_training_corpus(
            out_dir,
            split_fractions=bad_fractions,  # type: ignore[arg-type]
            bundle_dir=tmp_path / "missing_bundle",
        )
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "raw_arg", ["0.5,0.5", "-0.1,0.5,0.6", "0.5,-0.1,0.6", "0,0,0", "a,b,c", "nan,0.5,0.5"]
)
def test_cli_export_training_corpus_aligns_split_fraction_validation_message(
    tmp_path: Path, monkeypatch, raw_arg: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hitlist",
            "export",
            "training-corpus",
            "--output-dir",
            str(tmp_path / "cli_bad"),
            f"--split-fractions={raw_arg}",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert "--split-fractions must be 3 comma-separated finite non-negative floats" in str(
        exc_info.value
    )


def test_assign_lineage_grouped_splits_supports_inactive_partitions_and_rejects_invalid() -> None:
    """Direct assign_lineage_grouped_splits aligns with training corpus inactive-partition support."""
    rows = pd.DataFrame(
        {
            "evidence_row_id": ["obs:1", "obs:2", "obs:3", "obs:4"],
            "pmid": [28228285, 31844290, 25576301, 27846572],
            "condition_id": [
                "721_221_hla_a_02_01",
                "721_221_hla_a_02_01",
                "fib_primary_fibroblasts",
                "primary_fibroblasts",
            ],
            "sample_attribution": "curated_sample_label",
            "evidence_kind": "ms",
            "peptide": ["GILGFVFTL", "NLVPMVATV", "SLYNTVATL", "KLQCVDLHV"],
            "mhc_restriction": "HLA-A*02:01",
            "has_peptide_level_allele": True,
        }
    )

    # Single active partition: (0, 0, 1) -> all rows in test, 0 in train/val, audit=None
    assigned_test, summary_test = assign_lineage_grouped_splits(
        rows, fractions={"train": 0.0, "val": 0.0, "test": 1.0}
    )
    assert set(assigned_test["split_partition"].unique()) == {"test"}
    assert summary_test["partition_observation_counts"] == {"train": 0, "val": 0, "test": 4}
    assert summary_test["audit"] is None

    # Two active + one inactive partition: (0.5, 0.0, 0.5) -> zero val rows, lineage kept together
    assigned_two, summary_two = assign_lineage_grouped_splits(
        rows, fractions={"train": 0.5, "val": 0.0, "test": 0.5}
    )
    assert set(assigned_two["split_partition"].unique()) == {"train", "test"}
    assert summary_two["partition_observation_counts"]["val"] == 0
    by_id = assigned_two.set_index("evidence_row_id")["split_partition"].to_dict()
    assert by_id["obs:1"] == by_id["obs:2"]
    assert by_id["obs:3"] == by_id["obs:4"]
    assert summary_two["audit"]["verdict"] == "pass"

    # Invalid fractions rejected cleanly
    with pytest.raises(ValueError, match="at least one target partition"):
        assign_lineage_grouped_splits(rows, fractions={})
    with pytest.raises(ValueError, match="At least one partition fraction must be positive"):
        assign_lineage_grouped_splits(rows, fractions={"train": 0.0, "val": 0.0, "test": 0.0})
    for bad in (
        {"train": -0.5, "test": 1.5},
        {"train": float("nan"), "test": 1.0},
        {"train": float("inf"), "test": 1.0},
        {"train": True, "test": 1.0},
    ):
        with pytest.raises(ValueError, match="finite non-negative numbers"):
            assign_lineage_grouped_splits(rows, fractions=bad)
