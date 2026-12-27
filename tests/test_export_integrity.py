"""Synthetic round trips for the export and verification boundary."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.training_export import (
    _dict_to_observations_table,
    _file_digest,
    export_training_export,
    verify_training_export,
)


def export(tmp_path, name, rows, *, group_size=None):
    src = tmp_path / "source"
    src.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(src / f"{name}.parquet", index=False, row_group_size=group_size)
    out = tmp_path / "out"
    export_training_export(out, corpus_dir=src, raw_dataset_dir=src, mhc_catalog={})
    verify_training_export(out)
    return out


def replace_claim(out, name, values):
    """Refresh the checksum to isolate link verification from file integrity."""
    path = out / "contrasts.parquet"
    table = pq.read_table(path)
    index = table.schema.get_field_index(name)
    pq.write_table(table.set_column(index, table.schema.field(index), values), path)
    manifest = out / "manifest.json"
    info = json.loads(manifest.read_text())
    info["tables"]["contrasts"].update(_file_digest(path))
    manifest.write_text(json.dumps(info))


def observation(name, value, **fields):
    return {
        "measurement_id": name,
        "dataset_id": "d",
        "study_id": "study",
        "contrast_group_id": "g",
        "condition_id": "control",
        "control_condition_id": "",
        "biological_replicate": "1",
        "peptide": "AAAAAAA",
        "measured_pool": "pool",
        "acquisition_mode": "dda",
        "measurement_kind": "intensity",
        "quantity_scale": "log2",
        "measurement_unit": "log2",
        "measurement_value": value,
        "split_partition": "train",
    } | fields


@pytest.mark.parametrize(
    "other",
    [
        {"split_partition": "test"},
        {"contrast_group_id": "elsewhere"},
        {"study_id": "other"},
        {"measurement_unit": "other"},
        {"quantity_scale": "linear"},
        {"biological_replicate": "2"},
    ],
)
def test_compatible_control_only(tmp_path, other):
    unrelated = observation("other", 100.0, **other)
    control = observation("right", 4.0)
    tx = observation("treated", 8.0, condition_id="treated", control_condition_id="control")
    for rows in ([unrelated, control, tx], [tx, control, unrelated], [unrelated, tx]):
        out = export(tmp_path, "quantitative_ms", rows, group_size=1)
        pairs = pq.read_table(out / "contrasts.parquet").to_pylist()
        if len(rows) == 2:
            assert pairs == []
        else:
            (pair,) = pairs
            assert pair["obs_id_b"].endswith(":right")
            assert pair["delta_value"] == 4 and pair["split"] == "train"


def test_ambiguous_controls_and_missing_replicate(tmp_path):
    tx = observation("tx", 8.0, condition_id="tx", control_condition_id="control")
    one = observation("one", 4.0, biological_replicate="")
    two = observation("two", 12.0, biological_replicate="")
    out = export(tmp_path, "quantitative_ms", [tx, one])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 1
    with pytest.warns(RuntimeWarning, match="ambiguous controls"):
        out = export(tmp_path, "quantitative_ms", [tx, one, two])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 0
    assert pq.read_table(out / "observations/quantitative_ms_abundance.parquet").num_rows == 3


def test_cross_partition_acquisition_comparison_rejected(tmp_path):
    a = observation("a", 1.0, sample_label="x")
    b = observation("b", 2.0, sample_label="x", acquisition_mode="dia", split_partition="test")
    out = export(tmp_path, "quantitative_ms", [a, b])
    assert pq.read_table(out / "contrasts.parquet").num_rows == 0


def test_processing_contrasts_span_row_groups_and_verify_split(tmp_path):
    a = observation("a", 1.0, arm_id="a", control_arm_id="")
    b = observation("b", 2.0, arm_id="b", control_arm_id="a")
    for rows in ([a, b], [b, a]):
        for size in (1, 2):
            out = export(tmp_path, "processing_assays", rows, group_size=size)
            path = out / "contrasts.parquet"
            table = pq.read_table(path)
            (pair,) = table.to_pylist()
            assert (pair["value_a"], pair["value_b"]) == (2.0, 1.0)
    replace_claim(out, "split", pa.array(["test"]))
    with pytest.raises(ValueError, match="split mismatch"):
        verify_training_export(out)


def test_bulk_partitions(tmp_path):
    rows = [{"source": "d", "split_partition": s} for s in ["train", "val", "test"]]
    out = export(tmp_path, "bulk_proteomics", rows)
    table = pq.read_table(out / "observations/bulk_proteomics.parquet")
    assert table["split"].to_pylist() == ["train", "validation", "test"]
    assert table["unseen_study_val"].to_pylist() == [False, True, False]
    with pytest.raises(ValueError, match="split_partition"):
        export(tmp_path, "bulk_proteomics", [{"source": "d", "split_partition": "typo"}])


def test_nullable_and_required_flags(tmp_path):
    records = [{"is_substrate_n_term": v} for v in ("False", "0", "TRUE", None)]
    out = export(tmp_path, "processing_assays", records)
    table = pq.read_table(out / "observations/antigen_processing.parquet")
    assert table["n_terminus"].to_pylist() == [False, False, True, None]
    for values in (["False", "1"], pa.array(["0", "true"]), [False, True]):
        result = _dict_to_observations_table({"is_below_lod": values}, 2)
        assert result["is_below_lod"].to_pylist() == [False, True]
    for values in ([None], ["tru"], [2]):
        with pytest.raises(ValueError):
            _dict_to_observations_table({"is_below_lod": values}, 1)


@pytest.mark.parametrize(
    ("other", "error"),
    [
        ({"study_id": "another"}, "study_id"),
        ({"dataset_id": "another"}, "dataset_id"),
        ({"peptide": "BBBBBBB"}, "peptide"),
        ({"measurement_value": 99.0}, "value"),
    ],
)
@pytest.mark.parametrize("side", ["a", "b"])
def test_reassigned_endpoint_within_one_split(tmp_path, other, error, side):
    rows = [
        observation("control", 4.0),
        observation("tx", 8.0, condition_id="tx", control_condition_id="control"),
        observation("other", 8.0 if side == "a" else 4.0, condition_id="other", **other),
    ]
    out = export(tmp_path, "quantitative_ms", rows)
    obs = pq.read_table(out / "observations/quantitative_ms_abundance.parquet")
    replace_claim(out, f"obs_id_{side}", obs["observation_id"].slice(2))
    with pytest.raises(ValueError, match=f"{error} mismatch"):
        verify_training_export(out)


def test_shared_control_with_null_value_and_self_link(tmp_path):
    rows = [
        observation("control", None),
        observation("first", 1.0, condition_id="first", control_condition_id="control"),
        observation("second", 2.0, condition_id="second", control_condition_id="control"),
    ]
    out = export(tmp_path, "quantitative_ms", rows, group_size=1)
    contrasts = pq.read_table(out / "contrasts.parquet")
    assert contrasts["value_b"].to_pylist() == [None, None]
    assert len(set(contrasts["obs_id_b"].to_pylist())) == 1
    replace_claim(out, "obs_id_a", contrasts["obs_id_b"])
    with pytest.raises(ValueError, match="itself"):
        verify_training_export(out)
