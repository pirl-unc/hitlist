"""Regression cases for publication, reader isolation and v2 foreign keys."""

from pathlib import Path

import pyarrow as pa
import pytest

from hitlist.v2 import open_release, verify_release_dir, write_release
from hitlist.v2 import release as module
from hitlist.v2.schema import PROVENANCE_SCHEMA
from tests.test_v2_phase1 import _sample_v2_tables


def replace_column(table, name, values):
    index = table.schema.get_field_index(name)
    field = table.schema.field(index)
    return table.set_column(index, field, pa.array(values, type=field.type))


def provenance(obs_id):
    return pa.Table.from_pylist(
        [
            {
                "source_record_id": "r",
                "obs_id": obs_id,
                "source_dataset": "d",
                "source_row": 1,
                "assay_iri": "i",
                "relationship": "source",
            }
        ],
        schema=PROVENANCE_SCHEMA,
    )


def test_replace_only_owned_destinations(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    notes = root / "notes"
    notes.write_text("keep")
    with pytest.raises(ValueError, match="unrelated"):
        write_release(root, {}, verify=False)
    assert notes.read_text() == "keep"
    notes.rename(tmp_path / "notes")
    write_release(root, {})
    write_release(root, _sample_v2_tables())
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        write_release(link, {})
    with pytest.raises(ValueError, match="Reserved"):
        write_release(root, {}, metadata={"files": {}})
    notes.write_text("still here")
    with pytest.raises(ValueError, match="unrelated"):
        write_release(root, {})
    assert notes.read_text() == "still here"
    assert open_release(root).samples.num_rows == 4


def test_addition_during_verification_is_never_owned(tmp_path, monkeypatch):
    root = tmp_path / "release"
    write_release(root, _sample_v2_tables())
    verify = module.verify_release_dir

    def add_file(path, **kwargs):
        result = verify(path, **kwargs)
        if path == root and kwargs["check_hashes"]:
            (root / "notes").write_text("keep")
        return result

    monkeypatch.setattr(module, "verify_release_dir", add_file)
    with pytest.raises(ValueError, match="changed during publication"):
        write_release(root, {})
    assert (root / "notes").read_text() == "keep"
    assert open_release(root).samples.num_rows == 4


def test_existing_writer_marker_is_left_alone(tmp_path):
    marker = tmp_path / ".release.writer.lock"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        write_release(tmp_path / "release", {})
    assert marker.read_text() == "keep"


def test_failed_install_restores_original(tmp_path, monkeypatch):
    root = tmp_path / "release"
    write_release(root, _sample_v2_tables())
    rename = Path.rename

    def fail(self, target):
        if self.name.startswith(".release-release-") and target == root:
            raise OSError("install failed")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="install failed"):
        write_release(root, {})
    assert open_release(root, verify_hashes=True).samples.num_rows == 4


@pytest.mark.parametrize("cached", [False, True])
def test_stale_reader_rejects_dimensions_and_facts(tmp_path, cached):
    root = tmp_path / "release"
    write_release(root, _sample_v2_tables())
    reader = open_release(root, verify_hashes=True)
    if cached:
        assert reader.samples.num_rows == 4
    write_release(root, {})
    with pytest.raises(RuntimeError, match="Reopen"):
        reader.mhc_ms_peptides(columns=["obs_id"])
    with pytest.raises(RuntimeError, match="Reopen"):
        reader.filter_sample_ids(splits=["train"])
    assert open_release(root).samples.num_rows == 0


def test_replacement_during_read(tmp_path, monkeypatch):
    root = tmp_path / "release"
    write_release(root, _sample_v2_tables())
    reader = open_release(root)
    read = module.pq.read_table

    def replace(path, **kwargs):
        monkeypatch.setattr(module.pq, "read_table", read)
        write_release(root, {})
        return read(path, **kwargs)

    monkeypatch.setattr(module.pq, "read_table", replace)
    with pytest.raises(RuntimeError, match="Reopen"):
        reader.mhc_ms_peptides()


@pytest.mark.parametrize(
    ("side", "obs", "error"),
    [
        ("a", 999999, "dangling"),
        ("a", 102, "different sample"),
        ("b", 100, "different sample"),
    ],
)
def test_paired_comparison_observation_must_belong_to_arm(tmp_path, side, obs, error):
    tables = _sample_v2_tables()
    tables["paired_comparisons.parquet"] = replace_column(
        tables["paired_comparisons.parquet"], f"obs_id_{side}", [obs]
    )
    with pytest.raises(ValueError, match=error):
        write_release(tmp_path / "release", tables)


def test_nullable_endpoints_and_manifest_inventory(tmp_path):
    root = tmp_path / "release"
    tables = _sample_v2_tables()
    tables["paired_comparisons.parquet"] = replace_column(
        tables["paired_comparisons.parquet"], "obs_id_b", [None]
    )
    tables["provenance.parquet"] = pa.concat_tables([provenance(100), provenance(None)])
    write_release(root, tables)
    assert open_release(root, verify_hashes=True).has_provenance
    (root / "provenance.parquet").rename(tmp_path / "lost")
    with pytest.raises(FileNotFoundError, match="provenance"):
        verify_release_dir(root, check_hashes=False)
    with pytest.raises(FileNotFoundError, match="provenance"):
        open_release(root, verify_hashes=True)


def test_provenance_and_profile_references(tmp_path):
    root = tmp_path / "release"
    with pytest.raises(ValueError, match=r"provenance\.obs_id"):
        write_release(root, {"provenance.parquet": provenance(999999)})
    tables = _sample_v2_tables()
    tables.pop("expression.parquet")
    with pytest.raises(ValueError, match="expression_profile_id"):
        write_release(root, tables)
    tables["samples.parquet"] = replace_column(
        tables["samples.parquet"], "expression_profile_id", [""] * 4
    )
    with pytest.raises(ValueError, match="expression provenance"):
        write_release(root, tables)
    tables["samples.parquet"] = replace_column(
        tables["samples.parquet"], "expression_match_tier", [6] * 4
    )
    tables["samples.parquet"] = replace_column(
        tables["samples.parquet"], "expression_backend", ["none"] * 4
    )
    write_release(root, tables)
    assert not open_release(root).has_provenance


def test_replace_verified_older_schema_version_and_preflight_1775(tmp_path):
    """#1775: write_release upgrades verified older schema_version releases (incl. v4 contrasts.parquet -> v5 paired_comparisons.parquet)."""
    import json

    from hitlist.v2 import build_v2_release

    root = tmp_path / "release"
    write_release(root, _sample_v2_tables())
    manifest_path = root / "manifest.json"
    info = json.loads(manifest_path.read_text(encoding="utf-8"))
    info["schema_version"] = 4
    # Simulate a genuine v4 release (contrasts.parquet, no structural_registers.parquet).
    (root / "paired_comparisons.parquet").rename(root / "contrasts.parquet")
    info["files"]["contrasts.parquet"] = info["files"].pop("paired_comparisons.parquet")
    (root / "structural_registers.parquet").unlink()
    info["files"].pop("structural_registers.parquet")
    manifest_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verified prior-schema v4 release (all v4 required tables present & SHA-256 intact) upgrades cleanly in place.
    upgraded = write_release(root, _sample_v2_tables())
    assert upgraded["schema_version"] >= 8
    assert not (root / "contrasts.parquet").exists()
    assert (root / "paired_comparisons.parquet").is_file()
    assert (root / "structural_registers.parquet").is_file()
    assert open_release(root, verify_hashes=True).samples.num_rows == 4

    # Verified prior-schema v7 release (paired_comparisons.parquet, no structural_registers.parquet) also upgrades cleanly.
    info = json.loads(manifest_path.read_text(encoding="utf-8"))
    info["schema_version"] = 7
    (root / "structural_registers.parquet").unlink()
    info["files"].pop("structural_registers.parquet")
    manifest_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    upgraded_v7 = write_release(root, _sample_v2_tables())
    assert upgraded_v7["schema_version"] == 13
    assert (root / "structural_registers.parquet").is_file()

    # Tampered prior-schema release must still be rejected during hash verification.
    info = json.loads(manifest_path.read_text(encoding="utf-8"))
    info["schema_version"] = 4
    (root / "paired_comparisons.parquet").rename(root / "contrasts.parquet")
    info["files"]["contrasts.parquet"] = info["files"].pop("paired_comparisons.parquet")
    (root / "structural_registers.parquet").unlink()
    info["files"].pop("structural_registers.parquet")
    info["files"]["mhc.parquet"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        write_release(root, _sample_v2_tables())

    # build_v2_release preflights unrelated non-empty destinations before reading sources.
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    (unowned / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated"):
        build_v2_release(unowned, bundle_dir=tmp_path / "nonexistent_bundle", verbose=False)
    assert (unowned / "notes.txt").read_text(encoding="utf-8") == "keep"

    # build_v2_release preflights an existing sibling writer lock before reading sources.
    locked = tmp_path / "locked_release"
    (tmp_path / ".locked_release.writer.lock").mkdir()
    with pytest.raises(FileExistsError, match="writer lock"):
        build_v2_release(locked, bundle_dir=tmp_path / "nonexistent_bundle", verbose=False)


def test_verify_release_rejects_detected_ms_row_on_unobserved_sample_1855(tmp_path):
    """verify_release_dir must reject detected MS rows whose sample is labeled ms_id_evidence='unobserved' (#1855)."""
    tables = _sample_v2_tables()
    s_tbl = tables["samples.parquet"]
    tables["samples.parquet"] = replace_column(
        s_tbl, "ms_id_evidence", ["unobserved", "unobserved", "unobserved", ""]
    )
    with pytest.raises(ValueError, match="ms_id_evidence='unobserved'"):
        write_release(tmp_path / "bad_unobs_release", tables)
