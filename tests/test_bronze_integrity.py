import os
import zipfile

import pyarrow as pa
import pytest

from hitlist.v2 import bronze
from tests.test_provenance import _row
from tests.test_scanner import _write_tiny_iedb_csv


@pytest.mark.parametrize("csv_source", [False, True])
def test_failed_publication_cannot_mix_inputs_and_shards(tmp_path, monkeypatch, csv_source):
    path = tmp_path / "source.csv"
    cache = tmp_path / "bronze"

    def set_input(key):
        _write_tiny_iedb_csv(path, [_row(f"assay/{key}", "test")])
        os.utime(path, (1000, 1000))

    def read():
        if csv_source:
            return bronze.ingest_iedb_cedar_bronze("test", path, cache_dir=cache)
        return bronze.ensure_bronze_table(
            "test", [path], lambda: pa.table({"text": [path.read_text()]}), cache_dir=cache
        )

    def fail(*args):
        raise OSError("publication failed")

    set_input(1)
    old = read()
    assert read().cache_hit
    original = old.read_table()
    set_input(2)
    with monkeypatch.context() as m:
        m.setattr(bronze.os, "replace", fail)
        with pytest.raises(OSError, match="publication failed"):
            read()
    set_input(1)
    hit = read()
    assert hit.cache_hit and hit.source_sha256 == old.source_sha256
    assert hit.read_table().equals(original)
    set_input(2)
    replacement = read()
    assert not replacement.cache_hit and not replacement.read_table().equals(original)
    assert old.read_table().equals(original)
    assert read().read_table().equals(replacement.read_table())
    (replacement.path / "part-000.parquet").unlink()
    assert not read().cache_hit


def test_same_size_same_timestamp_different_csv(tmp_path):
    artifacts = []
    for key in [1, 2]:
        path = tmp_path / f"{key}.csv"
        _write_tiny_iedb_csv(path, [_row(f"assay/{key}", "test")])
        os.utime(path, (1000, 1000))
        artifacts.append(
            bronze.ingest_iedb_cedar_bronze("test", path, cache_dir=tmp_path / "cache")
        )
    assert not artifacts[1].cache_hit
    assert not artifacts[0].read_table().equals(artifacts[1].read_table())


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_source_numbers_count_blank_records_not_embedded_newlines(tmp_path, monkeypatch, newline):
    path = tmp_path / "tiny.csv"
    _write_tiny_iedb_csv(
        path, [_row(f"assay/{i}", "a\n\nb" if i == 4 else "plain") for i in range(10)]
    )
    lines = path.read_bytes().splitlines()
    # A full record containing only empty fields is not an empty line.
    empty = b"," * (len(_row("x", "y")) - 1)
    lines[3:3] = [b"", b"", empty]
    lines.insert(-2, b"")
    path.write_bytes(newline.join([*lines, b""]))
    archive = tmp_path / "tiny.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(path, "mhc_ligand_full.csv")
    monkeypatch.setattr(bronze, "_available_cpus", lambda: 4)
    tables = []
    for i, (src, workers) in enumerate([(path, 1), (path, 3), (archive, 1)]):
        a = bronze.ingest_iedb_cedar_bronze(
            f"src{i}", src, cache_dir=tmp_path / "cache", max_workers=workers, min_chunk_bytes=0
        )
        if workers > 1:
            assert a.n_parts > 1
        tables.append(a.read_table())
    assert tables[0]["source_row"].to_pylist() == [1, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]
    assert all(t.equals(tables[0]) for t in tables)
