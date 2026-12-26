"""Independent source workers preserve source partitions and contributor graphs."""

import multiprocessing

import pandas as pd
import pyarrow as pa
import pytest

from hitlist import _source_scan as workers
from hitlist.builder import _CONCAT_PROMOTE_OPTIONS, _drop_duplicate_iris
from hitlist.provenance import ContributorCollector, ProvenanceStorageError
from tests.test_provenance import _row
from tests.test_scanner import _write_tiny_iedb_csv


def _sources(tmp_path, *, large=False, compressible=False):
    paths = {name: tmp_path / f"{name}.csv" for name in ("iedb", "cedar")}
    for name, path in paths.items():
        rows = [_row("shared"), _row("shared", "copy metadata"), _row(""), _row(f"{name}:only")]
        rows[2][2] = "reported-reference"
        if large:
            rows = [_row(f"{name}:{index}") for index in range(10)]
            for index, row in enumerate(rows):
                if compressible:
                    comment = "x" * 90000 + str(index)
                else:
                    import random
                    import string

                    comment = "".join(
                        random.Random(index).choices(string.ascii_letters + string.digits, k=90000)
                    )
                row[15] = "unrelated comment " + comment
        _write_tiny_iedb_csv(path, rows)
    return paths


def _build(paths, scratch, output, monkeypatch, parallel, *, limit=64 * 1024**2):
    monkeypatch.setattr(workers, "_admit_workers", lambda _: parallel)
    with ContributorCollector(
        scratch_dir=scratch, max_scratch_bytes=limit, min_free_bytes=0
    ) as collector:
        sources = workers.scan_sources(paths, collector)
        assert collector.max_scratch_bytes == limit
        tables = [parts[0] for _, parts in sources if parts[0] is not None]
        frame = pa.concat_tables(tables, promote_options=_CONCAT_PROMOTE_OPTIONS).to_pandas()
        frame = _drop_duplicate_iris(frame, "MS", provenance=collector)
        collector.write([frame], output)
        assert not list(scratch.glob("hitlist-scan-*"))
    return sources, frame


def test_parallel_sources_match_serial_partitions_and_cross_source_graph(tmp_path, monkeypatch):
    paths = _sources(tmp_path)
    serial, serial_frame = _build(
        paths, tmp_path / "scratch", tmp_path / "serial.parquet", monkeypatch, False
    )
    parallel, parallel_frame = _build(
        paths, tmp_path / "scratch", tmp_path / "parallel.parquet", monkeypatch, True
    )
    assert [name for name, _ in parallel] == ["iedb", "cedar"]
    # IEDB partitions are identical; serial CEDAR may redirect cross-source
    # duplicates early (#63), so post-dedup frames and contributor parquets
    # must match identically.
    (_, serial_iedb), (_, serial_cedar) = serial
    (_, parallel_iedb), (_, parallel_cedar) = parallel
    for a, b in zip(serial_iedb[:-1], parallel_iedb[:-1]):
        if a is None:
            assert b is None
        else:
            pd.testing.assert_frame_equal(a.to_pandas(), b.to_pandas())
    pd.testing.assert_frame_equal(serial_iedb[-1], parallel_iedb[-1])
    assert serial_cedar[0].num_rows < parallel_cedar[0].num_rows
    pd.testing.assert_frame_equal(serial_frame, parallel_frame)
    assert (tmp_path / "serial.parquet").read_bytes() == (
        tmp_path / "parallel.parquet"
    ).read_bytes()


def test_known_assay_index_early_cedar_dedup_preserves_contributors_and_edge_cases(
    tmp_path, monkeypatch
):
    """#63 Phase 2: early CEDAR duplicate redirection must preserve exact
    post-dedup frames and byte-for-byte identical contributor graphs across:
    - standard http/https cross-host /assay/<int> duplicates (sorted & reverse-sorted)
    - within-CEDAR duplicates of a cross-source duplicate (assay_copy + database_copy)
    - cross-bucket same-IRI rows (MS in IEDB vs binding in CEDAR -> NOT skipped)
    - non-standard custom IRI paths
    - out-of-bitset-range assay IDs (>= 2**25).
    """
    iedb_path = tmp_path / "iedb.csv"
    cedar_path = tmp_path / "cedar.csv"

    iedb_rows = [
        _row("http://www.iedb.org/assay/100"),
        _row("http://www.iedb.org/assay/200"),
        _row("http://www.iedb.org/assay/300"),
        _row("http://www.iedb.org/assay/50000000"),  # >= 2**25 (outside bitset)
        _row("http://www.iedb.org/custom/alpha"),
    ]
    # Binding row for /assay/300 in CEDAR (different bucket than MS in IEDB).
    cedar_binding = _row("https://cedar.iedb.org/assay/300")
    cedar_binding[22] = "purified MHC/competitive/fluorescence"
    cedar_binding[23] = "half maximal inhibitory concentration (IC50)"

    cedar_rows = [
        _row("https://cedar.iedb.org/assay/200"),  # out-of-order relative to 100 below
        _row("https://cedar.iedb.org/assay/200", "within-cedar copy"),
        _row("https://cedar.iedb.org/assay/100"),
        _row("https://cedar.iedb.org/assay/50000000"),
        _row("https://cedar.iedb.org/assay/50000000", "within-cedar large-id copy"),
        _row("https://cedar.iedb.org/custom/alpha"),
        cedar_binding,
        _row("https://cedar.iedb.org/assay/999"),  # CEDAR-only row
    ]
    _write_tiny_iedb_csv(iedb_path, iedb_rows)
    _write_tiny_iedb_csv(cedar_path, cedar_rows)
    paths = {"iedb": iedb_path, "cedar": cedar_path}

    def run_mode(parallel: bool, out_name: str):
        monkeypatch.setattr(workers, "_admit_workers", lambda _: parallel)
        with ContributorCollector(
            scratch_dir=tmp_path / f"scratch_{out_name}",
            max_scratch_bytes=64 * 1024**2,
            min_free_bytes=0,
        ) as collector:
            sources = workers.scan_sources(paths, collector)
            frames = []
            for part_idx, label in ((0, "MS"), (1, "binding"), (2, "other")):
                tbls = [parts[part_idx] for _, parts in sources if parts[part_idx] is not None]
                if tbls:
                    df = pa.concat_tables(tbls, promote_options=_CONCAT_PROMOTE_OPTIONS).to_pandas()
                    df = _drop_duplicate_iris(df, label, provenance=collector)
                    frames.append(df)
                else:
                    frames.append(pd.DataFrame())
            collector.write(frames, tmp_path / f"{out_name}.parquet")
        return frames

    serial_frames = run_mode(False, "serial_edge")
    parallel_frames = run_mode(True, "parallel_edge")

    for sf, pf in zip(serial_frames, parallel_frames):
        pd.testing.assert_frame_equal(sf, pf, check_categorical=False)
    # Cross-bucket /assay/300 survived in binding (1 row) AND in MS (1 row).
    assert len(serial_frames[0]) == 6  # 5 IEDB MS + 1 CEDAR-only (/assay/999)
    assert len(serial_frames[1]) == 1  # /assay/300 binding from CEDAR
    assert (tmp_path / "serial_edge.parquet").read_bytes() == (
        tmp_path / "parallel_edge.parquet"
    ).read_bytes()


def test_ipc_reservation_exhaustion_retries_serial_before_graph_import(
    tmp_path, monkeypatch, capsys
):
    paths = _sources(tmp_path, large=True)
    _, expected = _build(
        paths,
        tmp_path / "scratch",
        tmp_path / "serial.parquet",
        monkeypatch,
        False,
        limit=2 * 1024**2,
    )
    _, actual = _build(
        paths,
        tmp_path / "scratch",
        tmp_path / "retry.parquet",
        monkeypatch,
        True,
        limit=2 * 1024**2,
    )
    assert "retrying source scans serially" in capsys.readouterr().out
    pd.testing.assert_frame_equal(actual, expected)
    assert (tmp_path / "serial.parquet").read_bytes() == (tmp_path / "retry.parquet").read_bytes()


def test_worker_failure_reaps_children_and_preserves_published_output(tmp_path, monkeypatch):
    paths = _sources(tmp_path)
    paths["cedar"].write_text("unrecognized\nheader\n")
    output = tmp_path / "published.parquet"
    output.write_bytes(b"published")
    before = {process.pid for process in multiprocessing.active_children()}
    monkeypatch.setattr(workers, "_admit_workers", lambda _: True)
    scratch = tmp_path / "scratch"
    with (
        pytest.raises(RuntimeError, match="resolve column"),
        ContributorCollector(
            scratch_dir=scratch, max_scratch_bytes=64 * 1024**2, min_free_bytes=0
        ) as collector,
    ):
        workers.scan_sources(paths, collector)
    assert {process.pid for process in multiprocessing.active_children()} <= before
    assert output.read_bytes() == b"published"
    assert not list(scratch.iterdir())


@pytest.mark.parametrize(
    "available,cpus,requested,expected",
    [
        (None, 8, "2", False),
        (9 * 1024**3, 8, "2", False),
        (10 * 1024**3, 8, "2", True),
        (16 * 1024**3, 1, "2", False),
        (16 * 1024**3, 8, "1", False),
        (16 * 1024**3, 8, "8", True),
    ],
)
def test_source_worker_admission_preserves_headroom(
    tmp_path, monkeypatch, available, cpus, requested, expected
):
    paths = _sources(tmp_path)
    monkeypatch.setattr(workers, "_available_memory", lambda: available)
    monkeypatch.setattr(workers, "_available_cpus", lambda: cpus)
    monkeypatch.setenv("HITLIST_SCAN_WORKERS", requested)
    assert workers._admit_workers(list(paths.items())) is expected
    assert not workers._admit_workers(list(paths.items())[:1])


def test_snapshot_merge_offsets_payload_blocks_and_retains_donor_links(tmp_path):
    roots = []
    sources = {}
    for dataset in ("a", "b"):
        source = tmp_path / f"{dataset}.csv"
        source.write_text("source\n")
        sources[dataset] = source
    for mode in ("serial", "merged"):
        roots = []
        with ContributorCollector(scratch_dir=tmp_path) as parent:
            for dataset, source in sources.items():

                def capture(collector, dataset=dataset, source=source):
                    collector.register_source(dataset, source)
                    collector._CAPTURE_BATCH_ROWS = 2
                    first = collector.record(dataset, 1, {"pmid": "001"}, ["first", "é"])
                    copy = collector.record(dataset, 2, {}, ["copy"])
                    collector.redirect(copy, first, "assay_copy")
                    collector.redirect(first, copy, "database_copy")
                    return [collector.observe(first, label) for label in ("donor a", "donor b")]

                if mode == "serial":
                    roots.extend(capture(parent))
                else:
                    with ContributorCollector(scratch_dir=tmp_path) as child:
                        roots.extend(capture(child))
                        snapshot = tmp_path / f"{dataset}.sqlite"
                        metadata = child._export_snapshot(snapshot)
                    parent._import_snapshot(snapshot, metadata)
                    snapshot.unlink()
            # Capture after importing both snapshots to exercise the new offset.
            roots.append(parent.observe(parent.record("later", 1, {}, ["after imports"])))
            parent.write([pd.DataFrame({"provenance_id": roots})], tmp_path / f"{mode}.parquet")
    assert (tmp_path / "serial.parquet").read_bytes() == (tmp_path / "merged.parquet").read_bytes()


def test_worker_result_reservation_is_bounded(tmp_path):
    with pytest.raises(ProvenanceStorageError, match="reservation"):
        workers._write_result(tmp_path, {"value": "x" * workers._RESULT_BYTES})
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("failure", ["cancel", "identity", "inventory", "corrupt"])
def test_source_failure_before_import_cleans_owned_scratch(tmp_path, monkeypatch, failure):
    import json
    import sqlite3

    paths = _sources(tmp_path)
    scratch = tmp_path / "scratch"
    before = {process.pid for process in multiprocessing.active_children()}
    wait = workers._wait_workers

    def fail(jobs):
        if failure == "cancel":
            raise KeyboardInterrupt
        wait(jobs)
        directory = jobs[0][1]
        if failure == "corrupt":
            (directory / "graph.sqlite").write_bytes(b"not SQLite")
        elif failure == "inventory":
            (directory / "unexpected").touch()
        else:
            path = directory / "result.json"
            data = json.loads(path.read_text())
            data["sources"]["iedb"]["path"] = "a different source"
            path.write_text(json.dumps(data))

    monkeypatch.setattr(workers, "_admit_workers", lambda _: True)
    monkeypatch.setattr(workers, "_wait_workers", fail)
    error = {"cancel": KeyboardInterrupt, "corrupt": sqlite3.DatabaseError}.get(failure, ValueError)
    with (
        pytest.raises(error),
        ContributorCollector(scratch_dir=scratch, min_free_bytes=0) as collector,
    ):
        workers.scan_sources(paths, collector)
    assert {process.pid for process in multiprocessing.active_children()} <= before
    assert not list(scratch.iterdir())


@pytest.mark.parametrize(
    "contents,expected",
    [
        (
            {
                "/proc/meminfo": "MemAvailable: 999999999 kB\n",
                "/sys/fs/cgroup/memory.max": "64000",
                "/sys/fs/cgroup/memory.current": "7000",
            },
            57000,
        ),
        (
            {"/proc/meminfo": "MemAvailable: 999999999 kB\n", "/sys/fs/cgroup/memory.max": "bad"},
            None,
        ),
        ({"/proc/meminfo": "MemAvailable: 1000 kB\n", "/sys/fs/cgroup/memory.max": "max"}, 1024000),
        ({"/proc/meminfo": "MemTotal: 1000 kB\n"}, None),
    ],
)
def test_memory_admission_caps_host_capacity_and_fails_closed(monkeypatch, contents, expected):
    contents = {
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        **contents,
    }
    monkeypatch.setattr(workers.sys, "platform", "linux")
    monkeypatch.setattr(workers.Path, "exists", lambda path: str(path) in contents)
    monkeypatch.setattr(workers.Path, "read_text", lambda path: contents[str(path)])
    assert workers._available_memory() == expected


@pytest.mark.parametrize("unified", [True, False])
def test_nested_cgroup_and_ancestor_limits_bound_admission(monkeypatch, unified):
    gib = 1024**3
    root = "/sys/fs/cgroup"
    contents = {
        "/proc/meminfo": f"MemAvailable: {200 * gib // 1024} kB\n",
        "/proc/self/cgroup": "0::/service/task\n" if unified else "4:memory,cpu:/service/task\n",
        "/proc/self/mountinfo": f"1 0 0:1 / {root} rw - cgroup2 cgroup rw\n"
        if unified
        else f"1 0 0:1 / {root} rw - cgroup cgroup rw,memory,cpu\n",
    }
    for location, limit, used, cpus in [
        ("", 100, 4, 8),
        ("/service", 40, 10, 1),
        ("/service/task", 64, 2, 4),
    ]:
        path = root + location
        if unified:
            contents.update(
                {
                    path + "/memory.max": str(limit * gib),
                    path + "/memory.current": str(used * gib),
                    path + "/cpu.max": f"{cpus * 100000} 100000",
                }
            )
        else:
            contents.update(
                {
                    path + "/memory.limit_in_bytes": str(limit * gib),
                    path + "/memory.usage_in_bytes": str(used * gib),
                    path + "/cpu.cfs_quota_us": str(cpus * 100000),
                    path + "/cpu.cfs_period_us": "100000",
                }
            )
    monkeypatch.setattr(workers.sys, "platform", "linux")
    monkeypatch.setattr(workers.os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(workers.Path, "exists", lambda path: str(path) in contents)
    monkeypatch.setattr(workers.Path, "read_text", lambda path: contents[str(path)])
    assert workers._available_memory() == 30 * gib
    assert workers._available_cpus() == 1
    contents["/proc/self/cgroup"] = "invalid"
    assert workers._available_memory() is None
    assert workers._available_cpus() == 1


def test_hybrid_cgroup_prefers_the_controllers_v1_membership(monkeypatch):
    contents = {
        "/proc/self/cgroup": "0::/unified\n4:memory,cpu:/service/task\n",
        "/proc/self/mountinfo": (
            "1 0 0:1 / /sys/fs/cgroup/unified rw - cgroup2 cgroup rw\n"
            "2 0 0:2 /service /sys/fs/cgroup/legacy rw - cgroup cgroup rw,memory,cpu\n"
        ),
    }
    monkeypatch.setattr(workers.Path, "read_text", lambda path: contents[str(path)])
    unified, directories = workers._cgroup_directories("memory")
    assert not unified
    assert list(map(str, directories)) == [
        "/sys/fs/cgroup/legacy/task",
        "/sys/fs/cgroup/legacy",
    ]


def test_owned_empty_schema_releases_arrow_buffers_and_preserves_metadata():
    frame = pd.DataFrame(
        {
            "value": ["a" * 1000000, "b" * 1000000, "c" * 1000000],
            "nullable": pd.Series(["a", None, "b"], dtype="string[pyarrow]"),
            "category": pd.Categorical(["b", "a", "b"], categories=["b", "a"], ordered=True),
            "integer": pd.Series([1, None, 3], dtype="Int64"),
            "time": pd.to_datetime(["2026-01-01"] * 3, utc=True),
        }
    )
    frame.index.name = "source row"
    frame.columns.name = "source field"
    frame.attrs = {"origin": {"dataset": "fixture"}}
    original = frame.iloc[:0].copy()
    assert original["value"].array._pa_array.chunk(0).buffers()[-1].size == 3000000
    owned = workers._owned_empty_schema(original)
    pd.testing.assert_frame_equal(original, owned)
    assert owned.attrs == original.attrs
    assert owned.attrs is not original.attrs
    for name in ("value", "nullable"):
        for chunk in owned[name].array._pa_array.chunks:
            assert chunk.buffers()[-1] is None or chunk.buffers()[-1].size == 0
    with pytest.raises(ValueError, match="empty source schema"):
        workers._owned_empty_schema(frame)


def test_compressed_source_transfers_fit_the_existing_reservation(tmp_path, monkeypatch, capsys):
    paths = _sources(tmp_path, large=True, compressible=True)
    _, expected = _build(
        paths,
        tmp_path / "scratch",
        tmp_path / "serial.parquet",
        monkeypatch,
        False,
        limit=2 * 1024**2,
    )
    _, actual = _build(
        paths,
        tmp_path / "scratch",
        tmp_path / "parallel.parquet",
        monkeypatch,
        True,
        limit=2 * 1024**2,
    )
    output = capsys.readouterr().out
    assert "two source workers" in output
    assert "retrying source scans serially" not in output
    pd.testing.assert_frame_equal(actual, expected)
    assert (tmp_path / "serial.parquet").read_bytes() == (
        tmp_path / "parallel.parquet"
    ).read_bytes()


def test_cedar_mutation_claim_survives_early_and_parallel_dedup(tmp_path, monkeypatch):
    import csv

    paths = _sources(tmp_path)
    path = paths["cedar"]
    with path.open() as handle:
        category, fields, *rows = csv.reader(handle)
    width = len(fields)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*category, "Epitope", "Epitope"])
        writer.writerow([*fields, "Mutation", "Molecule Parent"])
        for i, row in enumerate(rows):
            writer.writerow(
                row + [""] * (width - len(row)) + (["R175H", "p53"] if i == 0 else ["", ""])
            )
    for parallel in [False, True]:
        _, frame = _build(
            paths, tmp_path / "scratch", tmp_path / f"{parallel}.parquet", monkeypatch, parallel
        )
        claimed = frame[frame.epitope_mutation_raw.ne("")]
        assert list(claimed.source) == ["iedb"]
        assert list(claimed.epitope_mutation_raw) == ["R175H"]
        assert list(claimed.cedar_parent_raw) == ["p53"]


def test_macos_available_memory_includes_inactive_and_purgeable_pages(monkeypatch):
    """#1737: macOS reclaimable memory must include inactive and purgeable pages."""
    import subprocess

    vm_stat_stdout = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                     1000.\n"
        "Pages active:                                 400000.\n"
        "Pages inactive:                               300000.\n"
        "Pages speculative:                              2000.\n"
        "Pages wired down:                             150000.\n"
        "Pages purgeable:                                5000.\n"
    )
    monkeypatch.setattr(workers.sys, "platform", "darwin")
    monkeypatch.setattr(workers.os, "sysconf", lambda _: 16384)
    monkeypatch.setattr(
        workers.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=vm_stat_stdout),
    )
    assert workers._available_memory() == (1000 + 2000 + 300000 + 5000) * 16384


@pytest.mark.parametrize(
    "available_gib,cpus,file_mb,requested,expected",
    [
        (None, 8, 512, None, 1),
        (16, 1, 512, None, 1),
        (16, 8, 512, "1", 1),
        (16, 8, 10, None, 1),  # below default 64 MiB chunk threshold
        (6, 10, 10240, None, 3),  # busy 32 GiB laptop with ~6 GiB reclaimable
        (16, 10, 10240, None, 8),  # default cap of 8 chunk workers
        (32, 16, 10240, "12", 12),  # explicit override scales to 12
        (3, 8, 10240, None, 1),  # tight memory falls back cleanly to serial
    ],
)
def test_select_chunk_workers_scales_with_cpus_and_memory(
    tmp_path, monkeypatch, available_gib, cpus, file_mb, requested, expected
):
    dummy = tmp_path / "dummy.csv"
    dummy.write_text("h1\nh2\n")
    real_stat = dummy.stat()

    class _FakeStat:
        st_size = file_mb * 1024**2
        st_mode = real_stat.st_mode

    monkeypatch.setattr(workers.Path, "stat", lambda self, *a, **kw: _FakeStat())
    monkeypatch.setattr(workers.zipfile, "is_zipfile", lambda _: False)
    monkeypatch.setattr(
        workers,
        "_available_memory",
        lambda: None if available_gib is None else available_gib * 1024**3,
    )
    monkeypatch.setattr(workers, "_available_cpus", lambda: cpus)
    monkeypatch.delenv("HITLIST_SCAN_WORKERS", raising=False)
    monkeypatch.delenv("HITLIST_BUILD_WORKERS", raising=False)
    monkeypatch.delenv("HITLIST_SCAN_CHUNK_MIN_MB", raising=False)
    if requested is not None:
        monkeypatch.setenv("HITLIST_SCAN_WORKERS", requested)
    assert workers._select_chunk_workers(dummy) == expected


@pytest.mark.parametrize("newline,bom,trailing_nl", [("\n", False, True), ("\r\n", True, False)])
def test_plan_csv_chunks_handles_rfc4180_edge_cases_across_block_boundaries(
    tmp_path, newline, bom, trailing_nl
):
    """#1737: byte-range planner must preserve exact rows + 1-based row numbers
    across multiline quoted fields, escaped ``""``, CRLF, UTF-8 BOM, missing
    trailing newline, and tiny read blocks that cut through quotes/CRLF.
    """
    import csv

    from hitlist.scanner import _open_csv

    path = tmp_path / "rfc4180.csv"
    rows_in = [
        _row("http://www.iedb.org/assay/1", 'line1\nline2 with "quotes"'),
        _row("http://www.iedb.org/assay/2", 'escaped "" inside\r\nmultiline'),
        _row("http://www.iedb.org/assay/3", "plain unicode café"),
        _row("http://www.iedb.org/assay/4", "a\nb\nc"),
        _row("http://www.iedb.org/assay/5", ""),
        _row("http://www.iedb.org/assay/6", 'trailing ""quote""'),
    ]
    _write_tiny_iedb_csv(path, rows_in)
    raw_text = path.read_text(encoding="utf-8")
    if newline == "\r\n":
        raw_text = raw_text.replace("\r\n", "\n").replace("\n", "\r\n")
    if not trailing_nl:
        raw_text = raw_text.rstrip("\r\n")
    raw_bytes = (b"\xef\xbb\xbf" if bom else b"") + raw_text.encode("utf-8")
    path.write_bytes(raw_bytes)

    # Read reference serial rows.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        next(reader)
        expected = list(enumerate(reader, 1))

    # Exercise tiny block_bytes so block boundaries slice through "", \r\n, and quoted \n.
    chunks, digest = workers._plan_csv_chunks(path, n_chunks=3, block_bytes=23)
    assert chunks is not None
    assert len(chunks) >= 2
    assert digest["size_bytes"] == len(raw_bytes)

    actual = []
    for start_b, end_b, start_row in chunks:
        reader, _, _, fh = _open_csv(path, byte_range=(start_b, end_b))
        try:
            for row_num, row in enumerate(reader, start_row):
                actual.append((row_num, row))
        finally:
            fh.close()
    assert actual == expected


def test_plan_csv_chunks_falls_back_on_unclosed_quote_or_bare_cr(tmp_path):
    unclosed = tmp_path / "unclosed.csv"
    unclosed.write_bytes(b'cat1,cat2\nf1,f2\na,"unclosed\n')
    chunks, _ = workers._plan_csv_chunks(unclosed, n_chunks=2, block_bytes=7)
    assert chunks is None

    bare_cr = tmp_path / "bare_cr.csv"
    bare_cr.write_bytes(b"cat1,cat2\nf1,f2\na,b\rc,d\n")
    chunks, _ = workers._plan_csv_chunks(bare_cr, n_chunks=2, block_bytes=7)
    assert chunks is None


def test_chunk_parallel_sources_match_serial_byte_for_byte_with_cross_chunk_and_cedar_dedup(
    tmp_path, monkeypatch, capsys
):
    """#1737: chunk-parallel IEDB + CEDAR scan must produce byte-for-byte identical
    MS/binding/other frames and contributor parquet vs serial mode, including:
    - cross-chunk intra-source assay_copy duplicates in IEDB and CEDAR
    - KnownAssayIndex persistence & early CEDAR duplicate redirection across chunks
    - cross-chunk CEDAR duplicate of an early-skipped row (database_copy + assay_copy)
    - CEDAR mutation claims surviving chunk-parallel early dedup
    - non-empty binding + other partitions across chunks.
    """
    import csv

    iedb_path = tmp_path / "iedb.csv"
    cedar_path = tmp_path / "cedar.csv"

    def _binding_row(iri: str, comment: str = ""):
        r = _row(iri, comment)
        r[22] = "purified MHC/competitive/fluorescence"
        r[23] = "half maximal inhibitory concentration (IC50)"
        return r

    iedb_rows = [
        _row("http://www.iedb.org/assay/100", "chunk0 winner"),
        _row("http://www.iedb.org/assay/101", "chunk0 unique"),
        _row("http://www.iedb.org/assay/102", "multiline\ncomment in chunk0"),
        _binding_row("http://www.iedb.org/assay/200", "binding winner"),
        _row("http://www.iedb.org/assay/103", "middle row"),
        _row("http://www.iedb.org/assay/104", "middle row 2"),
        _row("http://www.iedb.org/assay/100", "cross-chunk assay_copy of 100"),
        _row("http://www.iedb.org/assay/100", "second copy in later chunk"),
        _binding_row("http://www.iedb.org/assay/200", "cross-chunk binding assay_copy"),
        _row("http://www.iedb.org/assay/105", "iedb-only tail"),
        _row("", "blank iri row"),
    ]
    _write_tiny_iedb_csv(iedb_path, iedb_rows)

    cedar_rows = [
        _row("https://cedar.iedb.org/assay/100", "cedar early-skip first"),
        _row("https://cedar.iedb.org/assay/101", "cedar mutation claim row"),
        _row("https://cedar.iedb.org/assay/300", "cedar-only chunk0"),
        _binding_row("https://cedar.iedb.org/assay/200", "cedar binding early-skip"),
        _row("https://cedar.iedb.org/assay/301", "cedar-only middle"),
        _row("https://cedar.iedb.org/assay/100", "cross-chunk dup of early-skipped 100"),
        _row("https://cedar.iedb.org/assay/300", "cross-chunk dup of cedar-only 300"),
        _row("https://cedar.iedb.org/assay/302", "cedar-only tail"),
    ]
    _write_tiny_iedb_csv(cedar_path, cedar_rows)
    # Add CEDAR mutation columns on row index 1 (assay/101).
    with cedar_path.open() as handle:
        cat, fields, *raw_rows = csv.reader(handle)
    width = len(fields)
    with cedar_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*cat, "Epitope", "Epitope"])
        writer.writerow([*fields, "Mutation", "Molecule Parent"])
        for i, r in enumerate(raw_rows):
            writer.writerow(
                r + [""] * (width - len(r)) + (["G12D", "KRAS"] if i == 1 else ["", ""])
            )

    paths = {"iedb": iedb_path, "cedar": cedar_path}

    def _run(n_workers: int, tag: str):
        monkeypatch.setenv("HITLIST_SCAN_WORKERS", str(n_workers))
        monkeypatch.setenv("HITLIST_SCAN_CHUNK_MIN_MB", "0")
        monkeypatch.setattr(workers, "_available_cpus", lambda: 8)
        monkeypatch.setattr(workers, "_available_memory", lambda: 16 * 1024**3)
        with ContributorCollector(
            scratch_dir=tmp_path / f"scratch_{tag}",
            max_scratch_bytes=64 * 1024**2,
            min_free_bytes=0,
        ) as collector:
            scanned = workers.scan_sources(paths, collector)
            assert collector.max_scratch_bytes == 64 * 1024**2
            assert not list((tmp_path / f"scratch_{tag}").glob("hitlist-scan-*"))
            frames = []
            for p_idx, label in ((0, "MS"), (1, "binding"), (2, "other")):
                tbls = [parts[p_idx] for _, parts in scanned if parts[p_idx] is not None]
                if tbls:
                    df = pa.concat_tables(tbls, promote_options=_CONCAT_PROMOTE_OPTIONS).to_pandas()
                    df = _drop_duplicate_iris(df, label, provenance=collector)
                    frames.append(df)
                else:
                    frames.append(pd.DataFrame())
            collector.write(frames, tmp_path / f"{tag}.parquet")
        return frames

    serial_frames = _run(1, "chunk_serial")
    capsys.readouterr()
    chunk_frames = _run(3, "chunk_parallel")
    out = capsys.readouterr().out
    assert "chunk workers" in out

    for sf, cf in zip(serial_frames, chunk_frames):
        pd.testing.assert_frame_equal(sf, cf, check_categorical=False)
    claimed = chunk_frames[0][chunk_frames[0]["epitope_mutation_raw"].ne("")]
    assert list(claimed["source"]) == ["iedb"]
    assert list(claimed["epitope_mutation_raw"]) == ["G12D"]
    assert (tmp_path / "chunk_serial.parquet").read_bytes() == (
        tmp_path / "chunk_parallel.parquet"
    ).read_bytes()


def test_chunk_parallel_scratch_exhaustion_falls_back_to_serial(tmp_path, monkeypatch, capsys):
    """#1737: insufficient scratch budget in chunk workers falls back cleanly before import."""
    paths = _sources(tmp_path, large=True)

    def _run(n_workers: int, tag: str):
        monkeypatch.setenv("HITLIST_SCAN_WORKERS", str(n_workers))
        monkeypatch.setenv("HITLIST_SCAN_CHUNK_MIN_MB", "0")
        monkeypatch.setattr(workers, "_available_cpus", lambda: 8)
        monkeypatch.setattr(workers, "_available_memory", lambda: 16 * 1024**3)
        with ContributorCollector(
            scratch_dir=tmp_path / f"scratch_{tag}",
            max_scratch_bytes=2 * 1024**2,
            min_free_bytes=0,
        ) as collector:
            scanned = workers.scan_sources(paths, collector)
            assert collector.max_scratch_bytes == 2 * 1024**2
            tables = [parts[0] for _, parts in scanned if parts[0] is not None]
            frame = pa.concat_tables(tables, promote_options=_CONCAT_PROMOTE_OPTIONS).to_pandas()
            frame = _drop_duplicate_iris(frame, "MS", provenance=collector)
            collector.write([frame], tmp_path / f"{tag}.parquet")
        return frame

    expected = _run(1, "chunk_cap_serial")
    capsys.readouterr()
    actual = _run(3, "chunk_cap_parallel")
    assert "retrying" in capsys.readouterr().out
    pd.testing.assert_frame_equal(actual, expected)
    assert (tmp_path / "chunk_cap_serial.parquet").read_bytes() == (
        tmp_path / "chunk_cap_parallel.parquet"
    ).read_bytes()


def test_parallel_aux_builds_write_staged_bulk_and_line_expression(tmp_path, monkeypatch):
    """#1737: background aux workers activate staging and respect monkeypatch guards."""
    from hitlist import builder
    from hitlist.dataset import _stage, dataset_path
    from hitlist.downloads import set_data_dir

    data_root = tmp_path / "cache"
    staging_dir = tmp_path / "staging"
    data_root.mkdir()
    staging_dir.mkdir()
    set_data_dir(data_root)
    monkeypatch.setenv("HITLIST_PARALLEL_AUX_BUILDS", "force")

    # Outside staging -> never spawns background aux builds.
    assert not builder._should_parallel_aux_builds({})

    with _stage(staging_dir, data_root.absolute()):
        assert builder._should_parallel_aux_builds({})
        monkeypatch.setenv("HITLIST_PARALLEL_AUX_BUILDS", "0")
        assert not builder._should_parallel_aux_builds({})
        monkeypatch.setenv("HITLIST_PARALLEL_AUX_BUILDS", "force")

        # Monkeypatched builders stay in-process so unit test stubs still work.
        def _fake_bulk(verbose: bool = False):
            df = pd.DataFrame({"granularity": ["protein"], "gene_symbol": ["TP53"]})
            df.to_parquet(builder._bulk_proteomics_path(), index=False)
            return df

        def _fake_expr(verbose: bool = False):
            df = pd.DataFrame({"line_key": ["HeLa"], "gene_name": ["TP53"], "tpm": [42.0]})
            df.to_parquet(builder._line_expression_path(), index=False)
            return df

        monkeypatch.setattr(builder, "build_bulk_proteomics", _fake_bulk)
        monkeypatch.setattr(builder, "build_line_expression", _fake_expr)
        assert not builder._should_parallel_aux_builds({})

    # Worker explicitly enters staging for the given staging_dir even when called outside _stage.
    builder._build_aux_table_worker("bulk_proteomics", str(data_root), str(staging_dir))
    builder._build_aux_table_worker("line_expression", str(data_root), str(staging_dir))
    assert (staging_dir / "bulk_proteomics.parquet").is_file()
    assert (staging_dir / "line_expression.parquet").is_file()
    assert not (data_root / "bulk_proteomics.parquet").exists()
    assert not (data_root / "line_expression.parquet").exists()
    with _stage(staging_dir, data_root.absolute()):
        assert dataset_path("bulk_proteomics.parquet", root=data_root) == (
            staging_dir / "bulk_proteomics.parquet"
        )
        assert len(pd.read_parquet(dataset_path("bulk_proteomics.parquet", root=data_root))) == 1
        assert len(pd.read_parquet(dataset_path("line_expression.parquet", root=data_root))) == 1
