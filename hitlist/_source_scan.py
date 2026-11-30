"""Bounded independent IEDB/CEDAR workers for the full-data builder."""

from __future__ import annotations

import array
import io
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left
from pathlib import Path

from ._worker_lifecycle import graceful_sigterm_scope
from .provenance import (
    ContributorCollector,
    ProvenanceStorageError,
    _parse_standard_assay_id,
    _record_prefix,
)

_GIB = 1024**3
_RESULT_BYTES = 64 * 1024
_PARTITIONS = ("ms", "binding", "other", "empty")
_IRI_ORIGIN_RE = re.compile(r"^https?://[^/]+")
_IEDB_OBS_PREFIX = f"observation:{_record_prefix('iedb')}"


def _strip_iri_origin(iri: str) -> str:
    return _IRI_ORIGIN_RE.sub("", iri)


class KnownAssayIndex:
    """Compact keep-first index of already-scanned IEDB assays for early CEDAR dedup (#63).

    Stores non-donor-split standard ``/assay/<int>`` entries in parallel sorted
    ``array('Q')`` (``(aid << 2) | bucket``) + ``array('I')`` (IEDB row number)
    buffers (~12 bytes/row, ~78 MiB for 6.5M rows) so CEDAR can redirect
    cross-source duplicates directly to the winning IEDB observation node
    without duplicating Python curation, DataFrame materialization, or an extra
    ``observation:cedar:*`` BFS hop in provenance.
    """

    def __init__(
        self,
        keys: array.array,
        row_nums: array.array,
        split_aids: set[int],
        fallback: dict[tuple[str, int], str],
        split_fallback: set[str],
    ):
        self._keys = keys
        self._row_nums = row_nums
        self._n = len(keys)
        self._cursor = 0
        self._split_aids = split_aids
        self._fallback = fallback
        self._split_fallback = split_fallback
        self.skipped_count = 0

    @classmethod
    def from_tables(cls, ms_table, binding_table, other_table) -> KnownAssayIndex:
        import numpy as np

        raw_keys = array.array("Q")
        raw_rows = array.array("I")
        split_aids: set[int] = set()
        fallback: dict[tuple[str, int], str] = {}
        split_fallback: set[str] = set()
        prefix = _IEDB_OBS_PREFIX
        prefix_len = len(prefix)
        max_u32 = (1 << 32) - 1

        for bucket_id, table in ((0, ms_table), (1, binding_table), (2, other_table)):
            if table is None or table.num_rows == 0:
                continue
            names = set(table.column_names)
            if "assay_iri" not in names or "provenance_id" not in names:
                continue
            iris = table.column("assay_iri").to_pylist()
            pids = table.column("provenance_id").to_pylist()
            labels = (
                table.column("attributed_sample_label").to_pylist()
                if "attributed_sample_label" in names
                else None
            )
            for idx, (raw_iri, pid) in enumerate(zip(iris, pids)):
                if not raw_iri or not pid:
                    continue
                iri = str(raw_iri).strip()
                if not iri:
                    continue
                label = labels[idx] if labels is not None else ""
                aid = _parse_standard_assay_id(iri)
                if label:
                    if aid >= 0:
                        split_aids.add(aid)
                    else:
                        split_fallback.add(_strip_iri_origin(iri))
                    continue
                if 0 <= aid < (1 << 62) and pid.startswith(prefix):
                    tail = pid[prefix_len:]
                    if tail.isdigit():
                        row_num = int(tail)
                        if row_num <= max_u32:
                            raw_keys.append((aid << 2) | bucket_id)
                            raw_rows.append(row_num)
                            continue
                fallback.setdefault((_strip_iri_origin(iri), bucket_id), pid)

        if split_fallback:
            for pair in list(fallback):
                if pair[0] in split_fallback:
                    del fallback[pair]

        if raw_keys:
            keys_np = np.frombuffer(raw_keys, dtype=np.uint64)
            rows_np = np.frombuffer(raw_rows, dtype=np.uint32)
            # Stable sort preserves keep-first semantics on duplicate (aid, bucket).
            order = np.argsort(keys_np, kind="mergesort")
            keys_sorted = keys_np[order]
            rows_sorted = rows_np[order]
            keep = np.empty(len(keys_sorted), dtype=bool)
            keep[0] = True
            if len(keys_sorted) > 1:
                keep[1:] = keys_sorted[1:] != keys_sorted[:-1]
            if split_aids:
                split_arr = np.fromiter(split_aids, dtype=np.uint64, count=len(split_aids))
                keep &= ~np.isin(keys_sorted >> np.uint64(2), split_arr)
            keys_out = array.array("Q")
            keys_out.frombytes(np.ascontiguousarray(keys_sorted[keep]).tobytes())
            rows_out = array.array("I")
            rows_out.frombytes(np.ascontiguousarray(rows_sorted[keep]).tobytes())
        else:
            keys_out = raw_keys
            rows_out = raw_rows

        return cls(keys_out, rows_out, split_aids, fallback, split_fallback)

    def lookup(self, iri: str, bucket: int) -> str | None:
        stripped = iri.strip()
        if not stripped:
            return None
        aid = _parse_standard_assay_id(stripped)
        if aid >= 0 and aid < (1 << 62):
            if self._split_aids and aid in self._split_aids:
                return None
            key = (aid << 2) | bucket
            n = self._n
            if n:
                keys = self._keys
                idx = self._cursor
                if idx < n and keys[idx] <= key:
                    pos = idx if keys[idx] == key else bisect_left(keys, key, idx)
                else:
                    pos = bisect_left(keys, key)
                if pos < n and keys[pos] == key:
                    self._cursor = pos + 1
                    self.skipped_count += 1
                    return f"{_IEDB_OBS_PREFIX}{self._row_nums[pos]}"
                self._cursor = pos
                if not self._fallback:
                    return None
        iri_path = _strip_iri_origin(stripped)
        if self._split_fallback and iri_path in self._split_fallback:
            return None
        target = self._fallback.get((iri_path, bucket))
        if target is not None:
            self.skipped_count += 1
        return target


def _cgroup_directories(controller):
    """Resolve membership inside its mount and include every visible ancestor."""
    memberships = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, location = line.split(":", 2)
        for name in controllers.split(","):
            memberships[name] = location
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        fields, filesystem = before.split(), after.split()
        unified = filesystem[0] == "cgroup2"
        if unified:
            if controller in memberships:
                continue  # A hybrid host can keep this controller on v1.
            location = memberships.get("")
        elif filesystem[0] == "cgroup" and controller in filesystem[2].split(","):
            location = memberships.get(controller)
        else:
            continue
        if location is None:
            continue
        root, mount = (
            Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value))
            for value in fields[3:5]
        )
        member = Path(location)
        if ".." in member.parts:
            raise ValueError("Unresolved cgroup namespace")
        current = mount / member.relative_to(root)
        directories = []
        while True:
            directories.append(current)
            if current == mount:
                return unified, directories
            current = current.parent
    raise ValueError(f"No resolved {controller} cgroup mount")


def _available_memory():
    """Conservative free capacity; unknown probes always select serial execution."""
    try:
        if sys.platform == "linux":
            available = next(
                int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            unified, directories = _cgroup_directories("memory")
            names = (
                ("memory.max", "memory.current")
                if unified
                else ("memory.limit_in_bytes", "memory.usage_in_bytes")
            )
            for directory in directories:
                if not (directory / names[0]).exists():
                    continue  # The controller can be disabled at an ancestor.
                limit = (directory / names[0]).read_text().strip()
                if limit != "max":
                    available = min(
                        available, max(0, int(limit) - int((directory / names[1]).read_text()))
                    )
            return available
        if sys.platform == "darwin":
            probe = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True)
            pages = {}
            for line in probe.stdout.splitlines():
                name, separator, value = line.partition(":")
                if separator and name in {"Pages free", "Pages speculative"}:
                    pages[name] = int(value.strip().rstrip("."))
            return (pages["Pages free"] + pages.get("Pages speculative", 0)) * os.sysconf(
                "SC_PAGE_SIZE"
            )
    except (OSError, ValueError, KeyError, IndexError, StopIteration, subprocess.SubprocessError):
        return None
    return None


def _available_cpus():
    count = os.cpu_count() or 1
    try:
        if sys.platform == "linux":
            count = min(count, len(os.sched_getaffinity(0)))
            unified, directories = _cgroup_directories("cpu")
            for directory in directories:
                if unified:
                    if not (directory / "cpu.max").exists():
                        continue
                    quota, period = (directory / "cpu.max").read_text().split()
                    if quota != "max":
                        count = min(count, max(1, int(quota) // int(period)))
                elif (directory / "cpu.cfs_quota_us").exists():
                    quota = int((directory / "cpu.cfs_quota_us").read_text())
                    period = int((directory / "cpu.cfs_period_us").read_text())
                    if quota > 0:
                        count = min(count, max(1, quota // period))
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError):
        return 1
    return count


def _admit_workers(sources):
    requested = int(
        os.environ.get("HITLIST_SCAN_WORKERS", os.environ.get("HITLIST_BUILD_WORKERS", "2"))
    )
    if requested < 1:
        raise ValueError("HITLIST_SCAN_WORKERS must be a positive integer")
    if requested == 1 or len(sources) != 2 or _available_cpus() < 2:
        return False
    available = _available_memory()
    if available is None:
        return False
    try:
        needed = 4 * _GIB + sum(max(28 * _GIB, 3 * path.stat().st_size) for _, path in sources)
    except OSError:
        return False
    return available >= needed


class _QuotaSink(io.RawIOBase):
    """Enforce the worker's aggregate IPC reservation before every file write."""

    def __init__(self, handle, remaining, collector):
        super().__init__()
        self.handle, self.remaining, self.collector = handle, remaining, collector

    def writable(self):
        return True

    def tell(self):
        return self.handle.tell()

    def write(self, data):
        if len(data) > self.remaining[0]:
            raise self.collector._storage_error(
                "source table buffers reached their scratch reservation"
            )
        self.collector._check_space(force=True)
        written = self.handle.write(data)
        self.remaining[0] -= written
        return written


def _write_result(directory, result):
    payload = (json.dumps(result) + "\n").encode()
    if len(payload) > _RESULT_BYTES:
        raise ProvenanceStorageError("Source worker result exceeds its scratch reservation")
    (directory / "result.json").write_bytes(payload)


def _worker(name, source, directory, quota, reserve, data_directory):
    import pyarrow as pa

    from . import scanner
    from .builder import _scan_source_tables
    from .downloads import set_data_dir

    directory = Path(directory)
    set_data_dir(data_directory)
    scanner._tqdm = None
    try:
        with ContributorCollector(
            scratch_dir=directory, max_scratch_bytes=quota, min_free_bytes=reserve
        ) as collector:
            tables = list(_scan_source_tables(name, Path(source), collector))
            tables[-1] = pa.Table.from_pandas(tables[-1], preserve_index=False)
            remaining, written = [quota], []
            for partition, table in zip(_PARTITIONS, tables):
                if table is None:
                    continue
                with (
                    (directory / f"{partition}.arrow").open("wb") as handle,
                    pa.PythonFile(_QuotaSink(handle, remaining, collector), mode="w") as sink,
                    pa.ipc.new_stream(
                        sink,
                        table.schema,
                        options=pa.ipc.IpcWriteOptions(compression="zstd", use_threads=False),
                    ) as writer,
                ):
                    writer.write_table(table)
                written.append(partition)
            sources = collector._export_snapshot(directory / "graph.sqlite")
            result = {"status": "success", "partitions": written, "sources": sources}
            collector._check_space(force=True)
            _write_result(directory, result)
    except BaseException as error:
        result = {
            "status": "failed",
            "error": "capacity" if isinstance(error, ProvenanceStorageError) else "worker",
            "message": f"{type(error).__name__}: {error}"[:4000],
        }
        _write_result(directory, result)
        raise


def _wait_workers(jobs):
    pending = list(jobs)
    while pending:
        for process, directory in list(pending):
            process.join(timeout=0)
            if process.exitcode is None:
                continue
            if process.exitcode:
                result_path = directory / "result.json"
                result = json.loads(result_path.read_text()) if result_path.exists() else {}
                message = result.get(
                    "message", f"Source worker exited with code {process.exitcode}"
                )
                if result.get("error") == "capacity":
                    raise ProvenanceStorageError(message)
                raise RuntimeError(message)
            pending.remove((process, directory))
        if pending:
            time.sleep(0.1)


def _stop_workers(jobs):
    for process, _ in jobs:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 5.0
    for process, _ in jobs:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            process.kill()
            process.join(timeout=2.0)
        process.close()


def _parallel_sources(sources, provenance, quota, original_limit):
    import pyarrow as pa

    from .downloads import data_dir

    results = []
    with (
        graceful_sigterm_scope(),
        tempfile.TemporaryDirectory(
            prefix="hitlist-scan-", dir=provenance.scratch_dir
        ) as temporary,
    ):
        root = Path(temporary)
        jobs = []
        try:
            for name, source in sources:
                directory = root / name
                directory.mkdir()
                process = multiprocessing.get_context("spawn").Process(
                    target=_worker,
                    args=(
                        name,
                        str(source),
                        str(directory),
                        quota,
                        provenance.min_free_bytes,
                        str(data_dir()),
                    ),
                )
                process.start()
                jobs.append((process, directory))
            try:
                _wait_workers(jobs)
            except ProvenanceStorageError:
                # Nothing has been imported yet. Release all child reservations
                # before a serial retry using the original collector budget.
                return None
        finally:
            _stop_workers(jobs)
        parent_limit = original_limit - 4 * quota - 2 * _RESULT_BYTES
        for name, source in sources:
            directory = root / name
            result = json.loads((directory / "result.json").read_text())
            if (
                result.get("status") != "success"
                or set(result.get("sources", {})) != {name}
                or result["sources"][name].get("path") != str(source)
                or not set(result.get("partitions", ())) <= set(_PARTITIONS)
                or "empty" not in result.get("partitions", ())
                or len(result["partitions"]) != len(set(result["partitions"]))
            ):
                raise ValueError("Invalid source worker result")
            expected_files = {"graph.sqlite", "result.json"} | {
                f"{partition}.arrow" for partition in result["partitions"]
            }
            if {path.name for path in directory.iterdir()} != expected_files:
                raise ValueError("Source worker file inventory differs from its result")
            tables = []
            for partition in _PARTITIONS:
                path = directory / f"{partition}.arrow"
                if partition not in result["partitions"]:
                    tables.append(None)
                    continue
                # Owned buffers allow removal on every supported platform;
                # memory-mapped tables would keep the reservation's files open.
                with path.open("rb") as handle:
                    tables.append(pa.ipc.open_stream(handle).read_all())
                path.unlink()
            tables[-1] = tables[-1].to_pandas()
            parent_limit += quota
            provenance._set_scratch_limit(parent_limit)
            graph = directory / "graph.sqlite"
            provenance._import_snapshot(graph, result["sources"])
            graph.unlink()
            parent_limit += quota
            provenance._set_scratch_limit(parent_limit)
            results.append((name, tuple(tables)))
    return results


def scan_sources(paths, provenance):
    """Return deterministic source partitions with serial fallback before import."""
    from .builder import _scan_source_tables

    sources = [(name, Path(paths[name])) for name in ("iedb", "cedar") if name in paths]
    original_limit = provenance.max_scratch_bytes
    quota = (original_limit - 2 * _RESULT_BYTES) // (5 * 4096) * 4096
    n_pages = provenance.db.execute("PRAGMA page_count").fetchone()[0]
    if not provenance.sources and quota >= n_pages * 4096 and _admit_workers(sources):
        provenance._set_scratch_limit(original_limit - 4 * quota - 2 * _RESULT_BYTES)
        print("Scanning IEDB and CEDAR with two source workers.")
        results = _parallel_sources(sources, provenance, quota, original_limit)
        provenance._set_scratch_limit(original_limit)
        if results is not None:
            return results
        print(
            "Source worker scratch reservations were insufficient; retrying source scans serially."
        )
    results = []
    known_assays = None
    for name, path in sources:
        *tables, empty = _scan_source_tables(
            name, path, provenance, known_assays=known_assays if name == "cedar" else None
        )
        results.append((name, (*tables, _owned_empty_schema(empty))))
        if name == "iedb" and len(sources) > 1:
            known_assays = KnownAssayIndex.from_tables(*tables)
        elif name == "cedar":
            known_assays = None
    return results


def _owned_empty_schema(frame):
    """Preserve an empty schema without retaining its source's Arrow buffers."""
    import pandas as pd

    if len(frame):
        raise ValueError("Expected an empty source schema")
    empty = frame.copy()
    for column, dtype in frame.dtypes.items():
        empty[column] = pd.Series(index=empty.index, dtype=dtype)
    return empty
