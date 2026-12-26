"""Bounded independent IEDB/CEDAR workers for the full-data builder."""

from __future__ import annotations

import array
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from bisect import bisect_left
from pathlib import Path

from ._worker_lifecycle import graceful_sigterm_scope
from .provenance import (
    ContributorCollector,
    ProvenanceStorageError,
    _parse_standard_assay_id,
    _record_prefix,
)

_MIB = 1024**2
_GIB = 1024**3
_RESULT_BYTES = 64 * 1024
_PARTITIONS = ("ms", "binding", "other", "empty")
_IRI_ORIGIN_RE = re.compile(r"^https?://[^/]+")
_IEDB_OBS_PREFIX = f"observation:{_record_prefix('iedb')}"

# Realistic worker memory budgets after #1222 chunked Arrow streaming (#1737).
_WHOLE_SOURCE_HEADROOM_BYTES = 4 * _GIB
_WHOLE_SOURCE_WORKER_MEM_BYTES = 3 * _GIB
_CHUNK_HEADROOM_BYTES = int(1.5 * _GIB)
_CHUNK_WORKER_MEM_BYTES = int(0.75 * _GIB)
_CHUNK_SHARED_TABLE_CAP_BYTES = 2 * _GIB
_DEFAULT_MAX_CHUNK_WORKERS = 8
_DEFAULT_MIN_CHUNK_MB = 64
_MIN_BYTES_PER_CHUNK = 16 * _MIB
_MIN_CHUNK_QUOTA_BYTES = 256 * 1024
_PLAN_BLOCK_BYTES = 32 * _MIB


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

    def save(self, directory: Path) -> int:
        """Persist compact binary arrays + JSON metadata for chunk workers (#1737)."""
        directory.mkdir(parents=True, exist_ok=True)
        keys_path = directory / "keys.bin"
        rows_path = directory / "rows.bin"
        meta_path = directory / "meta.json"
        with keys_path.open("wb") as handle:
            self._keys.tofile(handle)
        with rows_path.open("wb") as handle:
            self._row_nums.tofile(handle)
        meta = {
            "n_keys": self._n,
            "split_aids": sorted(self._split_aids),
            "fallback": [[iri, bucket, pid] for (iri, bucket), pid in self._fallback.items()],
            "split_fallback": sorted(self._split_fallback),
        }
        meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
        return keys_path.stat().st_size + rows_path.stat().st_size + meta_path.stat().st_size

    @classmethod
    def load(cls, directory: Path) -> KnownAssayIndex:
        """Reload an index written by :meth:`save` (#1737)."""
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        n_keys = int(meta["n_keys"])
        keys = array.array("Q")
        rows = array.array("I")
        if n_keys:
            with (directory / "keys.bin").open("rb") as handle:
                keys.fromfile(handle, n_keys)
            with (directory / "rows.bin").open("rb") as handle:
                rows.fromfile(handle, n_keys)
        fallback = {(str(iri), int(bucket)): str(pid) for iri, bucket, pid in meta["fallback"]}
        return cls(
            keys,
            rows,
            {int(aid) for aid in meta["split_aids"]},
            fallback,
            {str(item) for item in meta["split_fallback"]},
        )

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
            pages: dict[str, int] = {}
            reclaimable_keys = {
                "Pages free",
                "Pages speculative",
                "Pages inactive",
                "Pages purgeable",
            }
            for line in probe.stdout.splitlines():
                name, separator, value = line.partition(":")
                if separator and name in reclaimable_keys:
                    pages[name] = int(value.strip().rstrip("."))
            return (
                pages["Pages free"]
                + pages.get("Pages speculative", 0)
                + pages.get("Pages inactive", 0)
                + pages.get("Pages purgeable", 0)
            ) * os.sysconf("SC_PAGE_SIZE")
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


def _requested_workers(*, default: int) -> int:
    raw = os.environ.get("HITLIST_SCAN_WORKERS", os.environ.get("HITLIST_BUILD_WORKERS"))
    requested = default if raw is None else int(raw)
    if requested < 1:
        raise ValueError("HITLIST_SCAN_WORKERS must be a positive integer")
    return requested


def _min_chunk_bytes() -> int:
    raw = os.environ.get("HITLIST_SCAN_CHUNK_MIN_MB")
    mb = _DEFAULT_MIN_CHUNK_MB if raw is None else float(raw)
    if mb < 0:
        raise ValueError("HITLIST_SCAN_CHUNK_MIN_MB must be nonnegative")
    return int(mb * _MIB)


def _admit_workers(sources):
    requested = _requested_workers(default=2)
    if requested == 1 or len(sources) != 2 or _available_cpus() < 2:
        return False
    available = _available_memory()
    if available is None:
        return False
    try:
        needed = _WHOLE_SOURCE_HEADROOM_BYTES + sum(
            max(_WHOLE_SOURCE_WORKER_MEM_BYTES, path.stat().st_size // 2) for _, path in sources
        )
    except OSError:
        return False
    return available >= needed


def _select_chunk_workers(path: Path) -> int:
    """Select the safe chunk-worker count for one uncompressed CSV source (#1737)."""
    cpus = _available_cpus()
    requested = _requested_workers(default=min(cpus, _DEFAULT_MAX_CHUNK_WORKERS))
    if requested <= 1 or cpus < 2:
        return 1
    try:
        file_size = path.stat().st_size
    except OSError:
        return 1
    min_chunk_bytes = _min_chunk_bytes()
    if file_size == 0 or file_size < min_chunk_bytes or zipfile.is_zipfile(path):
        return 1
    available = _available_memory()
    if available is None:
        return 1
    shared_table_bytes = min(_CHUNK_SHARED_TABLE_CAP_BYTES, file_size // 6)
    free_for_workers = available - _CHUNK_HEADROOM_BYTES - shared_table_bytes
    if free_for_workers < 2 * _CHUNK_WORKER_MEM_BYTES:
        return 1
    max_by_mem = int(free_for_workers // _CHUNK_WORKER_MEM_BYTES)
    workers = min(requested, cpus, max_by_mem)
    if min_chunk_bytes > 0:
        workers = min(workers, max(1, file_size // _MIN_BYTES_PER_CHUNK))
    return workers if workers >= 2 else 1


def _plan_csv_chunks(
    path: Path, n_chunks: int, *, block_bytes: int = _PLAN_BLOCK_BYTES
) -> tuple[list[tuple[int, int, int]] | None, dict[str, str | int]]:
    """Split an RFC-4180 two-header CSV into exact byte ranges + 1-based row starts (#1737).

    Streams ``path`` once in ``block_bytes`` blocks with vectorized NumPy quote
    parity and computes SHA-256 in the same pass so workers do not re-hash the
    file. Returns ``(chunks, digest)`` where ``chunks`` is ``None`` if the file
    contains an unclosed quote or bare unquoted ``\\r`` (signaling a safe serial
    fallback).
    """
    import numpy as np

    file_size = path.stat().st_size
    hasher = hashlib.sha256()
    if n_chunks < 2 or file_size == 0:
        with path.open("rb") as handle:
            while buf := handle.read(block_bytes):
                hasher.update(buf)
        return None, {"sha256": hasher.hexdigest(), "size_bytes": file_size}

    parity = 0
    header_newlines_seen = 0
    data_start: int | None = None
    data_rows_before = 0
    targets: list[int] = []
    target_idx = 0
    current_start = 0
    current_start_row = 1
    chunks: list[tuple[int, int, int]] = []
    pending_unquoted_cr = False
    unsafe = False
    block_start = 0

    with path.open("rb") as handle:
        while buf := handle.read(block_bytes):
            hasher.update(buf)
            if unsafe:
                block_start += len(buf)
                continue
            if pending_unquoted_cr:
                if buf[0] != 10:
                    unsafe = True
                    block_start += len(buf)
                    continue
                pending_unquoted_cr = False

            arr = np.frombuffer(buf, dtype=np.uint8)
            q_pos = np.flatnonzero(arr == 34)

            if b"\r" in buf:
                cr_pos = np.flatnonzero(arr == 13)
                cr_idx = np.searchsorted(q_pos, cr_pos)
                unquoted_cr = cr_pos[((cr_idx + parity) & 1) == 0]
                if len(unquoted_cr):
                    interior = unquoted_cr[unquoted_cr < len(arr) - 1]
                    if len(interior) and bool(np.any(arr[interior + 1] != 10)):
                        unsafe = True
                        block_start += len(buf)
                        continue
                    if int(unquoted_cr[-1]) == len(arr) - 1:
                        pending_unquoted_cr = True

            nl_pos = np.flatnonzero(arr == 10)
            if len(nl_pos):
                idx = np.searchsorted(q_pos, nl_pos)
                rec_nl = nl_pos[((idx + parity) & 1) == 0]
            else:
                rec_nl = nl_pos
            parity ^= int(len(q_pos) & 1)

            if len(rec_nl):
                data_nl = rec_nl
                if header_newlines_seen < 2:
                    need_headers = 2 - header_newlines_seen
                    if len(rec_nl) < need_headers:
                        header_newlines_seen += len(rec_nl)
                        data_nl = rec_nl[:0]
                    else:
                        h2_global = block_start + int(rec_nl[need_headers - 1])
                        header_newlines_seen = 2
                        data_start = h2_global + 1
                        current_start = data_start
                        current_start_row = 1
                        payload_bytes = max(0, file_size - data_start)
                        targets = [
                            data_start + (payload_bytes * k) // n_chunks for k in range(1, n_chunks)
                        ]
                        target_idx = 0
                        data_nl = rec_nl[need_headers:]

                n_data = len(data_nl)
                if n_data and data_start is not None:
                    last_nl = int(data_nl[-1])
                    while target_idx < len(targets):
                        need = targets[target_idx] - block_start - 1
                        if need > last_nl:
                            break
                        m = 0 if need <= 0 else int(np.searchsorted(data_nl, need, side="left"))
                        cut_byte = block_start + int(data_nl[m]) + 1
                        next_row = data_rows_before + m + 2
                        if cut_byte > current_start and cut_byte < file_size:
                            chunks.append((current_start, cut_byte, current_start_row))
                            current_start = cut_byte
                            current_start_row = next_row
                        target_idx += 1
                    data_rows_before += n_data

            block_start += len(buf)

    digest: dict[str, str | int] = {"sha256": hasher.hexdigest(), "size_bytes": file_size}
    if unsafe or parity != 0 or pending_unquoted_cr or data_start is None:
        return None, digest
    if current_start < file_size:
        chunks.append((current_start, file_size, current_start_row))
    return chunks, digest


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


def _worker(
    name,
    source,
    directory,
    quota,
    reserve,
    data_directory,
    byte_range=None,
    start_row_number=1,
    source_digest=None,
    known_assays_dir=None,
):
    import pyarrow as pa

    from . import scanner
    from .builder import _scan_source_tables
    from .downloads import set_data_dir

    directory = Path(directory)
    set_data_dir(data_directory)
    scanner._tqdm = None
    known_assays = (
        KnownAssayIndex.load(Path(known_assays_dir)) if known_assays_dir is not None else None
    )
    try:
        with ContributorCollector(
            scratch_dir=directory, max_scratch_bytes=quota, min_free_bytes=reserve
        ) as collector:
            tables = list(
                _scan_source_tables(
                    name,
                    Path(source),
                    collector,
                    known_assays=known_assays,
                    byte_range=byte_range,
                    start_row_number=start_row_number,
                    source_digest=source_digest,
                )
            )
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
            result = {
                "status": "success",
                "partitions": written,
                "sources": sources,
                "skipped_count": int(known_assays.skipped_count) if known_assays is not None else 0,
            }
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


def _validate_worker_output(directory: Path, name: str, source: Path) -> dict:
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
    return result


def _filter_cross_chunk_duplicates(table, dup_obs_prefixes: set[str]):
    """Drop rows emitted by a later chunk whose assay IRI already appeared earlier (#1737)."""
    if table is None or not dup_obs_prefixes or "provenance_id" not in table.column_names:
        return table
    import pyarrow as pa

    pids = table.column("provenance_id").to_pylist()
    keep = [
        not (isinstance(pid, str) and pid.partition("|sample:")[0] in dup_obs_prefixes)
        for pid in pids
    ]
    if all(keep):
        return table
    filtered = table.filter(pa.array(keep, type=pa.bool_()))
    return filtered if filtered.num_rows > 0 else None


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
            result = _validate_worker_output(directory, name, source)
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


def _parallel_chunked_source(name: str, source: Path, provenance, n_chunks: int, *, known_assays):
    """Scan one large CSV across ``n_chunks`` byte-range workers (#1737)."""
    import pandas as pd
    import pyarrow as pa

    from .builder import _CONCAT_PROMOTE_OPTIONS
    from .downloads import data_dir

    t0 = time.monotonic()
    chunks, source_digest = _plan_csv_chunks(source, n_chunks)
    if chunks is None or len(chunks) < 2:
        return None
    n_active = len(chunks)
    original_limit = provenance.max_scratch_bytes

    with (
        graceful_sigterm_scope(),
        tempfile.TemporaryDirectory(
            prefix=f"hitlist-scan-{name}-", dir=provenance.scratch_dir
        ) as temporary,
    ):
        root = Path(temporary)
        known_assays_dir: Path | None = None
        extra_bytes = 0
        if known_assays is not None:
            known_assays_dir = root / "known_assays"
            extra_bytes = known_assays.save(known_assays_dir)

        provenance._flush_payloads()
        provenance._flush_edges()
        provenance._flush_assays()
        parent_used = provenance.db.execute("PRAGMA page_count").fetchone()[0] * 4096
        free_budget = original_limit - parent_used - extra_bytes - n_active * _RESULT_BYTES
        quota = (free_budget // (2 * n_active * 4096)) * 4096
        if quota < _MIN_CHUNK_QUOTA_BYTES:
            return None

        parent_limit = (
            original_limit - 2 * n_active * quota - extra_bytes - n_active * _RESULT_BYTES
        )
        provenance._set_scratch_limit(parent_limit)
        print(
            f"Scanning {name} ({source.name}) across {n_active} chunk workers "
            f"(planned in {time.monotonic() - t0:.1f}s)..."
        )
        jobs = []
        try:
            try:
                ctx = multiprocessing.get_context("spawn")
                for idx, (start_byte, end_byte, start_row) in enumerate(chunks):
                    directory = root / f"chunk-{idx:03d}"
                    directory.mkdir()
                    process = ctx.Process(
                        target=_worker,
                        args=(
                            name,
                            str(source),
                            str(directory),
                            quota,
                            provenance.min_free_bytes,
                            str(data_dir()),
                            (start_byte, end_byte),
                            start_row,
                            source_digest,
                            str(known_assays_dir) if known_assays_dir is not None else None,
                        ),
                    )
                    process.start()
                    jobs.append((process, directory))
                try:
                    _wait_workers(jobs)
                except ProvenanceStorageError:
                    return None
            finally:
                _stop_workers(jobs)

            if known_assays_dir is not None and known_assays_dir.exists():
                shutil.rmtree(known_assays_dir)
                parent_limit += extra_bytes
                provenance._set_scratch_limit(parent_limit)

            source_scan_id = provenance.begin_scan()
            part_lists: list[list[pa.Table]] = [[], [], []]
            empty_schema = pd.DataFrame()
            total_skipped = 0

            for idx in range(n_active):
                directory = root / f"chunk-{idx:03d}"
                result = _validate_worker_output(directory, name, source)
                total_skipped += int(result.get("skipped_count", 0))
                chunk_tables: list[pa.Table | None] = []
                for partition in _PARTITIONS:
                    path = directory / f"{partition}.arrow"
                    if partition not in result["partitions"]:
                        chunk_tables.append(None)
                        continue
                    with path.open("rb") as handle:
                        chunk_tables.append(pa.ipc.open_stream(handle).read_all())
                    path.unlink()
                chunk_empty = (
                    chunk_tables[-1].to_pandas() if chunk_tables[-1] is not None else pd.DataFrame()
                )
                if len(chunk_empty.columns) >= len(empty_schema.columns):
                    empty_schema = chunk_empty
                parent_limit += quota
                provenance._set_scratch_limit(parent_limit)
                graph = directory / "graph.sqlite"
                dup_record_ids = provenance._import_snapshot(
                    graph,
                    result["sources"],
                    allow_same_source=True,
                    chunk_scan_id=source_scan_id,
                )
                graph.unlink()
                parent_limit += quota
                provenance._set_scratch_limit(parent_limit)
                dup_obs_prefixes = (
                    {f"observation:{rid}" for rid in dup_record_ids} if dup_record_ids else set()
                )
                for p_idx in range(3):
                    tbl = _filter_cross_chunk_duplicates(chunk_tables[p_idx], dup_obs_prefixes)
                    if tbl is not None:
                        part_lists[p_idx].append(tbl)
        finally:
            provenance._set_scratch_limit(original_limit)

    merged: list[pa.Table | None] = []
    for tables in part_lists:
        if not tables:
            merged.append(None)
        elif len(tables) == 1:
            merged.append(tables[0])
        else:
            merged.append(pa.concat_tables(tables, promote_options=_CONCAT_PROMOTE_OPTIONS))
        tables.clear()
    pa.default_memory_pool().release_unused()

    n_ms = merged[0].num_rows if merged[0] is not None else 0
    n_binding = merged[1].num_rows if merged[1] is not None else 0
    n_other = merged[2].num_rows if merged[2] is not None else 0
    elapsed = time.monotonic() - t0
    if total_skipped:
        print(
            f"  {n_ms:,} MS + {n_binding:,} binding + {n_other:,} other assay rows from {name} "
            f"(redirected {total_skipped:,} cross-source duplicates early; {elapsed:.1f}s)"
        )
    else:
        print(
            f"  {n_ms:,} MS + {n_binding:,} binding + {n_other:,} other assay rows from {name} "
            f"({elapsed:.1f}s)"
        )
    return (merged[0], merged[1], merged[2], _owned_empty_schema(empty_schema))


def scan_sources(paths, provenance):
    """Return deterministic source partitions with serial fallback before import."""
    from .builder import _scan_source_tables

    sources = [(name, Path(paths[name])) for name in ("iedb", "cedar") if name in paths]
    chunk_workers = {name: _select_chunk_workers(path) for name, path in sources}
    if any(n >= 2 for n in chunk_workers.values()):
        results = []
        known_assays = None
        for name, path in sources:
            n_chunks = chunk_workers[name]
            chunk_result = None
            if n_chunks >= 2:
                chunk_result = _parallel_chunked_source(
                    name,
                    path,
                    provenance,
                    n_chunks,
                    known_assays=known_assays if name == "cedar" else None,
                )
                if chunk_result is None:
                    print(f"Chunk workers unavailable for {name}; retrying {name} scan serially.")
            if chunk_result is not None:
                tables = chunk_result[:3]
                results.append((name, chunk_result))
            else:
                *tables, empty = _scan_source_tables(
                    name, path, provenance, known_assays=known_assays if name == "cedar" else None
                )
                results.append((name, (*tables, _owned_empty_schema(empty))))
            if name == "iedb" and len(sources) > 1:
                known_assays = KnownAssayIndex.from_tables(*tables)
            elif name == "cedar":
                known_assays = None
        return results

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
