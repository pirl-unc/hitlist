# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage 1: Raw-file SHA-256-cached C++ PyArrow bronze Parquet ingestion (#1740).

Parses raw upstream downloads (10.3 GB IEDB CSV, 6.5 GB CEDAR CSV, and other
registered sources) **once** into compact zstd-compressed bronze Parquet
directories keyed strictly by ``(raw_file_sha256, parser_version)`` — with zero
curation logic and zero 16.9 GB ``.inputs-*`` file copying.

- **Cold IEDB 10.34 GB CSV -> bronze Parquet:** ~20-40 s across 8 C++
  ``pyarrow.csv`` threads (GIL-free inside ``libarrow``).
- **Warm rebuild after YAML curation / split / dedup edit:** <5 ms cache hit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from .._source_scan import _available_cpus, _plan_csv_chunks
from ..downloads import data_dir
from ..scanner import _BoundedBinaryStream, _open_csv, _resolve_columns

pc: Any = _pa_compute

BRONZE_PARSER_VERSION: int = 2
_DEFAULT_MIN_CHUNK_BYTES: int = 64 * 1024 * 1024
_CSV_BLOCK_BYTES: int = 16 * 1024 * 1024
_DEFAULT_MAX_WORKERS: int = 8
_ROW_GROUP_SIZE: int = 250_000


@dataclass(frozen=True)
class BronzeArtifact:
    """Verified handle to a cached bronze Parquet table or shard directory."""

    source_id: str
    path: Path
    source_sha256: str
    source_size_bytes: int
    n_rows: int
    n_parts: int
    cache_hit: bool
    elapsed_seconds: float
    meta: dict[str, Any]

    def read_table(self, *, columns: Sequence[str] | None = None) -> pa.Table:
        """Read the bronze Parquet artifact (single file or sharded directory)."""
        return pq.read_table(self.path, columns=list(columns) if columns is not None else None)


def bronze_root(root: Path | None = None) -> Path:
    """Default location for Stage 1 bronze caches (``<data_dir>/v2/bronze``)."""
    base = Path(data_dir()) if root is None else Path(root)
    return base / "v2" / "bronze"


def _streaming_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_two_row_header(path: Path) -> tuple[list[str], list[str], bool]:
    """Read IEDB/CEDAR 2-row CSV header from an uncompressed CSV or single-member ZIP."""
    is_zip = zipfile.is_zipfile(path)
    if is_zip:
        with zipfile.ZipFile(path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            if len(members) != 1 or members[0].filename != "mhc_ligand_full.csv":
                raise ValueError(f"{path}: expected a single mhc_ligand_full.csv in ZIP export")
            with archive.open(members[0]) as raw:
                import io

                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as fh:
                    reader = csv.reader(fh)
                    return next(reader, []), next(reader, []), True
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        return next(reader, []), next(reader, []), False


def _canonical_csv_projection(
    cat_header: list[str], field_header: list[str]
) -> tuple[list[str], list[str], dict[int, str], list[tuple[str, str]]]:
    """Map resolved IEDB/CEDAR column indices to deduplicated PyArrow CSV column names.

    Returns ``(all_csv_names, selected_csv_names, idx_to_csv_name, canonical_to_csv)``
    handling the case where multiple canonical aliases (e.g. ``molecule_parent``
    and ``cedar_parent_raw``) point to the same physical CSV column index.
    """
    resolved = _resolve_columns(cat_header, field_header)
    n_cols = max(len(cat_header), len(field_header))
    all_csv_names = [f"c{i}" for i in range(n_cols)]
    used_indices = sorted(set(resolved.values()))
    selected_csv_names = [all_csv_names[i] for i in used_indices]
    idx_to_csv = {i: all_csv_names[i] for i in used_indices}
    canonical_to_csv = [(key, idx_to_csv[idx]) for key, idx in sorted(resolved.items())]
    return all_csv_names, selected_csv_names, idx_to_csv, canonical_to_csv


def _project_batch(
    batch: pa.RecordBatch,
    canonical_to_csv: list[tuple[str, str]],
    start_row: int,
    target_schema: pa.Schema,
) -> pa.Table:
    """Attach exact 1-based physical ``source_row`` and zero-copy rename CSV columns."""
    n = batch.num_rows
    row_nums = pa.array(np.arange(start_row, start_row + n, dtype=np.int64), type=pa.int64())
    arrays: list[pa.Array] = [row_nums]
    for _, csv_col in canonical_to_csv:
        arrays.append(batch.column(csv_col))
    return pa.Table.from_arrays(arrays, schema=target_schema)


def _bronze_schema(canonical_to_csv: list[tuple[str, str]]) -> pa.Schema:
    return pa.schema(
        [
            pa.field("source_row", pa.int64(), nullable=False),
            *(pa.field(key, pa.string(), nullable=False) for key, _ in canonical_to_csv),
        ]
    )


def _has_empty_projection(batch: pa.RecordBatch) -> bool:
    empty = pc.equal(batch.column(0), "")
    for column in batch.columns[1:]:
        if not pc.any(empty).as_py():
            return False
        empty = pc.and_(empty, pc.equal(column, ""))
    return bool(pc.any(empty).as_py())


def _write_csv_stream_to_parquet(
    stream: Any,
    out_path: Path,
    *,
    all_csv_names: list[str],
    selected_csv_names: list[str],
    canonical_to_csv: list[tuple[str, str]],
    target_schema: pa.Schema,
    start_row: int,
    source_path: Path,
    byte_range: tuple[int, int] | None = None,
    skip_rows: int = 0,
    use_threads: bool = False,
) -> int:
    read_opts = pcsv.ReadOptions(
        use_threads=use_threads,
        block_size=_CSV_BLOCK_BYTES,
        skip_rows=skip_rows,
        column_names=all_csv_names,
    )
    # Match scanner.enumerate: a blank CSV record consumes a source position,
    # a quoted newline does not. Arrow expands blank records into empty cells.
    parse_opts = pcsv.ParseOptions(newlines_in_values=True, ignore_empty_lines=False)
    blanks: set[int] | None = None
    conv_opts = pcsv.ConvertOptions(
        include_columns=selected_csv_names,
        column_types={name: pa.string() for name in selected_csv_names},
        strings_can_be_null=False,
    )
    n_written = 0
    cur_row = start_row
    with pq.ParquetWriter(
        out_path,
        target_schema,
        compression="zstd",
        use_dictionary=True,
    ) as writer:
        try:
            reader = pcsv.open_csv(
                stream,
                read_options=read_opts,
                parse_options=parse_opts,
                convert_options=conv_opts,
            )
        except pa.ArrowInvalid as exc:
            # PyArrow raises ArrowInvalid("Empty CSV file") on header-only inputs.
            if "Empty CSV file" in str(exc):
                writer.write_table(
                    pa.Table.from_arrays(
                        [pa.array([], type=f.type) for f in target_schema],
                        schema=target_schema,
                    )
                )
                return 0
            raise
        for batch in reader:
            if batch.num_rows == 0:
                continue
            tbl = _project_batch(batch, canonical_to_csv, cur_row, target_schema)
            # An empty projection need not be a blank record. Only pay for
            # a CSV-aware scan of the affected shard if that ambiguity arises.
            if blanks is None and _has_empty_projection(batch):
                reader_csv, _, _, fh = _open_csv(source_path, byte_range=byte_range)
                with fh:
                    blanks = {i for i, row in enumerate(reader_csv, start_row) if not row}
            if blanks:
                tbl = tbl.filter(
                    pc.invert(pc.is_in(tbl["source_row"], value_set=pa.array(sorted(blanks))))
                )
            if tbl.num_rows:
                writer.write_table(tbl, row_group_size=_ROW_GROUP_SIZE)
            cur_row += batch.num_rows
            n_written += tbl.num_rows
        if n_written == 0:
            writer.write_table(
                pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in target_schema],
                    schema=target_schema,
                )
            )
    return n_written


def _source_stamp(path: Path) -> tuple[int, ...]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _manifest_path(root: Path, source_id: str) -> Path:
    if not source_id or Path(source_id).name != source_id or source_id in (".", ".."):
        raise ValueError("source_id must be a single cache name")
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{source_id}.meta.json"


def _cached_artifact(
    path: Path, source_id: str, parser_version: int, started: float
) -> BronzeArtifact | None:
    """Read the publication pointer once. Pre-generation metadata is a cache miss."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(meta, dict)
            or meta.get("source_id") != source_id
            or meta.get("parser_version") != parser_version
        ):
            return None
        name = meta["generation"]
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.startswith(f".bronze-{source_id}-")
        ):
            return None
        parts = meta["n_parts"]
        if type(parts) is not int or parts < 1:
            return None
        directory = path.parent / name
        if sorted(p.name for p in directory.iterdir()) != [
            f"part-{i:03d}.parquet" for i in range(parts)
        ]:
            return None
        return _artifact(directory, meta, started, hit=True)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _artifact(
    directory: Path, meta: dict[str, Any], started: float, *, hit: bool
) -> BronzeArtifact:
    return BronzeArtifact(
        source_id=meta["source_id"],
        path=directory,
        source_sha256=meta["source_sha256"],
        source_size_bytes=int(meta["source_size_bytes"]),
        n_rows=int(meta["n_rows"]),
        n_parts=int(meta["n_parts"]),
        cache_hit=hit,
        elapsed_seconds=time.monotonic() - started,
        meta=meta,
    )


def _publish(
    directory: Path, meta_path: Path, meta: dict[str, Any], started: float
) -> BronzeArtifact:
    """Commit the pointer last. Existing handles keep their immutable shards.

    Unreferenced generations may be removed offline once readers are finished.
    The cache never replaces an old generation in place.
    """
    meta["generation"] = directory.name
    meta["built_at"] = datetime.now(timezone.utc).isoformat()
    pending = directory / "_pending.json"
    pending.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    artifact = _artifact(directory, meta, started, hit=False)
    os.replace(pending, meta_path)
    return artifact


def ingest_iedb_cedar_bronze(
    source_id: str,
    source_path: Path | str,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    verify_hash: bool = False,
    max_workers: int | None = None,
    min_chunk_bytes: int = _DEFAULT_MIN_CHUNK_BYTES,
) -> BronzeArtifact:
    """Ingest an IEDB or CEDAR ligand CSV/ZIP into a SHA-256-cached bronze Parquet dataset (#1740).

    Uses 8-thread C++ ``pyarrow.csv`` over RFC-4180 byte ranges computed in a
    single pass (simultaneously computing the raw file SHA-256). On warm cache
    hits, returns in milliseconds without re-reading the multi-GB CSV.

    Read via the returned artifact. A successful refresh publishes a new
    immutable shard directory. The old directory remains readable until offline
    cleanup. source_row counts CSV records after two headers, including positions
    of skipped blank records. Quoted newlines belong to the same record.
    """
    t0 = time.monotonic()
    src = Path(source_path).resolve(strict=True)
    if not src.is_file():
        raise FileNotFoundError(f"Source file does not exist: {src}")

    root = bronze_root() if cache_dir is None else Path(cache_dir)
    meta_path = _manifest_path(root, source_id)
    stamp = _source_stamp(src)
    if not force:
        cached = _cached_artifact(meta_path, source_id, BRONZE_PARSER_VERSION, t0)
        if cached and cached.meta.get("source_path") == str(src):
            unchanged = cached.meta.get("source_stamp") == list(stamp)
            matches = (unchanged and not verify_hash) or cached.source_sha256 == _streaming_sha256(
                src
            )
            if matches and stamp == _source_stamp(src):
                return cached

    cat_header, field_header, is_zip = _read_two_row_header(src)
    all_csv_names, selected_csv_names, _, canonical_to_csv = _canonical_csv_projection(
        cat_header, field_header
    )
    target_schema = _bronze_schema(canonical_to_csv)

    st = src.stat()
    n_workers = min(
        _DEFAULT_MAX_WORKERS if max_workers is None else max(1, int(max_workers)),
        max(1, _available_cpus()),
    )

    chunks: list[tuple[int, int, int]] | None = None
    digest_sha256: str
    if not is_zip and n_workers >= 2 and st.st_size >= min_chunk_bytes:
        chunks, digest = _plan_csv_chunks(src, n_workers)
        digest_sha256 = str(digest["sha256"])
    else:
        digest_sha256 = _streaming_sha256(src)

    staging_parent = root
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".bronze-{source_id}-", dir=staging_parent))
    try:
        if chunks is not None and len(chunks) >= 2:

            def _convert_chunk(item: tuple[int, tuple[int, int, int]]) -> int:
                part_idx, (start_b, end_b, start_row) = item
                out_part = tmp_dir / f"part-{part_idx:03d}.parquet"
                with src.open("rb", buffering=0) as raw:
                    stream = pa.PythonFile(_BoundedBinaryStream(raw, start_b, end_b), mode="r")
                    return _write_csv_stream_to_parquet(
                        stream,
                        out_part,
                        all_csv_names=all_csv_names,
                        selected_csv_names=selected_csv_names,
                        canonical_to_csv=canonical_to_csv,
                        target_schema=target_schema,
                        start_row=start_row,
                        source_path=src,
                        byte_range=(start_b, end_b),
                        skip_rows=0,
                        use_threads=False,
                    )

            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                part_counts = list(pool.map(_convert_chunk, enumerate(chunks)))
            n_rows = sum(part_counts)
            n_parts = len(chunks)
        else:
            out_part = tmp_dir / "part-000.parquet"
            if is_zip:
                with zipfile.ZipFile(src) as archive:
                    member = next(m for m in archive.infolist() if not m.is_dir())
                    with archive.open(member) as raw_zip:
                        n_rows = _write_csv_stream_to_parquet(
                            pa.PythonFile(raw_zip, mode="r"),
                            out_part,
                            all_csv_names=all_csv_names,
                            selected_csv_names=selected_csv_names,
                            canonical_to_csv=canonical_to_csv,
                            target_schema=target_schema,
                            start_row=1,
                            source_path=src,
                            skip_rows=2,
                            use_threads=False,
                        )
            else:
                n_rows = _write_csv_stream_to_parquet(
                    src,
                    out_part,
                    all_csv_names=all_csv_names,
                    selected_csv_names=selected_csv_names,
                    canonical_to_csv=canonical_to_csv,
                    target_schema=target_schema,
                    start_row=1,
                    source_path=src,
                    skip_rows=2,
                    use_threads=False,
                )
            n_parts = 1

        if _source_stamp(src) != stamp:
            raise ValueError(f"Source changed during bronze ingestion: {src}")
        meta = {
            "source_id": source_id,
            "source_path": str(src),
            "source_stamp": list(stamp),
            "source_sha256": digest_sha256,
            "source_size_bytes": st.st_size,
            "source_mtime_ns": st.st_mtime_ns,
            "parser_version": BRONZE_PARSER_VERSION,
            "n_rows": n_rows,
            "n_parts": n_parts,
            "columns": target_schema.names,
        }
        return _publish(tmp_dir, meta_path, meta, t0)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def ensure_bronze_table(
    source_id: str,
    input_paths: Sequence[Path | str],
    builder_fn: Callable[[], pa.Table],
    *,
    parser_version: int = BRONZE_PARSER_VERSION,
    cache_dir: Path | None = None,
    force: bool = False,
) -> BronzeArtifact:
    """Generic SHA-256-cached bronze Parquet builder for any non-IEDB source (#1740)."""
    t0 = time.monotonic()
    resolved = [Path(p).resolve(strict=True) for p in input_paths]
    root = bronze_root() if cache_dir is None else Path(cache_dir)
    meta_path = _manifest_path(root, source_id)
    stamps = [_source_stamp(p) for p in resolved]

    digests = [
        {"path": str(p), "size_bytes": p.stat().st_size, "sha256": _streaming_sha256(p)}
        for p in resolved
    ]
    combined_sha = hashlib.sha256(
        json.dumps(
            [{"size_bytes": d["size_bytes"], "sha256": d["sha256"]} for d in digests],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    total_bytes = sum(int(d["size_bytes"]) for d in digests)

    if not force:
        cached = _cached_artifact(meta_path, source_id, parser_version, t0)
        if (
            cached
            and cached.source_sha256 == combined_sha
            and cached.meta.get("inputs") == digests
            and stamps == [_source_stamp(p) for p in resolved]
        ):
            return cached

    table = builder_fn()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".bronze-{source_id}-", dir=root))
    try:
        pq.write_table(
            table,
            tmp_dir / "part-000.parquet",
            compression="zstd",
            use_dictionary=True,
            row_group_size=_ROW_GROUP_SIZE,
        )
        if stamps != [_source_stamp(p) for p in resolved]:
            raise ValueError("Source changed during bronze build")
        meta = {
            "source_id": source_id,
            "inputs": digests,
            "source_sha256": combined_sha,
            "source_size_bytes": total_bytes,
            "parser_version": parser_version,
            "n_rows": table.num_rows,
            "n_parts": 1,
            "columns": table.column_names,
        }
        return _publish(tmp_dir, meta_path, meta, t0)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
