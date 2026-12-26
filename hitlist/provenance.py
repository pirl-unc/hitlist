"""Lossless source contributors without adding observation weight (#622).

IDs are readable row locators scoped to the source snapshots in build metadata.
They are not biological identities. The temporary graph lives on disk so capture
does not require another corpus-sized Python collection.
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import shutil
import sqlite3
import tempfile
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pyarrow as pa

from .dataset import dataset_path, dataset_snapshot

SCHEMA_VERSION = 1
RELATIONS = {
    "assay_copy": 1,
    "database_copy": 2,
    "within_file_overlap": 4,
    "supplementary_overlap": 8,
    "reference_overlap": 16,
}
CONTRIBUTOR_COLUMNS = [
    "provenance_id",
    "source_record_id",
    "source_dataset",
    "source_row",
    "original_pmid",
    "original_fields",
    "source_row_values",
    "attributed_sample_label",
    "attribution_evidence",
    "relationships",
    "relationship_status",
]


def file_digest(path: Path) -> dict:
    """Content fingerprint, streaming even for multi-gigabyte source CSVs."""
    import hashlib

    resolved = Path(path)
    with resolved.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256")
    return {"sha256": digest.hexdigest(), "size_bytes": resolved.stat().st_size}


def contributors_path() -> Path:
    from .downloads import data_dir

    return dataset_path("observation_contributors.parquet", root=data_dir())


@lru_cache(maxsize=128)
def _record_prefix(dataset):
    return f"record:{quote(dataset, safe='')}:row:"


@lru_cache(maxsize=32)
def _relationship_json(flags):
    return json.dumps([name for name, value in RELATIONS.items() if flags & value] or ["retained"])


def _parse_standard_assay_id(iri: str) -> int:
    """Return integer assay ID for ``http(s)://<host>/assay/<digits>``, else -1."""
    if iri.startswith("http://www.iedb.org/assay/"):
        tail = iri[26:]
        return int(tail) if tail.isdigit() else -1
    if iri.startswith("https://www.iedb.org/assay/"):
        tail = iri[27:]
        return int(tail) if tail.isdigit() else -1
    if iri.startswith("http://www.cedar.org/assay/"):
        tail = iri[27:]
        return int(tail) if tail.isdigit() else -1
    pos = iri.find("/assay/")
    if pos < 0:
        return -1
    if iri.startswith("http://"):
        host_start = 7
    elif iri.startswith("https://"):
        host_start = 8
    else:
        return -1
    if pos <= host_start or "/" in iri[host_start:pos]:
        return -1
    tail = iri[pos + 7 :]
    if tail.isdigit():
        return int(tail)
    return -1


class ProvenanceStorageError(RuntimeError):
    """The disposable contributor graph or output filesystem ran out of capacity."""


def _env_bytes(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number of GiB")
    return int(value * 1024**3)


class ContributorCollector:
    """Lossless, build-local graph with a capped disposable scratch database.

    Scratch is not a restart checkpoint: a failed build discards it. All graph
    work sets live in the capped database, never a corpus-wide SQLite sort.
    """

    _ROOT_BATCH_SIZE = 16384
    _OUTPUT_BATCH_BYTES = 16 * 1024**2
    _OUTPUT_BATCH_ROWS = 50000
    _CAPTURE_BATCH_ROWS = 512
    _CAPTURE_BATCH_BYTES = 1024**2
    _EDGE_BATCH_ROWS = 8192
    _ASSAY_BATCH_ROWS = 4096
    _ASSAY_BITSET_BITS = 1 << 25  # 33,554,432 bits = 4 MiB fixed cap per active scan
    _DECODE_CACHE_BYTES = 64 * 1024**2

    def __init__(self, *, scratch_dir=None, max_scratch_bytes=None, min_free_bytes=None):
        self.scratch_dir = Path(
            scratch_dir or os.environ.get("HITLIST_PROVENANCE_SCRATCH_DIR") or tempfile.gettempdir()
        )
        self.max_scratch_bytes = (
            _env_bytes("HITLIST_PROVENANCE_MAX_GB", "16")
            if max_scratch_bytes is None
            else max_scratch_bytes
        )
        self.min_free_bytes = (
            _env_bytes("HITLIST_PROVENANCE_MIN_FREE_GB", "1")
            if min_free_bytes is None
            else min_free_bytes
        )
        if self.max_scratch_bytes < 4096 or self.min_free_bytes < 0:
            raise ValueError(
                "Scratch budget must be at least 4096 bytes; free-space reserve must be nonnegative"
            )
        self._next_space_check = 0
        self._space_ops = 0
        self._capacity_error = None
        self._published = False
        self._output_directory = None
        self._temporary = None
        self.db = None
        self.sources = {}
        self._scan_count = 0
        self._codec = pa.Codec("zstd", compression_level=1)
        self._block_id = 0
        self._pending_payloads = []
        self._pending_records = []
        self._pending_edges = []
        self._pending_assays = []
        self._assay_bitset: bytearray | None = None
        self._assay_bitset_scan_id: int | None = None
        self._last_row_by_dataset: dict[str, int] = {}
        self._pending_bytes = 0
        self._decoded_blocks = OrderedDict()
        self._decoded_bytes = 0
        self._fields_encoder = json.JSONEncoder(sort_keys=True)

    def _storage_error(self, reason):
        return ProvenanceStorageError(
            f"Contributor build stopped: {reason}. Scratch directory: {self.scratch_dir}; "
            f"database limit: {self.max_scratch_bytes / 1024**3:.3f} GiB; "
            f"free-space reserve: {self.min_free_bytes / 1024**3:.3f} GiB. "
            "Free space or choose HITLIST_PROVENANCE_SCRATCH_DIR (default: TMPDIR); "
            "increase HITLIST_PROVENANCE_MAX_GB only on a filesystem with capacity. "
            "The required space depends on the source rows and contributor links. "
            "Existing published contributor data is preserved; owned scratch and partial "
            "output are removed. Retry the build after correcting capacity."
        )

    def _check_space(self, *, force=False):
        if not force:
            self._space_ops += 1
            if self._space_ops < 1024:
                return
            self._space_ops = 0
            now = time.monotonic()
            if now < self._next_space_check:
                return
            self._next_space_check = now + 1
        else:
            self._space_ops = 0
            self._next_space_check = time.monotonic() + 1
        for directory in {d for d in (self.scratch_dir, self._output_directory) if d is not None}:
            free = shutil.disk_usage(directory).free
            if free <= self.min_free_bytes:
                raise self._storage_error(
                    f"{directory} has only {free / 1024**3:.3f} GiB available"
                )

    def _progress(self):
        # Long SQL statements must also notice other processes filling the disk.
        try:
            self._check_space()
        except ProvenanceStorageError as error:
            self._capacity_error = error
            return 1
        return 0

    def _require_db(self) -> sqlite3.Connection:
        if self.db is None:
            raise RuntimeError("Provenance graph database is closed")
        return self.db

    def _execute(self, sql, parameters=()):
        self._check_space()
        try:
            return self._require_db().execute(sql, parameters)
        except sqlite3.Error as error:
            translated = self._translate_error(error)
            if translated is not None:
                raise translated from error
            raise

    def _executemany(self, sql, parameters):
        self._check_space()
        try:
            return self._require_db().executemany(sql, parameters)
        except sqlite3.Error as error:
            translated = self._translate_error(error)
            if translated is not None:
                raise translated from error
            raise

    def _close(self):
        self._pending_payloads.clear()
        self._pending_records.clear()
        self._pending_edges.clear()
        self._pending_assays.clear()
        self._assay_bitset = None
        self._assay_bitset_scan_id = None
        self._last_row_by_dataset.clear()
        self._decoded_blocks.clear()
        self._pending_bytes = self._decoded_bytes = 0
        if self.db is not None:
            self.db.close()
        if self._temporary is not None:
            self._temporary.cleanup()

    def _translate_error(self, error):
        # The enclosing builder also writes other artifacts after write().
        # Their failures must not claim the old contributor file is intact.
        if self._published:
            return None
        if self._capacity_error is not None:
            return self._capacity_error
        # Explicitly constructed SQLite errors may lack sqlite_errorcode.
        if isinstance(error, sqlite3.Error) and (
            getattr(error, "sqlite_errorcode", None) == 13
            or str(error) == "database or disk is full"
        ):
            return self._storage_error("SQLite reached the scratch limit or the filesystem is full")
        if isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EDQUOT}:
            return self._storage_error(
                f"filesystem capacity exhausted at {error.filename or self._output_directory or self.scratch_dir}"
            )
        return None

    def __enter__(self):
        try:
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
            self._check_space(force=True)
            available = shutil.disk_usage(self.scratch_dir).free - self.min_free_bytes
            self.max_scratch_bytes = min(self.max_scratch_bytes, available) // 4096 * 4096
            if self.max_scratch_bytes < 4096:
                raise self._storage_error("insufficient space for the scratch database")
            self._temporary = tempfile.TemporaryDirectory(
                prefix="hitlist-contributors-", dir=self.scratch_dir
            )
            self.db = sqlite3.connect(str(Path(self._temporary.name) / "records.sqlite"))
            # Only disposable scratch uses OFF: no rollback/WAL files can grow
            # outside max_page_count. Never use these settings on published data.
            self.db.executescript(f"""
                PRAGMA page_size=4096;
                PRAGMA journal_mode=OFF;
                PRAGMA synchronous=OFF;
                PRAGMA mmap_size=0;
                PRAGMA cache_size=-65536;
                PRAGMA automatic_index=OFF;
                PRAGMA max_page_count={self.max_scratch_bytes // 4096};
                CREATE TABLE payload_blocks (id INTEGER PRIMARY KEY, payload BLOB, raw_size INTEGER);
                CREATE TABLE records (id TEXT PRIMARY KEY, dataset TEXT, row_number INTEGER,
                                      block_id INTEGER, byte_offset INTEGER, byte_length INTEGER,
                                      pmid TEXT) WITHOUT ROWID;
                CREATE TABLE edges (source TEXT, target TEXT, relation INTEGER, label TEXT);
                CREATE INDEX edge_target ON edges(target);
                CREATE TABLE retained (id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE assays (scan_id INTEGER, iri TEXT, record_id TEXT,
                                     PRIMARY KEY (scan_id, iri)) WITHOUT ROWID;
            """)
            for table in ("ancestry", "frontier", "next_frontier"):
                self.db.execute(f"""
                    CREATE TABLE {table} (root TEXT, node TEXT, label TEXT, relations INTEGER,
                                         PRIMARY KEY (root, node, label, relations)) WITHOUT ROWID
                """)
            self.db.set_progress_handler(self._progress, 100000)
            return self
        except BaseException as error:
            self._close()
            translated = self._translate_error(error)
            if translated is not None:
                raise translated from error
            raise

    def __exit__(self, exc_type, error, traceback):
        self._close()

    def register_source(
        self,
        dataset: str,
        path: Path,
        *,
        description="",
        digest: Mapping[str, str | int] | None = None,
    ):
        resolved_digest = (
            {"sha256": str(digest["sha256"]), "size_bytes": int(digest["size_bytes"])}
            if digest is not None
            else file_digest(path)
        )
        snapshot = {
            "path": str(path),
            **resolved_digest,
            "upstream_description": description,
            "locator_basis": "ingested_csv_logical_data_row_1_based",
            "upstream_record_locator_status": (
                "assay_iri_when_reported" if dataset in {"iedb", "cedar"} else "not_available"
            ),
        }
        if dataset in self.sources and self.sources[dataset] != snapshot:
            raise ValueError(f"Conflicting source snapshots for {dataset}")
        self.sources[dataset] = snapshot

    def record(self, dataset, row_number, fields, row_values) -> str:
        # Keep the original JSON strings byte-for-byte, including Unicode
        # escaping and unmapped cells. Compress bounded groups so repeated
        # source metadata shares one dictionary instead of one per row.
        payload = (self._fields_encoder.encode(fields) + "\n" + json.dumps(row_values)).encode()
        pmid = str(fields.get("pmid", fields.get("manifest", {}).get("pmid", "")))
        return self._record_payload(dataset, row_number, payload, pmid)

    def csv_record_writer(self, dataset, columns):
        """Bind a CSV layout and encode each string cell once for both JSON views.

        CSV readers return only strings. The general record method still owns
        nested/typed supplementary payloads. Reusing JSON's string encoder here
        preserves its exact escaping, spaces, key order and unmapped cells.
        Only the preceding bounded row is retained to reuse unchanged cells.
        """
        prefixes = tuple(
            (json.dumps(name) + ": ", index) for name, index in sorted(columns.items())
        )
        col_to_mapped: dict[int, list[tuple[int, str]]] = {}
        for pos, (prefix, index) in enumerate(prefixes):
            col_to_mapped.setdefault(index, []).append((pos, prefix))
        max_mapped_idx = max(col_to_mapped, default=-1)
        col_to_mapped_seq: tuple[tuple[tuple[int, str], ...] | None, ...] = tuple(
            tuple(col_to_mapped[i]) if i in col_to_mapped else None
            for i in range(max_mapped_idx + 1)
        )
        n_mapped_seq = len(col_to_mapped_seq)
        pmid_index = columns.get("pmid")
        escape = json.encoder.encode_basestring_ascii
        record_payload = self._record_payload
        max_cache_bytes = self._CAPTURE_BATCH_BYTES
        previous = ()
        encoded = []
        mapped = []

        def record_row(row_number, row_values):
            nonlocal previous, encoded, mapped
            n_columns = len(row_values)
            if len(previous) == n_columns and mapped:
                for index in range(n_columns):
                    value = row_values[index]
                    if value != previous[index]:
                        enc = escape(value)
                        encoded[index] = enc
                        if index < n_mapped_seq:
                            targets = col_to_mapped_seq[index]
                            if targets is not None:
                                for pos, prefix in targets:
                                    mapped[pos] = prefix + enc
            else:
                encoded = list(map(escape, row_values))
                mapped = [
                    prefix + (encoded[index] if index < n_columns else '""')
                    for prefix, index in prefixes
                ]
            payload = ("{" + ", ".join(mapped) + "}\n[" + ", ".join(encoded) + "]").encode()
            if len(payload) <= max_cache_bytes:
                # A caller may reuse and mutate its CSV row list.
                previous = list(row_values)
            else:
                previous, encoded, mapped = (), [], []
            pmid = (
                row_values[pmid_index] if pmid_index is not None and pmid_index < n_columns else ""
            )
            return record_payload(dataset, row_number, payload, pmid)

        return record_row

    def _record_payload(self, dataset, row_number, payload, pmid):
        row_int = int(row_number)
        record_id = f"{_record_prefix(dataset)}{row_int}"
        if (
            self._pending_payloads
            and self._pending_bytes + len(payload) > self._CAPTURE_BATCH_BYTES
        ):
            self._flush_payloads()
        row_tuple = (
            record_id,
            dataset,
            row_int,
            self._block_id,
            self._pending_bytes,
            len(payload),
            pmid,
        )
        prev_row = self._last_row_by_dataset.get(dataset, -1)
        if row_int > prev_row:
            self._last_row_by_dataset[dataset] = row_int
            self._pending_records.append(row_tuple)
        else:
            # Non-monotonic or duplicate row_number: flush pending rows and
            # insert immediately so SQLite enforces PRIMARY KEY without delay.
            if self._pending_records:
                self._executemany(
                    "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)", self._pending_records
                )
                self._pending_records.clear()
            self._execute("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)", row_tuple)
        self._pending_payloads.append(payload)
        self._pending_bytes += len(payload)
        if (
            len(self._pending_payloads) >= self._CAPTURE_BATCH_ROWS
            or self._pending_bytes >= self._CAPTURE_BATCH_BYTES
        ):
            self._flush_payloads()
        return record_id

    def _flush_edges(self):
        if not self._pending_edges:
            return
        self._executemany("INSERT INTO edges VALUES (?, ?, ?, ?)", self._pending_edges)
        self._pending_edges.clear()

    def _flush_assays(self):
        if not self._pending_assays:
            return
        self._executemany("INSERT OR IGNORE INTO assays VALUES (?, ?, ?)", self._pending_assays)
        self._pending_assays.clear()

    def _flush_payloads(self):
        """Publish one bounded scratch block; a single oversized row stands alone."""
        if self._pending_records:
            self._executemany(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)", self._pending_records
            )
            self._pending_records.clear()
        if not self._pending_payloads:
            return
        payload = self._codec.compress(b"".join(self._pending_payloads), asbytes=True)
        self._execute(
            "INSERT INTO payload_blocks VALUES (?, ?, ?)",
            (self._block_id, payload, self._pending_bytes),
        )
        self._block_id += 1
        self._pending_payloads.clear()
        self._pending_bytes = 0

    def _payload(self, block_id, offset, length):
        """Decode with a byte-capped LRU; graph traversal need not follow source order."""
        block = self._decoded_blocks.pop(block_id, None)
        if block is not None:
            self._decoded_blocks[block_id] = block
        else:
            row = self._execute(
                "SELECT payload, raw_size FROM payload_blocks WHERE id=?", (block_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing contributor payload block: {block_id}")
            block = self._codec.decompress(row[0], decompressed_size=row[1], asbytes=True)
            if len(block) <= self._DECODE_CACHE_BYTES:
                while self._decoded_bytes + len(block) > self._DECODE_CACHE_BYTES:
                    _, evicted = self._decoded_blocks.popitem(last=False)
                    self._decoded_bytes -= len(evicted)
                self._decoded_blocks[block_id] = block
                self._decoded_bytes += len(block)
        if offset < 0 or length < 0 or offset + length > len(block):
            raise ValueError("Contributor payload slice exceeds its block")
        return block[offset : offset + length]

    def _set_scratch_limit(self, n_bytes):
        """Apply a temporary reservation within the caller's total scratch budget."""
        db = self._require_db()
        self._flush_payloads()
        self._flush_edges()
        self._flush_assays()
        n_pages = n_bytes // 4096
        if db.execute("PRAGMA page_count").fetchone()[0] > n_pages:
            raise self._storage_error("existing graph exceeds its reserved scratch space")
        actual = db.execute(f"PRAGMA max_page_count={n_pages}").fetchone()[0]
        if actual != n_pages:
            raise self._storage_error("could not apply the scratch reservation")
        self.max_scratch_bytes = n_pages * 4096

    def _export_snapshot(self, path):
        """Move a closed, disposable worker graph; this is not a public artifact."""
        path = Path(path)
        if path.exists():
            raise ValueError("Contributor snapshot destination already exists")
        db = self._require_db()
        if self._temporary is None:
            raise RuntimeError("Provenance scratch directory is closed")
        self._flush_payloads()
        self._flush_edges()
        self._flush_assays()
        self._assay_bitset = None
        db.commit()
        db.close()
        self.db = None
        (Path(self._temporary.name) / "records.sqlite").replace(path)
        return self.sources

    def _import_snapshot(
        self,
        path,
        sources,
        *,
        allow_same_source: bool = False,
        chunk_scan_id: int | None = None,
    ) -> list[str]:
        """Merge a private source worker's graph without changing public identities.

        When ``chunk_scan_id`` is provided (chunk-parallel scanning of a single
        source, #1737), reconciles ``captured.assays`` against already-imported
        chunks under ``chunk_scan_id``: any assay IRI already seen in an earlier
        chunk is redirected to the earlier chunk's winning ``record_id`` with
        ``assay_copy`` (replacing its chunk-local outgoing edges) and its
        ``record_id`` is returned so the caller can drop its emitted table rows.
        """
        overlap = self.sources.keys() & sources.keys()
        if overlap:
            if not allow_same_source:
                raise ValueError("Contributor snapshot repeats a source namespace")
            for name in overlap:
                cur = self.sources[name]
                inc = sources[name]
                if (cur.get("sha256"), cur.get("size_bytes")) != (
                    inc.get("sha256"),
                    inc.get("size_bytes"),
                ):
                    raise ValueError(
                        f"Contributor chunk snapshot digest mismatch for source {name!r}"
                    )
        db = self._require_db()
        self._flush_payloads()
        self._flush_edges()
        self._flush_assays()
        self._assay_bitset = None
        db.commit()
        self._execute("ATTACH DATABASE ? AS captured", (str(path),))
        dup_record_ids: list[str] = []
        created_temp = False
        try:
            next_block = self._execute(
                "SELECT COALESCE(MAX(id) + 1, 0) FROM captured.payload_blocks"
            ).fetchone()[0]
            self._execute(
                "INSERT INTO payload_blocks SELECT id + ?, payload, raw_size "
                "FROM captured.payload_blocks",
                (self._block_id,),
            )
            self._execute(
                "INSERT INTO records SELECT id, dataset, row_number, block_id + ?, "
                "byte_offset, byte_length, pmid FROM captured.records",
                (self._block_id,),
            )
            if chunk_scan_id is not None:
                cross_chunk_dups = self._execute(
                    "SELECT ca.record_id, pa.record_id "
                    "FROM captured.assays ca "
                    "JOIN assays pa ON pa.scan_id = ? AND pa.iri = ca.iri",
                    (chunk_scan_id,),
                ).fetchall()
                self._execute(
                    "INSERT OR IGNORE INTO assays SELECT ?, iri, record_id FROM captured.assays",
                    (chunk_scan_id,),
                )
                if cross_chunk_dups:
                    dup_record_ids = [dup_id for dup_id, _ in cross_chunk_dups]
                    self._execute(
                        "CREATE TEMP TABLE IF NOT EXISTS _hitlist_chunk_dups "
                        "(record_id TEXT PRIMARY KEY) WITHOUT ROWID"
                    )
                    created_temp = True
                    self._execute("DELETE FROM temp._hitlist_chunk_dups")
                    self._executemany(
                        "INSERT INTO temp._hitlist_chunk_dups VALUES (?)",
                        [(dup_id,) for dup_id in dup_record_ids],
                    )
                    self._execute(
                        "INSERT INTO edges "
                        "SELECT e.source, e.target, e.relation, e.label "
                        "FROM captured.edges e "
                        "LEFT JOIN temp._hitlist_chunk_dups d ON d.record_id = e.source "
                        "WHERE d.record_id IS NULL"
                    )
                    self._executemany(
                        "INSERT INTO edges VALUES (?, ?, ?, '')",
                        [
                            (dup_id, winner_id, RELATIONS["assay_copy"])
                            for dup_id, winner_id in cross_chunk_dups
                        ],
                    )
                else:
                    self._execute(
                        "INSERT INTO edges SELECT source, target, relation, label "
                        "FROM captured.edges"
                    )
            else:
                self._execute(
                    "INSERT INTO edges SELECT source, target, relation, label FROM captured.edges"
                )
            db.commit()
            self._block_id += next_block
            self.sources.update(sources)
        except BaseException:
            # Preserve the import error if cleanup also encounters a damaged DB.
            # The enclosing build discards this graph and never publishes it.
            with contextlib.suppress(sqlite3.Error):
                db.rollback()
                if created_temp:
                    db.execute("DROP TABLE IF EXISTS temp._hitlist_chunk_dups")
                db.execute("DETACH DATABASE captured")
            raise
        else:
            if created_temp:
                db.execute("DROP TABLE IF EXISTS temp._hitlist_chunk_dups")
            db.execute("DETACH DATABASE captured")
        return dup_record_ids

    def observe(self, record_id: str, sample_label="") -> str:
        node = f"observation:{record_id}"
        if sample_label:
            node += f"|sample:{quote(sample_label, safe='')}"
        self._pending_edges.append((record_id, node, 0, sample_label))
        if len(self._pending_edges) >= self._EDGE_BATCH_ROWS:
            self._flush_edges()
        return node

    def begin_scan(self):
        self._scan_count += 1
        return self._scan_count

    def duplicate_assay(self, scan_id, iri, record_id):
        aid = _parse_standard_assay_id(iri)
        if 0 <= aid < self._ASSAY_BITSET_BITS:
            if self._assay_bitset_scan_id != scan_id or self._assay_bitset is None:
                self._flush_assays()
                self._assay_bitset = bytearray(self._ASSAY_BITSET_BITS >> 3)
                self._assay_bitset_scan_id = scan_id
            byte_idx = aid >> 3
            mask = 1 << (aid & 7)
            if not (self._assay_bitset[byte_idx] & mask):
                self._assay_bitset[byte_idx] |= mask
                self._pending_assays.append((scan_id, iri, record_id))
                if len(self._pending_assays) >= self._ASSAY_BATCH_ROWS:
                    self._flush_assays()
                return False
            self._flush_assays()
        elif self._pending_assays:
            self._flush_assays()
        inserted = self._execute(
            "INSERT OR IGNORE INTO assays VALUES (?, ?, ?)", (scan_id, iri, record_id)
        ).rowcount
        if inserted:
            return False
        first = self._execute(
            "SELECT record_id FROM assays WHERE scan_id=? AND iri=?", (scan_id, iri)
        ).fetchone()[0]
        self.redirect(record_id, first, "assay_copy")
        return True

    def redirect(self, source: str, target: str, relationship: str):
        if source == target:
            raise ValueError("A contributor cannot redirect to itself")
        self._pending_edges.append((source, target, RELATIONS[relationship], ""))
        if len(self._pending_edges) >= self._EDGE_BATCH_ROWS:
            self._flush_edges()

    def retain_duplicates(self, frame, keys, relationship, *, uncertain_keys=()):
        """Record redirects before a keep-first deduplication of ``frame``."""
        if "provenance_id" not in frame or frame.empty:
            return
        pids = frame["provenance_id"].tolist()
        key_list = keys.tolist()
        rel_default = RELATIONS[relationship]
        rel_uncertain = RELATIONS["reference_overlap"]
        uncertain = (
            uncertain_keys if isinstance(uncertain_keys, (set, frozenset)) else set(uncertain_keys)
        )
        winners: dict = {}
        edges = self._pending_edges
        batch_limit = self._EDGE_BATCH_ROWS
        for pid, key in zip(pids, key_list):
            winner = winners.get(key)
            if winner is None:
                winners[key] = pid
            else:
                if pid == winner:
                    raise ValueError("A contributor cannot redirect to itself")
                edges.append((pid, winner, rel_uncertain if key in uncertain else rel_default, ""))
                if len(edges) >= batch_limit:
                    self._flush_edges()

    def _iter_links(self):
        """Traverse narrow identities in capped tables before reading payloads.

        UNION semantics are enforced by work-table primary keys, including the
        label and accumulated flags. This preserves multiple paths and cycles.
        Separate frontier tables avoid a self-insert's implicit materialization.
        """
        last_root = ""
        while roots := self._execute(
            "SELECT id FROM retained WHERE id > ? ORDER BY id LIMIT ?",
            (last_root, self._ROOT_BATCH_SIZE),
        ).fetchall():
            last_root = roots[-1][0]
            self._require_db().executemany(
                "INSERT INTO frontier VALUES (?, ?, '', 0)", ((root, root) for (root,) in roots)
            )
            frontier, next_frontier = "frontier", "next_frontier"
            while True:
                self._execute(f"INSERT INTO ancestry SELECT * FROM {frontier}")
                added = self._execute(f"""
                    INSERT OR IGNORE INTO {next_frontier}
                    SELECT f.root, e.source,
                           CASE WHEN e.label != '' THEN e.label ELSE f.label END,
                           f.relations | e.relation
                    FROM {frontier} f CROSS JOIN edges e ON e.target = f.node
                    WHERE NOT EXISTS (
                        SELECT 1 FROM ancestry a
                        WHERE a.root = f.root AND a.node = e.source
                          AND a.label = CASE WHEN e.label != '' THEN e.label ELSE f.label END
                          AND a.relations = (f.relations | e.relation)
                    )
                """).rowcount
                self._execute(f"DELETE FROM {frontier}")
                if not added:
                    break
                frontier, next_frontier = next_frontier, frontier
            # CROSS JOIN keeps the ordered narrow ancestry index outermost.
            # Ordering by a.node (equal to r.id) avoids sorting full payloads.
            cursor = self._execute("""
                SELECT a.root, r.id, r.dataset, r.row_number, r.pmid,
                       r.block_id, r.byte_offset, r.byte_length,
                       a.label, a.relations
                FROM ancestry a CROSS JOIN records r ON r.id = a.node
                ORDER BY a.root, a.node, a.label, a.relations
            """)
            while chunk := cursor.fetchmany(4096):
                yield from chunk
            self._execute("DELETE FROM ancestry")

    def write(self, frames, path: Path) -> dict:
        """Flatten retained contributors with capped graph work and byte-sized output batches."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pa.schema(
            [(c, pa.int64() if c == "source_row" else pa.string()) for c in CONTRIBUTOR_COLUMNS]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        self._output_directory = path.parent
        self._check_space(force=True)
        temporary = path.with_suffix(".parquet.partial")
        n_links = 0
        try:
            self._flush_payloads()
            self._flush_edges()
            self._flush_assays()
            self._assay_bitset = None
            self._assay_bitset_scan_id = None
            db = self._require_db()
            for frame in frames:
                if "provenance_id" in frame and len(frame):
                    db.executemany(
                        "INSERT INTO retained VALUES (?)",
                        [(value,) for value in frame["provenance_id"].tolist()],
                    )
            db.commit()
            with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
                c_node: list[str] = []
                c_source: list[str] = []
                c_dataset: list[str] = []
                c_row: list[int] = []
                c_pmid: list[str] = []
                c_fields: list[str] = []
                c_values: list[str] = []
                c_label: list[str] = []
                c_attr: list[str] = []
                c_rel: list[str] = []
                c_status: list[str] = []
                columns = (
                    c_node,
                    c_source,
                    c_dataset,
                    c_row,
                    c_pmid,
                    c_fields,
                    c_values,
                    c_label,
                    c_attr,
                    c_rel,
                    c_status,
                )
                a_node = c_node.append
                a_source = c_source.append
                a_dataset = c_dataset.append
                a_row = c_row.append
                a_pmid = c_pmid.append
                a_fields = c_fields.append
                a_values = c_values.append
                a_label = c_label.append
                a_attr = c_attr.append
                a_rel = c_rel.append
                a_status = c_status.append
                batch_bytes = 0
                batch_limit_bytes = self._OUTPUT_BATCH_BYTES
                batch_limit_rows = self._OUTPUT_BATCH_ROWS
                payload_fn = self._payload
                rel_json = _relationship_json
                for (
                    node,
                    source,
                    dataset,
                    row,
                    pmid,
                    block_id,
                    offset,
                    length,
                    label,
                    flags,
                ) in self._iter_links():
                    decoded = payload_fn(block_id, offset, length)
                    fields, _, values = decoded.decode().partition("\n")
                    batch_bytes += length + len(node) + len(source) + len(label)
                    a_node(node)
                    a_source(source)
                    a_dataset(dataset)
                    a_row(row)
                    a_pmid(pmid)
                    a_fields(fields)
                    a_values(values)
                    a_label(label)
                    a_attr("curated_peptide_map" if label else "not_attributed")
                    a_rel(rel_json(flags))
                    a_status("overlap_unresolved" if flags & 28 else "source_record")
                    if batch_bytes >= batch_limit_bytes or len(c_node) >= batch_limit_rows:
                        self._check_space(force=True)
                        writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                        n_links += len(c_node)
                        for col in columns:
                            col.clear()
                        batch_bytes = 0
                if c_node:
                    self._check_space(force=True)
                    writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                    n_links += len(c_node)
            # Catch source replacement during a long build instead of binding
            # rows to the digest of bytes that were never actually scanned.
            for source in self.sources.values():
                if file_digest(Path(source["path"])) != {
                    k: source[k] for k in ("sha256", "size_bytes")
                }:
                    raise ValueError("Source changed during build; rebuild observations")
            temporary.replace(path)
            self._published = True
        except (sqlite3.Error, OSError) as error:
            translated = self._translate_error(error)
            if translated is not None:
                raise translated from error
            raise
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "schema_version": SCHEMA_VERSION,
            "sources": self.sources,
            "contributors": {"file": path.name, **file_digest(path)},
            "n_contributor_links": n_links,
        }


def _verified_ligand_columns(source: Path, sha256: str | None) -> dict[str, int]:
    """Resolve captured row positions only against the original hashed CSV."""
    from .scanner import _open_csv

    if not sha256 or file_digest(source)["sha256"] != sha256:
        raise ValueError(f"Source CSV SHA-256 mismatch for {source}")
    _, columns, _, handle = _open_csv(Path(source))
    handle.close()
    return columns


def iter_contributor_assays(
    bundle_dir: Path,
    *,
    source_csvs: Mapping[str, Path],
    include_secondary: bool = False,
    batch_size: int = 8192,
) -> Iterator[pd.DataFrame]:
    """Stream typed ligand assay evidence from frozen or current captures.

    Supply the original CSV for each requested provider. Verify each layout
    and the contributor file once. The values come from the captured cells.
    By default emit only the record that owns each observation, including
    sample splits. Use the owning record's ligand type when rebuilding
    allele counts. Secondary links can disagree on assay or ligand type.
    """
    import pyarrow.parquet as pq

    from .assays import ASSAY_TYPE_COLUMNS, assay_type_fields
    from .ligand_types import OBJECT_TYPES

    if not source_csvs or not set(source_csvs) <= {"iedb", "cedar"}:
        raise ValueError("Select IEDB or CEDAR source CSVs")
    bundle = Path(bundle_dir)
    contract = json.loads((bundle / "observations_meta.json").read_text())["provenance"]
    if contract["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported contributor schema")
    path = bundle / "observation_contributors.parquet"
    if file_digest(path)["sha256"] != contract["contributors"]["sha256"]:
        raise ValueError("Contributor SHA-256 mismatch")
    fields = ("assay_iri", "assay_method", "response_measured")
    layouts = {}
    for provider, source in source_csvs.items():
        columns = _verified_ligand_columns(source, contract["sources"][provider]["sha256"])
        layouts[provider] = (
            *(columns[key] for key in fields),
            columns.get("assay_type_iri"),
            columns.get("epitope_object_type_raw"),
        )

    keys = ["provenance_id", "source_record_id", "source_dataset", "source_row"]
    output = [
        *keys,
        "is_direct_contributor",
        *fields,
        *ASSAY_TYPE_COLUMNS,
        "epitope_object_type_raw",
        "ligand_type",
    ]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=[*keys, "source_row_values"]
    ):
        rows = []
        for node, record, provider, number, payload in zip(
            *(col.to_pylist() for col in batch.columns), strict=True
        ):
            layout = layouts.get(provider)
            if layout is None:
                continue
            direct = node.partition("|sample:")[0] == "observation:" + record
            if not direct and not include_secondary:
                continue
            if record != f"{_record_prefix(provider)}{number}":
                raise ValueError(f"Inconsistent contributor locator for {record}")
            cells = json.loads(payload)
            iri, method, response, assay_type, object_type = (
                cells[i] if i is not None and i < len(cells) else "" for i in layout
            )
            object_type = object_type.strip()
            rows.append(
                (
                    node,
                    record,
                    provider,
                    number,
                    direct,
                    iri,
                    method,
                    response,
                    *assay_type_fields(assay_type),
                    object_type or None,
                    OBJECT_TYPES.get(object_type, "unknown"),
                )
            )
        if rows:
            frame = pd.DataFrame(rows, columns=output)
            for key in (*ASSAY_TYPE_COLUMNS, "epitope_object_type_raw", "ligand_type"):
                frame[key] = frame[key].astype("string")
            yield frame


@dataset_snapshot()
def _contributor_contract(*, verify_hashes=False):
    """Check captured artifacts using stats, or hashes for contributor reads."""
    from .builder import _binding_path, _cache_meta, _observations_path, _other_assays_path

    metadata = _cache_meta()
    contract = metadata.get("provenance")
    if not contract:
        return None
    if contract.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported contributor schema; rebuild observations")
    if metadata.get("artifact_version", 0) >= 9 and "other_assays" not in contract["indexes"]:
        raise ValueError("Provenance contract missing other assays; rebuild observations")
    artifacts = [
        ("contributors", contributors_path(), contract["contributors"]),
        ("observations", _observations_path(), contract["indexes"]["observations"]),
        ("binding", _binding_path(), contract["indexes"]["binding"]),
    ]
    if "other_assays" in contract["indexes"]:
        artifacts.append(
            ("other_assays", _other_assays_path(), contract["indexes"]["other_assays"])
        )
    for name, path, expected in artifacts:
        matches = path.exists() and path.stat().st_size == expected["size_bytes"]
        if matches:
            stamp = metadata.get("parquets", {}).get(name, {})
            # Copied/downloaded artifacts can have new mtimes without changed
            # bytes. Verify that case instead of requiring an unnecessary rebuild.
            if verify_hashes or stamp.get("mtime") != path.stat().st_mtime:
                matches = file_digest(path)["sha256"] == expected["sha256"]
        if not matches:
            raise ValueError(f"Provenance artifact mismatch: {path.name}; rebuild observations")
    return contract


@dataset_snapshot()
def load_contributors(provenance_ids=None) -> pd.DataFrame:
    """Load source contributors after verifying sidecar and index content hashes.

    Legacy indexes return an empty table; a claimed capture must be intact.
    """
    contract = _contributor_contract(verify_hashes=True)
    if not contract:
        if provenance_ids is not None and any(provenance_ids):
            raise ValueError("Provenance metadata missing; rebuild observations")
        return pd.DataFrame(columns=CONTRIBUTOR_COLUMNS)
    filters = None
    if provenance_ids is not None:
        ids = sorted(set(provenance_ids) - {""})
        if not ids:
            return pd.DataFrame(columns=CONTRIBUTOR_COLUMNS)
        filters = [("provenance_id", "in", ids)]
    return pd.read_parquet(contributors_path(), filters=filters)
