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

"""Atomic writer and lightweight PyArrow-only reader (``hitlist.open_release``) for Hitlist v2 (#1740)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq

from .schema import (
    FORMAT_NAME,
    MS_PEPTIDES_SCHEMA,
    OPTIONAL_TABLES,
    PRIOR_REQUIRED_TABLES_V1_TO_V4,
    PRIOR_REQUIRED_TABLES_V5_TO_V7,
    REQUIRED_TABLES,
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    align_table_to_schema,
    empty_table,
    file_sha256,
    verify_release_dir,
)

pc: Any = _pa_compute

_ROW_GROUP_SIZE: int = 250_000


def _pkg_version(name: str) -> str:
    if name == "hitlist":
        from ..version import __version__

        return __version__
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _validate_destination(target: Path, *, check_hashes: bool) -> dict[str, tuple[int, ...]] | None:
    """Allow empty directories or a complete, exclusively Hitlist-owned release (#1742, #1775).

    Supports replacing complete, hash-verified ``hitlist-release-v2`` directories from
    earlier schema versions (``1 <= schema_version <= SCHEMA_VERSION``) so schema
    upgrades can replace an existing release in place while still rejecting symlinks,
    unrelated files, partial directories, tampered hashes, or non-Hitlist formats.
    """
    if target.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {target}")
    if not target.exists():
        return None
    if not target.is_dir():
        raise ValueError(f"Release destination is not a directory: {target}")
    entries = list(target.iterdir())
    if not entries:
        return {}
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError(f"Refusing to replace unrelated directory contents in {target}")
    # Capture exactly the entries being checked. A later directory listing may
    # include unrelated files added during hashing, which we must never delete.
    owned = {p.name: _identity(p.lstat()) for p in entries}
    manifest = target / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Refusing to replace unrelated directory contents in {target}")
    try:
        info = json.loads(manifest.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Refusing to replace unrelated directory contents in {target}") from exc
    files = info.get("files") if isinstance(info, dict) else None
    if (
        not isinstance(info, dict)
        or info.get("format") != FORMAT_NAME
        or not isinstance(files, dict)
    ):
        raise ValueError(f"Refusing to replace unrelated directory contents in {target}")
    sv = info.get("schema_version")
    if not isinstance(sv, int) or isinstance(sv, bool) or sv < 1 or sv > SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version {sv!r}; expected integer in 1..{SCHEMA_VERSION}"
        )
    expected_required = (
        REQUIRED_TABLES
        if sv >= 8
        else (PRIOR_REQUIRED_TABLES_V5_TO_V7 if sv >= 5 else PRIOR_REQUIRED_TABLES_V1_TO_V4)
    )
    if set(files) - set(expected_required) - set(OPTIONAL_TABLES) or set(owned) != {
        "manifest.json",
        *files,
    }:
        raise ValueError(f"Refusing to replace unrelated directory contents in {target}")
    if sv == SCHEMA_VERSION:
        verify_release_dir(target, check_hashes=check_hashes, check_foreign_keys=False)
    else:
        missing_required = [name for name in expected_required if name not in files]
        if missing_required:
            raise ValueError(
                f"Refusing to replace incomplete prior-schema release in {target}: "
                f"missing {missing_required}"
            )
        for table_name, meta in files.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid manifest entry for {table_name} in {target}")
            table_path = target / table_name
            if check_hashes:
                expected_sha = meta.get("sha256")
                if not isinstance(expected_sha, str) or file_sha256(table_path) != expected_sha:
                    raise ValueError(f"{table_name}: SHA-256 mismatch")
                if meta.get("size_bytes") is not None and table_path.stat().st_size != int(
                    meta["size_bytes"]
                ):
                    raise ValueError(f"{table_name}: byte size mismatch")
    return owned


def _install_release(staged: Path, target: Path) -> None:
    """Recheck ownership after moving the old directory, before deleting anything."""
    # Exclusive creation doubles as a writer lock and a recovery location.
    # Never open, truncate, or remove a pre-existing marker.
    backup_root = target.parent / f".{target.name}.writer.lock"
    backup_root.mkdir(mode=0o700)
    old = backup_root / "original"
    try:
        owned = _validate_destination(target, check_hashes=True)
        if owned is None:
            staged.rename(target)
            return
        target.rename(old)
        try:
            if old.is_symlink() or owned != {p.name: _identity(p.lstat()) for p in old.iterdir()}:
                raise ValueError(f"Release destination changed during publication: {target}")
            staged.rename(target)
        except BaseException:
            if not target.exists() and not target.is_symlink():
                old.rename(target)
            raise
        # Never recursively delete arbitrary additions to the previous release.
        for name in owned:
            (old / name).unlink()
        old.rmdir()
    finally:
        # A failed rollback must leave the original available for recovery.
        if not old.exists() and not old.is_symlink():
            backup_root.rmdir()


def _identity(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def write_release(
    output_dir: Path | str,
    tables: Mapping[str, pa.Table | Path],
    *,
    metadata: Mapping[str, Any] | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Stage and install a Hitlist v2 star-schema release directory (#1740).

    Values in ``tables`` may be either in-memory ``pa.Table`` instances or
    pre-written zstd ``Path`` Parquet files matching the canonical schema (for
    low-memory streaming builds).

    Use a new or empty directory, or replace a verified release containing only
    its declared files. Symlinks and unrelated files cause an error even when
    verify=False. Reopen any readers after replacing a release.

    A sibling directory named .<name>.writer.lock guards installation. An
    existing marker raises FileExistsError. After an interrupted write, check
    for an active writer and recover any "original" inside before removing it.

    Any omitted required table is written as an explicit 0-row table matching
    its canonical schema so readers never have to branch on missing files.
    """
    target = Path(output_dir).absolute()
    _validate_destination(target, check_hashes=False)
    reserved = {"format", "schema_version", "built_at", "versions", "files"}.intersection(
        metadata or {}
    )
    if reserved:
        raise ValueError(f"Reserved manifest metadata keys: {sorted(reserved)}")
    target.parent.mkdir(parents=True, exist_ok=True)

    unknown = sorted(set(tables) - set(REQUIRED_TABLES) - set(OPTIONAL_TABLES))
    if unknown:
        raise ValueError(f"Unknown Hitlist v2 table name(s): {unknown}")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".release-{target.name}-", dir=target.parent))
    try:
        files_meta: dict[str, dict[str, Any]] = {}
        write_list = list(REQUIRED_TABLES) + [n for n in OPTIONAL_TABLES if n in tables]
        for table_name in write_list:
            raw_tbl = tables.get(table_name)
            out_path = tmp_dir / table_name
            if isinstance(raw_tbl, Path):
                if raw_tbl.is_symlink() or not raw_tbl.is_file():
                    raise ValueError(
                        f"{table_name}: pre-written table path must be a regular file: {raw_tbl}"
                    )
                shutil.copyfile(raw_tbl, out_path)
                pf = pq.ParquetFile(out_path)
                expected = TABLE_SCHEMAS[table_name]
                actual = pf.schema_arrow
                if actual.names != expected.names or any(
                    actual.field(f.name).type != f.type for f in expected
                ):
                    raise ValueError(
                        f"{table_name}: pre-written Parquet schema does not match canonical schema"
                    )
                n_rows = pf.metadata.num_rows
            else:
                aligned = (
                    empty_table(table_name)
                    if raw_tbl is None
                    else align_table_to_schema(raw_tbl, table_name)
                )
                pq.write_table(
                    aligned,
                    out_path,
                    compression="zstd",
                    use_dictionary=True,
                    row_group_size=_ROW_GROUP_SIZE,
                )
                n_rows = aligned.num_rows
            files_meta[table_name] = {
                "n_rows": n_rows,
                "size_bytes": out_path.stat().st_size,
                "sha256": file_sha256(out_path),
            }

        manifest: dict[str, Any] = {
            "format": FORMAT_NAME,
            "schema_version": SCHEMA_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "versions": {
                "hitlist": _pkg_version("hitlist"),
                "mhcseqs": _pkg_version("mhcseqs"),
                "mhcgnomes": _pkg_version("mhcgnomes"),
                "pyarrow": pa.__version__,
            },
            "files": files_meta,
            **(dict(metadata) if metadata is not None else {}),
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if verify:
            verify_release_dir(tmp_dir, check_hashes=True, check_foreign_keys=True)

        _install_release(tmp_dir, target)
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return manifest


class HitlistRelease:
    """Lightweight, pure-PyArrow reader for a Hitlist v2 release directory (#1740).

    Designed for direct use by Presto and downstream ML pipelines:
    - Loads tiny dimension tables (``mhc``, ``samples``, ``proteins``,
      ``peptide_mappings``, ``expression``) lazily on first access.
    - Performs sub-millisecond embargo/split filtering on ``samples.parquet``
      and vectorized ``pc.is_in`` ``int32`` ``sample_id`` filtering on fact tables.
    - Presents ``mhc_ms_peptides.parquet`` + ``bulk_ms_peptides.parquet`` either
      separately (safe MHC presentation training) or jointly via
      :meth:`all_ms_peptides` (shared MS physics / RT / 1/K0 / detectability).
    """

    def __init__(self, path: Path | str, *, verify_hashes: bool = False):
        self.root = Path(path).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Not a Hitlist v2 release directory (missing manifest.json): {self.root}"
            )
        self._manifest_path = manifest_path
        with manifest_path.open("rb") as source:
            self._generation = _identity(os.fstat(source.fileno()))
            self.manifest: dict[str, Any] = json.load(source)
        if self.manifest.get("format") != FORMAT_NAME:
            raise ValueError(
                f"Expected release format {FORMAT_NAME!r}, got {self.manifest.get('format')!r}"
            )
        if verify_hashes:
            verify_release_dir(self.root, check_hashes=True, check_foreign_keys=False)
        self._dim_cache: dict[str, pa.Table] = {}
        self._check_generation()

    def _check_generation(self) -> None:
        """Reject path replacement before combining new facts with cached dimensions."""
        try:
            if _identity(self._manifest_path.stat()) == self._generation:
                return
        except FileNotFoundError:
            pass
        raise RuntimeError("Hitlist release changed. Reopen the release before reading more data.")

    def _read_current(self, name: str, columns: list[str] | None = None) -> pa.Table:
        self._check_generation()
        if name not in self.manifest["files"]:
            raise ValueError(f"Undeclared release table: {name}")
        table = pq.read_table(self.root / name, columns=columns)
        self._check_generation()
        return table

    @property
    def has_provenance(self) -> bool:
        self._check_generation()
        return "provenance.parquet" in self.manifest["files"]

    def _dim(self, name: str) -> pa.Table:
        self._check_generation()
        cached = self._dim_cache.get(name)
        if cached is None:
            cached = self._read_current(name)
            self._dim_cache[name] = cached
        return cached

    @property
    def mhc(self) -> pa.Table:
        return self._dim("mhc.parquet")

    @property
    def proteins(self) -> pa.Table:
        return self._dim("proteins.parquet")

    @property
    def peptide_mappings(self) -> pa.Table:
        return self._dim("peptide_mappings.parquet")

    @property
    def expression(self) -> pa.Table:
        return self._dim("expression.parquet")

    @property
    def samples(self) -> pa.Table:
        return self._dim("samples.parquet")

    def filter_sample_ids(
        self,
        *,
        splits: Sequence[str] | None = None,
        unseen_study_val: bool | None = None,
        exclude_pmids: Sequence[int] | None = None,
        max_reference_year: int | None = None,
        exclude_benchmark_partitions: Sequence[str] | None = None,
        exclude_study_ids: Sequence[str] | None = None,
        exclude_dataset_ids: Sequence[str] | None = None,
        mhc_classes: Sequence[str] | None = None,
        ms_scopes: Sequence[str] | None = None,
        monoallelic_only: bool | None = None,
        exclude_predicted_restriction: bool = False,
        allele_set_completeness: Sequence[str] | None = None,
        fdr_tiers: Sequence[str] | None = None,
        max_expression_match_tier: int | None = None,
    ) -> pa.Array:
        """Vectorized embargo/split filter over ``samples.parquet`` returning ``int32`` ``sample_id``s."""
        s = self.samples
        n = s.num_rows
        if n == 0:
            return pa.array([], type=pa.int32())
        mask = pa.array(np.ones(n, dtype=bool))
        if splits is not None:
            mask = pc.and_(
                mask,
                pc.is_in(s.column("split"), value_set=pa.array(list(splits), type=pa.string())),
            )
        if unseen_study_val is not None:
            mask = pc.and_(mask, pc.equal(s.column("unseen_study_val"), bool(unseen_study_val)))
        if exclude_pmids is not None and len(exclude_pmids) > 0:
            in_excl = pc.is_in(
                s.column("pmid"),
                value_set=pa.array([int(p) for p in exclude_pmids], type=pa.int64()),
            )
            mask = pc.and_(mask, pc.invert(pc.fill_null(in_excl, False)))
        if max_reference_year is not None:
            yr = s.column("reference_year")
            ok_yr = pc.or_kleene(
                pc.is_null(yr),
                pc.fill_null(
                    pc.less_equal(yr, pa.scalar(int(max_reference_year), type=pa.int32())),
                    False,
                ),
            )
            mask = pc.and_(mask, ok_yr)
        if exclude_benchmark_partitions is not None and len(exclude_benchmark_partitions) > 0:
            in_bp = pc.is_in(
                s.column("benchmark_partition"),
                value_set=pa.array(list(exclude_benchmark_partitions), type=pa.string()),
            )
            mask = pc.and_(mask, pc.invert(in_bp))
        if exclude_study_ids is not None and len(exclude_study_ids) > 0:
            in_st = pc.is_in(
                s.column("study_id"),
                value_set=pa.array(list(exclude_study_ids), type=pa.string()),
            )
            mask = pc.and_(mask, pc.invert(in_st))
        if exclude_dataset_ids is not None and len(exclude_dataset_ids) > 0:
            in_ds = pc.is_in(
                s.column("dataset_id"),
                value_set=pa.array(list(exclude_dataset_ids), type=pa.string()),
            )
            mask = pc.and_(mask, pc.invert(in_ds))
        if mhc_classes is not None:
            mask = pc.and_(
                mask,
                pc.is_in(
                    s.column("mhc_class"), value_set=pa.array(list(mhc_classes), type=pa.string())
                ),
            )
        if ms_scopes is not None:
            mask = pc.and_(
                mask,
                pc.is_in(
                    s.column("ms_scope"), value_set=pa.array(list(ms_scopes), type=pa.string())
                ),
            )
        if monoallelic_only is not None:
            mask = pc.and_(mask, pc.equal(s.column("is_monoallelic"), bool(monoallelic_only)))
        if exclude_predicted_restriction:
            mask = pc.and_(mask, pc.invert(s.column("has_predicted_restriction")))
        if allele_set_completeness is not None:
            mask = pc.and_(
                mask,
                pc.is_in(
                    s.column("mhc_allele_set_completeness"),
                    value_set=pa.array(list(allele_set_completeness), type=pa.string()),
                ),
            )
        if fdr_tiers is not None:
            mask = pc.and_(
                mask,
                pc.is_in(
                    s.column("fdr_tier"),
                    value_set=pa.array(list(fdr_tiers), type=pa.string()),
                ),
            )
        if max_expression_match_tier is not None:
            if (
                isinstance(max_expression_match_tier, bool)
                or not isinstance(max_expression_match_tier, int)
                or not (0 <= max_expression_match_tier <= 6)
            ):
                raise ValueError(
                    "max_expression_match_tier must be an integer between 0 and 6 "
                    f"(got {max_expression_match_tier!r})"
                )
            mask = pc.and_(
                mask,
                pc.less_equal(
                    s.column("expression_match_tier"),
                    pa.scalar(max_expression_match_tier, type=pa.int8()),
                ),
            )
        return s.column("sample_id").filter(mask).combine_chunks()

    def read_table(
        self,
        table_name: str,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        """Read a fact table with vectorized ``int32`` ``sample_id`` & training-set overlap filtering."""
        exclude_flags: list[str] = []
        if exclude_training_set_overlap:
            exclude_flags.extend(str(x) for x in exclude_training_set_overlap)
        if exclude_overlap_flags:
            exclude_flags.extend(str(x) for x in exclude_overlap_flags)
        overlap_col: str | None = None
        schema_names = TABLE_SCHEMAS[table_name].names
        if "training_set_overlap" in schema_names:
            overlap_col = "training_set_overlap"
        elif "external_overlap_flags" in schema_names:
            overlap_col = "external_overlap_flags"

        read_cols: list[str] | None = None
        if columns is not None:
            read_cols = list(columns)
            if sample_ids is not None:
                if table_name == "paired_comparisons.parquet":
                    for col in ("sample_id_a", "sample_id_b"):
                        if col not in read_cols:
                            read_cols.append(col)
                elif "sample_id" not in read_cols:
                    read_cols.append("sample_id")
            if exclude_flags and overlap_col is not None and overlap_col not in read_cols:
                read_cols.append(overlap_col)

        tbl = self._read_current(table_name, columns=read_cols)
        if tbl.num_rows > 0:
            mask: Any = None
            if sample_ids is not None:
                id_arr = (
                    sample_ids
                    if isinstance(sample_ids, pa.Array)
                    else pa.array([int(x) for x in sample_ids], type=pa.int32())
                )
                if table_name == "paired_comparisons.parquet":
                    m_a = pc.is_in(tbl.column("sample_id_a"), value_set=id_arr)
                    m_b = pc.is_in(tbl.column("sample_id_b"), value_set=id_arr)
                    mask = pc.and_(m_a, m_b)
                else:
                    mask = pc.is_in(tbl.column("sample_id"), value_set=id_arr)
            if exclude_flags and overlap_col is not None and overlap_col in tbl.column_names:
                flag_set = set(exclude_flags)
                keep_rows = [
                    not (bool(flags) and bool(flag_set.intersection(flags)))
                    for flags in tbl.column(overlap_col).to_pylist()
                ]
                flag_mask = pa.array(keep_rows, type=pa.bool_())
                mask = flag_mask if mask is None else pc.and_(mask, flag_mask)
            if mask is not None:
                tbl = tbl.filter(mask)

        if columns is not None:
            tbl = tbl.select(list(columns))
        return tbl

    def _read_ms_table(
        self,
        table_name: str,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        req_cols = list(columns) if columns is not None else None
        if req_cols is not None:
            for flag, col_name in (
                (primary_precursors_only, "is_primary_precursor"),
                (detected_only, "detected"),
                (exclude_predicted_restriction, "is_predicted_restriction"),
                (exclude_contaminants, "is_potential_contaminant"),
            ):
                if flag and col_name not in req_cols:
                    req_cols.append(col_name)
        tbl = self.read_table(
            table_name,
            sample_ids=sample_ids,
            columns=req_cols,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )
        if tbl.num_rows > 0:
            mask: Any = None
            if primary_precursors_only:
                m = tbl.column("is_primary_precursor")
                mask = m if mask is None else pc.and_(mask, m)
            if detected_only:
                m = tbl.column("detected")
                mask = m if mask is None else pc.and_(mask, m)
            if exclude_predicted_restriction:
                m = pc.invert(tbl.column("is_predicted_restriction"))
                mask = m if mask is None else pc.and_(mask, m)
            if exclude_contaminants:
                m = pc.invert(tbl.column("is_potential_contaminant"))
                mask = m if mask is None else pc.and_(mask, m)
            if mask is not None:
                tbl = tbl.filter(mask)
        if columns is not None:
            tbl = tbl.select(list(columns))
        return tbl

    def mhc_ms_peptides(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        """Read MHC-eluted MS peptides (presence, quant, replicates, LoD, charge, RT, 1/K0)."""
        return self._read_ms_table(
            "mhc_ms_peptides.parquet",
            sample_ids=sample_ids,
            columns=columns,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_predicted_restriction=exclude_predicted_restriction,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )

    def bulk_ms_peptides(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        """Read non-MHC whole-cell shotgun & synthetic library MS peptides."""
        return self._read_ms_table(
            "bulk_ms_peptides.parquet",
            sample_ids=sample_ids,
            columns=columns,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )

    def all_ms_peptides(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        """Zero-copy concatenation of ``mhc_ms_peptides`` and ``bulk_ms_peptides`` (identical schema)."""
        t_mhc = self.mhc_ms_peptides(
            sample_ids=sample_ids,
            columns=columns,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_predicted_restriction=exclude_predicted_restriction,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )
        t_bulk = self.bulk_ms_peptides(
            sample_ids=sample_ids,
            columns=columns,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )
        if t_mhc.num_rows == 0 and t_bulk.num_rows == 0:
            if columns is None:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in MS_PEPTIDES_SCHEMA],
                    schema=MS_PEPTIDES_SCHEMA,
                )
            return t_mhc
        if t_bulk.num_rows == 0:
            return t_mhc
        if t_mhc.num_rows == 0:
            return t_bulk
        return pa.concat_tables([t_mhc, t_bulk])

    def pmhc_assays(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        return self.read_table(
            "pmhc_assays.parquet",
            sample_ids=sample_ids,
            columns=columns,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )

    def processing_assays(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        return self.read_table(
            "processing_assays.parquet",
            sample_ids=sample_ids,
            columns=columns,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )

    def receptor_assays(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
        exclude_training_set_overlap: Sequence[str] | None = None,
        exclude_overlap_flags: Sequence[str] | None = None,
    ) -> pa.Table:
        return self.read_table(
            "receptor_assays.parquet",
            sample_ids=sample_ids,
            columns=columns,
            exclude_training_set_overlap=exclude_training_set_overlap,
            exclude_overlap_flags=exclude_overlap_flags,
        )

    def paired_comparisons(
        self,
        *,
        sample_ids: pa.Array | Sequence[int] | None = None,
        columns: Sequence[str] | None = None,
    ) -> pa.Table:
        """Read paired within-study A-vs-B condition comparisons (KO/OE, IFNg, DIA-vs-DDA, +/-HLA-DM)."""
        return self.read_table("paired_comparisons.parquet", sample_ids=sample_ids, columns=columns)

    def structural_registers(
        self,
        *,
        split: str | Sequence[str] | None = None,
        mhc_class: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> pa.Table:
        """Read experimental PDB Class I & Class II pMHC binding registers (#1795)."""
        req_cols: list[str] | None = None
        if columns is not None:
            req_cols = list(columns)
            if split is not None and "split" not in req_cols:
                req_cols.append("split")
            if mhc_class is not None and "mhc_class" not in req_cols:
                req_cols.append("mhc_class")
        tbl = self.read_table("structural_registers.parquet", columns=req_cols)
        if tbl.num_rows > 0:
            mask: Any = None
            if split is not None:
                vals = [split] if isinstance(split, str) else list(split)
                m = pc.is_in(tbl.column("split"), value_set=pa.array(vals, type=pa.string()))
                mask = m if mask is None else pc.and_(mask, m)
            if mhc_class is not None:
                vals = [mhc_class] if isinstance(mhc_class, str) else list(mhc_class)
                m = pc.is_in(tbl.column("mhc_class"), value_set=pa.array(vals, type=pa.string()))
                mask = m if mask is None else pc.and_(mask, m)
            if mask is not None:
                tbl = tbl.filter(mask)
        if columns is not None:
            tbl = tbl.select(list(columns))
        return tbl

    def resolve_effective_mhc_ids(self, fact_table: pa.Table) -> pa.Array:
        """Resolve per-row MHC IDs: explicit ``fact.mhc_ids`` when non-null else ``samples.mhc_ids``."""
        if fact_table.num_rows == 0:
            return pa.array([], type=pa.list_(pa.int32()))
        s = self.samples
        s_ids = s.column("sample_id").to_numpy(zero_copy_only=False)
        s_mhc = s.column("mhc_ids").to_pylist()
        by_sample = {int(sid): mhc for sid, mhc in zip(s_ids, s_mhc, strict=True)}

        row_sids = fact_table.column("sample_id").to_numpy(zero_copy_only=False)
        row_mhc = fact_table.column("mhc_ids").to_pylist()
        resolved = [
            by_sample[int(sid)] if rm is None else rm
            for sid, rm in zip(row_sids, row_mhc, strict=True)
        ]
        return pa.array(resolved, type=pa.list_(pa.int32()))


def open_release(path: Path | str, *, verify_hashes: bool = False) -> HitlistRelease:
    """Open a v2 release. If replaced, subsequent reads raise RuntimeError.

    Reopen the directory and repeat the query to use the new generation.
    """
    return HitlistRelease(path, verify_hashes=verify_hashes)
