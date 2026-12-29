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
import math
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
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
from .vocab import (
    translation_efficiency_to_multiplier,
    validate_translation_efficiency_quantity_type,
)

pc: Any = _pa_compute

_ROW_GROUP_SIZE: int = 250_000


def _normalize_str_values(
    values: Iterable[str] | None,
    *,
    param: str,
    dedup_strip: bool = False,
    strip_version: bool = False,
) -> list[str] | None:
    """Materialize a string iterable once, rejecting bare strings/bytes (#1808, #1809)."""
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{param} must be an iterable of strings, not {type(values).__name__}")
    if dedup_strip or strip_version:
        cleaned: set[str] = set()
        for raw in values:
            text = str(raw)
            if strip_version:
                text = text.split(".", 1)[0]
            text = text.strip()
            if text:
                cleaned.add(text)
        return sorted(cleaned)
    return [str(v) for v in values]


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
        self._table_columns_cache: dict[str, tuple[str, ...]] = {}
        self._check_generation()

    def _check_generation(self) -> None:
        """Reject path replacement before combining new facts with cached dimensions."""
        try:
            if _identity(self._manifest_path.stat()) == self._generation:
                return
        except FileNotFoundError:
            pass
        raise RuntimeError("Hitlist release changed. Reopen the release before reading more data.")

    def _table_columns(self, name: str) -> tuple[str, ...]:
        """Return stored Parquet column names for ``name``, generation-guarded (#1808)."""
        self._check_generation()
        if name not in self.manifest["files"]:
            raise ValueError(f"Undeclared release table: {name}")
        cached = self._table_columns_cache.get(name)
        if cached is None:
            cached = tuple(pq.read_schema(self.root / name).names)
            self._check_generation()
            self._table_columns_cache[name] = cached
        return cached

    def _read_current(
        self,
        name: str,
        columns: list[str] | None = None,
        *,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> pa.Table:
        self._check_generation()
        if name not in self.manifest["files"]:
            raise ValueError(f"Undeclared release table: {name}")
        table = pq.read_table(self.root / name, columns=columns, filters=filters)
        self._check_generation()
        return table

    @property
    def has_provenance(self) -> bool:
        self._check_generation()
        return "provenance.parquet" in self.manifest["files"]

    @property
    def has_monomer_chemistry(self) -> bool:
        self._check_generation()
        return "monomer_chemistry.parquet" in self.manifest["files"]

    @property
    def has_peptide_properties(self) -> bool:
        self._check_generation()
        return "peptide_properties.parquet" in self.manifest["files"]

    @property
    def monomer_chemistry(self) -> pa.Table:
        """Compact chemical monomer & UniMod PTM table (optional, #1790)."""
        return self._dim("monomer_chemistry.parquet")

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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
    ) -> pa.Table:
        """Read a fact table with vectorized ``int32`` ``sample_id`` & training-set overlap filtering."""
        requested_cols = _normalize_str_values(columns, param="columns")
        exclude_flags: list[str] = []
        excl_tso = _normalize_str_values(
            exclude_training_set_overlap, param="exclude_training_set_overlap"
        )
        if excl_tso:
            exclude_flags.extend(excl_tso)
        excl_of = _normalize_str_values(exclude_overlap_flags, param="exclude_overlap_flags")
        if excl_of:
            exclude_flags.extend(excl_of)
        overlap_col: str | None = None
        if exclude_flags:
            stored_cols = self._table_columns(table_name)
            if "training_set_overlap" in stored_cols:
                overlap_col = "training_set_overlap"
            elif "external_overlap_flags" in stored_cols:
                overlap_col = "external_overlap_flags"
            else:
                raise ValueError(
                    f"Cannot apply overlap exclusion on {table_name!r} "
                    f"(schema_version={self.manifest.get('schema_version')!r}): "
                    "stored table has neither 'training_set_overlap' nor "
                    "'external_overlap_flags'"
                )

        read_cols: list[str] | None = None
        if requested_cols is not None:
            read_cols = list(requested_cols)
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
            if exclude_flags:
                if overlap_col is None or overlap_col not in tbl.column_names:
                    raise ValueError(
                        f"Overlap exclusion column {overlap_col!r} missing from {table_name!r}"
                    )
                flag_set = set(exclude_flags)
                keep_rows = [
                    not (bool(flags) and bool(flag_set.intersection(flags)))
                    for flags in tbl.column(overlap_col).to_pylist()
                ]
                flag_mask = pa.array(keep_rows, type=pa.bool_())
                mask = flag_mask if mask is None else pc.and_(mask, flag_mask)
            if mask is not None:
                tbl = tbl.filter(mask)

        if requested_cols is not None:
            tbl = tbl.select(requested_cols)
        return tbl

    def _read_ms_table(
        self,
        table_name: str,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
    ) -> pa.Table:
        requested_cols = _normalize_str_values(columns, param="columns")
        req_cols = list(requested_cols) if requested_cols is not None else None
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
        if requested_cols is not None:
            tbl = tbl.select(requested_cols)
        return tbl

    def mhc_ms_peptides(
        self,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        primary_precursors_only: bool = False,
        detected_only: bool = False,
        exclude_predicted_restriction: bool = False,
        exclude_contaminants: bool = False,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
    ) -> pa.Table:
        """Zero-copy concatenation of ``mhc_ms_peptides`` and ``bulk_ms_peptides`` (identical schema)."""
        id_arr = (
            sample_ids
            if sample_ids is None or isinstance(sample_ids, pa.Array)
            else pa.array([int(x) for x in sample_ids], type=pa.int32())
        )
        requested_cols = _normalize_str_values(columns, param="columns")
        excl_tso = _normalize_str_values(
            exclude_training_set_overlap, param="exclude_training_set_overlap"
        )
        excl_of = _normalize_str_values(exclude_overlap_flags, param="exclude_overlap_flags")
        t_mhc = self.mhc_ms_peptides(
            sample_ids=id_arr,
            columns=requested_cols,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_predicted_restriction=exclude_predicted_restriction,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=excl_tso,
            exclude_overlap_flags=excl_of,
        )
        t_bulk = self.bulk_ms_peptides(
            sample_ids=id_arr,
            columns=requested_cols,
            primary_precursors_only=primary_precursors_only,
            detected_only=detected_only,
            exclude_contaminants=exclude_contaminants,
            exclude_training_set_overlap=excl_tso,
            exclude_overlap_flags=excl_of,
        )
        if t_mhc.num_rows == 0 and t_bulk.num_rows == 0:
            return t_mhc
        if t_bulk.num_rows == 0:
            return t_mhc
        if t_mhc.num_rows == 0:
            return t_bulk
        return pa.concat_tables([t_mhc, t_bulk])

    def pmhc_assays(
        self,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
        exclude_training_set_overlap: Iterable[str] | None = None,
        exclude_overlap_flags: Iterable[str] | None = None,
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
        sample_ids: pa.Array | Iterable[int] | None = None,
        columns: Iterable[str] | None = None,
    ) -> pa.Table:
        """Read paired within-study A-vs-B condition comparisons (KO/OE, IFNg, DIA-vs-DDA, +/-HLA-DM)."""
        return self.read_table("paired_comparisons.parquet", sample_ids=sample_ids, columns=columns)

    def structural_registers(
        self,
        *,
        split: str | Iterable[str] | None = None,
        mhc_class: str | Iterable[str] | None = None,
        columns: Iterable[str] | None = None,
    ) -> pa.Table:
        """Read experimental PDB Class I & Class II pMHC binding registers (#1795)."""
        requested_cols = _normalize_str_values(columns, param="columns")
        req_cols: list[str] | None = None
        if requested_cols is not None:
            req_cols = list(requested_cols)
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
        if requested_cols is not None:
            tbl = tbl.select(requested_cols)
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

    # ── Standardized #1802 expression, synthesis-rate & proteomics joins ─────

    def _sample_expression_links(
        self,
        sample_ids: pa.Array | Iterable[int] | None,
    ) -> list[tuple[int, str, int, str, str]]:
        """Return ``(sample_id, expression_profile_id, match_tier, backend, bulk_protein_profile_id)``."""
        s = self.samples
        if s.num_rows == 0:
            return []
        if sample_ids is not None:
            id_arr = (
                sample_ids
                if isinstance(sample_ids, pa.Array)
                else pa.array([int(x) for x in sample_ids], type=pa.int32())
            )
            if len(id_arr) == 0:
                return []
            s = s.filter(pc.is_in(s.column("sample_id"), value_set=id_arr))
            if s.num_rows == 0:
                return []
        names = set(s.column_names)
        sids = s.column("sample_id").to_pylist()
        profs = s.column("expression_profile_id").to_pylist()
        tiers = (
            s.column("expression_match_tier").to_pylist()
            if "expression_match_tier" in names
            else [6] * s.num_rows
        )
        backends = (
            s.column("expression_backend").to_pylist()
            if "expression_backend" in names
            else ["none"] * s.num_rows
        )
        bp_profs = (
            s.column("bulk_protein_profile_id").to_pylist()
            if "bulk_protein_profile_id" in names
            else [""] * s.num_rows
        )
        out: list[tuple[int, str, int, str, str]] = []
        for sid, prof, tier, bk, bp in zip(sids, profs, tiers, backends, bp_profs, strict=True):
            prof_s = str(prof or "")
            bk_s = str(bk or "none")
            bp_s = str(bp or "")
            if not bp_s and bk_s == "bulk_protein" and prof_s:
                bp_s = prof_s
            out.append((int(sid), prof_s, int(tier), bk_s, bp_s))
        return out

    def sample_gene_tpm(
        self,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        gene_ids: Iterable[str] | None = None,
        gene_names: Iterable[str] | None = None,
        source_ids: Iterable[str] | None = None,
    ) -> pa.Table:
        """Join samples to gene-level mRNA TPM (``gene_tpm`` / ``log2_gene_tpm``, #1802)."""
        schema = pa.schema(
            [
                pa.field("sample_id", pa.int32(), nullable=False),
                pa.field("expression_profile_id", pa.string(), nullable=False),
                pa.field("expression_match_tier", pa.int8(), nullable=False),
                pa.field("expression_backend", pa.string(), nullable=False),
                pa.field("source_id", pa.string(), nullable=False),
                pa.field("quantity_type", pa.string(), nullable=False),
                pa.field("gene_id", pa.string(), nullable=False),
                pa.field("gene_name", pa.string(), nullable=False),
                pa.field("gene_tpm", pa.float32(), nullable=True),
                pa.field("log2_gene_tpm", pa.float32(), nullable=True),
            ]
        )
        gids = _normalize_str_values(gene_ids, param="gene_ids", strip_version=True)
        gnames = _normalize_str_values(gene_names, param="gene_names", dedup_strip=True)
        sids = _normalize_str_values(source_ids, param="source_ids", dedup_strip=True)
        links = [
            rec
            for rec in self._sample_expression_links(sample_ids)
            if rec[1] and rec[3] not in {"none", "bulk_protein"}
        ]
        if not links:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        profiles = sorted({rec[1] for rec in links})
        filters: list[tuple[str, str, Any]] = [
            ("modality", "==", "rna_gene"),
            ("expression_profile_id", "in", profiles),
            ("quantity_type", "in", ["tpm", "ptpm"]),
        ]
        if gids is not None:
            if not gids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_id", "in", gids))
        if gnames is not None:
            if not gnames:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_name", "in", gnames))
        if sids is not None:
            if not sids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("source_id", "in", sids))

        expr = self._read_current(
            "expression.parquet",
            columns=[
                "expression_profile_id",
                "source_id",
                "quantity_type",
                "gene_id",
                "gene_name",
                "tpm",
                "log2_tpm",
            ],
            filters=filters,
        )
        if expr.num_rows == 0:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        by_prof: dict[str, list[tuple[str, str, str, str, float | None, float | None]]] = {}
        for p, src, qt, gid, gname, tpm_v, l2_v in zip(
            expr.column("expression_profile_id").to_pylist(),
            expr.column("source_id").to_pylist(),
            expr.column("quantity_type").to_pylist(),
            expr.column("gene_id").to_pylist(),
            expr.column("gene_name").to_pylist(),
            expr.column("tpm").to_pylist(),
            expr.column("log2_tpm").to_pylist(),
            strict=True,
        ):
            by_prof.setdefault(str(p), []).append(
                (str(src), str(qt), str(gid), str(gname), tpm_v, l2_v)
            )

        out_sid: list[int] = []
        out_prof: list[str] = []
        out_tier: list[int] = []
        out_bk: list[str] = []
        out_src: list[str] = []
        out_qt: list[str] = []
        out_gid: list[str] = []
        out_gn: list[str] = []
        out_tpm: list[float | None] = []
        out_l2: list[float | None] = []
        for sid, prof, tier, bk, _bp in links:
            for src, qt, gid, gname, tpm_v, l2_v in by_prof.get(prof, ()):
                out_sid.append(sid)
                out_prof.append(prof)
                out_tier.append(tier)
                out_bk.append(bk)
                out_src.append(src)
                out_qt.append(qt)
                out_gid.append(gid)
                out_gn.append(gname)
                out_tpm.append(tpm_v)
                out_l2.append(l2_v)

        return pa.Table.from_arrays(
            [
                pa.array(out_sid, type=pa.int32()),
                pa.array(out_prof, type=pa.string()),
                pa.array(out_tier, type=pa.int8()),
                pa.array(out_bk, type=pa.string()),
                pa.array(out_src, type=pa.string()),
                pa.array(out_qt, type=pa.string()),
                pa.array(out_gid, type=pa.string()),
                pa.array(out_gn, type=pa.string()),
                pa.array(out_tpm, type=pa.float32()),
                pa.array(out_l2, type=pa.float32()),
            ],
            schema=schema,
        )

    def sample_transcript_tpm(
        self,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        transcript_ids: Iterable[str] | None = None,
        gene_ids: Iterable[str] | None = None,
        gene_names: Iterable[str] | None = None,
        source_ids: Iterable[str] | None = None,
    ) -> pa.Table:
        """Join samples to isoform-level mRNA TPM (``transcript_tpm`` / ``log2_transcript_tpm``, #1802)."""
        schema = pa.schema(
            [
                pa.field("sample_id", pa.int32(), nullable=False),
                pa.field("expression_profile_id", pa.string(), nullable=False),
                pa.field("expression_match_tier", pa.int8(), nullable=False),
                pa.field("expression_backend", pa.string(), nullable=False),
                pa.field("source_id", pa.string(), nullable=False),
                pa.field("quantity_type", pa.string(), nullable=False),
                pa.field("gene_id", pa.string(), nullable=False),
                pa.field("gene_name", pa.string(), nullable=False),
                pa.field("transcript_id", pa.string(), nullable=False),
                pa.field("transcript_tpm", pa.float32(), nullable=True),
                pa.field("log2_transcript_tpm", pa.float32(), nullable=True),
            ]
        )
        tids = _normalize_str_values(transcript_ids, param="transcript_ids", strip_version=True)
        gids = _normalize_str_values(gene_ids, param="gene_ids", strip_version=True)
        gnames = _normalize_str_values(gene_names, param="gene_names", dedup_strip=True)
        sids = _normalize_str_values(source_ids, param="source_ids", dedup_strip=True)
        links = [
            rec
            for rec in self._sample_expression_links(sample_ids)
            if rec[1] and rec[3] not in {"none", "bulk_protein"}
        ]
        if not links:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        profiles = sorted({rec[1] for rec in links})
        filters: list[tuple[str, str, Any]] = [
            ("modality", "==", "rna_transcript"),
            ("expression_profile_id", "in", profiles),
            ("quantity_type", "in", ["tpm", "ptpm"]),
        ]
        if tids is not None:
            if not tids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("transcript_id", "in", tids))
        if gids is not None:
            if not gids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_id", "in", gids))
        if gnames is not None:
            if not gnames:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_name", "in", gnames))
        if sids is not None:
            if not sids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("source_id", "in", sids))

        expr = self._read_current(
            "expression.parquet",
            columns=[
                "expression_profile_id",
                "source_id",
                "quantity_type",
                "gene_id",
                "gene_name",
                "transcript_id",
                "tpm",
                "log2_tpm",
            ],
            filters=filters,
        )
        if expr.num_rows == 0:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        by_prof: dict[str, list[tuple[str, str, str, str, str, float | None, float | None]]] = {}
        for p, src, qt, gid, gname, tid, tpm_v, l2_v in zip(
            expr.column("expression_profile_id").to_pylist(),
            expr.column("source_id").to_pylist(),
            expr.column("quantity_type").to_pylist(),
            expr.column("gene_id").to_pylist(),
            expr.column("gene_name").to_pylist(),
            expr.column("transcript_id").to_pylist(),
            expr.column("tpm").to_pylist(),
            expr.column("log2_tpm").to_pylist(),
            strict=True,
        ):
            by_prof.setdefault(str(p), []).append(
                (str(src), str(qt), str(gid), str(gname), str(tid), tpm_v, l2_v)
            )

        out_sid: list[int] = []
        out_prof: list[str] = []
        out_tier: list[int] = []
        out_bk: list[str] = []
        out_src: list[str] = []
        out_qt: list[str] = []
        out_gid: list[str] = []
        out_gn: list[str] = []
        out_tid: list[str] = []
        out_tpm: list[float | None] = []
        out_l2: list[float | None] = []
        for sid, prof, tier, bk, _bp in links:
            for src, qt, gid, gname, tid, tpm_v, l2_v in by_prof.get(prof, ()):
                out_sid.append(sid)
                out_prof.append(prof)
                out_tier.append(tier)
                out_bk.append(bk)
                out_src.append(src)
                out_qt.append(qt)
                out_gid.append(gid)
                out_gn.append(gname)
                out_tid.append(tid)
                out_tpm.append(tpm_v)
                out_l2.append(l2_v)

        return pa.Table.from_arrays(
            [
                pa.array(out_sid, type=pa.int32()),
                pa.array(out_prof, type=pa.string()),
                pa.array(out_tier, type=pa.int8()),
                pa.array(out_bk, type=pa.string()),
                pa.array(out_src, type=pa.string()),
                pa.array(out_qt, type=pa.string()),
                pa.array(out_gid, type=pa.string()),
                pa.array(out_gn, type=pa.string()),
                pa.array(out_tid, type=pa.string()),
                pa.array(out_tpm, type=pa.float32()),
                pa.array(out_l2, type=pa.float32()),
            ],
            schema=schema,
        )

    def sample_protein_abundance(
        self,
        *,
        sample_ids: pa.Array | Iterable[int] | None = None,
        gene_ids: Iterable[str] | None = None,
        gene_names: Iterable[str] | None = None,
        protein_accessions: Iterable[str] | None = None,
        source_ids: Iterable[str] | None = None,
    ) -> pa.Table:
        """Join samples strictly to steady-state MS proteomics (``modality == 'bulk_protein'``, #1802).

        Reserves ``protein_abundance``, ``protein_log2_intensity``, and ``protein_ppm``
        exclusively for measured steady-state whole-cell MS proteomics (never RNA TPM or
        turnover-free ``protein_synthesis_rate``), preserving ``NULL`` / ``NaN`` missingness.
        """
        schema = pa.schema(
            [
                pa.field("sample_id", pa.int32(), nullable=False),
                pa.field("bulk_protein_profile_id", pa.string(), nullable=False),
                pa.field("source_id", pa.string(), nullable=False),
                pa.field("quantity_type", pa.string(), nullable=False),
                pa.field("gene_id", pa.string(), nullable=False),
                pa.field("gene_name", pa.string(), nullable=False),
                pa.field("protein_accession", pa.string(), nullable=False),
                pa.field("protein_abundance", pa.float32(), nullable=True),
                pa.field("protein_log2_intensity", pa.float32(), nullable=True),
                pa.field("protein_ppm", pa.float32(), nullable=True),
            ]
        )
        gids = _normalize_str_values(gene_ids, param="gene_ids", strip_version=True)
        gnames = _normalize_str_values(gene_names, param="gene_names", dedup_strip=True)
        accs = _normalize_str_values(
            protein_accessions, param="protein_accessions", dedup_strip=True
        )
        sids = _normalize_str_values(source_ids, param="source_ids", dedup_strip=True)
        links = [rec for rec in self._sample_expression_links(sample_ids) if rec[4]]
        if not links:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        profiles = sorted({rec[4] for rec in links})
        filters: list[tuple[str, str, Any]] = [
            ("modality", "==", "bulk_protein"),
            ("expression_profile_id", "in", profiles),
        ]
        if gids is not None:
            if not gids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_id", "in", gids))
        if gnames is not None:
            if not gnames:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("gene_name", "in", gnames))
        if accs is not None:
            if not accs:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("protein_accession", "in", accs))
        if sids is not None:
            if not sids:
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            filters.append(("source_id", "in", sids))

        expr = self._read_current(
            "expression.parquet",
            columns=[
                "expression_profile_id",
                "source_id",
                "quantity_type",
                "gene_id",
                "gene_name",
                "protein_accession",
                "value",
                "protein_log2_intensity",
                "protein_ppm",
            ],
            filters=filters,
        )
        if expr.num_rows == 0:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        by_prof: dict[
            str,
            list[tuple[str, str, str, str, str, float | None, float | None, float | None]],
        ] = {}
        for p, src, qt, gid, gname, acc, val, l2_v, ppm_v in zip(
            expr.column("expression_profile_id").to_pylist(),
            expr.column("source_id").to_pylist(),
            expr.column("quantity_type").to_pylist(),
            expr.column("gene_id").to_pylist(),
            expr.column("gene_name").to_pylist(),
            expr.column("protein_accession").to_pylist(),
            expr.column("value").to_pylist(),
            expr.column("protein_log2_intensity").to_pylist(),
            expr.column("protein_ppm").to_pylist(),
            strict=True,
        ):
            qt_s = str(qt)
            lin_abund = val if qt_s == "protein_abundance" else None
            by_prof.setdefault(str(p), []).append(
                (str(src), qt_s, str(gid), str(gname), str(acc), lin_abund, l2_v, ppm_v)
            )

        out_sid: list[int] = []
        out_bp: list[str] = []
        out_src: list[str] = []
        out_qt: list[str] = []
        out_gid: list[str] = []
        out_gn: list[str] = []
        out_acc: list[str] = []
        out_pa: list[float | None] = []
        out_l2: list[float | None] = []
        out_ppm: list[float | None] = []
        for sid, _prof, _tier, _bk, bp in links:
            for src, qt, gid, gname, acc, lin_abund, l2_v, ppm_v in by_prof.get(bp, ()):
                out_sid.append(sid)
                out_bp.append(bp)
                out_src.append(src)
                out_qt.append(qt)
                out_gid.append(gid)
                out_gn.append(gname)
                out_acc.append(acc)
                out_pa.append(lin_abund)
                out_l2.append(l2_v)
                out_ppm.append(ppm_v)

        return pa.Table.from_arrays(
            [
                pa.array(out_sid, type=pa.int32()),
                pa.array(out_bp, type=pa.string()),
                pa.array(out_src, type=pa.string()),
                pa.array(out_qt, type=pa.string()),
                pa.array(out_gid, type=pa.string()),
                pa.array(out_gn, type=pa.string()),
                pa.array(out_acc, type=pa.string()),
                pa.array(out_pa, type=pa.float32()),
                pa.array(out_l2, type=pa.float32()),
                pa.array(out_ppm, type=pa.float32()),
            ],
            schema=schema,
        )

    def peptide_expression_features(
        self,
        *,
        sample_ids: pa.Array | Sequence[int],
        peptides: Sequence[str],
        translation_efficiency: Mapping[str, float] | None = None,
        translation_efficiency_quantity_type: str | None = None,
        alpha: float = 1.0,
        require_complete_te: bool = True,
        bulk_protein_source_id: str | None = None,
    ) -> pa.Table:
        """Compute standardized ``#1802`` per-observation RNA, synthesis-rate & proteomics features.

        Strictly separates:

        1. **mRNA abundance** (``peptide_tpm``, ``gene_tpm``): sums ``transcript_tpm``
           across deduplicated encoding ``proteins.transcript_ids`` when ``rna_transcript``
           is available for the sample's profile (``peptide_tpm_resolution='transcript_isoform_sum'``),
           falling back to summing unique encoding genes' ``gene_tpm`` (``'gene_sum'``).
        2. **Turnover-free nascent protein synthesis rate** (``protein_synthesis_rate`` vs
           ``relative_protein_synthesis_rate``): computed from per-transcript ``transcript_tpm``
           multiplied by explicitly scale-prefixed translation efficiency (either supplied via
           ``translation_efficiency`` + ``translation_efficiency_quantity_type`` or stored in
           ``expression.parquet`` under ``modality='translation_efficiency'``). Calibrated
           log/linear scales populate ``protein_synthesis_rate``; uncalibrated residual/MRL
           scales populate ``relative_protein_synthesis_rate``. Missing ``NaN`` entries are
           never coerced to ``0.0``.
        3. **Steady-state MS proteomics** (``protein_abundance``, ``protein_log2_intensity``,
           ``protein_ppm``): joined exclusively from ``modality='bulk_protein'`` via
           ``samples.bulk_protein_profile_id`` and never populated from RNA or synthesis rate.
        """
        schema = pa.schema(
            [
                pa.field("sample_id", pa.int32(), nullable=False),
                pa.field("peptide", pa.string(), nullable=False),
                pa.field("expression_profile_id", pa.string(), nullable=False),
                pa.field("expression_match_tier", pa.int8(), nullable=False),
                pa.field("expression_backend", pa.string(), nullable=False),
                pa.field("peptide_tpm", pa.float64(), nullable=True),
                pa.field("gene_tpm", pa.float64(), nullable=True),
                pa.field("peptide_tpm_resolution", pa.string(), nullable=False),
                pa.field("n_encoding_transcripts", pa.int32(), nullable=False),
                pa.field("n_tpm_transcripts", pa.int32(), nullable=False),
                pa.field("n_te_scored_transcripts", pa.int32(), nullable=False),
                pa.field("translation_efficiency_quantity_type", pa.string(), nullable=False),
                pa.field("protein_synthesis_rate", pa.float64(), nullable=True),
                pa.field("relative_protein_synthesis_rate", pa.float64(), nullable=True),
                pa.field("bulk_protein_profile_id", pa.string(), nullable=False),
                pa.field("protein_abundance_source_id", pa.string(), nullable=False),
                pa.field("protein_abundance", pa.float64(), nullable=True),
                pa.field("protein_log2_intensity", pa.float64(), nullable=True),
                pa.field("protein_ppm", pa.float64(), nullable=True),
            ]
        )
        sid_list = (
            [int(x) for x in sample_ids.to_pylist()]
            if isinstance(sample_ids, pa.Array)
            else [int(x) for x in sample_ids]
        )
        pep_list = [str(p) for p in peptides]
        if len(sid_list) != len(pep_list):
            raise ValueError(
                f"sample_ids ({len(sid_list)}) and peptides ({len(pep_list)}) must have identical length"
            )
        if not sid_list:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

        # Validate explicit translation_efficiency inputs up front (rejects abbreviated 'te').
        explicit_te_mult: dict[str, float] | None = None
        explicit_te_qtype: str | None = None
        explicit_te_syn_col: str | None = None
        if translation_efficiency is not None:
            if translation_efficiency_quantity_type is None:
                raise ValueError(
                    "translation_efficiency_quantity_type is required when passing "
                    "translation_efficiency (#1802)"
                )
            explicit_te_qtype = validate_translation_efficiency_quantity_type(
                translation_efficiency_quantity_type
            )
            keys_raw: list[str] = []
            vals_raw: list[float] = []
            for k, v in translation_efficiency.items():
                k_clean = str(k).split(".", 1)[0].strip()
                if not k_clean:
                    continue
                keys_raw.append(k_clean)
                vals_raw.append(float("nan") if v is None else float(v))
            mult_arr, _mcol, explicit_te_syn_col = translation_efficiency_to_multiplier(
                vals_raw, explicit_te_qtype, alpha=alpha
            )
            explicit_te_mult = {
                k: float(m) for k, m in zip(keys_raw, mult_arr.tolist(), strict=True)
            }
        elif translation_efficiency_quantity_type is not None:
            explicit_te_qtype = validate_translation_efficiency_quantity_type(
                translation_efficiency_quantity_type
            )

        uniq_sids = sorted(set(sid_list))
        uniq_peps = sorted(set(pep_list))

        sample_meta: dict[int, tuple[str, int, str, str]] = {
            sid: (prof, tier, bk, bp)
            for sid, prof, tier, bk, bp in self._sample_expression_links(uniq_sids)
        }

        # Map each unique peptide -> deduplicated (transcript_ids, gene_ids, gene_names, accessions).
        pm_tbl = self._read_current(
            "peptide_mappings.parquet",
            columns=["peptide", "protein_id"],
            filters=[("peptide", "in", uniq_peps)],
        )
        pep_to_pids: dict[str, set[int]] = {}
        needed_pids: set[int] = set()
        if pm_tbl.num_rows > 0:
            for pep, pid in zip(
                pm_tbl.column("peptide").to_pylist(),
                pm_tbl.column("protein_id").to_pylist(),
                strict=True,
            ):
                pid_i = int(pid)
                pep_to_pids.setdefault(str(pep), set()).add(pid_i)
                needed_pids.add(pid_i)

        pid_info: dict[int, tuple[str, str, str, tuple[str, ...]]] = {}
        if needed_pids:
            prot_schema_names = set(self._table_columns("proteins.parquet"))
            prot_cols = [
                "protein_id",
                "canonical_accession",
                "gene_id",
                "gene_name",
                "transcript_id",
            ]
            if "transcript_ids" in prot_schema_names:
                prot_cols.append("transcript_ids")
            prot_tbl = self._read_current(
                "proteins.parquet",
                columns=prot_cols,
                filters=[("protein_id", "in", sorted(needed_pids))],
            )
            tids_list_col = (
                prot_tbl.column("transcript_ids").to_pylist()
                if "transcript_ids" in prot_tbl.column_names
                else [None] * prot_tbl.num_rows
            )
            for pid, acc, gid, gname, tid, tids_all in zip(
                prot_tbl.column("protein_id").to_pylist(),
                prot_tbl.column("canonical_accession").to_pylist(),
                prot_tbl.column("gene_id").to_pylist(),
                prot_tbl.column("gene_name").to_pylist(),
                prot_tbl.column("transcript_id").to_pylist(),
                tids_list_col,
                strict=True,
            ):
                all_tids: list[str] = []
                if tids_all:
                    for raw_t in tids_all:
                        t_clean = str(raw_t or "").split(".", 1)[0].strip()
                        if t_clean:
                            all_tids.append(t_clean)
                t_scalar = str(tid or "").split(".", 1)[0].strip()
                if t_scalar and t_scalar not in all_tids:
                    all_tids.append(t_scalar)
                pid_info[int(pid)] = (
                    str(acc or "").strip(),
                    str(gid or "").split(".", 1)[0].strip(),
                    str(gname or "").strip(),
                    tuple(dict.fromkeys(all_tids)),
                )

        pep_entities: dict[
            str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]
        ] = {}
        all_needed_tids: set[str] = set()
        all_needed_gids: set[str] = set()
        all_needed_gnames: set[str] = set()
        all_needed_accs: set[str] = set()
        for pep in uniq_peps:
            tids_set: set[str] = set()
            gids_set: set[str] = set()
            gnames_set: set[str] = set()
            accs_set: set[str] = set()
            for pid in pep_to_pids.get(pep, ()):
                info = pid_info.get(pid)
                if info is None:
                    continue
                acc, gid, gn, tids = info
                if acc:
                    accs_set.add(acc)
                if gid:
                    gids_set.add(gid)
                if gn:
                    gnames_set.add(gn)
                tids_set.update(tids)
            pep_entities[pep] = (
                tuple(sorted(tids_set)),
                tuple(sorted(gids_set)),
                tuple(sorted(gnames_set)),
                tuple(sorted(accs_set)),
            )
            all_needed_tids.update(tids_set)
            all_needed_gids.update(gids_set)
            all_needed_gnames.update(gnames_set)
            all_needed_accs.update(accs_set)

        rna_profiles = sorted(
            {
                prof
                for prof, _tier, bk, _bp in sample_meta.values()
                if prof and bk not in {"none", "bulk_protein"}
            }
        )
        bp_profiles = sorted({bp for _prof, _tier, _bk, bp in sample_meta.values() if bp})

        # Load only matched rna_transcript rows for needed (profile, transcript_id).
        tx_tpm_by_prof: dict[str, dict[str, float]] = {}
        if rna_profiles and all_needed_tids:
            tx_tbl = self._read_current(
                "expression.parquet",
                columns=["expression_profile_id", "transcript_id", "tpm"],
                filters=[
                    ("modality", "==", "rna_transcript"),
                    ("expression_profile_id", "in", rna_profiles),
                    ("quantity_type", "in", ["tpm", "ptpm"]),
                    ("transcript_id", "in", sorted(all_needed_tids)),
                ],
            )
            for p, tid, tpm_v in zip(
                tx_tbl.column("expression_profile_id").to_pylist(),
                tx_tbl.column("transcript_id").to_pylist(),
                tx_tbl.column("tpm").to_pylist(),
                strict=True,
            ):
                if tpm_v is not None and math.isfinite(float(tpm_v)):
                    t_map = tx_tpm_by_prof.setdefault(str(p), {})
                    tid_s = str(tid).split(".", 1)[0].strip()
                    prev = t_map.get(tid_s)
                    val_f = float(tpm_v)
                    if prev is None or val_f > prev:
                        t_map[tid_s] = val_f

        # Load only matched rna_gene rows for needed (profile, gene_id).
        gene_tpm_by_prof: dict[str, dict[str, float]] = {}
        if rna_profiles and all_needed_gids:
            g_tbl = self._read_current(
                "expression.parquet",
                columns=["expression_profile_id", "gene_id", "tpm"],
                filters=[
                    ("modality", "==", "rna_gene"),
                    ("expression_profile_id", "in", rna_profiles),
                    ("quantity_type", "in", ["tpm", "ptpm"]),
                    ("gene_id", "in", sorted(all_needed_gids)),
                ],
            )
            for p, gid, tpm_v in zip(
                g_tbl.column("expression_profile_id").to_pylist(),
                g_tbl.column("gene_id").to_pylist(),
                g_tbl.column("tpm").to_pylist(),
                strict=True,
            ):
                if tpm_v is not None and math.isfinite(float(tpm_v)):
                    g_map = gene_tpm_by_prof.setdefault(str(p), {})
                    gid_s = str(gid).split(".", 1)[0].strip()
                    prev = g_map.get(gid_s)
                    val_f = float(tpm_v)
                    if prev is None or val_f > prev:
                        g_map[gid_s] = val_f

        # Optional in-table translation_efficiency rows when no explicit dict was passed.
        table_te_by_prof: dict[str, tuple[str, str, dict[str, float]]] = {}
        if explicit_te_mult is None and rna_profiles and all_needed_tids:
            te_filters: list[tuple[str, str, Any]] = [
                ("modality", "==", "translation_efficiency"),
                ("expression_profile_id", "in", rna_profiles),
                ("transcript_id", "in", sorted(all_needed_tids)),
            ]
            if explicit_te_qtype is not None:
                te_filters.append(("quantity_type", "==", explicit_te_qtype))
            te_tbl = self._read_current(
                "expression.parquet",
                columns=["expression_profile_id", "quantity_type", "transcript_id", "value"],
                filters=te_filters,
            )
            if te_tbl.num_rows > 0:
                raw_by_prof: dict[str, dict[str, list[tuple[str, float]]]] = {}
                for p, qt, tid, val in zip(
                    te_tbl.column("expression_profile_id").to_pylist(),
                    te_tbl.column("quantity_type").to_pylist(),
                    te_tbl.column("transcript_id").to_pylist(),
                    te_tbl.column("value").to_pylist(),
                    strict=True,
                ):
                    raw_by_prof.setdefault(str(p), {}).setdefault(str(qt), []).append(
                        (
                            str(tid).split(".", 1)[0].strip(),
                            float("nan") if val is None else float(val),
                        )
                    )
                for p, qt_groups in raw_by_prof.items():
                    if len(qt_groups) > 1:
                        raise ValueError(
                            f"expression.parquet profile {p!r} has multiple translation_efficiency "
                            f"quantity_types {sorted(qt_groups)}; pass "
                            "translation_efficiency_quantity_type to disambiguate"
                        )
                    qt_name, pairs = next(iter(qt_groups.items()))
                    t_keys = [k for k, _ in pairs]
                    t_vals = [v for _, v in pairs]
                    mult_arr, _mcol, syn_col = translation_efficiency_to_multiplier(
                        t_vals, qt_name, alpha=alpha
                    )
                    table_te_by_prof[p] = (
                        qt_name,
                        syn_col,
                        {k: float(m) for k, m in zip(t_keys, mult_arr.tolist(), strict=True)},
                    )

        # Load steady-state bulk_protein rows strictly from modality == "bulk_protein".
        # Per profile, pick one consistent source_id so incomparable scales never mix.
        bp_by_prof: dict[
            str,
            tuple[
                str,
                dict[str, tuple[float | None, float | None, float | None]],
                dict[str, tuple[float | None, float | None, float | None]],
                dict[str, tuple[float | None, float | None, float | None]],
            ],
        ] = {}
        if bp_profiles and (all_needed_accs or all_needed_gids or all_needed_gnames):
            bp_filters: list[tuple[str, str, Any]] = [
                ("modality", "==", "bulk_protein"),
                ("expression_profile_id", "in", bp_profiles),
            ]
            if bulk_protein_source_id is not None:
                bp_filters.append(("source_id", "==", str(bulk_protein_source_id)))
            bp_tbl = self._read_current(
                "expression.parquet",
                columns=[
                    "expression_profile_id",
                    "source_id",
                    "quantity_type",
                    "gene_id",
                    "gene_name",
                    "protein_accession",
                    "value",
                    "protein_log2_intensity",
                    "protein_ppm",
                ],
                filters=bp_filters,
            )
            if bp_tbl.num_rows > 0:
                per_prof_src: dict[
                    str,
                    dict[
                        str,
                        tuple[
                            dict[str, tuple[float | None, float | None, float | None]],
                            dict[str, tuple[float | None, float | None, float | None]],
                            dict[str, tuple[float | None, float | None, float | None]],
                        ],
                    ],
                ] = {}
                for p, src, qt, gid, gname, acc, val, l2_v, ppm_v in zip(
                    bp_tbl.column("expression_profile_id").to_pylist(),
                    bp_tbl.column("source_id").to_pylist(),
                    bp_tbl.column("quantity_type").to_pylist(),
                    bp_tbl.column("gene_id").to_pylist(),
                    bp_tbl.column("gene_name").to_pylist(),
                    bp_tbl.column("protein_accession").to_pylist(),
                    bp_tbl.column("value").to_pylist(),
                    bp_tbl.column("protein_log2_intensity").to_pylist(),
                    bp_tbl.column("protein_ppm").to_pylist(),
                    strict=True,
                ):
                    acc_s = str(acc or "").strip()
                    gid_s = str(gid or "").split(".", 1)[0].strip()
                    gn_s = str(gname or "").strip()
                    if (
                        acc_s not in all_needed_accs
                        and gid_s not in all_needed_gids
                        and gn_s not in all_needed_gnames
                    ):
                        continue
                    lin_a = (
                        float(val)
                        if str(qt) == "protein_abundance"
                        and val is not None
                        and math.isfinite(float(val))
                        else None
                    )
                    l2_f = float(l2_v) if l2_v is not None and math.isfinite(float(l2_v)) else None
                    ppm_f = (
                        float(ppm_v) if ppm_v is not None and math.isfinite(float(ppm_v)) else None
                    )
                    if lin_a is None and l2_f is None and ppm_f is None:
                        continue
                    src_bucket = per_prof_src.setdefault(str(p), {}).setdefault(
                        str(src), ({}, {}, {})
                    )
                    rec_vals = (lin_a, l2_f, ppm_f)
                    if acc_s:
                        src_bucket[0][acc_s] = rec_vals
                    if gid_s:
                        src_bucket[1][gid_s] = rec_vals
                    if gn_s:
                        src_bucket[2][gn_s] = rec_vals
                for p, src_map in per_prof_src.items():
                    best_src = sorted(
                        src_map.items(),
                        key=lambda item: (
                            -(len(item[1][0]) + len(item[1][1]) + len(item[1][2])),
                            item[0],
                        ),
                    )[0]
                    bp_by_prof[p] = (best_src[0], best_src[1][0], best_src[1][1], best_src[1][2])

        # Compute features once per unique (sample_id, peptide) pair.
        pair_cache: dict[tuple[int, str], tuple[Any, ...]] = {}
        for pair in set(zip(sid_list, pep_list, strict=True)):
            sid, pep = pair
            prof, tier, bk, bp = sample_meta.get(sid, ("", 6, "none", ""))
            tids, gids, gnames, accs = pep_entities.get(pep, ((), (), (), ()))
            n_enc_tx = len(tids)

            # 1. mRNA abundance (transcript_isoform_sum -> gene_sum -> missing)
            tx_map = tx_tpm_by_prof.get(prof, {}) if prof else {}
            g_map = gene_tpm_by_prof.get(prof, {}) if prof else {}

            tx_hits = [(t, tx_map[t]) for t in tids if t in tx_map]
            g_hits = [g_map[g] for g in gids if g in g_map]
            gene_tpm_val: float | None = float(sum(g_hits)) if g_hits else None

            if tx_hits:
                peptide_tpm_val: float | None = float(sum(v for _, v in tx_hits))
                pep_res = "transcript_isoform_sum"
            elif g_hits:
                peptide_tpm_val = float(sum(g_hits))
                pep_res = "gene_sum"
            else:
                peptide_tpm_val = None
                pep_res = "missing"

            # 2. Turnover-free nascent protein synthesis rate (strictly distinct from protein_abundance)
            te_qtype_out = ""
            n_te_scored = 0
            syn_rate_val: float | None = None
            rel_syn_rate_val: float | None = None
            if explicit_te_mult is not None and explicit_te_qtype is not None:
                te_mult_map = explicit_te_mult
                te_qtype_out = explicit_te_qtype
                te_syn_col = explicit_te_syn_col
            elif prof in table_te_by_prof:
                te_qtype_out, te_syn_col, te_mult_map = table_te_by_prof[prof]
            else:
                te_mult_map = None
                te_syn_col = None

            if te_mult_map is not None and te_syn_col is not None and tx_hits:
                scored_terms: list[float] = []
                missing_positive_tx = False
                for t, t_tpm in tx_hits:
                    mult = te_mult_map.get(t)
                    if mult is not None and math.isfinite(mult):
                        n_te_scored += 1
                        scored_terms.append(t_tpm * mult)
                    elif t_tpm > 0.0:
                        missing_positive_tx = True
                if scored_terms and not (require_complete_te and missing_positive_tx):
                    agg_syn = float(sum(scored_terms))
                    if te_syn_col == "protein_synthesis_rate":
                        syn_rate_val = agg_syn
                    else:
                        rel_syn_rate_val = agg_syn

            # 3. Steady-state MS proteomics (modality == "bulk_protein" ONLY)
            bp_src_out = ""
            pa_val: float | None = None
            l2_val: float | None = None
            ppm_val: float | None = None
            if bp and bp in bp_by_prof:
                bp_src, acc_map, gid_bp_map, gn_bp_map = bp_by_prof[bp]
                matched_recs: list[tuple[float | None, float | None, float | None]] = []
                seen_keys: set[str] = set()
                for acc in accs:
                    if acc in acc_map and acc not in seen_keys:
                        matched_recs.append(acc_map[acc])
                        seen_keys.add(acc)
                if not matched_recs:
                    for gid in gids:
                        if gid in gid_bp_map and gid not in seen_keys:
                            matched_recs.append(gid_bp_map[gid])
                            seen_keys.add(gid)
                if not matched_recs:
                    for gn in gnames:
                        if gn in gn_bp_map and gn not in seen_keys:
                            matched_recs.append(gn_bp_map[gn])
                            seen_keys.add(gn)
                if matched_recs:
                    bp_src_out = bp_src
                    lin_vals = [r[0] for r in matched_recs if r[0] is not None]
                    l2_vals = [r[1] for r in matched_recs if r[1] is not None]
                    ppm_vals = [r[2] for r in matched_recs if r[2] is not None]
                    if lin_vals:
                        pa_val = float(sum(lin_vals))
                    if l2_vals:
                        l2_val = float(max(l2_vals))
                    if ppm_vals:
                        ppm_val = float(sum(ppm_vals))

            pair_cache[pair] = (
                prof,
                tier,
                bk,
                peptide_tpm_val,
                gene_tpm_val,
                pep_res,
                n_enc_tx,
                len(tx_hits),
                n_te_scored,
                te_qtype_out,
                syn_rate_val,
                rel_syn_rate_val,
                bp,
                bp_src_out,
                pa_val,
                l2_val,
                ppm_val,
            )

        rows = [pair_cache[(sid, pep)] for sid, pep in zip(sid_list, pep_list, strict=True)]
        return pa.Table.from_arrays(
            [
                pa.array(sid_list, type=pa.int32()),
                pa.array(pep_list, type=pa.string()),
                pa.array([r[0] for r in rows], type=pa.string()),
                pa.array([r[1] for r in rows], type=pa.int8()),
                pa.array([r[2] for r in rows], type=pa.string()),
                pa.array([r[3] for r in rows], type=pa.float64()),
                pa.array([r[4] for r in rows], type=pa.float64()),
                pa.array([r[5] for r in rows], type=pa.string()),
                pa.array([r[6] for r in rows], type=pa.int32()),
                pa.array([r[7] for r in rows], type=pa.int32()),
                pa.array([r[8] for r in rows], type=pa.int32()),
                pa.array([r[9] for r in rows], type=pa.string()),
                pa.array([r[10] for r in rows], type=pa.float64()),
                pa.array([r[11] for r in rows], type=pa.float64()),
                pa.array([r[12] for r in rows], type=pa.string()),
                pa.array([r[13] for r in rows], type=pa.string()),
                pa.array([r[14] for r in rows], type=pa.float64()),
                pa.array([r[15] for r in rows], type=pa.float64()),
                pa.array([r[16] for r in rows], type=pa.float64()),
            ],
            schema=schema,
        )

    def peptide_properties(
        self,
        *,
        splits: Iterable[str] | None = None,
        eval_regime: str | None = None,
        property_name: str | None = None,
        paired_only: bool = False,
        exclude_tmt: bool = False,
        unimod_id: str | None = None,
        columns: Iterable[str] | None = None,
    ) -> pa.Table:
        """Read optional ``peptide_properties.parquet`` with predicate pushdown (#1790)."""
        filters: list[tuple[str, str, Any]] = []
        split_list = _normalize_str_values(splits, param="splits")
        if split_list is not None:
            filters.append(("split", "in", split_list))
        if eval_regime is not None:
            filters.append(("eval_regime", "==", str(eval_regime)))
        if property_name is not None:
            filters.append(("property_name", "==", str(property_name)))
        if exclude_tmt:
            filters.append(("is_tmt_labeled", "==", False))

        req_cols = _normalize_str_values(columns, param="columns")
        extra_cols: list[str] = []
        if req_cols is not None:
            if paired_only and "matched_unmodified_obs_id" not in req_cols:
                extra_cols.append("matched_unmodified_obs_id")
            if unimod_id is not None and "ptm_unimod_ids" not in req_cols:
                extra_cols.append("ptm_unimod_ids")
        read_cols = (req_cols + extra_cols) if req_cols is not None else None

        tbl = self._read_current(
            "peptide_properties.parquet",
            columns=read_cols,
            filters=filters or None,
        )
        if tbl.num_rows > 0 and paired_only:
            tbl = tbl.filter(pc.is_valid(tbl.column("matched_unmodified_obs_id")))
        if tbl.num_rows > 0 and unimod_id is not None:
            target_u = str(unimod_id).strip()
            mask = pa.array(
                [target_u in (vals or ()) for vals in tbl.column("ptm_unimod_ids").to_pylist()],
                type=pa.bool_(),
            )
            tbl = tbl.filter(mask)
        if req_cols is not None and extra_cols:
            tbl = tbl.select(req_cols)
        return tbl


def open_release(path: Path | str, *, verify_hashes: bool = False) -> HitlistRelease:
    """Open a v2 release. If replaced, subsequent reads raise RuntimeError.

    Reopen the directory and repeat the query to use the new generation.
    """
    return HitlistRelease(path, verify_hashes=verify_hashes)
