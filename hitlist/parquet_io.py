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

"""Index-writing helpers shared by the builder and the per-index modules.

A leaf module — it imports nothing from ``hitlist`` — so the builder and the
per-index modules (``line_expression``) can both depend on it without an
import cycle.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

_MAX_SMALL_STRING_BYTES = 1_500_000_000


#: Columns that MUST serialize as nullable Arrow booleans even when all-null or empty (#1203).
NULLABLE_BOOLEAN_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "pinned_source_verified",
        "wildtype_base_allele_pmhc_in_iedb",
    }
)


def _infer_concrete_type_for_null_column(name: str, pa):
    """Pick a deterministic non-null Arrow type for an all-NA column (#990, #1203)."""
    if name.startswith(("is_", "has_", "src_")) or name in NULLABLE_BOOLEAN_COLUMN_NAMES:
        return pa.bool_()
    if (
        name in {"pmid", "position", "start_position", "end_position", "length", "taxon_id"}
        or name.startswith("n_")
        or name.endswith(
            ("_size", "_count", "_replicates_possible", "_replicates_detected", "_position")
        )
    ):
        return pa.int64()
    if name.endswith(("_value", "_fraction", "_percentile", "_coverage", "_tpm")) or name in {
        "tpm",
        "log2_tpm",
        "log2_intensity",
    }:
        return pa.float64()
    return pa.string()


def _column_buffer_bytes(column) -> int:
    total = 0
    for chunk in column.chunks:
        for buf in chunk.buffers():
            if buf is not None:
                total += buf.size
    return total


def _sync_pandas_schema_metadata(
    raw_metadata: Mapping[bytes, bytes] | None,
    cast_to_string_cols: set[str],
) -> dict[bytes, bytes] | None:
    """Keep pandas Parquet metadata consistent when dictionary columns are cast to string (#1222)."""
    if not raw_metadata or not cast_to_string_cols or b"pandas" not in raw_metadata:
        return dict(raw_metadata) if raw_metadata is not None else None
    meta = dict(raw_metadata)
    try:
        pandas_meta = json.loads(meta[b"pandas"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return meta
    columns = pandas_meta.get("columns")
    if isinstance(columns, list):
        updated = False
        for col_meta in columns:
            if (
                isinstance(col_meta, dict)
                and col_meta.get("name") in cast_to_string_cols
                and col_meta.get("pandas_type") == "categorical"
            ):
                col_meta["pandas_type"] = "unicode"
                col_meta["numpy_type"] = "str"
                col_meta["metadata"] = None
                updated = True
        if updated:
            meta[b"pandas"] = json.dumps(pandas_meta).encode("utf-8")
    return meta


def standardize_arrow_table(
    table,
    *,
    column_types: Mapping[str, object] | None = None,
):
    """Standardize Arrow dtypes before writing Parquet (#990).

    - Replaces Arrow ``null``-typed columns with explicit concrete types.
    - Normalizes ``large_string`` (and ``dictionary<*, large_string>``) to
      standard ``string`` whenever the column fits safely below the 2 GiB
      32-bit offset limit, avoiding cross-table ``string`` vs ``large_string``
      coercion copies on joins.
    """
    import pyarrow as pa

    overrides = column_types or {}
    new_fields = []
    new_columns = []
    cast_to_string_cols: set[str] = set()
    changed = False

    for i, field in enumerate(table.schema):
        col = table.column(i)
        ftype = field.type
        target_type = overrides.get(field.name)

        if target_type is None:
            if pa.types.is_null(ftype):
                target_type = _infer_concrete_type_for_null_column(field.name, pa)
            elif pa.types.is_large_string(ftype):
                if _column_buffer_bytes(col) < _MAX_SMALL_STRING_BYTES:
                    target_type = pa.string()
            elif pa.types.is_dictionary(ftype) and pa.types.is_large_string(ftype.value_type):
                target_type = pa.dictionary(
                    ftype.index_type, pa.string(), ordered=bool(ftype.ordered)
                )

        if target_type is not None and target_type != ftype:
            if pa.types.is_dictionary(ftype) and (
                pa.types.is_string(target_type) or pa.types.is_large_string(target_type)
            ):
                cast_to_string_cols.add(field.name)
            col = col.cast(target_type)
            field = pa.field(field.name, target_type, nullable=field.nullable)
            changed = True

        new_fields.append(field)
        new_columns.append(col)

    if not changed:
        return table
    schema_meta = _sync_pandas_schema_metadata(table.schema.metadata, cast_to_string_cols)
    return pa.Table.from_arrays(new_columns, schema=pa.schema(new_fields, metadata=schema_meta))


def _compute_sort_order(df: pd.DataFrame, sort_by: Sequence[str]):
    """Compute lexicographic row permutation on ``sort_by`` without copying ``df`` (#990, #1222)."""
    import numpy as np

    present = [c for c in sort_by if c in df.columns]
    if not present or len(df) <= 1:
        return None
    keys: dict[str, object] = {}
    for col in present:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            # Map category codes to lexicographic rank of their string labels (#63)
            # instead of materializing millions of Python/Arrow string values.
            cat_strs = s.cat.categories.astype("string").fillna("").to_numpy()
            if len(cat_strs) == 0:
                keys[col] = np.zeros(len(df), dtype=np.int32)
            else:
                # Assign rank 0 to "" (matching fillna("")) and 1..K in lexicographic order.
                unique_sorted = np.unique(np.append(cat_strs, ""))
                cat_ranks = np.searchsorted(unique_sorted, cat_strs).astype(np.int32)
                empty_rank = int(np.searchsorted(unique_sorted, ""))
                codes = s.cat.codes.to_numpy()
                ranked = np.empty(len(codes), dtype=np.int32)
                valid = codes >= 0
                ranked[valid] = cat_ranks[codes[valid]]
                ranked[~valid] = empty_rank
                keys[col] = ranked
        elif pd.api.types.is_string_dtype(s) or s.dtype == object:
            keys[col] = s.astype("string").fillna("").to_numpy()
        else:
            keys[col] = s.to_numpy()
    order_pos = (
        pd.DataFrame(keys)
        .sort_values(present, kind="mergesort", na_position="last")
        .index.to_numpy()
    )
    if np.all(order_pos[:-1] <= order_pos[1:]):
        return None
    return order_pos


def _sort_frame_for_parquet(df: pd.DataFrame, sort_by: Sequence[str]) -> pd.DataFrame:
    """Sort ``df`` lexicographically on ``sort_by`` without changing column dtypes (#990)."""
    order_pos = _compute_sort_order(df, sort_by)
    if order_pos is None:
        return df
    return df.take(order_pos)


def _infer_non_null_column_type(series: pd.Series, name: str, pa):
    """Resolve concrete Arrow type when the first streamed batch has all-NA values (#1222)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return pa.dictionary(pa.int32(), pa.string(), ordered=bool(series.cat.ordered))
    non_null = series.dropna()
    if non_null.empty:
        return _infer_concrete_type_for_null_column(name, pa)
    sample = pa.array(non_null.iloc[:1].tolist())
    stype = sample.type
    if pa.types.is_large_string(stype):
        return pa.string()
    return stype


def _cast_batch_to_schema(batch_table, target_schema, pa):
    """Align one streamed Arrow batch to ``target_schema`` without copying matching columns."""
    if batch_table.schema.equals(target_schema, check_metadata=False):
        return batch_table.replace_schema_metadata(target_schema.metadata)
    cols = []
    for i, target_field in enumerate(target_schema):
        col = batch_table.column(i)
        if col.type != target_field.type:
            col = col.cast(target_field.type)
        cols.append(col)
    return pa.Table.from_arrays(cols, schema=target_schema)


def atomic_write_parquet(
    df: pd.DataFrame,
    path: Path,
    *,
    metadata: Mapping[bytes, bytes] | None = None,
    sort_by: Sequence[str] | None = None,
    row_group_size: int | None = None,
    column_types: Mapping[str, object] | None = None,
    standardize_types: bool = True,
    compression: str | None = None,
    compression_level: int | None = None,
    use_dictionary: bool | Sequence[str] | None = None,
) -> Path:
    """Write ``df`` to a sibling ``.partial`` file, then rename over ``path``.

    Readers of ``path`` keep seeing whatever was there before this call until
    the rename swaps the new file in, which closes the mid-rebuild window
    (#105) where a canonical parquet was briefly incomplete.

    ``metadata`` is merged into the parquet schema's key-value metadata
    (alongside pandas' own), so a stamp that describes the file travels
    inside it: a copied or downloaded index carries its own provenance.

    ``sort_by`` orders rows lexicographically before writing so Parquet
    row-group min/max statistics support fast predicate pushdown (#990).
    For multi-row-group frames, streams sorted batches through
    ``ParquetWriter`` so sorting and writing never copy the whole frame (#1222).
    ``standardize_types=True`` eliminates Arrow ``null``-typed columns and
    normalizes ``large_string`` to ``string`` across bundle tables (#990).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    # This function is the single owner of data-directory creation on the
    # index write path: resolving ``data_dir()`` is deliberately side-effect
    # free (#291/#579), so the first build into a never-used cache dir arrives
    # here with no directory yet.  Every canonical parquet — observations,
    # binding, bulk_proteomics, line_expression, peptide_mappings — is written
    # through here, so there is one place to get this right.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    write_kwargs: dict[str, object] = {}
    if compression is not None:
        write_kwargs["compression"] = compression
    if compression_level is not None:
        write_kwargs["compression_level"] = compression_level
    if use_dictionary is not None:
        write_kwargs["use_dictionary"] = use_dictionary

    batch_rows = int(row_group_size) if row_group_size else 262_144
    n_rows = len(df)
    if n_rows > batch_rows:
        order_pos = _compute_sort_order(df, sort_by) if sort_by else None
        first_slice = (
            df.iloc[order_pos[:batch_rows]] if order_pos is not None else df.iloc[:batch_rows]
        )
        first_table = pa.Table.from_pandas(first_slice, preserve_index=False)
        del first_slice

        resolved_overrides: dict[str, object] = dict(column_types or {})
        if standardize_types:
            for field in first_table.schema:
                if field.name not in resolved_overrides and pa.types.is_null(field.type):
                    resolved_overrides[field.name] = _infer_non_null_column_type(
                        df[field.name], field.name, pa
                    )
        if standardize_types or resolved_overrides:
            first_table = standardize_arrow_table(first_table, column_types=resolved_overrides)
        if metadata:
            first_table = first_table.replace_schema_metadata(
                {**(first_table.schema.metadata or {}), **metadata}
            )
        target_schema = first_table.schema
        try:
            with pq.ParquetWriter(partial, target_schema, **write_kwargs) as writer:
                writer.write_table(first_table, row_group_size=row_group_size)
                del first_table
                for start in range(batch_rows, n_rows, batch_rows):
                    end = min(start + batch_rows, n_rows)
                    chunk_df = (
                        df.iloc[order_pos[start:end]]
                        if order_pos is not None
                        else df.iloc[start:end]
                    )
                    chunk_table = pa.Table.from_pandas(chunk_df, preserve_index=False)
                    del chunk_df
                    chunk_table = _cast_batch_to_schema(chunk_table, target_schema, pa)
                    writer.write_table(chunk_table, row_group_size=row_group_size)
                    del chunk_table
                    if (start // batch_rows) % 8 == 0:
                        pa.default_memory_pool().release_unused()
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        pa.default_memory_pool().release_unused()
        partial.replace(path)
        return path

    if sort_by:
        df = _sort_frame_for_parquet(df, sort_by)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if standardize_types or column_types:
        table = standardize_arrow_table(table, column_types=column_types)
    if metadata:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    if row_group_size:
        write_kwargs["row_group_size"] = row_group_size
    try:
        pq.write_table(table, partial, **write_kwargs)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(path)
    return path


def concat_non_empty(frames, columns, *, sort: bool = True) -> pd.DataFrame:
    """Concatenate frames without letting empty / all-NA entries pick dtypes.

    pandas deprecated inferring result dtypes from empty or all-NA
    entries: when the default flips, a concat where one frame contributes
    only NA for a column will infer ``object`` where a typed column is
    expected today.  Every caller feeds a parquet write or a reader of
    one, and an
    ``object`` column either changes the on-disk schema or makes pyarrow
    reject the write outright.

    Dropping whole frames is not enough — the deprecation is about
    all-NA *columns*, and a frame can be perfectly good apart from one.
    So instead of excluding data, this removes the ambiguity: for every
    column, the dtype is taken from the first frame that actually has
    values for it, and any frame contributing only NA is cast to that
    dtype before the concat. The result is identical to today's
    behaviour and stays identical when pandas changes.

    ``columns`` shapes the empty frame returned when every input is
    empty, so callers keep their column contract.
    """
    usable = [f for f in frames if f is not None and not f.empty]
    if not usable:
        return pd.DataFrame(columns=list(columns))

    # Authoritative dtype per column: the first frame with real values.
    authoritative: dict = {}
    for frame in usable:
        for col in frame.columns:
            if col not in authoritative and not frame[col].isna().all():
                authoritative[col] = frame[col].dtype

    aligned = []
    for frame in usable:
        frame = frame.copy()
        for col, dtype in authoritative.items():
            if col in frame.columns and frame[col].isna().all():
                # A dtype that cannot represent NA (e.g. plain int) is
                # left alone; pandas' own promotion is correct there.
                with contextlib.suppress(TypeError, ValueError):
                    frame[col] = frame[col].astype(dtype)
        aligned.append(frame)
    return pd.concat(aligned, ignore_index=True, sort=sort)
