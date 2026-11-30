# Active Hitlist Tasks (`v2.40.0`)

Historical completed backlogs (`v1.x`–`v2.39.0`) are preserved in git history.

## Current Release (`v2.40.0`, `#63` Focal Build & Provenance Speedup)

- [x] Eliminate per-line `_ByteCountingFile.__next__` wrapper in `hitlist/scanner.py` (pass raw 1 MiB buffered file directly to C `csv.reader`, track progress via `fh.buffer.tell()` every 4,096 rows).
- [x] Add zero-dict tuple fast path (`_ScanRows.append_tuple`), cached class-only promotion (`promoted_annotation`), cached `is_non_peptide_ligand`, and adjacent `(pmid, mhc_res_raw)` peptide-attribution caching in `hitlist/scanner.py`, plus `type(pmid) is int` fast path in `hitlist/curation.py::_coerce_pmid`.
- [x] Optimize `hitlist/provenance.py`: C-level `hashlib.file_digest`, 64 MiB SQLite page cache (`PRAGMA cache_size=-65536`), 32 MiB payload decode cache, `_ROOT_BATCH_SIZE=16384`, 50k-row / 16 MiB output batches, pre-indexed `csv_record_writer`, counter-throttled `_check_space`, `.tolist()` retained-ID inserts, and `fetchmany(4096)` cursor reads while preserving 100% SQLite scratch-cap and zero-ephemeral-table invariants.
- [x] Optimize `hitlist/host_flanks.py`, `hitlist/bundle_tables.py`, and `hitlist/parquet_io.py`: Categorical-aware `_str_series` (2.6× faster `build_samples_table`), Cython `"first"` replacing Python `_first_non_empty` UDF, vectorized `build_proteomes_registry`, single-pass sorted run-length `n_mappings` in `build_primary_flanks_table`, elide redundant re-sort in `write_host_flank_tables`, and rank-based Categorical sorting + `df.take()` in `_sort_frame_for_parquet` (1.38× faster).
- [x] Bump `hitlist/version.py` to `2.40.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, `mkdocs build --strict`, targeted pytest suites, PR CI, merge, and deploy `2.40.0` to PyPI.
