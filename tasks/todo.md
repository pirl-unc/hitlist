# Active Hitlist Tasks (`v2.43.0`)

Historical completed backlogs (`v1.x`–`v2.42.0`) are preserved in git history.

## Current Release (`v2.43.0`, `#63` Phase 2 Build Speedup)

- [x] Profiled real 50k–100k IEDB + CEDAR slices and identified three high-impact bottlenecks:
  - 1-slot `previous_*` caches in `hitlist/scanner.py` missed 70% of rows (93–97% wasted calls to `resolve_mhc_annotation`, `assay_annotations`, `classify_ms_row`, `expand_allele_set`).
  - `ContributorCollector.duplicate_assay()` executed 10.3M individual SQLite `INSERT OR IGNORE` calls (1 per row).
  - Serial CEDAR scan re-curated, materialized, concatenated, and created extra `observation:cedar:*` BFS hops for 4.16M (99.964%) cross-source duplicates already in IEDB.
- [x] Implemented bounded per-scan dict caches (`16,384`-entry cap, scan-local so monkeypatching stays intact) in `hitlist/scanner.py`.
- [x] Implemented 4 MiB exact bitset + 4,096-row batched `INSERT OR IGNORE` in `ContributorCollector.duplicate_assay()` (`hitlist/provenance.py`), plus `list(row_values)` copy in `csv_record_writer` and 64 MiB zstd decode LRU.
- [x] Implemented compact `KnownAssayIndex` (~12 bytes/row, cursor + `bisect_left` lookup) in `hitlist/_source_scan.py` and lossless early cross-source duplicate redirection in `hitlist/scanner.py` & `hitlist/builder.py` (producing byte-for-byte identical `observation_contributors.parquet` and post-dedup DataFrames).
- [x] Verified ~2.4× faster IEDB scan + ~3.8× faster overlapping CEDAR scan + byte-for-byte identical contributor Parquet on 50k real rows.
- [x] Added comprehensive edge-case tests in `tests/test_source_scan.py` and bumped `hitlist/version.py` to `2.43.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, full provenance/scanner/source_scan/builder test suites, PR CI, merge, and deploy `2.43.0` to PyPI.
