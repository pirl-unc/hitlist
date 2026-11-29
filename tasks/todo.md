# Active Hitlist Tasks (`v2.38.2`)

Historical completed backlogs (`v1.x`–`v2.38.1`) were pruned in `#1001` (preserved in git history).

## Current Release (`v2.38.2`, `#1003` + `#1001`)

- [x] `#1003`: Add species-rank fallback in `hitlist/mappings.py::build_peptide_mappings()` when `source_organism` is an unregistered strain string, recovering 8,246 rows across `observations`/`binding`/`other_assays` without leaking to `mhc_species`.
- [x] `#1001`: Close superseded PR `#894` (`v2.1.10`).
- [x] `#1001`: Remove legacy root `setup.py`.
- [x] `#1001`: Wire all 8 orphan docs into `mkdocs.yml` `nav:` and enable `strict: true` (verified `mkdocs build --strict`).
- [x] `#1001`: Deterministically gzip `strazar_2023_hla2.csv`, `abelin_2019_maptac_class2.csv`, and `sarkizova_2020_patient_cohort.csv` (`16.64 MB -> 3.02 MB`), upload `.csv.gz` assets to `data-assets-v1` alongside legacy `.csv` assets, and update registry/packaging/tests.
- [x] `#1001`: Prune 173 unreferenced historical entries from `tasks/` (preserving all code/script/doc-referenced inputs and `lessons.md`) and reset `tasks/todo.md`.
- [x] Bump `hitlist/version.py` to `2.38.2`.
- [ ] Pass `./format.sh`, `./lint.sh`, `mkdocs build --strict`, unit & integration CI, merge PR, and deploy `2.38.2` to PyPI.
