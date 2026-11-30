# Active Hitlist Tasks (`v2.45.0`)

Historical completed backlogs (`v1.x`–`v2.44.0`) are preserved in git history.

## Current Release (`v2.45.0`, `#46` Chimeric Experimental Systems Model)

- [x] Fix host-axis chimerism & engineered-MHC detection in `hitlist/curation.py` (`is_chimeric_system` with backward-compatible `host=""` arg, `is_engineered_mhc` handling pathogen/unidentified HLA-Tg systems and triple-axis chimeras while excluding native-MHC xenografts; guarantees `is_engineered_mhc => is_chimeric` and `is_xenograft => is_chimeric`; recovers 17,675 previously missed chimeric rows on the 6.11M-row corpus with zero false positives).
- [x] Wire `host` into `is_chimeric` in `hitlist/observations.py` (`_DERIVED_DEPS`, `_attach_species_axes`) and `hitlist/export.py` (`_compute_is_chimeric`).
- [x] Add `effector_species` and `mhc_donor_individual` axes to `SPECIES_CONTEXT_FIELDS` in `hitlist/species_contexts.py` and curate primary-source species-context record for `PMID 42402043` (Liang 2026 *T. gondii* HLA-A*02:01/DRB1*01:01 transgenic mouse splenocytes) in `hitlist/data/species_contexts.yaml`.
- [x] Add `qc.chimeric_curation_audit()` in `hitlist/qc.py` and expose `hitlist qc species-axes [--by {triple,pmid}] [--severity ...] [--unreviewed-only]` in `hitlist/cli_qc.py`.
- [x] Update & expand unit/integration tests (`tests/test_curation.py`, `tests/test_observations.py`, `tests/test_export.py`, `tests/test_species_contexts.py`, `tests/test_qc.py`) and regenerate `tests/data/cli_help_snapshot.txt`.
- [ ] Bump `hitlist/version.py` to `2.45.0`, pass `./format.sh`, `./lint.sh`, tests, PR CI, merge, and deploy `2.45.0` to PyPI.
