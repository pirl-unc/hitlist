# Active Hitlist Tasks (`v2.48.0`)

Historical completed backlogs (`v1.x`–`v2.47.0`) are preserved in git history.

## Current Release (`v2.48.0`, `#1016` Tissue Organ/Vital-Organ Taxonomy + `#1015` Restriction-Aware MS Attribution)

- [x] `#1016` Extended `hitlist/data/tissue_categories.yaml` with canonical `organ_systems`, `vital_organs`, and YAML-driven vital-organ stem/qualifier rules covering **66/66 distinct corpus `source_tissue` values** (`unexpected other: []`) plus GTEx/HPA/OncoRef free-text variants.
- [x] `#1016` Extended `classify_tissue_anatomy()` with `canonical_organ` and `is_vital_organ` and added `is_vital_organ()` helper in `hitlist/curation.py` (replaces 95-line tissue regex in `tsarina/ms_evidence.py`).
- [x] `#1015` Added first-class restriction-aware MS attribution (`filter_positive_ms`, `parse_mhc_token`, `attribute_peptides`, `summarize_peptide_attribution`) directly in `hitlist/aggregate.py` using `hitlist`'s own MHCgnomes parsing, `mhc_allele_provenance`, positive-MS admission, and `#1016` vital-organ classification (replaces >1,000 lines in `tsarina/ms_attribution.py` + `tsarina/ms_evidence.py`).
- [x] Exported `attribute_peptides` in `hitlist/__init__.py` (`len(hitlist.__all__) == 42 <= 42`).
- [x] Bumped `hitlist/version.py` to `2.48.0`, passed `./format.sh`, `./lint.sh`, `737 passed` unit tests, and live `~/.hitlist` 6.11M-row smoke test.
- [ ] Pass PR CI, merge to `main`, run clean-`main` `release-build.yml`, publish & verify `2.48.0` on PyPI, and post receipts on `#1016` and `#1015`.
