# Active Hitlist Tasks (`v2.47.0`)

Historical completed backlogs (`v1.x`–`v2.46.0`) are preserved in git history.

## Current Release (`v2.47.0`, `#980` Wave 7 + `#677` + `#46` Chimeric Queue + `#36`/`#33` Wave 8 + De-slop)

- [x] De-slop 2 dead zero-caller single-paper modules and their JSON sidecars:
  - Removed `hitlist/nanaware_2019_do.py`, `hitlist/hap1_selection_covariates.py`, `hitlist/data/evidence_revisions/nanaware_2019_pxd010301.json`, `hitlist/data/evidence_revisions/hap1_selection_covariates_contract.json`, and 6 deprecated `hitlist/__init__.py` exports.
- [x] `#980` Wave 7 + `#677` Miyamae 2026 audit:
  - Live-checked Miyamae 2026 bioRxiv `10.64898/2026.10.06.756904` on `2026-11-30` (still `license=cc_no`, non-redistributable) and updated `canine_dla_atlas_qualification.json`.
  - Audited Bat/Horse/Sheep open-license cellular MS availability (strictly excluding synthetic RPLD-MS; no new CC-BY cellular MS supplements exist publicly as of `2026-11-30`).
  - Registered **12 live-verified UniProt reference proteomes** in `hitlist/downloads.py` (`Toxoplasma gondii`, `Babesia bovis`, `Brucella abortus`, `Fusobacterium nucleatum`, `Staphylococcus caprae`, `Listeria monocytogenes`, `Mycolicibacterium smegmatis`, `Francisella tularensis`, `Orthopoxvirus vaccinia`, `Foot-and-mouth disease virus`, `Cyprinid herpesvirus 2`, `Hendra virus`, `Equid alphaherpesvirus 1`).
- [x] `#46` Unreviewed chimeric queue:
  - Added primary-source `hitlist/data/species_contexts.yaml` records for all 3 `warn` unreviewed chimeric studies (`42155283`, `32531997`, `41991935`) plus 2 queued chimeric studies (`15240697`, `16075062`) → **28 reviewed PMIDs**, **0 remaining `warn` unreviewed chimeric studies**.
- [x] `#33` / `#36` Human Curation Coverage Wave 8:
  - Curated **all 30 remaining uncurated medium human studies (`100–315` rows, `4,806` rows)** + 2 non-human chimeric studies (`32531997`, `41991935`) in `hitlist/data/pmid_overrides.yaml` → **0 remaining uncurated human studies `>= 100` rows**.
- [ ] Pass `./format.sh`, `./lint.sh`, targeted pytest suite, live corpus smoke checks, PR CI, merge, and deploy `2.47.0` to PyPI.
