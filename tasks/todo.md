# Active Hitlist Tasks (`v2.44.0`)

Historical completed backlogs (`v1.x`–`v2.43.0`) are preserved in git history.

## Current Release (`v2.44.0`, `#680` / `#678` Training Release & Specimen-Lineage Qualification)

- [x] Expanded `hitlist/data/specimen_lineage.yaml` with **8 primary-source-verified high-volume human MS cohorts** (+256 entities, +232 contexts → **290 entities / 284 contexts** across 13 cohorts, covering ~1.94M human MS observations / ~34% of the 5.71M human MS corpus without fabricating physical specimen or acquisition IDs):
  - `PMID 33858848` (Marcu 2021 HLA Ligand Atlas, `PRIDE:PXD019643`, 21 named donors / 42 paired Class I+II arms; specimen/acquisition remain explicitly `unknown` per `#705`)
  - `PMID 31844290` (Sarkizova 2020, `MassIVE:MSV000084172`, all 91 newly generated monoallelic + validation tumor arms alongside the 16 Abelin-reused `MSV000080527` arms)
  - `PMID 37301199` (Stražar 2023, `MassIVE:MSV000089225`, 42 StrepII monoallelic HLA-II arms)
  - `PMID 40113210` (Shapiro 2025 HAP1 CRISPR KO panel, `PRIDE:PXD056426`, 12 arms)
  - `PMID 35051231` (Nicholas 2022 influenza-infected human lung, `PRIDE:PXD022884`, 12 arms with 3 named surgical donors P1–P3 linking mock & infected arms)
  - `PMID 32938616` (Faridi 2020 LM-MEL melanoma ± IFN-γ, `PRIDE:PXD014397`, 6 arms)
  - `PMID 34357683` (Ramarathinam 2021 C1R HLA-II haplodome, `PRIDE:PXD025877`, 1 arm)
  - `PMID 31495665` (Abelin 2019 MAPTAC, `MassIVE:MSV000083991`, 26 arms)
- [x] Added `build_training_release_qualification_report()` in `hitlist/training_release_gate.py` (unifying grouped split assignment, freshness receipt, optional baseline diff audit, gate evaluation, and ranked `top_unresolved_studies` leaderboard) and exposed `hitlist qc training-release-gate` in `hitlist/cli_qc.py`.
- [x] Updated `tests/test_lineage_audit.py` and added regression tests in `tests/test_training_release_gate.py`.
- [x] Bumped `hitlist/version.py` to `2.44.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, full lineage/training/CLI test suites, PR CI, merge, and deploy `2.44.0` to PyPI.
