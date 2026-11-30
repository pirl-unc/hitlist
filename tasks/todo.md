# Active Hitlist Tasks (`v2.46.0`)

Historical completed backlogs (`v1.x`–`v2.45.0`) are preserved in git history.

## Current Release (`v2.46.0`, `#680` / `#678` Wave 2 + De-slop `training_release_gate` & sidecars)

- [x] De-slop ceremonial gate & dead sidecars:
  - Removed `hitlist/training_release_gate.py` (-828 lines), `hitlist/data/evidence_revisions/training_release_gate_contract.json` (-218 lines), `hitlist/data/evidence_revisions/wolf_levy_companion_crosswalk_audit.json`, `tests/test_wolf_levy_crosswalk_audit.py`, and `tests/test_training_release_gate.py`.
  - Consolidated `assign_lineage_grouped_splits()` and `audit_training_release_diff()` into `hitlist/split_audit.py` with inline column tuples (no sidecar JSON) and shrunk `hitlist/__init__.py` exports.
  - Replaced `hitlist qc training-release-gate` (throwaway 80/10/10 split + nested JSON) with flat, pipeable CSV `hitlist qc lineage-coverage` backed by `qc.lineage_coverage()` in `hitlist/qc.py`.
- [x] Expanded `hitlist/data/specimen_lineage.yaml` with **12 primary-source-verified high-volume human MS cohorts** (+98 entities, +82 contexts → **388 entities / 366 contexts across 25 cohorts**, lifting human MS coverage from **35.6% → 61.4% (~3.51M / 5.71M rows)** with zero fabricated specimen/acquisition IDs, including named patient donors for Khazan-Kost `P1`–`P14` and Chong 2020 paired lung tumor/normal `C3N-02289` & `C3N-02671`).
- [x] Verified `#705` (PR `#724` already confirmed primary 2020.12 `sample_hits` lacks run/result keys and PRIDE includes QC-excluded runs, so `PMID 33858848` specimen/acquisition remain honestly `unknown`).
- [ ] Pass `./format.sh`, `./lint.sh`, full targeted unit suites, PR CI, merge, and deploy `2.46.0` to PyPI.
