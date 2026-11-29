# Active Hitlist Tasks (`v2.39.0`)

Historical completed backlogs (`v1.x`–`v2.38.2`) were pruned in `#1001` (preserved in git history).

## Current Release (`v2.39.0`, `#980` Wave 5 Non-Model Cellular MS Supplements)

- [x] Support optional per-row `source_organism` and `species` columns in `hitlist/supplement.py::scan_supplementary()` (preserving viral vs host provenance in mixed infection supplements).
- [x] Ingest **Halabi 2021** (`PMID 33901176`, `PMC8101999`, `PXD023954`, CC-BY 4.0) chicken (`Gallus gallus`) MHC class II (`M11 B2/B2`, `Gaga-BLB1*02:01;Gaga-BLB2*02:01`, 6 bursal B-cell experiments, `18,433` rows / `17,785` len>=12 / `8,680` distinct peptides) with per-row `OX(M*)` PTMs and `Gallid alphaherpesvirus 2` viral attribution.
- [x] Ingest **Harrison 2026** (`PMID 42970346`, `PMC13727077`, CC-BY 4.0) chicken (`Gallus gallus`) MHC class I (`AVOL-1 B21/B21`, `Gaga-BF2*21:01;Gaga-BF1*21:01`, `3,818` distinct cellular peptides from Figure 17 source data; excluding Figure 11 in-vitro libraries).
- [x] Ingest **Mötz 2022** (`PMID 36146698`, `PMC9502253`, `PXD035499`, CC-BY 4.0) pig (`Sus scrofa`) primary alveolar macrophage `SLA class I` cellular immunopeptidome (`362` arm-level peptidoform rows / `354` distinct peptides: `355` rows / `347` distinct porcine self peptides across 4 mock replicates + `7` PRRSV-1 `AUT15-33` peptides across 4 infected replicates, with exact `mzIdentML` PTMs, replicate support counts, and honest low-resolution `Lr-Hp 35.0 / 24.0 mod` typing).
- [x] Upgrade `PMID 33901176`, `PMID 36146698`, and add `PMID 42970346` in `hitlist/data/pmid_overrides.yaml`, plus pinned `*_source.yaml` provenance ledgers and tests in `tests/test_nonmodel_expansion_980.py`.
- [x] Bump `hitlist/version.py` to `2.39.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, `mkdocs build --strict`, unit + curation + condition + supplement tests, PR CI, merge, and deploy `2.39.0` to PyPI.
