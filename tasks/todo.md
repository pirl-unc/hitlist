# Active Hitlist Tasks (`v2.42.0`)

Historical completed backlogs (`v1.x`–`v2.41.0`) are preserved in git history.

## Current Release (`v2.42.0`, `#33` / `#36` Human Curation Coverage Wave 7)

- [x] Audited the top 20 remaining uncurated human-MHC IEDB studies (~22,000 rows, eliminating 100% of remaining `>=1,000`-row uncurated human studies) against primary PubMed/PMC sources and live `observations.parquet` row distributions.
- [x] Curated all 20 Wave 7 studies in `hitlist/data/pmid_overrides.yaml`:
  - `32218997` (Ebner 2020, 427 rows): marked `exclude_from_ms: true` (cell-free in vitro reconstituted HLA-DR/DM/cathepsin system, not cellular MS).
  - `37606040` (Kobayashi 2023, 2,305 rows): clear cell RCC tumor vs matched tumor-adjacent normal kidney (`adjacent` rule + exact 6-statement `elution_condition_ids`).
  - `41130749` (Nikopaschou 2026, 2,462 rows): A-375 ERAP1-KO allotype 2 vs 10 + IFN-γ (`detected`/`not_detected` `elution_condition_ids`).
  - `28819312` (Pavlos 2017, 588 rows): EBV B-LCL HLA-DRB1*01:01 ± nevirapine (`detected`/`not_detected` `elution_condition_ids`).
  - `22942358` (Chornoguz 2012, 419 rows): MCF-10A non-tumorigenic mammary epithelial line (`noncancer_cell_line` overriding IEDB `breast adenocarcinoma` + 6-statement `elution_condition_ids`).
  - `23719902` (Collado 2013, 444 rows): fresh pediatric human thymus (`healthy` + `predicted` restriction evidence) vs BM21 EBV B-LCL (`ebv_lcl`).
  - `42402043` (Liang 2026, 3,433 rows): HLA-A*02:01 transgenic mouse splenocytes (*Toxoplasma gondii* MAE).
  - `42797554` (Yari 2026, 3,416 rows): THP-1 macrophages + *Bordetella pertussis* Tohama I / D420 lysates.
  - `36605211` (Brito-Sierra 2022, 1,673 rows), `33220791` (Knierman 2020, 567 rows), `31924123` (Spindeldreher 2020, 454 rows): healthy donor moDC MAPPs (`activated_apc`).
  - `38511327` (de Jong 2024, 1,568 rows): carotid endarterectomy atherosclerotic plaque ex vivo.
  - `27090790` (Lorente 2016, 1,074 rows): JY EBV B-LCL ± HRSV (L243 HLA-DR).
  - `38923358` (Santamorena 2024, 991 rows): soluble HLA-A*11:01 HFF (`noncancer_cell_line`) & smartDCs (`activated_apc`) ± HCMV.
  - `38779658` (Weisbrod 2024, 976 rows): FASTMAP monoallelic Expi293F HLA-I & HLA-II (`noncancer_cell_line`, `monoallelic`).
  - `25135637` (Trujillo 2014, 627 rows) & `28560793` (Sordé 2017, 576 rows): cross-species human + mouse arms.
  - `32373127` (Lio 2020, 585 rows): human plasma soluble HLA-I (healthy controls vs CAD/ACS patients).
  - `15104674` (Lopez de Castro 2004, 376 rows): HLA-B*27 subtype constitutive B-LCL ligand registry.
  - `21081667` (Seward 2011, 338 rows): RA and Lyme arthritis synovial HLA-DR ex vivo.
- [x] Added unit test suite `tests/test_human_curation_wave7.py` and bumped `hitlist/version.py` to `2.42.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, `mkdocs build --strict`, full curation/conditions/ploidy/QC/export test suites, PR CI, merge, and deploy `2.42.0` to PyPI.
