# Active Hitlist Tasks (`v2.41.0`)

Historical completed backlogs (`v1.x`–`v2.40.0`) are preserved in git history.

## Current Release (`v2.41.0`, `#980` Wave 6 Porcine SLA-II/SLA-I Supplements & Pathogen Reference Proteomes)

- [x] Register 4 verified UniProt Reference Proteomes in `hitlist/downloads.py`:
  - `Gallid alphaherpesvirus 2` (`UP000008072`, `OX=10389`, 66/66 = 100.0% match on Halabi 2021 MDV peptides)
  - `Reticuloendotheliosis virus` (`UP000118196`, `OX=11636`, 8/9 = 88.9% match on Harrison 2026 REV peptides)
  - `Betaarterivirus suid 1` (`UP000006687`, `OX=11049` ICTV alias, 5/7 = 71.4% match on Mötz 2022 PRRSV-1 peptides)
  - `Salmonella enterica` (`UP000001014`, `OX=99287` LT2 reference, 31/31 = 100.0% match on Celis-Giraldo 2024 bacterial peptides)
- [x] Ingest **Celis-Giraldo 2024** (`PMID 39452141`, `PMC11505383`, *Biology*, CC-BY 4.0) — first porcine MHC class II (`SLA-DR`/`SLA-DQ`) cellular MS supplement (`celis_giraldo_2024_pig_sla_class2.csv.gz`, 99 rows / 89 len>=12 across 3 homozygous SLA-II genotyped pigs `Lr-0.23`/`Lr-0.12`/`Lr-0.21` + 31 *Salmonella* peptides).
- [x] Ingest **Gao 2025** (`PMID 41227428`, `PMC12606743`, *Animals*, CC-BY 4.0) — porcine PK15 SLA-I cellular acid-elution FMDV O-VP1 supplement (`gao_2025_pig_pk15_fmdv_sla_class1.csv.gz`, 33 peptidoforms / 30 distinct peptides, `SLA-1*04:01;SLA-2*04:02:01;SLA-3*xd`).
- [x] Curate `PMID 39452141` and `PMID 41227428` in `hitlist/data/pmid_overrides.yaml` and add tests in `tests/test_nonmodel_expansion_980.py`.
- [x] Audited Bat, Horse, Sheep, and Canine (`#676` Lang 2026 OUP non-OA; `#677` Miyamae 2026 `cc_no`) cellular MS availability/licensing ceiling.
- [x] Bump `hitlist/version.py` to `2.41.0`.
- [ ] Pass `./format.sh`, `./lint.sh`, `mkdocs build --strict`, targeted pytest suites, PR CI, merge, and deploy `2.41.0` to PyPI (after `2.40.0` publishes).
