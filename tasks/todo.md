# Active Hitlist Tasks

## Partial-Pathway & Stage-Isolated Antigen Processing Datasets (`#1091`–`#1097`, `v2.88.0+`)

- [x] **PR 1 (`v2.88.0` — `#1091`, merged `#1098`, deployed to PyPI)**: Unified partial-pathway & contrast metadata schema (`hitlist/processing_assays.py` + `hitlist/data/processing_assays.yaml` -> `processing_assays.parquet` + `hitlist build processing-assays`), plus `quantitative_ms.parquet` v2 additive `#1091` columns with provenance, species, cell/tissue, stage inclusion/exclusion, and MS acquisition metadata.
- [x] **PR 2 (`v2.89.0` — `#1093`, `#1097`, merged `#1099`)**: Stage 2 TAP affinity libraries (`peters_2003_tap_affinity` DS613 613 9-mers + `deeptap_2023_tap_classification` DS868 868 6–17-mers) & Marijt 2018 TEIPP (`PMID 30115740` Table 1 + `pmid_overrides.yaml` 518A2 WT/TAP1-KO/T2) + Arms 1 & 2 McShan/Morozov 2021 TAPBPR (`PMID 34039964`, 1,149 FP loading points) and source audits for Morozov 2016 (`PMID 26869717`) & Anjanappa 2020 (`PXD016708`).
- [x] **PR 3 (`v2.90.0` — `#1094`, merged `#1100`, deployed to PyPI)**: Stage 3 ERAP1 biochemical kinetics (`maben_2021_erap1_kinetics`, 108 rows) + 5 matched ERAP1/ERAP2 KO/KD/OE/inhibitor quantitative immunopeptidomes (`temponeras_2022_erap2i` PXD029895, `a375_2025_erap1_ko_inh` PXD054494/PMC12136889, `tsao_2024_erap_hlae` PXD052031, `chen_2020_b51_erap1_kd` PMC7196583, `sanz_bravo_2018b_erap2_oe` PXD007679 HTTP-Range -> 122,309 rows / 18,350 unique peptides) + honest registry audit for `barnea_2017_b27_rat_erap1_ko` (`large_archive_only_26gb`).
- [x] **PR 5 (`v2.92.0` — `#1092`)**: Stage 1 `invitroSPI` purified `c20S`/`i20S`/`c26S`/`i26S` proteasome digest atlas (`ProteasomeDB.csv`, `PMID 36627305`, Figshare `10.6084/m9.figshare.17143865.v1` -> 30,080 aggregated product rows / 15,819 unique peptides / 229,353 PSMs across 80 substrates, restoring native `I`/`L` from `substrateSeq` on all 14,246 non-spliced PCP rows and tagging `is_spliced`, `splice_type`, and `synErrSR2`).
- [x] **PR 6 (`v2.93.0` — `#1095`)**: Stage 4 Tapasin/TAPBPR editing: `bashirova_2020_tapasin_dependence` (97 HLA-I allotypes from PNAS Table S1, verified `PMID 33097667`), `kaur_2023_b44_tapasin` (`PXD046825`, verified `PMID 37737643`, 63,330 rows), `pxd054743_b44_tapasin_focusing` (`PXD054743`, 18,634 rows), `aflalo_2025_b44_tapbpr` (`PMID 41246309`/`PXD063219`, 17,022 rows), `altenburg_2026_mouse_tapbpr` (`PMID 42064070`/`PXD068540`, 31,881 rows), plus Dryad auth-gate registry records for Hermann 2015 (`PMID 26439010`) and Altenburg 2024 (`PMID 38800518`).
- [x] **PR 7 (`v2.94.0` — `#1096`)**: Stage 5 Class II proteolysis & HLA-DM/DO: `hartman_2010_cell_free_class2` (`PMID 21037588`, 12 verified epitopes across `rHA1`/`bCII`/`H5N1`/`LSA-NRC` + `pmid_overrides.yaml`), `alvaro_benito_2018_hla_dm` (verified `PMID 29774024`/`PXD008775`, 5,188 rows across T2.DR3 `DMhigh`/`DMlow`/`DRonly` + `DMH/DML` contrasts), plus primary-source audits for `bararia_2020_ctss_fl` (verified `PMID 32330423`/`PXD014612`, `non_mhc_proteomics_only`) and `nanaware_2019_hla_do_ko` (`PMID 30573663`/`MSV000082570`, `massive_ftp_staging_required`).
- [x] **PR 8 (`v2.95.0` — `#1094`, `#1096`, `#860`, `#859`, `#24`)**: Fix Maben 2021 Springer Nature ESM CDN URL (`media.springernature.com` -> `static-content.springer.com` so `hitlist build processing-assays` succeeds 8/8 end-to-end); promote `olsson_2022_dodm_ratio` (`PMID 35085787`/`PXD024392`, 10,587 HLA-DRB1*04:01 peptides × 36 runs across 6 Stage 5 HLA-DM & HLA-DO:DM titration + CRISPR DO-KO arms) and `bergseng_2015_dq` (`PMID 25502872`/`PMC4297300`, 12,712 HLA-DQ2.5/2.2/7.5 peptides × 54 runs) into unified `quantitative_ms.parquet`; expose `load_processing_assays` & `load_quantitative_ms` in top-level `hitlist.__all__`.
- [x] **PR 9 (`v2.96.0` — `#1092`, `#752`, `#825`)**: Stage 1 proteasome cleavage expansion: add `intracellular_proteasome_mapp` pathway & `proteasome_mapp_ip` extraction method; ingest `zittlau_2025_intact_degradomics` (`PMID 39964708`/`PXD058121`, cross-organ mouse brain c20S / liver 20S / spleen i20S time-course digests of human α-synuclein `P37840`) into `processing_assays.parquet`, plus `wolf_levy_2018_mapp` (verified `PMID 30346940`/`PXD009092`, HEK293 UT vs TNFα+IFNγ unimputed MAPP) and `goldberg_2025_mapp` (verified `PMID 40044870`/`PXD052314`, A549 Ctrl vs Salmonella 1h/4h MAPP with per-run MS/MS vs MBR) into `quantitative_ms.parquet`.
- [x] **PR 10 (`v2.97.0` — `#759`, `#1092`)**: Stream-ingest `wolf_levy_2018_mapp_epoxomicin` (`PXD009508`, 6,060 peptides × 18 runs: `alpha6`/`iso`/`gap` capture × UT vs 1 µM epoxomicin 4h proteasome inhibition) and `wolf_levy_2018_mapp_cytokine_timecourse` (`PXD007263`, 3,146 peptides × 12 runs: 0h/1h/2h/6h cytokine time course) into `quantitative_ms.parquet` via generic SHA-256-verified `.tar.gz` member streaming; replace all remaining `media.springernature.com/original/springer-static/esm/` URLs across `hitlist/data/evidence_revisions/` with direct `static-content.springer.com/esm/` CDN URLs.
- [x] **PR 11 (`v2.98.0` — `#1096`, `#858`, `#1091`)**: Stage 5 Class II endolysosomal proteolysis expansion: add `cell_free_endolysosomal_proteolysis` pathway & `endolysosomal_cleavage` endpoint; ingest `merops_2022_endolysosomal_proteases` (EMBL-EBI MEROPS 12 `Substrate_search.txt`, verified `PMID 29145643`, 15,908 curated cleavage sites across all 11 Stage 5 endolysosomal proteases `CTSS`/`CTSL`/`LGMN`/`CTSK`/`CTSV`/`CTSE`/`CTSD`/`CTSB`/`CTSG`/`CTSH`/`CTSC` with `P4..P1 | P1'..P4'` flanks, substrate UniProt, P1 coordinate, and explicit `theoretical_prediction_excluded` / `synthetic_substrate` flags); add audited `sarango_2022_t6bp_class2` (`PMID 36215666`/`PXD024417`) registry record + cross-registry Presto/MHCflurry homogeneity invariant tests.
- [x] **PR 12 (`v2.99.0` — homogeneity polish)**: Backfill `source_url` & `source_sha256` from `_resolve_dataset_assets()` (`package_contract_ref` JSONs) in `_finalize_quantitative_frame()`, closing the last 3 legacy provenance gaps (`nanaware_2024_lymph_dc`, `stopfer_2020_hipmhc_tmt`, `stopfer_2021_surequant_isomhc`) so all 32/32 unified datasets (4.43M rows) carry 100.0% URL & SHA-256 provenance.

## Presto MS Data Completeness & Annotation Upgrade (`v2.54.0`–`v2.57.0`)

Strict scope: provide 100% of observed MS data with maximum curated/verified condition, allele, proteome/coordinate, PTM, contaminant, and cross-modality annotations for Presto. Zero synthetic negative generation in `hitlist`.

- [x] **PR 1 (`v2.54.0` — `feat/bundle-sample-conditions`, merged `#1032`)**: Factor shared curated-condition attribution helper from `export.py`; enrich `samples.parquet` with full condition/perturbation/APC/species-context/organ/host-species/expression/bulk-MS columns; persist dictionary-encoded `sample_id` FK on `mhc_ligand_observations.parquet`; add `attach_sample_context` and `load_ms_observations_with_context` + `load_ms_dataset(with_sample_context=True)`.
- [x] **PR 2 (`v2.55.0` — `feat/allele-recovery-and-bag-quality`)**: Generalized curated sample-arm typing join + `reference_mhc_genotypes.yaml` backfill (fixing parenthetical cell-type stripping and guarding HLA-null/low-endogenous/B2M-KO/CIITA-KO/engineered-MHC/reported-restriction conflicts); add `mhc_locus_set`, `mhc_allele_cardinality`, `mhc_bag_completeness`, `allele_pairing_status`, `is_predicted_restriction` on observations and `samples.parquet`; filed upstream `pirl-unc/mhcseqs#237`.
- [x] **PR 3 (`v2.56.0` — `feat/curation-wave-cell-lines-and-pmids`)**: Added 7 verified cell-line genotypes (`SaOS-2`, `HCT 116`, `HCT-15`, `MDA-MB-468`, `SK-MEL-37`, `SW620`, `MOU`) to `reference_mhc_genotypes.yaml`; curated both IHWG arms of PMID `28467828` (Ooi 2017, `7,658` Class II rows) with exact `elution_condition_ids`; added `n_class_label_implausible_rows` and `class_label_implausible_fraction` to `samples.parquet` after auditing the `40,002` Class I `>20 aa` outliers.
- [x] **PR 4 (`v2.57.0` — `feat/pathogen-proteomes-flanks-and-presto-qc`)**: Capture mapped pathogen/non-vertebrate reference proteins alongside vertebrate host proteins in `host_protein_sequences.parquet`; allow non-host proteomes in `load_host_protein_context()`; emit explicit `flank_status` in `attach_host_flanks()` & `load_host_protein_context()`; add `ptm_category` & `contaminant_basis` (`predictor_unassigned_supplementary` vs `other_flagged_contaminant`) on observations + PTM/contaminant counts on `samples.parquet`; add `hitlist qc presto-readiness` 100% row-accounting audit (verified on live 6,110,210-row corpus: all 9 invariants passed).
- [x] **PR 5 (`v2.58.0` — `feat/tsarina-integration-1029-1031`)**: Addressed Tsarina 1.61.0 integration follow-ups `#1029` (isobaric I/L ambiguity `is_isobaric_il`/`exclude_isobaric_il`, `package=`, `mhc_class=`, `requested_alleles=`, `endogenous_only=`, mutant/WT vital-organ counts in `find_mutant_ligands`), `#1030` (`verify_package()`, `clear_package_cache()`, `attach_genes=True`, `modalities=`), and `#1031` (`epitope_mutation_raw`, `is_cedar_mutant`/`cedar_mutation_raw`, optional species axes in `attribute_peptides()`/`summarize_peptide_attribution()`, and missing organ column guards).
- [x] **PR 6 (`v2.59.0` — `feat/ms-acquisition-and-ptm-parser-1037`)**: Implemented `#1037`: multi-PTM parsing + explicit `HYP` (Hydroxyproline) vs `HYL` in `hitlist/peptide_modifications.py`, and curated MS1 resolution tier (`ms1_resolution_tier`), `prep_protocol`, `search_mode`, `search_modifications` schema flowing from `pmid_overrides.yaml` -> `export.py` -> `samples.parquet` with explicit `"unknown"` defaults.
- [x] **PR 7 (`v2.60.0` — `feat/ms-equivalence-sets-and-ptm-disposition-1038`)**: Implemented `#1038`: Phase 1 `il_key` proteome candidate-set resolver (`hitlist/ms_equivalence.py`) + `audit_splits()` `il_key` leakage reporting & `il_key_disjoint` policy + cross-species protein-context `N-X-S/T` (including `c_flank`) & glycosite/ER-lumenal NGLY1 disposition + orthogonal `ptm_disposition` + `met_ox_bare` linking, plus Phase 2 `low_res` (`K <-> Q`, `M(ox) <-> F`, `Hyp <-> I/L`) and `de_novo` (`p1_p2_inversion`) gates conditioned on `#1037`.

## Upstream archive inputs and database regeneration

- [x] Stream the single official MHC ligand CSV member of a ZIP or the existing plain CSV. Detect by content after datacache staging, preserve logical row numbers and original input digests, and report progress in uncompressed bytes.
- [x] Verify row and contributor equality across the two representations, invalid archive rejection, and publication from a registered compressed export.
- [x] Verify the isolated current-source generation and its November 30 comparator, including all published hashes and exported source identities.
- [ ] Publish the compressed-input support through the standard clean-main release pipeline.

### Review of the December 1 regeneration

The source scan read 6,460,481 IEDB records and 5,633,800 CEDAR records. The current CEDAR export adds 1,490,909 source records compared with the former registered download. The three registered inputs include the checksum-pinned NetMHCstabpan stability export. The rebuilt bundle contains 6,108,702 ligand MS rows (1,758,924 peptides), 843,694 binding rows, 26,710 other assay rows and 2,269,288 bulk rows. Its 12,513,450 contributor links retain the source lineage. All 15 published outputs verified against their manifest digests.

Compared with November 30, binding gained 22,191 rows. IEDB and supplementary MS counts stayed constant. All 1,508 historical CEDAR-only assay identifiers were absent from the current CEDAR export. MS lost three distinct peptides. The new mapping build used cached vertebrate host references and contains 8,044,336 mappings and 215,014 portable protein records. A read through the public API verified exact coordinates for 2,500 real human peptides. The earlier, broader mapping snapshot remains separately available.

The complete new table contains 269 mutation-annotated MS rows. All four PMID 41528883 observations have a false healthy-tissue flag. Named HAP1 typing is present on 117,135 detections. All 520 background-control rows remain outside that candidate set.


## Reported HAP1 sample typing

- [x] Link the eleven analyzable Shapiro supplement files to their named, previously curated human cell-line samples. Preserve blanks for measured restriction, assignment evidence and any unmatched sample.
- [x] Rescan all 12 original Shapiro sample CSVs. 117,135 detections (20,639 distinct peptides) have three named candidates and unknown measured restriction. The 520 B2M background detections retain empty candidates. After the v4.1 holdouts, quality gates and human mapping, 38,368 rows pass the typing check. Deduplication yields 7,513 new keys, all verified against the release-matched human reference. No overlap with previously eligible keys in this cohort.
- [ ] Verify quantities and replicate lineage independently of candidate typing, then run format, lint, tests and the release workflow.

## Host reference implementation

- [x] Capture the exact translated vertebrate proteins used in the mapping worker once per protein, with reference ID and SHA-256.
- [x] Load requested peptides and proteins through the selected bundle only. Verify sequence and coordinates and retain the number of possible mappings and nullable termini.
- [x] Validate 2,500 real human mappings with the public reader. Replay human-source, human-MHC records after 232,700 protected peptide identities and the original deduplication key. Release-matched Ensembl 112 verifies coordinates for 1,211,736 distinct eligible records versus 1,110,533 with Presto’s discovered Ensembl 99 FASTA. Gain of 101,203 at this stage. Final negative pairing and model fitting are separate.
- [ ] Pass hosted release checks and publish.

## Presto data expansion and bundle migration

- [x] #1022 Publish one explicitly named MHC ligand MS file in new generations. Resolve old names in legacy roots, pinned snapshots and dated manifests. Preserve evidence package contracts and test full builds and sidecar-only updates. Release 2.50.0 after format, lint and tests.
- [ ] Preflight disk, memory, registered source versions and reference coverage. Build a new immutable comprehensive generation and compare checked row counts, source hashes and coverage against the November 30 generation.
- [ ] Expose portable host protein context, verified references and distinct terminal, ambiguous and unavailable states. Measure admission changes with the same Presto exclusions.
- [ ] Break out restriction losses by study and evidence. Recover only documented sample-typing or paired-chain assignments. Verify resulting counts with holdouts.
- [ ] #817 and #726 recover original sample, replicate and control labels and quantitative endpoints through the shared modality loaders. Verify source receipts and downstream fit eligibility.
- [ ] Record findings and results for each PR and release.

Historical completed backlogs (`v1.x`–`v2.47.0`) are preserved in git history.

## Previous Release (`v2.48.0`, `#1016` Tissue Organ/Vital-Organ Taxonomy + `#1015` Restriction-Aware MS Attribution)

- [x] `#1016` Extended `hitlist/data/tissue_categories.yaml` with canonical `organ_systems`, `vital_organs`, and YAML-driven vital-organ stem/qualifier rules covering **66/66 distinct corpus `source_tissue` values** (`unexpected other: []`) plus GTEx/HPA/OncoRef free-text variants.
- [x] `#1016` Extended `classify_tissue_anatomy()` with `canonical_organ` and `is_vital_organ` and added `is_vital_organ()` helper in `hitlist/curation.py` (replaces 95-line tissue regex in `tsarina/ms_evidence.py`).
- [x] `#1015` Added first-class restriction-aware MS attribution (`filter_positive_ms`, `parse_mhc_token`, `attribute_peptides`, `summarize_peptide_attribution`) directly in `hitlist/aggregate.py` using `hitlist`'s own MHCgnomes parsing, `mhc_allele_provenance`, positive-MS admission, and `#1016` vital-organ classification (replaces >1,000 lines in `tsarina/ms_attribution.py` + `tsarina/ms_evidence.py`).
- [x] Exported `attribute_peptides` in `hitlist/__init__.py` (`len(hitlist.__all__) == 42 <= 42`).
- [x] Bumped `hitlist/version.py` to `2.48.0`, passed `./format.sh`, `./lint.sh`, `737 passed` unit tests, and live `~/.hitlist` 6.11M-row smoke test.
- [x] Pass PR CI, merge to `main`, run clean-`main` `release-build.yml`, publish & verify `2.48.0` on PyPI, and post receipts on `#1016` and `#1015`.

## v2.49.0 observation queries and provenance

- [x] Reconcile #1020 with the successful clean-main build and the public wheel and sdist.
- [x] #1014 retain sparse CEDAR mutation/parent claims across serial early redirects and parallel dedup, using assay identity and donor label. Keep contributor lineage and distinguish missing claims.
- [x] #1019 inspect the actual PMID 41528883 row and methods, curate MS arms in YAML, propagate verified antigen mode to samples, observations and attribution counts. Default unresolved sample mixtures to unknown.
- [x] #1014 use the selected host reference index for candidate one-substitution matches, retain coordinates and flanks, report observed mutant and wild-type MS counts separately. Test discovery and requested mutations and expose a flat CSV command.
- [x] #1013 verify standalone and multimodality packages before pinning reads to their native tables. Use the same filter implementation and gene mappings for both sources, include manifest provenance and test cache invalidation and quiet build behavior.
- [x] #1017 audit the observed values and writers, consolidate only reconstructible fields with a legacy projection, document the downstream contract and narrow the lazy top-level API without breaking existing imports.
- [x] Run format, lint, focused tests, full suite and live smoke checks. Merged #1021 and verified both public 2.49.0 artifacts from run 46553316517.

### Review

Record checks, corpus findings and release evidence here.

- Release 2.48.0 passed clean-main build 46520901222; both public files matched the tested SHA-256 digests.
- The current source CSV has no mutation header. A CEDAR fixture exercises shared-ID retention in both scanning modes. The corpus contains three mislabeled K-562 observations and one separate primary pancreatic tumor observation in PMID 41528883.
- Six focused regression cases passed, including recursive context-package verification and modified native file rejection. Formatting and lint passed. Local full-suite preflight reported 0.24 GB available against its 2.5 GB minimum; the hosted release build runs both test phases.
- Live TP53 R175H query returned 3 observations in 2 PMIDs, with 1 endogenous, 2 engineered and 0 healthy. The KRAS G12D 10-mer had 4 observations, and its WT counterpart had 3, including 2 healthy observations.
- 693 selected non-integration tests passed. After CI identified a mixed-study regression, a help snapshot change and the loader/export signature distinction, all three passed in an 11-case focused run. The repository-local editable install reports 2.49.0.
