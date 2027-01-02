# Active Hitlist Tasks

## #1871 · Audit TCLP HLA-C*07:06 calls and prevent unsupported inference

Codex owns this follow-up on 2.255.1. COLO 829 and SK-MEL-30 already have
independent typing. Review the remaining cell lines against the Cellosaurus
HLA records, published methods and conflicting calls. Preserve study reports
and avoid substituting one unresolved two-field allele for another.

- [x] Compare all 26 records and both current HCT-15 PMID overrides. Five
  entries are marked high confidence despite the ambiguity. The HCT-15
  HLA-C molecular result in PMID 15748285 resolves only the allele group.
- [x] Flag disputed calls at allele level in the reference registry. Keep
  them inspectable, and prevent a complete genotype inferred from an
  unresolved reference. Preserve unrelated classes and direct evidence.
- [x] Test all catalog entries, aliases, blank and partial typing, class II,
  explicit restrictions and transfectants. All 46 focused checks passed.
- [x] Check the existing release and downstream consumers. Four v24 records
  carry the disputed call (BL-41 and HCT-15). An explicit HEK293 transfectant
  is separate. Topiary 6.74.0 consumes the default allele list, so a warning
  alone still propagated unsupported calls. Exclude them by default and retain
  the original calls in `reported_alleles`. All 26 profiles and both confirmed
  controls passed the downstream check. Formatting and lint passed.
- [x] [PR #1891](https://github.com/pirl-unc/hitlist/pull/1891) includes the
  [checks](https://github.com/pirl-unc/hitlist/pull/1891/checks) and draws on
  [the evidence review](https://github.com/pirl-unc/hitlist/issues/1871#issuecomment-8284224901).
  Resolve individual calls when independent typing covers the relevant positions.

## #1883: Fix v23 Release Integrity Bugs (`2.254.0`, `SCHEMA_VERSION = 13`)

- **Owner**: Antigravity / Hitlist maintainers
- **Goal**: Resolve all 6 data-integrity and release-builder bugs found in the live `v23` audit: auto-discover cached `prospect_ptms_irt` in `build_release()`, filter `non_peptidic` and `discontinuous_peptide` ligands out of linear-peptide fact tables, fix mixed-case/hyphenated/ambiguous-residue IEDB PTM parsing (`NAc`, `D-AA`, `HYL-GAL`, `HYL-GLYC`, `X`), enforce canonical `receptor_assays.receptor_family`, non-empty `antigen_origin`, non-empty `samples.delivery_mode`, and frozen `samples.specimen_context` (removing raw VDJdb `tissue:*` typos), and add conservative `reference_mhc_genotypes.yaml` fallback rescuing `GR` and Class II EBV-LCLs (`CD165`/`CM467`/`GD149`/`PD42`/`RA957`, beta-only `C1R` DQ/DP).
- **Dependencies**: Merged PR `#1882` (`v2.253.0`, `SCHEMA_VERSION = 13`).
- **Acceptance tests**: `tests/test_release_integrity_bugs_1883.py`, `./format.sh`, `./lint.sh`, `TEST_SH_MAX=1 ./test.sh`, and live verified `~/.hitlist/releases/v23` with `0` split drift vs `v22` (`check_release_split_immutability`).
- **Status**:
  - [x] Fix `hitlist/peptide_modifications.py`, `hitlist/release/schema.py`, `hitlist/release/__init__.py`, and `hitlist/release/collate.py`
  - [ ] Pass `./format.sh`, `./lint.sh`, and `TEST_SH_MAX=1 ./test.sh`, merge PR (`2.254.0`), and rebuild + verify live `~/.hitlist/releases/v23`

## #1881: Centralized MS Protocol Ontology, Frozen Enums, DIA Physics Axes & Cross-DIA Contrasts (`SCHEMA_VERSION = 13`, 2.253.0)

- **Owner**: Antigravity / Hitlist maintainers
- **Goal**: Replace scattered MS vocabularies, normalizers, and brittle acquisition-scheme special cases with a single declarative source of truth (`hitlist/release/ms_ontology.py`), freeze and validate every MS covariate enum in `SCHEMA_VERSION = 13`, separate conflated DIA quantification-ion, isolation-window, spectral-library provenance, and post-search binding-filter physics axes, generalize `dia_vs_dda` and `dia_search_mode` paired contrasts in `paired_comparisons.parquet`, and document the ontology thoroughly.
- **Dependencies**: Merged PR `#1880` (`v2.252.0`, `SCHEMA_VERSION = 12`).
- **Approach**:
  1. Create `hitlist/release/ms_ontology.py` as a zero-circular-dependency leaf module owning all frozen `MS_*_VALUES` enums, `MS_ACQUISITION_SCHEME_TO_PARADIGM`, `MS_SAMPLE_FIELD_SPECS`, pure classifiers (`classify_instrument_family`, `classify_ion_mobility_mode`, `classify_alkylation_state`, `classify_search_engine_family`), table-driven `normalize_ms_*()` helpers, `normalize_ms_protocol()`, `overlay_curated_ms_protocol()`, `finalize_sample_ms_protocol()`, and `validate_samples_ms_protocol()`.
  2. Re-export canonical constants and helpers from `hitlist/release/schema.py`, `hitlist/release/__init__.py`, `hitlist/curation.py`, and `hitlist/training_export.py` (deleting ~360 lines of duplicated normalizers and `_DIA_ACQ_SCHEMES` special cases).
  3. Bump `SCHEMA_VERSION = 13` with 6 orthogonal columns on `samples.parquet` (`ms_acquisition_paradigm`, `ms_quant_ion_source`, `ms_dia_window_tier`, `ms_dia_window_width_th`, `ms_library_provenance`, `ms_binding_post_filter`) and `"dia_search_mode"` in `COMPARISON_TYPE_VALUES`; enforce universal MS vs. non-MS scoping in `SampleRegistry.finalize_table()` and `verify_release_dir()` (eliminating stray `""` values on promoted SysteMHC and synthetic-library MS samples).
  4. Curate primary-source-verified DIA physics & provenance metadata in `hitlist/data/quantitative_ms.yaml` and wire non-breaking `contrast_group_id` pairing on `wahle_2023_imbas_diapasef` (`dia_pasef` vs `dda_pasef`) and `c1r_2023_dia_purcell` (`hybrid` vs `spectral_library` `dia_search_mode`) without altering any `sample_key` or split (`#1879`).
  5. Deduplicate `_build_v2_paired_comparisons()` via a shared median-centered/presence protocol-contrast helper covering `elution_or_compartment`, paradigm-driven `dia_vs_dda`, and `dia_search_mode`.
  6. Document the complete ontology in `docs/ms-protocol-ontology.md`, link from `docs/index.md` and `README.md`, and update `hitlist/data/parquet_schema_dictionary.yaml`.
- **Acceptance tests**:
  - `tests/test_ms_ontology_and_dia_physics_1881.py`: frozen enum round-trip coverage for every normalizer, paradigm mapping, DIA window width/tier derivation, `verify_release_dir()` rejection of invalid/stray-empty MS values and paradigm/window-width mismatches, `dia_pasef` vs `dda_pasef` and `dia_search_mode` paired contrasts (both quantitative and presence-only), and doc/schema-dictionary parity.
  - Full `./format.sh`, `./lint.sh`, and `TEST_SH_MAX=1 ./test.sh` green, plus live verified `~/.hitlist/releases/v23` build with 0 split drift vs `v22` (`check_release_split_immutability(v22, v23)`).
- **Status**:
  - [x] Implement `hitlist/release/ms_ontology.py` and re-exports / dead-code removal
  - [x] Bump `SCHEMA_VERSION = 13` and wire `collate.py`, `quantitative_ms.py`, `curation.py`, and curated YAML
  - [x] Add `docs/ms-protocol-ontology.md` + update `parquet_schema_dictionary.yaml`, `docs/index.md`, `README.md`
  - [x] Pass `./format.sh`, `./lint.sh`, and `TEST_SH_MAX=1 ./test.sh` (`5,864` passed)
  - [x] Merged PR `#1882` (`2.253.0`) and verified live `~/.hitlist/releases/v23` (`0` split drift vs `v22`)

## #1859: Genotype Catalog Gaps, Class II Pairing Flags & Engineered Host Lookup (2.245.0)

- **Goal**: Close all three benchmark genotype-catalog gaps for top v18/v19 lines (`GR`, Class II pairing & EBV-LCL backfill, and engineered/monoallelic host lookup for `topiary predict-proteome`).
- **Completed**:
  - [x] `hitlist/data/reference_mhc_genotypes.yaml` + `hitlist/data/cell_lines.yaml`: Added `GR` (`CVCL_C5VZ`, `HLA-A*01:01;A*03:01;B*07:02;B*27:05;C*02:02;C*07:02`, `is_ebv_lcl: true` for Tier-3 GM12878 expression), backfilled complete paired Class II genotypes (`PubMed=31611696`) on `CD165`, `RA957`, `CM467`, `PD42`, and `GD149`, paired primary-source-verified `DQA1` cis heterodimers on `MDA-MB-231` and `SK-MEL-5`, promoted `Expi293F` (`CVCL_D615`, `mhc_null_class_ii: true`) as its own host entry, and added curated published `monoallelic_panel_alleles` on `C1R`, `721.221`, `K562`, `Expi293F`, and `Raji`.
  - [x] `hitlist/mhc_genotypes.py`: Added `is_unpaired_class_ii_beta()`, `split_paired_and_unpaired_alleles()`, `GenotypeMatch.unpaired_class_ii_alleles` / `mhc_null_class_ii` / `monoallelic_host_classes` / `monoallelic_panel_alleles`, opt-in `include_null_hosts=True` and `require_paired_class_ii=True` on `lookup_cell_line_genotype()`, `list_host_monoallelic_panel()`, and `parse_engineered_cell_line()`.
  - [x] Regression tests in `tests/test_genotype_catalog_and_host_lookup_1859.py`.

## #1853, #1854, #1855, #1856, #1857, #1858, #1196 & #1228: MS Integrity, Schema v12 Eligibility/Protein-Group Provenance & Primary-Source Protocol Fixes (2.244.0)

- **Goal**: Resolve every P0/P1 MS integrity defect found in the full-table v18 audit before building v19 (`SCHEMA_VERSION = 12`): eliminate cross-protein pairing in `paired_comparisons` (`#1853`), preserve decoy/excluded/technical-standard/differential-summary eligibility metadata through export (`#1854`), enforce deterministic global `is_primary_precursor` & truthful sample-level `ms_id_evidence` (`#1855`), recover A-375 `mmc2.xlsx` q-value/RT/iRT and biological vs technical replicate structure (`#1856`, `#1228`), separate MaxQuant PEP & fixed cutoffs from `identification_qvalue` (`#1196`), reconcile primary-source DIA/DDA/721.221 annotations (`#1857`), and separate `flow_cytometry` & `maldi_ms` detectors from `lc_ms_ms` (`#1858`).
- **Completed**:
  - [x] `hitlist/release/schema.py`, `hitlist/release/vocab.py`, `hitlist/data/parquet_schema_dictionary.yaml`: Bumped `SCHEMA_VERSION = 12`, added `maldi_ms` detector, `NON_TRAINING_MS_ELIGIBILITY_STATUSES`, 7 additive `MS_PEPTIDES_SCHEMA` columns (`irt_predicted`, `source_measurement_id`, `measured_pool`, `eligibility_status`, `quant_evidence_type`, `quantity_kind`, `protein_group_id`), 2 additive `PAIRED_COMPARISONS_SCHEMA` columns (`protein_group_id`, `quantity_kind`), and `verify_release_dir()` blank-peptide/protein-group invariant.
  - [x] `hitlist/quantitative_ms.py`: Separated MaxQuant PEP into `identification_pep` across Bassani-Sternberg 2016/2017, Pearson 2016, Wahle DDA, and cleared Meurer 2021 fixed cutoff (`#1196`); tagged Biognosys iRT technical standards cleanly without matching `SIRT1` (`#1854`); recovered all A-375 `mmc2.xlsx` precursor metadata, bio vs tech replicates, and `differential_summary` tagging (`#1856`, `#1228`).
  - [x] `hitlist/release/collate.py`, `hitlist/training_export.py`, `hitlist/processing_assays.py`, `hitlist/data/ms_acquisition.yaml`: Keyed protein-group paired comparisons on canonical analyte + unit/scale with duplicate-control refusal (`#1853`), added two-pass global `is_primary_precursor` & order-independent `ms_id_evidence` aggregation (`#1855`), reconciled primary-source protocols for PMIDs `40466865`, `28514659`, `40498839`, `29493099` (`#1857`), and isolated `non_ms` flow-cytometry & `maldi_ms` endpoints from `lc_ms_ms` defaults (`#1858`).
  - [x] Comprehensive regression suite (`tests/test_ms_integrity_1853_1858_1196_1228.py`) + live real-file verification.
- **Next**: Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`, rebase onto merged PR #1860 (`main`), open & merge PR 2 (`2.244.0`).

## #1848: High-Yield MS Immunopeptidomics Vocabularies, Free-Win Repairs & Deep Multi-Modality Curation

- **Goal**: Represent and ingest all 7 high-yield MS immunopeptidomics modalities (FAIMS-DDA/FAIMS-DIA, Orbitrap Astral nDIA, cell-line `dia-PASEF`/`synchro-PASEF`/`slice-PASEF`, charge-boosting derivatization `TMTpro`/`mTRAQ`/`dimethyl`/`TMPP`, hybrid fragmentation `EThcD`/`ETciD`/`UVPD`/`EAD`/`ExCID`, library-free `direct_dia` + DL rescoring `MSBooster`/`TIMS2Rescore`/`Oktoberfest`/`Prosit`/`inSPIRE`, and specialized elution/fractionation protocols `bRP`/`SCX`/`sequential_ip`/`low_input_micro_ip`/`secreted_mhc_ip`/`MAE`).
- **Phase 1 (2.242.0)**:
  - [x] Expand controlled MS vocabularies & normalizers (`hitlist/curation.py`, `hitlist/export.py`, `hitlist/training_export.py`, `hitlist/release/collate.py`) without bumping `SCHEMA_VERSION = 11`: add `orbitrap_astral`/`zenotof` analyzer families, `narrow_window_dia`/`synchro_pasef`/`slice_pasef`/`gpf_dia`/`boxcar`/`plexdia` acquisition schemes, `uvpd`/`ead`/`excid`/`etcid`/`ecd` fragmentation, `tmtpro`/`mtraq`/`dimethyl`/`tmpp`/`sulfo_nhs_acetate` labeling, `acid_elution_ip_brp_fractionated`/`acid_elution_ip_scx_fractionated`/`sequential_ip`/`low_input_micro_ip`/`secreted_mhc_ip` prep protocols, `direct_dia` search mode, and `tims2rescore`/`oktoberfest`/`msbooster`/`inspire`/`inferys`/`iprophet` rescoring methods, with fresh `ms_acquisition.yaml` + `quantitative_ms.yaml` overlay in release collation.
  - [x] Primary-source free-win curation repairs (`hitlist/quantitative_ms.py`, `hitlist/data/quantitative_ms.yaml`, `hitlist/data/ms_acquisition.yaml`): `stopfer_2021_surequant_isomhc` (verified `SK-MEL-5` Class I genotype `CVCL_0527` + `DDA`/`Proteome Discoverer` on discovery arms), `phulphagar_2023_timstof_pasef` (verified concordant `A-375` DRB1 alleles with explicit `partial_subset` completeness + `sequential_ip`/`low_input_micro_ip`), `wahle_2023_imbas_diapasef` (`biofluid_native` + `secreted_mhc_ip` + `timsTOF Ultra`), `tsao_2024_erap_hlae` (`PXD052031`-verified `Orbitrap Eclipse` + `FAIMS -40;-55;-70` + `DDA` + `HCD` + `unalkylated` + `nonclassical`), `a375_2025_erap1_ko_inh` (`direct_dia`), `42228098` (`ZenoTOF 7600+` + `ExCID;CID;EAD` + `msbooster`), plus verified `ms_acquisition.yaml` backfills (`34391888`, `34663921`, `33789985`, `29115832`, `33460454`).
  - [x] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,811` + `30/30` after `rescoring_method` export wiring), and ship Phase 1 PR #1849 (`2.242.0`, merged `16d82bf`).
- **Phase 2a (2.243.0)**:
  - [x] Ingest 5 verified OA cohorts (`1,021,074` rows across `172` samples) covering Orbitrap Astral `narrow_window_dia` (`mhc1_tip_2026_astral_mae` PMID 41571884 / PXD065279 — 299,902 rows, MAE vs W6/32 IP, B2M-KO, directDIA vs DDA; `melanoma_2026_astral_shla` PMID 42901311 / PXD078553 — 98,990 rows, paired tumor mHLA vs plasma sHLA with Table 1 4-digit genotypes), Exploris 480 `FAIMS-DIA` + `Spectronaut 17.6 directDIA` (`uorf_2025_faims_dia` PMID 40866359 / PXD057839 — 469,374 rows across MDA-MB-231, SUM-159PT, U-2 OS ± paclitaxel; `torres_fernandez_2026_h1048_faims_dia` PMID 42711693 / PXD066995 — 101,315 rows on NCI-H1048 ± SMG1i), and cell-line `timsTOF SCP` `dia-PASEF` + `diaTracer` + `TIMS2Rescore` (`willems_2025_diapasef_hela` PMID 41166551 / PXD063560 — 51,493 rows on HeLa ± *Listeria monocytogenes*, RT + IM 1/K0 + bacterial peptide tagging).
  - [x] Fix multi-UniMod colon splitting in `hitlist/peptide_modifications.py` (`Q(UniMod:28)C(UniMod:4)...`) and PEAKS 12.5 position-1 N-terminal acetylation (`A(+42.01)...`), plus add `"infection"` to `processing_assays.PERTURBATION_MODE_VALUES`.
  - [x] Fix Codex review issues `#1850` (include all 7 `_DIA_ACQ_SCHEMES` in paired DIA-vs-DDA comparisons in `collate.py` and `training_export.py`), `#1851` (preserve explicit sample/arm `search_mode` & `rescoring_method` overrides while recovering curated study defaults on omitted/inferred bundle & FragPipe arms and keeping bulk arms separate), and `#1852` (acquisition-agnostic matched `sample_label` & dose-specific `contrast_group_id` on `MB_43`/`MB_46`, deterministic precursor disambiguation, and explicitly scoped cross-pool `elution_or_compartment` median-centered comparisons for `MB_41`/`MB_45` MAE vs IP and `PXD078553` plasma sHLA vs tumor mHLA).
- **Phase 2b (2.244.0)**:
  - [ ] Curate and ingest verified OA cohorts across `EThcD` (`excedion_2025_ethcd_hla` PXD064573), `ZenoTOF` `ZenoSWATH-DIA` + `bRP` (`panc1_2025_zenoswath_brp` PXD054360/PXD054417) + `ExCID` (`zenotof_2026_excid_phospho` PXD070392), `timsTOF SCP` 96-well `low_input_micro_ip` (`impens_2026_micro_ip_timstof` PXD062352, Class I & II), `±5% DMSO` ESI supercharging (`dmso_2026_hla_supercharging` PXD072997, Class I & II), and **HLA Ligand Atlas DIA** (`PMID 40887106` / `PXD024837`, Class I + Class II benign tissues).
- **Phase 3**:
  - [ ] Rebuild `~/.hitlist/quantitative_ms/quantitative_ms.parquet` and build + verify `~/.hitlist/releases/v19` (keeping `v16`/`v17`/`v18` untouched).

## #1841: Audit and Ingest Østerbye 2020 Class II Peptide Microarray as Relative Fluorescence (2.241.0)

- [x] **Audit & mirror verification**: Confirmed zero existing `PMID 32482711` / `PMC7313418` / `zenodo:3978922` / `dryad:10.5061/dryad.tqjq2bvvv` records across Hitlist caches, verified byte-for-byte identical CC0-1.0 SHA-256 hashes across Zenodo & Dryad mirrors (`11,915,110` and `11,915,109` bytes), `191,406` spots per slide (`63,798` unique 13-mers: `63,794` 3x + `4` 6x), `-0001` image-QC invalid-spot sentinel (`22` + `6` spots), and `00000` genuine 8-bit zero (`3` spots on `DRB1*03:01`).
- [x] **Registry, mirror deduplication & parser (`hitlist/data/processing_assays.yaml`, `hitlist/processing_assays.py`)**: Pinned both files with primary Zenodo URLs + Dryad `mirror_urls`, added `resolve_processing_assay_mirror_source()`, mirror fallback in `_download_verified_asset()`, and `parse_osterbye_2020_class2_microarray()` preserving every spot unaggregated with slide/sector/row/col/group/replicate provenance and distinct `observed` / `zero_reported` / `failed_qc` / `missing` states.
- [x] **Release collation & Wendorff split protection (`hitlist/release/schema.py`, `hitlist/release/vocab.py`, `hitlist/release/collate.py`)**: Added `"peptide_microarray"` mechanism, preserved `failed_qc` / `zero_reported` / `missing` semantics in `pmhc_assays.parquet` (`raw_value=-1.0`, `value=None`, `measurement_relation="unavailable"`, `source_category="failed_qc"`), coupled `PMID 32482711` and `PMID 32903714` via `shared_peptide_library_pmids` so shared exact/I-L peptide families cannot leak across splits, and emitted aggregate `peptide_library_split_protections` in `manifest.json`.
- [ ] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`, ship PR (`2.241.0`), rebuild `processing_assays.parquet`, and build + verify `~/.hitlist/releases/v18`.

## #1837, #1838, #1839 (+ #1392, #1352): Reviewed IEDB Bounds, Two-Sided Intervals & Reference Provenance (`SCHEMA_VERSION = 11`, 2.240.0)

- [x] **#1838 (`hitlist/data/binding_interval_curations.yaml`)**: Curate primary-source-verified interval & ordinal panels for PMID 30828331 (Fig 1 Class II & Fig 2 Class I, distinguishing composite `>limit or no dose-dependent response` ordinal categories), PMID 26090577 (Fig S1 3-point assay with unified `ic50` endpoint independent of outcome), PMID 24721533 (Tables 3 & 4, #1352), PMID 9746595 (Fig 3 only, preserving Fig 4A point values), PMID 10430937 Table 4 (`0-50 uM`), and PMID 10540322 Table 2 (`2-4 h` unit-converted interval).
- [x] **#1837 (`hitlist/measurement_operators.py`, `hitlist/release/schema.py`, `hitlist/release/collate.py`, `hitlist/release/release.py`)**: Wire shared operator/interval reconciliation into release collation, bump `SCHEMA_VERSION = 11` with `measurement_relation`, `value_lower`, `value_upper`, `lower_inclusive`, `upper_inclusive`, `raw_value`, `raw_qualifier`, `provider_qualifier`, `operator_review_status`, `operator_review_revision`, `operator_evidence`, `source_category`, convert both interval endpoints together during unit conversion, reject inverted intervals in `verify_release_dir()`, and keep provider-only evidence distinct from source-reviewed evidence while preventing older readers from scoring interval edges as exact points.
- [x] **#1839 (`hitlist/release/schema.py`, `hitlist/release/collate.py`, `hitlist/release/release.py`)**: Preserve `source_reference_id` (original IEDB `reference_iri` even when `pmid` exists) and optional reviewed `protocol_id` (from `binding_assay_protocol_registry.json`, #721/#785) on every `pmhc_assays` row without changing sample identity, obs IDs, or split membership, plus emit aggregate resolution/provenance receipts in `manifest.json`.
- [ ] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`, and ship PR (`2.240.0`).

## #1840: Row-Level Construct/Method Priority in `processing_assays` Collation (2.239.0)

- [x] Replace study-wide `"yeast" in dataset_id.lower()` heuristic in `_stream_processing_assays()` with row-level `_resolve_processing_assay_context()` prioritizing `mhc_construct`, `endpoint`, `assay_method`, `prep_protocol`, `peptide_covalently_tethered`, and `cell_line_name` (fixing Rappazzo soluble FP IC50, Huisman decoupled peptide display, and Morales RMA-S stabilization, and failing closed to `unknown` on uninformative or contradictory rows).
- [x] Verified across all 39 real `processing_assays.parquet` arms and dual-order regression test (`tests/test_v2_phase2.py::test_processing_assays_row_level_preparation_priority_1840`, 33/33 passed).

## #1828 & #1829: Retire `"v2"` Namespace and Intermediate `line_expression` Naming (2.238.0)

- [x] **#1829 (`hitlist/release/`, `hitlist/v2/`, `hitlist/__init__.py`, `hitlist/cli_build.py`)**: Promoted `hitlist/v2/` → `hitlist/release/` with identity-preserving `hitlist/v2/` shims (`hitlist.v2.* is hitlist.release.*`), promoted `build_release()` (with `build_v2_release` alias) and top-level `hitlist.{open_release,build_release,verify_release_dir,HitlistRelease,SCHEMA_VERSION}`, accepted both `"hitlist-release-v2"` and `"hitlist-release"` in `verify_release_dir()`, and retired `"v2"` wording from CLI help.
- [x] **#1828 (`hitlist/builder.py`, `hitlist/cli_build.py`, `hitlist/release/collate.py`)**: Promoted `hitlist.build_expression()` and `hitlist build expression` (keeping `line-expression` alias), added `--expression-path` / `--stream-expression-sources` to `build_release()`, and allowed `_write_expression_table()` to read `expression.parquet` directly or stream registered expression sources without an intermediate `line_expression.parquet` bundle table.
- [ ] Regenerate CLI help snapshot, pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`, rebase onto `main` after PR #1836 merges, and open & merge PR (`2.238.0`).

## #1827: Opt-In Legacy `systemhc_atlas` Scan, Verified Non-IEDB SysteMHC Promotion & `other_assays.parquet` Migration (2.237.0)

- [x] **Opt-in legacy `systemhc_atlas` scan (`hitlist/builder.py`, `hitlist/cli_build.py`)**: Default `include_systemhc_atlas=False` in `_source_paths()`, `build_observations()`, and `build_mhc_bundle()`, with `--include-systemhc-atlas` CLI flag and updated CLI help snapshot.
- [x] **Verified non-IEDB SysteMHC Atlas cohort promotion (`hitlist/data/systemhc_promoted_cohorts.yaml`, `hitlist/data/ms_acquisition.yaml`, `hitlist/data/reference_mhc_genotypes.yaml`, `hitlist/systemhc_atlas.py`, `hitlist/v2/collate.py`)**: Promote 17 verified samples across Mommen 2016 (`SYSMHC00015`, MUTZ-3 matured DC `L243` HLA-DR across `ETD`/`HCD`/`EThcD`), THP-1 `+/- BCG` (`SYSMHC00002`), iRT JY & Fibroblast (`SYSMHC00004`, correcting `HLA-B*15:18` from `PMC4349985`), and `SYSMHC00001` verified cell lines (JY, Jurkat, C1R-B*39:01/B*40:02/B*27:05) — discarding computational `top_allele`/`annotation_score`, preserving `spectral_counts -> n_psms` and `1 - prob -> pep`, attaching full verified haplotypes + per-sample MS acquisition/prep methods, and explicitly excluding the 69-sample 15-mer synthetic Mtb library (`SYSMHC00001_carone_161024_aebersold_switzerland_Mtb_*`).
- [x] **Migrate non-SysteMHC `other_assays.parquet` (`hitlist/v2/collate.py`, `hitlist/v2/schema.py`, `hitlist/v2/vocab.py`)**: Route measured IEDB negative MS rows (`detected=False`, `ms_id_evidence="unobserved"`) -> `mhc_ms_peptides.parquet`, 3D pMHC structures (`pmhc_structure`) + Edman/coelution (`non_ms_ligand_elution`) -> `pmhc_assays.parquet`, and T-cell recognition (`other_cellular_tcell`) -> `receptor_assays.parquet`.
- [x] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`, rebase onto `main` after PR #1835 merges, and open & merge PR (`2.237.0`).

## #1834: Scope-Aware TPM Simplex Floor in `verify_release_dir()` (2.236.0)

- [x] **#1834 (`hitlist/v2/schema.py`, `tests/test_v2_phase2.py`)**: Honor `manifest["expression_sources"][source_id]["denominator_scope"] == "protein_coding_subset_of_full_tpm"` (`200,000..1,150,000` floor) in `_check_expression_profiles()` so HPA v24 `SK-LU-1` (`sum(tpm) = 323,069` across `20,162` protein-coding genes, `pTPM = 999,141`) passes while `full_transcriptome` keeps the strict `500,000..1,150,000` floor and low/inflated matrices still fail.
- [x] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,791 passed, 0 failed`), open & merge PR (`2.236.0`), and build + verify `~/.hitlist/releases/v17` (`SCHEMA_VERSION = 10`, `527.4s`, all live checks green).

## #1830, #1826 & #1831: Fail-Closed Overlap Filtering, Packaged Binding Row IDs & T-Cell Predictor Overlaps (2.235.0)

- [x] **#1830 (`hitlist/v2/release.py`)**: Enforce fail-closed `_loaded_overlap_sources()` checking positive allowlist `status in {"loaded", "bundle_fallback"}` AND `n_unique_peptides > 0` across both `read_table(..., exclude_training_set_overlap=...)` and `audit_internal_affinity_overlap()`.
- [x] **#1826 (`hitlist/binding_sources.py`, `hitlist/export.py`)**: Stamp distinct row-level `assay_iri` (`f"{source_url}#{source_record_id}"`) in `_build_binding_row()` and fall back to `source_record_id` before paper-level `reference_iri` in `generate_training_table()` so multi-row packaged papers (`pmc_open_stability`, `jappe_2020_thermostability`) never collapse onto one identity key.
- [x] **#1831 (`hitlist/data/training_set_overlaps.yaml`, `hitlist/downloads.py`, `hitlist/v2/collate.py`)**: Register T-cell immunogenicity & stability training archives (`deepimmuno`, `spearmint`, `tlimmuno2`, `bigmhc_im`, `prime_2_0`), add `peptide_columns` allowlist filtering (preventing MHC pseudosequence column leakage in TLimmuno2/SPEARMINT), `.zip`/`.tar` `members` filtering (`im_train.csv` vs `im_test.csv` for BigMHC_IM), and `.xlsx` extraction (PRIME 2.0).
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,791 passed, 0 failed`), open & merge PR (`2.235.0`), and build + verify `~/.hitlist/releases/v17`.

## #1818 & #1821: Cell-Line HLA Genotypes, Broad Expression Catalog & Source Metadata Audit (2.233.0)

- [x] **Verified cell-line HLA genotypes (`hitlist/data/reference_mhc_genotypes.yaml`, `hitlist/mhc_genotypes.py`, `hitlist/data/cell_lines.yaml`)**:
  - Expanded from `39` to `1,561` verified cell lines (`1,538` human + `23` inbred-strain murine) + `17` animal strains, preserving all 39 existing curated lines (with 4 IPD-IMGT/DSMZ gold upgrades and `THP-1` subline LOH note), adding all 7 `#1818` benchmark lines + ENCODE `GM12878`, `1,497` clean non-contaminated Cellosaurus 57.0 human lines, and `17` murine benchmark lines.
  - Enforced 100% `mhcgnomes` + `mhcseqs` allele validation (rejecting 21 invalid CLS/legacy alleles and recovering clean partner loci), zero single-study RNA-seq Class II ingestion, `mhc_null_class_i` flagging on `B2M`-null/Class-I-null lines, and 32 contaminated/misidentified exclusions.
- [x] **Whole-cell GM12878 replacement, `#1821` declarative source metadata & 1,838-line expression catalog (`hitlist/data/line_expression/sources.yaml`, `cell_line_catalog.yaml`, `hitlist/downloads.py`, `hitlist/line_expression.py`, `hitlist/builder.py`, `hitlist/v2/schema.py`, `hitlist/v2/collate.py`)**:
  - Replaced mislabeled nucleolus-fraction `ENCSR000CVT` GM12878 CSV with genuine whole-cell poly(A)+ `ENCSR000AEF` (`ENCFF866QJL` + `ENCFF431UBR`, `gm12878_encode_encsr000aef_gene_tpm.csv.gz`, mirrored to `data-assets-v1`).
  - Moved all pipeline/methods metadata declaratively into `sources.yaml` and fixed all 7 `#1821` primary-source metadata bugs (PMIDs, DepMap GENCODE v29 / `protein_coding_subset_of_full_tpm`, EBI Chicken `htseq_irap` / Ensembl 95, EBI Rat `mRatBN7.2` / Ensembl 105, EBI strandedness including `EMTAB5895`).
  - Added O(1) exact-match `cell_line_catalog.yaml` (`1,673` DepMap 24Q4 + `165` non-DepMap HPA v24 = `1,838` human cell lines) and streaming `HPA_v24_cell_line_gene` (`hpa_cell_line`) builder reading strictly raw linear `TPM`.
- [x] **Audit tests, `./develop.sh`, `./format.sh`, `./lint.sh`, and full `./test.sh` (`2.233.0`)**.

## #1814–#1817 & #1783: Mixed-Affinity Routing, Qualifier Provenance, Disposition/Overlap Audits & DM Pairing (2.234.0)

- [x] **#1814**: Fix `_map_binding_endpoint()` mixed-affinity precedence (`affinity_mixed`), stop inventing `purified` assay preparation on mixed benchmark rows (`assay_method=""` in `binding_sources.py` + `unknown` preparation/mechanism/detector/pathway in `collate.py`), add nullable `qualifier_provenance` on `PMHC_ASSAYS_SCHEMA` (`SCHEMA_VERSION = 10`) with legacy schema `<= 9` fallback synthesizing `"unknown"`.
- [x] **#1815**: Add declarative `hitlist/data/netmhciipan43_el_sample_crosswalk.yaml` (all 20 study prefixes / 237 tokens) and streaming local EL reconciliation API (`scan_netmhciipan43_el_positives()`, `reconcile_netmhciipan43_el_with_corpus()` — positive-only, multi-allelic bags intact, open splits only).
- [x] **#1816**: Account for 100% of `netmhciipan43_ba` source records (`129,110` / `128,333` unique pairs) through deduplication and export via aggregate `binding_source_disposition` in `manifest.json` + `HitlistRelease.binding_source_disposition()` (zero protected test leakage; legacy releases return `"unavailable"`).
- [x] **#1817**: Add deterministic `HitlistRelease.audit_internal_affinity_overlap()` and `filter_validation_pmhc_assays()` distinguishing internal Class II train/validation overlap from external predictor `training_set_overlap` exclusions without schema bump.
- [x] **#1783**: Tighten `_build_v2_paired_comparisons` (`dm_editing_kinetics`: `peptide_proforma` in group key, explicit comparator pairing, deterministic ambiguous-control skipping & counting, documented `arm A = +DM`, `arm B = intrinsic`, `log2(A/B)` direction).
- [x] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,789 passed, 0 failed`), open PR (`2.234.0`), merge to `main`, and rebuild + verify local bundle & `~/.hitlist/releases/v16`.

## Source-Paper Curation Correctness Audit & #1783 Class II Stability Expansion (2.232.0)

- [x] **Source-paper curation audit across 28 PMC XMLs & supplementary PDFs (`stability_study_covariates.yaml`, `binding_unit_reviews.yaml`, `binding_sources.yaml`, `ms_acquisition.yaml`, `quantitative_ms.yaml`, `hitlist/binding_sources.py`, `hitlist/v2/collate.py`)**:
  - **Stability & attribution fixes**: Fixed misattributed `pmid_24983460_chaves_2014_dr4_kinetics` → `pmid_24983460_parra_lopez_2014_dr4_kinetics` (+ `catalyst_context: none`), renamed `nguyen_2020_*` → `szeto_2020_*` (`PMC7582474`, Christopher Szeto & Joseph I. Bloom; fixed probe comment to `Alexa Fluor 488-PRFVKQNTLRLAT`), added missing 9th Table 1 `HLA-E*01:03` nanoDSF `Tm` row (`DQDEELVTL = 54.9 °C`) + `salt_mm: 150.0` (`PMC10552778`), backfilled Scally 2013 `assay_ph: 8.0` / `salt_mm: 150.0` (`PMC3832918`), added covalent `(G4S)3` peptide-β-chain tether provenance on Halabi 2021 (`PMC8101999`) routed to `covalent_sct_display` / `single_chain_trimer` in Hitlist v2, and fixed table-level `reported_mhc_construct` inheritance in `load_pmc_open_stability_tables()`.
  - **Unit-QC coverage fixes**: Completed Yin 2012 Table III unit-QC flagging (`18/18` by adding `assay/2008869` and `assay/2008891`), and added Ge 2011 Figure S1 `off_rate` (`1821010, 1821012, 1821014`) + `on_rate` (`1821009, 1821011, 1821013, 1821015`) `3,600x` / `h^-1 -> nM^-1s^-1` unit-QC flags.
  - **MS acquisition & quantitative MS fixes**: Removed leaked Bergseng 2015 fields (`Q Exactive`, `PXD001205`, bogus `C:Carbamidomethyl`) from Álvaro-Benito 2018 (`PMID 29774024`, actually `LTQ Orbitrap Velos`, `PXD008775`, `unalkylated`, `is_match_between_runs: true`); fixed Altenburg 2026 (`PMID 42064070`) MHC-I instrument `Q Exactive` → `Orbitrap Fusion Lumos` + `unalkylated`; verified & populated `alkylation_state`, `fdr_tier`, `is_match_between_runs` / `ms_id_evidence: msms_and_mbr`, and `ms_acquisition.yaml` entries across Pollock 2021 (`alkylated`, TCEP+IAA, 16.2–17.3% Cys), Stopfer 2020 & 2021 (`unalkylated`), Kaur 2023 (`mixed`, 0.2 mM lysis-only IAA), Olsson 2022 (`open_cysteinylation`), Temponeras 2022 (`1%` FDR, MBR enabled), and A-375 2025 (`5%` HLA-I DIA FDR vs `1%` alkylated MBR bulk proteomics); ensured row-level `project_match_between_runs_flag()` runs before study-level YAML defaults in `hitlist/quantitative_ms.py`.
- [x] **#1783 CC-BY 4.0 Class II stability & DM-editing expansion (`hitlist/data/binding_sources.yaml`, `hitlist/v2/collate.py`)**:
  - **Parra-López et al. 2014 (`PMC4077652` Table 2, CC-BY 4.0)**: `4` paired `+1 µM HLA-DM` `HLA-DRB1*04:01` `t_half` rows + `10` paired `±DM Kd` rows (`14` rows, emitting `4` new `HLA-DRB1*04:01` `log2_t_half_ratio` + `5` `log2_kd_ratio` `dm_editing_kinetics` contrasts!).
  - **Ferrante et al. 2008 (`PMC2580030` Table 1A, CC-BY 4.0)**: `12` combinatorial P2/P3/P7/P10-substituted `HA306-318` `+0.3 µM HLA-DM` `HLA-DRB1*01:01` `t_half` rows.
  - **Abualrous et al. 2023 (`PMC10522485` Supp Table 8, CC-BY 4.0)**: `6` `CLIP102-120` equilibrium `KD` rows across `DRB1*01:01`, `DRB1*01:02`, and `αN62A` / `βR71A` double-mutant-cycle variants (verified 36/36 Supp Table 1 + 6/6 Supp Table 8 verbatim against `MOESM1_ESM.pdf`; verified 60/60 Reyes-Vargas 2020 Supp Fig 3 verbatim against `supp_RA119.010645...pdf`).
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,774 passed, 0 failed`), open PR (`2.232.0`), and merge to `main`.

## #1813 & #1805: UTF-8 BOM Predictor Overlap Fix, Streaming Line Expression & MS-Only Bundle Builds (2.231.0)

- [x] **#1813 (`hitlist/v2/collate.py`)**: Strip UTF-8 BOM (`\ufeff`) in `_extract_peptides_from_csv_stream()` and open tabular predictor archives/CSVs with `encoding="utf-8-sig"` in `_load_training_set_peptides()` / `_extract_peptides_mhcflurry_tar()` so `deeptap_2023` loads all `797` unique peptides (up from `490`).
- [x] **#1805 (`hitlist/builder.py`, `hitlist/line_expression.py`, `hitlist/bundle_tables.py`, `hitlist/dataset.py`, `hitlist/observations.py`, `hitlist/cli_build.py`, `docs/model-training.md`)**:
  - Replaced full-table in-memory `build_line_expression()` concatenation + 29M-call Python lambda Ensembl backfill + 14 GB `pd.read_parquet` reload in `build_observations()`/`build_bundle_tables()` with per-source/16-line-batch streaming (`_iter_depmap_csv_batches`, `write_line_expression_index_streaming`), unique-key `pd.factorize` Ensembl backfill (`_map_unique_strings`), and lightweight streaming `(line_key, backend)` summary (`summarize_line_expression_index`).
  - Added documented, independently verifiable MS-only bundle build option (`--no-line-expression` / `include_line_expression=False`) writing an explicitly stamped 0-row `line_expression.parquet` (`omitted: true`), plus standalone `hitlist build line-expression` streaming upgrade without rescanning IEDB/CEDAR.
- [x] Regenerate `tests/data/cli_help_snapshot.txt`, pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,774 passed, 0 failed`), open PR (`2.231.0`), and merge.

## #1790 Phase 1: PTM Chemical Monomer Vocabulary & PROSPECT PTMs iRT Optional v2 Tables (2.230.0)

- [x] **RDKit-verified chemical monomer & PTM vocabulary (`hitlist/data/monomer_chemistry.yaml`, `hitlist/v2/peptide_properties.py`)**:
  - Curated all 20 canonical L-amino acids (residue atomic composition = free AA minus H₂O) + 32 verified UniMod PTM chemistries spanning 100% of `Wilhelmlab/prospect-ptms-irt` (22 UniMod codes) and Hitlist MHC open-cysteine/Trp/acylation/phosphorylation/glycosylation PTMs, including explicit `13C`/`15N` heavy-isotope counts on `TMT6plex`/`TMTpro`, physiological pH 7.4 charge shifts, canonical SMILES, and precomputed RDKit descriptors (Crippen LogP, TPSA, HBD, HBA, heavy atoms, rotatable bonds) with zero runtime RDKit dependency.
- [x] **CC-BY 4.0 PROSPECT PTMs iRT registration & streaming builder (`hitlist/downloads.py`, `hitlist/v2/peptide_properties.py`)**:
  - Registered all 4 SHA-256-pinned HuggingFace Parquet splits (`train` 1,042,693, `val` 299,055, `test` 148,195, `holdout` 45,264 = 1,535,207 rows) as non-bundled `FETCHABLE_DATASETS`.
  - Implemented bounded-RAM streaming `build_peptide_properties_from_prospect()` stripping PROSPECT's empty `[]-`/`-[]` terminals, linking biological-PTM observations strictly within `(split, eval_regime, is_tmt_labeled, peptide)` to median-closest unmodified reference rows (`matched_unmodified_obs_id` + `delta_vs_unmodified` `ΔiRT`), and tagging the 12 unseen rare-PTM chemistries under `eval_regime="zero_shot_ptm_holdout"`.
- [x] **Hitlist v2 optional star-schema integration & verifier guards (`hitlist/v2/schema.py`, `hitlist/v2/release.py`, `hitlist/v2/collate.py`, `hitlist/cli_build.py`)**:
  - Added `monomer_chemistry.parquet` and `peptide_properties.parquet` to `OPTIONAL_TABLES` (preserving `SCHEMA_VERSION = 9` and 100% backward compatibility with lean MHC-only releases), added strict IUPAC formula-mass and within-split/same-TMT self-FK checks in `verify_release_dir()`, added `HitlistRelease.monomer_chemistry` + `HitlistRelease.peptide_properties()` predicate pushdown reader, and wired `--include-monomer-chemistry` / `--prospect-ptms-dir` into `hitlist build release`.
- [x] **Regenerate CLI help snapshot, lint, full `./test.sh`, live 1.535M PROSPECT verification (`1,535,196` rows, `124,820` matched `±PTM` `ΔiRT` pairs, `45,253` zero-shot holdout rows in `16.97s`, `64.5 MB`), and PR (`2.230.0`)**.

## #1808, #1809, #1804 & #1803: v2 Reader Overlap/Iterator Fixes, Backfill Logging & `OPENVAX_DATA_CACHE` Resolution (2.229.0)

- [x] **#1808 (`hitlist/v2/release.py`)**: Detect stored overlap column (`training_set_overlap` vs `external_overlap_flags`) directly from on-disk Parquet schema via generation-guarded `_table_columns()`; fail loudly with `ValueError` instead of silently skipping exclusions when neither column exists; materialize filter/column iterables once across `read_table()`, `_read_ms_table()`, `all_ms_peptides()`, and `structural_registers()`.
- [x] **#1809 (`hitlist/v2/release.py`)**: Remove duplicate `gene_names` filter block in `sample_gene_tpm()` and normalize iterable filter arguments once (accepting lists/tuples/one-shot iterators, rejecting bare strings) across `sample_gene_tpm()`, `sample_transcript_tpm()`, and `sample_protein_abundance()`.
- [x] **#1804 (`hitlist/builder.py`)**: Report blank `gene_name` row count as the denominator in `_fill_gene_names_via_ensembl()`, alongside distinct resolved Ensembl IDs.
- [x] **#1803 (`hitlist/downloads.py`, `hitlist/builder.py`)**: Honor `$OPENVAX_DATA_CACHE/hitlist` in `packaged_or_cached()` without filesystem mutations, and fetch missing externalized `supplementary.yaml` CSVs before pre-build fingerprinting when `fetch_missing_assets=True` (recording `{"missing": True}` offline when `fetch_missing_assets=False`) so cold wheel builds pass pre/post fingerprint verification.
- [x] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` (`5,768 passed, 0 failed`), open PR (`2.229.0`), merge to `main`, and rebase/ship `#1790` (`2.230.0`).

## #1717 / #1716: Post-2024 Monoallelic HLA-DRB1 MS (MSV000094594), MOLT-4/ERAP2i Curation & Predictor Training-Set Overlaps (2.228.0)

- [x] **Lannan & Siegel 2025 (`PMID 40830406`, `PMC12365056`, *Commun Biol* Aug 2025, `MSV000094594` CC0 1.0) monoallelic HLA-DRB1 & matched moDC MAPPs (`hitlist/data/quantitative_ms.yaml`, `hitlist/quantitative_ms.py`, `hitlist/data/ms_acquisition.yaml`, `hitlist/v2/vocab.py`)**:
  - Registered all 7 SHA-256-pinned MassIVE FTPS PEAKS `.protein-peptides.csv` exports spanning 15 true monoallelic `HLA-DRA*01:01/DRB1*XX:YY` Raji-1E6/17g10 B-cell lines (CRISPR-KO of endogenous `DRB1*03:01`, `DRB1*10:01`, `DRB3*02:02`) across 7 therapeutic antibodies (incl. 1/10/100 µg/mL bococizumab titration), plus 10 matched 4-digit genotyped human moDC donors (`L243` DR-only vs `Tu39` pan-HLA-II from `MOESM2_ESM.pdf` Supp Table 3).
  - Implemented `parse_lannan_2025_monoallelic_hladr()` with exact PEAKS PTM → ProForma 2.0 conversion (preserving `C[Cysteinyl]`, `C[Glutathione]`, `C[Trioxidation]`, `C[Dioxidation]`, `C[Dehydro]`, `W[Trp->Kynurenin]`, `W[Trp->Hydroxykynurenin]`, `Q[Gln->pyro-Glu]`, `E[Glu->pyro-Glu]`, `N/Q[Deamidated]`, `M/W/H/C[Oxidation]`), homolog protein-group deduplication (`Top=True` / human prioritized), angiotensin I filter-passivation spike-in exclusion, `Source File`-anchored RT/charge, and `open_cysteinylation` / `EThcD` / `Orbitrap Fusion Lumos` acquisition curation.
- [x] **ERAP2i (`temponeras_2022_erap2i`) & `MOLT-4` metadata upgrades (`hitlist/data/cell_lines.yaml`, `hitlist/data/line_expression_anchors.yaml`, `hitlist/data/ms_acquisition.yaml`, `hitlist/data/quantitative_ms.yaml`)**:
  - Added `MOLT-3` (`ACH-000964`, DepMap 24Q4 gene + transcript RNA-seq) and same-patient T-ALL sibling `MOLT-4` (`ACH-001127`, `CVCL_0013`, resolving to `MOLT3` at Tier 2 rather than healthy GTEx Whole Blood), and curated `PMID 35163832` (`PXD029895`) as `unalkylated` (`none`/`none`, `Q Exactive HF-X`, `HCD`).
- [x] **External predictor `training_set_overlap` pinning & expansion (`hitlist/data/training_set_overlaps.yaml`, `hitlist/downloads.py`, `hitlist/v2/collate.py`)**:
  - Pinned verified `netmhcpan_4_2` archive size & SHA-256 (`269,075,958` bytes).
  - Added `tlstab_2024` (`KavrakiLab/TL-MHC`, `4,445` unique peptides), `tlimm_2024` (`KavrakiLab/TL-MHC`, `8,756` unique peptides), and multi-file `deeptap_2023` (`zjupgx/DeepTAP` Apache-2.0 classification + regression union = `797` unique peptides via `additional_sources` support in `_TrainingSetOverlapIndex`).
- [x] **Lint, tests, PR (`2.228.0`), merge to `main`, and local `v16` refresh**.

## #1802: Cross-Repo Biophysical Abundance & Translation-Efficiency Vocabulary Alignment (2.227.0)

- [x] **Canonical vocabulary constants & transform validator (`hitlist/v2/schema.py`, `hitlist/v2/vocab.py`, `hitlist/v2/__init__.py`)**:
  - Expanded `EXPRESSION_MODALITY_VALUES` (`rna_gene`, `rna_transcript`, `translation_efficiency`, `protein_synthesis_rate`, `bulk_protein`), `BIOPHYSICAL_QUANTITY_VALUES`, and `EXPRESSION_QUANTITY_TYPE_VALUES` with explicit scale-prefixed translation-efficiency names (`ln_translation_efficiency_residual`, `ln_translation_efficiency`, `log2_translation_efficiency`, `translation_rate`, `linear_mean_ribosome_load` — rejecting abbreviated `te`), turnover-free synthesis rates (`protein_synthesis_rate`, `relative_protein_synthesis_rate`), and steady-state MS proteomics (`protein_abundance`, `protein_log2_intensity`, `protein_ppm`).
  - Added `TRANSLATION_EFFICIENCY_SPECS`, `validate_translation_efficiency_quantity_type()`, and `translation_efficiency_to_multiplier()` enforcing exact biophysical conversions (never exponentiating `linear_mean_ribosome_load`, rejecting `alpha != 1.0` on uncalibrated residuals/linear rates, preserving `NaN != 0.0`).
- [x] **Strict `verify_release_dir()` modality/unit segregation & manifest provenance (`hitlist/v2/schema.py`, `hitlist/line_expression.py`, `hitlist/v2/collate.py`)**:
  - Enforced strict modality ↔ `quantity_type` ↔ column segregation in `_check_expression_profiles()` (RNA never carries `protein_abundance` / `protein_synthesis_rate`; `bulk_protein` never carries `tpm`; `protein_log2_intensity`/`protein_ppm` NULL on non-`bulk_protein`; non-negative bounds on linear rates/abundances; per-transcript key deduplication for `translation_efficiency`/`protein_synthesis_rate`).
  - Stamped `biophysical_quantity` (`mrna_abundance` vs `protein_abundance`) onto `manifest["expression_sources"]`.
- [x] **First-class Hitlist v2 RNA / synthesis-rate / proteomics joins (`hitlist/v2/release.py`)**:
  - Added predicate-pushdown `sample_gene_tpm()` (`gene_tpm`), `sample_transcript_tpm()` (`transcript_tpm`), `sample_protein_abundance()` (`protein_abundance` / `protein_log2_intensity` / `protein_ppm` strictly from `bulk_protein`), and `peptide_expression_features()` (`peptide_tpm`, `gene_tpm`, `protein_synthesis_rate`, `relative_protein_synthesis_rate`, and steady-state `protein_abundance`, preserving `NaN != 0.0`).
- [x] **Schema dictionary & docs (`hitlist/data/parquet_schema_dictionary.yaml`, `docs/model-training.md`)**:
  - Codified `abundance_vocabulary_1802` boundary, canonical field specs, and distinct-role rule.
- [x] **Fixed chicken `ENSGALG...` vs human `ENSG0...` prefix collision across expression & bulk_protein backfill**:
  - Replaced `startswith("ENSG")` with `^ENSG[0-9]` in `hitlist/v2/collate.py`, `hitlist/line_expression.py`, `hitlist/builder.py`, and `hitlist/training_corpus.py`, and prioritized primary-assembly human sources in `_write_expression_table()` so chicken orthologs and alt-haplotype scaffolds no longer wipe 72% of human `bulk_protein` `gene_id`s.
- [x] **Tests, version bump (`2.227.0`), `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh` & PR**:
  - Verified live `v16` smoke test (`0.80s` over `35.5M` expression rows; `100/100` `transcript_isoform_sum` `peptide_tpm`, `98/100` `Bekker-Jensen_2017` `protein_log2_intensity`).
  - Added 3 comprehensive test suites in `tests/test_v2_phase2.py` (all transforms, modality/column verifier guards, `sample_*` / `peptide_expression_features` joins, chicken `ENSGALG` non-collision).

## #1788: Offload Paper-Derived CSV Data Assets to `data-assets-v1` & Slim PyPI Wheel/Sdist (2.226.0)

- [x] **Audit wheel/sdist byte budget & every direct data loader**:
  - Measured pre-slimming distribution size (`18.06 MB` wheel + `19.36 MB` sdist = `37.41 MB`), identifying `~15.1 MB` of paper-derived `.csv`/`.csv.gz` assets across `supplementary/`, `peptide_attributions/`, and `line_expression/`.
  - Audited every Python loader reading those directories (`curation._asset_path`, `supplement.scan_supplementary`, `line_expression`, `quantitative_ms`, `ms_capture`, `ms_predictions`, `builder._source_fingerprints`).
- [x] **Mirror 32 new paper-derived assets to GitHub `data-assets-v1` & sync packaging metadata**:
  - Uploaded all 32 newly offloaded assets to `data-assets-v1` alongside the 26 already mirrored (58 total `bundled: false` entries in `hitlist/data/data_assets.yaml`), keeping tiny metadata tables (`< 50 KB` CSVs, `ensembl_gene_id_symbol.csv`, `structural_pmhc_registers.csv.gz`, and all YAML/JSON configs) bundled.
  - Added all 58 exclusions identically in `pyproject.toml` `[tool.setuptools.exclude-package-data]` and `MANIFEST.in`.
- [x] **Wire `packaged_or_fetched()` / `packaged_or_cached()` fallbacks & offline-exact fingerprinting**:
  - `hitlist/line_expression.py`: resolve missing packaged TPM CSVs via `packaged_or_fetched()` in `_load_packaged_union()` and fold pinned `data_assets.yaml` SHA-256 digests into `packaged_line_expression_fingerprint()` when absent/uncached so offline wheel installs produce bit-for-bit identical index stamps.
  - `hitlist/ms_capture.py`, `hitlist/ms_predictions.py`, `hitlist/quantitative_ms.py`, `hitlist/builder.py`: resolve externalized supplementary tables via `packaged_or_fetched()` / `packaged_or_cached()`.
- [x] **Build & verify slimmed wheel + sdist (`< 8 MB` combined), clean-wheel smoke test, `./develop.sh`, `./format.sh`, `./lint.sh`, full `./test.sh`**:
  - Measured `hitlist-2.226.0`: wheel **`2.90 MB`** (`3,036,993` bytes) + sdist **`4.16 MB`** (`4,360,873` bytes) = **`7.06 MB`** combined (down 81.1% from `37.41 MB`, fitting inside PyPI's remaining `~9 MB` project quota!).
  - Verified `scripts/check_distribution_license.py`, `twine check`, isolated offline wheel smoke test (bit-for-bit identical `packaged_line_expression_fingerprint()`), and live GitHub `data-assets-v1` mirror fetches + `quantitative_ms` wheel fallback.
  - Run full `./test.sh`, open stacked PR (`2.226.0`), merge stack cleanly to `main`, run clean-`main` `Release build`, and deploy `hitlist==2.226.0` to PyPI.

## SCHEMA_VERSION = 9: Rename `external_overlap_flags` → `training_set_overlap` & Add Versioned Predictor Training Sets (2.225.0)

- [x] **YAML-driven training-set overlap registry (`hitlist/data/training_set_overlaps.yaml`, `hitlist/downloads.py`)**:
  - Declared canonical, flat per-version predictor flags (no sub-head splits):
    - Class I MHCflurry: `mhcflurry_1`, `mhcflurry_2_0`, `mhcflurry_2_3`
    - Class I NetMHCpan: `netmhcpan_4_0`, `netmhcpan_4_1`, `netmhcpan_4_2`
    - Class II NetMHCIIpan: `netmhciipan_4_0`, `netmhciipan_4_1`, `netmhciipan_4_2`, `netmhciipan_4_3`
    - Stability & other predictors / legacy benchmark: `netmhcstabpan_1_0`, `hlapollo`, `mhcprime`, `kim2014`
  - Registered directly fetchable training archives in `hitlist/downloads.py` (`FETCHABLE_DATASETS`) with verified URLs, byte sizes, and checksums (fixed the broken 404 `hlapollo_mhcdb` URL to Zenodo `7951718` `dbData-corrected-cancer-type.csv` and removed the broken 404 `mhcprime_ms_train` GitHub URL in favor of documented cache/CLI discovery).
  - Added `actions/cache@v6` + `push: branches: [main]` to `.github/workflows/netmhcstabpan-stability.yml` for [#1799](https://github.com/pirl-unc/hitlist/issues/1799).
- [x] **Rename `external_overlap_flags` → `training_set_overlap` across Hitlist v2 (`hitlist/v2/schema.py`, `hitlist/v2/release.py`, `hitlist/v2/collate.py`, `hitlist/cli_build.py`)**:
  - Bumped `SCHEMA_VERSION = 9` in `hitlist/v2/schema.py`, renamed `_COMMON_OBS_FIELDS` column `external_overlap_flags` → `training_set_overlap`, and preserved in-place upgrade from verified `schema_version` 1..8 directories.
  - Upgraded `HitlistRelease.read_table()` and all modality readers in `hitlist/v2/release.py` with `exclude_training_set_overlap` (retaining `exclude_overlap_flags` as a backward-compatible alias).
  - Replaced `_BenchmarkOverlapIndex` with YAML-driven `_TrainingSetOverlapIndex` in `hitlist/v2/collate.py`:
    - Parses BA/stability files with ALL experimental rows (positives & measured negatives).
    - Parses EL/MS/processing files (`c00*_el`, `processing_predictor_*_train_data.csv.bz2`, `ms_train_data.csv.gz`) strictly POSITIVE-ONLY (`label > 0` / `hit == 1`), excluding synthetic random proteome negatives (`6,915,338` decoys excluded on `netmhciipan_4_3`).
    - Filters multi-class curated archives (like MHCflurry 2.0 `ms.by_pmid.csv.bz2`) by `required_mhc_class` (`"I"` / `"II"`) when `mhc_class` is present.
    - Parses `NetMHCpan-4.2` `c00*_iedb` / `c00*_cedar` fine-tuning partitions alongside `c00*_ba` and positive `c00*_el`.
    - Auto-discovers cached archives across `data_dir()` and `data_dir() / "training_set_overlap"`, accepts repeatable `--training-set-overlap NAME=PATH` on `hitlist build release`, and records loaded vs not-fetched predictor provenance + unique peptide counts in `manifest["training_set_overlap_sources"]`.
- [x] **Tests, version bump (`2.225.0`), verification, live `v16` rebuild & stacked PR**:
  - Updated existing v2/release-integrity tests and added `test_v2_training_set_overlap_registry_parsers_and_decoy_exclusion` (incl. Class II allele + >15mer filtering on MHCflurry).
  - Bumped `hitlist/version.py` → `2.225.0`, regenerated `tests/data/cli_help_snapshot.txt`, verified `./develop.sh`, `./format.sh`, `./lint.sh`, and full `./test.sh` (`5,753 passed, 0 failed`, `86%` coverage).
  - Rebuilt & verified `~/.hitlist/releases/v16` (`SCHEMA_VERSION = 9`, `7` live predictor sets loaded: `hlapollo=305,643`, `kim2014=42,507`, `mhcflurry_1=255,774`, `mhcflurry_2_0=427,020`, `mhcflurry_2_3=560,613`, `netmhciipan_4_3=299,287`, `netmhcstabpan_1_0=5,633`; Presto `_open_v2_release` verified).

## #1783: MHC Class II Stability Expansion, Biophysical Covariate Fidelity & Paired HLA-DM Contrasts (2.224.0)

- [x] **Fix comparator-arm expansion bug & extend comparator contracts (`hitlist/binding_sources.py`, `hitlist/data/binding_sources.yaml`, `hitlist/builder.py`)**:
  - Fix the `NaN`-truthiness collision (`"nan:hla_dm_arm"`) in `expand_stability_comparator_arms()` so all `87/87` Yin 2012 (`PMID 22966084`) Table II `+1.0 uM HLA-DM` half-lives emit cleanly with unique IDs instead of dropping `86/87`.
  - Extend `expand_stability_comparator_arms()` to support arbitrary comparator arm types (HLA-DM catalytic arms and endosomal/neutral pH arms with explicit unit conversion), adding verified IEDB comment-embedded Class II comparator arms: `PMID 25413013` (`2` `+HLA-DM` DR1 pairs), `PMID 15766274` (`7` `pH 5.5` DQ2.5 pairs alongside `pH 7.3`), and `PMID 16464085` (`3` `pH 7.3` DQ2.5 pairs alongside `pH 5.5`).
  - Remove the accidental `if "jappe_2020_thermostability" in paths:` gate on bundled `load_pmc_open_stability_tables()` in `hitlist/builder.py`, fingerprint `binding_sources.yaml` in `_source_fingerprints()`, and support per-row `is_mutant_mhc`, `reported_mhc_construct`, `catalyst_context`, `catalyst_conc_um`, `assay_ph`, `assay_temperature_c`, `salt_mm`, `response_measured`, and `measurement_units` in `load_pmc_open_stability_tables()`.
- [x] **Curate verified CC-BY 4.0 primary-source Class II stability tables (`hitlist/data/binding_sources.yaml`, `hitlist/data/stability_study_covariates.yaml`, `hitlist/data/binding_unit_reviews.yaml`, `hitlist/stability_context.py`)**:
  - **Abualrous, Wieczorek, Freund et al. 2023** (`PMID 37142807`, `PMC10522485`, *Nat Chem Biol*, CC-BY 4.0, Supp Table 1): `12` natural `HLA-DRB1` allotypes × `CLIP102-120` (`KPVSKMRMATPLLMQALPM`) DSF `Tm` (pH 5.8), `12` intrinsic `-HLA-DM` `k_off` (pH 5.2, 37 °C, `min^-1`), and `12` paired `+0.15 uM HLA-DM` `k_off` (`36` rows).
  - **Reyes-Vargas, Barker, Zhou, He, Jensen 2020** (`PMID 31969393`, `PMC7062162`, *J Biol Chem*, CC-BY 4.0, Supp Fig 3): `30` HLA-DR1 complexes (`24` WT + `6` H-bond mutants `H81A`/`W61A`/`N82A`/`W61A N82A`) intrinsic `k_in` (`-HLA-DM`) + saturating `+HLA-DM` `k_cat` `k_off` (`1/s`, pH 5.0, 37 °C, 150 mM NaCl; `60` rows).
  - **Nguyen, Rossjohn, Gras et al. 2020** (`PMID 32992915`, `PMC7582474`, *Int J Mol Sci*, CC-BY 4.0, Tables 2 & 3): `HLA-DRB1*01:01` and `HLA-DRB1*11:01` bound to HIV Gag `RQ13` (`RFYKTLRAEQASQ`) DSF `Tm` (`pH 8.0`, `150 mM NaCl`; `2` rows) and paired `+/- 0.02 uM HLA-DM` `IC50` (`pH 5.4`, `37 °C`; `4` rows).
  - **Halabi, Kaufman et al. 2021** (`PMID 33901176`, `PMC8101999`, *PLoS Biol*, CC-BY 4.0): `3` chicken Class II (`Gaga-BLB2*02:01`) SYPRO Orange DSF `Tm` values (`pH 8.0`).
  - Backfill verified primary-Methods covariates in `stability_study_covariates.yaml` for `PMID 27827392` (`assay_ph: 5.8`), `PMID 25002586` (Yin 2014: `pH 5.5`, `37 °C`, `catalyst_context: none`), `PMID 15766274` (`primary pH 7.3`), `PMID 16464085` (`primary pH 5.5`), guard `"absence or presence of HLA-DM"` as `ambiguous_both_arms` in `stability_context.py`, and flag `PMID 25413013` `assay/3134885` (`108,000 min` vs `180 hrs = 10,800 min` 10× IEDB transcription typo) in `binding_unit_reviews.yaml`.
- [x] **Upgrade Hitlist v2 biophysical fidelity, QC propagation, and paired `dm_editing_kinetics` contrasts (`hitlist/v2/collate.py`, `hitlist/v2/schema.py`, `hitlist/model_training.py`)**:
  - Apply `review_binding_targets()` and `review_binding_units()` inside `_stream_binding_to_pmhc()`: route `PMID 22394599` (148 quantitative + 20 binary inverted-sign ProImmune REVEAL association on-rate half-times) to `endpoint="t_half_association"` and `PMID 22737070` (6 TCR pentamer avidity decay rows) to `endpoint="tcr_multimer_decay_t_half"`, and propagate `binding_unit_reviews.yaml` QC flags to `pmhc_assays.unit_review_status` (`2,911` `unit_suspect_hours_as_minutes`, `16` `unit_suspect_header_vs_deposit_conflict`, `12` `unit_suspect_rate_scale_conflict`, `6` `non_pmhc_stability_target_excluded`, `1` `unit_suspect_10x_scale_conflict`).
  - Standardize `k_off` units (`min^-1` / `h^-1` → `1/s`) and map `sds dimer stability` / `sds stability` cleanly to distinct `endpoint="sds_dimer_stability"` (never merged into `t_half` or `tm`).
  - Propagate verified biophysical covariates (`ph`, `temperature_c`, `incubation_time_min`, `active_machinery`, `absent_machinery`) from `attach_physical_assay_covariates(..., is_stability=True)` onto `v2/samples.parquet` (including them in `skey` so `+HLA-DM` vs `-HLA-DM` and distinct pH/T arms get separate `sample_id`s).
  - Emit `131` paired biophysical `+HLA-DM` vs `-HLA-DM` contrasts (Yin 2012 Table II `87` `log2_t_half_ratio`, Abualrous 2023 `12` `log2_k_off_ratio`, Reyes-Vargas 2020 `30` `log2_k_off_ratio` in held-out `test`, Nguyen 2020 `2` `log2_ic50_ratio`) into `v2/paired_comparisons.parquet` under distinct `comparison_type="dm_editing_kinetics"` (`perturbation_target="HLA-DM"`) with explicit physical `delta_unit` so opposite-sign `k_off` / `ic50` ratios never collide with cellular MS `dm_editing`.
- [x] **Unit tests, version bump (`2.224.0`), full verification, live bundle + `v16` rebuild & PR**:
  - Added regression tests for the `nan:hla_dm_arm` fix, all new CC-BY Class II stability tables (`117` rows), `t_half_association` / `unit_review_status` routing, `sds_dimer_stability` isolation, `v2/samples.parquet` biophysical covariate propagation, `"absence or presence of HLA-DM"` guard, and `dm_editing_kinetics` paired comparisons.
  - Bumped `hitlist/version.py` → `2.224.0`, verified `./develop.sh`, `./format.sh`, `./lint.sh` (`ruff` + `ty`), and full `./test.sh` (`5,750 passed, 0 failed`, 86% coverage).
  - Refreshed `binding.parquet` (`1,036,943` rows: `+98` recovered IEDB comparator arms + `+105` CC-BY Class II rows) and rebuilt & verified `~/.hitlist/releases/v16` (`42,832` samples, `885` MHC molecules incl. 4 DR1 H-bond mutants + chicken `Gaga-BLB2*02:01`, `1,916,975` pMHC rows with `168` `PMID 22394599` rows cleanly routed to `t_half_association` and `2,946` non-verified `unit_review_status` QC flags propagated, and `131` `dm_editing_kinetics` pairs: `87` `log2_t_half_ratio`, `42` `log2_k_off_ratio`, `2` `log2_ic50_ratio`).

## SCHEMA_VERSION = 8: Cysteine Chemistry (#1792/#1793), Stratified MS-Physics Splits (#1794), PDB Structural Registers (#1795) & Proteome Flanking Push (2.223.0)

- [x] **Cysteine chemistry curation & reduction/timing schema (`#1792`, `#1793`)**:
  - Add `ms_reduction_reagent` (`tcep`/`dtt`/`none`/`unknown`, `""` on non-MS) and `ms_alkylation_timing` (`post_elution`/`lysis_only`/`none`/`unknown`, `""` on non-MS) to `hitlist/curation.py`, `hitlist/v2/schema.py` (`SCHEMA_VERSION = 8`), and `hitlist/v2/collate.py`.
  - Curate primary-Methods-verified cysteine chemistry in `hitlist/data/ms_acquisition.yaml` across 18 audited high-volume studies (`shapiro_2025_hap1` `40113210` `lysis_only` IAA without reduction, `sarkizova_2020` `31844290`, `strazar_2023` `37301199`, `phulphagar_2023` `37142057`, `olsson_2022` `35085787` `open_cysteinylation`, `wahle_2023` `38043703`, `gomez_zepeda_2024` `38480730`, plus 9 verified `unalkylated` cohorts `33858848`, `35239002`, `39827205`, `29557506`, `36185575`, `32488085`, `37978195`, `27869121`, `31154438`).
  - Isolate `mhc_elution` curated chemistry from matched `bulk_shotgun` tryptic whole-proteome arms and add per-sample observed-PTM (`C[Carbamidomethyl]` vs `C[Cysteinyl]`) refinement for `mixed`/`unknown` `mhc_elution` samples in `SampleRegistry.finalize_table()`.
- [x] **Stratified MS-physics splits (`#1794`)**:
  - Stratify lineage-connected sample components in `SampleRegistry.finalize_table()` across `rt_im`, `rt_only`, and `default`, protecting the largest component per physics stratum in `train` while guaranteeing unseen-study `retention_time_min` and `ion_mobility_inv_k0` coverage in both `validation` and `test` with zero lineage leakage.
- [x] **First-class experimental PDB structural registers (`#1795`)**:
  - Add `scripts/build_structural_pmhc_registers.py` and packaged CC0 1.0 `hitlist/data/structural_pmhc_registers.csv.gz` (668 deduplicated `<= 3.5 Å` Class I & Class II experimental PDB complexes with IMGT-anchored 3D pocket verification, `100%` agreement with Presto's `crystal-registers-v41`, `HLA-`/`H2-` priority & beta-matched species tie-breaking, and verified zero I/L-collapsed `peptide`/`core_9mer` split overlap).
  - Add `STRUCTURAL_REGISTERS_SCHEMA` (`structural_registers.parquet`), `_check_structural_registers()` verifier, `HitlistRelease.structural_registers()`, and automatic ingestion in `build_v2_release()`.
- [x] **External-overlap registry (`#1716`, `#1792`) & proteome flanking push**:
  - Register `hlapollo_mhcdb` (Zenodo 7951717), `mhcprime_ms_train` (`ntranoslab/MHCPrime`), and 2026 UniProt human/mouse/rat FASTAs (`uniprot_human_reference`, `uniprot_mouse_reference`, `uniprot_rat_reference`) in `hitlist/downloads.py` and wire `.tar.gz`/`.zip`/`.csv`/`.tsv`/`.parquet` overlap scanning into `_BenchmarkOverlapIndex`.
  - Expand `all_translated` (`is_default_background=False`) to mouse & rat Ensembl, load registered UniProt 2026 human/mouse/rat proteomes (`is_default_background=False`), and add honestly species-labeled `Bos taurus` FBS fallback mapping for still-unmapped `Homo sapiens` peptides.
- [x] **Unified staged `ahocorasick-rs` peptide mapping across v1 & v2 (`hitlist/v2/proteome_mapper.py`, `hitlist/proteome.py`)**:
  - Upgrade `map_peptides_fast()` to default 2-stage canonical (`is_default_background=True`) → supplementary rescue (`is_default_background=False` only for unmapped peptides) + optional Stage 3 `cross_species_fallbacks` (e.g. `Bos taurus` FBS), plus `rescue_unmapped_peptides_from_supplementary()` streaming Ensembl `.pep.all.fa.gz` and UniProt 2026 FASTAs so `proteins.parquet` retains only matching supplementary proteins.
  - Upgrade `ProteomeIndex.map_peptides()` to the same multi-threaded `ahocorasick-rs` `ContiguousNFA` engine with automatic Swiss-Prot/primary → TrEMBL (`tr|`) fallback (`trembl_fallback_only=True`).
- [x] **Rebuilt & forensically audited `~/.hitlist/releases/v16` at `SCHEMA_VERSION = 8` (`hitlist 2.223.0`, `1,261.5 MB`)**:
  - `#1792`/`#1793`: `unalkylated` jumped `0.89%` (1 study) → `19.51%` (`2.80M` rows, `1,275` samples, `9` studies, `0.52%` Cys); `open_cysteinylation` `19.80%` (`2.84M`, `3.90%` Cys; verified `none`/`none` `4.71%` Cys); `alkylated` (`lysis_only`/`none`) `19.97%` (`2.87M`, `2.26%` Cys); `Shapiro 2025` `mhc_elution` (`lysis_only`) cleanly isolated from `bulk_shotgun` (`unknown`); `Presto` `HitlistMSProtocolNormalizer` auto-retired (`0` remapped rows across `2.14M` val rows) and `46/46` `_SAMPLE_JOIN_COLS` intact.
  - `#1794`: `validation` has `806,965` RT + `558,387` TIMS `1/K0` rows (`pmid:37142057`, `pmid:39827205`); `test` has `310,537` RT + `111,836` TIMS `1/K0` rows (`pmid:36185575`, `pmid:37978195`); `train` has `2,121,585` RT + `882,393` IM rows; `0` PMIDs span >1 split.
  - `#1795`: `structural_registers.parquet` ships `668` verified PDB complexes (`581/668 = 87.0%` linked by `mhc_id`, Class I `315/70/71`, Class II `148/32/32`, `0` Gorilla false hits, `0` I/L-collapsed split leakage).
  - Flanking mapping coverage rose to `98.01%` (`Homo sapiens` `98.26%`, `+21,229` supplementary + `+5,793` `Bos taurus` FBS unique peptides) while canonical human `is_default_background=True` stayed strictly `77,789`.
- [x] Passed `./format.sh`, `./lint.sh` (`ruff` + `ty`), and full `./test.sh` (`5,748 passed, 0 failed`, 86% coverage); committed & pushed `feat/v2-schema-v8-alkylation-physics-crystals-proteomes` (`2.223.0`).

## SCHEMA_VERSION = 7: Controlled Sample Vocabularies, Hardened Expression Units/Manifest & Multi-Vertebrate Support (2.222.0)

- [x] **Controlled single-source-of-truth vocabularies (`hitlist/v2/vocab.py`, `hitlist/v2/schema.py`, `hitlist/v2/collate.py`)**:
  - Canonicalize `samples.dataset_id` (`IEDB` -> `iedb`, `VDJdb` -> `vdjdb`), `samples.mhc_class` (`MHCI`/`MHCII` -> `I`/`II`), `samples.source_tissue` -> canonical snake_case `ANATOMICAL_TISSUE_VALUES` + paired `samples.organ_system` (`ORGAN_SYSTEM_VALUES`), `samples.disease_category` (`DISEASE_CATEGORY_VALUES` incl. `infectious_fungal` separate from `infectious_parasitic`), `samples.perturbation_mode` (Presto-native `none`/`knockout`/`knockdown`/`overexpression`/`transfection`/`cytokine`/`inhibitor`/`drug`/`infection_or_antigen_pulse`/`allotype_variant`/`other`), `samples.digestion_enzyme`, `samples.capture_clone` (merging ATCC hybridoma aliases `HB-95->W6/32`, `HB-55->L243`, `HB-145->IVA12`, `Tü39->Tu39`) + inferred `samples.mhc_capture_locus` (`HLA-I/II`, `H2-I/II`, `SLA-I`, `BoLA-I/II`), `samples.assay_mechanism`, and `samples.assay_detector`.
  - Drop dead source-origin-specific prose columns `fractionation` & `n_fractions` from `SAMPLES_SCHEMA` (verified unused by Presto).
  - Exclude `in_silico` model predictions (e.g. `marijt_2018_teipp_panel` NetMHC predicted IC50 rows) from experimental v2 fact tables.
- [x] **Hardened expression representation & manifest metadata (`hitlist/v2/schema.py`, `hitlist/line_expression.py`, `hitlist/v2/collate.py`)**:
  - Add `quantity_type: string` (`tpm`, `ptpm`, `ntpm`, `sc_ntpm`, `sc_cpm`, `fpkm`, `cpm`, `raw_counts`, `normalized_counts`, `protein_log2_intensity`, `protein_ppm`) and `value: float32` to `EXPRESSION_SCHEMA`, tagging `DepMap_24Q4_gene` / `DepMap_24Q4_HAP1_gene` honestly as `ptpm` and enforcing `tpm`/`log2_tpm` strictly NULL for non-TPM units in `verify_release_dir()`.
  - Emit structured per-`source_id` `manifest["expression_sources"]` (species, backend, modality, assay_type, quantity_type, native_transform, denominator_scope, quantifier, library_prep, strandedness, genome_build, reference_annotation, aggregation, pmid, reference, license) and verify completeness in `verify_release_dir()`.
- [x] **Generalized multi-species expression & proteome flanking (`hitlist/downloads.py`, `hitlist/data/line_expression/sources.yaml`, `hitlist/line_expression.py`, `hitlist/builder.py`, `hitlist/v2/proteome_mapper.py`, `hitlist/v2/collate.py`)**:
  - Generalize `reference_rnaseq` (`<Binomial>:<organ>`) across `Mus musculus`, `Bos taurus` (`E-MTAB-2798` gene+transcript), `Gallus gallus` (`E-MTAB-2797` gene), `Rattus norvegicus` (`E-GEOD-53960` Rat BodyMap adult sex-averaged gene), and `Sus scrofa` (`E-MTAB-5895` adult gene+transcript) with generalized prefix-verified cross-species guards (while preserving legacy `Mouse:*` / `mouse_rnaseq` compatibility).
  - Add `ProteomeSourceSpec.include_all_translated` (using `transcript.protein_id` so NMD/IG/TR/pseudogene translated sequences are captured) and expand default supplementary proteomes (`is_default_background=False`) to local Ensembl `75`/`112`/`115` all-translated, cached vertebrate UniProt FASTAs (`~/.hitlist/proteomes/*.fasta`), IPD-IMGT/HLA (`hla_prot.fasta`), and UniProt human reference FASTA.
- [x] **Unit tests & lint**: Bump `hitlist/version.py` -> `2.222.0`, update & expand `tests/test_v2_phase1.py`, `tests/test_v2_phase2.py`, and `tests/test_line_expression.py` (`142/142` targeted tests + `ruff` + `ty` green).
- [x] **Verification & v16 release**: Rebuilt `line_expression.parquet` (`37.12M` rows, `277` profiles, 6 vertebrate species) and verified `~/.hitlist/releases/v16` (`SCHEMA_VERSION = 7`, `97.11%` MHC MS expression coverage, `97.91%` flanking mapping coverage, `83.8%` `mhc_capture_locus` fill, `46/46` Presto sample columns intact); passed `./format.sh`, `./lint.sh`, and full `./test.sh` (`5,745 passed, 0 failed`).

## #1778 Phase 2: Mouse Reference RNA-seq, Tier-0 Paired GEO RNA-seq, `rna_transcript` & Species Fixes (2.221.0)

- [x] **Species & proteome hygiene (`hitlist/curation.py`, `hitlist/v2/collate.py`)**:
  - Normalize mouse strain tokens (`"B6.ERAAP null"`, `"C57BL/6"`, etc.) to `"Mus musculus"` in
    `hitlist/curation.py` (`_SPECIES_ALIASES`) and promote genus-only species tokens via
    `canonical_binomial_species()` in `hitlist/v2/collate.py` (`_normalize_species_str`),
    deduplicating `(norm_sp, rel)` in `_collect_default_proteome_sources()` so `"Rattus sp."`
    no longer duplicates 44,006 Ensembl 112 `Rattus norvegicus` proteins.
- [x] **YAML-driven data sources & downloads (`hitlist/downloads.py`, `hitlist/data/line_expression/sources.yaml`, `hitlist/data/line_expression/study_rnaseq.yaml`, `hitlist/data/line_expression_anchors.yaml`)**:
  - Register open EMBL-EBI Expression Atlas mouse baseline gene (`ENSMUSG`) + transcript (`ENSMUST`)
    TPM matrices (`ebi_mouse_egeod74747_gene/transcript`, `ebi_mouse_emtab2801_gene/transcript`,
    `ebi_mouse_emtab3579_gene`) covering 28 adult mouse organs (`Mouse:<organ>`, `backend: mouse_rnaseq`).
  - Create `#986`-compliant declarative `hitlist/data/line_expression/study_rnaseq.yaml` recording
    quantifier, normalization, library prep, arm column/member selectors, and sample matching rules
    for Tier-0/same-study GEO cohorts: `GSE144373` (Stopfer 2020 `PMID 32488085`, SK-MEL-5 DMSO &
    Palbociclib CDK4/6i `log2(TPM+1)`), `GSE131267` (Sarkizova 2020 `PMID 31844290`, 721.221
    `C*04:01`/`C*07:01` + 8-rep mean), and `GSE93315` (Abelin 2017 `PMID 28228285`, 721.221
    `A*29:02`/`B*51:01`/`B*54:01`/`B*57:01` + 4-rep mean), backed by Public Domain UCSC
    `kgXrefOld6.txt.gz` (`98.4%–99.7%` TPM mass coverage).
  - Fix `depmap_default_profiles` `min_size_bytes` (`50_000` for 90 KB `OmicsDefaultModelProfiles.csv`),
    add `NCI-H1650` (`NCIH1650`) + `"rpmi-8226"`/`"hcc 1599"`/`"mkn-1"` aliases, and add missing
    canonical organ/clinical tissue aliases in `GTEX_V8_TISSUE_ALIASES` / `HPA_V24_TISSUE_ALIASES` /
    `MOUSE_TISSUE_ALIASES`.
- [x] **Builder & line_expression (`hitlist/line_expression.py`, `hitlist/builder.py`)**:
  - Add `resolve_mouse_tissue_key()`, `load_study_rnaseq_studies()`, `resolve_study_rnaseq_anchor()`,
    and species-aware `resolve_sample_expression_anchor(species=...)`.
  - Add shared parsers (`_read_ebi_atlas_gene_tpm`, `_read_ebi_atlas_transcript_tpm`,
    `_read_study_rnaseq_entry`) and optimize `_read_depmap_csv()` to parse feature headers once
    so `DepMap_24Q4_transcript` (~116 lines x ~190k transcripts) builds fast with low RAM.
  - Backfill missing human `ENSG` `gene_id` from `transcript_id` or primary-chromosome unique
    `gene_name` via packaged/Ensembl maps so `proteins.gene_id -> expression.gene_id` joins cleanly.
- [x] **v2 Collate & Schema (`hitlist/v2/collate.py`, `hitlist/v2/schema.py`)**:
  - Stream `expression.parquet` row-group by row-group to `stage_dir / "expression.parquet"` so
    `~30M`-row transcript-inclusive `expression.parquet` builds with bounded peak RAM.
  - Fix `load_bundle_ms_samples()` (including 9 `NaN`-short-circuit `rec.get(...) or rec.get(...)`
    bugs!) and `_stream_quantitative_ms()` so `resolve_expression()` runs first (supporting Tier-0
    `study_rnaseq`, `mouse_rnaseq`, and upgrading stale Tier-5 bundle anchors without leaking human
    profiles onto non-human APCs).
  - Enforce cross-species expression consistency in `verify_release_dir()` (`_check_expression_profiles`).
- [x] **Tests**: Bump `hitlist/version.py` -> `2.221.0`, add unit tests covering mouse tissue RNA-seq,
  Tier-0 GEO RNA-seq parsing/matching, DepMap transcript fast parser, species guard, and v2
  cross-species verification; `./format.sh`, `./lint.sh`, and full `./test.sh` (`5,742 passed`) green!
- [x] **Forensic v16 audit fixes on PR #1791 (`2.221.0`)**:
  - Fix `apm_perturbed="false"` boolean-string truthiness bug in `hitlist/v2/collate.py` (`_is_truthy_flag`, fixing 3,230 falsely `"perturbed"` baseline MS samples) and demote `is_monoallelic=True` HLA transfectants (e.g. monoallelic `C1R`) to Tier 2.
  - Fix specific `source_tissue` > coarse `canonical_organ` precedence in `load_bundle_ms_samples()` and `resolve_expression()` (restoring 463+ specific-organ samples / 490k+ MS rows), plus guarded `_resolve_disease_organ()` fallback when `source_tissue` is generic `"other"` (never on systemic fluids like `Plasma`).
  - Remove mm9 FANTOM5 CAGE `E-MTAB-3579` (sums 193k–4.1M) from bulk RNA-seq `tpm`, replace adult mouse ovary with `iRAP 1.0.1` `E-MTAB-6798` (`g93`), and fall back mouse `lymph node` to `Mouse:spleen` when dedicated bulk mouse lymph node is absent.
  - Eliminate all ~83.7k duplicate expression keys: drop GENCODE `_PAR_Y` zero-masked chrY rows in `_read_gtex_median_tpm_gct()`, add `_deduplicate_line_expression_rows()` summing TPM after alias merges, filter `TiO2` phosphoproteomics & pick the deepest Trypsin run on `Bekker-Jensen_2017` `HeLa` in `_write_expression_table()`, and backfill `ENSG` `gene_id` onto `bulk_protein` rows.
  - Correct `GEO_GSE93315_Abelin2017_gene` `library_prep: ribo_depleted_total_rna` (removing its Tier-2 sibling fallback so unsequenced Abelin 721.221 alleles keep polyA `721.221-Cas9-sgNT`), register optional `ncbi_human_gene_info` for retired HGNC symbols (`PKM2`, `CCDC72`, `HBXIP`, `MTND5`, `cytochrome b`), and tag Stopfer `GSE144373` Palbociclib accurately as `study:32488085:SKMEL5_Palbociclib_100nM` (Tier 0 for 100 nM, Tier 2 for 1/10 µM MS arms).
  - Canonicalize `Canis lupus familiaris` -> `Canis lupus` and `Mycobacterium tuberculosis H37Rv` -> `Mycobacterium tuberculosis` in v2 `_normalize_species_str()`.
  - Add single-pass streaming integrity guards in `verify_release_dir()` (`_check_expression_profiles`): 0 duplicate logical expression keys, RNA `tpm >= 0` & `log2_tpm == log2(tpm+1)`, full-scale RNA `sum(tpm)` in `[500_000, 1_150_000]`, and no literal boolean strings in `samples.perturbation_mode`.
- [x] Passed full `./test.sh` & CI green on PR [#1791](https://github.com/pirl-unc/hitlist/pull/1791).

## #1720 sdist Fixtures, #1738 `mhcseqs`/`mhcgnomes` Alignment & Source-Linked Docs Refresh (2.220.0)

- [x] **#1720 (`MANIFEST.in`, `tests/test_data_assets.py`)**: Ship all `tests/data/**` fixtures and
  `docs/evidence-store.md` in PyPI sdists; verify all bundled registry assets unconditionally
  while only requiring non-bundled `#303`/`#1788` assets inside a full git checkout.
- [x] **#1738 (`pyproject.toml`, `hitlist/training_export.py`, `hitlist/v2/collate.py`)**: Bump
  `mhcgnomes>=3.107.2` and `mhcseqs>=2.63.0` floors and record `mhcseqs_catalog_version` +
  `mhc_full_seqs_sha256` in both v2 and `training_export` manifests.
- [x] Refresh [README.md](README.md), [docs/index.md](docs/index.md), and [pyproject.toml](pyproject.toml)
  with the primary-literature-first description linking all sources plus Hitlist v2 quickstart.
- [x] Merged into `2.226.0` (`#1788`) for combined clean-main PyPI deploy.

## #1780, #1781, #1786: Hitlist v2 `SCHEMA_VERSION = 6` — VDJdb Paired TCR α/β, Cached PMID Years & Immunological Terminology Cleanup (2.219.0)

- [x] **#1781 (`hitlist/downloads.py`, `hitlist/v2/collate.py`, `hitlist/cli_build.py`)**:
  - Register SHA-256-pinned, non-bundled `vdjdb` (`vdjdb-legacy-2026-11-06.zip`, CC BY-NC-ND 4.0)
    in `FETCHABLE_DATASETS`.
  - Stream paired α/β TCR-pMHC binding records (`len(cdr3.alpha) >= 6` & `len(cdr3.beta) >= 6`,
    canonical 20-AA) from VDJdb into `receptor_assays.parquet` with `MhcCatalogBuilder`
    pre-registration (monomorphic `HLA-DRA*01` beta-chain fallback, separate `unresolved_excluded`
    samples), single-pass fixed-chain library / cross-study replication / cross-entry confirmation
    pre-scan, exact `antigen.species` normalization (preserving hyphenated names like `SARS-CoV-2`)
    + canonical `classify_antigen_origin()`, `method.frequency` parsing (`%`, `/`, `//`), and
    `--vdjdb-path`.
- [x] **#1786 (`hitlist/v2/schema.py`, `hitlist/v2/collate.py`) — `SCHEMA_VERSION = 6` Option B**:
  - Clean `samples.processing_pathway` strictly to antigen processing / MHC-loading physics across
    every modality (`PROCESSING_PATHWAY_VALUES`: `endogenous_mhc_presentation`,
    `exogenous_peptide_loading`, `exogenous_whole_antigen_uptake`, `cell_free_pmhc_loading`,
    `preformed_pmhc`, `covalent_sct_display`, `none_non_mhc`, plus processing-stage pathways).
  - Restrict `samples.fdr_tier` / `samples.fdr_level` strictly to proteomics MS samples (`ms_scope != ""`),
    enforced by `verify_release_dir()`.
  - Restrict `receptor_assays.coreceptor` strictly to `{"CD8", "CD4", ""}` (moving primary NK
    receptors out of `coreceptor` while preserving `receptor_family`/`receptor_gene`) and
    `receptor_assays.antigen_origin` strictly to canonical `ANTIGEN_ORIGIN_VALUES`.
  - Add 9 first-class biological columns to `RECEPTOR_ASSAYS_SCHEMA`: `tcr_cdr3_alpha`,
    `tcr_cdr3_beta`, `tcr_sequence_provenance`, `tcr_source_type`, `pmhc_presentation_format`
    (unifying VDJdb `dextramer-umi` and IEDB DNA-barcoded multimers under
    `pmhc_barcoded_multimer_pool`, plus `yeast_sct_pmhc`, `immobilized_recombinant_pmhc`,
    `endogenous_cellular_pmhc`, `pulsed_cellular_pmhc`, etc.), `verification_assay` (replacing
    bare `"verified"` with explicit confirmation biology: `structural_pdb`, `direct_biophysical`,
    `functional_endogenous_targets`, `functional_pulsed_targets`, `multimer_restain`, `none`),
    `curation_confidence_tier` (`vdjdb_score_0..3`), `evidence_criteria: list<string>`, and
    `clonal_frequency: float32` (`[0.0, 1.0]`).
  - Normalize redundant endpoints (`mhc_binding_ic50` -> `ic50`; `pmhc_multimer` -> `tcr_binding`).
- [x] **#1780 (`hitlist/v2/collate.py`, `hitlist/v2/__init__.py`, `hitlist/cli_build.py`)**:
  - Add `_load_pmid_years_cache()` and `fetch_pmid_years_ncbi()` (polite batched NCBI PubMed
    `esummary.fcgi` with atomic JSON cache update and offline guard) and wire cached
    `pmid_years.json` into `_build_pmid_year_map()` and `build_v2_release()` (`--pmid-years-path`).
  - Backfill `9,040 / 9,042` missing T-cell + VDJdb PMIDs locally into `~/.hitlist/pmid_years.json`.
- [x] Register non-bundled `imgt_vquest_tcr_germline` (`IMGT_V-QUEST_reference_directory.zip`,
  `894 KB`, 22 vertebrate species) in `hitlist/downloads.py` and add pure-Python cross-species
  `ImgtTcrGermlineCatalog` in `hitlist/v2/collate.py` (`--tcr-germline-path`), reconstructing
  `198,226 / 200,063` (`99.08%`, human `99.38%`, mouse `93.22%`) VDJdb pairs into full
  FR1–CDR1–FR2–CDR2–FR3–CDR3–FR4 V-domains (`tcr_sequence_provenance="reconstructed_from_vj_cdr3"`)
  verified against RCSB PDB `1OGA`/`2BNR`/`1AO7` (+`0.49 MB` ZSTD Parquet delta).
- [x] Update regression & negative verifier tests in `tests/test_v2_phase1.py` and
  `tests/test_v2_phase2.py` (with hermetic `mhc_catalog=_FakeMhcCatalog()`), regenerate
  `tests/data/cli_help_snapshot.txt`, bump `hitlist/version.py` -> `2.219.0`, and pass
  `./format.sh`, `./lint.sh`, and 31/31 targeted v2 tests.
- [x] Rebuild and audit live `~/.hitlist/releases/v15` in-place to `SCHEMA_VERSION = 6`
  (`42,808` samples, `14.36M` MHC MS with `90.4%` expression coverage, `1.92M` pMHC,
  `828,235` receptor rows with `198,226` full V-domains in `24.3 MB`, `99.2%` `reference_year`,
  `0` non-MS FDR leaks, `0` NK coreceptor leaks).
- [ ] Pass full `./test.sh`, push PR #1785, pass all CI checks, merge to `main`, run clean-`main`
  `Release build`, and deploy & publicly verify `hitlist==2.219.0` on PyPI.

## #1778 Phase 1, `paired_comparisons` Rename, #1779, #1780 & #1782: Hitlist v2 `SCHEMA_VERSION=5` (2.218.0)

- [x] **Shipped & deployed `hitlist==2.218.0` via PR #1784 (`17acf44`)** (incl. NCBI PMC Open
  Access S3 mirror fallback for `#1779` Springer HTTP 503 outage).

- [x] **#1778 & v2 schema (`hitlist/v2/schema.py`, `hitlist/v2/proteome_mapper.py`, `hitlist/v2/release.py`)**:
  - Bump `SCHEMA_VERSION = 5`, rename v2 `contrasts.parquet` -> `paired_comparisons.parquet`
    (`PAIRED_COMPARISONS_SCHEMA`, `COMPARISON_TYPE_VALUES`, `comparison_id`, `comparison_type`,
    `HitlistRelease.paired_comparisons()`), and preserve in-place upgrades from verified
    `schema_version` 1..4 directories (`PRIOR_REQUIRED_TABLES_V1_TO_V4`).
  - Add `transcript_ids: list<string>` sequence-level union to `PROTEINS_SCHEMA` &
    `build_deduplicated_proteins()` (keeping coherent scalar representative `transcript_id`) so
    Phase 2 `rna_transcript` lookup sums across all coding isoforms encoding a protein.
  - Add `EXPRESSION_BACKEND_VALUES` (strict `"none"` sentinel) and expose
    `expression_match_tier: int8` (`0`–`6`), `expression_backend: string`, and
    `bulk_protein_profile_id: string` on `SAMPLES_SCHEMA` (so Tier-0 same-study RNA-seq samples
    keep a direct FK to cell-line `bulk_protein` without duplicating expression rows).
  - Enforce tier range, backend allowlist, strict `(expression_profile_id == "") <=> (tier == 6 & backend == "none")`,
    and modality-aware FK checks against `expression.parquet` (for both `expression_profile_id`
    and `bulk_protein_profile_id`) in `verify_release_dir()`.
  - Add validated `max_expression_match_tier: int | None = None` (`0`–`6`) filter to
    `HitlistRelease.filter_sample_ids()`.
- [x] **#1778, #1780 & #1782 (`hitlist/v2/collate.py`, `hitlist/builder.py`, `hitlist/tcell_immunogenicity.py`, `hitlist/tcell_sources.py`)**:
  - Normalize unperturbed human baseline `bulk_protein` profile IDs (`Bekker-Jensen_2017`,
    `CCLE_Nusinow_2020`) via `resolve_line_key()` in `_build_expression_table()` while excluding
    non-human and perturbed bulk rows.
  - Build `expression_table` + `(available_rna_profiles, bulk_protein_profiles)` up front and wire
    species-safe `resolve_sample_expression_anchor()` + `resolve_bulk_protein_profile()` across
    `bundle` MS samples (including previously unlinked samples, cytokine/IFNγ Tier 1 -> Tier 2
    demotion, control-token guards, priority-ordered `rna_backend_by_key`, and exact-line
    `bulk_protein` > Tier-5 tissue precedence), fallback MS samples, `bulk_proteomics`, and
    `quantitative_ms` (excluding both `_SYNTHETIC_POOLS` and `synthetic_ms_library`).
  - Keep `SampleRegistry.finalize_table()` modality-consistent (`tier=6`, `backend="none"`)
    whenever an unlinked, dangling, or modality-mismatched profile ID is cleared.
  - **#1780**: Extract `Reference | Date` into `reference_year: int64` in
    `tcell_immunogenicity.py` & `tcell_sources.py` (IMPROVE 2024, JCI 2024 MCC, Gartner 2021 NCI)
    and read `reference_year` (with `pmid_to_year` & dataset-year fallbacks) in
    `_stream_tcell_to_receptor()`.
  - **#1782**: Discover `data_dir()` fallback assets in `_registered_asset_path()`, warn loudly
    in `build_v2_release()` when `hpa_subcellular_location` / `uniprot_human_subcellular` are
    missing, discover checksum-verified cached `netmhciipan43_ba` / `jappe_2020_thermostability`
    archives in `builder._source_paths()`, and include `mhc_resolution_status` in `pmhc` sample
    keys so `samples.mhc_resolution_status` stays faithful to row `mhc_ids`.
- [x] **#1779 (`.github/workflows/perturbation-quantities.yml`)**:
  - Cache `$HITLIST_PERTURBATION_SOURCE_DIR` with `actions/cache/restore@v6` and
    `actions/cache/save@v6` keyed on `hashFiles('hitlist/data/evidence_revisions/perturbation_quantities.json')`
    and add `push: branches: [main]` trigger so `main` warms a shared cache across PRs.
- [x] Filed sibling & follow-up issues: `pirl-unc/mhcseqs#292` (3-digit `Mamu-B*017`/`003`/`008`/`052`/`001`),
  `pirl-unc/hitlist#1780` (T-cell `reference_year`), `pirl-unc/hitlist#1781` (paired TCR α/β AA
  sequences in `receptor_assays.parquet`), and `pirl-unc/hitlist#1782` (v2 release hygiene).
- [ ] Pass `./develop.sh`, `./format.sh`, `./lint.sh`, pytest, PR CI, clean-`main` release build,
  PyPI deploy (`2.218.0`), rebuild MHC bundle with Jappe 2020 Tm + NetMHCIIpan-4.3 Class II BA,
  and rebuild live `~/.hitlist/releases/v15` in-place to `SCHEMA_VERSION = 5` with HPA + UniProt
  subcellular localization!

### #1778 Phase 2 Plan Notes (Follow-up)
- **Dual-modality & scale contract**: Consumers must group/select `expression.parquet` by
  `(modality, source_id)` rather than averaging across scales (e.g., CCLE TMT vs Bekker-Jensen
  label-free `bulk_protein`, or mixed RNA quantifiers); decide Tier-0 RNA + cell-line
  `bulk_protein` join strategy (`baseline_line_profile_id` / `bulk_protein_profile_id` vs RNA-only).
- **`rna_transcript` population & ID drift**: Enable `DepMap_24Q4_transcript` + GTEx v8 transcript
  medians + kallisto APM host transcripts; audit GENCODE v26 (`GTEx v8`) -> Ensembl 112
  (`proteins.transcript_ids`) `ENST` match rate and enforce version stripping matching
  `_strip_ensembl_version()`.
- **Tier-0 paired RNA-seq access & quantifier metadata**: Audit public GEO vs controlled-access
  subsets (`Sarkizova 2020`: public `GSE131267` vs dbGaP `phs001451`/`phs001519`; `Bassani-Sternberg
  2016`: EGA controlled-access `EGAS00001002050`) and record quantifier / normalization / library
  prep per `source_id` in a shared YAML/manifest metadata contract.

## #1758–#1765 Query & Aggregation Integrity Cluster (2.217.0)

- [x] **#1758 (`hitlist/line_expression.py`)**: Normalize `sample_ids` once in
  `query_sample_gene_tpm()` so one-shot iterables/generators are never consumed twice across the
  links filter and `build_sample_gene_tpm_table()`.
- [x] **#1759, #1760, #1762 (`hitlist/evidence_store.py`)**:
  - Validate predicate operators and operand types up front in `_condition()` before dispatching
    to physical or constant filters (`#1762`: reject scalar `in` and non-boolean `is_null`
    consistently on constant, physical, and related fields).
  - Evaluate related predicates against exact projected `_joined_values()` arrays in
    `_scan_batches()` / `count()` so optional-join `is_null` predicates match projected nulls
    without joining on null identity (`#1759`) and 1:1 cardinality is strictly enforced on
    relevant keys before related predicates discard conflicting rows (`#1760`).
- [x] **#1761 (`hitlist/evidence_recipe.py`)**: Treat floating-point `NaN` as missing in
  `_missing()` so `required_fields`, `grouping` (`on_missing="exclude"` / `"ambiguous"`), and
  numeric targets handle `NaN` consistently while keeping finite `0.0` present and resolved.
- [x] **#1764, #1765 (`hitlist/aggregate.py`)**:
  - Detect scalar missing values (`pd.NA`, `None`, `NaN`) before string conversion in
    `_clean_tokens()`, `_parse_allele_tokens()`, `_clean_pmid()`, and `ms_cell_lines` so missing
    alleles/PMIDs are never counted as `<NA>`, and preserve missing `mhc_restriction` rows as a
    distinct unassigned `""` group (sorted after assigned alleles) instead of silently dropping
    them in `groupby`.
  - Align `ms_pmhc_ref_count` in `aggregate_per_pmhc_with_refs()` with `aggregate_per_pmhc()`
    (count `reference_iri` when present, keep distinct `ms_pmhc_pmid_count`, and document/test
    the PMID fallback when `reference_iri` is absent).
- [x] Add regression tests across `tests/test_line_expression.py`, `tests/test_evidence_store.py`,
  and `tests/test_aggregate.py`; bump `hitlist/version.py` -> `2.217.0`; pass `./develop.sh`,
  `./format.sh`, `./lint.sh`, and affected pytest suites.
- [ ] Ship PR, verify clean-`main` `Release build`/`Tests`/`Docs`, and deploy & verify `2.217.0`
  on PyPI.

## #1775, #1771, #1756, #1757: v2 Upgrade Preflight & Export Data-Quality Cluster (2.216.0)

- [x] **#1775 (`hitlist/v2/release.py`, `hitlist/v2/collate.py`)**:
  - Update `_validate_destination()` to allow replacing complete, SHA-256-verified Hitlist v2
    releases from older schema versions (`1 <= schema_version <= SCHEMA_VERSION`) while still
    rejecting symlinks, unrelated files, tampered hashes, partial directories, or non-Hitlist
    formats.
  - Preflight `_validate_destination()` and sibling `.writer.lock` at the start of
    `build_v2_release()` so invalid targets fail in <50 ms before reading source tables.
- [x] **#1756 (`hitlist/training_export.py`)**:
  - Fix `_stream_bulk_proteomics()` when all abundance scales (`log2_intensity`,
    `abundance_log2_normalized`, `abundance_percentile`) are missing/null: emit `value=null`,
    `unit=""`, `qualifier=""`, `value_status="missing"` (honoring reliable non-observed source
    status when present; preserving measured `0.0` as observed with its exact unit and `=`).
- [x] **#1757 (`hitlist/training_export.py`, `hitlist/v2/collate.py`)**:
  - Add exact identifier parser `parse_pmid()` accepting only positive integers, exact integral
    floats (`<= 2^53`), exact decimal integer strings (and pandas `^\d+\.0+$`), mapping absence
    (`None`/`pd.NA`/`NaN`/blank) to `None`, and raising `ValueError` on booleans, fractions
    (`5.6`), zero/negative IDs, and malformed strings.
  - Replace every PMID `_opt_int` site in both `hitlist/training_export.py` and
    `hitlist/v2/collate.py` with `parse_pmid()`.
- [x] **#1771 (`hitlist/training_export.py`, `hitlist/v2/schema.py`, `hitlist/v2/collate.py`)**:
  - **Item 1 (Alkylation):** Fix `normalize_ms_alkylation_state()` to pass through `"unalkylated"`
    and map `{"unmodified", "no_alkylation"}` -> `"unalkylated"` (distinct from
    `"open_cysteinylation"`), fixing both `training_export.py` and Hitlist v2 (`111,836` explicit
    `"unalkylated"` qMS rows recovered).
  - **Item 2 (Flanks):** Add `_PeptideFlankLookup` in `training_export.py` from
    `peptide_mappings.parquet` and populate `source_n`/`source_c`/`n_terminus`/`c_terminus` on
    `quantitative_ms_abundance`, `bulk_proteomics`, `tcell_and_tcr`, and `contrasts.parquet`.
  - **Item 3 (T-cell delivery/splits/MHC):** Read `antigen_delivery` before `antigen_delivery_mode`
    in both `training_export.py` and `hitlist/v2/collate.py` (preserving `51,970`
    `preformed_pmhc_multimer` rows); assign deterministic PMID/study-grouped splits in
    `training_export.py` when `split_partition` is absent; fall back `mhc_allele_set` ->
    `mhc_allele` -> `host_mhc_genotype` (non-predicted) and infer `mhc_class` from `coreceptor`
    (`CD8`->`I`, `CD4`->`II`) when blank; propagate `has_predicted_restriction` on v2 T-cell
    samples.
  - **Item 4 (Contrast censoring):** Add shared `_compute_contrast_censoring()` emitting explicit
    `fc_censor_status` (`exact`, `left_censored`, `right_censored`, `both_missing`) and
    LoD-bounded `target_log2_fc` on `contrasts.parquet` in both `training_export.py` and Hitlist
    v2 (`SCHEMA_VERSION = 4`), validated by both verifiers.
- [x] Add comprehensive unit & regression tests across `tests/test_export_integrity.py`,
  `tests/test_release_integrity.py`, `tests/test_v2_phase1.py`, and `tests/test_v2_phase2.py`
  (350/350 passed); bump `hitlist/version.py` -> `2.216.0`; pass `./develop.sh`, `./format.sh`,
  and `./lint.sh`.
- [x] Ship PR, verify clean-`main` `Release build`/`Tests`/`Docs`, deploy & verify `2.216.0` on
  PyPI, and upgrade live `/Users/iskander/.hitlist/releases/v15` in-place from `schema_version=3`
  to `schema_version=4`.

## #1773 Expose MHC Typing Provenance, Completeness, Capture Locus, FDR, Specimen Context & MS Quality Flags in Hitlist v2 (2.215.0)

- [x] Bump `SCHEMA_VERSION = 3` (`hitlist/v2/schema.py`) and add 10 sample-level metadata columns
  (`is_monoallelic`, `has_predicted_restriction`, `mhc_allele_set_completeness`,
  `mhc_typing_resolution`, `allele_pairing_status`, `mhc_capture_locus`, `capture_clone`,
  `fdr_tier`, `fdr_level`, `specimen_context: list<string>`) + 3 row-level MS quality columns
  (`is_predicted_restriction`, `is_potential_contaminant`, `ms_id_evidence`) with strict verifier
  checks (`ALLELE_SET_COMPLETENESS_VALUES`, `TYPING_RESOLUTION_VALUES`, and
  `bulk_ms_peptides.is_predicted_restriction == False`).
- [x] Add convenience filters to `HitlistRelease` (`hitlist/v2/release.py`):
  `monoallelic_only`, `exclude_predicted_restriction`, `allele_set_completeness`, `fdr_tiers` on
  `filter_sample_ids()`, and `detected_only`, `exclude_predicted_restriction`,
  `exclude_contaminants` on `mhc_ms_peptides()` / `bulk_ms_peptides()` / `all_ms_peptides()`.
- [x] Populate all `#1773` fields in `hitlist/v2/collate.py` across bundle MS, bulk proteomics,
  quantitative MS (with bundle sample inheritance + row-level `ms_id_evidence`), and processing
  assays; include `technical_replicate` in `qms` `sample_key` when `run_id` is absent so distinct
  injections retain distinct `sample_id`s and `lod_value`s.
- [x] Add regression tests (`tests/test_v2_phase1.py`, `tests/test_v2_phase2.py`), verify
  `./develop.sh`, `./format.sh`, `./lint.sh`, full v2 + integrity suites, ship PR & PyPI deploy
  (`2.215.0`), and rebuild live `~/.hitlist/releases/v15` on `SCHEMA_VERSION = 3`.

## #1740 Hitlist v2 Phase 2: Direct Collator, `build bronze`/`build release` CLI & `#1749`/`#1750` Fixes (2.214.0)

- [x] Implement direct star-schema collator `build_v2_release()` (`hitlist/v2/collate.py`):
  `SampleRegistry`, `MhcCatalogBuilder`, vectorized `expression.parquet`, streaming
  `_FactParquetWriter`, compact NamedTuple contrasts, `"unidentified"` -> `mhc_species` fallback,
  valid `expression_profile_id` guard, and `"qualitative binding"` endpoint normalization.
- [x] Add streaming pre-written `Path` support to `write_release()` (`hitlist/v2/release.py`) while
  preserving `#1742`/`#1744` atomic publication & generation guards; fix `#1749`
  (`contrasts.parquet` column projection with `sample_ids`) and `#1750` (`max_reference_year`
  Kleene null preservation).
- [x] Lazy-load heavy exports in `hitlist/v2/__init__.py` (`open_release()` <90 ms cold).
- [x] Wire `hitlist build bronze` and `hitlist build release` CLI subcommands (`hitlist/cli_build.py`,
  `tests/data/cli_help_snapshot.txt`).
- [x] Add unit & regression tests (`tests/test_v2_phase2.py`), verify full v2 + integrity suites,
  `./develop.sh`, `./format.sh`, `./lint.sh`, PR CI green, merge, clean-`main` release build, and
  PyPI deploy (`2.214.0`).

## #1740 Hitlist v2 Phase 1: Normalized Star Schema, Bronze Cache, `ahocorasick-rs` Mapper & `open_release()` (2.213.0)

- [x] File tracking issue `pirl-unc/hitlist#1740` and lock canonical v2 star schema (`hitlist/v2/schema.py`):
  5 dims (`mhc`, `proteins`, `peptide_mappings`, `expression`, `samples`) + 6 facts
  (`mhc_ms_peptides`, `bulk_ms_peptides`, `pmhc_assays`, `processing_assays`, `receptor_assays`,
  `contrasts`) + optional `provenance.parquet` + `manifest.json` + FK/PK/hash verifier.
- [x] Build Stage 1 raw-SHA-256-cached C++ `pyarrow.csv` bronze ingestion (`hitlist/v2/bronze.py`):
  8-thread RFC-4180 byte-range CSV -> zstd Parquet shards for IEDB/CEDAR (~20-40s cold, <5ms warm)
  plus generic `ensure_bronze_table()` wrapper.
- [x] Build content-deduplicated multi-release proteome pool and `ahocorasick-rs` mapper
  (`hitlist/v2/proteome_mapper.py`, ~8s cold on 1.57M human peptides, 0 GB disk cache).
- [x] Build atomic `write_release()` + lightweight PyArrow-only `hitlist.open_release()` reader
  (`hitlist/v2/release.py`), exported from `hitlist/__init__.py`.
- [x] Add unit tests (`tests/test_v2_phase1.py`, 285/285 passed), live-benchmarked
  `ingest_iedb_cedar_bronze()` on full 10.34 GB IEDB (6,460,481 rows -> 297.5 MB zstd in 30.79s
  cold / 0.55 ms warm) + 6.95 GB CEDAR (4,142,891 rows -> 201.7 MB zstd in 19.96s cold / 0.66 ms
  warm), passed `./develop.sh`, `./format.sh`, and `./lint.sh` (`2.213.0`).

## #1737 Multi-core `mhc-bundle` build parallelization (2.212.0)

- [x] Add RFC-4180-safe byte-range chunk scanning (`_BoundedBinaryStream`, `byte_range`,
  `start_row_number`, `source_digest`) to `hitlist/scanner.py` and same-source chunk shard import
  (`allow_same_source=True`, `chunk_scan_id` cross-chunk `assay_copy` reconciliation,
  `register_source(..., digest=...)`) to `hitlist/provenance.py`.
- [x] Upgrade `hitlist/_source_scan.py`:
  - Fix macOS `_available_memory()` to include `Pages inactive` + `Pages purgeable` alongside
    `Pages free` + `Pages speculative`.
  - Replace obsolete pre-#1222 28 GiB/worker admission with chunk-streaming memory budgeting
    (`_WHOLE_SOURCE_WORKER_MEM_BYTES = 3 GiB`, `_CHUNK_WORKER_MEM_BYTES = 0.75 GiB`), scaling up
    to `N` chunk workers automatically.
  - Add vectorized NumPy RFC-4180 `_plan_csv_chunks()` computing exact
    `(start_byte, end_byte, start_row_number)` tuples + single-pass SHA-256 across multiline
    quoted fields, escaped quotes, BOM, and CRLF (with safe serial fallback on unclosed quotes or
    bare `\r`).
  - Add `KnownAssayIndex.save()`/`load()` and `_parallel_chunked_source()` scanning large
    IEDB/CEDAR CSVs across `N` parallel workers with per-worker Arrow IPC streams + per-worker
    SQLite contributor shards + shared read-only `KnownAssayIndex` broadcast to CEDAR workers +
    exact cross-chunk `assay_copy` dedup.
- [x] Overlap `build_bulk_proteomics` and `build_line_expression` concurrently in staging right
  after CSV scanning (hidden behind single-threaded dedup, proteome mapping, and parquet writes)
  in `hitlist/builder.py`.
- [x] Upstream `openvax/datacache#187` filed for CoW `clonefile`/`FICLONE` `.inputs-*` staging.
- [x] Add unit & byte-for-byte parity tests in `tests/test_source_scan.py` (199/199 passed across
  `test_source_scan`, `test_provenance`, `test_scanner`, `test_builder`); run `./develop.sh`,
  `./format.sh`, `./lint.sh`, and unit gate, then ship PR + clean-`main` green + PyPI deploy.

## #1732 Kim 2014 IEDB dedup, unified ProForma 2.0 PTMs, & #1731 tcell auto-discovery (2.211.0)

- [x] Fix `#1732` in `hitlist/kim2014.py`, `hitlist/model_training.py`, &
  `hitlist/data/evidence_revisions/kim2014_binding.json`:
  - Recognize 3-significant-figure IEDB rounding and truncation (`round_sig(3)` / `trunc_sig(3)`)
    plus `relative_value_tolerance=5e-3` (catching `~47k` missed Sette/Buus reciprocal `1/RB`
    and `log50k` matches, including ~11.4k verified same-operator duplicates and ~61.9k
    newly reverse-linked IEDB rows for benchmark exclusion).
  - Reconcile legacy non-human aliases (`BoLA-HD6` -> `BoLA-6*013:01`, `ELA-A1` ->
    `ELA-A1 class I`) from declarative contract data and 1-field legacy alleles (`Mamu-A1*001`
    -> `Mamu-A1*001:01`, `Mamu-B*017` -> `Mamu-B*017:04`, etc.) cleanly without conflating
    competing 2-field subtypes.
  - Exclude redundant Kim 2014 `=` rows in `prepare_affinity_training_data()` when their
    matched blank-operator IEDB row is accepted under `preserve`/`treat_as_exact`
    (`kim2014_iedb_blank_operator_duplicate`), while retaining Kim `>`/`<` bounds that IEDB
    dropped and keeping Kim `=` rows under `exclude`.
- [x] Unify PTM normalization to a single canonical **ProForma 2.0** representation
  (`peptide_proforma`) across `hitlist/peptide_modifications.py`, `hitlist/quantitative_ms.py`
  (`SCHEMA_VERSION = 7`, retiring bespoke `peptide_modification_sites` while still parsing
  legacy 1-based `Nterm:acetyl` / `M9:oxidation_m` / `S2:phospho_sty` tokens, MaxQuant,
  FragPipe, Proteome Discoverer, Spectrum Mill, PEAKS, Stopfer, IEDB inline/`MOD:Rpos`, and
  ProForma 2.0 inputs idempotently), `hitlist/training_corpus.py`, `hitlist/training_export.py`,
  and `hitlist/data/parquet_schema_dictionary.yaml`.
- [x] Fix `#1731` in `hitlist/tcell_immunogenicity.py`, `hitlist/training_corpus.py`,
  `hitlist/training_export.py`, and `hitlist/cli_export.py`: add `tcell_immunogenicity_path()`,
  auto-discover `<data_dir>/tcell_immunogenicity/training.parquet`, and add `--tcell-path` /
  `--no-tcell-immunogenicity` to `hitlist export training-corpus`.
- [x] Fix `#1733` in `hitlist/training_export.py` & `hitlist/data/parquet_schema_dictionary.yaml`:
  - Stream ~560k IEDB/CEDAR qualitative-only binding rows into
    `observations/binding_and_stability.parquet` (`endpoint="qualitative_binding"`,
    `unit="binary"`, `value=1.0/0.0`, zero overlap against quantitative rows, deterministic
    study-level split, canonical ProForma PTMs & pre-resolved `mhc_ids`).
  - Preserve `digestion_enzyme` directly on `observations/bulk_proteomics.parquet`.
  - Keep `effector_tcr_name` separate from AA `tcr_alpha`/`tcr_beta` on
    `observations/tcell_and_tcr.parquet`.
- [x] Fix `#1734` strict HUPO-PSI ProForma 2.0 C-terminal hyphen syntax (`PEPTIDE-[Amidated]`)
  alongside N-terminal (`[Acetyl]-PEPTIDE`) and unlocalized (`[Oxidation]?PEPTIDE`) prefixes.
- [x] Add unit & regression tests, bump `hitlist/version.py` -> `2.211.0`, run `./develop.sh`,
  `./format.sh`, `./lint.sh`, and unit tests (`5,654` non-integration tests green), ship PR +
  clean-`main` green + PyPI deploy.
- [ ] Rebuild fresh `mhc-bundle`, `quantitative_ms.parquet`, `training_corpus/v14`, and
  `training_export/v14` on deployed `2.211.0`, publish `ci-corpus-v14`, and bump CI workflows
  (`2.212.0`).

## #1723, #1724, #1725, #1727 (items 3-4), #1716 Unified lossless 4-table `training_export` contract (2.210.0)

- [x] Implement `hitlist/training_export.py` (`SCHEMA_VERSION = 1`) exporting the canonical
  4-table lossless contract + `manifest.json` with zero export-time row caps:
  - `mhc_catalog.parquet`: pre-resolved once via `mhcseqs >= 2.63.0` (`resolve_ectodomain(...,
    stalk_fallback=True, allow_default_dra=True)` + `binding_groove` 87 aa + `groove_surface`
    100 aa), handling Class I, Class II heterodimers (including cis/trans DP/DQ pairing from
    multi-allelic donor sets), non-classical (`HLA-E`/`G`/etc.), and verified mutants with
    distinct `mhc_id` rows (`is_mutant=True`, never colliding with wild-type).
  - `proteomes.parquet`: unified host + pathogen + processing-substrate reference proteins with
    `sequence_length`, `gene_id`, `gene_name`, and UniProt/HPA `subcellular_localization`.
  - `observations/<modality>.parquet`: 12 flat, identical-schema native typed Arrow Parquet
    tables (zero `row_json`), readable directly as one unified PyArrow dataset:
    `class1_elution_ms`, `class2_elution_ms`, `untyped_elution_ms`, `binding_and_stability`,
    `tcell_and_tcr`, `antigen_processing`, `bulk_proteomics`, `yeast_display_binding`,
    `nk_receptor_binding`, `quantitative_ms_abundance`, `ms_retention_time`, `ms_ion_mobility`.
    Includes `mhc_ids: list<int32>`, `pmid: int64`, `reference_year: int32`,
    `benchmark_partition`, `external_overlap_flags: list<string>`, `split` (`train`/`validation`/
    `test`), `unseen_study_val: bool`, `line_key`, `parent_line_key`, `gene_id`,
    `source_log2_tpm: float32`, physical covariates (`#1615`), full 10-axis MS protocol, APC
    machinery, and T-cell/TCR/innate-receptor covariates (`#1722`/`#1616`) for instant
    vectorized `pyarrow.compute.is_in` embargo filtering.
  - `contrasts.parquet`: first-class paired contrasts (`apc_perturbation`, `dia_vs_dda`,
    `dm_editing`, `cytokine_stimulation`, `proteasome_isoform`, `erap_allotype`) with verified
    `obs_id_a`/`obs_id_b` FKs, `mhc_ids: list<int32>`, complete 10-axis `ms_*` protocol columns
    (`#1727` item 3), and zero external raw-file dependencies or `_dia`/`_dda` string stripping.
  - `manifest.json` + `verify_training_export()`: SHA-256 digests, schema validation, vectorized
    FK verification, `100%` row conservation (`accepted + excluded == total`), and zero caps.
- [x] Wire `hitlist export training-export` into `hitlist/cli_export.py`, regenerate
  `tests/data/cli_help_snapshot.txt`, update `hitlist/data/parquet_schema_dictionary.yaml` and
  `hitlist/schema_conventions.py`, and bump `hitlist/version.py` -> `2.210.0`.
- [x] Add comprehensive tests in `tests/test_training_export_1723_1725.py` covering all 4 tables,
  FK integrity, vectorized `pc.is_in` embargo filtering, Class II DP/DQ cis/trans expansion,
  mutant separation, 100% conservation, `contrasts.parquet`, `source_log2_tpm`, live `mhcseqs`,
  and CLI round-trip.
- [x] Run live full-corpus end-to-end verification on `training_corpus/v13` (`21,997,700`
  observations, `4,025,757` contrasts incl. `21,616` `dia_vs_dda` on `pxd051490`, `590`
  `mhc_catalog` entries, `100%` row conservation, `2.04s` vectorized `pc.is_in` + temporal
  embargo filtering across all 22M rows, `98.3%` `reference_year`, `5.76M` `source_log2_tpm`
  matches, `99.99998%` typed MHC resolution, `99.0%` 10-axis MS acquisition/analyzer coverage on
  `contrasts.parquet`).

### Review (`#1723`–`#1725`, `#1727` items 3–4, `#1716`, `2.210.0`)
- Live audit on `training_corpus/v13` caught and fixed `normalize_ms_acquisition_scheme("DDA",
  "PEAKS_DIA_DDA_MS1_area")` preferring study-level `quant_method` over row-level `acquisition_mode`,
  restoring all `21,616` within-sample `dia_vs_dda` pairs on `pxd051490_slp_dia_dda` without
  any `_dia`/`_dda` string stripping.
- Vectorized PyArrow embargo filtering (`pc.is_in` on `pmid` + `pc.greater_equal` on
  `reference_year >= 2024`) over all `21,997,700` observations completed in **`2.04s`** (zero
  `row_json`).

## #1711 & #1722 Negative-controlled CD8+ T-cell screens, antigen_origin, WT-mutant linkage, & #1616 writer fix (2.207.0)

- [x] Fix `#1722` in `hitlist/tcell_immunogenicity.py`: unify row construction into a shared
  `_build_iedb_immunogenicity_row()` helper used by both `iter_tcell_immunogenicity_assays()`
  and `write_tcell_immunogenicity_bundle()` so all `#1616` covariates (`coreceptor`,
  `receptor_gene`, `antigen_delivery`, `culture_protocol`, `in_vivo_exposure`, `apc_context`)
  and new `#1711` fields are written identically to `training.parquet`.
- [x] Bump `hitlist/tcell_immunogenicity.py` `SCHEMA_VERSION = 3` and add `#1711` structured
  columns: `antigen_origin` (`host_self`, `somatic_neoantigen`, `viral`, `bacterial`, `fungal`,
  `parasitic_or_protozoan`, `synthetic`, `other_foreign`, `unknown` — species-generalizing
  host-vs-source comparison), `antigen_origin_basis`, `mutation_position` (`Int64`),
  `mutation_type`, `wt_edit_distance` (`Int64`), `host_mhc_genotype`,
  `host_mhc_genotype_provenance`, `donor_id`, and `pmhc_binding_confirmed` (`bool`, nullable).
- [x] Add `#986`-compliant non-bundled CC-BY 4.0 external screen registry
  `hitlist/data/tcell_sources.yaml` + shared loader `hitlist/tcell_sources.py` + `downloads.py`
  registration covering:
  - `improve_2024_neoepitope_multimer` (`PMID 38633261`, `PMC11021644`, `17,520` DNA-barcoded
    pMHC multimers: `467` pos + `17,053` verified negatives across `70` patients & `36` HLA-I
    alleles; enriches matching IEDB `PMID 38633261` positives in-place without duplication).
  - `jci_2024_mcc_barcoded_multimer` (`PMID 38618958`, `PMC11014655`, `1,296` MCPyV viral
    DNA-barcoded pMHC multimers: `90` pos + `1,206` verified negatives across `28` screened
    HLA-I alleles, strictly excluding the 5 unscreened haplotypes per Methods).
  - `gartner_2021_nci_neoantigen` (`PMID 34927080`, `PMC8680775`, `13,226` canonical-length
    TIL-screened CD8+ somatic neoantigen 25-mers with 100% matched WT↔mutant pairs across `96`
    NCI patients, strictly excluding `unscreened` and `"CD4 epitope?"`, deduplicating against
    Parkhurst 2019 / NCI IEDB/CEDAR rows while enriching missing WT pairs).
  - Explicitly document `reviewed_not_ingested` ledger (including 10x 4-donor false-negative
    audit on unexposed/HLA-mismatched viral epitopes & CC-BY-NC-ND exclusions).
- [x] Wire optional `tcell_immunogenicity.parquet` into `hitlist/training_corpus.py`
  (`export_training_corpus`, unified stage/split assignment, `verify_training_corpus`) and
  update `hitlist/data/parquet_schema_dictionary.yaml`.
- [x] Add `tests/test_tcell_negative_screens_and_antigen_origin_1711.py`, audit end-to-end
  real-data bundle on live IEDB/CEDAR + IMPROVE + JCI + Gartner, run `./develop.sh`,
  `./format.sh`, `./lint.sh`, and pytest (`95 passed`).

### Review (`#1711`, `#1722`, `2.207.0`)
- Live end-to-end build & `verify_tcell_immunogenicity_bundle()` audit on full IEDB (`567,336`
  source assays) + CEDAR (`151,478` rows) + SHA-256-verified CC-BY 4.0 external screens
  (`IMPROVE 2024`, `JCI 2024 MCC`, `Gartner 2021 NCI`) completed in `141.8s` with `576,045`
  cellular training examples (`195,548` pos / `380,497` neg), `4,122` biophysics separated,
  and 100% row conservation:
  - `#1722` non-null recovery in `training.parquet`: `antigen_delivery` `99.9%` (`575,580`),
    `culture_protocol` `95.2%` (`548,303`), `in_vivo_exposure` `94.0%` (`541,642`),
    `apc_context` `88.7%` (`511,171`), `coreceptor`/`receptor_gene` `46.1%` (`265,405`).
  - Class I `pmhc_multimer` balance improved from `59.3%` positive (`15,609` pos / `10,707` neg)
    to `35.1%` positive (`15,699` pos / `28,966` neg — `2.7×` more negatives).
  - `PMID 38633261` (`IMPROVE 2024`): `17,520` total (`467` IEDB positives enriched in-place +
    `17,053` verified negatives, `467` deduplicated, `16,921` with `wt_peptide`, `100%`
    `somatic_neoantigen`).
  - `PMID 38618958` (`JCI 2024 MCC`): `1,296` MCPyV viral multimers (`90` pos / `1,206` neg).
  - `PMID 34927080` (`Gartner 2021 NCI`): `8,668` novel screened TIL assays (`119` pos / `8,549`
    neg), `4,558` overlapping rows deduplicated while enriching `3,934 / 7,494` Parkhurst 2019
    (`PMID 31164343`) rows in-place with matched WT peptides.
  - `antigen_origin` classified `96.6%` (`556,515 / 576,045`) across `viral` (`221,292`),
    `bacterial` (`116,882`), `other_foreign` (`78,575`), `host_self` (`65,479`),
    `somatic_neoantigen` (`56,527`), `parasitic_or_protozoan` (`15,491`), `fungal` (`2,269`);
    `31,018` rows with matched WT peptides; `102,451` rows with `host_mhc_genotype`.

## #1712 Multi-lab TIMS Ion Mobility (1/K0, RT, Charge) & standardized PTM MS physics (2.206.0)

- [x] Bump `hitlist/quantitative_ms.py` `SCHEMA_VERSION` from `5` to `6` and add canonical
  standardized PTM columns (`peptide_modifications`, `peptide_modification_sites`, and
  nullable Arrow boolean `has_ptm`) with vectorized multi-engine normalization (`parse_canonical_ptms`
  covering PEAKS, FragPipe `Assigned Modifications`, DIA-NN `UniMod` + named modifications,
  Spectrum Mill `modifications | case_sensitive_seq` + `nterm`, MaxQuant `@pos`, Proteome
  Discoverer `1xTMT6plex`/`2xTMT6plex [K1; K9]`, SureQuant heavy-isotope standards, and
  Stopfer `[S]/[T]/[Y]`) wired into `_finalize_quantitative_frame()`, `load_quantitative_ms()`,
  `training_corpus._harmonize_quantitative_ms_frame()`, and `hitlist/data/parquet_schema_dictionary.yaml`.
- [x] Ingest three independent multi-lab CC-BY 4.0 `timsTOF` immunopeptidomics cohorts into
  `hitlist/data/quantitative_ms.yaml` + `hitlist/quantitative_ms.py` (expanding TIMS coverage
  from 1 lab / Class I only to 4 independent labs across `timsTOF Pro`, `timsTOF Pro 2`,
  `timsTOF SCP`, and `timsTOF Ultra`, DDA-PASEF + DIA-PASEF, HLA-I + HLA-II):
  - `wahle_2023_imbas_diapasef` (`PMID 38043703`, `MSV000092557`, MPI Biochemistry / Mann,
    `timsTOF Ultra`, FragPipe DDA-PASEF sec->min + DIA-NN DIA-PASEF `Q.Value <= 0.01`,
    zero-duplicate run selection across 4 pinned MassIVE FTPS archives, verified Table S1
    4-digit HLA-I genotypes for all 8 plasma donors, `open_cysteinylation`).
  - `phulphagar_2023_timstof_pasef` (`PMID 37142057`, `MSV000091456`, Broad / Carr & Abelin,
    `timsTOF SCP`, Spectrum Mill 8.01 DDA-PASEF, 4 pinned MassIVE FTPS SCP exports covering
    A-375 HLA-I + HLA-II and CPTAC cutaneous melanoma HLA-I; strict `deltaForwardReverseScore > 0`,
    `BCS >= 5/7`, length `8-12`/`12-40`, nuORF-only `score >= 7 & %SPI >= 50`, pure contaminant/Protein-G
    `STRSG` exclusion, precursor-level `1/K0` + localized PTMs).
  - `hofer_2023_tofims_pasef` (`PMID 37978195`, `PXD038782`, Tübingen / Walz & Hofer,
    `timsTOF Pro`, PEAKS 10.6 DDA-PASEF, 12 pinned PRIDE HTTP paired HLA-I `W6/32` + HLA-II
    `Tu39;L243` primary benign human tissue/PBMC/thymus/bone-marrow/spleen CSVs; strict Orbitrap
    exclusion, exact `Mass`/`m/z` charge reconstruction, `1/k0 Range` midpoint, run-matched
    `Area Sample <Fraction>`, and site-localized `M(+15.99)` PTMs).
- [x] Add `tests/test_multilab_tims_and_ptm_physics_1712.py`, verify PTM normalization across
  all `8,301,109` rows (`465,493` PTM rows) of `v13/quantitative_ms.parquet` and end-to-end
  real-data ingestion of all 3 new TIMS studies, run `./develop.sh`, `./format.sh`, `./lint.sh`,
  and pytest (`106 passed`).

### Review (`#1712`, `2.206.0`)
- Full-corpus PTM stress test across all `8,301,109` rows (`465,493` raw PTM rows) of frozen
  `v13/quantitative_ms.parquet` completed in `3.13s` with **`99.969%`** (`465,347 / 465,493`,
  only `146` `other_ptm`) canonically classified (`met_ox`: `274,578`, `deamidation_nq`: `69,589`,
  `cys_carbamidomethyl`: `50,270`, `cys_cysteinylation`: `42,565`, `pyro_glu`: `18,684`,
  `tmt_label`: `18,253`, `nterm_acetylation`: `12,483`, `phospho_sty`: `5,002`, `silac_heavy`:
  `1,513`) and `80.1%` (`372,711`) exact 1-based site-localized.
- End-to-end real-data ingestion audit on SHA-256-verified public downloads:
  - `wahle_2023_imbas_diapasef`: `287,477` rows (`46,440` unique peptides, `125` unique runs,
    `192,879` DIA-PASEF + `94,598` DDA-PASEF, `100%` `1/K0` `0.618..1.581`, `100%` `RT_min`
    `2.35..29.94`, `25,495 / 25,495` 100%-localized PTMs, `100%` 8-donor verified HLA-I).
  - `phulphagar_2023_timstof_pasef`: `558,387` rows (`104,776` unique peptides, `54` runs,
    `335,884` HLA-I + `222,503` HLA-II, `100%` `1/K0` `0.612..1.728`, `100%` `RT_min`, `956`
    low-scoring `nuORFdb_human`-only PSMs filtered per Methods, `100%` localized PTMs).
  - `hofer_2023_tofims_pasef`: `111,836` rows (`85,029` unique peptides, `36` runs, `61,776`
    HLA-I + `50,060` HLA-II, `0` charge reconstruction errors, `100%` `1/K0` `0.632..1.593`,
    `100%` `RT_min` `2.25..58.87`, `11,396 / 11,396` 100%-localized `met_ox`).
- Combined 4-lab TIMS IM coverage rises from `594,916` (1 lab, Class I only) to `1,552,616`
  rows across 4 labs, all 4 Bruker TIMS platforms, DDA-PASEF + DIA-PASEF, and `272,563` Class II
  TIMS precursor rows.

## #1709 Class II stability, ±HLA-DM paired arms, #1242/#1243/#1718 audits, & Jappe 2020 Tm (2.205.0)

- [x] Filed and resolved `#1718`: proved all `168` `PMID 22394599` (`reference/1025139`,
  Steinitz et al., *Blood* 2012, `148` numeric = `83.1%` of `v13` Class II `half_life`)
  are ProImmune REVEAL association on-rate half-times (`t1/2_on`, inverted stability sign:
  `Positive-High` median `322.5 min` vs `Negative` median `9,600–15,000 min`,
  `Spearman(val, IC50) = +0.560`). Extended `hitlist/binding_assay_context.py::review_binding_targets`
  + `refresh_binding_targets` with reference-scoped target reviews and added `PMID 22394599`
  to `hitlist/data/binding_target_reviews.yaml` (`pmhc_association_on_rate_half_time`,
  `non_pmhc_stability_target_excluded`, preserving raw rows verbatim in `binding.parquet`).
- [x] Resolved `#1242`: fixed `hitlist/stability_context.py::_extract_catalyst_context()` to
  disambiguate comparator mentions (`"changed to <X> in the presence of HLA-DM"` ->
  intrinsic `catalyst_context="none"`, `reported_intrinsic_with_comparator`) from primary
  `+HLA-DM` measurements and added `catalyst_conc_um`/`catalyst_conc_status`. Added
  declarative `stability_comparator_arms` in `hitlist/data/binding_sources.yaml` and
  idempotent `expand_stability_comparator_arms()` in `hitlist/binding_sources.py` (wired into
  `builder.py` and `training_corpus.py`), expanding all `87` paired `+1.0 uM HLA-DM`
  (`pH 5.5`, `37 °C`, `50 mM NaCl`) rows from `PMID 22966084` (`PMC3466378` Table II,
  including footnote row 42 `assay/2008724`).
- [x] Resolved `#1243`: added non-destructive unit-QC reviews (`preserve_raw_do_not_convert`)
  to `hitlist/data/binding_unit_reviews.yaml` for `PMID 22966084` Table III (`16` assays,
  `unit_suspect_header_vs_deposit_conflict`), `PMID 21257290` Table 4 `off_rate` (`12` assays,
  `unit_suspect_rate_scale_conflict`), and `PMID 36423003` Table 2 positive BoLA-I `half_life`
  (`18` assays, `unit_suspect_hours_as_minutes`, separating the `48` blanks and `10` literal zeros).
- [x] Extended `#1615` / `#1709` biophysical covariates and open-access stability/Tm sources:
  added `hitlist/data/stability_study_covariates.yaml` (primary-source `pH`, `T`, `salt_mm`,
  `catalyst_context`, and `thermal_endpoint_subtype` study-scope backfill raising Class II
  `assay_ph` coverage to `230/313` across `pH 5.3/5.4/5.5/7.4`), fixed `thermofluor` /
  `tryptophan fluorescence` / `tm_thermal_ip_ms` detection, registered non-bundled CC-BY 4.0
  `jappe_2020_thermostability` (`PMC7726561`, `PMID 33298915`: `2,720` `Tm` across
  `HLA-A*02:01`/`B*07:02`/`C*04:01` + `96` paired `37 °C` `t1/2`, per-member Excel SHA-256
  verified) and CC-BY 4.0 `pmc_open_stability_tables` (`PMC3471970` `pH 7.4` `I-Ad` `t1/2` +
  `PMC10552778` `HLA-E*01:03` `nanoDSF` `Tm`).
- [x] Added `tests/test_stability_curation_and_tm_1709.py`, verified real-corpus end-to-end
  audit (`31,189` accepted stability rows, `0/168` `PMID 22394599` accepted, `+87` paired
  `+HLA-DM` arms, `2,816` SHA-256-verified Jappe 2020 rows, `3,803` thermal rows), and ran
  `./develop.sh`, `./format.sh`, `./lint.sh`, and pytest.

### Review (`#1709`, `#1242`, `#1243`, `#1718`, `2.205.0`)
- Verified `./develop.sh`, `./format.sh`, `./lint.sh`, and stability/binding/downloads/training
  unit tests pass cleanly on `2.205.0`.

## #1708 Expand quantitative MHC Class II binding coverage and censoring audits (2.204.0)

- [x] Add `#986`-compliant declarative binding source registry `hitlist/data/binding_sources.yaml`
  pinning the DTU `NetMHCIIpan-4.3` public BA training archive (`netmhciipan43_ba`,
  `url`, `size_bytes: 139429949`, `sha256: 876062f827777b8a4f12d16bd8ec3e3089e4c4672eb09a41c5010a015931f94f`,
  and all 5 `c000_ba`–`c004_ba` member SHA-256s/line counts totaling `129,110` rows across `80`
  Class II alleles: HLA-DR `85,416`, HLA-DQ `25,191`, HLA-DP `15,378`, H-2 `3,125`; non-bundled,
  `benchmark_partition: netmhciipan43_public_ba_training`).
- [x] Add shared external binding loader `hitlist/binding_sources.py` (`scan_netmhciipan43_ba_binding`,
  skipping `c00*_el` MS files; mathematically honest `1 - log(IC50)/log(50000)` back-transform mapping
  `y <= 0.0 -> >= 50000.0 nM`, `y >= 1.0 -> <= 1.0 nM`, interior `0 < y < 1` with blank operator and
  explicit `censoring_evidence_status`; IEDB-first `deduplicate_netmhciipan43_ba_against_binding` with
  `provenance.redirect` + reverse links `netmhciipan43_overlap_status`/`netmhciipan43_source_records`).
- [x] Wire `netmhciipan43_ba` into `hitlist/downloads.py` (`FETCHABLE_DATASETS`,
  `_OPTIONAL_DATA_SOURCES`, `_classify_catalog_entry`), `hitlist/builder.py` (`build_dataset`),
  `hitlist/model_training.py` (`NETMHCIIPAN43_BA_PROVENANCE_COLUMNS`, `#1625`-style
  `netmhciipan43_public_ba_training` benchmark+contributor exclusion, automatic method/granularity
  refresh), and `hitlist/training_corpus.py` (`allow_mutant_mhc: bool = False` opt-in +
  `netmhciipan43_public_ba_training` leak guard in `verify_training_corpus()`).
- [x] Extend `hitlist/binding_assay_context.py::review_binding_censoring()` non-destructively with
  `suspected_upper_limit_heap_study_negative_max` (cross-allele study ceiling heaping) and
  `measurement_granularity_status` (`continuous_or_unflagged`, `binned_decade_scale_unreviewed`,
  `interval_range_comment_unreviewed`, `non_quantitative`) while preserving all raw values and
  existing LOCI / per-cell review contracts.
- [x] Add `tests/test_netmhciipan43_ba_and_class2_censoring_1708.py`, verify real-corpus ingestion
  against `NetMHCIIpan_train.tar.gz` + local `binding.parquet` (`129,110` scanned, `80/80` alleles
  resolved, `57,946` primary IEDB overlaps deduplicated, **`71,164` novel Class II rows** including
  `+5,827` `>= 50,000 nM` right-censored non-binders and `5,253` peptides absent from raw IEDB;
  `11` cross-allele ceiling rows, `1,391` decade-binned rows, `95` range-comment rows flagged), and
  run `./develop.sh`, `./format.sh`, `./lint.sh`, and pytest.

### Review (`#1708`, `2.204.0`)
- Verified `./develop.sh`, `./format.sh`, `./lint.sh`, and binding/training-corpus unit tests pass
  after rebasing cleanly onto `2.203.0` (`main` `a13a9eb`).

## #1560 Bashirova tapasin_dependence_score & #1557 Meurer HLA-DM-negative arms (2.203.0)

- [x] Fix `#1560`: renamed Bashirova 2020 (`PMID 33097667`) metric from
  `tapasin_independence_score` to `tapasin_dependence_score` across
  `hitlist/processing_assays.py`, `hitlist/data/processing_assays.yaml`,
  `hitlist/training_corpus.py` (`_harmonize_processing_assays_frame()` also
  normalizes legacy frozen Bashirova rows), and `tests/test_processing_assays.py`,
  preserving all 97 `MFI(Tpn+)/MFI(Tpn-)` ratios, `sd`, and `log2(ratio)`.
- [x] Fix `#1557`: added `condition_background: HLA-DM_negative` to the four
  DM-negative Meurer 2021 (`PMID 33025005`) arms (`dp10_a`, `dp10_b`, `dp402_a`,
  `dp402_b`) in `hitlist/data/pmid_overrides.yaml` (keeping
  `condition_knockout_genes` empty to separate background absence from knockout
  and keeping all six `*_dm_*` arms DM-positive), and extended
  `hitlist/training_corpus.py::derive_sample_processing_stages()` with
  `condition_background` and `condition_transduction`.
- [x] Added `tests/test_bashirova_tapasin_and_meurer_dm_1560_1557.py`, audited
  all 10 Meurer arms across the Dec 17 corpus (`21,547` qMS rows / `12,375`
  DM-negative qMS rows / `11,906` DM-negative MS rows, `0` mismatches), and ran
  `./develop.sh`, `./format.sh`, `./lint.sh`, and focused pytest.

### Review (`#1560`, `#1557`, `2.203.0`)
- Verified `28` unit tests (`31` total including integration) across
  `test_bashirova_tapasin_and_meurer_dm_1560_1557.py`,
  `test_processing_assays.py`, and `test_training_corpus.py`, plus `./lint.sh`
  and `./develop.sh`.

## #1588 Sim 2023 KIR2DS4/assay roles & #1563 Lampen 2013 K562/capture provenance (2.202.0)

- [x] Fix `#1588`: updated `sim_2023_kir_hlac` in `hitlist/data/processing_assays.yaml`
  to include all five receptors (`KIR2DL1`, `KIR2DL2`, `KIR2DL3`, `KIR2DS1`, `KIR2DS4`),
  added `mhc_surface_stabilization` and `nk_degranulation_ifng` assay modes, pinned
  versioned bioRxiv `preprint_reference` (`10.1101/2023.02.06.527249v1`, `2023-02-06`),
  and separated `assay_roles` (`flow_cytometry_screen`, `spr_receptor_binding`,
  `nk_functional_readout`) while preserving `access_gated_or_manual_download` and
  `aaas_subscription_paywall`.
- [x] Fix `#1563`: restored `cell_name: K562`, `condition_mhc_context: mhc_transfectant`,
  `condition_background: TAP_deficient`, Tier-2 `depmap_rna` `K562` expression proxy,
  and `W6/32` + `LTQ-FT Ultra` (`capture_reference: https://www.iedb.org/assay/2856154`)
  on `PMID 22898188` across `pmid_overrides.yaml`, `ms_acquisition.yaml`,
  `ms_capture_roles.yaml`, `ms_capture.py` (allow `"non-classical"` role),
  `species_contexts.yaml`, and `training_corpus._refresh_curated_sample_context()`.
- [x] Added `tests/test_sim_kir2ds4_and_lampen_k562_1588_1563.py`, verified exact
  Dec 17 corpus sample diff (only `pmid22898188:601d72c90be9` changed expression
  anchor from `HPA:bone marrow` tier 5 to `K562` `depmap_rna` tier 2 proxy), and
  ran `./develop.sh`, `./format.sh`, `./lint.sh`, and focused pytest.

### Review (`#1588`, `#1563`, `2.202.0`)
- Verified `36` unit tests across `test_sim_kir2ds4_and_lampen_k562_1588_1563.py`,
  `test_processing_assays.py`, `test_ms_capture_roles.py`,
  `test_ms_capture_attributions.py`, and `test_training_corpus.py` (plus `122`
  combined tests across prior full sweep), `./lint.sh`, and `./develop.sh`.

## #1702 and #1705 CI flake fix and memory-isolated integration sharding (2.201.0)

- [x] Fix `#1705`: root-caused hosted-runner `55m0s` drops in `Tests/integration`
  via heartbeat diagnostics (`51668814221`: `14.8 GiB` session-scoped
  `full_observations_df` stayed resident while `test_bulk_proteomics.py` and
  standalone `test_export.py` pushed working set to `14.98 GiB` RAM + `7.64 GiB`
  swap, leaving `140 MB` `MemAvailable`). Added exhaustive disjoint
  `--integration-shard={all,full_observations,standalone}` partitioning in
  `tests/conftest.py`, split `.github/workflows/tests.yml`'s `integration` into
  two parallel matrix shards (merging both shards + unit in `Tests/coverage`),
  and split `.github/workflows/release-build.yml`'s integration phase into two
  fresh-process checkpointed steps.
- [x] Fix `#1702`: raised subprocess startup (`30s`) and parent reap (`45s`,
  strictly exceeding `paired_build_benchmark.py`'s internal `15s` SIGTERM ->
  SIGKILL grace period) timeouts in `tests/test_benchmark_network.py` with
  `SIGKILL` fallback in `finally:`.
- [x] Extend `tests/test_release_diagnostics.py` to assert exhaustive disjoint
  sharding (`full_observations ∪ standalone == all`, `∩ == ∅`) and updated
  workflow contracts; run `./develop.sh`, `./format.sh`, `./lint.sh`, and
  pytest; open PR, merge, and deploy `2.201.0` to PyPI.

### Review (`#1702`, `#1705`, `2.201.0`)
- Verified `--integration-shard=full_observations` and `--integration-shard=standalone`
  exhaustively partition all `121` collected `-m integration` tests with zero
  overlap and zero dropped tests.
- First PR CI run (`51703671929`) proved `standalone` sharding works (`10m48s`,
  swap peak dropped from `6.66 GiB` to `1.96 GiB`) and `Release build` passed
  both shards in `24m08s` (`full_observations` in `3m33s` with `0.61 GiB` swap),
  while `Tests/integration (full_observations)` still hit the exact runner-loss
  signature (`40m01s` = `timeout-minutes: 35` + `5m` cancel grace, `log not found`).
- Root-caused the remaining `full_observations` spike:
  1. `tests/conftest.py::full_observations_df` skipped Arrow mmap under serial
     `-n 0` (`worker_id == "master"`), holding `~12 GiB` in un-evictable heap RAM
     instead of clean file-backed mmap pages (`getbasetemp() / "full_observations_df.arrow"`).
  2. `tests/test_export.py::test_generate_observations_parquet_export` ran
     `loaded = pd.read_parquet(out)` on all `6.83M` rows on top of
     `full_observations_df`, doubling RAM to `~24+ GiB`; replaced with Parquet
     metadata verification + row-group 0 full-column pandas readback +
     `gc.collect()` / `pa.default_memory_pool().release_unused()`.
  3. Added `--child-oom-score-adj 500` to `scripts/release_diagnostics.py` (and
     wired into both `tests.yml` and `release-build.yml` integration gates) so
     the Linux OOM killer is guaranteed to terminate `pytest` before
     `Runner.Worker`, preserving logs and `if: always()` diagnostics.

## #1617 Source-protein subcellular localization and sample-matched TPM linkage (2.200.0)

- [x] Add shared modality module `hitlist/subcellular_localization.py` mapping
  curated UniProtKB/Swiss-Prot `Subcellular location [CC]` (separating
  `er_lumen` vs. `er_membrane` and stripping `Note=` prose) and Human Protein
  Atlas `subcellular_location.tsv.zip` onto canonical compartments (`cytosol`,
  `nucleus`, `er_lumen`, `er_membrane`, `er`, `golgi`, `plasma_membrane`,
  `secreted`, `endosome_lysosome`, `mitochondria`, `unknown`) with strict
  species isolation (no cross-species symbol borrowing).
- [x] Register opt-in external downloads `hpa_subcellular_location` (pinned
  SHA-256 `f01de8b4...`, CC BY-SA 3.0) and `uniprot_human_subcellular`
  (CC BY 4.0) in `hitlist/downloads.py` without bundling non-Apache-2.0 files
  into the distribution.
- [x] Add strict 1:1 `gene_name -> ENSG` backfill
  (`backfill_line_expression_gene_ids()`), compact FK bridge builder
  (`build_sample_expression_links()`), and predicate-pushdown `(sample_id,
  gene_id) -> tpm` query API (`query_sample_gene_tpm()`) in
  `hitlist/line_expression.py`.
- [x] Export `host_protein_sequences.parquet` (annotated with localization +
  `gene_id`/`gene_name`) and `sample_expression_links.parquet` (with streaming
  `depmap_rna` `ENSG` backfill) in `hitlist/training_corpus.py`, verify both
  in `verify_training_corpus()`, update `parquet_schema_dictionary.yaml` and
  `docs/model-training.md`, and add unit tests in
  `tests/test_subcellular_localization_and_tpm_1617.py`.
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, `mkdocs build --strict`,
  and pytest; open PR, merge, and deploy `2.200.0` to PyPI.

### Review (`#1617`, `2.200.0`)
- Verified on immutable `2026-12-17T21-04-53Z` bundle (`225,585` host proteins,
  `96,638` human proteins) with UniProt Swiss-Prot + HPA reference downloads:
  - `93,076 / 96,638` (`96.31%`) human host proteins annotated in `9.04s`
    (`63,180` `uniprot+hpa`, `19,405` `uniprot`, `10,491` `hpa`, `3,562`
    `unreported`), with `0` cross-species false annotations on non-human
    proteomes; key controls verified (`CALR` -> `er_lumen`, `TAP1`/`TAP2`/
    `TAPBP`/`ERAP1` -> `er_membrane`, `B2M` -> `secreted`, `ACTB` -> `cytosol`).
  - Strict 1:1 `ENSG` backfill populates `2,052,852 / 2,226,388` (`92.21%`)
    `depmap_rna` rows (up from `0.00%`) with zero multi-`ENSG` collisions.
  - `sample_expression_links.parquet` links `4,110 / 5,098` (`80.6%`) samples
    across `145` distinct `(line_key, expression_backend)` profiles (`gtex_rnaseq`:
    `2,701`, `depmap_rna`: `584`, `packaged_rnaseq`: `435`, `hpa_tissue`: `277`,
    `encode_rnaseq`: `113`), matching `has_line_expression == True` exactly.

## #1616 Explicit NK/KIR/LILRB receptor columns and structured T-cell covariates (2.199.0)

- [x] Add canonical receptor vocabulary (`CANONICAL_CORECEPTOR_VALUES`,
  `CORECEPTOR_RECEPTOR_GENE_MAP`, `resolve_canonical_coreceptor()`,
  `attach_canonical_coreceptor_columns()`) in `hitlist/species_contexts.py`.
- [x] Populate nullable `coreceptor` and `receptor_gene` on
  `hitlist/processing_assays.py` (including Huisman 2023, Lin 2023, Sim 2021,
  and single-positive Murakoshi 2025 KIR gates, leaving dual-positive
  `2DL2+2DS2+2DL3-` and KIR-negative `2DL2-2DS2-2DL3-` gates null) and
  backfill in `hitlist/training_corpus.py`.
- [x] Add nullable `coreceptor`, `receptor_gene`, `antigen_delivery`,
  `culture_protocol`, `in_vivo_exposure`, and `apc_context` with strict
  classifiers on `hitlist/tcell_immunogenicity.py`, update
  `hitlist/data/parquet_schema_dictionary.yaml` and `docs/model-training.md`.
- [x] Add unit tests in `tests/test_nk_kir_tcell_covariates_1616.py`, verify on
  real `v13/processing_assays.parquet` (`52,025 / 52,073` = `99.91%` NK/KIR
  rows resolved, exact `48` dual-positive/negative gates null, `0` false
  positives), run `./develop.sh`, `./format.sh`, `./lint.sh`,
  `mkdocs build --strict`, and pytest; open PR, merge, and deploy `2.199.0`.

### Review (`#1616`, `2.199.0`)
- Verified across all `1,370,026` rows of frozen `v13/processing_assays.parquet`:
  `52,025 / 52,073` (`99.91%`) NK/KIR receptor rows resolved cleanly
  (`NKG2C_CD94`: `28,585`, `NKG2A_CD94`: `23,150`, `KIR2DL2`: `144`,
  `KIR2DL3`: `126`, `KIR2DS2`: `20`), only the exact `48` ambiguous
  dual-positive (`2DL2+2DS2+2DL3-`) / KIR-negative (`2DL2-2DS2-2DL3-`) donor
  gates stay `<NA>`, and `0` non-NK/KIR processing assays receive false
  coreceptor assignments.
- T-cell protocol covariates (`antigen_delivery`, `culture_protocol`,
  `in_vivo_exposure`, `apc_context`) and `coreceptor` (`CD8` / `CD4`) strictly
  leave unreported fields `<NA>` instead of guessing.

## #1615 Continuous physical assay covariates & direct Tm vs Td50 separation (2.198.0)

- [x] Harden `hitlist/stability_context.py` (coordinating `#1192` and `#1252`):
  export evidence-backed numeric `assay_temperature_c`, `assay_ph`,
  `incubation_time_min`, `salt_mm`, and `peptide_conc_um` with paired
  `*_status` provenance (`reported`, `protocol_default`, `ambiguous_multiple`,
  `thermal_endpoint_not_condition`, `unreported`), normalize `ºC`/`&#186;C`/`4oC`,
  reject thermal endpoints / ± uncertainties / ΔTm shifts / `C-terminal` /
  multi-condition comments / IC50 cutoffs, and classify `thermal_endpoint_subtype`
  (`tm_dsf`, `tm_cd`, `tm_dsc`, `tm_fluorescence`, `td50`).
- [x] Export `PHYSICAL_COVARIATE_COLUMNS` on `binding_affinity.parquet`
  (`allow_protocol_defaults=False`) and extended `STABILITY_COVARIATE_COLUMNS`
  on `pmhc_stability.parquet` via shared `attach_physical_assay_covariates()`,
  and update `hitlist/data/parquet_schema_dictionary.yaml` and
  `docs/model-training.md`.
- [x] Add regression tests in `tests/test_physical_assay_covariates_1615.py`,
  verify across all `962,109` rows of frozen `binding.parquet`, run
  `./develop.sh`, `./format.sh`, `./lint.sh`, `mkdocs build --strict`, and
  pytest; open PR, merge, and deploy `2.198.0` to PyPI.

### Review (`#1615`, `2.198.0`)
- Full-corpus verification across all `962,109` rows of frozen
  `2026-12-17T21-04-53Z/binding.parquet` (`34,958` stability/kinetic +
  `927,151` affinity):
  - All `#1192` controls (`assay/2751476` `±0.9°C`, `assay/2073391` `by 10 °C`,
    `assay/1779827` `44.9 C` Tm, `assay/1778392` `43.1ºC` CD transition) stay
    `NaN` with `assay_temperature_status="thermal_endpoint_not_condition"`;
    only the 2 genuine isothermal thermal assessments (`assay/24220413`,
    `assay/24220411` at `37°C for 170 hours`) populate `assay_temperature_c`.
  - All `#1252` controls (`assay/3477299` `37ºC` -> `37.0` `reported`;
    `assay/1634933` & `1634935` -> `assay_ph=NaN` / `ambiguous_multiple` and
    `catalyst_context="ambiguous"` / `ambiguous_multiple`; `28,660` SPA/BFA
    defaults -> `protocol_default`) verified clean.
  - Direct `Tm` subtypes cleanly separated from `td50`: `597` `tm_dsf`, `363`
    `tm_cd`, `21` `tm_dsc`, `8` `tm_fluorescence` (`989` direct `Tm`) vs.
    `273` `td50`.
  - Affinity reported conditions (`0` protocol defaults, `0` non-standard temps):
    `133` temps, `79` pHs, `129` incubation times, `114` fixed peptide conc.

## #1625 Audit Kim benchmark contributor reuse across frozen affinity splits (2.197.0)

- [x] Add `audit_benchmark_contributor_splits()` in `hitlist/split_audit.py`
  reporting cross-partition benchmark contributor groups strictly separately from
  the biological lineage audit (`cross_partition_reuse`), distinguishing
  `direct_benchmark_record`, `confirmed_redirect`, `ambiguous_match`, and
  `unverified_single_target_overlap`, and auditing inline benchmark exclusion
  coverage against `observation_contributors.parquet`.
- [x] Extend `model_training.prepare_affinity_training_data()` /
  `prepare_stability_training_data()` and `training_corpus.export_training_corpus()`
  with `benchmark_contributors_path` / `exclude_benchmark_partitions`, emit
  `benchmark_contributor_audit` in `split_audit.json`, and verify zero leaked
  benchmark observations in `verify_training_corpus()`.
- [x] Add unit tests in `tests/test_kim2014_benchmark_split_audit_1625.py`,
  verify read-only against immutable frozen `v12` and `v13` archives, run
  `./develop.sh`, `./format.sh`, `./lint.sh`, `mkdocs build --strict`, and
  pytest; open PR, merge, and deploy `2.197.0` to PyPI.

### Review (`#1625`, `2.197.0`)
- Verified `audit_benchmark_contributor_splits()` read-only against immutable
  frozen `v12` (`2026-12-17T00-22-52Z`, `binding_affinity.parquet` SHA-256
  `a3f01390da6366e9e87dff2caea2c97bfc1a5a688a046f898bbcca517b54f6d9`, unchanged)
  and `v13` (`2026-12-17T21-04-53Z`, unchanged): reproduced exact `249` / `516`
  (`239` `train+val`, `10` `test+train`, `source_row == 160662` linking
  `assay/1720991` [test] + `assay/2130782` [train]) on `v12` and `717` / `1,453`
  on `v13`, all classified as `ambiguous_match`, and confirmed `169,307/169,307`
  coverage when `benchmark_contributors_path` is passed alongside
  `exclude_benchmark_partitions=["kim2014_public_training"]`.

## #1671, #1672, #1674, #1675, #1676 Solleder (PMID 35494241) audit cluster (2.196.0)

- [x] `#1671`: Pin MixMHC2pred v1.2 `Alleles_list.txt` (`commit 73ec1751`, 38
  alleles, `sha256` pinned) in `hitlist/data/ms_prediction_reviews.yaml`;
  expose `predictor_catalog_supported` and `s1_grouped_token_match` on
  `expand_ms_prediction_evidence()` confirming all 33 S3 alleles (including
  `DQA1_03_01__DQB1_03_01` and `DQA1_03_03__DQB1_03_01`) were in MixMHC2pred
  v1.2 while keeping `typing_raw`, `predictor_list_raw`, `sample_compatibility`,
  and `sample_prediction` strictly untouched (never splitting 3-chain tokens).
- [x] `#1672`: Audit `CM467` (`CVCL_B4UG`, Chong 2018 `PMID 29242379`) vs.
  `CM647` (Racle S1 / Solleder S1–S2): confirm 100% 11-allele HLA-II genotype
  identity and `PXD012308` SDRF rows 88–98 mapping individual `CM467` to all 11
  `*_CM647_*.raw` files (`4` DR `LB3.1` + `7` pan-II `IVA12`, all `Q Exactive`).
  Resolve DR and pan-II inventories independently on `load_ms_source_memberships`
  (`inventory_audit_status="sdrf_individual_alias_verified"`,
  `canonical_individual="CM467"`) while keeping literal `CM467` vs. `CM647`
  separate (`source_relation="name_conflict"`) with zero genotype transfer.
- [x] `#1674`: Verify PRIDE `PXD012308` raw file accessions for both
  `20180916_QEh1_LC1_SA_JMI_HLADR_3947_GA_R01/R02.raw` files (`8c1a578d...`,
  `ae83517d...`), proving community SDRF rows 26–27 misassigned them to
  `3869-GA_12` while all 21 scored `3947GA_HLA-DR`-only assays match `3947_GA`
  DR alleles (`DRB1*01:01`, `DRB1*13:01`, `DRB3*01:01`, zero `3869_GA`);
  document `3971ORA_HLA-DR` as `dr_only_in_reanalysis_pan_unused` (4 unused
  pan-II files in `PXD012308`, matching `PMC9051626 sec4.3.1`).
- [x] `#1675`: Keep `MCL034_rep1` / `MCL034_rep2` S1 typing links held
  (`typing_status="duplicate_label_hold"`, S1 rows A9–A10 repeat `MCL034_rep1`)
  and explicitly classify the 14 external validation rows with `Delta score < 10`
  (`delta_cutoff_status="below_stated_cutoff"`, `6.18`–`9.80` vs. `sec4.3.1`'s
  stated `>= 10` cutoff) while preserving all reported values and validation role.
- [x] `#1676`: Verify all 15 discovery `(ac)` assays (`Acetyl (Protein N-term)`)
  arise from Abelin monoallelic HEK293 MAPTAC protein N-termini (pos 1 or 2)
  and are absent from IEDB (`0` `ACET` rows in PMID `35494241`); keep direct
  confidence transfer withheld (`material_match=False`) and expose
  `material_mismatch_reason="unrepresented_protein_nterm_acetylation"` while
  retaining S2 scores on the published form.
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, `mkdocs build --strict`,
  offline unit tests, and full `v12`/`v13` replay; open PR, merge, and deploy
  `2.196.0` to PyPI.

### Review (Solleder cluster `2.196.0`)
- Verified all five issues (`#1671`, `#1672`, `#1674`, `#1675`, `#1676`) directly
  against Solleder et al. (`PMC9051626`, `mmc2.xlsx` S1, `mmc3.xlsx` S2,
  `mmc4.xlsx` S3), `GfellerLab/MixMHC2pred` commit `73ec1751` (v1.2
  `Alleles_list.txt`, 38 alleles), PRIDE `PXD012308` file API (134 files) +
  community SDRF, and PRIDE `PXD004746` sample file map.
- Verified identical replay across both frozen December 17 archives
  (`2026-12-17T00-22-52Z` / `v12` and `2026-12-17T21-04-53Z` / `v13`): `3,957`
  PMID `35494241` observations -> `10,350` expanded comparison rows; all `261`
  `typed_not_listed` rows (`201` paired typed-only assays) have
  `predictor_catalog_supported=True` and `sample_prediction=NaN`, with `26`
  (`16` paired typed-only) flagging `s1_grouped_token_match=True`; `335`
  site-matched `CM467` assays retain `source_relation="name_conflict"`; `15`
  `(ac)` discovery assays carry
  `material_mismatch_reason="unrepresented_protein_nterm_acetylation"` with
  `material_match=False` and `ms_pep=NaN` (`3,719` full-material matches
  unaffected); `load_ms_source_memberships(35494241)` resolves `CM647_HLA-DR`
  (173), `CM647_HLA-II` (221), `3947GA_HLA-DR` (50), and `3971ORA_HLA-DR` (20)
  while keeping `MCL034_rep1`/`MCL034_rep2` held (`duplicate_label_hold`) and
  flagging all `14` external validation rows with `Delta score < 10`
  (`delta_cutoff_status="below_stated_cutoff"`).

## #1696 and #1643 CI and clean-main release reliability (2.195.0)

- [x] Fix `#1696` (and the identical latent flake in
  `.github/workflows/perturbation-quantities.yml`): set
  `INTEGRATION_PER_WORKER_GB: "4"` on both source-only qualification workflows
  so `ubuntu-latest` (~13.9–14.3 GiB `MemAvailable`) does not abort a ~355 MB
  qualification test against the 14 GiB full-corpus guard.
- [x] Fix `#1643`: add `--integration-only` to `test.sh` (preserving the full
  integration memory preflight guard, `-vv`, and worker cap), add durable
  `phase.json` / `phase_history` tracking and `fsync` on phase transitions and
  heartbeats in `scripts/release_diagnostics.py`, set `PYTHONUNBUFFERED: "1"`
  in `.github/workflows/release-build.yml`, and checkpoint off-runner
  diagnostics artifacts after `Format, lint, and unit gate` and after
  `Integration gate` so sudden runner loss retains last-known phase and
  resource evidence while keeping every lint, unit, integration, license,
  `twine check`, and `release_artifacts.py` gate intact.
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, and unit tests; open PR,
  verify live CI (including `NetMHCstabpan stability`, `Perturbation
  quantities`, `Tests`, and `Release build`), merge, and deploy `2.195.0` to
  PyPI.

### Review

- Bounded `INTEGRATION_PER_WORKER_GB: "4"` on both source-only qualification
  workflows (`.github/workflows/netmhcstabpan-stability.yml` and
  `.github/workflows/perturbation-quantities.yml`), keeping `test.sh`'s memory
  preflight active without flaking when `ubuntu-latest` `MemAvailable` hovers
  just under the 14 GiB full-corpus floor (`#1696`).
- Added `--integration-only` to `test.sh` (keeping `INTEGRATION_PER_WORKER_GB`,
  `TEST_SH_INTEGRATION_MAX`, `-vv`, and `--retry-memory` intact while
  rejecting `--all --integration-only`).
- Extended `scripts/release_diagnostics.py` to recognize lint/unit/integration/
  build/license phase transitions, persist atomic `phase.json` +
  `phase_history`, and `fsync` `gate.log` on phase transitions and heartbeats.
- Set `PYTHONUNBUFFERED: "1"` in `.github/workflows/release-build.yml` and
  split the monolithic gate into three checkpointed steps with off-runner
  `actions/upload-artifact@v7` checkpoints after `Format, lint, and unit gate`
  and after `Integration gate` so sudden hosted-runner loss preserves
  last-known phase and memory snapshots while keeping every verification gate
  intact (`#1643`).

## #1661 PMID 41315082 mouse MS assay locator conflict and deposit manifest (2.194.0)

- [x] Verify PMC12764431, ProteomeCentral (`PXD057371` / `MSV000096258` vs
  conflicting `PXD072694` / `MSV000100384`), Nature Immunology ESM workbooks
  (`MOESM3`/`MOESM6`), the 17-entry MassIVE `MSV000096258` result manifest,
  and all 5,720 rows of PMID `41315082` across both December 17 archives
  (`v12` and `v13`).
- [x] Strengthen `ms_capture_stages` validation and material/condition support
  checks (`hitlist/ms_capture.py`, `hitlist/data/pmid_overrides.yaml`,
  `hitlist/observations.py`): require source, organism, disease, and reviewed
  treatment-comment support before claiming study-deposit or conflict
  reassignment; preserve verbatim `assay_location_in_reference` (`MSV000100384`)
  and surface `capture_accession_pxd` (`PXD057371`),
  `capture_conflicting_accession` (`MSV000100384`),
  `capture_conflicting_pxd` (`PXD072694`), and `capture_conflicting_reference`
  explicitly on conflict rows only.
- [x] Bundle the SHA-256-verified 17-entry `MSV000096258` MassIVE result
  manifest (`hitlist/data/supplementary/ms_experiment_files_41315082.csv`,
  `hitlist/data/ms_experiment_reviews.yaml`, `hitlist/ms_experiments.py`) via
  `load_ms_acquisition_files(41315082)` with `file_match_status =
  "project_manifest_only"` and no fabricated `assay_iri -> file` join.
- [x] Add comprehensive offline unit tests, replay all 5,720 rows across both
  December 17 archives (`v12` and `v13`), run `./develop.sh`, `./format.sh`,
  `./lint.sh`, and tests; open PR, merge, and deploy `2.194.0` to PyPI.

### Review

- Verified `PMC12764431` (`S5`, `S22`, `S38`, `S45`), ProteomeCentral
  (`PXD057371` / `MSV000096258` vs. conflicting `PXD072694` / `MSV000100384`,
  an unrelated bacterial vaccine study on `timsTOF Pro 2` with `Mus musculus`
  and `Staphylococcus aureus` and 0 converted `.mzTab` files), Nature
  Immunology ESM workbooks (`MOESM3`/`MOESM6`), and the 17-entry MassIVE
  `MSV000096258` `view_result_list` manifest (`source_sha256` pinned).
- Preserved verbatim `assay_location_in_reference = "MSV000100384"` on all
  1,150 mouse rows while exposing `capture_accession = "MSV000096258"`,
  `capture_accession_pxd = "PXD057371"`, `capture_accession_status =
  "reported_conflict"`, `capture_conflicting_accession = "MSV000100384"`,
  `capture_conflicting_pxd = "PXD072694"`, and `capture_conflicting_reference`
  explicitly on conflict rows only, gated on source, organism, disease, and
  reviewed treatment-comment support.
- Bundled the SHA-256-verified 17-entry `MSV000096258` manifest via
  `load_ms_acquisition_files(41315082)` (`file_match_status =
  "project_manifest_only"`, no `assay_iri` join; individual MassIVE `.mzTab`
  downloads return HTTP 429 and FTP times out, and three replicate series
  `Wan_8321`, `Wan_8329`, `Wan_8333` share each mouse treatment arm).
- Replayed all 5,720 rows across both December 17 archives (`v12` and `v13`):
  2,059 DQ (`1a3`), 2,511 DR (`L243`), 1,150 mouse I-A (`AG2.42.7`, all
  `reported_conflict`), 3 parent samples preserved, human
  `cohort_and_timepoint` pooling and mouse `capture_treatments` intact across
  `load_observations`, `generate_observations_table`, `export_training_corpus`,
  and `prepare_ms_training_data`.

## #1651 Align training corpus split validation with lineage partition requirements (2.193.0)

- [x] Allow inactive (`0.0`-weight) partitions end-to-end across
  `assign_lineage_grouped_splits` (`hitlist/split_audit.py`),
  `export_training_corpus` / `_assign_joint_splits` / `verify_training_corpus`
  (`hitlist/training_corpus.py`), and `hitlist export training-corpus`
  (`hitlist/cli_export.py`), while rejecting negative, non-finite, boolean,
  wrong-length, or non-unit-sum fractions upfront with aligned error messages.
- [x] Ensure `default_partition` falls back to the highest-weight active
  partition (never an inactive `0.0` partition), preserve
  `lineage_registry_sha256` on single-partition splits, and verify active
  partition membership in `verify_training_corpus`.
- [x] Add comprehensive unit tests covering `(0, 0, 1)`, `(1, 0, 0)`,
  `(0, 1, 0)`, `(0.8, 0.0, 0.2)`, `(0.9, 0.1, 0.0)`, invalid fraction errors,
  CLI parsing, and direct `assign_lineage_grouped_splits` inactive partitions;
  run `./develop.sh`, `./format.sh`, `./lint.sh`, and tests; open PR, merge,
  and deploy `2.193.0` to PyPI.

### Review

- Aligned `export_training_corpus`, `assign_lineage_grouped_splits`,
  `verify_training_corpus`, and `hitlist export training-corpus` around one
  explicit inactive-partition policy: 3 finite non-negative floats summing to
  `1.0` where `0.0` disables a partition cleanly across all 5 fact tables,
  `samples.parquet`, and `split_audit.json`.
- Replaced hardcoded `"train"` fallback partition defaults with the
  highest-weight active partition so single-partition and no-train exports
  (e.g. `(0, 0, 1)`, `(0, 0.3, 0.7)`) never leak rows into an inactive
  partition.

## #1665 Reconcile MS observation and training export eligibility for SysteMHC reanalyses (2.192.0)

- [x] Audit all 234,068 `systemhc_atlas` rows across 19 PMIDs in `v13`
  `mhc_ligand_ms_observations.parquet` (including PMID `25548167`: 1,030 IEDB
  `positive_result` rows vs 11,195 Atlas `unestablished` rows with missing
  `qualitative_measurement` and `is_ms_observation=False`) and trace all readers
  and exporters (`assays.py`, `builder.py`, `observations.py`, `export.py`,
  `training_corpus.py`, `ml_datasets.py`, `model_training.py`).
- [x] Share `positive_ms_dataset_expression` from `hitlist/assays.py` across
  `observations.py`, `ml_datasets.py`, and `training_corpus.py`, enforce
  established-outcome positive-MS admission in `export_training_corpus`
  (`ms_presentation.parquet` + `samples.parquet` scoping + explicit
  `exclusion_summary.json` reasons), `load_ms_dataset`, and
  `prepare_ms_training_data`, and route unestablished `systemhc_atlas` rows to
  `other_assays.parquet` in `builder.py` without mutating outcomes/material or
  dropping contributor provenance.
- [x] Document the reconciled policy in `docs/assay-modality.md` and
  `docs/model-training.md`, add offline regression coverage in
  `tests/test_systemhc_ms_eligibility_1665.py`, and verify directly against the
  frozen `v13` PMID `25548167` slice and full 19-PMID SysteMHC collection.
- [x] Run `./develop.sh`, `./format.sh`, `./lint.sh`, and unit tests; open PR,
  wait for CI, merge, clean-main Release build, and publish `2.192.0` to PyPI.

### Review

- Replayed frozen `v13` (`2026-12-17T21-04-53Z`) on both PMID `25548167`
  (`1,030` IEDB + `11,195` SysteMHC Atlas) and the full 19-PMID SysteMHC
  collection (`433,476` positive MS + `234,068` SysteMHC Atlas):
  `load_observations`, `generate_observations_table`, `load_ms_dataset`,
  `export_training_corpus` (`ms_presentation.parquet` + `samples.parquet` +
  `exclusion_summary.json`), and `prepare_ms_training_data` now agree 100%
  (`1,030` / `433,476` retained; `11,195` / `234,068` excluded as
  `unestablished_ms_outcome`, `0` SysteMHC rows in `ms_presentation` or
  `samples`).
- `build_observations` now routes unestablished SysteMHC reanalyses to
  `other_assays.parquet` with original missing `qualitative_measurement`,
  material labels, and all contributor links (including same-study and
  within-Atlas redirects) preserved intact.

## #1692 Ambiguous-allele boilerplate filtering and B/T-cell lineage bigrams (2.191.0)

- [x] Run full-corpus empirical audit across both December 17 MS archives (`v12`
  and `v13`, 6,827,588 rows / 22,455 unique attribution patterns) measuring the
  exact impact of filtering constant `antigen_processing_comments` /
  `assay_comments` on `_ambig_mask` and preserving `B cell` / `T cell` bigrams.
- [x] Filter constant `antigen_processing_comments` and `assay_comments` via
  `_ambig_varying` on the ambiguous-`(pmid, allele)` `_select_best_candidate`
  path and preserve `b_cell` / `t_cell` lineage tokens in `_label_tokens` and
  `_identifier_tokens` (`hitlist/export.py`).
- [x] Add declarative curation on the 3 corpus cohorts exposed by the audit
  (`29615400` `cell_name_condition_ids`, `31253788` `cell_name_condition_ids`,
  `33995376` `elution_token_condition_ids` + `arm_resolution: multi_arm_evidence`)
  in `hitlist/data/pmid_overrides.yaml`.
- [x] Verify exact full-corpus before-vs-after diff across both December 17
  archives (`v12` and `v13`) with 100% direct-vs-pattern parity, add offline
  regression tests (`tests/test_ambig_allele_boilerplate_1692.py`), run
  `./develop.sh`, `./format.sh`, `./lint.sh`, and focused unit tests; ready for
  PR, merge, and clean-main PyPI deploy.

### Review

- Full-corpus diff across all 6,827,588 rows in both December 17 archives
  affected exactly 6 studies: eliminated 22,332 cross-species misattributions on
  `29393594` (rat spleens), 1,508+ boilerplate collapses on `33995376` (all
  3,016 rows now exact via `elution_token_condition_ids`), and 141 melanoma line
  collapses on `27600516`; rescued 3 rows on `39147027`; preserved all 9,641
  rows on `29615400` and 22 rows on `31253788` via `cell_name_condition_ids`.
- Zero stuck rows across all `resolved` studies, `engineering_drift_audit == 0`,
  and 100% direct-vs-pattern parity.

## #1687 Reconcile deposited sample labels with primary material and treatment evidence (2.190.0)

- [x] Inventory all 16 documented #1687 studies (`9064319`, `11581311`, `14722359`,
  `21296978`, `21913724`, `24244658`, `25738816`, `27550523`, `27977791`,
  `28159928`, `28314751`, `31156619`, `32002300`, `34741035`, `34880863`,
  `37471146`) across both December 17 MS archives (`v12` and `v13`), deposited
  assay IRIs/comments, primary text excerpts, and existing unit tests.
- [x] Add declarative `cell_name_condition_ids` and
  `antigen_processing_condition_ids` exact-value narrowing alongside
  `disease_condition_ids` in `hitlist/curation.py` and `hitlist/export.py`
  (preserving statement-map precedence on multi-arm `assay_comments`), and file
  follow-up issue #1692 for the ambiguous-allele heuristic boilerplate leak.
- [x] Reconcile `hitlist/data/pmid_overrides.yaml` (all 16 studies, keeping
  existing `condition_id` keys frozen and preserving overlapping multi-arm
  origin where unresolvable) and `hitlist/data/species_contexts.yaml`
  (`9064319` and `32002300`).
- [x] Replay before vs after on both December 17 archives (`v12` and `v13`)
  across both attribution paths (direct + pattern / `build_samples_table`),
  verify `engineering_drift_audit == 0`, `audit_publication_links == []`, and
  `audit_publication_dois == []`, and add offline regression tests.
- [x] Bump version to `2.190.0`, run `./develop.sh`, `./format.sh`,
  `./lint.sh`, and tests; ready for PR, merge, and clean-main PyPI deploy.

### Review

- Reconciled all 16 `#1687` studies against primary full text and deposited
  assay IRIs/comments while preserving all existing `condition_id` keys:
  - Material/treatment/taxonomy fixes: `11581311` (whole C57BL/6 thymus),
    `24244658` (`100 ug/mL` ovalbumin comparator), `25738816` (cultured BMDCs,
    C57BL/6 `Chlamydia trachomatis`), `27977791` (cultured `noncancer_cell_line`
    LSEC line), `31156619` (`p33` transfection, `DMEM`, removed false
    `unperturbed`), `34741035` (cultured BMDCs), `34880863` (cultured BMDC/BMDM
    pulsed with heat-killed *H. capsulatum* yeasts), `37471146` (synovial
    tissue).
  - Arm/routing/species-context reconciliations: `9064319` (mixed thymus +
    BW5147 Kbm8 vs cultured Con A blast Kbm3 + linked native mouse species
    context), `14722359` (mouse-CD1d vs human-CD1d 2-arm split,
    `mhc_transfectant;soluble_mhc`), `21296978` (live 12 vs dead 3 `partial`
    cultured BMDCs via `elution_condition_ids`), `21913724` (60 DC + 30 B-cell
    via `cell_name_condition_ids`, 55 shared B-cell+DC preserved via
    `elution_condition_ids`, added `PolyIC`), `27550523` (4-line split
    `1363mel`/`2048mel`/`2048EBV`/`1102mel`, 12 conjunctive multi-line rows
    preserved, disjunctive `or` + blank kept `pmid_ambiguous`), `28159928`
    (75 AML/CLL/CML `direct_ex_vivo` vs 25 MM `mixed` BMNC/lines), `28314751`
    (49 leukemia `direct_ex_vivo`, 2 normal spleen `direct_ex_vivo`, 1 pooled
    spleen/tonsil/JY `mixed`), `32002300` (`mhc_transfectant;soluble_mhc` +
    linked `devette_2020_hela_pymt_soluble_h2dq` and
    `kretzschmar_2019_fvb_mouse_mmtv_pymt` species contexts).
- Replay across both December 17 archives (`v12` and `v13`, 633 rows across the
  16 PMIDs): 100% direct-vs-pattern attribution parity, `engineering_drift=0`,
  `build_samples_table()` cleanly updates `37 -> 42` sample rows (`27`
  unchanged, `10` misgrouped removed, `15` reconciled added). Filed #1692 for
  the underlying ambiguous-allele heuristic boilerplate leak.

## #1639 Integration CI soft deadline and diagnostics retention (2.189.0)

- [x] Compare `Tests/integration` (`51178321737`) vs `Release build` (`51178375793`)
  timing and resource profiles on the same commit (`a35cdad`): integration CI
  peaked at 15.54 GB RSS with 1,134,418 major page faults (23m40s; >45m on slow
  runners) vs 15.39 GB RSS and 300,744 major page faults (14m56s) in Release
  build, and lacked `-vv`, `--durations`, `release_diagnostics.py`, a soft
  step deadline before the 45-minute platform kill, or `if: always()` artifact
  upload.
- [x] Extend `scripts/release_diagnostics.py` with non-blocking threaded stdout
  consumption, `--timeout-seconds` (SIGTERM + `--kill-grace-seconds` SIGKILL
  escalation, clean exit 124), `--heartbeat-seconds` (atomic `heartbeat.json`
  + live `[diagnostics]` stdout progress), and pytest node / `test.sh` phase
  tracking.
- [x] Wire `scripts/release_diagnostics.py` (`--timeout-seconds 2280`,
  `--heartbeat-seconds 120`), `-vv --durations=25`, cgroup/PSI/dmesg reporting,
  and `if: always()` `hitlist-integration-diagnostics-*` artifact upload into
  `.github/workflows/tests.yml` (preserving full `--cov=hitlist` coverage), plus
  `--timeout-seconds 4920 --heartbeat-seconds 120` in
  `.github/workflows/release-build.yml` (#1643).
- [x] Add unit and workflow contract tests in `tests/test_release_diagnostics.py`,
  bump version to `2.189.0`, run format/lint/tests, merge PR, and publish
  verified clean-main artifacts to PyPI.

### Review

- `Tests/integration` now terminates cleanly at 38 min inside the 45-min job
  limit (leaving 7 min for memory/cgroup/dmesg capture and artifact upload) and
  streams per-test `-vv` output plus 2-minute live memory/swap/last-test
  heartbeats without relaxing tests or `--cov=hitlist`.
- `Release build` also gains 2-minute live heartbeats and an 82-min soft deadline
  inside its 90-min job limit (#1643).

## #1688 Corpus-wide DOI and journal verification (2.188.0)

- [x] Fetch NCBI PubMed `ArticleIdList`, journal, and publication metadata for all
  291 DOI-bearing PMIDs across `pmid_overrides.yaml`, `species_contexts.yaml`,
  and `specimen_lineage.yaml`.
- [x] Repair all 23 mismatched DOIs (and 8 wrong journal names + 4 primary PMCIDs)
  in `pmid_overrides.yaml` notes (the 22 listed in #1688 plus SICI-DOI study
  `10368978`), `15240697` in `species_contexts.yaml`, and 187 occurrences across
  7 studies in `specimen_lineage.yaml` (`32350084`, `32938616`, `33968037`,
  `34357683`, `35051231`, `37301199`, `39827205`), preserving all arm keys,
  donor/origin IDs, and sample assignments.
- [x] Add `extract_publication_dois`, `parse_reference_publication_dois`, and
  `audit_publication_dois` in `hitlist/conditions.py`, expand
  `tests/data/condition_publication_ids_1194.csv` to 374 verified NCBI records,
  and add offline unit + full-corpus DOI regressions.
- [x] Bump version to `2.188.0`, refresh editable install, run format/lint/tests,
  merge PR, and deploy verified clean-main artifacts to PyPI.

### Review

- Audited all 291 DOI-bearing PMIDs across `pmid_overrides.yaml`,
  `species_contexts.yaml`, and `specimen_lineage.yaml` against NCBI PubMed XML.
- Pre-edit `audit_publication_dois` on `main` (`a35cdad`) caught all 23
  `pmid_overrides.yaml` note mismatches, `15240697` in `species_contexts.yaml`,
  and 92 contexts (187 total context/entity occurrences) across 7 studies in
  `specimen_lineage.yaml`; post-edit audit returns 0 issues across all three
  registries and `generate_ms_samples_table()` (`1,368 x 159`, only
  `species_context_reference` on `15240697` changed; 158 other columns identical).

## #1194 Primary citations for condition evidence (2.187.0)

- [x] Reproduce the 2.186.0 review queue from all condition references.
  Pin PubMed ArticleIdList and reverse PMC lookups for the 46 parents.
  Check study notes, lineage, other publication pointers listed in #1194
  and already corrected sources for agreement. Keep distinct supporting
  articles identifiable by role. Do not infer a primary PMC ID from a DOI.
- [x] Review all 73 condition claims against the accessible primary text,
  supplementary tables, indexed abstracts and deposited evidence. Record
  specific locators and limitations. Where the source does not support
  a claim, distinguish the deposited statement from the primary evidence
  and track unresolved discrepancies. Preserve measurements and arm keys.
- [x] Repair related current citations in the same change, keeping original
  and corrected publications separate. Check the actual consumers and
  revision rules before changing any existing evidence contract.
- [x] Add offline publication ID regressions covering the curated arms,
  notes and both sample projections. Recheck all primary and secondary PMC
  citations. Compare before and after on both December 17 archives,
  including zero-match arms and repeated citations. Preserve frozen files.
- [x] Bump version, refresh the editable metadata, run focused tests,
  format, lint and full tests. Track CI, merge and clean-main PyPI
  publication with verification on the PR.

### Review

- Reproduced the 2.186.0 review queue (73 `condition_reference` mismatches
  across 46 parent studies): NCBI `ArticleIdList` and reverse PMC lookups
  confirm primary PMCIDs for 43 studies and no PMC record for 3 studies
  (`39232399`, `18802091`, `32928873`, repaired to verified PubMed/DOI
  links without invented PMCIDs).
- Verified all 73 claims against full primary text, supplementary tables,
  indexed abstracts and deposited evidence, repairing 76
  `condition_reference` cells (73 queue arms + explicit supporting-role
  citations on `32897882` [`PMID 41903651 / PMC13156753`] and `39111711`
  [`PMID 28123878 / PMC5215250`]), 44 study notes (including 11 DOI
  mismatches, 5 wrong journal names, and `34171305` `PMC8106687` ->
  `PMC8173604`), `36796642` `aliases.withdrawn_doi`
  (`10.1016/j.mcpro.2021.100110` -> `10.1016/j.mcpro.2021.100111` for
  withdrawn `34126241`, kept distinct from corrected `36796642`),
  `species_contexts.yaml` (`16075062` `PMC1242191` -> `PMC1180544` and
  `39111711` explicit supporting role), and two `evidence_revisions/`
  contract DOIs (`37301199` -> `10.1016/j.immuni.2023.05.009`, `36215666`
  -> `10.15252/embr.202255470`). Confirmed frozen `pmid_overrides_1_78.yaml`
  and already-repaired `kim2014_binding.json`, `systemhc_atlas_180409.json`,
  `31908851`, and `specimen_lineage.yaml` (`32265295` -> `PMC7261815`).
- Kept primary-vs-deposited distinctions explicit in `condition_reference`
  without changing arm keys or row assignments, posted 5 newly discovered
  discrepancies (`25738816`, `9064319`, `21913724`, `32002300`, cultured
  BMDC/BMDM `direct_ex_vivo` tags) to `#1687`, and filed `#1688` for 22
  non-queue note DOI/journal mismatches uncovered by the corpus-wide audit.
- Added `parse_reference_publication_links` and `audit_publication_links`
  in `hitlist/conditions.py` plus offline NCBI fixture
  `tests/data/condition_publication_ids_1194.csv` (175 verified records).
  Verified the audit fails on pre-edit `HEAD` (catching all 76
  `condition_reference` and 3 `species_contexts.yaml` mismatches) and
  passes with 0 issues across `pmid_overrides.yaml`, `species_contexts.yaml`,
  `generate_ms_samples_table()`, and `build_samples_table()`.
- Replayed before vs after across `generate_ms_samples_table()` (`1368 x 159`:
  76 `condition_reference` and 4 `species_context_reference` cells changed,
  157 other columns identical, including 11 zero-match queue arms) and both
  December 17 archives (`2026-12-17T00-22-52Z` v12 and `2026-12-17T21-04-53Z`
  v13: 9,486 queue MS rows -> 105 samples with 93 `condition_reference` and
  2 `species_context_reference` changes and 140 other columns identical;
  47,575 MS rows across extra edited PMIDs -> 15 samples). Neither archive
  changed on disk. Track full suite, CI, merge, and clean-main PyPI
  verification on the PR.

## #1571 and #1572 Study conditions and lineage citations (2.186.0)

- [x] Verify the primary paper identifiers and reported data accessions.
  Enumerate all matching raw arms, default contrasts, lineage contexts
  and distinct linked entities. Compare with the local released MS samples
  by PMID and condition, including the original Neumann observations.
- [x] Remove only the six misplaced Neumann arms and Nanaware's unsupported
  context and origin. Keep all three Neumann groups. Validate across studies
  for identical primary-source condition blocks citing the same paper and
  IEDB assay. Allow reuse of study-local condition names.
- [x] Correct the Atlas citation on every affected context and referenced
  donor and experimental origin. Verify the donor roster against the
  supplement, shared donors between classes and stable lineage keys. Avoid
  changing observation data, other source references or link status.
- [x] Cover raw and default inventories, invalid copies and legitimate
  reuse, and traverse the Atlas graph in regression tests. Compare complete
  pre/post inventories, bump the version, check the editable install, run
  format, lint and focused tests. Track full tests, CI and clean-main
  publication on the PR.

### Review

- NCBI maps PMC11028602 to PMID 23817722 and PMC12624573 to 40684438.
  The pinned IEDB file has 148 Neumann MS assays. The existing MS length
  filter removes only 28531450. The remaining IDs match both releases,
  including HLA-E assay 28531545. Clarify the source and retained counts.
- NCBI maps PMC8047010 to 33854105 and PMC8054196 to 33858848. The latter
  identifies PRIDE PXD019643. Table S1, Patient Details A4:A24
  (jitc-2020-002071supp002.xlsx, SHA-256
  532198b4052d62ee31a842def2fb97487ce573692d443cdd8cc79f050557250e)
  matches all 21 donors in Atlas 2020.12 donors.tsv.gz by cohort and DN
  number. Preserve the Atlas file spellings, including AUT01 vs AUTO
  and the unpadded THY donor numbers.
- The default contrast count fell from 1,367 to 1,361. The full contrast
  and sample inventories fell from 1,374 to 1,368. All retained records
  match. Removed one unsupported context and origin. Corrected 42 Atlas
  contexts and 63 unique entity citations. In both December 17 archives,
  301 samples (269,198 MS rows) join 30 of those contexts by PMID and arm.
- Replayed the archived sample links for 913,107 observations in each
  archive. All keys and assigned lineage agree. Recomputing attribution
  from the 9,556 MS rows in the seven Neumann or affected studies preserves
  each sample ID and condition ID. In two now single-arm thyroid studies,
  134 and 125 rows change from class_pool to single_sample_pmid, and from
  direct_sample_condition to single_arm_study. All 147 Neumann rows agree.
- Reproduced three failures before the fix. Format, lint, types, editable
  install verification and 118 focused tests passed. The local suite started
  with one worker after the memory guard admitted it. No archives changed.

## #1554 Verify the Figure 4 DQ8 beta chain (2.185.0)

- [x] Verify PMID 22013116 and DOI with NCBI. Compare Methods, the printed
  Figure 4 targets and the peptide labels with the pinned complete local
  IEDB and CEDAR inputs. Reconcile the three long pairs and the short
  pair independently. Distinguish measured binding from T-cell assays.
- [x] Verify the six long binding IDs, original pairs and contributor links
  in both December 17 snapshots. Replay the eight records through the
  current builder and compare the restrictions projected by qualification,
  the narrow datasets and the training export before and after review.
- [x] Use the shared restriction review registry. Require the complete
  three-assay DQ8 comparison to agree before approving it. Apply changes
  at assay scope only, retaining provenance and alternate-alpha controls.
  Handle the short pair separately. Preserve source grades, methods,
  modification state, measurement operators and the length review.
- [x] Test partial and mismatched evidence, the two arms, stale and
  repeated qualification, duplicate indexes and archived reads. Check
  that no quantitative labels or memberships are fabricated. Run format,
  lint and strict docs. Track full-suite and clean-main results on the PR.

### Review

- The indexed Methods and Figure 4 caption of PMID 22013116 identify
  DQB1*03:02 in both lysates. The publisher image was inaccessible.
  The binding comparison is independent of T-cell recognition in Figure 3.
- The complete 6,460,481-row IEDB file yielded eight binding records.
  No records matched in the 4,142,891-row CEDAR file. The six longer
  records and IEDB contributors agree across both December 17 archives.
  An isolated rebuild from the eight source records retained all eight.
- Compared with 2.184.1, only 1906491, 1906495 and 1906499 change targets
  in the qualified view. The clean view changes only 1906499. Both views
  keep membership with either deduplication setting. The alternate-alpha
  controls are unchanged. Both training exports admit zero of these records.
- Keep the short pair and method discrepancy on hold in #1684. The
  deposited method, calls and empty values, units and signs are unchanged.
  Format, lint, 50 focused tests and strict docs passed. Record full suite,
  CI and published artifact verification on the PR.

## #1682 Release compatibility with orfdata (2.184.1)

- [x] Reproduce the failed 2.184.0 clean-main collection against 0.78.0.
  Check the definitions in the published 0.40.0 wheel and current release.
- [x] Move registry, manifest, dataset and target imports to their public
  submodules. Keep the two adapters lazy. Patch the same registry lookup
  site in tests. Preserve dependency bounds, scientific data and filter rules.
- [x] Exercise both canine suites, the verification CLI and the DQ regression
  tests against current and minimum orfdata without downgrading shared
  packages. Run format, lint and the full suite. Track the new release
  build and verify both public distributions on the PR.

### Review

- The release runner selected orfdata 0.78.0 after the #1681 PR checks.
  Direct imports reproduce the warning with deprecations as errors.
  The same four definitions are present in the 0.40.0 wheel.
- Both versions passed the verification CLI import and all 36 focused
  canine and DQ tests. The minimum was loaded from a temporary directory.
  The patch changes imports and test doubles only. No dependency, warning
  policy, measurement or acquisition change. Formatting, lint and types
  passed. See the PR for the full run and publication evidence.
- 2.184.0 failed before packaging and was never published. The 2.184.1
  build carries the #1459 review and this import fix together.

## #1459 DQ binding and reciprocal units (2.184.0)

- [x] Verify PMID 28263308 and DOI with NCBI. Read Figure 3d/e, caption,
  Results, Online Methods and available supplementary data. Distinguish
  raw signs, plotted bounds and classification cutoffs. Require primary
  evidence for any corrected quantity. Never derive point estimates from
  bar heights or assign a quantitative sign to the deposited blank cells.
- [x] Reconcile the pinned local IEDB and CEDAR records and both December
  snapshots by assay and contributor. Replay all six assays in isolation.
  Preserve oxidation, target pairs, the broad DQ elution with its own
  evidence and exclusion, and the separate class I control.
- [x] Use shared binding panel and unit review mechanisms for DQ evidence.
  Protect numeric consumers even if they allow modifications, short lengths
  and missing signs. Retain the raw measurements for source inspection.
  Record source and exclusion decisions, document access and test mismatches.
- [x] Test fresh builds, requalification, projections and training exports.
  Compare source and effective values, units, operators and admission across
  all six IDs. Run format, lint, tests and strict docs. Verify release artifacts
  and public install after PR checks and the clean-main build.

### Review

- Both local CSV digests match the registered study audit. Found six of
  6,460,481 IEDB rows and no CEDAR matches among 4,142,891. The two
  December 17 archives contain just A2 for this paper. An isolated fresh
  replay retains five distinct binding contributors. Elution 3198373
  retains pan-DQ evidence before the nine-residue MS exclusion.
- The two DQ2 plot limits are ≤0.01 µM⁻¹. The Methods define nonbinding
  at IC50 >100 µM. Keep that strict rule separate from the inclusive
  plot bin and from the two blank provider operators. DQ8 has no printed
  point values. No concentration, individual bound or detection limit
  is inferred from the group summaries.
- Permitting short, modified peptides and imputing missing signs used to
  admit all four DQ entries as exact nM labels. They now remain available
  for review with no standardized concentration. Both the permissive
  selection and study-subset training export retain A2 at =2.3 nM.
  All existing A2 fields match the baseline. See #1680 for its own review.
- 31 focused tests, strict docs, formatting, lint and types passed. The PR
  records the full suite, clean-main build and public download checks.

## #1400 Class-specific MS quality and experiment provenance (2.183.0)

- [x] Verify the article identity, class means, capture reagents, Table 1,
  supplementary score cells and validation controls from primary sources.
  Check project scope against the PRIDE inventory and community SDRF.
  Distinguish files, fractions and replicates without guessing treatments.
- [x] Reconcile the full local IEDB CSV with both frozen releases by
  identifier, class and material including modification position. Account
  for all source IDs, retained parents, scored memberships and exclusions.
- [x] Scope class acquisition summaries separately from per-assay confidence.
  Replace the blanket infection, instrument and project defaults with
  evidence-backed links. Preserve experiments and overlaps at source
  grain without adding observations, promoting exclusions or changing
  restrictions. Keep source data in shared, checksum-verified registries.
- [x] Test full and narrow reads, fresh and archived sample dimensions,
  re-exports, identity guards, training conservation and the named controls.
  Document counting rules and build a reproducible audit. Run format, lint,
  tests and strict docs. Track CI, clean-main release and PyPI checks on the PR.

### Review

- Matched 150 scores to 137 local IEDB IDs. The v12 and v13 reads and
  fresh build preserve 97 parents, 109 scores and both sample IDs.
  The class II mean changes from 1.65% to 10.37% for 54 parents.
  The 43 class I parents keep 1.65%. All restrictions remain predicted.
- The length filter still excludes 40 class II IDs with 41 scores.
  Two excluded modifications await review in #1678. No assay gained
  an individual q-value, a PEP or a measured restriction.
- Only 56 parents have complete project coverage. Four have partial
  coverage and 37 fall outside. The 44 matched files have no treatment
  assignments in the SDRF. Preserve the file inventory separately.
- Verified the five Figure S3 examples, both regenerated tables byte for
  byte, full and projected reads, both training re-exports, six regression
  tests, strict docs, formatting, lint and types. Full suite and publication
  results are tracked on the PR.

## #1425 Class II acquisition and reanalysis confidence (2.182.0)

- [x] Recheck Solleder, Racle, Abelin and Khodadoust citations and project
  inventories. Separate original acquisition and search, common reanalysis,
  and external validation. Verify capture, instrument and project evidence
  independently, especially for BP455. Record discrepancies as issues.
- [x] Rebuild a source-grain table from the pinned workbooks. Account for
  all 3,717 discovery forms, 59 source labels and 559 shared forms. Link by
  literal label and case-sensitive site key. Keep validation separate and
  preserve sample ambiguity without manufacturing additional MS observations.
- [x] Use shared metadata for the search and confidence roles. Keep PEP,
  localization, score, delta score and peptide FDR distinct. Recover PEP
  and localization for attested assay links, leaving weak matches on hold.
  Correct the overbroad defaults on fresh builds and in both legacy bundles,
  including dependent summaries, projections and exports.
- [x] Verify 21531059 and overlapping validation bases, controls, source
  joins and training conservation. Deliver a reusable offline audit, docs and
  tests. Run format and lint. Track local and CI suites, clean-main
  deployment and public package checks on the PR.

### Review

- Matched 3,717 discovery forms to 4,868 literal memberships and kept 136
  validation forms with 159 memberships separate, including eight shared
  bases. Checked all four S2 scores against the source cells. Rebuilt all
  three bundled tables byte for byte from the full local IEDB CSV and
  pinned supplements.
- The inventory supports 32 of 35 Racle arms. Hold the two CM647 inventory
  links (#1672), 3947GA DR (#1674) and the MCL034 replicate typings
  (#1675). Retain and flag 14 external delta scores below 10.
- Matched all modifications on 3,719 of 3,957 parents. Withhold 15 extra
  acetylations (#1676), 205 base-only and 18 ambiguous matches. The same
  probabilities and locators survive both scanner-derived exports, v12/v13
  projections, training tables and re-exports. The 10,350 comparisons
  stay outside training.
- Verified unchanged assay selection per snapshot and per fresh export.
  The 42 archived sample IDs and 41 freshly computed ones predate this
  change. The current scan lacks 566 older reference cell line assignments.
  Both archived sample dimensions now agree on the shared reanalysis.
- Offline audit, 34 focused tests, 12 post-refactor regression tests,
  formatting, lint and strict docs passed. Track the running full suite,
  CI and clean-main publication checks on the PR.

## #1424 Paired class II predictions and sample evidence (2.181.0)

- [x] Verify Solleder and Racle identities with NCBI, pin hashes and sheet
  coordinates, compare the BP455 chains independently and reconstruct the
  cohort from the local full IEDB CSV and archived v12/v13 observations and
  training facts. Count parent IDs, sample memberships and calls separately.
- [x] Reproduce exact sequence and phosphorylation-site matches to S2, then
  use the case-sensitive S2 key for S3. Hold base-only and ambiguous matches.
  Retain other modifications and review differences. Link each S2 source
  label to S1 typing and check both chains and the reported candidate molecule
  for each sample. Review shared 21530925 and 21530472 and control 21531059.
- [x] In shared MS curation expose the original IEDB claim, each reported
  prediction and its source rows, sample compatibility and unresolved cases.
  Never infer a pair from a genotype alone, replace measured restrictions or
  split a single assay into independent training rows. Verify new and frozen
  reads, projections, selectors, joins and re-export. Keep default exclusions.
- [x] Add source fixtures, negative controls and documentation. Reconcile the
  delivered evidence against the full reviewed cohort, package the audit and
  report conflicts. Verify format, lint, focused tests and docs. Track full tests, CI,
  clean-main deployment and public artifact verification in the PR.

### Review

- The locally registered bulk CSV, both frozen bundles and their training
  tables agree on all 3,957 IEDB identifiers. The study is in train in
  v12 and test in v13. Neither snapshot was rewritten. Racle's independent
  S1 check confirms all nine BP455 chains.
- 3,734 assays match S2 by base and site. The other 205 base-only and
  18 ambiguous records have no inferred membership or prediction. The
  reviewed 557 DP/DQ parents map to 517 forms and 710 distinct sample
  memberships. Of these, 356 parents have at least one matching listed
  sample. #1671 tracks the 201 remaining predictor-list discrepancies and
  #1672 the CM467/CM647 names. The two shared BP455 rows stay untyped.
- Independently verified all 10,350 comparison rows across the archived MS
  and training data, two re-exports and a fresh export. Repeated protein
  mappings do not inflate counts. The comparisons never enter MS selection.
  The offline audit includes per-parent identifiers, held rows, full
  evidence, a deduplicated sample view, source digests and a verifier.
- Formatting, lint, strict docs, example and 15 focused checks passed.
  The PR tracks the full test run, CI and public release verification.

## #1415 Patient MS links and #1390 soluble DQ restrictions (2.180.0)

- [x] Pin the NCBI identities, archived and current IEDB claims, Table S1,
  Figure S3 and the two soluble DQ papers. Match every record by source
  ID and reported material. Reconcile the figure visually and against
  the original data available, and record any missing corroboration.
- [x] In the shared observation path, correct only the three reviewed
  class labels before sample assignment. Preserve source class and
  restriction, avoid inferring patient alleles, refresh class-dependent
  evidence, sample summaries and eligibility, and check the nine controls.
  Verify fresh and archived paths and avoid stale sample joins.
- [x] Model patient detection as evidence linked to the twelve MS targets.
  Distinguish marked, unmarked and unavailable MS cells across the full
  grid. Keep immune response, treatment selection, expression and
  preparation metadata separate. Scope acquisition and search methods
  to the materials explicitly supported by the sources.
- [x] Use the shared binding restriction reviews for soluble heterodimers
  with assay-scoped identities and source locators. Confirm 1409330 and
  the additional DQ6 example separately. Retain submitted chains and
  provenance, values, signs and units. Reject cross-paper, cellular or
  evidence-mismatched fallbacks. Compare training qualification and
  Parquet round trips across both archives.
- [x] Document usage and evidence gaps. Package a reproducible audit with
  source hashes. Run formatting, lint, focused tests and strict docs.
  Track the full suite, CI, clean-main deployment and PyPI checks in the PR.
- [x] #1670 Guard review predicates on Parquet subsets with null assay IDs.
  Reproduce in binding and MS. Test class-filtered projections and confirm
  missing IDs cannot trigger corrections. All seven targeted tests passed.

### Review

- The IEDB bulk and API evidence matched the reviewed comparisons on all
  24 assay IDs. Both archived bundles (v12 and v13), the scanner and the
  corpus export split 12 parents into nine class I and three class II.
  The class II rows keep their submitted labels, receive a distinct sample
  key and remain unresolved for exact allele training.
- All 120 Figure S3 cells matched the visual transcription and independent
  pixel check. Figure S1E confirmed 42 class I and 17 class II detections.
  The other 37 unmarked and 24 unavailable cells supply no negatives.
  The 32 PRIDE TSV results support 35 exact class I matches. They do not
  establish an exact class II sequence or patient link. #1667 tracks the
  specimen mappings, second workflow and two printed length discrepancies.
- Both snapshots recover the same five plus five qualitative DQ pairs.
  The separate DQ6 review preserves two submitted equalities and holds
  both out of numeric training pending a visual check of the unit (#1668).
- The local audit includes source digests, assay and sample joins, plot
  checks and the acquisition and PRIDE comparisons for both archives.
  The focused tests, strict docs build, example, formatting and lint passed.
  Track the full local suite, CI, merged release and PyPI hashes in the PR.

## #1249 Capture roles and #1330 source evidence follow-up (2.179.0)

- [x] Inventory the issue and comment cohorts in the available archived
  MS bundles by study, source, species, class, material, reported locus
  and sample. Compare assay evidence and comments, the original registry
  and written sample dimensions. Preserve the original sources. Verify
  bibliographic identities with NCBI and role assignments with the papers,
  deposits, tables or assay-specific evidence. Record unresolved scopes.
- [x] Define a shared reviewed YAML mapping for capture antibodies, panels,
  non-antibody substrates, source reagents, readout roles and references.
  Select on supported study, class, species, source and, where needed,
  material, locus or direct membership. Require evidence for finer claims,
  never infer capture from host typing, a reagent substring or a pooled
  parent. Keep mixed or unknown scopes unassigned. Keep the study inventory
  independently of the sample and observation fields.
- [x] Use one resolver for the sample, observation and training surfaces.
  Verify projected reads, stale defaults, absent evidence, mixed procedures,
  repeated and shuffled rows, existing sequential stages, unrelated studies,
  source-specific controls and written Parquet joins. Preserve identity,
  counts and sample assignments. Avoid a per-observation Python loop.
- [x] Reopen #1330 against the existing 2.175.0 review. Seek a verifiable
  printed Table 3 and target-specific preparation evidence. Recheck all
  308 values, the seven potential strict upper bounds, two controls,
  four column assignments and admission policies against both archives.
  Retain unresolved cells without stronger evidence. Preserve source labels
  and distinguish missing signs from equalities and censored values.
- [x] Document conclusions and holds. Package and check a local audit.
  Run verification and track the full suite, CI, clean-main build,
  deployment and both public artifact checks in the PR.

### Review

- Replayed 1,221,250 observations across 28 studies in each of v11,
  v12 and v13. The field changes on 856,794 rows including 583,574
  of 589,573 class II observations. All 1,221,250 v13 provenance IDs,
  sample keys, reviewed parent and observation antibodies, statuses,
  source cells and source material lists agree with the export replay.
- Preserved 3,832 dual FDR5 memberships and all 26 named DP materials.
  Left captures unresolved on 5,999 historical pooled tissue,
  30,053 mixed acquisition and 11,195 Atlas observations. Filed #1665
  for the separate handling of Atlas outcomes. Withheld file-specific
  instrument assignments for PXD025877 where the links are absent.
- Rechecked PMID 15915462 against live IEDB and both archived binding
  views. The 77 DR1 observations were already admitted in #1655.
  Keep 231 source-typed, 210 strict lower bounds and 98 unreported
  operators across the full table. The seven provider-only upper bounds
  await the printed image in #1330. No training admission changes.
- The checksummed local review archive verifies all three snapshots,
  the workbook overlap, SDRF coverage and both DR views. The first
  suite run exposed a missing empty-export schema and a historical
  matrix assertion. Fixed both, passed all three affected cases, the
  focused export and membership checks, editable metadata, formatting,
  lint and strict docs. Full rerun, CI and publication tracked in the PR.

## #1658 and #1463 MS restriction and capture evidence (2.178.0)

- [x] Inventory class II first, then all remaining MS rows on both v12
  and v13. Group singletons by provenance, source restriction, typing,
  monoallelic evidence and study. Reconcile the results with raw IEDB
  records and replay the current selector.
- [x] Trace where the fresh scanner, sample genotype, persisted facts and
  training paths promote candidates. Preserve the original restriction and
  typing. Distinguish candidates from experimentally assigned alleles,
  retain genuine exact and independently resolved monoallelic observations
  and respect existing holds, uncertainty, pairing and pooling policies.
- [x] Verify #1463 against NCBI, the paper, provider clone evidence and
  all three assay controls. Count each accession, parent sample and
  capture separately. Record clone, catalogue, stage, locus and evidence
  locator independently. Preserve missing ECO IDs and restrict treatment
  and pooling to the documented specimens.
- [x] Route that metadata through the shared observation and export
  paths without inventing new specimens. Test shuffled rows, missing
  identities, mismatched inputs, parent stability and all 5,720 records.
- [x] Check #1663 found during replay. Preserve specimen identity for
  the three unique single genotypes in Fisch Table I independently of
  the ligand restriction. Retain the three two-allele specimens and
  leave the two shared genotypes ambiguous. Verify all 40,051 rows.
- [x] Compare fresh and frozen behavior, document selection, rebuild and
  counting semantics, and save a reproducible row audit with checksums.
  Track the full local suite, CI, clean-main release gate and public
  artifact verification on the PR.

- [x] Recheck the CI Liepe T2 assertion against all 111 source assays,
  the full study on v12 and v13 and the updated sample IDs across all
  singleton host candidates. Require the exact named specimen and the
  recorded reason, leaving HLA-A*02:01 in the candidate field only.

### Review

- Both archived inventories have 6,827,588 MS rows, including 1,794,270
  class II. Selector decisions match across the 249,270 non-exact
  singletons. No experimental or monoallelic assignments remain in that
  subset. Of 33,579 single host candidates, 30,143 were promoted from
  class labels across 15 studies (26,801 class II). The other 3,436
  were explicitly predicted. Under default evidence gates across species,
  4,011 experimental singles become sample candidates, including 675
  class II. Keep study pools, pairing checks and #1534 holds intact.
- Cross-check 39,299 distinct IEDB assays through fresh and frozen
  observation exports and MS training facts. The 67 additional fresh rows
  are already reviewed Peyron memberships. Preserve distinct host contexts
  on supplementary re-import while collapsing repeated observations (#1662).
- Verify 40,051 Fisch rows against Table I. Keep 16,496 uniquely typed
  and 14,046 paired specimen links. Withhold 7,984 unsupported PBMC_OVA
  links and keep 1,525 ambiguous. Legacy joins keep their stored keys.
- All 5,720 Srivastava IDs retain their three parent specimens. Resolve
  2,059 DQ, 2,511 DR and 1,150 mouse I-A captures. DQ has no ECO IRI.
  Preserve the mouse accession conflict. Individual file downloads
  returned HTTP 429, so #1661 tracks further file-level verification.
- The first local pass exposed optional-column handling, string flags
  and a stale worker after the schema change. The archived replay also
  caught read-only categorical buffers. Fresh tests cover these paths.
  Nine focused tests, format, lint, strict docs and the checksummed row
  audit replay passed. The audit ZIP is local and outside distributions.
- All 5,415 local tests passed. The first CI integration pass expected
  host typing to determine the T2 assignment. Confirmed the corrected
  test on all 18,664 Liepe rows in each archive and all 111 fresh T2
  rows. Every T2 record retains its condition via the elution comment.
  The only singleton sample key changes were the Fisch correction and
  the previously reviewed Peyron cohort. Neither archive changed on disk.

## #1534 Peyron donor and capture evidence (2.177.0)

- [x] Verify PMID 29025906 and its DOI with NCBI. Pin the 12-page
  supplement and reproduce the 206 retained assay IDs in both snapshots.
  Check the original IEDB table before judging the ten suspect calls.
- [x] Read the nine donor headers and both capture columns by page.
  Require exact material text and printed length. Exclude scored cores,
  hold conflicts and record page, capture, interval and printed length.
  Compare all matches, including duplicate lines and shared materials.
- [x] Link reviewed parent assay IDs to individual donor and capture
  labels through the shared attribution and provenance paths. Require
  agreement on study, assay, original restriction and material. Preserve
  raw host values and restriction. Keep eligible typing distinct from
  reported restriction and predictions. Preserve F and G separately.
- [x] Curate L243 and SPV-L3 at the correct loci, DQA typing evidence
  and prediction provenance. Check sample identity, lineage, conditions,
  candidate completeness and training outputs. Protect unmatched IDs,
  other studies, the short-row filter and raw contributor multiplicity.
- [x] The baseline selector treated the disputed host values as
  experimental singletons. Flag reviewed IDs on legacy host-derived rows
  for rebuild. Keep unrelated studies unchanged. Withhold the class pool
  on unassigned capture rows. Track the wider host promotion audit in
  #1658.
- [x] Fix #1659 found on re-import. Preserve explicit sample labels in
  MS facts. Compare pre/post selection on both Peyron and Abelin, plus
  repeated protein-mapping rows.
- [x] Check the two named controls, all ten disputed records, the held
  row and full study against v12 and v13. Document counts, deduplication
  and rebuild semantics. Run format, lint, strict docs, focused tests,
  integration replay and the full test suite before release.

- [x] Reconcile the #1574 stimulation inventory with the supplement
  on p. 3. Verify each new donor and locus arm alongside the original
  eight LPS controls, then repeat the full suite.

Gate the PR on CI. Check the merged tree, clean-main release gate,
package contents and public PyPI artifacts, then review open issues.

### Review

Two independent PDF extractions matched 411 unscored material lines.
Three fall below the existing length cutoff. One length conflict on
page 12 remains unassigned. The other 407 lines map to 396 memberships
after 11 repeats within the same donor and capture. All 206 source IDs
and host fields match in both snapshots. The 10 disputed hosts cover
19 memberships. Seven have only A DR. All ten retain class-only
restriction. DQ chains stay separate and predictions remain excluded.

The raw IEDB replay covers 282 assays before and 206 after filtering.
Both scanner paths and the training round trip agree. There are 327 DR
and 69 DQ memberships plus one hold. Re-import also retains all 8,469
Abelin memberships. The focused suite passed 509 tests plus both study
replays. The nine #1574 regression tests passed after identifying each
of the 18 new arms in the activation inventory. See the PR for the full
suite and release checks.

Replacing just the 12 old sample IDs with 18 captures and one unknown
keeps every donor in a single partition. The default replay moves 504
PMIDs in v12 and 453 in v13 (#1282). It moves this paper from test to
train in v12 and keeps it in train in v13. No frozen files were changed.

## #1533 and #1504 Class II chain status and DR source membership (2.176.0)

- [x] Verify the five PMID records via NCBI, inspect the pinned workbook
  and reproduce the two frozen sample counts. V12 has 64 beta-only tags
  and v13 has 66. Both include the same 22 DP or DQ samples with alpha.
- [x] Classify chain evidence by parsed gene and chain. Distinguish alpha
  alone, beta alone, both unpaired and explicit pairs. Keep human DR,
  mixed and class I controls. Never construct pairs. Preserve token sets,
  order invariance, completeness and provenance. Test the named assay IDs
  and observation, sample and training exports, including legacy labels.
  The same check found nine H2 groups with both chains on another
  10,271 rows. Verify these separately from the human DP/DQ counts.
- [x] Reconcile A–V independently by target and arm. Map the pinned
  6,156 original DR identifiers to the 8,710 DataS1B cells in W, X, Y,
  Z, AB and AC. Exclude AA. Keep the original assay IRI as the parent
  identifier. Use one traceable membership per label and source cell
  following the existing donor attribution model. Pin the parent and
  map, reject orphan or repeated links and assert the short-row filter.
- [x] Attribute each membership to one of six DataS1A sample groups.
  Retain the capture reagent, material and eligible DR typing separately
  from the class-only restriction. Record the common seven-profile
  blood expression reference without claiming a donor match. Preserve
  the other 54,399 MAPTAC observations and the prior 60,398 distinct IDs.
- [x] Test the actual supplementary loader, provenance, sample dimensions
  and training Parquet outputs. Compare v12 and v13, membership overlap,
  per-group totals and the DRB3 subset. Document how to count and rebuild.
  Check formatting, lint, strict docs, 71 focused tests and both full
  study integration tests.

- [x] Resolve #1657 from the corpus test. Represent reviewed single-locus
  capture explicitly on the six DR samples. Preserve full cellular typing.
  Require primary evidence and all and only the typed candidates for that
  locus. Keep the check for pan-class samples. Test positive and negative
  cases and verify the field in the rebuilt sample and training dimensions.

- [x] Reconcile the #1504 study verdict with the frozen parent rows.
  Test the regular observation and condition exports on rebuilt study
  rows. Require all 62,868 memberships to reach the correct individual
  arm and all 60,398 parent IDs to survive. Record multi-arm evidence at
  the study level for the 1,865 shared IDs. Keep the frozen corpus test.

Gate merge on the full local suite and CI. Verify the clean-main build,
publish both distributions and record public download checks in the PR.

### Review

The two human alpha-only samples contain four rows. The 20 human
samples with both chains listed separately contain 10,318. All 13
complete and nine pooled labels remain as recorded. The same fix
corrects both-chain labels on 10,271 rows from nine mouse samples.
The projection and fresh training exports agree for both snapshots.

The original corpus guard flagged broader lung and spleen genotypes.
With explicit capture scope, 121 focused tests and both integration
tests passed. Six sample and training rows report HLA-DR capture.
The other 22 rows have no single-locus claim.

The registered Data S1 SHA-256 matched. All A–V pairs of named column
and retained identifier match the original workbook, with no changes
to the 54,399 MAPTAC observation IDs or 22 sample IDs. W–Z and AB–AC
map 8,710 cells to 6,156 original identities. The short MS filter drops
241 memberships for 157 identities. Of 5,999 retained DR identifiers,
4,134 have one group and 1,865 have multiple. There are 633 PBMC-only,
4,937 tissue-only and 429 shared. The 423 restricted to sources typed
with DRB3*02:02 have no inferred allele-specific measurement.

The whole-study replay contains 60,398 original assay IDs and 62,868
membership rows. The observation and condition exports retain all 28
arms, with no unassigned memberships or duplicate parent and arm pairs.
The 125 focused tests and both full study checks passed.
The controlled v12 and v13 replays replace just the
pooled group in the frozen sample table, keeping all 28 study groups in
train and zero within-export cross-partition reuse. The standard policy
moves 122 other PMIDs in v12 and 31 in v13 (#1282). Frozen data remains
unchanged.

## #1330 Review class II source typing and measurement bounds (2.175.0)

- [x] Verify the article and antibody citation with NCBI. Compare the
  original IEDB reference 1003504, the API, both frozen bundles, and
  both published tables. Reproduce the 308 unresolved targets.
- [x] Record the four homozygous DRB1 source types in shared review
  data. Scope every comparison to its original assay, reference, table,
  class, serotype, endpoint, value and raw operator. Keep the source
  genotype separate from target attribution. Resolve the DR1 group only.
  Keep possible secondary DR loci for the other three groups as
  uncertainty, without assigning additional alleles or duplicating rows.
- [x] Preserve both the deposited detector and the paper's readout.
  Record the seven strict API upper bounds and the two point controls
  separately. Do not infer an operator from magnitude, grade or a blank.
  Require a page image before treating the seven signs as adjudicated.
- [x] Ensure the clean loader considers reviewed serotypes before its
  resolution filter. Exercise raw and prequalified inputs, changed
  receipts, upstream repairs, duplicate indexes and unrelated controls.
  Compare training admissions, censoring policies and partitions in
  both frozen replays and a new export. Leave frozen bundles unchanged.
- [x] Document source evidence, bump the version and verify the
  editable install, formatting, lint, strict docs and 60 focused tests.
- [x] Recheck the pinned detector totals caught by integration CI.
  The integration test passes locally with the original 18 and the
  additional 308 checked by reference and all 308 assay IDs verified.

Gate the merge on the full test suite and CI. Record release verification
for the clean-main wheel and source archive in the PR.

### Review

All 308 deposited values match the indexed Tables 3 and 4 after unit
conversion. DR1 adds 77 distinct assay IDs to class II in both replays,
52 strict lower bounds and 25 with an unreported operator. Excluding
blanks keeps 52. Explicit equality selection keeps zero. All other
targets remain broad. Each retains the paper's source type. Recorded
absorbance alongside the deposited fluorescence tag (#1653). Seven
API upper bounds remain provider evidence pending visual review of
Table 3 (#1330). Both controls retain their blank operators. No material
or interval edits were inferred from indexed text (#1654).

The v12 and v13 binding and affinity snapshots were left unchanged.
With the same sample weights and all prior keys, admitting this paper
places it in train and produces no within-export partition reuse.
Rebalancing moves 136 and 139 other PMID keys respectively and 23
fallback keys in each replay (#1282). Keep benchmark partitions fixed
when comparing across versions.

## #1322 Correct reviewed binding restrictions (2.174.0)

- [x] Verify PMID 29444872, DOI and PMCID through NCBI. Check the
  original article's Table 6, the pinned IEDB CSV, and both v12 and v13
  binding and training snapshots. Count the ten affected training IRIs
  and locate the other 40 panel entries and 42 binding controls. Check
  the separate Figure 1 observation restored by #1470.
- [x] Use shared YAML review data for reference 1032897 and the ten
  specific assay IRIs. Require the original restriction and class, a
  bounded Table 6 locator (including compound locators), source identity,
  and the deposited measurement pattern. Distinguish an upstream fix
  from a mismatch. Never substitute another row by sequence or PMID.
- [x] Preserve the deposited target, class and measurement. Resolve the
  reviewed target before quantitative class and allele selection, using
  the same guard on raw and prequalified inputs. Derive the training
  allele set from the chosen target and let the existing split policy
  operate on the selected rows. Keep raw bundles and unrelated labels
  intact. Never trust copied review fields.
- [x] Reconcile the 50 signed values against all ten Table 6 rows in
  nM, excluding the separate reference column. Test both class filters,
  upstream repairs, drift, duplicate indexes, unchanged controls and
  class-specific corpus exports with the study held out. Replay both
  frozen inputs and compare the resulting fact tables and splits.
- [x] Address #1650 before rerunning the panel regression. Use
  positional rows inside censoring review, restore the caller's index,
  and verify the three-row reproducer with mixed exact and bound signs.
- [x] Document fields and public sources. Bump the release and check
  formatting, lint, strict docs and the 55 focused tests.

Gate the merge on the full suite and CI. Record the clean-main PyPI
verification for both distributions in the PR.

### Review

Verified [Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC5858479/#T6)
against NCBI PMID 29444872 and DOI 10.1182/bloodadvances.2017013482.
The original CSV and IEDB API agree on all 93 assay IDs, references,
locators, class and restriction pairs, units, values and signs. The
[frozen fixture](../tests/data/binding_restrictions_1322.csv) covers
the 92 binding rows common to v12 and v13. The additional short Figure 1
assay 3805330 from #1470 remains qualitative.

- All ten Table 6 groups matched the five signed quantities per group
  after unit conversion. The 50 cells include nine equalities and 41
  strict lower bounds. The two corrected groups each have one equality
  and four lower bounds. No grade, endpoint or measurement changed.
- Raw and prequalified selectors preserved 51 affinity IRIs. The paper
  now contributes 51 class II and zero class I affinity rows. The other
  40 table rows and 42 outside controls were unchanged. The narrow ML
  loader rechecks class after reading candidates across stored classes.
- Ran isolated corpus exports with the source binding rows from each
  snapshot, fixtures for unrelated modalities and both class filters.
  Recomputed joint splits separately using all frozen study keys and
  sample weights (2,471 units in v12 and 2,489 in v13). The 51 retained
  IRIs stayed in train with zero cross-partition reuse. The held-out
  regression places them together in test. No snapshots were rewritten.
- Fixed duplicate row expansion in the censoring screen (#1650).
  Tracked inconsistent zero-fraction validation in #1651. The regression
  uses three positive partition weights and preserves split policy.

## #1646 Verify short class II panel sources (2.173.0)

- [x] Verify the six citations with NCBI. Reconcile every IEDB record
  and secondary CEDAR link against the pinned replay. Include the long
  controls, negative calls and distinct panels with matching values.
- [x] Check Table III and Fig. 5A for PMID 14688358 across all six series
  and 13 restrictions. Keep source grade, sign, unit, magnitude, reported
  endpoint and publication terminology separate. Do not infer a reported
  operator from a threshold, grade or dash.
- [x] Check Table I note c for PMID 10510360, row 29 for PMID 10352259,
  Table 1B for PMID 12161025, and assay versus cell context for PMIDs
  11327311 and 36549363. Record which primary text, figures or images
  support each conclusion and which cells require further review.
- [x] Use shared data-driven review metadata keyed by assay identity,
  with source locators, explicit dispositions and guards against stale
  matches. Preserve raw evidence. Admit only independently verified
  short cells through the existing review gate with all other checks
  unchanged. Keep unresolved records out of automatic approval.
- [x] Test the full panel inventory, mixed labels and operators, conflicts,
  missing data, neighboring controls, duplicate sources and both training
  paths. Record before/after counts, document access and bump the version.
  Run formatting, lint, strict documentation, focused and full tests.
- [x] Reproduce #1649 with empty and incorrect class values for two
  unverified assay IRIs. Retain the known short status independently
  of incoming class data. Test projections, prequalified rows and
  the full clean replay before merging.

Require green CI before merge and verify both clean-main PyPI artifacts.

### Review

The [panel ledger](../hitlist/data/supplementary/binding_panel_reviews.csv)
records 662 assay IRIs with 87 CEDAR overlaps and 133 short measurements.
The [manifest](../hitlist/data/binding_panel_reviews.yaml) records the
source URLs, methods, hashes, limits and Table S2 genotypes. Checked all
six articles and the rat method citation via NCBI. Matched each assay to
the pinned CSV data rows and the IEDB API by ID and PMID. All values and
units agree. The same 13 strict API upper bounds occur in the #1392
snapshot. Three already had v12 comparisons. Added the ten others as
provider-only observations without inventing v12 splits. No raw sign,
normalized sign, grade, method or endpoint changed.

| PMID | Assays | Short | Review |
| --- | ---: | ---: | --- |
| 14688358 | 78 | 39 | Six series of 13. The short set has 23 equalities and 16 strict lower bounds. Applying the paper's strict threshold to the deposit gives 8, 4, 6, 2, 1 and 0 across the six series. The indexed table shifts columns. Use Results for 1274499 and 1274510 only. Retain 21 IC50 and 57 KD (~IC50) records separately. |
| 10510360 | 32 | 2 | All 14 printed magnitudes agree. All 18 dashes correspond to negative >50000 nM deposits. Table I note c supplies no molar limit for a dash. Four numeric rows also have a negative grade. |
| 10352259 | 43 | 27 | Of 34 Table I rows, 25 point values agree after converting hours to minutes, eight need the comparator glyph and row 29 needs the original image. The nine Fig. 4 observations remain distinct. |
| 12161025 | 8 | 8 | Table 1B and section 2.2 indicate immunoblot image measurement. The cited Joosten method uses chemiluminescence. Keep the fluorescence deposit, seven positives and final negative lower bound. No numeric approval from ambiguous unit text. |
| 11327311 | 9 | 9 | The flow reader, transfectant and positive control plus eight candidates match the Fig. 4 context. Preserve the printed control position separately and both providers for all nine. |
| 36549363 | 492 | 48 | Checked the original supplement. Of 132 S1 entries, nine starred parents were replaced. All 123 tested materials match by sequence across four homozygous DRB1 contexts. Keep both heterozygous contexts separate. Four negative cells have an S1 coordinate conflict (#1647). |

Replayed the 3,849-row #1470 selection from the isolated binding Parquet
through qualification and a fresh corpus export with unrelated modalities
supplied by test fixtures. All 662 matched. The 70 affinity and 16
stability control IRIs in both frozen training sets were retained.
The export now has 71 affinity and 28 stability rows. Only the short DR7
cell explicitly confirmed in Results and 12 short Table I half-lives
clear the hold. The remaining 120 short records in scope gain no automatic
approval. The rest of the 3,253-row short cohort is unchanged.

For #1649 the raw and prequalified paths both accepted inconsistent
class projections before the fix. Both now retain the hold for known
short assays even with a blank or changed class and no stored flag.
All 662 intact rows have unchanged dispositions in the repeated export.

The printed images for the rotated table, Table I row 29 and Table 1B
were unavailable. The ledger explicitly distinguishes source text,
context, disagreements and outstanding image checks. The condition and
grade annotations do not infer new assay outcomes. Format, lint, the
focused regression tests and strict docs were checked.

## #1470 Retain short class II binding measurements (2.172.0)

- [x] Verify both frozen bundles and CSV digests. Reproduce the initial
  1,186-assay screen and the broader pre-filter binding population after
  parsing, normalization, donor attribution and source deduplication.
  Reconcile owner and secondary records with actual contributor membership.
- [x] Trace the named panels and the mixed DQ and paired endpoints through
  the old build, recording numeric, qualitative and modified evidence,
  methods, targets, operators and grades. Distinguish deposit evidence
  from independent publication checks. Keep disagreements unresolved.
- [x] Restrict the #122 drop to MS. Retain short class II binding rows
  with an explicit review flag, excluding known non-sequence objects from
  the length test. Preserve original provider receipts and expose the
  review field in Parquet, projections, mixed exports and model selections.
- [x] Keep review rows out of default training. Check quantitative and
  qualitative rows independently of the length flag. Preserve endpoint,
  censoring, units, target and all other eligibility checks. Test data
  access without creating new labels or inventing assay metadata.
- [x] Replay real rows via the public build and selectors, compare
  unchanged controls and add reproducible audit data. Write regression
  tests and docs. Bump the version, format, lint and build strict docs.

- [x] Resolve #1645 found in PR CI. Queue the scripted HTTP responses
  before the interrupted transfer. All 13 HTTP tests and ten more runs
  of both digest modes passed. No production downloader changes.

Run local tests and require green CI before merge. Verify the clean-main
release artifacts and both public PyPI downloads.

### Review

The [panel ledger](short-class-ii-panels.csv) records all 882 scoped cells
by assay IRI, source location, raw operator, magnitude, unit, grade and
disposition. Row numbers count data records from one after both headers.
Only new review rows have task exclusion reasons. The [test fixture](../tests/data/short_class_ii_binding.csv)
is a field projection of 162 of these records. Preserve empty fields when
reading either CSV. Both v12 and v13 have the [same pinned CSVs](source-ligand-types.json).

Reproduction on 32ac851 and this branch used the following checks.

1. Verify both source digests. From 6,460,481 IEDB records, select class II,
   full match `[A-Z]{1,11}` on the raw name, populated quantitative field
   and no crystallography method. This gives 1,186 assay IRIs across 115
   references. Units are nM (1,118), min (45), °C (8), 1/s (1) and blank (14).
2. Independently scan the binding input from both providers, including
   modifications and qualitative assays. Partition, attribute and deduplicate
   by assay and sample. For class II, the old character count below 12 gave
   3,273 rows including 20 chemical names already retained by #1640.
   The remaining 3,253 linear peptide assays include the entire initial
   screen, 314 modified materials and 1,166 negative calls. They represent
   1,998 distinct parsed sequences, 2,942 sequence/restriction combinations,
   209 PMIDs and 23 references without a PMID. Keep distinct observations.
3. Join each provider's original row numbers to the contributor sidecars in
   both bundles. Neither contains any of the 3,253. Rebuild the selected
   records in isolation from both CSVs, with unrelated expression, mappings
   and supplements omitted. All 3,849 binding records survive with 3,253
   flagged. All 985 overlapping CEDAR copies contribute alongside IEDB.
   No changes to grade, raw value, sign, unit, endpoint or method. All 85
   other controls and three eligible MS rows survive. Fifteen short MS
   records remain excluded.
4. There are 1,355 numeric measurements (1,270 nM, 62 min, eight °C,
   one 1/s and 14 without units). Of these 238 have equality, 446 strict
   lower bounds, six inclusive lower bounds and 665 blank operators.
   Keep the raw signs on 57 of the 1,898 rows without numbers.
   With corpus settings across species and modifications, 978 affinity
   and 53 stability records reach the length review after other checks.
   None enter training. The same 70 affinity and 16 stability control
   IRIs appear in both frozen corpora and the replay. All 14 unitless
   numbers have qualitative endpoints. No conversion or threshold inferred.

| PMID | Binding restored | Binding controls | Checks and limits |
| --- | ---: | ---: | --- |
| 10510360 | 2 | 30 | 205899–902 give 82, 197, 33 and 107 nM, all blank signs. Leave the 18 separate bounds and the reported table dashes for source review. |
| 14688358 | 39 | 39 | Six series of 13, including DR7 at 927 and 7,954 nM. Keep both endpoint labels and all grades. |
| 28263308 | 4 | 1 | Four modified DQ comparisons retained. MS 3198373 fails #122. A2 3202190 stays. Reciprocal units remain open in #1459. |
| 10231540 | 2 | 8 | Checked [Figure 1A and Table 2](https://web.mit.edu/~stern/www/publications/JAZ_Biochem_99.pdf) for 16,000 nM and 73 °C. Keep two ≥90 °C bounds and defer the detector correction to #1479. |
| 12161025 | 8 | 0 | Seven positive calls and 1772385 negative at >256000 nM. Preserve provider method pending image and unit review. |
| 36549363 | 48 | 444 | 123 cells per restriction. The 12 restored per target include 14 positive and 34 negative calls overall. Four targets do not resolve the six reported cell lines or genotypes. |
| 11327311 | 9 | 0 | Four positive and five negative, nine matched provider pairs. No new method or cell assignment. |
| 10832968 | 120 | 30 | Ten positive and 110 negative restored. |
| 22013116 | 2 | 6 | One of each grade restored. |
| 10352259 | 27 | 16 | Table I gains 18, Figure 4 gains nine. Six 16,200 min records preserved. Leave 1680964 at the deposited 1,800 min pending a row 29 image check. |
| 17425295 | 27 | 0 | All qualitative. [Supporting Figure S2](https://acs.figshare.com/articles/journal_contribution/3009280) labels V1–V6. Seven assay references remain separate for #1590. |
| 17944452 | 0 | 2 | Figure 6 competitive fluorescence controls unchanged. Checked [supplement p. 8](https://acs.figshare.com/articles/journal_contribution/2974312). No cellular ELISA rows added. |

For #122 the selected Atlas material in PMID 33858848 retains three class I
controls and excludes 14 short class II elutions. The ledger reflects
provider data. Full publication tables were unavailable for some panels,
including the two mouse assays, rat panel and cell-line contexts.
No study-level overrides or training approvals were added.

Artifact version 12 invalidates the local cache. Frozen releases still need
a rebuild from the registered sources to recover missing rows. Format, lint,
strict docs and 406 focused tests passed.

## #1544 Count allele materials by reported type (2.171.0)

- [x] Replay v12 and v13 from the ligand tables, by observation and
  owning contributor (including sample splits). Compare with all stored
  allele counts. Check the 52 labels and 74 affected allele/mode cells,
  MR1, mouse-CD1d, A*11:01, training inheritance and the separate effect
  of the 20 chemicals newly retained by #1640.
- [x] Count distinct nonblank trimmed renderings per canonical allele
  and mode, including MS pool expansion and union across source rows.
  Preserve the historical union as materials. Keep the peptide counters
  compatible for unknown sources while excluding explicit chemicals and
  discontinuous objects. Count explicit linear peptides, non-peptidic,
  discontinuous and unknown materials independently. Never add distinct
  counts across types. Keep all ligands and study membership queryable.
- [x] Share aggregation between the observation build and streaming
  training dimension. Preserve the combined affinity/stability count
  across chunks. Inherit the entire other-assay projection together,
  including real zeros and unseen alleles. Treat legacy untyped totals
  as unknown. Keep training fact selection and study policies unchanged.
- [x] Support frozen-bundle replay by direct contributor identity.
  Test secondary conflicts, untyped records, non-unique joins,
  overlapping names, aliases, MS pools, empty tables,
  filtered training exports and Parquet round trips.
- [x] Document each counter and its scope. Record actual per-allele
  changes and compare the new grouping with independent distinct counts.
  Bump the version, format, lint, run focused tests and build strict docs.

Require the local test suite and PR checks before merging. Verify the clean
main release and both PyPI downloads.

### Review

The [74 changed counters](allele-material-counts.csv) cover 52 canonical
allele labels in both v12 (2026-12-17T00-22-52Z) and v13
(2026-12-17T21-04-53Z). The source columns are identical across the two
snapshots. Training columns are listed separately. The [pinned CSV
hashes](source-ligand-types.json) match both manifests. Checked all
10,748,059 IEDB/CEDAR links per release by provider and source row against
the CSV assay IRI and Epitope object type. The 6,591,773 direct observations
include donor copies. No secondary type disagreed. The synthetic conflict
test keeps the copy inspectable and only counts the owner.

For each snapshot, join the owner type by provenance before aggregation.
With the previous builder on 9de6157, count the complete input, then the
input without explicit non-peptidic or discontinuous rows, then each type
alone. Compare those separate passes with one pass of the new builder.
All counts agree on all 982 labels, including all-material totals against
the original peptide fields. Thirteen affected cells have overlapping
types. Peptide counts fall by 420 across 46 binding cells, 37 across five
multiallelic MS cells and 152 across 23 other-assay cells. No monoallelic
MS counts change. These are summed per-cell differences.

Human-MR1 retains all 111 binding and 23 other names, with zero peptides.
Mouse-CD1d retains 66 other names and two reported linear peptides.
HLA-A*11:01 retains 7,606 binding names and 7,571 peptide candidates,
including 6,725 explicitly linear names. A separate replay including
the 20 short chemicals from #1640 adds 19 HLA-DQA1*03:01/DQB1*03:02 and
one H2-AA*d/AB*g7 binding name, with no peptide-count change.

Replayed all five training tables in chunks of 135,000 rows. Both
1,012-row training dimensions reproduce the prior counts and study
totals except for the same 152 inherited other-assay entries. Checked
all six other-assay fields against the source projections. Wrote and read
both dimensions per release with Hitlist's Parquet writer and loader.
Frozen files remain unchanged. Formatting, lint, 67 focused tests and
strict documentation passed.

## #1403 Source ligand identity and restriction context (2.170.0)

- [x] Verify both pinned CSV digests and the two-level source headers.
  Compare shared assay IDs before counting the union. Audit v12 and v13
  observations and actual training memberships by provenance, including the
  named chemical, linear, multichain, opposing-call and structural controls.
- [x] Expose the tested Epitope object type, original name and object IRI
  separately from the Related Object and from the restriction-system flag.
  Normalize only explicit source types. Preserve unknowns and unrecognized
  text. Keep ChEBI and the tested material independent of sequence parsing,
  modification flags, component roles, coordinates and structure descriptions.
- [x] Preserve the historical Boolean as a compatibility route for the
  restriction system. Make the source type independently selectable across
  ligand loaders, projections and exports. Retain opt-in access to all rows.
  Default peptide filtering must recognize explicit non-peptidic material.
  Exclude explicit non-peptidic and discontinuous material from single-chain
  peptide training independently of sequence spelling and restriction.
- [x] Make the fields available from verified frozen contributors without
  overwriting bundles. Check missing evidence, duplicate contributors,
  donor splits and legacy projections. Verify raw and public Parquet counts,
  filters and eligibility separately on all three modalities.
- [x] Document compatibility and differences. Add a reproducible audit
  receipt and tests. Bump version and run format, lint, focused tests and strict docs.

Require passing local tests and CI before merge. Verify clean-main artifacts
and both public PyPI distributions.

### Review

The [audit](source-ligand-types.json) covers both pinned exports and
6,591,773 direct observations per release. All 4,141,371 shared IDs
agree on object type. Of 696 retained chemicals, 174 across 24 references
had an unflagged restriction. All 174 had ChEBI links. Two other chemicals
had no such link. Six linear records had a flagged restriction. The 44
discontinuous peptides form a separate group. None of the 748 reviewed
observations, including two additional linear controls, appeared in the
three training tables. All 849 contributors matched their own source
names and material IRIs, including the punctuation difference on 3466763.

Replaying 779 IEDB rows and 120 CEDAR copies through both scanners and
an isolated ligand build preserved all 748 observations. The class II
length rule previously dropped 20 chemical names (#1640). The replay
restored those binding rows and kept all 11 curated MS exclusions.
The three Parquet tables and opt-in loaders agreed on 768 rows. The
default retained 44 discontinuous and two linear records as evidence.
The opt-in mixed binding/MS export retained all 504 chemicals in its two
modalities. The affinity, stability and MS training selectors admitted
zero review rows, even allowing modified peptides.

The two CD1b structures retain independent material labels, names,
identifiers and comments. Assays 7619548 and 7619549 retain opposite
outcomes. Existing bundles are unchanged. Recover the source fields
from verified contributors or rebuild to include the 20 recovered rows.
Allele summary counts remain a separate task in #1544.

Formatting, lint, strict documentation and seven new regression cases passed.

## #1436 Preserve ligand assay types and method evidence (2.169.0)

- [x] Check the pinned IEDB and CEDAR layouts and source hashes for v12
  and v13. Distinguish Assay ID from Assay | IRI. Inventory the reported
  method, response and type triples on direct observations separately from
  all contributor links. Verify the two directions of ambiguity and missing
  codes using the named controls and synthetic fixtures.
- [x] Preserve the full assay type IRI and its literal ontology code in
  both scanner paths, contributor capture, three ligand modalities and
  accepted and excluded training rows. Reuse the #1203 three-field
  descriptor lookup. Keep missing terms null and units outside the key.
  Do not impute, relabel, change admission or alter the measurement.
- [x] Give frozen bundles a bounded-memory path to recover the same terms
  by contributor key. Verify captured data and CSV layout by SHA-256,
  preserve source locators and distinguish owners including donor splits
  from redirected support. Check every direct assay ID, method and response
  against the released tables and compare admitted methods.
- [x] Separate supporting MS mentions in assay and processing comments
  from the reported method. Verify the three source controls and retain
  panel context. Keep comment hits review-only, with no new MS calls.
- [x] Test ambiguous codes, legacy headers, missing cells, duplicate
  contributors and round trips. Record both snapshots and training counts,
  document usage, bump the version and run format, lint, focused tests and strict docs.

Require passing local tests, a green PR, a verified clean-main build and public PyPI downloads.

### Review

The [audit](ligand-assay-types.json) covers every IEDB and CEDAR contributor
in both snapshots. Each has 6,591,773 direct observations and 4,156,286
secondary links. The four source fields matched on every link. All direct
IRIs, methods and responses match the released observations. The training
tables agree on every available assay IRI and quantitative method.

The 57 codes and 58 method/response pairs form 59 reported triples. Both
scanner paths recovered all triples. Keep both directions of ambiguity.
All 1,472 OBI:0001989 records reach affinity with their original methods.
Replaying a 2,249-row sample from each bundle with and without the new
columns preserved all existing fields and admissions. The current exporter
already excludes the six v12 stability records reviewed in #1223.

The 148 comment leads span eight papers. Both paired-method controls retain
Edman degradation. Assay 1489283 retains T cell recognition and its multi-panel
location. Neither a supporting mention nor a shared panel locator establishes
a separate MS observation.


## #1422 Related experimental material in IEDB records (2.168.0)

- [x] Verify headers and contributor locators on the pinned source, v12
  and v13 ligand and training tables. Count records, references, missing
  names and identifiers independently. Check availability of the cited review cohort.
- [x] Resolve all 15 Related Object fields by section and field, including
  optional identifiers and raw coordinates. Preserve the assayed name and
  its reference label separately. Keep relation-only records. Pass fields
  through both scanner paths, retained modalities and the existing training
  projections while leaving admission, PTM and mutation logic intact.
- [x] Support frozen tables via contributor-keyed evidence. Require exact
  provenance and source locators. Retain multiple contributors separately.
  Do not mutate or invalidate immutable releases.
- [x] Provide a cardinality-preserving lookup by reference, reported
  restriction, method, endpoint and complete tested form. Keep candidate
  provenance and distinguish zero, one and many. Require a panel for a
  reference measurement and fail closed on ambiguous or absent evidence.
- [x] Verify namesakes, modified forms, different targets and panels,
  missing IDs and names, duplicate indices and donor fan-out. Compare
  real source, contributor and projection counts. Publish a review and
  document how to use the fields with new and frozen bundles.
- [x] Bump version, run format, lint, strict docs and focused tests and review the diff.

Require full test and CI passes before merge, a clean-main build and PyPI verification.

### Review

The [audit counts](iedb-related-objects.json) cover all 6,460,481 source
rows and both frozen releases. The 308-paper list was unavailable. I used
all 380 training references with a relation and checked the named controls
separately. All 15 related fields agreed across the raw and captured records.
Both scanner paths preserved all eight unnamed relationships.

Each release retained 15,312 observations and admitted 6,006 training rows.
All admissions lacked an object IRI. The lookup returned 2,476 single leads
in the same partition, 737 ambiguous results and 2,793 with no candidate.
It preserved the row counts. Only 293 rows reported modifications.

All 34 observations in PMID 17588541 kept their labels. PMID 27143337
retained two tested forms under each of three targets. Assay 12169862
linked to 12169874. For PMID 9234479, all 43 comparisons matched Table 1
materials across responses. Requests for numeric references in their own
comparison panels failed closed. Denominator curation remains in #1538.

## #1626 Historical and current IEDB assay links (2.167.0)

- [x] Verify the October 2023 and bundle source snapshots. Inventory absent
  identifiers by reference and check for source records missing only from
  the projected tables. Check whether numeric differences survive comparison
  of the original decimal strings. Preserve raw signs including blanks.
- [x] Fix #1633. Include CEDAR observations that preserve IEDB identifiers,
  retain the original provider and URLs, and report mirror-only coverage.
- [x] Add reproducible cross-links to the existing MHCflurry source audit.
  Keep one decision per historical record and separate current observations
  and review candidates so multiple observations cannot inflate label counts.
  Expose provider assay and reference IDs, locators, evidence and both raw
  versions. Distinguish same IDs, documented dispositions and unresolved
  cases. Compare context including method, endpoint, value, unit, operator,
  specimen and condition. Fail closed on a stale or inconsistent mapping.
- [x] Check the existing cited retirement ledger against both snapshots.
  Keep proposed replacements separate from identity, duplicate, sample and
  split decisions. Document the reference-level review, conflicting evidence
  and remaining uncertainty. Keep frozen bundles and release labels intact.
- [x] Fix #1634. Preserve binding links and coverage in an audit with an
  empty MS partition. Confirm that unmatched study rows are retained.
- [x] Flag #1635. An exact ID can survive a change in the measured peptide.
  Check the projected and source records independently and keep both versions.
- [x] Exercise missing IDs, ambiguous candidates, conflicting or repeated
  records, source drift, decimal precision and raw signs with fixtures.
  Replay on the real audit, verify cardinalities and review examples.
- [x] Bump the version, run format, lint, documentation and tests and review
  the diff.

Require passing local and CI checks before merge. Verify the clean main build
and both PyPI downloads before release sign-off.

### Review

The December 17 bundle has 833,398 observations for 831,888 distinct
historical IDs. Nine IDs survive only via CEDAR. No linked references
disagree. One ID changed peptide and remains flagged in both the observation
index and the two-export audit. The 453 labels without any current ID
comprise 120 numeric, 331 qualitative and two MS encodings.

Across 66 references, four missing IDs are deliberate MS exclusions, seven
have documented retirements and 1,352 remain unresolved. These 1,352 have
1,090 single-candidate, 260 two-candidate and two three-candidate cases.
Even 119 field-identical pairs lack independent identity evidence. The 529
cases in reference 1039983 differ in comments, tissue and cell annotation.
All 353 in 1033511 differ in assay location, tissue and cell annotation.
The 183 in 1026840 have two possible records each. The comparison reports
method, endpoint, unit, sign and context differences for each pair.

All 1,176 changes among 146,338 numeric comparisons fit historical precision,
including 138 ties. Original signs and units agree. Public API checks are
recorded in `mhcflurry-2.3.0-iedb-api.json`. The release inventory,
1,413,448 source links and candidate review match the prior audit exactly.

## #1631 Faster verified measurement deduplication (2.166.1)

- [x] Profile 2.166.0 on the filtered December 17 bundle. Separate identity
  parsing, whole-group agreement checks and output construction costs.
- [x] Share decisions between the audit and compact views. Compare only
  recurring, identified records, prioritize sample disagreements and stop
  when all groups are withheld. Skip unnecessary audit work for compact
  calls. Preserve source precedence, evidence validation and exact agreement
  on every relevant field for retained groups, including unfamiliar fields.
  Recompute on the supplied rows so filters and reordering remain safe.
- [x] Test mixed and wholly conflicting groups, true duplicates, missing
  identities and input index preservation. Compare both outputs with 2.166.0
  and benchmark the same filtered loads with deduplication off and on.
- [x] Bump the patch version, run format, lint and tests and review the diff.

Require passing tests and PR checks before merge. Verify the clean main
build and published artifacts before release sign-off.

### Review

The two views matched 2.166.0 on 120 randomized fixtures, 352,341 binding
rows, 4,229,135 MS rows and 1,413,448 MHCflurry links. The latter still
collapse to 1,166,446 source records. On the December 17 bundle, sample
disagreements alone ruled out all 341,063 recurring MS rows. No bundle
rebuild, cached decisions or changes to the opt-in default are required.

After one warm-up per mode, three alternating timed runs per mode on an
M1 Pro with pandas 3.1.2 gave these medians in seconds. End-to-end times
include I/O and vary with machine load. The check was also timed directly.

| Loader | Check before | Check after | Full load with check before | Full load with check after |
| --- | ---: | ---: | ---: | ---: |
| MS | 11.565 | 2.282 | 24.444 | 14.416 |
| Binding | 0.437 | 0.202 | 3.110 | 2.941 |

## #1629 Verified measurement duplicates (2.166.0)

- [x] Preserve all original records. Add a shared, opt-in pandas helper for
  a one-row-per-verified-measurement view and a lossless annotated view.
  Require a provider assay identifier, an immutable source row, or a cited
  review linking records. Never key on a legacy label, PMID, numeric value,
  sample name, contributor overlap or biological similarity.
- [x] Remove implicit value-based and sample-based collapsing in the narrow
  binding and MS loaders. Keep assay and provenance IDs available. Apply
  optional verified deduplication before projecting away context.
- [x] Guard the entire identity group against incompatible observations.
  Differences in raw or qualified signs, endpoints, units, assay conditions,
  limits, replicate or sample identifiers, modifications or partitions must
  block consolidation. Leave unknown identities and generated controls alone.
  Keep the first compatible copy and make each decision inspectable by row.
- [x] Project the pinned MHCflurry audit into a source record index spanning
  affinity and both processing files. Distinguish multiple links to one record
  from different candidate rows. Describe all 82,602 multi-candidate labels,
  including operator, endpoint, study and sample differences. Keep source
  tables, release weights and frozen bundles unchanged.
- [x] Verify replay counts, idempotence, input order, missing identities,
  conflicts and reviewed duplicates with fixtures and the actual 2.3.0 audit.
  Document commands and limitations. Run formatting, lint, docs and tests.

Release through a green PR, a clean-main build and verified PyPI publication.

### Review

The 2.3.0 replay produced 1,413,448 links to 1,166,446 distinct
source records. All 247,002 repeated links are in the presentation pool.
Each one points to the correct source table and row. Recomputing on
processing with flanks alone retains 199,696 source rows. Both processing
variants exclude generated control labels from the source index.

Of 82,602 labels with multiple candidates, 1,102 agree across the recorded
fields other than locators and ID availability. These include 107 numeric
IEDB labels, 75 qualitative IEDB labels, 855 IEDB MS labels and 65 other
MS labels. Keep them separate pending proof of identity. The numeric review
also recovers 362 labels with multiple operator forms and 98 with different
reported endpoints. These categories can overlap.

The narrow loaders now preserve eligible observations and return source
locators. Request deduplicate=True to collapse verified copies. Existing
bundles and source tables were left intact. Formatting, lint, strict docs
and 61 focused tests passed. The full local suite started on one worker
after a memory retry. The release gate checks both full phases.

## #1622 Kim overlap and MHCflurry source coverage (2.165.0)

- [x] Reproduce the pinned Kim import and current exact/rounded redirects.
  Inventory the released MHCflurry 2.3.0 affinity, processing and multiallelic
  inputs, including repeated records and existing Hitlist reconciliation evidence.
- [x] Share operator resolution with qualification. Compare canonical identity,
  compatible units, finite values and resolved operator. Prefer exact numeric
  matches over rounded ones. Preserve strictness and withheld decisions for
  unknown, conflicting or interval evidence.
- [x] Keep each raw contributor and only redirect verified matches. Audit
  ambiguous and repeated candidates, missing links, benchmark membership and
  the effect on split exclusions. Preserve original source and line locators.
- [x] Check assay, condition and limit metadata across the MHCflurry inputs.
  Distinguish reported values, qualitative encodings and inferred restrictions.
  Leave missing experiment details unknown. Keep generated controls separate.
- [x] Reconcile counts against pinned inputs, report unresolved coverage by
  source, document the contract, and test regression fixtures plus a full replay.
- [x] Run format, lint, docs and focused tests. Start the full test script.

Release gates include both test phases, green PR checks, a clean-main
release build and verification of the public PyPI wheel and source archive.

### Review

The Kim replay compared 179,692 distinct original contributors against
821,491 IEDB and 12 CEDAR records from the December 17 bundle. The old rule
dropped 61,287 rows. One-to-one redirects now account for 46,027 exact numeric
and 6,450 rounded matches. The 127,215 retained rows include 8,687 unresolved
signs, 693 tied targets, 55,425 differing measurements, 62,408 without a molar
counterpart and two unresolved constructs. All original IDs were conserved.

The 63,538 reverse flags comprise 52,477 confirmed, 1,387 tied and 9,674
unresolved provider rows. Join those flags by provenance ID to each frozen
affinity table and group by Kim line. With the new rule no confirmed redirect
spans splits. Tied candidates span partitions for 66 lines in v12 and 622 in
v13. Unresolved operators span partitions for 61 and 83 lines respectively.
Neither frozen corpus was altered. Track the corpus-level check in #1625.

All 52,775 Kim labels in MHCflurry 2.3.0 have their original number and sign.
The new replay keeps 52,744 separately and redirects 31. The full source
inventory and reproduction instructions are in docs/model-training.md.
Historical assay-ID changes require review under #1626. The five unmatched
study/peptide rows are from PMID 31844290. The published presentation source
pool cannot establish final fit membership. #1627 covers the stability
selector's missing exclusion argument.

The 146,331 numeric IEDB candidates with surviving IDs had no raw sign or
unit changes and 1,176 numeric differences at full precision. The audit
retains both versions. Format, lint, strict docs and 32 focused tests passed.

## #1392 Measurement operators and IEDB reconciliation (2.164.0)

- [x] Pin the CSV, API and v12 snapshots. Reproduce the 1,847 differences by
  assay, reference, measurement kind and split. Check the 14 comparison controls.
- [x] Cross-check provider claims against available table evidence. Retain raw
  fields, provider value/unit/operator, reviewed operator and source locator.
  Leave unsupported or conflicting signs unresolved. Guard joins against drift.
- [x] Expose exact values, strict/inclusive bounds in either direction, and
  unreported operators through qualification, training exports and dataset access.
  Keep equality imputation opt-in and separate from observed exact values.
- [x] Test both lower controls, unit conversion, unknowns, drift, policy and raw
  provenance. Replay the audit by split and document the public contract and
  upstream discrepancy in the PR. Run format, lint and focused regressions.

Release verification requires green CI, both full test phases, a clean-main
build and inspection of the published wheel and source archive.

### Review

The December 18 API response matches the December 17 digest. Replaying all
1,847 affected IDs and 69 controls against the binding bundle preserved the
v12 values, units and endpoints. Of the previous equalities, 89 have reviewed
strict upper bounds, 119 are intervals, one has contradictory signs (#1524)
and 1,638 have provider evidence pending paper verification. Three validation
and one test observation gain a resolved limit. All 447 affected evaluation
rows leave exact-only selection. No split assignments were changed.

Formatting, lint, the strict docs build and 64 focused tests passed. The local
suite started on one worker after memory became available. Both full test
phases run on the hosted release builder. The
upstream report is a draft in the PR only. Track the separate benchmark
duplicate matching issue under #1622.

## #1573 Mötz and Halabi comparator direction (2.163.1)

- [x] Check the source design against Mötz §§2.5 and 3.2, Halabi Results and S1–S6,
  and the definition of `condition_control_for`. Retain the shared inversion rule.
- [x] Reproduce the six reversed edges and capture the current row counts. Test the
  intermediate comparator in PMID 32983136 as a direction check.
- [x] Put the Mötz edge on mock. Check that the sample and contrast projections agree
  with the quantitative table for all 355 mock and seven exposed observations.
- [x] Put only S3 and S4 on Halabi S2, the 2019 uninfected group. Preserve all six
  groups. Do not claim a donor match or link 2018 or 2020 to the 2019 baseline.
  Apply the same scope to processing data and omit links if S2 has no measured rows.
- [x] Verify the pinned inputs, the projected control IDs and unchanged observation
  counts. Run formatting, lint and focused regressions.

Release verification requires full PR CI, a clean-main build with both test phases
and public verification of the wheel and source archive.

### Review

Three regression tests failed on 2.163.0. All five focused tests passed after the
correction. The Mötz sample, contrast and quantitative projections agree. Halabi
retains 17,785 MS observations, including 695 for S2 after the existing length filter.
Reprocessing the six checksum-verified workbooks preserved all 18,433 processing
record IDs, including 724 S2 records before filtering. Only the 10,020 cross-year
comparator assignments changed in this table (#1620).

## #1618 release review for #1220 and #1619

- [x] Reproduce the blank dose failure in the December 17 bundle and inspect comparator direction.
- [x] Test missing and single-agent doses, multi-agent ambiguity, and study-specific comparator links.
- [x] Keep comparison targets queryable on untreated and unreported quantitative and processing
  rows. A target alone cannot establish treatment. Verify both native and harmonized views.
- [x] Read blank numeric cells as missing. Keep per-agent doses unset when more than one
  exposure could receive the value. Preserve a direct comparator if supplied, otherwise
  invert the study's control-to-treated links using arm identifiers.
- [x] Compare the sample query against the full local sample table and the structured contrasts.
- [x] Check formatting, lint and the focused suite. The full unit and integration suites
  run on each revision in CI and on the merged commit in the release build.

### Review

At `b7b0201`, 5,070 of 5,098 sample rows have blank dose strings. A two-arm example
also returned the treated ID as the control's comparator and assigned one dose to two agents.

The corrected projection preserves all 28 reported sample doses and matches the curated
control links for all 97 sampled arms with comparators. Across the two assay tables,
271,110 quantitative MS rows and 66,627 processing rows retain their comparison targets
and explicit untreated status. The focused suite passed 177 tests.

## Wave 13: Post-`ci-corpus-v13` Data-Integrity & Schema Cleanup (`#1606`, `#1591`, `#1586`, `#1584`, `#1198` Slice B, `#1255`, `#1203`) (`v2.159.0`+)

- [x] **`v2.159.0` (`#1606`, `#1591`, `#1586`, `#1584`)**:
  - `#1606`: Upgraded `hitlist/data/evidence_revisions/binding_assay_method_reviews.json` to `v2` (`binding_assay_method_reviews_v2`) pinning Presto's `ci-corpus-v12` and Hitlist's `ci-corpus-v13` matched-pair empirical audits (`1019xxx` vs direct fluorescence `n_matched_pairs=183`, median `log10` diff `-0.0013`, `ρ=0.7604`; vs non-1019 competitive fluorescence `n_matched_pairs=13`, median `log10` diff `-2.3554`); added consumer-ready `resolved_assay_mechanism` and `assay_calibration_group` to `METHOD_REVIEW_COLUMNS` (separating `1019xxx` as `purified_mhc_direct_refolding_kd_pmid_12135423` from true `purified MHC/competitive/fluorescence` while preserving raw IEDB tags, LOCI rows, and drift detection verbatim).
  - `#1591`: Updated `PMID 34357683` in `hitlist/data/pmid_overrides.yaml` (`override: ebv_lcl`, `cell_name: C1R` per PRIDE `PXD025877` & Cellosaurus `CVCL_3714`) and resolved study-specific registered host cell lines in `classify_ms_row()` before generic B-cell fallback, fixing inverted `src_cancer=False` / `src_ebv_lcl=True` / `cell_line_name="C1R"` across all 76,855 DR/DQ/DP rows while preserving raw `cell_name="B cell"`, distinct DR/DQ/DP samples, `is_monoallelic=False`, and unaffected generic B cells.
  - `#1586`: Removed the unindexed Tier-5 `hpa_rna` fallback in `hitlist/line_expression.py` and added `available_profiles` index matching across `resolve_sample_expression_anchor()`, `bundle_tables.py:build_samples_table()`, and `training_corpus.py` (`_clear_unindexed_sample_expression_keys`, `_enrich_quantitative_ms_expression_anchors`, `verify_training_corpus()`), keeping unresolved/unindexed tissues (`T-ALL` / `MOLT-4`, `Melanoma TIL`, `Meningioma`, `Lymph`, `trachea`, etc.) out of `(line_key, expression_backend)` foreign keys while preserving original tissue + lookup hints in `reason` and keeping unknown tissue, unindexed tissue, indexed tissue proxy, and measured zero TPM distinct.
  - `#1584`: Separated `_raw_assertion()` from `_active_assertion()` (reusing `hitlist.conditions.asserts_condition()`) in `hitlist/perturbation_schema.py` and added `knockout_genes`, `knockdown_genes`, `overexpression_genes` to `_CONTRAST_COLUMNS`, round-tripping all explicit `"none"` assertions (`117` cells / `111` arms / `51` PMIDs, including `PMID 40684438` and `PMID 37759700`) distinct from missing `""` and `"unspecified"` without promoting any absence to an active exposure.
- [x] **`v2.160.0` (`#1384` + `#1198` Slice B)**:
  - `#1384`: Replaced substring header matching in `hitlist/scanner.py:_resolve_columns()` with normalized exact `(section, field)` indexing (`by_pair`), rejecting duplicate qualified headers with both column positions and preventing IRI/cross-stage fallback across all 6 competing headings (`source_organism`, `species`, `host`, `process_type`, `disease`, `source_tissue`) in both fast and safe row paths while preserving `#470` CEDAR shift and legacy blank-category fixture compatibility.
  - `#1198` Slice B: Exposed `in_vitro_process_type` separately from host `process_type` across `scanner.py`, `builder.py`, `supplement.py`, `kim2014.py`, `netmhcstabpan.py`, `bundle_tables.py` (strict unanimous-only scalar projection onto `samples.parquet`), `schema_conventions.py` (`in_vivo_process_type`/`host_process_type -> process_type`), and `curation.py:classify_ms_row()` (guarding `src_healthy_tissue` so host `"No immunization"` cannot make an in-vitro-exposed stage untreated); curated legacy exposure fixtures (`11465720`, `11121542`, `12919753`, `20975736`, `23372163`) and verified `42735508` nonexclusive support sets & `40505327` controls with zero row multiplication.
- [x] **`v2.161.0` (`#1611` + `#1255`)**:
  - `#1611`: Updated `summarize_peptide_attribution()` in `hitlist/aggregate.py` so rows with `intervention_type == ""` whose non-empty `;`-delimited `intervention_types` tokens all belong to `PERTURBED_INTERVENTION_TYPES` (e.g. `shared_multi_arm` rows with `intervention_types == "cytokine;maturation"`) count toward `n_perturbed_observations` while excluding mixed/unperturbed/unresolved combinations and keeping `n_ambiguous_arm_observations` mutually exclusive.
  - `#1255`: Updated five registry `study_label`s against verified PubMed lead authors (`Chikata 2025` `41198628`, `Moradi 2021` `33846289`, `Altadill 2025` `40347012`, `Zhao 2008` `18206244` in `processing_assays.yaml` / `processing_assays.py`; `Nelde 2022` `35239002` in `quantitative_ms.yaml`) while preserving stable `dataset_id`s, SHA-256 pins, and source URLs; added validated `study_label_aliases` / `study_label_kind` metadata plus searchable `find_registry_studies_by_label()` and offline `check_study_label_author_consistency()` in `hitlist/qc.py` distinguishing first-author, verified co-author (`Altenburg 2026` on `Aggio` `42064070`), consortium/non-author, documented alias, and absent-author cases.
- [x] **`v2.162.0` (`#1203`)**: Added versioned `hitlist/data/parquet_schema_dictionary.yaml` (`schema_dictionary_version: 1`) covering raw caches, exported views, Arrow types, missingness, key scopes, read aliases, and explicit `#1191`/`#1192`/`#1196` boundaries; fixed `pinned_source_verified` and `wildtype_base_allele_pmhc_in_iedb` to emit nullable Arrow `bool` across mixed, all-null, and empty `binding_affinity.parquet` & `pmhc_stability.parquet` partitions (`parquet_io.py`, `model_training.py`, `training_corpus.py`); unified native-to-shared quantitative projections under `NATIVE_TO_UNIFIED_QUANTITATIVE_RENAME_MAP` (`schema_conventions.py`), consolidated `raw_measurement_units -> raw_measurement_unit` and `processing_assays` `organism_name -> processing_species` (preserving `source_organism` strictly distinct), enforced bidirectional agreement & mismatch rejection on `arm_id`/`condition_id`, `control_arm_id`/`control_condition_id`, and `expression_match_tier`/`expression_tier`, added `resolve_expression_parent_profile_key()` (`Raji -> RAJI`, `SaOS-2 -> SAOS2`, `HCT 116 -> HCT116`, `SCaBER -> SCABER` with ambiguous-alias rejection), 3-field `(assay_method, response_measured, assay_ontology_code)` lookup (`#1436`), on-demand derived response frequency (`#1452`), and structural PDB crystallization guardrails (`6DKP`/`6D78`).
- [x] **`v2.163.0` (`#1220`, `#1574`, `#1580`)**:
  - `#1220`: Updated `parse_strazar_2023_monoallelic_ssv()` (`hitlist/quantitative_ms.py`) and `hitlist/data/quantitative_ms.yaml` to separate reported compound `inhibitor_compound="Torin"` from unasserted targets (`perturbation_target=""`, no fabricated `Torin1`/dose/unit) while keeping verbatim `TorinTreated` labels, `PBS_starvation`, and `control_condition_id` intact; added unified cross-table `extract_exposure_records()` and `query_exposure_evidence()` (`hitlist/perturbation_schema.py`) distinguishing `exposed`/`explicitly_untreated`/`unreported`, supporting multi-exposure arms, and keeping cytokine readouts separate from cytokine exposures across raw & exported tables.
  - `#1574`: Extended `hitlist/data/cell_lineage_ontology.yaml` and `hitlist/cell_lineage.py` (`classify_cell_lineage()`, `attach_orthogonal_cell_lineage()`) + `hitlist/perturbation_schema.py` to prefer reviewed `condition_stimulation` tokens before free text, classify named agents (`activated_poly_ic`, `activated_amplivant`, `activated_mpla`, `activated_cpg`, `activated_mdp`) and receptor-only strings (`activated_tlr_agonist`, `activated_prr_agonist`) without conflating them into `activated_lps`, preserve all 8 true LPS arms (including `PMID 36605211`), stop bare `"untreated"` from asserting `"resting"`, and add reviewed `condition_stimulation` tokens (`Amplivant`/`PolyIC`) on Kessler `PMID 39827205`.
  - `#1580`: Added declarative `hitlist/data/binding_condition_reviews.yaml` (`binding_condition_reviews_v1`) and `expand_binding_condition_calls()` in `hitlist/binding_assay_context.py` recovering all 283 opposite-call pairs (`130` lower-only at `1 ug/ml` e.g. `23005167`, `153` higher-only at `10 ug/ml` e.g. `23005162`, leaving `0 ug/ml` baseline `unresolved`) and keeping `332` ambiguous `1 or 10 ug/ml` records (e.g. `23005160`) unexpanded while preserving all `615` published aggregate positives without double counting.

## Wave 11: Build/Export Speedup (`#63`), Allele Normalization & 5-Modality `alleles.parquet` Completeness, Shotgun MS Wave 3 (`#1155`), Canine & Proteogenomics (`#666`/`#41`/`#42`) (`v2.137.0`+)

- [x] **`v2.137.0` (`#63` Build-Time & Training-Corpus Export Profiling + Speedup)**: Profiled post-scan `build_mhc_bundle` stages (301.4s -> **103.8s, 2.9× faster**) and `export_training_corpus` (399.3s -> **259.5s**, peak RSS `7,117 -> 5,965 MB`, disk footprint `1,136.6 -> 754.8 MB`, `-33.6%`) with 100% exact parity:
  - Eliminated 110-column `out.iloc[pos]` DataFrame copies and slow Arrow `.loc` scatters in `hitlist/mhc_genotypes.py` (`recover_bundle_allele_sets`: **70.4s → 8.9s, 7.9×**).
  - Replaced 12-string-column 6.35M-row `groupby.agg(nunique)` and string merges in `hitlist/bundle_tables.py` with dense `int32`/`uint64` packed key aggregation and `np.bincount` (`build_samples_table`: **149.3s → 51.7s, 2.9×**; `build_alleles_table`: **25.2s → 11.9s, 2.1×**).
  - Added shared `prequalified=` + `include_excluded=False` qualification path and minimal column slicing in `hitlist/model_training.py`, factorized `canonical_binding_study_id()` in `hitlist/binding_assay_context.py`, factorized `resolve_quantitative_ms_sample_links()` in `hitlist/quantitative_ms.py`, added zstd/dictionary kwargs to `atomic_write_parquet()` in `hitlist/parquet_io.py`, and switched `export_training_corpus()` in `hitlist/training_corpus.py` to row-group streaming `ParquetWriter` (`zstd-1`, selective dictionary encoding, `pa.default_memory_pool().release_unused()`).
- [x] **`v2.138.0` (Allele Normalization, 5-Modality `alleles.parquet` Completeness & `mhcgnomes`/`mhcseqs` Upgrade)**: Bumped `mhcgnomes>=3.106.0` & `mhcseqs>=2.56.3`, added centralized `canonicalize_mhc_allele_set()` / `canonicalize_mhc_allele_set_series()` + stringified-null allele rejection across `quantitative_ms` & `processing_assays` (fixing `stopfer_2020_hipmhc_tmt` 164,901 literal `"nan"` rows, `nanaware_2024_lymph_dc` `H2-IAb -> H2-AA*b/AB*b`, `meurer_2021_dp_dm` duplicate `HLA-`, `motz_2022_pig_sla_class1` exact 8-allele `SLA-1/2/3`, `cagi_2026_cyhv2_mhcii` `CarassiusGibelio-DDA;CarassiusGibelio-DFA`, `harrison_2026_chicken_bf2_2101` `Gaga-BF2*021:01`), added streaming 5-modality `AlleleStatsAccumulator` in `hitlist/bundle_tables.py` emitting `n_processing_assay_peptides` & `n_quantitative_ms_peptides` in `training_corpus.py`, and enforced zero-stringified-null + zero-orphan-allele verification across all 5 fact tables in `verify_training_corpus()`.
- [x] **`v2.139.0` (`#1167` Kim et al. 2014 public MHC-I binding measurements + `openvax/mhcflurry#656` release-build pin)**: Registered checksum-pinned `kim2014` (`bdata.20130222.mhci.public.1.txt`, `179,692` rows, SHA-256 `772d4aab7a1ecfea...`) in `hitlist/downloads.py`, `hitlist/data/evidence_revisions/kim2014_binding.json`, `hitlist/kim2014.py`, `hitlist/builder.py`, `hitlist/cli_export.py`, and `hitlist/model_training.py` (adding `mixed_molar_affinity` to `MOLAR_AFFINITY_ENDPOINTS` and `exclude_benchmark_partitions=`); live-verified `118,405` retained rows (`62,402` novel pMHC pairs + `56,001` distinct value/op measurements + `2` unresolved `HLA-A3/11`; `61,287` verified duplicates redirected via `62,937` contributor links -> `+106,463` newly qualified nM training rows across 6 species with `=`, `>`, `<` bounds preserved verbatim); filed `openvax/mhcflurry#656` for `datacache 2.0.0` vs `mhcflurry`'s `datacache<2` cap and temporarily pinned `datacache@b3676b4c` (`1.42.4`) in `.github/workflows/release-build.yml`.
- [x] **`v2.140.0` (`#1169` Bassani-Sternberg 2016 melanoma HLA-I/II + `#1155` Tier 4 baseline linkage + `AlleleStatsAccumulator` peptide-less allele fix)**: Packaged deterministic `hitlist/data/supplementary/bassani_sternberg_2016_melanoma.csv.gz` from `PMC5121339.1/ncomms13404-s3.xlsx` (`173,626` observations: `148,990` HLA-I across 25 biopsies + `24,636` sequential HLA-II across 21 biopsies; exact `44,150` / `35,969` parity with MHCflurry's legacy 4-patient class-II overlap filter), added `Mel-5` 2-digit HLAminer typing verbatim from `ncomms13404-s1.pdf` Table S2, ingested `bassani_sternberg_2016_melanoma` into `quantitative_ms.parquet` (`173,626` log2-intensity rows), added perturbation-safe Tier 4 baseline genotype `ms_sample_id` linkage (`+663,534` newly linked rows live on `v12`: `38.60% -> 46.91%`, plus `bassani_sternberg_2016_melanoma` Tier 2 linkage -> `~48%`), and fixed `AlleleStatsAccumulator` to retain peptide-less allele-level processing-assay entries (Bashirova 2020 `n_alleles=954`, `0` orphans).
- [x] **`v2.141.0` (`#1170` Pearson 2016 / Bassani-Sternberg 2017 S2 reanalysis + `#1171` Mommen 2014 EThcD)**: Packaged deterministic `pearson_2016_bs2017_s2.csv.gz` (`47,050` donor-peptide rows / `22,302` distinct peptides across 18 Pearson 2016 B-LCL donors from `PMC5584980.1/pcbi.1005725.s003.zip`, preserving original `PMID 27841757`/`PXD004023` alongside `reanalysis_pmid=28832583`, verified Table S1/S1A genotypes with explicit omitted HLA-C on 10 untyped donors, and shared `origin:PXD004023:ebv_lcls_multiple_donors` lineage across `27841757`/`32357974`) and `mommen_2014_gr_ethcd.csv.gz` (`13,074` unique peptidoforms / `12,202` distinct peptides / `3,306` exact `EThcD` sequences collapsed across all 7 fragmentation sheets onto the single `GR (EBV-LCL)` specimen with verbatim 2-digit HLA genotype `HLA-A*01;HLA-A*03;HLA-B*07;HLA-B*27;HLA-C*02;HLA-C*07`); marked legacy NetMHC single-allele IEDB highlight rows `restriction_evidence: predicted`; ingested `pearson_2016_bs2017_s2` (`47,050` linear raw rows), `bassani_sternberg_2017_s1` (`63,000` log2 rows, strictly separate from S2), and `mommen_2014_gr_ethcd` (`33,768` PSM Precursor Area rows across 7 methods) into `quantitative_ms.parquet` (`+143,818` rows).
- [x] **`v2.142.0` (`#1168` Historical SysteMHC Atlas `180409_master_final`)**: Pinned `data_systemhcatlas.20190506.tar.bz2` (`15,703,955` B, SHA-256 `3db7aaa297f03ff2...`) and mapped all 23 `SYSMHC00001`–`SYSMHC00023` datasets to verified primary PMIDs, PRIDE accessions, synthetic-library flags (`SYSMHC00020`–`00022`), and shared specimen-lineage origins in `hitlist/data/evidence_revisions/systemhc_atlas_180409.json`; implemented `hitlist/systemhc_atlas.py` (`scan_systemhc_atlas`, `extract_systemhc_legacy_view`, `reconcile_systemhc_against_observations`) preserving all raw SysteMHC fields, keeping inferred `top_allele` strictly marked `restriction_evidence="predicted"` / `is_predicted_restriction=True` and `is_binding_assay=False` (never converting `annotation_score` into binding affinity), and wired optional ingestion/reconciliation into `downloads.py`, `builder.py`, `cli_export.py`, and `cli_qc.py`; live-verified on all `1,043,679` rows (`0` unresolved alleles, `85,476` legacy `prob>=0.99` single-allele pairs, `193,553` same-study reanalysis overlaps deduplicated with provenance redirects, `845` synthetic-library rows excluded, `515,633` retained rows including `+112,050` novel peptides).
- [x] **`v2.143.0` (`#1172` Sarkizova 2020 MOESM3/MOESM4 reconciliation + `#1173` Bassani-Sternberg 2015 / Gloger 2016 / Hassan 2013 / Ritz 2016 reconciliation)**: Pinned Sarkizova 2020 MOESM3 (`67.3 MB`, 95 allele sheets, `207,894` pairs) & MOESM4 (`17.0 MB`, 12 patients) in `sarkizova_2020_reconciliation.json`, proving `207,889/207,889` (`100.000%`) valid 20-AA monoallelic parity (`217,243` Class I + `2,650` non-classical `HLA-G*01:01` accounting for `99/101` class-I-only misses, while all `5/5` unmatched pairs contain ambiguous IUPAC `X`/`B` residues), zero duplication with `sarkizova_2020_monoallelic_hla1` (`#1155`), and `16` reused Abelin 2017 `MSV000080527` lineage links; reconciled all 4 `#1173` multiallelic cohorts in `historical_multiallelic_reconciliation.json`, generated per-sample `peptide_attributions/` CSVs for Hassan 2013 (`11,511` JYpp65/HHC peptides, keeping `2,554` `"n.q."` rows unattributed and JYpp65 strictly separate from BS2015 JY), Gloger 2016 (`10,239` peptides scoped to `source_tissue=skin` to protect 79 patient serum rows), and Bassani-Sternberg 2015 (`22,244` peptides across 7 lines), recovered all `4` confirmed IEDB-gap peptides (`FLDITNPKA`, `GSHSMRYFH`, `TWAGSHSMRY`, `VLAPEGSVPNK`), documented Ritz 2016 HEK293 `HLA-C*07:02` vs `HLA-C*07:01` (`PMID 28834231`) explicitly, and verified Shraibman 2016/2019 holdout coverage.
- [x] **`v2.144.0` (`#1174` Schuster 2018 1,330 `H2-D*b`/`H2-K*b` conflicts + `#1175` 2020/2023 historical IEDB reconciliation)**: Reconciled all 1,330 Schuster 2018 (`PMID 30377239`) `H2-D*b`/`H2-K*b` MHCflurry-vs-IEDB differences against primary supplementary tables and reconciled 2020/2023 historical IEDB snapshots, completing all 9 MHCflurry `#655` parity issues (`#1167`–`#1175`).
- [x] **`v2.145.0` (`#41`/`#42` Non-canonical ORFs & somatic neoantigens + `#666`/`#674` dated canine audit)**: Shipped non-canonical ORF & somatic neoantigen schema/curation (`#41`, `#42`) plus dated canine DLA audit (`#674`, Refs `#666`).
- [x] **`v2.146.0` (`#1177` MS experiment metadata backfill)**: Backfilled MS experiment metadata (`#1177`) across the corpus metadata contracts.
- [x] **`v2.146.1` (`#1186`)**: Dropped empty `cta` and `alleles` optional-dependency extras from `pyproject.toml`.
- [x] **`v2.147.0` (`#1222` Streaming chunked scanner/Parquet writer + `#1187`, `#1188`, `#1219` build fixes, Refs `#63`)**: Eliminated the 27 GB `hitlist build mhc-bundle` memory spike and sped up IEDB scanning (`1,023,567`-row real-IEDB A/B vs `origin/main`: peak memory footprint `7.32 GB -> 2.21 GB` `-70%`, max RSS `8.02 GB -> 1.68 GB` `-79% / 4.8×`, Arrow pool `1,249 MB -> 822 MB` `-34%`, scan wall time `59.1s -> 47.3s user` `-20%`, 100% exact 97-column parity on 250K rows):
  - Added compact `_AssaySeenTracker` bitset, chunked C-transposed `_ScanRows`, and `scan_partitioned_tables()` flushing 100K-row chunks directly into dictionary-encoded PyArrow Tables (`hitlist/scanner.py`); deferred optional-column parsing past duplicate/early-skip/filter checks and widened provenance payload capture batches to 512 rows (`hitlist/provenance.py`).
  - Wired streaming partitioned scanning, temporary build-time dictionary encoding (`reference_authors`/`reference_title`/`antigen_processing_comments`/`assay_location_in_reference`), category-preserving concatenation, and immediate intermediate frame release in `hitlist/builder.py`, paired with streaming sorted row-group `ParquetWriter` in `hitlist/parquet_io.py`.
  - Fixed `#1187` (`shapiro_2025_hap1` `_resolve_dataset_assets()` skipping archival `hap1_assets.json` when `source_assets` is pinned), `#1188` (`_read_systemhc_csv()` detecting tar/bz2/gzip by content on extensionless `datacache` files), and `#1219` (`_MHC_DESIGNATION_TYPES` adding `AlleleWithoutGene` for `kim2014` `BoLA-HD6` and `_KNOWN_INVALID_MHC_TOKENS` adding `HLA-A3/11`).
- [x] **`v2.147.1` (`#1279` + `#1240` + `#63` SysteMHC reconciliation memory reduction)**: Fixed the two `presto-readiness` failures caught during the `v12` build (`hitlist/supplement.py` normalizing `host_sex`/`host_geolocation` via `normalize_host_sex()`/`normalize_host_geolocation()`, fixing `170,545` `bassani_sternberg_2016_melanoma` rows; `hitlist/systemhc_atlas.py` + `systemhc_atlas_180409.json` marking deleted obsolete IMGT/HLA `HLA-C*03:01` as `unresolved`, fixing `zero_unaccessioned_classical_hla`); pre-filtered `reconcile_systemhc_against_observations()` to SysteMHC peptides/PMIDs (`#63`); materialized and verified `ms_sample_id` foreign keys directly inside `write_quantitative_ms_parquet()` / `build_quantitative_ms()` with `n_linkable_ms_rows`/`n_linked_ms_samples`/`ms_sample_link_status` reporting (`#1240`).
- [x] **`v2.148.0` (`#678` `ci-corpus-v12` + `training_corpus/v12`)**: Rebuilt immutable MHC bundle `2026-12-17T00-22-52Z` on released `hitlist==2.147.1` (`6,827,588` MS rows `+479,775` vs `v11`, `1,815,020` unique peptides, `5,060` samples, `982` bundle / `1,012` 5-modality alleles, `962,109` binding rows `+118,403` from Kim 2014, `243,165` retained SysteMHC Atlas rows, `8,293,513` peptide mappings across `390` proteomes; `15/15` `presto-readiness` invariants passed, `0` unrecognized MHC tokens); rebuilt `quantitative_ms.parquet` v4 (`8,301,109` rows / `37` datasets, SHA-256 `8cfb9976...`) with **`4,062,624`** materialized FK-verified `ms_sample_id` links (`48.94%` of all rows / `59.72%` of linkable rows across `243` samples, `#1240`); exported & verified `/Users/iskander/.hitlist/training_corpus/v12` (`13` files, `33,577,968` total rows, `cross_partition_reuse=0`); published immutable GitHub Release `ci-corpus-v12` (`18` SHA-256-verified assets, `observations_meta.json` SHA-256 `43961d86190f1b637ba9e7bc3fe52506992a482202e0cd6e23524c36bd2f51b7`) and switched CI & release-build workflows to `ci-corpus-v12`.

## Wave 12: `oncoref.antigens` Upgrade (`#1274`), P0 Audit Fixes (Bucket 1), Measurement/MS Covariates & Presto DIA/DDA Contract (`#1204`, `#1272`, `#1183`) (`v2.149.0`+)

- [x] **`v2.149.0` (`#1274` `oncoref>=1.67.15,<2.0.0`, default `antigens` CTA policy & multi-species dog/mouse catalogs)**: Bumped `oncoref>=1.67.15,<2.0.0` in `pyproject.toml`; removed all deprecated `oncoref.cta` / `oncoref.cta_selection` / `oncoref._legacy` imports and warning suppressors from `hitlist/genes.py` and `hitlist/cta_expression.py` (guarded by an AST regression test); switched `resolve_expression_table()` and `hitlist export cta-evidence --cta-policy` default to `"antigens"` while preserving offline verification of archived `legacy`, `cta_selection`, and pre-2.1.24 evidence bundles via `VERIFIABLE_CTA_POLICY_SELECTORS`; registered all 10 `oncoref.antigens` sets (`CTA`, `CTA-M`, `CTA-F`, `CTA-MF`, `CTA-P`, `CTA-G`, `CTA-Pl`, `CTA-Dev`, `CA`, `RA`) in `hitlist/data/gene_sets.yaml`; added `species` (`human`, `dog`, `mouse` + scientific aliases) support across `load_gene_set()`, `hitlist pmhc --species ... --gene-set ...`, `_resolve_cta_policy()`, and `resolve_expression_table()`.
- [x] **`v2.150.0` (`#1294` MS perturbation/arm-condition gating for Tsarina)**: Stopped `_classify_arm_intervention()` in `hitlist/perturbation_schema.py` from silently defaulting role-free, exposed, mixed, and unprofiled MS arms to `unperturbed_control`; added explicit `stimulation`, `transfection`, `antigen_exposure`, `mixed`, and `unresolved` values to `INTERVENTION_TYPES`, preserved `intervention_types` / `is_multi_factor` / `condition_status` / `condition_combination` and structured exposure fields (`stimulation`, `transfection`, `transduction`, `antigen_exposure`, `infection`, `antigen_expression_mode`) without treating background `condition_genetic_variants` alone as a treatment; carried tri-state `profiled` (`"true"`/`"false"`/`""`) through arm projection while resolving comparators over the full arm inventory and excluding explicitly unprofiled arms from measured output by default (`include_unprofiled=False`); kept the Ilca `PMID 30484775` rescue+control guardrail intact and kept explicit comparator role separate from the sample dimension's derived baseline flag (`conditions.py`).
- [x] **`v2.151.0` (Wave 12 Bucket 1 PR B — `#1245`, `#1210`, `#1241`, `#1223`, `#1191`)**:
  - `#1245`: Sourced yeast display host from `hitlist/data/processing_assays.yaml` (`Saccharomyces_cerevisiae_RJY100` with explicit PMC Methods citations across Huisman `37558657`, Rappazzo `32887877` yeast arms leaving 119 MOESM6 `cell_free_recombinant` IC50 rows untouched, Huisman `35781135`, and Huisman `36649909`; Holec `41264236` / `PMC12663924` verified unconfirmed and left unresolved `""`).
  - `#1210`: Removed Marijt 2018 Table 1 footnote-c NetMHC predicted HLA-A*02:01 IC50s (`16` rows) from measured `mhc_capture_detection` supervision (`quant_value=NaN`, `value_status="predicted_not_measured"`, `eligibility_status="excluded_in_silico_prediction"`, `endpoint="other"`, `cell_line_name=""`, `processing_pathway="unknown"`), preserving raw predicted values, footnote provenance, and per-candidate experimental validation tier in `source_locator` + validator invariants.
  - `#1241`: Added NaN-safe `_scalar_str()` in `hitlist/quantitative_ms.py` so missing scalars never stringify into literal `"NAN"` (102 Nanaware S6a unresolved sequences) or `"nan"` (1,783 Nanaware `biological_replicate`, 51 Stopfer `DatasetS3A` `run_id`), while preserving genuine `"NAN"` peptides, explicit literal `"nan"` IDs, and raw `"NaN"` measurement tokens without blanket string replacement.
  - `#1223`: Added declarative `hitlist/data/binding_target_reviews.yaml` + `review_binding_targets()` in `hitlist/binding_assay_context.py` and `model_training.py` excluding PMID `22737070` assays `2372143`–`2372148` (pentamer TCR avidity decay on T cells, `exclusion_reason="non_pmhc_stability_target"`) from measured pMHC stability targets while keeping PMID `22737070`'s 415 purified `IC50` rows and counterexample PMID `19755422` assay `3477337` (scTCR tetramer probing pMHC stability) admitted.
  - `#1191`: Added explicit `cellular_mhc_binding`, `cellular_mhc_stability`, `lysate_mhc_binding`, and `lysate_mhc_stability` pathways to `PROCESSING_PATHWAY_VALUES` / `DEFAULT_PATHWAY_STAGES` and updated `_harmonize_binding_like_frame()` + `verify_training_corpus()` in `hitlist/training_corpus.py` to derive per-row pathway and stage applicability from `assay_preparation` (keeping mixed preparations like PMID `19734234` 5,837 cellular / 9,683 purified distinct and leaving unknown preparation at `processing_pathway="unknown"` with zero unsupported stage assignments).
- [x] **`v2.152.0` (Wave 12 Bucket 1 PR C — `#1246`, `#1189`, `#1262`, `#1232`, `#1239`)**:
  - `#1246`: Wired `antigen_processing_comments` substring rule matching through `hitlist/curation.py`, `hitlist/scanner.py`, and `hitlist/observations.py`; cleared erroneous IEDB `Cell Line / Clone` tags on explicit primary tissue (`cell found in tissue`) under `cancer_patient`/`adjacent`/`healthy` overrides; updated `hitlist/data/pmid_overrides.yaml` rules for PMID `29557506` (separating 10,912 primary GBM tumors + 6,564 GSC lines from benign CNS), `18299400` (189 normal mouse thymocytes vs 295 EL4 lymphoma), `35051231` (30,466 THP-1 + 5,996 A-549 cell lines + 10,055 P4 moDCs vs 51,769 surgical lung), and `32157095` (11,765 C3N-02289 matched normal lung + 7,564 lung SCC primary tissue + 34 supplement lung tumors).
  - `#1189`: Added source-qualified `_null_pmid_reference_key_series()` (`iedb_ref:<id>` / `cedar_ref:<id>` / `iedb_submission:<id>` fallback) to `derive_sample_id()`, `_compute_sample_ids_with_patterns()`, `compute_sample_ids()`, and `samples.parquet` (`study_id`) in `hitlist/bundle_tables.py` ONLY when `pmid` is absent (leaving all `pmid<N>:*` IDs byte-identical), eliminating all 3 null-PMID collisions across 7 IEDB references (`1022782`/`1027271`/`1028836`, `1026752`/`1026802`, `1031895`/`1031706`) and restoring `1027271` acquisition metadata (`LTQ Orbitrap Elite` / `Mascot`).
  - `#1262`: Replaced order-dependent `_first_non_empty_by_code()` in `build_samples_table()` with O(n_rows) order-invariant `_union_delimited_tokens_by_code()` (`mhc_locus_set`, `serotypes`), `_mode_non_empty_by_code()` (`reference_title`, `host_species`, MHC provenance/restriction/basis), and `_host_preferring_proteome_by_code()` (`proteome_id`, preferring resolved host/presenting species proteome on mixed host+pathogen samples such as PMID `33731925`).
  - `#1232`: Added specimen-first `_resolve_single_line_anchor()` and `_find_all_anchors_by_label()` in `hitlist/line_expression.py` (with `MUTZ-3` registered in `hitlist/data/line_expression_anchors.yaml` and feeder-suffix exclusion for `"A549 feeders"`), preventing comparator/group/disjunctive `sample_label`s from hijacking incompatible `cell_name`s or assigning arbitrary Tier 1 profiles across PMIDs `34391887`, `33141586`, `26154972`, `27543614`, `38117652`, `38691588`, `29314611`, and `35051231` while retaining same-line derivative refinement and engineering Tier 2 safeguards.
  - `#1239`: Gated human expression anchors on human species (`Homo sapiens`/blank) in both `build_samples_table()` and `_enrich_quantitative_ms_expression_anchors()` (eliminating human GTEx proxies on `Bos taurus` Nielsen `29115832` and `Sus scrofa` Mötz `36146698`); passed `attributed_sample_label` and `engineered_material_mask` in `build_samples_table()` (fixing Chong `29242379` `CM467 -> GM12878` Tier 3); aligned canonical tier spelling `expression_match_tier` + `expression_parent_key` across `samples.parquet`, `quantitative_ms.parquet`, and `schema_conventions.py`; resolved `ms_sample_id` before expression enrichment in `training_corpus.py` so all linked `quantitative_ms` rows inherit exact sample-level expression provenance (aligning Shapiro `40113210` WT Tier 1, Meurer `33025005` engineered Tier 2, Chong `CM467` Tier 3, and all newly linked v12 cohorts).
- [x] **`v2.153.0` (`#1204` Verbatim measurement text & scoped LoD semantics + `#1272` MS covariates & ion-mobility schema + `#1183` §2 deconvolution & per-run LoD quantiles)**:
  - `#1204`: Preserved verbatim source tokens (`quantitative_measurement` -> `raw_measurement_text` -> `measurement_raw`) and raw vs normalized operators (`raw_measurement_inequality` vs `measurement_inequality`, `censoring_status`) across `hitlist/model_training.py` and `hitlist/training_corpus.py`, stopping `_harmonize_binding_like_frame()` from inferring `below_lod`/`reported_lod` from `<`/`<=` without explicit scoped `lod_value`/`lloq_value` evidence (enforced in `verify_training_corpus()` while preserving `unit_qc_flag`).
  - `#1272` (ion-mobility schema & sample covariates): Added `ION_MOBILITY_MODE_VALUES` (`none`/`TIMS`/`FAIMS`/`TWIMS`/`DTIMS`/`unknown`), `classify_ion_mobility_mode()`, `ion_mobility_mode`, and `faims_cv_voltages` across `hitlist/curation.py`, `hitlist/export.py`, `hitlist/bundle_tables.py`, and `hitlist/data/pmid_overrides.yaml` (Stražar 2023 PMID `37301199` `FAIMS` `"-50;-70"`, Comduhr 2026 `42653321` `CID`/`TIMS`/`label-free`, Gomez-Zepeda 2024 `38480730` `TIMS`/`label-free`, Marcu 2021 `33858848` `CID;HCD`/`label-free`, Kessler 2025 `39827205` `OX:M`/`label-free`).
  - `#1272` (quantitative MS propagation & per-study reconciliation): Upgraded `lookup_pmid_ms_acquisition()` in `hitlist/processing_assays.py` to merge `pmid_overrides.yaml` over `ms_acquisition.yaml` and derive `alkylation_state`, `fdr_tier`, `ion_mobility_mode`, and `faims_cv_voltages`; bumped `quantitative_ms` to `SCHEMA_VERSION = 5` with 7 new columns (`fragmentation`, `alkylation_state`, `fdr_tier`, `ion_mobility_mode`, `faims_cv_voltages`, `quant_metric`, `quant_evidence_type`), `backfill_quantitative_ms_sample_covariates()`, per-sheet `fragmentation` in `parse_mommen_2014_gr_ethcd_workbook()`, Shapiro bulk proteomics `DDA`/`DDA_MS1_LFQ`/`FragPipe 22.0 (MSFragger + IonQuant)`, Pollock untargeted TMT `DDA`/`PEAKS Studio 8.5`/`HCD`, Nanaware `PEAKS XPRO;PEAKS Online`/`HCD`, PsA 2026 `FragPipe 22.0 (MSFragger + MSBooster + Percolator + IonQuant)`/`CID`/`open_cysteinylation`/`TIMS`, Meurer `Mascot 2.5.1; Proteome Discoverer 1.4`, Stopfer 2020 `Q Exactive HF-X`/`Mascot 2.4 (Proteome Discoverer 2.2)`, and NCBI-verified Wave 3 landmark MS-paradigm audit entries (`wilhelm_2021_prosit_proteometools` PMID `34099720`, `phulphagar_2023_timstof_pasef` `37142057`, `klaeger_2021_faims_hla` `34391888`, `ouspenskaia_2022_nuorf_faims` `34663921`, `wahle_2023_imbas_diapasef` `38043703`).
  - `#1183` §2 (deconvolution & per-run LoD quantiles): Added `QUANT_METRIC_VALUES`, `QUANT_EVIDENCE_TYPE_VALUES`, `derive_quant_metric()`, `derive_quant_evidence_type()`, streaming `QuantitativeMsRunStatsAccumulator`, and `summarize_quantitative_ms_runs()`, exporting & verifying `quantitative_ms_runs.parquet` (row-count conservation + `empirical_run_min <= p01 <= ... <= p99 <= max_observed` monotonicity) inside `hitlist/training_corpus.py`; live-verified across all `8,301,109` rows / `37` datasets (`81.3s`: `74.7%` `fragmentation`, `62.7%` `alkylation_state`, `67.0%` `fdr_tier`, `19.0%` `ion_mobility_mode`, `100.0%` non-unknown `quant_metric`, `1,832` runs).
- [x] **`v2.154.0` (`#1217` SysteMHC 23-ID project-map reconciliation, Schuster 46,578-row receipt, `SYSMHC00001` fallback vs original separation & 16,075 residual accounting)**:
  - Reconciled all 23 `SYSMHC00001`–`SYSMHC00023` entries in `hitlist/data/evidence_revisions/systemhc_atlas_180409.json` (`v2`) against archive sample labels (`1,043,679` raw rows / `712,317` `prob>=0.99`), PRIDE Archive v2 API, and SysteMHC Atlas v.231201, preserving original, fallback, historical v1, corroborated PRIDE (`PXD000450`/`PXD004964`/`PXD002439`/`PXD003051`), PeptideAtlas (`PASS00211`/`PASS00270`), dual-citation (`PXD004233` citing `24616531` + `27503676`), unpublished (`02`–`04`), and conflicted (`SYSMHC00011` `25810538` vs `26467324`) claims in distinct structured roles (covering all 9 disputed v1 mappings = `128,853` raw rows / `136` sample labels).
  - Updated `hitlist/data/evidence_revisions/schuster_2018_restriction_reconciliation.json` (`v2`) replacing the erroneous `n_sysmhc00018_rows: 0` note with verified archive counts (`46,578` raw rows, `171` distinct sample labels, `34,950` at `prob>=0.99`, `3,219` predicted single-allele pairs agreeing `1,917` vs `4+4=8` with live mAb-annotated IEDB) kept strictly separate from exported observation counts (`12,976` retained, `21,721` redirected, `253` within-SysteMHC duplicates).
  - Fixed `hitlist/systemhc_atlas.py` and `hitlist/builder.py` so `SYSMHC00001` keeps `systemhc_original_pmid=<NA>` and contributor `original_pmid=""` (never stamping fallback `28985418` into `original_pmid`) while recording `systemhc_fallback_pmid=28985418`, `systemhc_pmid_role="atlas_fallback"`, and `systemhc_atlas_v231201_pmid="26154972"` separately; redirected all retained-eligible `within_systemhc_duplicate` rows (`1,817`) via `"within_file_overlap"` and explicitly accounted for `min_mhc2_length=12` short MHC-II exclusions (`14,258`) so `1,817 + 14,258 = 16,075` resolves with `n_unaccounted_residual == 0`.
- [x] **`v2.155.0` (`#1570` + `#1605` Native observation-level `arm_id` linkage & `attribute_peptides()` propagation)**:
  - Add `resolve_observation_arm_linkage()` & `attach_observation_arm_linkage_from_patterns()` in `hitlist/perturbation_schema.py` (with `curation._data_path` isolation + stat-keyed contrast cache), linking via `sample_id -> samples.parquet` / `patterns_df` `(pmid, condition_id)` first while preserving original study references on null-PMID rows, storing nullable `arm_id`/`condition_id`, multi-arm `supported_condition_ids`, explicit `arm_condition_linkage`, and contrast-derived `intervention_type`/`intervention_types`/`is_control_arm`/`control_role`/`condition_status`/`profiled` strictly independent of the sample-level derived baseline flag.
  - Materialize all 10 MS-only linkage columns onto `mhc_ligand_ms_observations.parquet` in `hitlist/builder.py` (and register in `MS_ONLY_COLUMNS` in `hitlist/bundle_tables.py` so `binding.parquet` stays lean).
  - Propagate `attributed_sample_label`, `src_activated_apc`, `src_adjacent_to_tumor`, `sample_id`, and all 10 arm-linkage/perturbation columns natively through `attribute_peptides()` and `summarize_peptide_attribution()` in `hitlist/aggregate.py` (including pre-v13 fallback via sibling `samples.parquet`, preserving partial caller-supplied condition columns & `arm_profiled` and excluding unprofiled/engineered rows from `n_unperturbed_control_observations` per `#1605`), verified for strict 1:1 row-count invariance, single reviewed arm, shared multi-arm membership (`#1575`), no-match, homogeneous vs heterogeneous multi-arm, and the 209-sample comparator-vs-baseline separation invariant.
- [x] **`v2.156.0` (`#1198` Slice A — multi-arm treated/untreated/shared exposure curation)**:
  - Extended declarative elution mapping in `hitlist/curation.py`, `hitlist/export.py`, and `hitlist/perturbation_schema.py` with `detected_groups` (`group:<name>` tokens preserving unknown clone identity without multiplying rows), `elution_token_condition_ids.suffix` delimiter matching, and stage-3c `mhc_class`/statement-map guards preventing Class-II rows from binding Class-I-only arms or single baseline labels from clobbering treatment-specific / shared multi-arm rows.
  - Curated all 7 Slice A cohorts in `hitlist/data/pmid_overrides.yaml` (+ `hitlist/data/specimen_lineage.yaml`): Chong 2020 DAC (`32157095`: `62` DAC-only / `62` untreated-only / `103` shared across `0D5P`/`0MM745`/`0NVC` + `4` Class-II rows cleanly unattached), Shraibman 2016 DAC (`27412690`: `5,828` DAC-only / `3,240` untreated-only / `27,189` shared across `U-87MG`/`T98G`/`LNT-229` + `6,164` SysteMHC Atlas rows kept separate), Norcross 2012 abacavir (`22617051`: `16` abacavir-only / `13` disjunctive kept ambiguous), Ostrov 2012 abacavir (`22645359`: `253` abacavir-only preserving assay `1958183` / `395` untreated-only / `286` shared), Vomund 2013 IFN-γ (`22872234`: `225` IFN-γ / `218` untreated / `652` multi-arm across NIT-1 + primary NOD spleen/thymus with distinct tissue scopes), Lorente 2019 ERAP2 KO (`31530632`: `1,051` WT-group / `689` KO-group / `8,579` shared preserving all 5 `#452` clone records and unknown clone identity, plus `32265295` positive control), and Valenzano 2025 (`40505327`: `cross_presentation` replacing erroneous `condition_infection: "Babesia bovis"`, `4,841` control / `3,456` exposed / `8,957` shared without fact multiplication).
- [x] **`v2.157.0` (`#1603` Wang 2024 shared *Pteropus alecto* B2M + `#1264` Chikata/Murakoshi 2025 Fig. 4a KIR2DL3 & SPR analyte concentration reconciliation)**:
  - `#1603`: Updated `parse_wang_2024_bat_mhci_rpld()` and `hitlist/data/processing_assays.yaml` to record `b2m_species="Pteropus alecto"` (`XP_006920478.1`, PDB `8HSM` chain B) across all three arms (`ptal_n0101_wt`, `mylu_b67_01_wt`, `mylu_b67_01_dmqqpw` — fixing `9,646` WT + `4,702` deletion-arm rows) while preserving distinct `Myotis lucifugus` heavy-chain species (`mhc_species`/`mhc_groove_species`/`mhc_stalk_species`/`organism_name`), allele, and WT vs ΔMQQPW labels (unblocking `pirl-unc/mhcseqs#279`).
  - `#1264`: Upgraded `processing_assays` to `SCHEMA_VERSION = 5` adding `assay_record_id_aliases`, `effector_receptor_name`, `effector_receptor_reported_raw`, `analyte_concentration_um`, `analyte_concentration_raw`, and `analyte_concentration_unit_raw`; reconciled `parse_murakoshi_2025_kir2dl2_hlac12()` (`Fig4` 60 SPR rows) against `PMC12592487` Fig. 4a & legend (`D3`/`D16` `KIR3DL3` -> `KIR2DL3` on all 20 affected rows, `B3`/`B16` `mM` -> verified `0.21–108 uM` stored in `analyte_concentration_um` with `inhibitor_concentration_um=NaN` on all 60 SPR rows), keeping verbatim workbook spellings/units in raw fields & `source_conflict_note`, receptor-independent Excel coordinates in `source_locator`/`assay_record_id`, legacy v11/v12 hashes in `assay_record_id_aliases`, and all 72 `Table S3` flow rows strictly separate.
- [x] **`v2.158.0` (`#678` `ci-corpus-v13` + `training_corpus/v13`)**: Rebuilt all corpus tables on released `hitlist==2.157.0`: `processing_assays.parquet` (`SCHEMA_VERSION = 5`, `1,370,026` rows across 26 datasets, `855,800` unique peptides, SHA-256 `3cbc3f3f3fff8561...`, including `#1245`, `#1210`, `#1603` Wang 2024 shared *Pteropus alecto* B2M, and `#1264` Chikata Fig. 4a KIR2DL3 & `analyte_concentration_um`), immutable MHC bundle `2026-12-17T21-04-53Z` (`6,827,588` MS rows with native observation-level `arm_id`/`supported_condition_ids`/`arm_condition_linkage` `#1570` + `#1198` Slice A exposures -> `4,035,434` `direct_sample_condition` + `419,301` `single_arm_study` + `987,091` `homogeneous_multi_arm` + `238,008` `shared_multi_arm` + `1,042,469` `multi_arm_ambiguous` + `105,282` `unregistered_pmid` + `3` `statement_excluded`, `962,109` binding rows, `5,098` samples with ion-mobility/expression/null-PMID/order-invariant fixes `#1189`/`#1262`/`#1232`/`#1239`/`#1272`, `982` bundle / `1,012` 5-modality alleles, `8,293,513` peptide mappings across `390` proteomes; `15/15` `presto-readiness` invariants passed), and `quantitative_ms.parquet` (`SCHEMA_VERSION = 5`, `8,301,109` rows / `37` datasets, `4,062,624` FK-verified `ms_sample_id` links across `243` samples, SHA-256 `aa8e468c28177f60...`, including `#1241`/`#1272`/`#1183` §2); exported & SHA-256-verified `/Users/iskander/.hitlist/training_corpus/v13` (`14` files including `quantitative_ms_runs.parquet` `1,839` runs, `cross_partition_reuse=0`); published immutable GitHub Release `ci-corpus-v13` (`18` SHA-256-verified assets, `observations_meta.json` SHA-256 `773252f7cb3e5b114e6f5a78126a227d6ed53060c0755e7e527c38ebe8ded9d1`) and switched CI & release-build workflows to `ci-corpus-v13`.

## Wave 10: Shotgun MS Wave 2, Metadata/Expression Enrichment & `ci-corpus-v11` (`#1155`, `#56`, `#678`, `v2.133.0`+)

- [x] **`v2.133.0` (`#1155` Wave 2A — 4 PRIDE HTTP Shotgun MS Intensity Atlases)**: Promoted all 4 audited PRIDE HTTP datasets to `ingestible` with full SHA-256-pinned URLs and live-verified `+1,409,212` quantitative MS rows across `psoriatic_arthritis_2026_pasef` (`PXD062985`, `272,994` rows / `58,058` peptides, FragPipe/IonQuant Intensity + MaxLFQ with exact MS/MS vs MBR), `pxd051490_slp_dia_dda` (`PXD051490`, `248,578` rows / `50,980` peptides, Kessler 2025 paired DIA+DDA PEAKS areas + SDRF 4-digit HLA-I), `chong_2018_ht_immunopeptidomics` (`PXD006939`, `688,939` log2-intensity rows / `122,094` peptides across HLA-I, HLA-II, 5-point CD165 sensitivity titration, and UWB1.289 ±IFNγ HLA-I + `48,016` matched bulk proteome LFQ), and `de_beijer_2022_hbv_hepatocytes` (`PXD023143`, `198,701` PEAKS areas / `79,793` peptides including 10 HBV ligands).
- [x] **`v2.134.0` (`#1155` Wave 2B — Mono-Allelic MassIVE Spectrum Mill MS1 Area Atlases)**: Added `assets_manifest_ref` + persistent `FTP_TLS` downloader in `hitlist/quantitative_ms.py` and SHA-256-pinned all 216 MassIVE `.ssv` files in `hitlist/data/evidence_revisions/{sarkizova_2020_msv000084172,strazar_2023_msv000089225}_assets.json`; live-verified `+1,205,424` run-level mono-allelic MS1 chromatographic peak-area rows (`100.0%` per-file SHA-256/URL provenance; `+1,156,905` rows linked 1-to-1 across `121` canonical `samples.parquet` `sample_id`s): `sarkizova_2020_monoallelic_hla1` (`MSV000084172`, `494,110` rows / `116,513` peptides across `79` HLA-A/B/C/G lines + `5` blank controls, `493,037/493,037` admitted linked 1:1) and `strazar_2023_monoallelic_hla2` (`MSV000089225`, `711,314` rows / `224,432` peptides across `42` HLA-DP/DQ/DR heterodimers + autophagy contrasts + `4` alpha-KO/no-alpha controls, `663,868` linked 1:1).
- [x] **`v2.135.0` (`#56` HPA Tissue + Packaged HEK293 + Expression Anchor Enrichment)**: Packaged `hitlist/data/line_expression/hek293_hpa_gene_tpm.csv.gz` (`20,162` genes, `215.9 KB`, CC BY-SA 3.0 HPA v24) so `HEK293` resolves at Tier 1 and `Expi293F` (`Stražar 2023`) / `HEK293T-ACE2-TMPRSS2` resolve at Tier 2 without DepMap (which omits non-tumor HEK293); registered `hpa_v24_tissue_rna` (`rna_tissue_hpa.tsv.zip`, `40` normal human tissues including `lymph node`, `thymus`, `bone marrow`, `tongue`, `gallbladder`) in `downloads.py` / `sources.yaml` / `builder.py` / `line_expression.py`; added missing GTEx v8 aliases (`spinal cord`, `peripheral nervous system`, `umbilical cord blood`), exact `cell_name` matching for short canonical names (`DB`), and Chong 2018 EBV-LCL anchors (`CM467`, `PD42`).
- [x] **`v2.136.0` (`#678` `ci-corpus-v11` + `training_corpus/v11` + `build_quantitative_ms(fetch=False)` fix)**: Rebuilt local `quantitative_ms.parquet` v4 (`7,983,665` rows across 33 datasets, `3,081,648` / `38.60%` linked to `samples.parquet`), `processing_assays.parquet` v4 (`1,370,026` rows across 26 datasets), and immutable MHC bundle `2026-12-15T04-04-39Z` on `hitlist==2.135.0` (`line_expression.parquet` `6,157,980` rows / `214` lines -> `97.62%` MS row expression coverage; `15/15` `presto-readiness` invariants passed); exported & SHA-256-verified `/Users/iskander/.hitlist/training_corpus/v11` (`13` files, `cross_partition_reuse=0`); published immutable GitHub Release `ci-corpus-v11` (`18` verified assets, `observations_meta.json` SHA-256 `bc54d38a1f8acc8e6faee7182ec309be15c47b27eae1b01fae6d8721690ada1a`); switched CI & release-build workflows to `ci-corpus-v11`; fixed `build_quantitative_ms(fetch=False)` resolution of `packaged_supplementary_dir` datasets and `_pkg_version("hitlist")` editable-install metadata drift in `hitlist/training_corpus.py`.

## Wave 9: Shotgun MS Intensity Schema & Curation (`#1154`–`#1155`, `v2.129.0`–`v2.130.0`)

- [x] **`v2.129.0` (`#1154` Shotgun MS intensity schema & `samples.parquet` linkage)**: Upgraded `quantitative_ms.parquet` to `SCHEMA_VERSION = 4` with 8 new shotgun MS columns (`ms_sample_id`, `quantification_level`, `is_imputed`, `is_match_between_runs`, `n_supporting_psms`, `identification_qvalue`, `retention_time_min`, `ion_mobility_inv_k0`), strict validators, v3 backward compatibility in `load_quantitative_ms(..., quantification_level=..., exclude_imputed=...)`, YAML study-level defaults across all 23 ingestible cohorts, deterministic 1-to-1 `resolve_quantitative_ms_sample_links()` (`1,843,045` rows / `26` canonical `samples.sample_id`s linked live with 100% referential integrity), and `verify_training_corpus()` FK verification.
- [x] **`v2.130.0` (`#1155` Wave 1 ingestion + Wave 2 PRIDE/MassIVE availability audit)**: Registered and live-verified all 4 Wave 1 shotgun cohorts (`+653,768` rows: `meurer_2021_dp_dm` `21,547` HLA-DP ±HLA-DM PSMs 100% linked to 10 `samples.parquet` arms, `nielsen_2018_bola_class1` `36,943` bovine BoLA-I PSMs 100% linked to 5 arms, `motz_2022_pig_sla_class1` `362` porcine SLA-I PSMs 100% linked to 2 arms, and `gomez_zepeda_2024_pasef` `594,916` Thunder-DDA-PASEF precursor MS1 peak areas with full `RT`, `1/K0`, `charge`, and S6 `mokapot_q_value`); added 8 primary-source-verified Wave 2 PRIDE/MassIVE baseline atlas audit entries in `hitlist/data/quantitative_ms.yaml` (`PXD062985`, `PXD051490`, `PXD006939`, `PXD023143`, `MSV000084172`, `MSV000089225`, `PXD019643`/`PXD020186`, `PXD025716`).
- [x] **`v2.131.0` (`#980` Wave 8 — Non-Model Vertebrate Purified MHC-I RPLD-MS)**: Registered and live-verified two CC-BY 4.0 PRIDE-backed purified MHC-I RPLD-MS studies in `processing_assays.parquet` (`+37,063` rows / `+35,714` peptides, strictly isolated as `processing_pathway="purified_mhc_binding"`, `mhc_construct="soluble_recombinant"`): `wang_2024_bat_mhci_rpld` (`PMID 38755285`, `PXD046952`/`PXD047090`/`PXD047017`, `22,875` rows across *Pteropus alecto* `Ptal-N*01:01` + *Myotis lucifugus* `MyotisLucifugus-B*67:01` WT & causal `ΔMQQPW` deletion mutant) and `wei_2021_swine_sla1_rpld` (`PMID 33717070`, `PXD019523`, `14,188` rows across `SLA-1*04:01`, `SLA-1*04:01 R156A mutant`, `SLA-1*13:01`, `SLA-1*13:01 F99Y mutant`). Re-verified `#677` Miyamae 2026 on `2026-12-14` (`version=1`, `license=cc_no`, `published=NA`).
- [x] **`v2.132.0` (`#680` Final Lineage Holdout Audit — Wave 7)**: Curated `+62` primary-source `experimental_origin` entities and `+62` profiled contexts across 33 uncovered single-origin MS cohorts (`+103,429` observations, total `869` entities / `837` contexts across `173` cohorts; multi-cohort reanalyses `32561536` Erhard 2020 & `35494241` Solleder 2022 intentionally excluded; zero fabricated donor/specimen/acquisition IDs), lifting **Human MS lineage coverage `97.36% -> 98.68%`** (`5,861,107 / 5,939,274`) and **All-species MS lineage coverage `96.75% -> 98.38%`** (`6,233,070 / 6,335,712`) with `0` partial cohorts and `0` cross-partition holdout reuse.

## Wave 8: Training Corpus Harmonization (`v2.126.0`), `#1147` Catalog Audit Fix (`v2.127.0`) & `ci-corpus-v10` (`#678`, `v2.128.0`)

- [x] **`v2.126.0` (Training corpus schema v2 harmonization)**: Unified `UNIFIED_FACT_COLUMNS` (`study_id`, `pmid`, `peptide`, `mhc_class`, `mhc_species`, `mhc_allele_set`, stage columns, `split_partition`) across all 5 fact tables and `UNIFIED_QUANTITATIVE_COLUMNS` (`measurement_value`, `measurement_unit`, `measurement_kind`, `measurement_raw`, `measurement_inequality`, `value_status`, `lod_basis`) across all 4 quantitative fact tables; harmonized dimension join keys (`peptide_mappings.proteome_id`, `bulk_proteomics.gene_name`) with full verification in `verify_training_corpus()`.
- [x] **`v2.127.0` (`#1147`)**: Made unavailable/corrupt `mhcseqs` catalog verification explicit (`CatalogUnavailableError`, `mhcseqs_catalog_status()`, `catalog_unavailable` finding + `mhcseqs_catalog_available` invariant in `hitlist/bundle_tables.py` & `hitlist/qc.py`); fixed primary-source-verified PMID `12750860` (`HLA-C*04:02` -> `HLA-C*04:01`, deleted by IPD-IMGT/HLA 1999-06-08 as identical to `C*04:01:01:01`); separated deterministic missing/corrupt/controlled unit tests from the `@pytest.mark.integration` full-catalog YAML audit; installed & verified the pinned `mhcseqs` catalog in `tests.yml` (`integration`) and `release-build.yml`.
- [x] **`v2.128.0` (`#678` `ci-corpus-v10`)**: Re-exported harmonized schema v2 `/Users/iskander/.hitlist/training_corpus/v10` (`13` files, `cross_partition_reuse=0`, `ms_presentation.parquet` flanks 93.6% mapped after proteome join fix), verified `15/15` `presto_readiness_v10.json` checks on `v2.127.0` with real `mhcseqs` catalog, published GitHub Release `ci-corpus-v10` (`18` verified assets including rebuilt `processing_assays.parquet` `1,332,963` rows / 24 datasets SHA-256 `120924efb9d25ad9...` and `observations_meta.json` SHA-256 `8464423f4690a10a9014b84a01f6b4f1f50596a1d784559a7dc6803a829e1476`), and switched CI + release-build workflows to `ci-corpus-v10`. Filed shotgun MS intensity schema & curation follow-ups (`#1154`, `#1155`).

- [x] Scope cached lookups to the data directory (#1145) and test Parquet values and dtypes after a round trip (#1146).

## Wave 7: Export/Sample-Identity Cleanup (`#1140`, `#1141`), Half-Life Unit QC (`#1142`) & MEROPS/ProteomeTools/Soh2024 (`#1143`) (`v2.123.0`–`v2.125.0`)

- [x] **`v2.123.0` (`#1140`, `#1141`)**: Removed unused `_tiebreak_score` in `hitlist/export.py`, renamed `_candidate_obs_overlap` -> `_candidate_sample_view(sample_label, sample_perturbation)` (dropping 4 unused placeholder params), replaced the two stale sample-count comment blocks in `hitlist/pmhc_query.py` with concise references to `hitlist.sample_identity`, reused `SAMPLE_IDENTITY_COLUMNS` in `pmhc_query.py`'s column projection, and added projected-column parity test in `tests/test_sample_identity.py`.
- [x] **`v2.124.0` (`#1142`)**: Added declarative `hitlist/data/binding_unit_reviews.yaml` (`binding_unit_reviews_v1`) + `review_binding_units()` / `UNIT_REVIEW_COLUMNS` / `canonical_binding_study_id()` in `hitlist/binding_assay_context.py`, wired into `qualify_binding_measurements()`, `prepare_affinity_training_data()`, `prepare_stability_training_data(..., exclude_unit_suspect=False)`, and `training_corpus.py`; live-verified on `843,706`-row `binding.parquet` (`0` empty `study_id` across `2,704` studies / `161/161` distinct null-PMID references; `2,893` total / `2,873` positive half-life rows from `iedb_ref:1014192` & `iedb_ref:1014194` flagged `unit_suspect_hours_as_minutes` verbatim without silent dropping or rescaling).
- [x] **`v2.125.0` (`#1143`)**: Backfilled `substrate_sequence` and exact-coordinate-verified 15-aa `n_flank_15`/`c_flank_15` via cached UniProtKB REST lookup on `merops_2022_endolysosomal_proteases` (`15,414 / 15,908` rows verified = `98.0%` of UniProt-annotated sites, `14,872` full 15-aa N-flanks / `15,137` full 15-aa C-flanks); added FTPS (`FTP_TLS`) and HTTP-Range `remote_zip_members` support to `fetch_processing_assay_sources()`; registered & pure-Python ingested `soh2024_digestion` (`PMID 38326304`, `MSV000092631`, `280,664` kinetic time-point rows / `20,053` unique peptides across 15 substrates / 17 contexts with `244,756/244,756` exact native `I`/`L` restoration + 15-aa flanks, zero R required) and `proteometools_ms1` (`PMID 34099720`, `PXD021013`, 40 C-terminal-balanced HLA-I/II synthetic pools = `77,787` rows / `70,837` unique peptides with `18,457` admitted unmodified `PEP < 0.01` + `4,977` honest `planned_unobserved_synthesis_or_ms`) into `hitlist/data/processing_assays.yaml` and `hitlist/processing_assays.py` (`100.0%` URL + SHA-256 provenance).

## Wave 6: OncoRef Migration (`#1131`), Engineered Yeast-Display MHC (`#1126`) & `ci-corpus-v9` (`#678`) (`v2.120.0`–`v2.122.0`)

- [x] **`v2.119.1` (`#1133`, merged `#1136`)**: Guarded empty `changed` mask on `mhc_allele_set_size` assignment in `hitlist/observations.py:_load_peptide_index` under pandas 3 Arrow string dtype.
- [x] **`v2.120.0` (`#1131` `oncoref.antigens` migration)**: Added explicit `cta_policy="antigens"` selector (`_load_antigens_policy()` in `hitlist/cta_expression.py` + `--cta-policy antigens` in `hitlist/cli_evidence.py`) backed by `oncoref.antigens.table("all", species="human")` and `oncoref.antigens.summary(species="human")` with zero `DeprecationWarning` while preserving `#852` pinned historical policy contracts; migrated `hitlist/genes.py` (`load_gene_set("CTA")`) and `hitlist/data/gene_sets.yaml` to prefer `oncoref.antigens.gene_ids("CTA", species="human")` with compatibility fallback to legacy `oncoref.cta` on `oncoref<1.66`.
- [x] **`v2.121.0` (`#1126` Engineered Single-Chain MHC-II/I & Decoupled Peptide Display)**: Upgraded `processing_assays.parquet` to `SCHEMA_VERSION = 4` with explicit construct architecture metadata (`mhc_construct_architecture`, `grooves_on_same_chain`, `peptide_covalently_tethered`, `display_enrichment_score`, `enrichment_round`, plus `yeast_display_decoupled_peptide`, `yeast_display_mhc_binding`, `mhc_binding_ic50` and single-chain topology invariants); ingested & live-verified **842,946 rows / 650,484 unique peptides** across 4 SHA-256-pinned Birnbaum Lab datasets: `rappazzo_2020_scmhc2_yeast` (`PMID 32887877`, `456,807` rows / `426,075` peptides across HLA-DRB1*04:01 ±HLA-DM 9-mer, 13-mer, *04:02 + 119 soluble IC50s), `huisman_2022_pathogen_scmhc2` (`PMID 35781135`, `102,276` rows / `46,523` peptides across SARS-CoV-2/SARS-CoV/Dengue 1–4/Zika × HLA-DRB1*04:01/*04:02/*04:04 with explicit binders & non-binders), `huisman_2023_peptide_display_mhc2` (`PMID 36649909`, `215,702` rows / `172,199` peptides across 6 decoupled HLA-DR/DP/DQ arms normalized to R0), and `holec_2025_sct_class1_yeast` (`PMID 41264236`, `68,161` rows / `5,690` peptides across 12 HLA-A/B/C Class I SCT alleles), plus 4 primary-source audit records (`birnbaum_2014_scmhc2_tcr`, `starwalt_2003_scmhc2_yeast`, `wen_2008_2011_scmhc2_yeast`, `chimeric_groove_and_pocket_mutants_survey`).
- [x] **`v2.122.0` (`#678` `ci-corpus-v9` + `training_corpus/v9` + AWS S3 `pmc-oa-opendata` mirrors)**: Switched the 3 EuropePMC ZIP assets (`morales_2025_hlag_hcmv`, `cagi_2026_cyhv2_mhcii`, `huisman_2023_peptide_display_mhc2`) to direct AWS S3 `pmc-oa-opendata` `.xlsx` mirrors, fixed 7 Wave C `size_bytes` entries (`halabi_2021_chicken_blb2` & `harrison_2026_chicken_bf2_2101`), added transient 5xx retry in `_download_verified_asset()`, rebuilt unified `processing_assays.parquet` (`SCHEMA_VERSION = 4`, 22 datasets, **`974,512` rows**, **`730,452` unique peptides**, SHA-256 `a8658a0b41cee5d5...`), rebuilt immutable MHC bundle `2026-12-12T15-29-55Z` (`6,347,813` MS rows, `389` proteomes, `14/14` `presto-readiness` passing, `samples.parquet` with Wave A chimeric stalk/B2M/effector-receptor columns), exported & SHA-256-verified `/Users/iskander/.hitlist/training_corpus/v9` (`27,996,691` total rows across 10 normalized Parquet tables, `cross_partition_reuse=0`), published `ci-corpus-v9` (`observations_meta.json` SHA-256 `8464423f4690a10a9014b84a01f6b4f1f50596a1d784559a7dc6803a829e1476`), and switched CI + release-build workflows to `ci-corpus-v9`.

## Wave 2–5: Curation Completion, `ci-corpus-v8`, LoD/LLOQ, CI Speedup & `#1128` (`v2.106.0`–`v2.119.0`)

- [x] **`v2.116.0` (CI & Release-Build Speedup + `#1131` OncoRef 1.66.2 compat)**: Added `TEST_SH_NO_COV=1` to `test.sh` and enabled it in `.github/workflows/release-build.yml` (skipping redundant `--cov` tracing during release builds while `Tests/coverage` still measures coverage on every PR & push to `main`), moved `Tests` coverage collection from Python 3.11 (`sys.settrace`) to Python 3.13 with `COVERAGE_CORE=sysmon` (PEP 669 `sys.monitoring`), and scoped legacy `oncoref.cta`/`oncoref.cta_selection` deprecation warnings introduced in `oncoref==1.66.2` (filed tracking issue `#1131`).
- [x] **`v2.117.0` (`#1128` Wave A — Chimeric Stalk Schema & AAD/HHD Curation)**: Added declarative `hitlist/data/chimeric_mhc_constructs.yaml` (canonical AAD `PMID 8786307`, HHD `PMID 9182675`, HLA-A2.1/Kb `PMID 1706750`, HLA-A11/Kb `PMID 9366399`, HLA-B7/Kb `PMID 12586826`, HLA-B7/Db monochain `PMID 12788307`, HLA-B27/hu-B2M tg rat `PMID 2254326`, T11D3/T23D3 `PMID 24958902`), added `EFFECTOR_RECEPTOR_FAMILY_VALUES` + 5 domain/receptor fields (`mhc_groove_species`, `mhc_stalk_species`, `mhc_stalk_allele`, `b2m_species`, `effector_receptor_family`) to `hitlist/species_contexts.py` and annotated all 23 verified transgenic/transfectant/effector records in `hitlist/data/species_contexts.yaml`, wired `resolve_mhc_construct_domains()` and `classify_effector_receptor_family()` into `hitlist/tcell_immunogenicity.py`, and extended `hitlist/processing_assays.py` to `SCHEMA_VERSION = 3` with domain/receptor columns & validation.
- [x] **`v2.118.0` (`#1128` Wave B — Non-Classical MHC + NK/KIR/Unconventional Receptors)**: Extended `hitlist/processing_assays.py` with `innate_receptor_binding` / `innate_receptor_activation` pathways, `yeast_display_single_chain` / `cell_surface_pulsed` constructs, and `nkg2_cd94_binding` / `nkg2_cd94_activation` / `kir_binding` / `nk_degranulation_ifng` / `mhc_surface_stabilization` endpoints; ingested & SHA-256-verified 5 primary-source datasets (`52,118` rows / `38,354` unique peptides): `huisman_2023_hlae_nkg2x` (`PMID 37558657`, `51,471` rows / `38,317` peptides, HLA-E*01:03 × NKG2A/C-CD94), `lin_2023_hlae_sp_nkg2` (`PMID 37264229`, `264` rows, HLA-E*01:01/*01:03 signal peptides), `murakoshi_2025_kir2dl2_hlac12` (`PMID 41198628`, `132` rows, HLA-C*12:02 + KIR2DL2 SPR & NK CD107a/IFNγ), `sim_2021_kir2dl2_3_hlac` (`PMID 33846289`, `206` rows, HLA-C*07:02/*03:04 + KIR2DL2/3 mutagenesis), and `morales_2025_hlag_hcmv` (`PMID 40347012`, `45` rows, HLA-G*01:01 HCMV elution & RMA-S stabilization), plus 5 primary-source audit records (`dulberger_2017_hlaf_elution`, `garcia_beltran_2016_hlaf_kir3ds1`, `sim_2023_kir_hlac_specificity`, `hammer_2018_ul40_nkg2c`, `mr1_cd1d_nonpeptidic_ligands`).
- [x] **`v2.119.0` (`#1128` Wave C — Expanded Non-Mammalian Vertebrates)**: Registered 3 live-verified UniProt Reference Proteomes in `hitlist/downloads.py` (`Salmo salar` `UP001652741`, `Danio rerio` `UP000000437`, `Gadus morhua` `UP000694546`), filed upstream `pirl-unc/mhcgnomes#370` (cod `Gamo` U/Z/S/L/P, `Cagi-DDA`/`DFA`, chicken `Gaga-BL2*`), ingested & SHA-256-verified 3 non-mammalian vertebrate datasets (`22,527` rows / `12,774` unique peptides): `halabi_2021_chicken_blb2` (`PMID 33901176`, `PXD023954`, `18,433` rows / `8,680` peptides, `Gaga-BLB1*02:01;Gaga-BLB2*02:01`), `harrison_2026_chicken_bf2_2101` (`PMID 42970346`, `3,818` rows / `3,818` peptides, `Gaga-BF2*21:01`), and `cagi_2026_cyhv2_mhcii` (`PMID 41459947`, `PXD066128`, `276` rows / `276` peptides, `Carassius gibelio` `Cagi-DDA;Cagi-DFA` CyHV-2 viral peptides), plus 4 primary-source evolutionary/availability audit records (`dieseth_2008_salmon_sasa_uba`, `star_2011_cod_mhc_loss`, `dijkstra_2015_zebrafish_mhc_lineages`, `wu_2021_shark_mhc_class1`).

- [x] **`v2.114.0` (`#678` `ci-corpus-v8` + `training_corpus/v8`)**: Rebuilt `quantitative_ms.parquet` (`4,715,261` rows across 23 datasets, including `338,508` unimputed `PXD060572` DIA-NN A-375 matched bulk proteome rows) and immutable MHC bundle `2026-12-11T14-44-38Z` on `hitlist==2.113.0` (`6,347,813` retained MS rows with `peptides_invariant=True`, `4,111,160` with explicit `condition_id` `+1,106,946` from `v2.112.0`, `14/14` `presto-readiness` passing, `97.36%` human / `96.75%` all-species lineage coverage, `0` cross-partition holdout reuse), exported & SHA-256-verified `/Users/iskander/.hitlist/training_corpus/v8` (13 files, `cross_partition_reuse=0`), published `ci-corpus-v8` (`observations_meta.json` SHA-256 `f6380d97c437a82aca801dfb5110920eae9e12801438b2b127d4b1e7d62d58e8`, 21 assets), and switched CI + release-build workflows to `v8`.
- [x] **`v2.115.0` (`#1120` explicit LoD / LLOQ & `lod_basis`)**: Added shared `LOD_BASIS_VALUES` (`reported_lloq`, `reported_lod`, `empirical_run_min`, `unreported_not_detected`, `not_applicable`) and `validate_lod_bounds_frame()` in `hitlist/processing_assays.py`, declarative unit-matched YAML `lod_bounds` + `lod_notes` across `hitlist/data/quantitative_ms.yaml` and `hitlist/data/processing_assays.yaml` (Pollock 2021 TOMAHAQ MS3 `S/N >= 15.0` per channel, Stopfer 2020 hipMHC `KQVSDLISV` `0.1/0.3 fmol` & `KLDVGNAEV` `5.0 fmol`), vectorized per-run `empirical_run_min` floor resolution on continuous intensity/area/TMT/fmol/copies_per_cell runs (`quantitative_ms.parquet` v3: `11,362` `reported_lloq`, `4,601,110` `empirical_run_min`, `19,395` `unreported_not_detected`, `83,394` `not_applicable`; `processing_assays.parquet` v2: `lod_value`, `lloq_value`, `upper_bound_value`, `lod_basis` with `8,070` `empirical_run_min` on `zittlau_2025_intact_degradomics`), and updated `training_corpus.derive_lod_basis()` to preserve authoritative bounds.

- [x] **`v2.106.0` (`#14`, `#36`)**: Curated all 46 remaining uncurated `Mus musculus` MS PMIDs (`4,003` rows -> `0` uncurated non-human MS PMIDs across all 12 non-human species).
- [x] **`v2.107.0` (`#33`)**: Curated top 46 remaining uncurated `Homo sapiens` MS PMIDs (`>= 35` rows, `2,765` rows).
- [x] **`v2.108.0` (`#1096`)**: Ingested `welsh_2020_h2o_ko` (PMID `32069316`, PLOS Biology S1–S3) into `quantitative_ms.parquet` (`314` rows / `155` peptides); closed `#1093`, `#1095`, `#1096`, `#1097`.
- [x] **`v2.109.0`**: Resolved 15 high-yield `curation_gap` cohorts via `elution_condition_ids` (`+103,452` stuck rows unlocked, `1,618` silent misattributions/over-attributions fixed, `curation_gap` 45 -> 30).
- [x] **`v2.110.0` (`#678` `ci-corpus-v7`)**: Rebuilt immutable corpus `2026-12-10T19-29-54Z` on `hitlist==2.109.0` (`6,347,813` retained MS rows, `3,004,214` with explicit `condition_id` `+107,239`, `14/14` `presto-readiness` passing, `0` cross-partition holdout reuse, `quantitative_ms.parquet` `4,376,753` rows across 23 datasets), published `ci-corpus-v7` (`observations_meta.json` SHA-256 `bfe1a3c301fd9555027582bcd6c2b4ade9fa13d1db9d0cf94ea53a2091da3fe2`), and switched CI + release-build workflows to `v7`.
- [x] **`v2.111.0` (`hitlist export training-corpus`)**: Shipped model-agnostic, SHA-256-verified multi-modality Parquet training corpus exporter (`hitlist/training_corpus.py`, `hitlist export training-corpus --output-dir ... --verify`) uniting `ms_presentation`, `binding_affinity`, `pmhc_stability`, `processing_assays`, `quantitative_ms`, `samples`, reference-only `alleles` (deferring sequences to `mhcseqs`), `peptide_mappings`, `line_expression`, and `bulk_proteomics` with unified `PROCESSING_STAGE_VALUES` stage-isolation columns across all 5 fact tables, explicit `lod_basis`, `line_key`/`expression_match_tier` on `quantitative_ms` (fixing `A-375`/`HeLa*.ABC-KO` anchors), and joint zero-leakage cross-modality lineage-grouped splits; live-exported & verified `26.7M` rows on `ci-corpus-v7`.
- [x] **`v2.112.0` (Wave 2 `curation_gap` sweep)**: Generalized `elution_token_condition_ids` (`separator` + multi-arm `list[str]` targets), added declarative `disease_condition_ids`, and wired exact multi-allele donor genotype narrowing (`reported_mhc_genotype_matches`); settled 22 `curation_gap` cohorts (`curation_gap` 30 -> 8) and unlocked **`+1,111,448`** condition-resolved MS rows across the 6.35M-row corpus (`3.00M -> 4.11M`, 0 regressions, including `+203K` Marcu 2021 HLA Ligand Atlas donors, `+305K` Nelde 2022, `+159K` de Beijer 2022, `+136K` Comduhr 2026, `+64K` Nicholas 2022, `+52K` Sarkizova 2020 mono-allelic 721.221, `+47K` Chong 2020, `+33K` Gfeller 2018, `+25K` Shraibman 2019, `+20K` Leddy 2025, `+10K` Weingarten-Gabbay 2021).
- [x] **`v2.113.0` (`#13` / `#7` closure audit + Stage 3 ERAP1/2 `#1094`)**: Verified `0` uncurated non-human MS PMIDs across all 12 non-human species (`#13`/`#7`); corrected `a375_2025_erap1_ko_inh` (`PMID 40189142`) primary-source instrument (`Q Exactive HF-X`) & PRIDE accession mapping (`PXD054491`/`PXD054494` immunopeptidome Parts I/II; `PXD060572` A-375 proteome; `PXD060575` THP-1 proteome), and ingested the raw unimputed `PXD060572` DIA-NN A-375 whole-cell proteome (`9,403` protein groups × `36` runs = `338,508` rows: `190,541` observed + `147,967` honest missing) into `quantitative_ms.parquet` (`matched_bulk_proteomics` / `bulk_proteome`) to complete `#1094`.

## Data Curation, Species Expansion, Quantitative/SDRF Provenance & Frozen Training Release (`v2.100.0`–`v2.105.0`)

- [x] **PR 1 (`v2.100.0` — `#46` Chimeric experimental systems)**: Review all 29 live MS `review_queue_pmids` (12,712 rows) plus 6 additional live unreviewed chimeric MS PMIDs (35 PMIDs / 39 primary-source contexts total) in `hitlist/data/species_contexts.yaml` (bringing live `chimeric_curation_audit()` to 0 `unreviewed`, 0 `queued`, 0 `warn` across the 6.35M-row corpus) and verify 4-axis chimeric metadata (`presenting_species`, `in_vivo_host_species`, `introduced_mhc_species`, `effector_species`).
- [x] **PR 2 (`v2.101.0` — `#980` Non-model vertebrate expansion & haplotype/proteome completeness)**: Registered live-verified `Carassius auratus` (`UP000515129`, `OX=7957`) in `SPECIES_PROTEOMES`; upgraded `Gastaldello 2021` (`33460454`, 33,959 Tasmanian devil rows) to exact per-arm `Saha-I*` allele rosters (filing `pirl-unc/mhcgnomes#364`), `Motz 2022` (`36146698`, 362 pig SLA-I rows) to exact `PMC9502253` Table 3 `SLA-1/2/3` haplotypes, `Gleimer 2011` (`21209280`, 68 chimp rows) to `Patr-AL*01:01`, and C57BL/6 non-classical `H2-Q1*b`/`H2-Q2*b` (`27371725`/`20484733`/`18299400`, 809 rows).
- [x] **PR 3 (`v2.102.0` — `#1057` Sample-level HLA genotype deconvolution upgrade & QC concordance)**: Upgraded `hitlist/deconvolution.py` with locus-aware low-expression HLA-C thresholds (`DEFAULT_LOCUS_MIN_ALLELE_FRACTION`, `DEFAULT_LOCUS_MIN_DELTA_LL`), multi-scale probe weights, and 1-swap same-locus EM refinement (live 100-sample diploid benchmark: HLA-C F1 `44.5% -> 57.6%`, overall 4-digit F1 `65.5% -> 69.4%`, 2-digit F1 `73.7% -> 77.8%`, precision & recall improved on all 3 loci); added non-circular `audit_sample_genotype_concordance()` and `disambiguate_serotype_sample()` with strict `training_eligible=False` / `is_predicted_restriction=True` isolation.
- [x] **PR 4 (`v2.103.0` — `#705`, `#817`, `#726`, `#677` Quantitative / SDRF / Canine provenance completion)**: Pinned & reconciled the updated `2026-11-10` `PXD019643_community_annotated.sdrf.tsv` (`1,295,138` bytes, `v1.1.0` immunopeptidomics template, `1,466 RAW + 2 PEAK = 1,468/1,468` exact matches) in `hitlist/atlas.py` & `atlas_community_crosswalk.yaml`; fixed `#817` (`nanaware2024:human_native` pool override -> `biofluid_native`/`bulk_proteome`/`ms_detection` + canonical `H2-IAb` on mouse DC) and `#726` (semicolon-delimited HAP1 alleles, empty `mhc_allele_set` + `mhc_construct: none` on `hap1_b2m_ko` background and bulk proteomics); updated `canine_dla_atlas_qualification.json` with `2026-12-09` `#677` Miyamae 2026 re-check receipt.
- [x] **PR 5 (`v2.104.0` — `#680` Specimen Lineage Wave 6)**: Curated 92 primary-source `experimental_origin` entities and 92 profiled contexts across 34 uncovered non-human + human MS cohorts (+421,462 rows, excluding Erhard 2020 multi-cohort reanalysis `32561536`), lifting Human MS lineage `95.59% -> 97.36%` (`5,782,277/5,939,274`) and All-Species MS lineage `90.10% -> 96.75%` (`6,129,641/6,335,712`) with 0 partial cohorts and 0 fabricated IDs.
- [x] **PR 6 (`v2.105.0` — `#678` Frozen Audited Training-Data Release for MHCflurry 3.x & Presto)**: Rebuilt immutable corpus generation `2026-12-09T19-35-51Z` on released `v2.104.0` + `mhcseqs==2.49.1` + `mhcgnomes==3.103.6` (`6,347,813` MS rows, `5,679,433` complete `+21,649`, `388` proteomes with `Carassius auratus`, `14/14` `presto-readiness` invariants passing, `97.36%` human / `96.75%` all-species lineage coverage, `0` unreviewed chimeric, `0` cross-partition `experimental_origin`/`specimen`/`donor` overlap), published `ci-corpus-v6` (`observations_meta.json` SHA-256 `5b6e975a34bb42cdcfce2897cd6eb7a1fd7a9f88e176e31ca1988769b1188ce1`) with unified `processing_assays.parquet` (10 datasets) & `quantitative_ms.parquet` (22 datasets) and full audit receipts, and switched CI + release-build workflows to `ci-corpus-v6`.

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

## Data integrity series, 26 December 2026

Keep public entry points stable. Use synthetic fixtures from the audit to exercise the
public export, cache, verification and reader paths, including rejection paths.

- [x] #1751 #1752 #1754 #1755. Scope comparisons to compatible records in one split,
  require unambiguous controls, retain controls across row groups and validate exported
  partition links. Respect supplied bulk splits and parse boolean tokens explicitly.
  Verify order, missing values, invalid inputs and row-group invariance.
- [x] #1753 #1763. Use a single key policy for source sequences and observations.
  Never backfill identity-dependent fields from a different gene or transcript.
  Verify deduplication in both input orders and resolve every generated key.
- [x] #1743 #1748. Publish cache data and metadata as a consistent snapshot, recover
  safely from interrupted refresh, and align CSV record numbers across workers.
  Test failures, warm reads, empty and multiline records, serial, ZIP and sharded inputs.
- [x] #1742 #1744 #1745 #1746. Protect existing directories and reader snapshots.
  Reconcile the manifest including provenance and enforce observation ownership and
  nonblank dimension references. Exercise overwrite, stale reads and broken links.
- [x] Run formatting, lint, type checking and focused tests on each branch.

- [x] #1751 follow-up. Consolidate contrast serialization. Verify the dataset, study,
  peptide, partition and value for both endpoints. Reject self-links and exercise
  mismatched observations with recomputed hashes on both supported pandas tracks.

### Review

The order, row group, cache interruption, source provenance and stale-reader fixtures
now exercise the public APIs. Focused suite results were 19, 25, 50 and 16 passes
respectively, including overlapping regression coverage. The endpoint follow-up had
34 passes on each of pandas 3.0.0 and 3.1.2. Writer tests include a file
added during hashing and an existing lock path. The publishing gate also runs both
test phases and verifies the public distributions.

## #1886 · Filter line expression at the Parquet reader

Codex owns the Hitlist side of openvax/topiary#1051. Keep the public filter
semantics and apply predicates and projections before materialization. Scan
only provenance columns in batches for the registry and stale-index warnings.
Verify current, legacy, stale and missing indexes with synthetic rows, then
check a projected lookup against the installed index. The initial review found
both the full cached carry frame and a separate whole-index resolver read.

## #1831 · Verify BigMHC and PRIME training archives

Codex owns download registration and overlap parsing. Check the published
archives against SHA-256 pins, read only documented training tables, and
test manifest failure handling and exact membership with distractor members.
The local archives contain im_train.csv and SuppTables/TableS4.xlsx. The
published workbook differs from the preprint numbering. Next verify the
real parsed sets and exercise the release writer.

## #1871 and #1885 · Verify disputed reference records

Codex owns the primary-source check. Require direct line-specific evidence
for genotype changes and a literal Table S2 match before correcting IEDB
assay 1898975. Test the affected entry and retain the malformed-row guard
where evidence is missing. The remaining catalog calls need independent
evidence before any further changes.

## 2026-12-31 · #1868 · Keep the full observations test shard below 200 MB of temporary writes

Codex owns the test-only change. A single serial or parallel run must stop duplicating
the installed corpus on disk, preserve every integration assertion and stay below
1 GB of test temporary writes, targeting less than 200 MB. Prerequisites are the
existing local corpus for an integration check and a single worker for its build.

- [x] Identify large writes, distinguish live and abandoned temporary files and
  confirm the scope of the integration shard and existing CI memory checks.
- [x] Keep one in-memory session frame and group its consumers under xdist. Retire
  the private fixture cache if no caller remains. Check serial and worker behavior.
- [x] Round-trip all rows in bounded batches and keep schema and row-count checks.
  Avoid unnecessary whole-frame slices. Test that the fixture and round trip write
  no corpus file and that aggregate test scratch use stays bounded.
- [x] Run formatting, lint, tests and storage checks in isolation. Measure the
  full-observations shard if memory permits and record any limits. Apply the test
  changes without overwriting edits in the active checkout.

- [x] Replan after the unit scan showed 130,973,436 bytes retained by 16
  SQLite fixture users. Share the immutable input on one worker, give the
  corruption test its own copy and remeasure all 16 cases independently.

- [x] Protect future fixture changes with a POSIX per-file limit below 1 GB.
  Keep tighter inherited limits and restore the runner's limits on teardown.
  Verify on tiny files and distinguish the limit from cumulative writes.

- [x] The download notice test used the production file size floor to write
  50 MB of filler. Use a one-byte test floor, retain the notice assertion and
  run the complete preflight module.

- [x] The resolver module rebuilt the same 2,527,104-byte index 28 times.
  Share an explicitly located read-only fixture, isolate per-test overrides and
  rerun the resolver cases on the active branch.

Follow-up to
[issue #1868](https://github.com/pirl-unc/hitlist/issues/1868).

### Review

Removed the 9,145,885,386-byte Arrow copy and the second on-disk Parquet
export. The full frame stays resident in one worker, so keep the wrapper's
memory preflight. The remaining path-based replay checks its compressed
extract against a 180 MB ceiling before writing. The macOS/Linux file size
limit is 950 MB per file. It preserves tighter limits and restores them
on teardown.

Formatting and lint passed. The 82 focused tests on the active checkout
passed, including the two-worker fixture probe, 16 registry cases, 22
download tests and 28 resolver cases. The isolated temporary directory
peaked at 17,093,075 bytes when sampled and was empty after exit. A
synthetic frame with 9,145,886 rows of repeated 1,000-byte values exercised
the fixture and Parquet batches with zero scratch files. Neither measurement
establishes cumulative disk writes for the complete suite.

The single-worker unit run started before the last fixture reductions and
retention change. Its sampled peak was 542,796,130 bytes. It had 5,839 passes
and one metadata mismatch after the shared checkout changed version. After
refreshing local package metadata, the failed case passed both directly
and via `./test.sh`. The integration wrapper found 3.06 GiB available
against a 24 GiB requirement. The full installed corpus still needs a
measurement on a host with sufficient memory using
`TEST_SH_MAX=1 ./test.sh --integration-only --integration-shard=full_observations`.

### 2027-01-01 · Verification on the current base

Ported the #1868 tests from the concurrent checkout into an isolated worktree.
The local integration wrapper admitted no worker with 3.27 GiB available and
24 GiB required. Check the hosted full-observations job for the on-disk cost.

- #1886 passed the installed stale-index check for HeLa, K562 and A375. Both
  projections matched direct reads (57,573 gene rows, 681,564 transcript rows).
- #1831 and [#1887](https://github.com/pirl-unc/hitlist/issues/1887) passed
  archive checks. BigMHC has 5,975 distinct training peptides. PRIME has
  63,494. The [PMC workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC9811684.1/mmc6.xlsx)
  and the archived Table S4 have identical bytes. All five sources loaded.
- #1885 verified against [Mohan et al.](https://doi.org/10.1084/jem.20111502),
  supplementary page S1, Table S2, Nested B:12–20 K20. The exact-match review
  restores one measurement and keeps the original source data intact.
- #1871 updated only SK-MEL-30 using [PMID 40154482](https://pmc.ncbi.nlm.nih.gov/articles/PMC12074880/).
  HCT-15 in [PMID 33537174](https://pmc.ncbi.nlm.nih.gov/articles/PMC7833734/)
  reuses TRON data. The 26 outstanding calls need independent confirmation.

Formatting, lint and 151 focused tests passed. The additional mixed projection
test passed with all three index states. Next verify the full suite and release.

[PR #1888](https://github.com/pirl-unc/hitlist/pull/1888) carries this work.
The [full-observations CI run](https://github.com/pirl-unc/hitlist/actions/runs/53157675364/job/164610877879)
at 750bcee passed 31 tests and skipped one because this corpus has no
splenocyte rows. Both the resolved-study replay and all-column Parquet
round trip passed. GNU time recorded 68,528 output blocks on Linux, about
35 MB of filesystem output across the test process. This is a process-wide
measurement, including coverage writes. The separate 950 MB file limit is
a safeguard against a single large file.

[The genotype audit](https://github.com/pirl-unc/hitlist/issues/1871#issuecomment-8284224901)
records additional conflicting arcasHLA and OptiType results for JIMT-1
and SK-N-SH, respectively. Keep their deposited calls pending evidence
resolving exons 5 and 6.

## #1892 and #1893 · Class II typing gaps and v24 measurement audit

Owner is Codex. Preserve reported evidence, separate incomplete DP and DQ
typing from usable molecules and make label selection explicit. Keep v24
immutable. Depend on the source bundle recorded in v24, the line-specific
typing records linked in #1892 and the existing release schema and readers.

- [x] Check v24 hashes, foreign keys and v23 sample assignments. Audit all
  tables and reconcile mono-allelic MS and quantitative binding records
  against source IDs. Track exceptions in [#1893](https://github.com/pirl-unc/hitlist/issues/1893).
- [x] Review all 22 beta-only records in [#1892](https://github.com/pirl-unc/hitlist/issues/1892).
  Expose the missing partner locus and evidence state without pairing by frequency.
- [x] Correct release measurement handling and test strict MS and pMHC
  selection, mixed restrictions, expression scales and invalid coordinates.
- [ ] Check focused regressions, format, lint, run the suite, verify a new
  build and compare sample assignments. Check downstream compatibility and
  record PR, CI and publication status.

The ten lines retain all 22 original unpaired calls. Independent tables cover
eight as unphased. No new heterodimers are asserted. The scratch build
uses the current bundle after checking it against the v24 manifest. An
explicit bundle path suppressed automatic discovery of optional sources,
so the incomplete 718-molecule trial was stopped. The full build resolves
905 molecules. Formatting, lint and 48 focused tests passed locally.

[PR #1894](https://github.com/pirl-unc/hitlist/pull/1894) links both issues.
The first full scratch build verified 44,714 common samples, zero split drift,
66,074 source-matched CCLE values and five unit review changes with zero
numeric rewrites. Independent SQL counts agreed with the strict readers.
Source reconciliation traced the remaining 22 direct restriction differences
to two groups of migrated MS non-detections. Reuse the same completeness
rule there. A row-group regression passed for both paths, including the
prediction-only control. Recheck these groups after the final rebuild and
record the full suite, CI and deployment results in the PR.
