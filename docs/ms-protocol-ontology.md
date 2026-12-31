# Mass Spectrometry Protocol Ontology

Hitlist represents mass spectrometry (MS) immunopeptidomics, bulk shotgun
proteomics, synthetic peptide libraries, and MS-detected antigen-processing
assays using a single, frozen, orthogonal protocol ontology defined in
[`hitlist/release/ms_ontology.py`](../hitlist/release/ms_ontology.py) and
re-exported from `hitlist.release` and `hitlist.release.schema`
(`SCHEMA_VERSION = 13`, [#1881](https://github.com/pirl-unc/hitlist/issues/1881)).

Every MS protocol column on `samples.parquet` is validated at release
verification time (`verify_release_dir()`). Downstream consumers (such as
Presto) can import the frozen `MS_*_VALUES` frozensets directly from
`hitlist.release` without maintaining ad-hoc string lists or substring
heuristics.

## Design principles

1. **One source of truth**: Every controlled vocabulary (`MS_*_VALUES`),
   acquisition-scheme-to-paradigm map (`MS_ACQUISITION_SCHEME_TO_PARADIGM`),
   normalizer (`normalize_ms_*`), curation-YAML validator, and Arrow verifier
   (`validate_samples_ms_protocol`) lives in `hitlist.release.ms_ontology`.
2. **Orthogonal physical axes**: Hardware, ion mobility, fragmentation,
   cysteine chemistry, chemical labeling, elution prep, search strategy,
   quantification ion source, DIA precursor isolation window width, spectral
   library provenance, and post-search MHC binding filters are stored in
   separate columns rather than overloaded onto one field.
3. **Honest uncertainty**: Unreported metadata stays `"unknown"` (or `NULL`
   for numeric `ms_dia_window_width_th`) rather than fabricating defaults.
   Inapplicable axes use `"not_applicable"` (for example, DIA window tier on
   DDA/targeted runs, or spectral library provenance on DDA database searches).
4. **Strict MS vs. non-MS scoping**: Non-MS samples never carry stray MS
   protocol strings, and primary MS samples never carry blank `""` protocol
   fields.

---

## Orthogonal MS axes on `samples.parquet`

### 1. Acquisition paradigm & scheme

| Column | Arrow type | Frozen enum (`hitlist.release`) | Canonical values |
| --- | --- | --- | --- |
| `ms_scope` | `string` | `MS_SCOPE_VALUES` | `mhc_elution`, `bulk_shotgun`, `synthetic_library` (or `""` outside MS fact tables) |
| `ms_acquisition_paradigm` | `string` | `MS_ACQUISITION_PARADIGM_VALUES` | `dda`, `dia`, `targeted`, `mixed`, `unknown` |
| `ms_acquisition_scheme` | `string` | `MS_ACQUISITION_SCHEME_VALUES` | **DDA**: `dda`, `dda_pasef`, `boxcar`; **DIA**: `dia`, `dia_pasef`, `narrow_window_dia`, `synchro_pasef`, `slice_pasef`, `gpf_dia`, `plexdia`; **Targeted**: `prm`, `mrm`, `surequant`, `tomahaq`; **Other**: `mixed`, `unknown` |

`ms_acquisition_paradigm` is a deterministic projection of
`ms_acquisition_scheme` via `acquisition_scheme_to_paradigm()` and
`MS_ACQUISITION_SCHEME_TO_PARADIGM`. Both `finalize_sample_ms_protocol()` and
`verify_release_dir()` enforce exact agreement between the two columns.

### 2. Mass analyzer, ion mobility & fragmentation

| Column | Arrow type | Frozen enum (`hitlist.release`) | Canonical values |
| --- | --- | --- | --- |
| `ms_analyzer_family` | `string` | `MS_ANALYZER_FAMILY_VALUES` | `orbitrap`, `orbitrap_astral`, `timstof`, `zenotof`, `tof`, `fticr`, `ion_trap`, `qqq`, `maldi`, `mixed`, `other`, `unknown` |
| `ms_ion_mobility` | `string` | `MS_ION_MOBILITY_VALUES` | `none`, `tims`, `faims`, `twims`, `dtims`, `unknown` |
| `ms_fragmentation_mode` | `string` | `MS_FRAGMENTATION_MODE_VALUES` | `hcd`, `cid`, `ethcd`, `etcid`, `excid`, `etd`, `uvpd`, `ead`, `ecd`, `mixed`, `unknown` |

### 3. Cysteine chemistry, labeling & sample preparation

| Column | Arrow type | Frozen enum (`hitlist.release`) | Canonical values |
| --- | --- | --- | --- |
| `ms_alkylation_state` | `string` | `MS_ALKYLATION_STATE_VALUES` | `alkylated`, `open_cysteinylation`, `unalkylated`, `mixed`, `unknown` |
| `ms_reduction_reagent` | `string` | `MS_REDUCTION_REAGENT_VALUES` | `tcep`, `dtt`, `none`, `unknown` |
| `ms_alkylation_timing` | `string` | `MS_ALKYLATION_TIMING_VALUES` | `post_elution`, `lysis_only`, `none`, `unknown` |
| `ms_labeling_chemistry` | `string` | `MS_LABELING_CHEMISTRY_VALUES` | `label_free`, `tmt`, `tmtpro`, `silac`, `itraq`, `mtraq`, `dimethyl`, `tmpp`, `sulfo_nhs_acetate`, `aqua`, `mixed`, `unknown` |
| `ms_prep_protocol` | `string` | `MS_PREP_PROTOCOL_VALUES` | `acid_elution_ip`, `acid_elution_ip_brp_fractionated`, `acid_elution_ip_scx_fractionated`, `sequential_ip`, `low_input_micro_ip`, `secreted_mhc_ip`, `mild_acid_elution`, `mapp`, `enzymatic_digest`, `synthetic_library`, `unknown` |

Note that `mapp` is reserved strictly for intracellular proteasome-capture
experiments (`proteasome_associated_peptides`, `mapp_capture_control`), while
cell-free in-vitro proteasome, ERAP, and endolysosomal digests normalize to
`enzymatic_digest`.

### 4. Search strategy, rescoring & identification provenance

| Column | Arrow type | Frozen enum (`hitlist.release`) | Canonical values |
| --- | --- | --- | --- |
| `ms_search_mode` | `string` | `MS_SEARCH_MODE_VALUES` | `database_search`, `spectral_library`, `direct_dia`, `de_novo`, `hybrid`, `targeted`, `unknown` |
| `ms_rescoring_method` | `string` | `MS_RESCORING_METHOD_VALUES` | `none`, `percolator`, `mokapot`, `prosit`, `ms2rescore`, `tims2rescore`, `oktoberfest`, `msbooster`, `inspire`, `inferys`, `iprophet`, `unknown` |
| `ms_id_evidence` | `string` | `MS_ID_EVIDENCE_VALUES` | `msms_direct`, `dia_library_match`, `dia_direct_fragment`, `targeted_transition`, `mbr_transfer`, `imputed`, `unobserved`, `mixed`, `unknown` |
| `ms_library_provenance` | `string` | `MS_LIBRARY_PROVENANCE_VALUES` | `not_applicable`, `in_silico_predicted`, `same_study_ip_dda`, `same_study_mae_dda`, `pan_allele_public_dda`, `hybrid_dda_insilico`, `unknown` |
| `ms_binding_post_filter` | `string` | `MS_BINDING_POST_FILTER_VALUES` | `none`, `netmhcpan`, `mixmhcpred`, `gibbscluster`, `other_predictor`, `unknown` |
| `fdr_tier` | `string` | `MS_FDR_TIER_VALUES` | `strict_le_1pct`, `moderate_le_5pct`, `loose_gt_5pct`, `unknown` |
| `fdr_level` | `string` | `MS_FDR_LEVEL_VALUES` | `psm`, `peptide`, `protein`, `mixed`, `unknown` |

`ms_binding_post_filter` is intentionally distinct from
`has_predicted_restriction`:

- `has_predicted_restriction=True` means a multi-allelic MS sample's peptides
  were attributed to individual MHC alleles using a predictor (such as
  NetMHCpan or MixMHCpred) rather than measured in a mono-allelic line.
- `ms_binding_post_filter` records whether non-binding peptides were discarded
  *after* MS database/DIA search (`none` for raw 1% FDR search outputs vs.
  `netmhcpan`, `mixmhcpred`, `gibbscluster`, or `other_predictor` when
  deposited tables were filtered by predicted binding affinity/rank).

### 5. Quantification ion source & DIA isolation selectivity

| Column | Arrow type | Frozen enum (`hitlist.release`) | Canonical values |
| --- | --- | --- | --- |
| `ms_quant_ion_source` | `string` | `MS_QUANT_ION_SOURCE_VALUES` | `ms1_precursor`, `ms2_fragment`, `ms1_ms2_combined`, `unknown` |
| `ms_dia_window_tier` | `string` | `MS_DIA_WINDOW_TIER_VALUES` | `narrow_le_4th`, `medium_5_15th`, `wide_gt_15th`, `variable`, `not_applicable`, `unknown` |
| `ms_dia_window_width_th` | `float32` (nullable) | positive finite `> 0.0` or `NULL` | Nominal fixed DIA isolation window width in Th (e.g. `2.0` or `3.0` Th Orbitrap Astral nDIA, `8.0` Th fixed ZenoSWATH, `24.0` Th Q Exactive Plus DIA); `NULL` for variable windows, DDA, targeted, or non-MS |

Deterministic window-tier rules (`derive_ms_dia_window_tier()`):

- When `ms_acquisition_paradigm` is `dda` or `targeted`,
  `ms_dia_window_tier = "not_applicable"` and `ms_dia_window_width_th = NULL`.
- When `ms_dia_window_width_th` is populated on a DIA sample:
  - `<= 4.0` Th → `narrow_le_4th`
  - `(4.0, 15.0]` Th → `medium_5_15th`
  - `> 15.0` Th → `wide_gt_15th`
- 2D ion-mobility-coupled DIA schemes (`dia_pasef`, `synchro_pasef`,
  `slice_pasef`) default to `variable` unless a fixed Th width is explicitly
  curated.

---

## Scoping invariants enforced by `verify_release_dir()`

Hitlist enforces three clean sample classes on `samples.parquet`:

1. **Primary MS fact-table samples** (`ms_scope in {"mhc_elution", "bulk_shotgun", "synthetic_library"}`):
   Every column in `MS_SAMPLE_FIELD_SPECS` must be non-empty and inside its
   frozen `MS_*_VALUES` enum. `ms_acquisition_paradigm` must match
   `acquisition_scheme_to_paradigm(ms_acquisition_scheme)`. `dda` and `targeted`
   samples must have `ms_dia_window_tier == "not_applicable"` and
   `ms_dia_window_width_th IS NULL`.
2. **MS-detected processing assays** (`ms_scope == ""` and
   `assay_detector in {"lc_ms_ms", "maldi_ms"}`, such as cell-free proteasome or
   ERAP digests in `processing_assays.parquet`):
   `fdr_tier`, `fdr_level`, `ms_reduction_reagent`, and `ms_alkylation_timing`
   remain `""`, while any populated instrument/acquisition/search columns must
   be valid frozen enum tokens with a consistent `ms_acquisition_paradigm`.
3. **Non-MS assays** (`ms_scope == ""` and `assay_detector not in {"lc_ms_ms", "maldi_ms"}`):
   All MS protocol columns and `fdr_tier`/`fdr_level` must be `""`, and
   `ms_dia_window_width_th` must be `NULL`.

---

## Paired MS protocol contrasts (`paired_comparisons.parquet`)

To disentangle technical MS detection bias from biological antigen presentation,
`paired_comparisons.parquet` emits three paired protocol contrast families
alongside biological perturbations (`apc_perturbation`, `cytokine_stimulation`,
`dm_editing`, `dm_editing_kinetics`, `erap_allotype`, `proteasome_isoform`):

| `comparison_type` | Arm A vs. Arm B | Pairing scope | `delta_unit` / semantics |
| --- | --- | --- | --- |
| `dia_vs_dda` | Any `dia` paradigm (`dia`, `dia_pasef`, `narrow_window_dia`, ...) vs. any `dda` paradigm (`dda`, `dda_pasef`, `boxcar`) | Matched `(measured_pool, sample_label, biological_replicate)` or explicit `(measured_pool, contrast_group_id, biological_replicate, perturbation_target)` | `median_centered_log2_delta` on shared quantified peptides (`log2(A/B) - median`); `presence_delta` with LoD bounds when one arm is unobserved |
| `dia_search_mode` | Ordered DIA search modes on identical specimen/raw files: `direct_dia` vs. `hybrid`, `direct_dia` vs. `spectral_library`, or `hybrid` vs. `spectral_library` | Matched `(measured_pool, contrast_group_id or sample_label, biological_replicate, perturbation_target, search_engine)` | `median_centered_log2_delta` on quantitative cohorts; on presence-only benchmarks (e.g. `c1r_2023_dia_purcell`), `presence_delta` (`0.0` co-detected / `exact`, `+1.0` Arm A only / `right_censored` with `obs_id_b=NULL`, `-1.0` Arm B only / `left_censored` with `obs_id_a=NULL`) |
| `elution_or_compartment` | Paired elution or compartment protocols (e.g. MAE vs. W6/32 IP, plasma sHLA vs. tumor mHLA) | Matched `(contrast_group_id, acquisition_mode, biological_replicate)` across distinct non-bulk pools with identical scale and unit | `median_centered_log2_delta` (cancelling global yield offset) or censored `presence_delta` |

---

## Downstream usage (Presto and benchmarks)

```python
import hitlist
from hitlist.release import (
    MS_ACQUISITION_PARADIGM_VALUES,
    MS_ACQUISITION_SCHEME_VALUES,
    MS_DIA_WINDOW_TIER_VALUES,
    MS_LIBRARY_PROVENANCE_VALUES,
    MS_QUANT_ION_SOURCE_VALUES,
    acquisition_scheme_to_paradigm,
)

rel = hitlist.open_release("/path/to/releases/v23")

# Filter DIA vs. DDA cohorts cleanly across all schemes (dia, dia_pasef, narrow_window_dia, ...)
dia_sids = rel.filter_sample_ids(
    splits=["train", "validation"],
    ms_scopes=["mhc_elution"],
    ms_acquisition_paradigms=["dia"],
)
dda_sids = rel.filter_sample_ids(
    splits=["train", "validation"],
    ms_scopes=["mhc_elution"],
    ms_acquisition_paradigms=["dda"],
)

# Inspect orthogonal DIA physics axes on samples.parquet
samples_df = rel.samples.to_pandas()
dia_df = samples_df[samples_df["ms_acquisition_paradigm"] == "dia"]
print(
    dia_df.groupby(
        [
            "ms_acquisition_scheme",
            "ms_quant_ion_source",
            "ms_dia_window_tier",
            "ms_library_provenance",
            "ms_binding_post_filter",
        ]
    ).size()
)

# Query paired DIA-vs-DDA and cross-DIA search-mode contrasts
pairs = rel.paired_comparisons().to_pandas()
dia_dda_pairs = pairs[pairs["comparison_type"] == "dia_vs_dda"]
dia_search_pairs = pairs[pairs["comparison_type"] == "dia_search_mode"]
```
