# Training Presto and MHCflurry

Hitlist's core exports (`generate_training_table`, `generate_binding_table`, and
`write_training_bundle`) preserve reported biology, assay phrasing, units,
inequalities, and alternative source-protein mappings losslessly. Training
predictors such as [MHCflurry](https://github.com/openvax/mhcflurry) and
[Presto](https://github.com/pirl-unc/presto) requires explicit task qualification
on top of those exports so downstream code never needs ad-hoc endpoint regexes,
unit guesses, silent inequality drops, arbitrary multi-mapping flank choices, or
conflation of study-wide allele unions with single-sample genotypes.

Every `prepare_*` function in `hitlist.model_training` (also re-exported from
top-level `hitlist`) accepts either an in-memory `DataFrame` or a verified
`training_bundle` directory path and returns a
`TrainingTableSelection(accepted, excluded, summary)` tuple conserving 100% of
candidate observations across `accepted` and `excluded`.

## Strict release selections

For a release built with Hitlist 2.257.0 or later, start with one measurement
type and a named split. The example keeps only validation rows whose peptide
sequence and MHC molecule are absent from the supplied training observations.

```python
from pathlib import Path
from hitlist.release import open_release, exclude_training_pairs

release = open_release(Path.home() / ".hitlist/releases/v25")
training = release.strict_monoallelic_ms(mhc_classes=["I"])
validation = release.strict_monoallelic_ms(splits=["validation"], mhc_classes=["I"])
disjoint = exclude_training_pairs(validation, training)

ic50_nm = release.exact_pmhc_assays("ic50")
half_life_hours = release.exact_pmhc_assays("t_half")
melting_celsius = release.exact_pmhc_assays("tm")
```

Both selectors default to training rows and return one scalar `mhc_id` per
observation. They restrict the base sequence to the 20 standard amino acids,
keep peptide modifications in `peptide_proforma`, and exclude mutant MHC
constructs. For MS, require primary detections in MHC elution samples,
`eligibility_status == "admitted"`, complete typing and agreement with the
single sample molecule. Predicted restrictions, contaminants and observations
below the detection limit are excluded. `is_monoallelic` alone describes
the source material and does not guarantee an exact restriction.

Use the same release for both arguments to `exclude_training_pairs`.
It ignores modifications when matching base sequences and keeps other MHC
molecules distinct. Include every training source relevant to your task.
A split can be empty after selection. In v24 all 472 non-test mono-allelic
Class II MS samples are in training. Report the denominator before computing
a validation metric.

The pMHC selector requires `measurement_relation == "exact"`, verified units,
finite values and a positive concentration, time or rate. A legacy equals
sign can coexist with an unreported operator. Use `pmhc_assays()` to study
bounds, intervals, zero readouts and suspect units, keeping the endpoint,
relation and review status together. The release represents dissociation
half-life in hours. The training-bundle selector below uses minutes.
A new reader cannot retroactively update a frozen release's unit reviews.

Use `processing_assays(finite_in_range_only=True)` and
`receptor_assays(finite_in_range_only=True)` for finite measurements with
percentage endpoints restricted to 0–100. The default reads retain all
reported values. Unknown or discontinuous processing coordinates are null
in new builds. For bulk protein joins, `protein_abundance_log2_normalized`
carries CCLE bridge-normalized log2 ratios separately from
`protein_log2_intensity`. The peptide join reports the maximum available
log2 value across matching proteins for each of these quantities.

### Reviewing incomplete Class II typing

```python
from hitlist.mhc_genotypes import lookup_cell_line_genotype

match = lookup_cell_line_genotype("MCF-7", mhc_class="II", include_null_hosts=True)
molecules = match.paired_alleles
pending = match.class_ii_pairing_gaps
```

Each gap identifies the reported beta chain, required alpha locus,
separately reported alpha chains and evidence reference. An empty alpha
tuple means this catalog has no compatible, line-specific typing for that
record. Never generate a Cartesian product of the loci. Select
`require_paired_class_ii=True` to filter the older `alleles` interface as well.

The [MCF-7](https://www.cytion.com/it/product/data-sheet/76da26aaa08447618aa457ae181184a0#page=6),
[RPMI-8226](https://www.cytion.com/es/product/data-sheet/646a01a494264eccb8f078ab59332d5e#page=5)
and [SW620](https://www.cytion.com/it/product/data-sheet/1fa48912c1974c118dea898699b28309#page=5)
typing tables and [MDA-MB-231 Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13800277/#biology-15-02059-t003)
report alleles by locus. Those records do not establish phase for the eight
remaining beta calls with separately typed alpha chains.

## Reviewed binding restrictions

From 2.174.0, use the full binding input when selecting a class.
A source-level class filter can discard a row before its published
restriction is checked. The task-ready `load_binding_dataset` loader
accounts for reviewed changes across classes. Raw observation queries
and existing Parquet snapshots keep the deposited labels.

```python
import hitlist

binding = hitlist.load_mhc_binding(mhc_class=None)
selection = hitlist.prepare_affinity_training_data(binding, mhc_class="II")
reviewed = selection.accepted
print(reviewed.loc[reviewed["restriction_review_status"].eq("corrected"), [
    "assay_iri", "reported_mhc_restriction", "mhc_class_reported",
    "mhc_restriction", "mhc_class", "mhc_allele_set", "measurement_inequality",
]])
```

`qualify_binding_measurements` works on a copy. It resolves the target
before class filtering, censoring review and study partitioning. The
[review data](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/binding_restriction_reviews.yaml)
records the reference, individual assay IDs, expected restriction and
class, table locator and signed values. A matching upstream repair gets
`upstream_corrected`. A conflicting comparison on a registered assay and
reference gets `comparison_mismatch` and remains outside clean training
selection. Blank status means the review does not apply.

In [Table 6 of PMID 29444872](https://pmc.ncbi.nlm.nih.gov/articles/PMC5858479/#T6),
five [IEDB records](https://www.iedb.org/reference/1032897) deposited
as HLA-B*15:01 belong to HLA-DRB1*15:01 and five HLA-DRB1*04:02
records belong to HLA-DRB1*04:01. Each group keeps one exact IC50
and four strict lower bounds. Both groups now belong to class II
in new exports. The separate reference column adds no study observations.

### Class II source typing

From 2.175.0, `restriction_source_allele` records the source's published
typing. Use `restriction_review_status` to distinguish what was measured
from what was typed. For [IEDB reference 1003504](https://www.iedb.org/reference/1003504),
[Godkin et al., Tables 3 and 4](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/hep.20716)
identify four DR sources. The antibody recognizes the
[common DR alpha chain](https://pmc.ncbi.nlm.nih.gov/articles/PMC10320510/).
Depending on the [DR haplotype](https://www.hla.alleles.org/pages/other/drb_haplotypes/),
a second beta locus can therefore contribute to the measurement.

| Deposited label | Published DRB1 type | Possible second locus | Review status | Eligible assays |
| --- | --- | --- | --- | ---: |
| DR1 | 01:01 | — | `source_supported` | 77 |
| DR3 | 03:01 | DRB3 | `source_typing_only` | 0 |
| DR7 | 07:01 | DRB4 | `source_typing_only` | 0 |
| DR13 | 13:02 | DRB3 | `source_typing_only` | 0 |

The DR1 attribution applies only to these assay IDs. The qualified
allele set uses `sample_serotype_match` where provenance is present.
For the remaining 231 measurements, `possible_secondary_drb_locus`
records uncertainty. Each keeps its broad target and stays outside
single-allele training. The raw fluorescence tag remains in `assay_method`.
The paper's absorbance readout appears separately in `reviewed_detector`.

With `mhc_class="II"`, the default affinity selection admits 52 strict
lower bounds and 25 measurements with no reported operator. Setting
`blank_inequality_policy="exclude"` keeps 52. Requiring explicit
equalities with `allow_censored=False` keeps none. Seven additional
upper bounds from the IEDB API belong to unresolved targets. They remain
`provider_only` pending a visual check of Table 3. The two point controls
1356328 and 1356351 retain their blank deposited operators too.
The 2.179.0 review compared the API and indexed table text again.
All 308 values agree after conversion. Of the deposited signs, 210 are
strict lower bounds and 98 are missing. Neither the seven disputed signs
nor the two controls qualify as explicit equalities.

Requalify the original input after upgrading. A fresh export can rebalance
other study partitions when a new paper enters. Use the same frozen
partition map for comparisons across model runs.

## Assay-specific DQ pairs

From 2.180.0, `qualify_binding_measurements` can recover a soluble DQ pair
when both chains are documented for a specific assay. The original
`reported_mhc_restriction` and `mhc_allele_provenance` describe the deposit.
Read `restriction_review_locator` and `restriction_review_status` alongside
the qualified `mhc_restriction`. A beta chain alone does not identify a pair.

| Evidence | Reviewed DQ pair | Measurements |
| --- | --- | --- |
| [PMID 10426278, Figure 2](https://doi.org/10.1016/S0198-8859(99)00038-5) | `HLA-DQA1*05:01/DQB1*02:01` | 5 qualitative |
| Same soluble comparison | `HLA-DQA1*03:01/DQB1*03:02` | 5 qualitative |
| [PMID 10754321, soluble constructs and Figure 6](https://doi.org/10.4049/jimmunol.164.8.4244) | `HLA-DQA1*01:02/DQB1*06:02` | 2 IC50 values on hold |

[Assay 1409330](https://www.iedb.org/assay/1409330) also cites a cellular
comparison in Figure 3. The correction applies only to the purified measurement.
All ten qualitative calls retain empty values and operators. Use
`load_binding_dataset(mhc_class="II", include_qualitative=True)` for these
observations. They cannot supply numeric affinity labels.

For DQ6 the provider reports explicit equalities of 2,000 and 400 nM.
The available text gives an ambiguous concentration prefix. Both records
carry `unit_qc_flag="unit_prefix_unverified"`. They remain available in
the qualification view. The clean dataset and quantitative selector hold
them out, including on requalification. See [#1668](https://github.com/pirl-unc/hitlist/issues/1668).

### DQ8 and alternate-alpha lysates

[Kooy-Winkelaar et al., Methods and Figure 4](https://doi.org/10.4049/jimmunol.1101179)
identify the same beta chain in the DQ8 and transdimer lysates. The review
uses the published text and caption. It does not reconstruct the plotted values.

| Figure 4 arm | IEDB assays | Qualified restriction |
| --- | --- | --- |
| A, DQ8 | [1906491](https://www.iedb.org/assay/1906491), 1906495, 1906499 | `HLA-DQA1*03:01/DQB1*03:02` |
| B, transdimer | [1906493](https://www.iedb.org/assay/1906493), 1906496, 1906500 | `HLA-DQA1*05:01/DQB1*03:02` (unchanged) |

Run `qualify_binding_measurements` on the full binding frame before selecting
individual peptides. The three arm A records must agree with the reviewed
source comparisons, including both deamidated peptides. Incomplete groups
or conflicting observations have `restriction_review_status="comparison_mismatch"`.
The deposited arm A pair remains available in `reported_mhc_restriction`
with `DQB1*03:01`. The clean loader checks the group before excluding modified
peptides, so only 1906499 and 1906500 pass from these six.

All calls retain their qualitative grades and empty values and operators.
IEDB describes direct binding while the paper describes competition.
The shorter records 2882363 and 2882364 cover only part of a printed peptide.
They retain the deposited restrictions and the short class II hold.
See [#1684](https://github.com/pirl-unc/hitlist/issues/1684) for both discrepancies.

## Short class II binding review

From 2.172.0, rebuild observations from registered sources with
`hitlist build mhc-bundle` to recover short class II binding assays.
The flag on older indexes can describe only the rows still present.

```python
import hitlist

binding = hitlist.load_mhc_binding(mhc_class="II")
review = binding.loc[binding["is_short_class_ii_binding"]]
selection = hitlist.prepare_affinity_training_data(review, species=None)
print(selection.excluded["exclusion_reason"].value_counts())
```

`generate_training_table` keeps the evidence. The narrow
`load_binding_dataset(clean=True)` view excludes short class II rows.
Use the quantitative selectors or a newly exported training corpus for
source-reviewed measurements. From 2.173.0, a matching
`panel_review_status="verified_numeric"` clears the length review only.
The flag remains true. Peptide bounds, modifications, endpoint, unit,
target and operator policies still apply. Other short measurements
retain the reason `short_class_ii_binding_review` unless another check
gives a more specific reason. You can pass additional individually
reviewed IRIs in `reviewed_short_class_ii_assay_iris` to either selector.

### Checking a publication against a deposit

Pass the full binding frame to keep all columns needed to match an assay.
The [review manifest](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/binding_panel_reviews.yaml)
links the publications and explains each panel. The
[assay ledger](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/supplementary/binding_panel_reviews.csv)
includes the IEDB and CEDAR data row numbers in the pinned files.
The [source review](https://github.com/pirl-unc/hitlist/issues/1646)
covers 662 unique IEDB assays across six papers. [#1459](https://github.com/pirl-unc/hitlist/issues/1459)
adds four HLA-DQ comparisons from a seventh paper.

```python
from hitlist.model_training import qualify_binding_measurements

audited = qualify_binding_measurements(binding)
panel = audited.loc[audited["panel_source_locator"].ne("")]
print(panel.groupby(["pmid", "panel_review_status"]).size())
```

Read `panel_source_locator`, `panel_endpoint`, `panel_method`,
`panel_cell_line`, `panel_call` and `panel_value` with `panel_unit`.
These fields describe the publication. A blank field means no independent
annotation. A value in a conflict row records the disputed source reading.
The selectors use the deposited measurement and preserve the grade.
A changed or incomplete identity gives `comparison_mismatch` and no
automatic approval. An empty status means no matching panel record.

| Example | Interpretation |
| --- | --- |
| 1274510 | Results confirm 7,954 nM. The authors call it a nonbinder and IEDB grades it Positive-Low. The paper reports IC50. The deposited endpoint stays KD (~IC50). |
| 205899 and 205900 | The table supports 82 and 197 nM. Both signs remain unreported. The paper's dashes elsewhere support nonbinding without establishing a shared numeric limit. |
| 1680964 | Indexed text reads 300 h. The deposit reports 1,800 min. The cell remains on hold pending an image check. |
| 1772385 | Preserve the negative call and >256000 nM. The detector, printed comparator and unit require review. |

Thirteen panel records have a strict upper bound in the API and a blank
CSV sign. `provider_measurement_inequality` retains the API sign. The
normalized sign stays blank pending independent review, even if ordinary
unreported signs are explicitly imputed. Five of these bounds concern
rat competition and eight concern mouse half-lives.

### Reciprocal IC50 and the DQ comparison

[Kracht et al., Figure 3e](https://www.nature.com/articles/nm.4289/figures/3)
shows three independent binding experiments summarized as mean ± SEM.
The [vertical axis](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1038%2Fnm.4289/MediaObjects/41591_2017_Article_BFnm4289_Fig3_HTML.jpg)
reads `1/IC50 (µM)`. The Methods define IC50 as a concentration in µM,
so its reciprocal has units of µM⁻¹.

| IEDB assays | Raw IEDB fields | Published evidence |
| --- | --- | --- |
| 3198299 and 3198300, DQ8 cis and trans | =42 and =32 nM | Both bind. The bars have no printed point values. |
| 3202191 and 3202192, DQ2 cis and trans | 0.01 nM, missing operators | Both occupy the ≤0.01 µM⁻¹ bin on the reciprocal scale. |

The inclusive plot limit and the [Methods](https://doi.org/10.1038/nm.4289)
definition of nonbinding (IC50 **>100 µM**) describe different things.
A positive reciprocal at or below 0.01 µM⁻¹ corresponds mathematically
to a concentration at or above 100 µM. That does not establish an
individual IC50 or an analytical detection limit. Inverting a group mean
also cannot recover the mean of the original concentrations.

Read `panel_inequality` with `panel_value`, `panel_unit` and `panel_endpoint`.
Only the DQ2 rows carry the plot bound. The raw grade, number, unit and
operator remain available. `measurement_relation` describes the deposited
sign. All four rows carry `reciprocal_scale_conflict` and have no
`standardized_value` or `value_nm` even with short-peptide approval.
The four chain pairs remain distinct. The deposited modification is
`OX:M1`. Only the elution spectrum explicitly marks the oxidation.

```python
dq = audited.loc[audited["pmid"].astype("string").eq("28263308")]
print(dq[["assay_iri", "mhc_restriction", "measurement_inequality",
          "quantitative_measurement", "measurement_units", "unit_qc_flag",
          "panel_endpoint", "panel_inequality", "panel_value", "panel_unit"]])
```

[3198373](https://www.iedb.org/assay/3198373) is a separate pan-DQ elution
in Figure 3d. The SPV-L3 capture and spectral comparison support DQ at
locus level. This nine-residue observation remains outside the MS index
under the short class II rule. The A2 control
[3202190](https://www.iedb.org/assay/3202190) keeps the experimental
2.3 nM entry from [Supplementary Table 2b](https://static-content.springer.com/esm/art%3A10.1038%2Fnm.4289/MediaObjects/41591_2017_BFnm4289_MOESM5_ESM.pdf#page=8).
See [#1680](https://github.com/pirl-unc/hitlist/issues/1680) for the
separate A2 method and unit review.

## Counting verified measurements once

Since 2.166.0, the narrow loaders keep every eligible observation by default.
They expose both `assay_iri` and `provenance_id`. To count verified copies
once, turn on deduplication **before projecting away assay context**.

```python
import hitlist

binding = hitlist.load_binding_dataset(deduplicate=True)
ms = hitlist.load_ms_dataset(deduplicate=True)
```

This can return more rows than older releases. The previous binding loader
collapsed identical labels within a PMID. The MS loader grouped matching
peptide, allele set and sample, optionally including flanks. Those keys can
span separate assays, conditions or replicates. The `clean` argument still
controls quality filters. The loaders operate on the supplied bundle and
cannot recover observations already consolidated upstream.

For a full observation table, keep the decision trail alongside a compact
view. Use the full table here because fields omitted from a narrow export
cannot participate in the comparison.

```python
from hitlist.measurements import annotate_measurement_duplicates, deduplicate_measurements

audit = annotate_measurement_duplicates(observations)
copies = audit.query("measurement_duplicate_status == 'duplicate'")
one_per_record = deduplicate_measurements(observations)
```

Each input row remains in `audit` with its original index and source fields.
`measurement_representative_row` is the **one-based position** of the first
matching record in this input. Use `audit.iloc[position - 1]` to look it up.
`n_measurement_rows` counts appearances, including that representative.
Recompute on a filtered or reordered table. The helper also accepts a
previously annotated table and recomputes the groups in that selection.

| `measurement_duplicate_status` | Result |
| --- | --- |
| `unique` | One identified observation in this input |
| `representative` | First of several compatible copies |
| `duplicate` | Another copy of that record, omitted from the compact view |
| `unidentified` | No usable identity, kept separately |
| `conflict` | The proposed group disagrees, so all members stay separate |

`verified_measurement_id` identifies an IEDB/CEDAR assay, a source
record scoped by its SHA-256 snapshot, or an explicitly reviewed alias.
It is empty for unidentified and conflicting records. Never drop duplicates
directly on that column because missing keys must stay separate. A PMID,
a contributor link or equality of peptide, allele and magnitude alone cannot
establish a shared measurement.

To link a verified reprint or other independently documented copy across
assay IDs, supply the same namespaced `reviewed_measurement_id` on each
record and put its supporting citation or ledger locator in
`reviewed_measurement_evidence`. A missing citation raises an error. The
review authorizes different publication and record locators. Remaining
fields must agree exactly, including raw and resolved signs, endpoints,
units, conditions, LoD/LLOQ, sample, replicate and split, when supplied.
For example, `>` and `>=` will block consolidation even with a review.
A missing value and a reported value also disagree. No tolerance,
imputation or unit conversion is applied during comparison.

## Exact values and bounds

For affinity and stability, read `measurement_value` together with
`measurement_inequality` and `measurement_relation`. For example, a numeric
value of 500 nM can have any of these meanings.

| Operator | Relation | Interpretation |
| --- | --- | --- |
| `=` | `exact` | A point estimate of 500 nM |
| `<` | `upper_bound` | Below 500 nM |
| `<=` | `upper_bound` | At or below 500 nM |
| `>` | `lower_bound` | Above 500 nM |
| `>=` | `lower_bound` | At or above 500 nM |
| blank | `unreported` | The source supplied no sign and no review established one |
| blank | `interval` | The number represents one edge of a published range |
| blank | `conflict` | Evidence disagrees or the measurement identity has changed |

“Exact” describes the reported relation. The point estimate can still have
experimental uncertainty. Direction always applies to the measured number.
An inequality alone gives no evidence for a detection limit. A row without
a usable quantitative result has relation `unavailable` during qualification.

```python
selection = hitlist.prepare_affinity_training_data(binding)
points = selection.accepted.query("measurement_relation == 'exact'")
limits = selection.accepted.query("measurement_relation in ['upper_bound', 'lower_bound']")
strict_upper = limits.query("measurement_inequality == '<'")
```

Both training selectors accept `allow_censored=False` for exact observations
only. For points plus resolved bounds, use `blank_inequality_policy="exclude"`.
Since 2.164.0 the default `"preserve"` keeps rows with unresolved signs and
leaves their operator blank. For consumers that explicitly assume ordinary
blank operators mean equality, `"treat_as_exact"` emits `=` but retains the
`unreported` relation and `unreported_operator_numeric` censoring status.
This option cannot override a reviewed sign, a pending API upper bound,
an interval, a conflict or exact-only filtering. Regenerate older exports to
use this policy. Avoid scoring an unresolved value as a point estimate.

`qualify_binding_measurements` preserves the submitted operator and adds
`normalized_inequality`. The narrow `load_binding_dataset` view calls the
normalized field `inequality`. Both expose the relation and review status.
A linear conversion preserves the sign including equality at the boundary.
Unicode `≤` and `≥` normalize to `<=` and `>=`. The raw tokens survive in
`raw_measurement_inequality` in the training tables.

### IEDB operator evidence

The [comparison](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/supplementary/iedb_measurement_operators.csv)
and [source checksums and paper links](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/binding_operator_reviews.yaml)
pin the [#1392 audit](https://github.com/pirl-unc/hitlist/issues/1392).
`csv_*` records the shared frozen and December 15 CSV fields, `api_*` the
December 18 query, and `v12_*` the prior exported operator, value, unit and
partition. The partition is diagnostic only. Matching uses the IEDB assay ID,
endpoint family, submitted sign, numeric value and unit before conversion.
Reference identifiers are checked when supplied.

The `provider_measurement_*` fields capture the API claim separately.
`operator_review_status` distinguishes `reviewed`, `provider_only`, `interval`,
`conflict`, `comparison_mismatch`, and unchanged comparison controls
(`control`). Blank status means the assay has no matching comparison.
Only a paper-backed sign populates `reviewed_measurement_inequality`.
`operator_review_revision` identifies the comparison and `operator_evidence`
records the supporting table or reason for withholding a sign when available.
A changed unit, value, endpoint, operator or reference requires fresh review.

| v12 split | Previous equalities | Reviewed `<` | Interval | Conflict | API only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,400 | 85 | 6 | 1 | 1,308 |
| Validation | 227 | 3 | 0 | 0 | 224 |
| Test | 220 | 1 | 113 | 0 | 106 |

Across all 247,954 IEDB observations in the two v12 tables, 122,123 source
operators were blank. Review resolves 89 of those as upper bounds and 25
as exact observations. The remaining 122,009 keep a blank operator, including
identified ranges and the direction conflict. All 58,810 strict and 210
inclusive lower bounds retain their original signs.

The comparison targeted API upper bounds. Its counts cannot estimate the rate
of omitted signs across all blank operators. For example, the API and the
indexed table disagree on the direction for 1621117
([#1524](https://github.com/pirl-unc/hitlist/issues/1524)). Table 2 in
[PMID 22537173](https://pmc.ncbi.nlm.nih.gov/articles/PMC7168511/#t2) supports
`<120 min` for 1953301 and 1953302 alongside `>120 min` for 1953300 and
`>240 min` for 1953303.

### Kim 2014 overlap and exclusions

[Kim et al.](https://pubmed.ncbi.nlm.nih.gov/25017736/) identifies the **compilation**.
Its public table supplies a numeric nM value, operator, allele, species, peptide,
length and cross-validation group. It does not identify the original method,
host, preparation, individual endpoint or detection limit for each row.
Hitlist keeps the mixed molar affinity endpoint, raw tokens and physical
`source_line_number`. A reported MHC species does not establish the host.

For an unmodified peptide and canonical allele, compare positive concentrations
in nM using the same operator reviews as qualification. Both operators must
be known and agree in direction and inclusivity. An exact numeric match
(within 1e-9 nM) takes priority over a rounded match (within the greater of
1e-6 nM and 0.01% of the larger value). This numeric tolerance also applies
to **bounds**. It says nothing about whether a result is a point estimate.
The overlap identifies a matching measurement in the compilation. Independent
specimen or experiment identity requires additional evidence.

`iedb_overlap_status` and `iedb_overlap_basis` explain retained candidates.
If several distinct assays tie for the best match, Hitlist retains the Kim
observation separately with `iedb_multiple_candidates`. Repeated copies of one
identified target produce only one redirect. The IEDB locator lists give all
candidates for the pair. Follow contributor
relationships to find the actual redirects. In builds from 2.165.0 onward,
`kim2014_source_lines` and `kim2014_overlap_status` also mark provider rows.
Use `exclude_benchmark_partitions=["kim2014_public_training"]` (optionally with
`benchmark_contributors_path=".../observation_contributors.parquet"` for legacy
frozen bundles lacking reverse-link columns) to exclude direct records,
confirmed counterparts, unresolved same-value operators, ties, rounded
alternatives, and contributor-linked provider rows. Rebuild older bundles to
obtain inline reverse links.

For split-integrity checks on frozen or newly exported affinity tables
([#1625](https://github.com/pirl-unc/hitlist/issues/1625)), call
`hitlist.split_audit.audit_benchmark_contributor_splits(affinity_df, contributors_path=...)`.
`export_training_corpus()` also records this report under
`benchmark_contributor_audit` inside `split_audit.json`, strictly separate from
the biological lineage `cross_partition_reuse` list (because shared measurement
content alone does not establish a shared biological origin). It separates
ambiguous multi-target/operator-unresolved matches from confirmed redirects and
verifies whether inline exclusion columns cover every contributor-linked
observation.

### Physical assay covariates and direct `Tm` vs. `Td50` separation

From `2.198.0` ([#1615](https://github.com/pirl-unc/hitlist/issues/1615),
coordinating [#1192](https://github.com/pirl-unc/hitlist/issues/1192) and
[#1252](https://github.com/pirl-unc/hitlist/issues/1252)), both
`binding_affinity.parquet` and `pmhc_stability.parquet` export continuous
physical assay covariates with explicit evidence-status provenance columns:

- `assay_temperature_c` + `assay_temperature_status`, `assay_ph` +
  `assay_ph_status`, `incubation_time_min` + `incubation_time_status`,
  `salt_mm` + `salt_mm_status`, and `peptide_conc_um` + `peptide_conc_status`.
- Status values strictly separate `"reported"` single-condition observations
  from `"protocol_default"` (e.g., 37 °C SPA/BFA defaults on stability rows,
  never applied to binding affinity), `"ambiguous_multiple"` (multi-condition
  comments such as `"pH 5 and pH 7"`, `"26ºC or 32ºC"`, or `"presence or
  absence of HLA-DM"`, where the numeric column stays `NaN`),
  `"thermal_endpoint_not_condition"` (melting temperatures, ± uncertainties,
  and ΔTm shifts kept out of `assay_temperature_c`), and `"unreported"`.
- On `pmhc_stability.parquet`, `thermal_endpoint_subtype` distinguishes direct
  biophysical melting temperatures (`"tm_dsf"`, `"tm_cd"`, `"tm_dsc"`,
  `"tm_fluorescence"`) from thermal-exchange `"td50"`, while
  `catalyst_context_status` and `assay_floor_status` separate reported catalyst
  observations from Class I protocol defaults and ambiguous comments.

### NK/KIR/LILRB receptor identity and structured T-cell protocol covariates

From `2.199.0` ([#1616](https://github.com/pirl-unc/hitlist/issues/1616)),
`processing_assays.parquet` and `tcell_immunogenicity.parquet` expose explicit
nullable receptor-identity columns and structured T-cell stimulation covariates
so downstream recognition heads do not have to scrape dataset IDs or free text:

- `coreceptor` (`CD8`, `CD4`, `NKG2A_CD94`, `NKG2C_CD94`, `KIR2DL1`,
  `KIR2DL2`, `KIR2DL3`, `KIR2DS1`, `KIR2DS2`, `KIR2DS4`, `KIR3DL1`, `KIR3DL2`,
  `LILRB1`, `LILRB2`) and paired HGNC `receptor_gene` (`CD8A;CD8B`, `CD4`,
  `KLRC1;KLRD1`, `KLRC2;KLRD1`, `KIR2DL2`, `KIR2DL3`, `KIR2DS2`, etc.) are
  resolved deterministically via
  `hitlist.species_contexts.attach_canonical_coreceptor_columns()`.
- Ambiguous multi-receptor donor gates (e.g., dual-positive `2DL2+2DS2+2DL3-`
  and KIR-negative `2DL2-2DS2-2DL3-` NK arms in Murakoshi 2025) and
  non-receptor biochemical assays (proteasome, TAP, ERAP1, cathepsins) stay
  explicitly null (`<NA>`) instead of guessing.
- On `tcell_immunogenicity.parquet`, four structured nullable protocol columns
  complement `assay_category` and `effector_cell_type`:
  `antigen_delivery` (`synthetic_peptide`, `peptide_pool`, `full_protein`,
  `minigene_or_mrna`, `infected_cell`, `tumor_or_lysate`, `pathogen_whole`),
  `culture_protocol` (`ex_vivo_direct`, `short_term_restimulation`,
  `expanded_tcell_line`, `tcell_clone`, `engineered_tcr_reporter`),
  `in_vivo_exposure` (`natural_infection`, `vaccine`, `cancer_patient`,
  `autoimmune_or_allergy`, `transplant_allo`, `healthy_naive`,
  `experimental_immunization`), and `apc_context` (`autologous_pbmc`,
  `autologous_dc_or_monocyte`, `autologous_b_lcl`, `monoallelic_apc`,
  `artificial_apc_or_multimer`, `tumor_cell_line`). Unreported attributes
  remain null (`<NA>`).

### Source-protein subcellular localization and sample-matched TPM linkage

From `2.200.0` ([#1617](https://github.com/pirl-unc/hitlist/issues/1617)),
`export_training_corpus()` exposes static source-protein subcellular
localization on `host_protein_sequences.parquet` and sample-matched
`(sample_id, gene_id) -> tpm` linkage via `sample_expression_links.parquet`
and `hitlist.line_expression.query_sample_gene_tpm()`:

- **`host_protein_sequences.parquet`**: exported alongside `peptide_mappings.parquet`
  with `gene_id`, `gene_name`, `subcellular_localization` (semicolon-delimited
  canonical compartments from `cytosol`, `nucleus`, `er_lumen`, `er_membrane`,
  `er`, `golgi`, `plasma_membrane`, `secreted`, `endosome_lysosome`,
  `mitochondria`, `unknown`), `primary_subcellular_localization`,
  `subcellular_localization_source` (`uniprot+hpa`, `uniprot`, `hpa`,
  `unreported`), and `subcellular_localization_reliability`
  (`curated_swissprot`, `hpa_enhanced`, `hpa_supported`, `hpa_approved`,
  `hpa_uncertain`, `unreported`).
- External reference tables remain opt-in downloads (never bundled into the
  Apache-2.0 distribution): `hitlist.downloads.fetch("hpa_subcellular_location")`
  (Human Protein Atlas, CC BY-SA 3.0) and
  `hitlist.downloads.fetch("uniprot_human_subcellular")` (UniProtKB/Swiss-Prot
  reviewed human, CC BY 4.0), or explicit `hpa_subcellular_file` /
  `uniprot_subcellular_file` paths on `export_training_corpus()`. Non-human
  proteomes match UniProt strictly by accession (`sp|ACC|...` / `tr|ACC|...`)
  and never inherit human annotations by gene symbol.
- **`sample_expression_links.parquet` and DepMap `ENSG` backfill**: during
  corpus export, blank human `gene_id` entries in `line_expression.parquet`
  (such as `depmap_rna`) are backfilled using strictly unambiguous 1:1
  `gene_name -> ENSG` maps (excluding multi-`ENSG` symbols), and
  `sample_expression_links.parquet` records the verified 1-row-per-sample FK
  bridge (`sample_id`, `line_key`, `expression_backend`,
  `expression_match_tier`, `expression_parent_key`, `n_genes_available`,
  `n_gene_ids_available`, `granularity_available`). Downstream models query
  matched `(sample_id, gene_id) -> tpm` pairs via
  `hitlist.line_expression.query_sample_gene_tpm(corpus_dir, sample_ids=..., gene_ids=...)`
  using PyArrow predicate pushdown without materializing a dense
  `sample_id x gene_id` Cartesian table.

### Cross-repo abundance & synthesis vocabulary in Hitlist v2 (`#1802`)

Hitlist v2 (`expression.parquet` and `HitlistRelease` join helpers) enforces the
standardized OpenVax / PIRL-UNC biophysical separation across mRNA abundance,
translation efficiency, turnover-free nascent synthesis, and steady-state MS
proteomics:

- **mRNA abundance (linear TPM >= 0):** `tpm`, `gene_tpm`, `transcript_tpm`,
  `peptide_tpm`, `alt_tpm` (queried via `rel.sample_gene_tpm()`,
  `rel.sample_transcript_tpm()`, and `rel.peptide_expression_features()`).
- **Per-transcript translation efficiency / rate (explicit scale prefix; never
  abbreviated `te`):**
  - `ln_translation_efficiency_residual` (`exp(score)` → `relative_translation_weight`)
  - `ln_translation_efficiency` (`exp(alpha * score)` → `translation_rate`)
  - `log2_translation_efficiency` (`2 ** (alpha * score)` → `translation_rate`)
  - `translation_rate` (linear `RPF / mRNA` or pulse-SILAC, `>= 0`)
  - `linear_mean_ribosome_load` (linear polysome MRL, `>= 0`, never exponentiated)
- **Nascent protein synthesis rate (turnover-free production rate per unit time):**
  `protein_synthesis_rate` (calibrated `sum_t transcript_tpm(t) * translation_rate(t)`)
  and `relative_protein_synthesis_rate` (uncalibrated residual/MRL ranking proxy),
  computed via `rel.peptide_expression_features(...)` while preserving `NaN`
  missingness whenever encoding transcripts lack TPM or translation annotations.
- **Steady-state protein abundance (MS proteomics, includes turnover/half-life):**
  `protein_abundance`, `protein_log2_intensity`, and `protein_ppm`, reserved
  strictly for `modality == "bulk_protein"` (`rel.sample_protein_abundance()`)
  and never populated from RNA TPM or nascent `protein_synthesis_rate`.

## Auditing MHCflurry 2.3.0 training sources

The [input manifest](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/mhcflurry_training_sources.yaml)
pins each distributed table, including duplicate copies, and the October 2023
IEDB member. Supply the extracted release directory, the original Kim file,
the [SysteMHC archive](https://pubmed.ncbi.nlm.nih.gov/28985418/), a Hitlist
bundle with contributors and a fresh output path. The audit reads local files
and records SHA-256 digests of the bundle tables used.

```sh
python -m hitlist.mhcflurry_sources \
    --release "$MHCFLURRY_230" --bundle "$HITLIST_BUNDLE" \
    --iedb "$IEDB_2023/mhc_ligand_full.csv.bz2" \
    --current-iedb "$HITLIST_CACHE/mhc_ligand_full.csv" \
    --kim "$HITLIST_CACHE/kim2014-bdata.20130222.mhci.public.1.txt" \
    --atlas "$HITLIST_CACHE/systemhc-atlas-180409.tar.bz2" \
    --output audit-230
```

### Reading the evidence

Start with `summary.json` and `affinity.parquet`. Count a release observation
once per `release_row` within each file. A source can contribute multiple
candidates to one label. All `*_row` locators are one-based data records
excluding headers. Keep candidate tables separate when counting observations.

| Released input | Rows with one candidate | Rows with several candidates |
| --- | ---: | ---: |
| IEDB quantitative | 143,161 | 1,635 |
| IEDB qualitative | 40,764 | 686 |
| IEDB mass spectrometry | 470,087 | 66,081 |
| Kim 2014 | 52,775 | 0 |
| SysteMHC | 19,461 | 14,135 |
| Additional MS | 2,284 | 65 |
| Processing positives, per variant | 177,996 | 21,700 |

- In `affinity.parquet`, `legacy_*` fields describe the released label.
  `label_basis` identifies numeric sources, qualitative encodings and MS
  encodings. Legacy artificial magnitudes and signs supply no experimental
  concentration, LoD or LLOQ. All 52,775 Kim labels match raw numeric records,
  including 20,917 called qualitative in the legacy file.
- Join `iedb_2023.parquet` on `release_row` for historical assay and reference
  IDs, signs, values, methods, qualitative calls and conditions. Legacy encoding
  is used only to locate these candidates. Keep blank signs blank and retain
  inclusive operators. Use `iedb_assay_id` to find observations in
  `iedb_observations.parquet`. Follow `table` and `provenance_id` to the
  corresponding `current_*.parquet` rows for sample and condition evidence.
  One assay can produce several observations. Check `iedb_reference_id`
  separately. Inspect `reference_matches_2023` and `peptide_matches_2023`
  before following any link. Original URLs and source names distinguish
  IEDB and CEDAR.
- `kim2014.parquet` and `systemhc_atlas.parquet` link raw rows to release
  labels. Join the corresponding `*_contributors.parquet` on both row
  numbers for the supplied bundle's contributor history. SysteMHC assignments
  are inferred. Keep original studies and fallback references separate.
  All candidates for 516 labels are synthetic libraries, excluded from
  biological sample evidence.
- `additional_ms.parquet` and both `processing_*_links.parquet` files link
  to `presentation_pool.parquet` by `pool_row`. Each processing variant
  includes 199,696 positives and 199,696 generated controls. Repeated
  observations keep separate release rows. Generated controls have no source
  observation. Preserve original and reanalysis PMIDs, HLA context, sample,
  cell line and capture metadata from the pool.
- The 598,400-row pool spans 12 original studies. The release does not
  distribute the final presentation fit table. `study_candidates.parquet`
  screens by original PMID and peptide. Inspect `candidate_samples.parquet`
  by `sample_id` for candidate conditions and `pool_gaps.parquet` for missed
  rows. A screen hit alone cannot establish the sample, treatment arm,
  presenting allele, or membership in the final fit.

The [audit summary](https://github.com/pirl-unc/hitlist/blob/main/tasks/mhcflurry-2.3.0-audit.json)
identifies the specific bundle used. Every one of the 811,134 affinity-file rows
had at least one historical candidate. Five pool rows lacked a study/peptide
match.

### Reviewing IEDB cross-links

The optional `--current-iedb` argument enables a comparison of the October
2023 records with the original CSV used by the supplied bundle. Its SHA-256
must match the bundle's `observations_meta.json`. The audit works offline.
Omitting this option keeps the observation links and numeric comparisons
and skips the four export-review tables.

| Table | How to read it |
| --- | --- |
| `iedb_lineage.parquet` | One decision per historical `source_row`. Use `release_row` to find all candidates behind a label. `n_bundle_observations` counts direct ID hits. `in_current_iedb_export` records membership in the newer CSV independently. |
| `iedb_current_records.parquet` | Current CSV evidence. Follow `source_row_current` to `source_row` for original values, endpoint, assay method, location, specimen and culture conditions. |
| `iedb_review_candidates.parquet` | Possible links within a reference for the same peptide and normalized restriction. Inspect `changed_fields` and both source rows. Only cited retirements that pass checks against both versions populate `documented_assay_id`. |
| `iedb_reference_review.parquet` | Counts by reference and disposition for historical IDs outside the bundle. A release label can span multiple groups. |

On the December 17 bundle, 831,888 of 833,251 historical IDs have direct
links, including nine found only through CEDAR. This leaves 453 labels with
no direct link among their candidates. Four of the 1,363 IDs outside the
bundle occur in the newer CSV and belong to studies explicitly excluded
from cellular MS. Seven have
[documented dispositions](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/evidence_revisions/historical_iedb_reconciliation_2020_2023.json).
The other 1,352 remain unresolved. Keep these records in the historical
view. A possible or documented replacement never supplies a measurement
identity, sample assignment or split exclusion.

The [December 19 public API checks](https://github.com/pirl-unc/hitlist/blob/main/tasks/mhcflurry-2.3.0-iedb-api.json)
recovered the four excluded IDs and confirmed all seven retained values.
The nine CEDAR-only IDs were absent from that IEDB response. An ID's
absence alone cannot distinguish withdrawal from replacement. Even among
the unresolved cases, 119 candidate pairs agree on every compared field.
That agreement alone cannot establish a shared source record.

Even when the ID survives, inspect changes before reusing annotations.
[IEDB assay 21792786](https://www.iedb.org/assay/21792786) in
[reference 1023982](https://www.iedb.org/reference/1023982) illustrates
why. The newer export and the public API agree on the peptide. The 2023
record behind release row 126226 reports a different peptide. The audit
counts the ID as present and flags `peptide_conflict`. Keep the historical
label tied to its own source row.

`numeric_comparison.parquet` keeps source text, signs and units beside
the bundle's parsed values and any reviewed sign. A blank sign stays blank.
Of 146,338 same-ID comparisons, all 1,176 value differences are compatible
with printing the newer decimal to six significant digits, the maximum in
the historical records. This includes 138 exact half-step ties. The audit
reports ties separately because the historical rounding convention is
unknown. A change outside this range is flagged as `revised_magnitude`
when units agree. These classifications leave both reported values intact.

### Tracing repeated source links

New audits include a `measurements/` directory. To index an existing
2.3.0 audit in place, supply a fresh destination for the two derived tables.
The original files stay intact.

```python
from pathlib import Path
from hitlist.mhcflurry_sources import write_measurement_index

root = Path("audit-230")
write_measurement_index(root, root / "measurements")
```

In `measurement_links.parquet`, each `(release_table, release_row)` links
to one or more `(source_table, source_row)` candidates. For
`presentation_pool`, join `source_row` to `pool_row`. For the other tables
join to `source_row`. The index counts a source row once even when both
processing variants reference it. It preserves every link, including the
SysteMHC synthetic library flag where supplied. Generated controls remain
in the release inventories. They have no experimental source record.

```python
import pandas as pd
from hitlist.measurements import deduplicate_measurements

links = pd.read_parquet(root / "measurements/measurement_links.parquet")
source_records = links.loc[links.measurement_duplicate_status != "duplicate"]
# To count within one file, select it first and recompute the representatives.
within_file = deduplicate_measurements(links.query("release_table == 'processing_with_flanks'"))
```

The 2.3.0 audit has 1,413,448 links to 1,166,446 distinct source records.
All 247,002 repeated links refer to the presentation pool. Use this count
for source coverage only. A candidate link cannot establish an independent
experiment, and removing links would lose release membership.

`candidate_review.parquet` lists all 82,602 multi-candidate affinity-file
labels. Its `differing_fields` column lists recorded differences other than
the assay ID, row locator and current-ID presence flag. A blank list means
the captured fields agree. The 1,102 such labels include 107 quantitative
IEDB labels. Distinct rows stay separate pending evidence of duplication.

## Assay identifiers and ontology terms

New ligand and training builds preserve two independent identifiers.

| Column | Meaning |
| --- | --- |
| `assay_iri` | The source record from the IEDB or CEDAR Assay ID section. |
| `assay_type_iri` | The reported type from the IRI field in the Assay section. |
| `assay_ontology_code` | Compact code for an explicit OBI IRI, such as `OBI:0001606`. Other identifiers remain verbatim. |
| `assay_method`, `response_measured` | The source method and response text accompanying that type. |

Missing type fields stay null, including in exports without a type column.
A code can cover more than one reported method. The same method and response
can also have multiple codes. For instance, IEDB assays 1278296 and 1004294
report the same method and response with different types. Assays 1278296
and 1003289 share a type across different methods.

For a lookup of reported types, use all three descriptor fields. Keep units
and measurement operators on the observation. The resulting ID describes
an assay type and cannot identify an individual measurement.

```python
from hitlist.schema_conventions import build_assay_descriptor_lookup, join_assay_descriptor_lookup

lookup = build_assay_descriptor_lookup([
    table.dropna(subset=["assay_ontology_code"])
    for table in (binding, other_assays, ms_observations)
])
annotated = join_assay_descriptor_lookup(binding, lookup)
assert len(annotated) == len(binding)
```

### Recovering types for frozen observations

Use the matching CSV snapshots and the bundle directory. The iterator
verifies their SHA-256 digests and the contributor file, resolves headers
once per provider and reads the original cells in batches. Select the rows
of interest before collecting a large result.

```python
import pandas as pd
from hitlist.provenance import iter_contributor_assays

ids = set(observations.provenance_id)
batches = iter_contributor_assays(
    bundle, source_csvs={"iedb": iedb_csv, "cedar": cedar_csv}
)
columns = ["provenance_id", "assay_type_iri", "assay_ontology_code"]
types = pd.concat(
    (batch.loc[batch.provenance_id.isin(ids), columns] for batch in batches),
    ignore_index=True,
)
with_types = observations.merge(types, on="provenance_id", how="left", validate="one_to_one")
```

The default returns the owning record for each observation, including
separate sample assignments from a single source row. Pass
`include_secondary=True` to compare all links, retaining `source_record_id`,
`source_dataset` and `source_row`. Filter to `is_direct_contributor` before
counting observations. The v12 and v13 bundles each contain 10,748,059
IEDB and CEDAR links for 6,591,773 direct observations.

### Supporting methods in comments

`hitlist.assays.review_supporting_ms_mentions(other_assays)` selects
coelution, Edman and T cell recognition records. It flags MS mentions in
`ms_mentioned_in_assay_comments` and
`ms_mentioned_in_antigen_processing_comments` separately. Review the
original comments and `assay_location_in_reference` to distinguish evidence
about the assayed material, a fraction or a synthetic comparison standard.
The flags have no effect on classification or training admission. A panel
can also contain evidence absent from both comments.


## Related experimental material

The [ligand type](source-classification.md#non-peptide-ligands) records
what the source reports independently of the restriction system. The
affinity, stability and MS presentation selectors exclude explicit
non-peptidic objects and flagged restrictions (`non_peptide_ligand`).
They count discontinuous peptides separately (`discontinuous_peptide`).
Allowing modified peptides leaves both exclusions in place. Untyped
records keep the existing eligibility checks.

New ligand builds and their binding affinity, stability and MS presentation
tables carry the tested form in `epitope_name_raw`, the paper's own label in
`epitope_reference_name` and the reported target in `reported_mhc_name_raw`.
The database epitope identifier (`epitope_iri`) and the material identifier
(`epitope_object_iri`) can belong to different namespaces. Preserve the
assay IRI and `provenance_id` even when two rows have identical sequences,
values and targets.

The 15 `related_object_*` columns describe a second material reported by the
source. They include the relation, name, type, optional IRI, coordinates,
synonyms, source molecule, parent, organism and species with their identifiers.
Select on `related_object_epitope_relation` to include unnamed materials.
The source's mutation, modification and record lineage fields retain their
own meanings. A relation does not create a second assay or imply a duplicate.

```python
from hitlist.related_objects import annotate_related_objects

# Supply a complete table or complete references so candidate counts are meaningful.
review = annotate_related_objects(affinity)
assert len(review) == len(affinity)
singles = review.loc[review.related_object_match_status == "one", [
    "provenance_id", "assay_iri", "related_object_name",
    "related_candidate_provenance_id", "related_candidate_assay_iri",
]]
```

The lookup compares the full tested name, including modification suffixes,
under the same reference IRI, reported target, method and response. It
excludes the same observation or assay and conflicting material IRIs.
`n_related_candidates` distinguishes zero, one and multiple candidates
(`none`, `one`, `many`). Counts stay null for `no_relation`, `missing_name`
or `incomplete_context`. Only single matches have candidate links.

For comparisons across responses, use `match_response=False` on one ligand
table. A link identifies a material for review. For example, 43 comparisons
in PMID 9234479 point to material reported in Table 1. The comparison
panels can use different reference values. To retrieve a reported value
from a particular panel, call
`reference_measurement(binding, provenance_id, panel="Table 1")` from
`hitlist.related_objects`. The call requires a unique numeric row with that
exact `assay_location_in_reference` and returns the entire source observation,
including any reported operator. It raises `ValueError` for missing or
ambiguous evidence. It never fills in a comparison's denominator.

### Reading earlier bundles

Frozen releases retain the original source cells in
`observation_contributors.parquet`. Select a provider and the relevant
observation keys first. This example uses a bundle directory, the matching
IEDB CSV and a selection of observations from that bundle.

```python
import json
import pandas as pd
from hitlist.related_objects import project_contributor_materials

meta = json.loads((bundle / "observations_meta.json").read_text())
source = meta["provenance"]["sources"]["iedb"]
records = pd.read_parquet(
    bundle / "observation_contributors.parquet",
    filters=[("source_dataset", "=", "iedb"),
             ("provenance_id", "in", observations.provenance_id.unique().tolist())],
)
materials = project_contributor_materials(
    records, source_csv=iedb_csv, source_sha256=source["sha256"]
)
```

The helper checks the CSV digest and resolves the two header rows. It
reads values from the captured contributor cells and retains `source_row`
and `source_record_id`. The projection includes `epitope_object_type_raw`,
`ligand_type` and `epitope_comments`. For captures from 2.170.0 onward
that map these fields, pass just `records`. A single observation can have several
contributors. Keep them as separate evidence. For direct IEDB observations,
the owning record has `provenance_id == "observation:" + source_record_id`.
Check uniqueness before joining by `provenance_id` to avoid multiplying
measurements.


## Allele counts by material

On builds from 2.171.0, `alleles.parquet` counts distinct, nonblank values
of the trimmed `peptide` field **within one canonical allele and one mode**.
This field can contain a rendered chemical or multichain name. Different
assays, papers, modifications or chemical identifiers can share a rendering.
Use the underlying ligand tables to count measurements or inspect those details.

Replace `MODE` with `binding`, `other_assay`, `ms_monoallelic` or
`ms_multiallelic`. Training exports also have `processing_assay` and
`quantitative_ms`. All modes use the following units.

| Column | Distinct rendered names counted |
|---|---|
| `n_MODE_materials` | All types together, reproducing the old unfiltered count for the same rows |
| `n_MODE_peptides` | Linear peptides and untyped rows together, preserving coverage for sources such as Kim 2014 |
| `n_MODE_linear_peptides` | Explicitly reported linear peptides, including modified ones |
| `n_MODE_non_peptidic_materials` | Explicitly reported non-peptidic objects |
| `n_MODE_discontinuous_peptides` | Explicitly reported discontinuous objects |
| `n_MODE_unknown_materials` | Missing, unrecognized or unavailable source types |

Use `n_MODE_linear_peptides` when a reported contiguous peptide is required.
A single rendering can appear under several types. Each union counts it
once. For example, HLA-A*11:01 binding in the v13 replay had 6,725
reported linear names and 4,049 untyped names, with 3,203 in common.
Their union was 7,571. Another 35 were discontinuous. The restriction
flag and sequence alphabet do not decide the type.

Each token in `mhc_allele_set` contributes to its canonical allele, with
`mhc_restriction` as the fallback for an empty set. A single four-digit
allele or a single two-digit allele marked monoallelic goes to monoallelic
MS. Other MS pools contribute to multiallelic MS. Counts across alleles
and modes can overlap.

The source dimension uses all retained ligand evidence. Its `n_studies`
counts distinct numeric PMIDs across modes and material types. The training
dimension recomputes counts from admitted facts and groups binding affinity
and stability together. It inherits other-assay counts as context, even for
alleles with zero peptides. These counts do not indicate training admission.
Training `n_studies` counts distinct nonblank study IDs (PMIDs when the ID
column is absent). An unfiltered export keeps unseen base alleles and takes
the larger of the base and training study counts per allele. A filtered
export keeps only observed alleles and uses their training study counts.

### Replaying an older allele table

A frozen file retains its original counters. A legacy base with only an
other-assay total carries that total as untyped until the source evidence
is restored. Rebuild from source to include previously discarded records.
For a replay on exactly the retained rows, use the verified owning
contributors before grouping. This example uses the pinned CSVs and a
frozen bundle directory. Limit the projections to the fields needed for
counting.

```python
import pandas as pd
from hitlist.bundle_tables import build_alleles_table
from hitlist.provenance import iter_contributor_assays

owners = pd.concat(
    (part[["provenance_id", "ligand_type"]] for part in iter_contributor_assays(
        bundle, source_csvs={"iedb": iedb_csv, "cedar": cedar_csv}
    )),
    ignore_index=True,
).set_index("provenance_id", verify_integrity=True)

def typed_table(filename):
    rows = pd.read_parquet(bundle / filename, columns=[
        "provenance_id", "peptide", "mhc_allele_set", "mhc_restriction",
        "is_monoallelic", "pmid",
    ])
    return rows.join(owners, on="provenance_id", validate="many_to_one")

alleles = build_alleles_table(
    typed_table("mhc_ligand_ms_observations.parquet"),
    binding=typed_table("binding.parquet"),
    other=typed_table("other_assays.parquet"),
)
```

The default iterator retains donor-specific observation IDs and selects
the owning record. Inspect disagreements with `include_secondary=True`
separately. A redirected copy cannot change the owner's type or introduce
another observation. To replay a training dimension, stream the training
facts into `AlleleStatsAccumulator`, joining the same types by provenance
where available. For the full corpus, finish with
`to_dataframe(base_alleles=alleles, preserve_unseen_base=True)`.


## Quantitative binding affinity (`nM`)

`qualify_binding_measurements` classifies binding rows without dropping any rows,
and `prepare_affinity_training_data` selects molar affinity measurements
standardized to `nM`:

- **Endpoint families (`MOLAR_AFFINITY_ENDPOINTS`)**: `ic50`, `kd_approx_ic50`,
  `kd_approx_ec50`, `kd`, and `ec50`. `IC50` is never relabeled `KD`; pass
  `endpoints=("ic50",)` when a model head requires literal IC50 supervision and
  `MOLAR_AFFINITY_ENDPOINTS` when training pan-allele affinity ensembles.
- **Source-scoped method conflict reviews (`#871`)**: `review_binding_assay_methods`
  (automatically attached by `qualify_binding_measurements` and passed through
  `prepare_affinity_training_data` when `reference_iri`/`assay_comments` are
  present) flags the `22` IEDB references whose submission/study comments cite
  Sylvester-Hvid et al. 2002 (`PMID 12135423`, quantitative refolding ELISA)
  while tagged as `purified MHC/competitive/fluorescence` (`dissociation
  constant KD`, `18,723` rows across `20` DTU submissions) or `purified
  MHC/direct/fluorescence` (`dissociation constant KD (~EC50)`, `9,168` rows).
  Original `assay_method`, `response_measured`, and values remain untouched
  (never relabeling `KD` to `IC50` or converting LOCI fluorescence assays to
  ELISA), and upstream tag changes emit `upstream_tag_changed_requires_rereview`
  instead of silently double-correcting.
- **Linear-only unit conversion**: converts commensurate molar units (`fM`,
  `pM`, `nM`, `uM`/`µM`, `mM`, `M`) to `nM` while preserving
  `raw_measurement_value` and `raw_measurement_units`. Nonlinear or unitless
  scales (for example `log10(IC50)` or unitless `qualitative binding` scores)
  are excluded with `nonlinear_or_unsupported_unit` or
  `endpoint_not_selected:...`, never exponentiated.
- **Measurement operators** preserve strict and inclusive limits. A missing
  operator stays blank by default. See [Exact values and bounds](#exact-values-and-bounds)
  for selection policies and evidence fields.
- **Allele completeness**:
  - `scorable_class_i_only=True` restricts to two-field human classical class-Ia
    proteins accepted by MHCflurry's `Class1AffinityPredictor`.
  - With `scorable_class_i_only=False` (default for Presto), complete class-I
    alleles (`complete_class_i`), complete alpha/beta class-II pairs
    (`complete_class_ii_pair`), and human `HLA-DRB*` chains
    (`single_chain_class_ii_dr`, whose `HLA-DRA` groove is monomorphic) are
    accepted, while unpaired polymorphic `DP`/`DQ` single chains are excluded
    (`unpaired_class_ii_chain`) unless `allow_unpaired_class_ii_chains=True`.

### MHCflurry class-I affinity example

```python
from hitlist import prepare_affinity_training_data
from hitlist.export import generate_training_table

binding = generate_training_table(include_evidence="binding")
selection = prepare_affinity_training_data(
    binding,
    scorable_class_i_only=True,
    min_peptide_length=5,
    max_peptide_length=15,
)

df = selection.accepted
# Columns ready for Class1AffinityPredictor.fit(...) plus Hitlist provenance:
# allele, peptide, measurement_value, measurement_inequality, measurement_type,
# measurement_kind, measurement_source, censoring_status, evidence_row_id,
# provenance_id, assay_preparation, donor_applicability, ...
print(selection.summary)
```

### Presto multi-species / literal-IC50 affinity and stability example

```python
from hitlist import prepare_affinity_training_data, prepare_stability_training_data

# Strict literal IC50 across all cataloged species and MHC classes:
ic50 = prepare_affinity_training_data(
    "human-cohort-bundle",
    endpoints=("ic50",),
    species=None,
)

# pMHC kinetic half-life (min) and thermal dissociation temperature (celsius):
stability = prepare_stability_training_data(
    "human-cohort-bundle",
    species=None,
)
```

`prepare_stability_training_data` standardizes `half_life` to `min` (from
seconds, minutes, or hours) and `thermal_stability` (`50% dissociation
temperature`, `melting temperature`) to `celsius`. Keep `measurement_kind`
(`"half_life"` vs `"thermal_stability"`) separate when fitting distinct heads.
Literal `0.0` half-life rows (scintillation proximity assay nondetections or
subthreshold dissociation) are routed to `excluded` with
`non_positive_measurement_value` rather than treated as exact zero half-lives,
and engineered point-mutant MHC constructs (for example
`HLA-B*14:01 C67S mutant`) are routed to `excluded` with
`mutant_mhc_construct_excluded` unless `allow_mutant_mhc=True`.

### Source-qualified NetMHCstabpan 1.0 half-life ingestion (`#875`)

Hitlist can acquire, verify, and reconcile the published NetMHCstabpan 1.0
`Stability.txt` archive (`28,166` 9-mer measurements across `75` HLA-A/B
constructs; Rasmussen et al. 2016, `PMID 27402703` / `PMC4976001`) either as part
of a full `hitlist build observations` index rebuild (`hitlist data fetch
netmhcstabpan && hitlist build observations`) or directly in memory against an
existing `binding.parquet` table:

```python
from hitlist import prepare_stability_training_data
from hitlist.netmhcstabpan import (
    fetch_netmhcstabpan_source,
    load_netmhcstabpan_stability,
)
from hitlist.observations import load_binding

stability_txt = fetch_netmhcstabpan_source()
iedb_binding = load_binding()

# Drops only confirmed DTU IEDB direct-submission duplicates (1028282..1028294)
# while retaining cross-study overlap warnings and full line/construct provenance:
stab_rows = load_netmhcstabpan_stability(
    stability_txt,
    binding_df=iedb_binding,
    deduplicate_confirmed_iedb=True,
)
selection = prepare_stability_training_data(stab_rows)
print(selection.summary)
```

## MS presentation and multi-instance learning (MIL)

When `generate_training_table(..., map_source_proteins=True)` expands a peptide
across multiple source proteins or isoforms, `prepare_ms_training_data`
collapses those rows back to **one row per `evidence_row_id`** so multi-mapped
ligands never receive inflated observation weight:

- `unique_mapping`: single mapped protein and flank pair.
- `concordant_flanks`: multiple proteins/genes share identical `(n_flank, c_flank)`;
  flanks are retained while ambiguous gene/protein scalars are blanked and full
  candidates remain in `candidate_protein_ids` / `candidate_gene_ids`.
- `expression_disambiguated`: conflicting flanks resolved to one flank pair via
  `with_peptide_origin=True` sample expression (`origin_transcript_id` /
  `origin_gene_id`) when `use_expression_disambiguation=True`.
- `ambiguous_flanks`: conflicting flanks with no unique expression winner;
  `n_flank` and `c_flank` are set to `""` rather than picking `.iloc[0]`
  arbitrarily, while all candidate pairs remain in `candidate_flank_pairs` JSON.
- `unmapped` / `not_mapped_in_input`: no source-protein hit or unmapped input.

Candidate presenting alleles are qualified into explicit `candidate_bag_status`
categories:

- `monoallelic_single`: single four-digit allele from a monoallelic line or
  construct.
- `experimental_single`: single experimentally evidenced four-digit allele on a
  multi-allelic background.
- `predicted_single_restriction`: excluded by default; retained only when
  `allow_predicted_restrictions=True`.
- `sample_candidate_bag`: sample-matched candidate allele bag from
  `mhc_allele_set` (for MIL deconvolution).
- `study_pool_candidates`: study-wide allele union (`pmid_class_pool`,
  `pmid_locus_pool`, `pmid_serotype_pool`), excluded by default so multi-donor
  study pools are never mistaken for single-sample genotypes.

### Single candidates and reported MS restrictions

From 2.178.0 a candidate set of size one can still have
`candidate_bag_status="sample_candidate_bag"`. A single typed host allele
does not identify the molecule that presented the peptide. For example,
an HLA class II measurement with one eligible DRB1 candidate retains
`HLA class II` as its restriction. Read `candidate_alleles` for training,
`host_mhc_types` for the original typing and `candidate_bag_provenance`
for the origin of the candidate set. The default study-pool exclusion
also applies when only one study candidate survives filtering.

Use `mhc_allele_in_set` to search for a candidate. A singleton inferred
from host or study typing no longer passes a named `mhc_restriction`
query. The existing multi-allele donor-set search is unchanged. Read
`reported_mhc_name_raw` for the provider's spelling on fresh observations.
Independent exact restrictions, explicit predictions and peptide-level
assignments to verified monoallelic samples retain their separate policies.

On older MS snapshots the loader and training paths undo historical
singleton promotion. Where the original name is absent the restriction
is left blank and the typed candidate stays in `mhc_allele_set`. Rebuild
from the original source to recover the reported label, evidence IRI and
any updated sample assignments. An old training table without candidate
provenance cannot establish which names were promoted.

Specimen identity is a separate question. In [Fisch et al., Table I](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113073/#T1),
three complete single genotypes identify one specimen each. Two other
single genotypes occur in multiple specimens. In particular, a host typed
only as `BoLA-DRB3*010:01` cannot establish a PBMC_OVA assignment.
Legacy readers clear the unsupported condition and preserve the stored
sample key for joins. Rebuild to regenerate sample IDs.

### Paired predictions and source memberships

From 2.181.0, [Solleder et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9051626/#sec4.3.2)
have a separate comparison table. The assay and its original restriction
remain in the MS observations. The comparison joins the paper's predicted
molecules to the individual source samples that contributed the form.

```python
from hitlist.ms_predictions import load_ms_prediction_evidence

review = load_ms_prediction_evidence(pmid=35494241)
components = review.loc[review.matches_reported_chain.fillna(False)]
listed = components.dropna(subset=["sample_prediction"])
by_sample = listed.drop_duplicates(["source_sample", "prediction_id"])
parents = listed.assay_iri.nunique()
```

For local MS observations or an existing `ms_presentation.parquet` DataFrame,
use `expand_ms_prediction_evidence(frame)` from the same module. Keep the
PMID, source, reference and assay IRIs, peptide, modifications, restriction,
MHC species and class. Existing method, evidence, outcome and cell fields are
checked when present. A conflicting source row receives no links. Archived
exports may lack the original name. The pinned bulk record supplies
`reported_mhc_name_raw`. Both functions work offline.

**Counting.** Count distinct `assay_iri` for parents. Count `prediction_id`
for paper calls, or `observation_row` with `source_sample` within this study
for distinct S2 memberships. Comparisons share those identifiers across
parents. The table is ineligible for training. No prediction changes a
genotype, experimental restriction, split or measurement count.

| Deposited component | Assays with an S3 pair | At least one listed sample | Typed only |
| --- | ---: | ---: | ---: |
| DP alpha | 397 | 320 | 77 |
| DQ alpha | 160 | 36 | 124 |

The 557 parents cover 517 forms and 710 distinct form–sample memberships.
A listed sample can be a different contributor from the IEDB source.
`cell_name` and `sample_id` describe the deposit. `source_sample` names
the paper's observation. `source_relation` compares those labels. Even
`same_name` does not select a capture arm. For `CM467` vs. `CM647`
([#1672](https://github.com/pirl-unc/hitlist/issues/1672)), `PXD012308`
SDRF rows 88–98 map individual `CM467` (`CVCL_B4UG`, exact 11-allele HLA-II
genotype match to Chong et al. 2018) to all 11 `*_CM647_*.raw` files across
both `HB298` (`LB3.1`) and `HB145` (`IVA12`); IEDB comparison rows preserve
the two spellings separately with `source_relation="name_conflict"` and do
not transfer genotypes across the label mismatch.

**Tracing a pair.** For [assay 21531059](https://www.iedb.org/assay/21531059),
[Table S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC9051626.1/mmc3.xlsx)
row 1010 gives BP455_HLA-II. [Table S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC9051626.1/mmc4.xlsx)
row 1215 predicts `HLA-DPA1*01:03/DPB1*02:01`. Both chains and the exact
predictor token appear in [Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC9051626.1/mmc2.xlsx)
row 26. The original IEDB restriction remains `HLA-DPA1*01:03`.

Each S3 call has a `prediction_raw` token and a `predicted_molecule`.
Only a `listed` comparison supplies `sample_prediction` for that S2 label.
`typed_not_listed` means the chains occur in S1 but the exact predictor
token is absent ([#1671](https://github.com/pirl-unc/hitlist/issues/1671)).
`predictor_catalog_supported` checks `prediction_raw` against the pinned
MixMHC2pred v1.2 `Alleles_list.txt` (`73ec1751`, 38 alleles — confirming all
33 S3 alleles, including `DQA1_03_01__DQB1_03_01` and
`DQA1_03_03__DQB1_03_01`, were supported in MixMHC2pred v1.2 despite omission
from S1), and `s1_grouped_token_match` flags the 26 `DPA1_01_03__DPB1_03_01`
comparisons (including 16 among the 201 paired typed-only assays) whose S1
list holds the 3-chain token `DPA1_01_03__DPA1_02_01__DPB1_03_01` without
splitting that token or promoting `sample_compatibility`. `missing_chain` means at least one required chain is
absent from that sample's typing. For 21530925 and 21530472 the DQ components
are absent from BP455. Retain the other contributors' comparisons separately.

The review matches 3,734 of 3,957 assays to the first S2 sheet by exact
base sequence and S/T/Y positions in column A, then joins S3 case-sensitively.
`source_modified_sequence` preserves S2 column O. Other modification
identities and weaker localization evidence remain separate. A matched
form without an S3 row has `no_prediction`. The 205 `base_only` and 18
`ambiguous_base` rows remain unresolved with no memberships or calls.

To reproduce the bundled review, install the curation extra and place the
three original workbooks in a local directory. Run
`python scripts/curate_ms_predictions.py 35494241 ~/.hitlist/mhc_ligand_full.csv WORKBOOKS OUTPUT`.
Use the exact inputs recorded in `hitlist/data/ms_prediction_reviews.yaml`.
The script checks all input hashes and prints the output digests.

### Discovery, validation and MS confidence

From 2.182.0, use the source memberships to recover every published form,
including those with no unique IEDB match. Each row represents one S2 form
and one contributing label. The score and probabilities describe the S2
row as a whole. Count it once, even if several labels or predictions refer
to it.

```python
from hitlist.ms_predictions import load_ms_source_memberships

discovery = load_ms_source_memberships(35494241)
validation = load_ms_source_memberships(35494241, role="validation")
keys = ["pmid", "role", "observation_row", "source_sample"]
origins = discovery[keys + ["original_pmid", "original_project",
                            "capture_scope", "instrument", "instrument_scope"]]
traced = review.merge(origins, on=keys, how="left", validate="many_to_one")
forms = discovery.drop_duplicates(["pmid", "role", "observation_row"])
```

The discovery sheet contains 3,717 forms and 4,868 memberships across
59 labels. The 559 shared forms each contribute one membership per label.
The validation sheet contains 136 forms and 159 memberships across seven
labels. Eight base sequences occur in both sheets. Keep the role in joins.

| Source | Scope of evidence |
| --- | --- |
| [Racle, PXD012308](https://www.ebi.ac.uk/pride/archive/projects/PXD012308) | 23 samples with 35 DR or pan-class-II labels. The [file inventory](https://ftp.pride.ebi.ac.uk/pride/data/archive/2019/10/PXD012308/PXD012308_community_annotated.sdrf.tsv) records antibody and instrument by arm. |
| [Abelin, MSV000083991 / PXD014293](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD014293) | 24 monoallelic labels. MAPTAC is tag affinity. Orbitrap Fusion Lumos is project metadata. |
| [Khodadoust, PXD004746](https://www.ebi.ac.uk/pride/archive/projects/PXD004746) | External validation only. Both MCL034 replicates appear in the [file map](https://ftp.pride.ebi.ac.uk/pride/data/archive/2017/03/PXD004746/Uploadedrawfilemappingtosample.txt) (`MCL034_rep1_MHC2` and `MCL034_rep2_MHC2`). S1 rows A9–A10 repeat `MCL034_rep1` with identical HLA-DR typing, so both typing links remain held (`typing_status="duplicate_label_hold"`). Fourteen reported delta scores below 10 (`6.18`–`9.80`) are flagged (`below_delta_min=True`, `delta_cutoff_status="below_stated_cutoff"`) and retained ([#1675](https://github.com/pirl-unc/hitlist/issues/1675)). |

For BP455, six files support the pan-class-II arm with [HB-145 / IVA12](https://www.atcc.org/products/hb-145)
and Q Exactive family instrumentation. The arm inventory cannot identify
the file for an individual peptide. The separate DR arms use [HB-298 / LB3.1](https://www.atcc.org/products/hb-298).
On `load_ms_source_memberships(35494241)`, `CM647_HLA-DR` (4 raw files, `LB3.1`)
and `CM647_HLA-II` (7 raw files, `IVA12`) carry
`inventory_audit_status="sdrf_individual_alias_verified"` with
`canonical_individual="CM467"` ([#1672](https://github.com/pirl-unc/hitlist/issues/1672)).
For `3947GA_HLA-DR` ([#1674](https://github.com/pirl-unc/hitlist/issues/1674)),
PRIDE `PXD012308` confirms both `20180916_QEh1_LC1_SA_JMI_HLADR_3947_GA_R01/R02.raw`
files (`HB-298` / `LB3.1`, `Q Exactive`), which the community SDRF rows 26–27
misassigned to `3869-GA_12` (`inventory_audit_status="pride_raw_verified_sdrf_misassigned"`),
and all 21 scored `3947GA_HLA-DR`-only assays match `3947_GA` DR alleles;
`3971ORA_HLA-DR` carries `inventory_audit_status="dr_only_in_reanalysis_pan_unused"`
because Solleder analyzed only its DR arm despite four unused pan-II files in
`PXD012308`. The paper's anti-FLAG reagent belongs to its binding assay.

[Solleder's reanalysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC9051626/#sec4.3.1)
used MaxQuant 1.5.5.1 with Andromeda, variable phosphorylation of S/T/Y,
methionine oxidation and protein N-terminal acetylation. The methods give
a 5% peptide FDR, score ≥40, delta score ≥10 and phosphorylation localization
>0.75. S2 column A labels the boundary as ≥0.75. All reported M values
exceed 0.75. For 21531059 the posterior error probability (`ms_pep`, J)
is 0.056611 and `ms_localization_probability` (M) is 0.77888. A PEP above
0.05 is compatible with the study's peptide FDR. Neither is a q-value.

The MS observations and new training exports carry both probabilities
and `ms_confidence_source` for 3,719 matches to the full modified sequence.
The locator `35494241:S2:discovery:1010` identifies a workbook row.
The other 15 site matches have [additional terminal acetylation](https://github.com/pirl-unc/hitlist/issues/1676)
in S2 (`Acetyl (Protein N-term)` / `_(ac)..._`, all from Abelin monoallelic
HEK293 MAPTAC samples at protein N-termini pos 1 or 2, with 0 `ACET` records
in IEDB for PMID `35494241`). Their `source_pep`,
`source_localization_probability`, `source_score`, and `source_delta_score`
remain available in the comparison with `material_match=False` and
`material_mismatch_reason="unrepresented_protein_nterm_acetylation"`, while
direct confidence transfer stays withheld. No confidence value selects a donor
or assigns a restriction. To refresh an older training DataFrame in memory, use
`hitlist.ms_predictions.attach_ms_confidence(frame)` with the same input
fields as the prediction comparison. Stored Parquet files stay unchanged.

### Patient MS detections and study targets

In [PMID 41547362](https://doi.org/10.1016/S2352-3026(25)00323-0),
[Table S1](https://ars.els-cdn.com/content/image/1-s2.0-S2352302625003230-mmc1.pdf#page=10)
identifies nine class I and three class II disease targets.
IEDB assays 28524773–28524775 retain `mhc_class_reported="I"` and the original
restriction in `reported_mhc_name_raw`. Their reviewed class is II. These
records lack exact donor restrictions and remain outside clean allele-specific
training. Regenerate any stored sample joins after upgrading from 2.179.0.

```python
from hitlist.observations import load_ms_observations
from hitlist.ms_targets import expand_ms_target_memberships, ms_acquisition_paths, target_index

sequences = [t["peptide"] for t in target_index().values() if t["pmid"] == 41547362]
observations = load_ms_observations(peptide=sequences, source="iedb")
study = observations.loc[observations.pmid.eq(41547362)]
cells = expand_ms_target_memberships(study)
detected = cells.loc[cells.detection_status.eq("detected")]
methods = ms_acquisition_paths(41547362)
```

The 12 parent observations remain distinct from the 120 selected patient
and target combinations in [Figure S3](https://ars.els-cdn.com/content/image/1-s2.0-S2352302625003230-mmc1.pdf#page=21).
The returned `figure_row` is one-based within the plot. The class specifies
the column. Count each parent once when estimating independent measurements.

| MS status | Class I | Class II |
| --- | ---: | ---: |
| Detected | 42 | 17 |
| Unmarked, MS performed | 6 | 31 |
| MS unavailable | 12 | 12 |

Unmarked and unavailable cells do not supply negative examples. Patient
selection and immune responses occupy separate columns in the original
plot. P1II and P3II have conflicting printed lengths. The reported
sequences agree with the IEDB records and inclusive coordinates.
Figure S6 includes class II length variants, so the 17 marks identify
targets without establishing an exact observed peptidoform.

The two instrument and search paths in [PXD059004](https://www.ebi.ac.uk/pride/archive/projects/PXD059004)
have class-specific FDRs. The study does not establish which path produced
each mark. Preserve study-level links and leave the PRIDE specimen IDs
separate from the patient numbers in the figure. See
[#1667](https://github.com/pirl-unc/hitlist/issues/1667).
[GSE305113](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305113)
describes separate single-cell material. It supplies no per-elution expression value.

### Antibody, matrix and readout roles

From 2.179.0 a reviewed capture applies to the reported class and species,
and where required to a specific source, material, locus or assay.
The [reviewed rules](https://github.com/pirl-unc/hitlist/blob/main/hitlist/data/ms_capture_roles.yaml)
identify the primary evidence. The acquisition registry retains the original
study inventory. Use `capture_reference` and `capture_other_roles` to audit
a decision. `capture_reported_reagent` preserves the reviewed wording and
`mhc_restriction_evidence_code` preserves the provider's original claim.

| `capture_status` | Interpretation |
| --- | --- |
| `antibody` | A supported clone is in `capture_clone`. |
| `panel` | The preparation has multiple reagents. Treat the semicolon-delimited list as an unordered set. |
| `tag_affinity` | Read `capture_tag` and `capture_matrix`. The antibody field is empty. |
| `alternatives` | `capture_alternatives` lists possible reagents. No single reagent is established. |
| `unresolved` | A reviewed study lacks a match at this level. |
| Missing | This row has no applicable review. Earlier acquisition defaults may still be present. |

For [PMID 35051231](https://pmc.ncbi.nlm.nih.gov/articles/PMC8806059/#sec021),
the class II evidence says HB145. [ATCC HB-145](https://www.atcc.org/products/hb-145)
identifies the hybridoma producing IVA12. The two identifiers remain separate
in `capture_hybridoma` and `capture_clone`. In [Figure 2a of PMID 29557506](https://link.springer.com/article/10.1007/s00401-018-1836-9/figures/2)
class II uses L243 and Tü39 together. The [sequential captures in PMID 40684438](https://pmc.ncbi.nlm.nih.gov/articles/PMC12624573/#S26)
have explicit `capture_order`. Use the observation's clone when one sample
spans several stages. The parent `ip_antibody` is blank in that case.

Count the original observation once. For [Table S7 of PMID 32387766](https://ars.els-cdn.com/content/image/1-s2.0-S0161589020300559-mmc7.xlsx),
`capture_source_cells` lists every matching FDR1 and FDR5 sheet and cell.
The 3,832 identifiers present on both FDR5 sheets keep both links. The
clone describes the deposited assay. The identity check uses the assay ID,
material, modifications and evidence code. For [PMID 32350084](https://doi.org/10.4049/jimmunol.2000192),
`capture_source_materials` preserves each named cell line, including comments
spanning EBV-LCLs and K562 constructs. Multiple names do not create new rows.

For [PXD025877](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD025877),
the project supports the class II locus-to-clone mapping. Only 30 of 193 primary
files have a [community SDRF](https://ftp.pride.ebi.ac.uk/pride/data/archive/2021/08/PXD025877/PXD025877_community_annotated.sdrf.tsv)
match. The 163 unmatched files and the lack of assay-to-file links preclude
propagating DR instrument metadata to all observations. Likewise, the
[new and reused material in PMID 31848261](https://pmc.ncbi.nlm.nih.gov/articles/PMC7000122/#sec8)
requires acquisition lineage before assigning individual protocols.

### Experiment evidence and class-level identification quality

For [Bettencourt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941960/#Sec4),
the mean peptide identification FDR at the reported PEAKS cutoff is
**1.65% for class I** and **10.37% for class II**. The sample index
reports the two class means. The combined study entry has no single FDR.
Neither mean supplies a per-assay q-value or a posterior error probability.
[Capture methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941960/#Sec15)
link W6/32 to class I and L243 to DR. The restrictions on the 97 retained
assays remain predictions.

```python
from hitlist.ms_experiments import load_ms_acquisition_files, load_ms_experiment_evidence

scores = load_ms_experiment_evidence(31908851)
all_scores = load_ms_experiment_evidence(31908851, include_excluded=True)
files = load_ms_acquisition_files(31908851)
parents = scores.assay_iri.nunique()
replicates = files.drop_duplicates(["source_name", "technical_replicate"])
```

[Tables S2 and S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC6941960.1/41541_2019_148_MOESM1_ESM.pdf#page=8)
contain 150 PEAKS score entries for 137 deposited assay IDs. The default
view keeps 109 scores for 97 parents. The short class II MS rule excludes
40 IDs with 41 scores. Two excluded rows have a [modification discrepancy](https://github.com/pirl-unc/hitlist/issues/1678).
The literal published form and IEDB modification remain separate.

- Count `assay_iri` for observations and `score_id` for score cells.
  `capture_source_cells` lists those IDs on a parent. The last number
  is the one-based score row within the physical PDF page, ignoring headings.
  `score_raw` preserves the printed PEAKS value. The five spectral examples
  in [Figure S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC6941960.1/41541_2019_148_MOESM1_ESM.pdf#page=4)
  are sequence-level evidence. Missing examples have no implied outcome.
- The parent condition is mixed. Use `sample_raw`, `replicate`, `material`
  and `cytokine_pretreatment` on each score to preserve the combinations
  reported in [Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941960/#Tab1).
  Four assay IDs span live and inactivated material. Five span both cytokine
  contexts. Avoid taking a Cartesian product of parent summaries.
- `capture_experiments` and `capture_instrument` summarize the applicable
  runs. [6477982](https://www.iedb.org/assay/6477982) spans experiments
  1 and 2, outside [PXD015646](https://www.ebi.ac.uk/pride/archive/projects/PXD015646).
  [6477979](https://www.iedb.org/assay/6477979) spans experiments 3 and 4,
  so its project coverage is partial. Only experiment 4 scores carry
  the project. Only the 56 parents with complete coverage inherit it.
- The [community SDRF](https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/05/PXD015646/PXD015646_community_annotated.sdrf.tsv)
  identifies two fractions for each of 22 source and technical replicate
  combinations. All 44 filenames match PRIDE. The treatment field is
  unavailable throughout, so the inventory has no assay or treatment join.

To reproduce the two tables, use the pinned full local IEDB CSV, supplement
and SDRF in `hitlist/data/ms_experiment_reviews.yaml`. Save the complete
PRIDE project file inventory as JSON arrays, one per page. Run from the
checkout with Poppler on the path.

```sh
python -m scripts.curate_ms_experiments 31908851 ~/.hitlist/mhc_ligand_full.csv \
    supp.pdf sdrf.tsv OUTPUT files0.json files1.json
```

### Sequential capture on pooled class II specimens

In [Srivastava et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12764431/#Sec22)
a human cohort specimen contributed both DQ and DR observations. Count
`sample_id` for pooled parents and `capture_id` for assay and stage.
A parent covering multiple stages has no single `ip_antibody`. Use
`capture_clone` and `capture_locus` on the MS facts. The observation
export also projects these to `ip_antibody` and `mhc_capture_locus`.
Capture establishes a locus. The untyped human rows remain available
as observations and do not acquire a presenting allele.

| Pooled parent | DQ first, 1a3 | DR flow-through, L243 | Mouse I-A, AG2.42.7 |
| --- | ---: | ---: | ---: |
| T1D PBMC | 1,375 | 1,916 | 0 |
| Healthy PBMC | 684 | 595 | 0 |
| NOD splenic DC | 0 | 0 | 1,150 |

The manufacturer links [H262](https://www.leinco.com/wp-content/uploads/2019/04/H262-Anti-Human-HLA-DQ-Gold.pdf)
to 1a3 and [H261](https://www.leinco.com/wp-content/uploads/2019/06/H261-Anti-Human-HLA-DR-GOLD.pdf)
to L243. The DQ evidence labels lack an ECO IRI. That field stays null.
Human pooling by cohort and time point does not resolve individual
donors, collection times or disease durations. For the mouse observations
`capture_treatments` lists the arms reported in the assay comment.
Multiple arms share one observation and absent arms are not negatives.

`assay_location_in_reference` preserves the submitted locator.
`capture_accession` and `capture_accession_pxd` identify the
[study deposit](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000096258)
(`MSV000096258` / [PXD057371](https://proteomecentral.proteomexchange.org/ui?pxid=PXD057371))
at project level. The Figure 1 locator for [29891851](https://www.iedb.org/assay/29891851)
has status `study_only`. All 1,150 mouse locators have status
`reported_conflict` with `capture_conflicting_accession` = `MSV000100384`,
`capture_conflicting_pxd` = `PXD072694`, and `capture_conflicting_reference`
pointing to [MSV000100384](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000100384),
which belongs to a separate bacterial vaccine study. Conflict reassignment
requires matching source (`iedb`), host/material (`Mus musculus` NOD splenic
dendritic cells, `H2-AA*d/AB*g7`, `AG2.42.7`), and reviewed treatment comment
support. `load_ms_acquisition_files(41315082)` exposes the SHA-256-verified
17-entry MassIVE `MSV000096258` result manifest (two combined human PBMC files
`Unanue_8249_DQ.mzTab` and `Unanue_8249_DR.mzTab`, nine mouse treatment files
across three independent DC replicate series `Wan_8321`, `Wan_8329`, and
`Wan_8333`, plus six non-IEDB-capture study files). Because individual MassIVE
`.mzTab` downloads return HTTP 429 and multiple replicate files share each
mouse treatment arm, `file_match_status` stays `project_manifest_only` and no
individual file or spectrum assignment is made.

### Class II chains and sample membership

From 2.176.0, `allele_pairing_status` describes the chains present in
`mhc_allele_set`. It is independent of `mhc_allele_set_completeness`.
Separate alpha and beta tokens do not establish a heterodimer or phase.

| Evidence | Status |
| --- | --- |
| Alpha alone | `alpha_only_ambiguous_beta` |
| Beta alone, ambiguous alpha | `beta_only_ambiguous_alpha` |
| Alpha and beta listed separately | `unpaired_alpha_beta` |
| Explicit alpha/beta pairs | `paired_alpha_beta` |
| Human DR beta with inferred monomorphic alpha | `beta_only_inferred_monomorphic_alpha` |
| Mixed evidence, such as a pair and a separate chain | `mixed_pairing` |

The observation and sample loaders and new corpus exports refresh the
old beta-only label when the allele set is available. No allele tokens,
combinations or phasing are inferred from the new labels.

For [Abelin et al.](https://pubmed.ncbi.nlm.nih.gov/31495665/), rebuild
the MS bundle with `hitlist build mhc-bundle` and export a fresh training
corpus to recover the six DR sources. Existing Parquet snapshots retain
the pooled row assignments. [Data S1](https://ars.els-cdn.com/content/image/1-s2.0-S1074761319303632-mmc2.xlsx)
links DataS1A rows 318–325 to these DataS1B columns.

| Source | Column | Capture | Retained memberships |
| --- | --- | --- | ---: |
| PBMC_RG1248 | W | tal1b5 | 451 |
| PBMC_RG1104 | X | tal1b5 | 517 |
| PBMC_RG1095 | Y | tal1b5 | 308 |
| PBMC_HDSC | Z | tal1b5 | 372 |
| Lung | AB | L243 | 3,852 |
| Spleen | AC | L243 | 2,969 |

Use `sample_id` to join `ms_presentation.parquet` to `samples.parquet`.
The original DR `assay_iri` can occur in several samples. Count distinct
assay IRIs for 5,999 parent observations. Count distinct `provenance_id`
values for 8,469 sample memberships. Each membership points to a workbook
cell in `assay_location_in_reference`. The other 54,399 MAPTAC observations
retain their own arm identifiers. The A375 column AA is outside the six
source groups. The study carries `arm_resolution=multi_arm_evidence`
because 1,865 DR identifiers occur in multiple groups. Each retained
workbook cell maps to a single `condition_id`. A frozen pooled row alone
cannot identify all of its source groups.

All six sources retain `HLA class II` as the reported restriction.
The `mhc_capture_locus` field in `samples.parquet` records the documented
`HLA-DR` capture. The candidate set carries `curated_sample_typing` and contains only DR
alleles from the source group. See `mhc_genotype` in the curated MS sample
table for the broader typing. Each PBMC `condition_reference` identifies
the shared GSE103643 average across seven profiles. It provides no
donor-specific expression evidence. Any tissue proxy in `expression_backend`
is independent of that publication reference.

A change in sample membership can rebalance other papers during export.
Use the same frozen partition assignments to compare model versions.

### Counting Peyron 2018 donor and capture evidence

[PMID 29025906](https://pubmed.ncbi.nlm.nih.gov/29025906/) has 206
retained IEDB assays. Rebuild the MS bundle and export a fresh corpus
to obtain the new memberships. The ten former `DRB1*01:07` calls came from
`host_mhc_types`. All ten report `HLA class II`. Keep the host string for
audit. Donor A's DR typing includes `DRB1*07:01` and `DRB1*14:54`. The
source does not establish a unique presenting allele.

- Count distinct `assay_iri` for parent assays. Count distinct
  `provenance_id` for individual records. Include `attributed_sample_label`
  when reusing presentation facts so separate samples survive the collapse
  of protein mappings.
- Join the facts to `samples.parquet` on `sample_id` and use `donor_ids`
  and `mhc_capture_locus` to distinguish the nine donors and 18 captures.
  The 396 assigned records cover 205 assays. Of those, 75 occur in multiple
  donors and 33 in both loci. The two counts overlap.
- Assay 3796935 remains unassigned. Its 19-residue text conflicts with
  the printed length and span of 18 on page 12. It adds one record to the
  presentation table, for 397 in total.
- `prepare_ms_training_data` accepts 327 DR memberships by default. The
  additional 69 DQ memberships retain both chains without phasing.
  `allow_unpaired_class_ii_chains=True` includes those candidates without
  constructing pairs. The conflicting record stays excluded.
- On older snapshots the selector marks the 68 reviewed host-derived
  records `capture_membership_requires_rebuild`. Use the same frozen
  partition assignments when comparing versions. Recomputing a split
  can move other studies even with the same seed.

### MHCflurry presentation / antigen-processing inputs

MHCflurry's presentation trainer expects at most six class-I alleles per sample
genotype. Pair `scorable_class_i_only=True` and `max_alleles_per_bag=6` with
`to_mhcflurry_presentation_inputs`:

```python
from hitlist import prepare_ms_training_data
from hitlist.export import generate_training_table
from hitlist.model_training import to_mhcflurry_presentation_inputs

ms = generate_training_table(
    include_evidence="ms",
    map_source_proteins=True,
    with_peptide_origin=True,
)
ms_selection = prepare_ms_training_data(
    ms,
    scorable_class_i_only=True,
    max_alleles_per_bag=6,
    min_peptide_length=8,
    max_peptide_length=15,
)
hits_df, sample_alleles = to_mhcflurry_presentation_inputs(ms_selection)
```

`hits_df` carries one row per accepted MS observation (`peptide`, `sample_id`,
`n_flank`, `c_flank`, `flank_status`, `evidence_row_id`, `provenance_id`, and
lineage columns), and `sample_alleles` maps each `sample_id` to `1..6` two-field
human class-I allele strings.

## APC, cytokine, and stimulus contrasts (`#904`, `#930`)

`build_stimulus_contrast_catalog` and `prepare_stimulus_contrast_data` (in
`hitlist.apc_contrasts`, lazily re-exported from `hitlist`) separate true
matched single-factor cytokine/stimulus contrasts (`isolated_cytokine_contrast`,
`isolated_stimulus_contrast`) from differentiation cocktails
(`differentiation_cocktail_contrast`), acute maturation cocktails on a fixed
differentiated background
(`multifactor_maturation_contrast_on_differentiated_background`), constant
cytokine backgrounds (`constant_cytokine_background_other_contrast`), unpaired
constant cocktails (`constant_cocktail_context_only`), and non-APC expanded
T-cell populations (`expansion_protocol_non_apc_context_only`, such as
IL-2/OKT3-expanded melanoma TILs in `PMID 28832583`).

- Class-pool (`sample_mhc_origin="class_pool"` / `pmid_class_pool`) and
  unattributed/mixed-population rows are never assigned a guessed treatment;
  multi-arm shared rows (`supported_condition_ids` with 2+ arms, such as shared
  subsets in `PMID 32983136`) are routed to `excluded` with
  `shared_multi_arm_requires_edge_expansion` for explicit expansion via
  `expand_condition_memberships`.
- Documented primary-source dose-unit and assay-scope conflicts in DLBCL
  (`PMID 35561310` / `PMC9327544`, `#930`) are preserved verbatim in
  `dlbcl_treatment_conflict_contract()` (`nmol/mL` is never normalized as `nM`,
  `100 ug/ml` in Supplemental Figure 10 is never silently repaired to
  `100 ng/mL`, and Figures 2–3 transcript assays stay separate from Figure 5
  peptide detection) and annotated via `dose_conflict_status` without dropping
  usable Figure 5 detection evidence.

### Drug perturbation, HLA-DM arm recovery, and Atlas prediction provenance (`#901`, `#902`, `#853`, `#855`)

- **Abelin 2019 MAPTAC Class-II ±HLA-DM (`PMID 31495665`, `#853`)**:
  Condition-resolved arms recovered directly from `DataS1B` of
  `1-s2.0-S1074761319303632-mmc2.xlsx` ship in
  `abelin_2019_maptac_class2_dm_arms.csv.gz` (`45,636` rows including `2,133`
  peptides shared across `dm-` and `dm+`, preserving complete
  `HLA-DPA1*01:03/DPB1*06:01` and `HLA-DQA1*01:02/DQB1*06:04` pairs). Use
  `prepare_hla_dm_contrast_data()` to query paired ±HLA-DM contrasts across
  both Abelin 2019 (`31495665`) and Meurer 2021 (`33025005`) while distinguishing
  no added HLA-DM co-transfection from genetic DM knockout and keeping
  single-arm DM-only studies (`37301199`) out of fabricated pairings.
- **HLA Ligand Atlas computational restriction provenance (`PMID 33858848`, `#855`)**:
  Scoped `restriction_evidence_rules` mark resolved single-allele MS rows as
  `predicted` (documenting `NetMHCpan-4.1`/`SYFPEITHI` for HLA-I and
  `NetMHCIIpan-4.0`/`MixMHC2pred` for HLA-II in
  `atlas_prediction_provenance_contract()`), while keeping multi-allele donor
  candidate sets at `unknown` and preserving `experimental` on any separately
  measured binding assay.
- **Flucloxacillin condition membership and peptide adducts (`PMID 33633747`, `#902`)**:
  `prepare_flucloxacillin_evidence_views()` separates an unmodified-only
  training subset from a modification-aware view preserving confirmed Table 1
  covalent `+453.06 Da` FLX-haptenated lysine sites (`KAAKLKEKY@K4`,
  `RTKKVGIVGKY@K4`, `TAAQITQRKW@K9`), alternative-site IEDB
  `Filler Assay - delete.` rows, and shared `Untreated; FLX-Treated` rows
  without collapsing modified and unmodified molecular forms.
- **DLBCL Tables 3 & 5 supplement reconciliation (`PMID 35561310`, `#901`)**:
  `load_dlbcl_supplement_rows()` and `reconcile_dlbcl_supplements_with_iedb()`
  recover all `10,507` Class I + `5,203` Class II worksheet rows (including
  `DB_untreated` `7` Class I + `20` Class II controls) with NetMHCpan 4.0
  `predicted` provenance, literal header variants (`lengtg`, `Query #:z`),
  same-line `IFNG` conditional comparators for `IFNG+DAC`/`IFNG+TAZ`, and
  explicit `no_public_intensity_or_replicate_export` status alongside `#925`'s
  Stopfer palbociclib reporter quantities.

## Assay preparation and biological-independence audits

Every table returned by `generate_training_table`, `qualify_binding_measurements`,
and `prepare_*` includes `#706` lineage-applicability columns via
`attach_lineage_applicability`:

- `assay_preparation`: `purified_mhc`, `cellular_mhc`, `lysate_mhc`,
  `cell_associated_ms`, `generated_cellular_consensus`, or `unknown`.
- `donor_applicability` and `specimen_applicability`:
  - `not_applicable` on unresolved `purified_mhc` binding assays (recombinant
    cell-free protein preparations have no biological donor or tissue specimen),
  - `applicable_resolved` or `applicable_unresolved` on cellular binding,
    lysate assembly, and MS elution rows,
  - `applicability_unknown` when `assay_method` leaves preparation unspecified
    or conflicting.
- `experimental_origin_applicability` and `acquisition_applicability` remain
  applicable across all preparations because recombinant protein batches,
  peptide libraries, and assay runs can still be shared across partitions.

This classification separates cell-free recombinant IC50/KD/stability assays
from cellular assays with unresolved donor/specimen lineage in
`hitlist.audit_splits` and `hitlist.training_bundle.audit_training_bundles`
without altering historical `<axis>_status` values or falsely certifying an
unreviewed partition split as `pass`. See
[Training provenance and split audits](training-provenance.md) for full bundle
rules.

## Canonical assay schemas and structured condition columns

`hitlist.schema_conventions` (`ASSAY_SCHEMA_CONVENTIONS`, `COLUMN_SYNONYM_MAP`,
`canonical_assay_columns`, `normalize_assay_frame`) defines the canonical column
names across assay families (`presentation_ms`, `binding_affinity`, `stability`,
`tcell`, `perturbation_contrast`, `bulk_proteomics`, `line_expression`) and lets
consumers normalize historical/evidence-store aliases (`peptide_sequence`,
`measurement_units`, `source_pmid`, `control_condition_id`, `treatment_dose`,
etc.) non-destructively.

- **Structured condition separation**:
  - `condition_vehicle` records solvent/carrier vehicles (`DMSO`, `PBS`, etc.),
    keeping `condition_drugs` strictly for active compounds (`none` on pure
    vehicle controls).
  - `condition_baseline_engineering` records baseline/parental genetic host
    engineering (e.g., `TAPBPR_KO`, `MAPTAC_tagged_HLA_transfection`,
    `CD74_transduced`), keeping `condition_background` strictly for intrinsic
    biological background (e.g., `ERAP1_hap10`, `TAP_deficient`).
  - `condition_dose`, `condition_dose_unit`, and `condition_duration_hours`
    record validated numeric exposure parameters on single-dose/single-duration
    arms.
- **Training-table alignment**: `prepare_ms_training_data()` propagates all
  `CONDITION_COLUMNS` alongside canonical `mhc_restriction` and
  `mhc_allele_set`, and `prepare_affinity_training_data()` /
  `prepare_stability_training_data()` expose canonical `mhc_restriction`,
  `measurement_value`, `measurement_unit`, `measurement_inequality`, and `pmid`
  on both `accepted` and `excluded` frames.
- **Reconciled positive-MS admission (`#1665`)**: `export_training_corpus()`,
  `load_ms_dataset()`, and `prepare_ms_training_data()` enforce the same
  established-outcome MS admission contract as `load_observations()` and
  `generate_observations_table()` (`hitlist.assays.annotate_assays`). Rows with
  missing or unestablished qualitative outcomes — including historical SysteMHC
  Atlas reanalysis rows (`source="systemhc_atlas"`,
  `ms_outcome_status="unestablished"`, `is_ms_observation=False`) present in
  pre-2.192.0 bundles such as `v13` — are never treated as positives by
  inference; they are withheld from `ms_presentation.parquet` and recorded under
  `unestablished_ms_outcome` in `exclusion_summary.json` (and in
  `prepare_ms_training_data().excluded`), while original outcomes, material
  labels, and contributor provenance remain intact in `other_assays.parquet` and
  `observation_contributors.parquet`.

## MS-only bundle refresh and streaming line-expression builds (`#1805`)

For MS-focused consumers on memory- or disk-constrained machines where the
registered RNA-seq expression matrices (e.g., DepMap 24Q4 transcript TPM) are
unneeded during an MS rebuild:

```bash
# 1. Publish a complete, independently hash-verifiable MS bundle without
#    materializing DepMap / GTEx / HPA / GEO line-expression tables:
hitlist build mhc-bundle --no-line-expression

# 2. (Optional, later) Materialize line_expression.parquet in a bounded-RAM
#    streaming pass without rescanning IEDB/CEDAR:
hitlist build line-expression
```

- `--no-line-expression` (`build_observations(include_line_expression=False)`)
  writes a schema-valid 0-row `line_expression.parquet` explicitly stamped with
  `omitted: true` so `latest_bundle(verify=True)` and
  `observations_cache_is_current()` succeed cleanly while
  `line_expression_index_is_current()` and
  `observations_cache_is_current(require_line_expression=True)` honestly report
  `False`.
- Both full bundle builds and `hitlist build line-expression` stream expression
  sources (including DepMap transcript matrices in 16-line batches) directly to
  ZSTD Parquet with unique-key Ensembl backfill and stream only distinct
  `(line_key, backend)` pairs into `samples.parquet`, avoiding full-table
  in-memory reloads.
