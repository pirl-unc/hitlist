# hitlist

[![Tests](https://github.com/pirl-unc/hitlist/actions/workflows/tests.yml/badge.svg)](https://github.com/pirl-unc/hitlist/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/hitlist.svg)](https://pypi.org/project/hitlist/)

A curated, harmonized, ML-training-ready dataset spanning antigen processing,
MHC binding and stability, immunopeptidomics, paired perturbation experiments,
and T-cell, NK-receptor, and TCR–pMHC recognition — built primarily from
published literature and proteomics repositories
([PRIDE](https://www.ebi.ac.uk/pride/), [MassIVE](https://massive.ucsd.edu/))
alongside [IEDB](https://www.iedb.org/), [CEDAR](https://cedar.iedb.org/),
[VDJdb](https://vdjdb.cdr3.net/), and reference proteome and expression atlases
([Ensembl](https://www.ensembl.org/), [UniProt](https://www.uniprot.org/),
[IMGT](https://www.imgt.org/), [DepMap](https://depmap.org/),
[GTEx](https://gtexportal.org/), [HPA](https://www.proteinatlas.org/),
[ENCODE](https://www.encodeproject.org/)).

Requires Python 3.11+ and pandas 3+. Hitlist uses pandas' default string dtype
without changing global pandas options. CI checks both pandas 3.0.0 and current
compatible releases.

## Hitlist v2 release API

Build a unified Parquet release (`mhc`, `proteins`, `peptide_mappings`,
`expression`, `samples`, `mhc_ms_peptides`, `bulk_ms_peptides`, `pmhc_assays`,
`processing_assays`, `receptor_assays`, and `paired_comparisons`) with
`hitlist build release --output-dir /path/to/releases/v15`, and query it
directly via `hitlist.open_release`:

```python
import hitlist

rel = hitlist.open_release("/path/to/releases/v15")
train_sids = rel.filter_sample_ids(splits=["train"], max_reference_year=2024)
ms = rel.mhc_ms_peptides(sample_ids=train_sids, primary_precursors_only=True)
pairs = rel.paired_comparisons(sample_ids=train_sids)
receptors = rel.receptor_assays(sample_ids=train_sids)
```

## Verified evidence store API

The [evidence store guide](https://github.com/pirl-unc/hitlist/blob/main/docs/evidence-store.md)
describes the source-preserving catalog, query, and recipe API across MHC,
T-cell, bulk MS, expression, source claims, and lineage:

```python
from hitlist import EvidenceStore

store = EvidenceStore.open("/path/to/verified-evidence-package")
print(store.catalog()["schema_version"])
print(store.query("arm_factor", select=["arm_id", "factor_type", "factor_value"],
                  where={"factor_type": "knockout_genes"}, limit=5).table)
print(store.query("bulk_numeric_measurement",
                  select=["measurement_id", "quantity_scale", "quantitative_value"],
                  where={"quantity_scale": "abundance_percentile"}, limit=5).table)
store.materialize("training-recipe.yaml", "/path/to/training-output")
```

The matching CLI is `hitlist evidence catalog`, `hitlist evidence query`,
`hitlist evidence materialize` and `hitlist evidence verify`. Each command takes
the same package path. Queries expose logical fields when source meaning and
grain match; every physical typed column is also accessible as `native.<column>`.
Related values require named joins, and many-valued relations remain separate
evidence rows. The catalog reports direct, related and unavailable fields,
source scope, row counts and ingest requirements. A recipe writes accepted,
excluded and ambiguous rows with counts, reasons, lineage, contributor keys
and a hash-bound manifest. It never rewrites source evidence.
The reference-augmented package adds source-backed mouse species roles and
exact peptide-to-parent alternatives while retaining every original assay and
numeric cell.

## Start here

- [MS protocol ontology](https://github.com/pirl-unc/hitlist/blob/main/docs/ms-protocol-ontology.md):
  frozen MS covariate vocabularies, acquisition paradigms, quantification-ion and DIA isolation-window axes, library provenance, post-search binding filters, and paired protocol contrasts (`SCHEMA_VERSION = 13`).
- [Original perturbation quantities](https://github.com/pirl-unc/hitlist/blob/main/docs/perturbation-quantities.md):
  same-plex treatment/control reporter signals, source-qualified contrasts and Presto admission boundaries.
- [Evidence store guide](https://github.com/pirl-unc/hitlist/blob/main/docs/evidence-store.md): catalog, grain-safe queries,
  named relationships, recipes and verification.
- [Pinned source and count audit](https://github.com/pirl-unc/hitlist/blob/main/tasks/evidence-store-results/README.md): 53
  materialized evidence types, 32 reconciled baselines and field disposition.
- [Migration history](https://github.com/pirl-unc/hitlist/blob/main/docs/evidence-catalog.md): source generations and
  scientific decisions behind the current package.
- [Purified digestion evidence](https://github.com/pirl-unc/hitlist/blob/main/docs/digestion-evidence.md):
  original MS1, acquisition, substrate and conflict relations with training admission limits.
- [Binding protocol review](https://github.com/pirl-unc/hitlist/blob/main/tasks/binding-assay-context-210-results/README.md):
  source-scoped assay conditions, explicit unknowns, and complete binding-row reconciliation.
- [Legacy 1.x README](https://github.com/pirl-unc/hitlist/blob/main/docs/legacy-1x.md): historical indexes and commands.
  Its sample-level and training-readiness descriptions were superseded by
  the verified corpus audits and should not be used as current labels.

## Breaking release

2.0.0 removes several top-level loaders, exporters and static catalog helpers.
Open a verified package through `EvidenceStore` for current evidence requests;
use the catalog to see each field's actual readiness and required assay fields.
The original source records and typed relation files remain in the verified
evidence package; older module-level APIs remain in the Python distribution
for migration and audit. Training recipes
retain candidate decisions, source contributors and unresolved context, so a
new task does not silently turn evidence into a label.

## Locating the MHC ligand MS table

Starting with Hitlist 2.50.0, new dataset generations store positive MHC
ligand MS observations in `mhc_ligand_ms_observations.parquet`. Each
generation's `.datacache-manifest.json` lists its physical file and SHA-256.
Previous dated generations use `observations.parquet`. Resolve the table
with `from hitlist.dataset import bundle_path` and
`bundle_path("ms", bundle=directory, must_exist=True)`, or use
`hitlist path ms` for the active generation. Both versions store one copy.
Readers that construct a filename directly must switch to the resolver
before opening new generations. Frozen evidence packages retain their own
versioned native partition names.

Hitlist 2.53 can register the original IEDB and CEDAR MHC export ZIPs directly.
Each archive must contain the single `mhc_ligand_full.csv` export. The builder
streams logical CSV records and stores the SHA-256 of the registered input.
This avoids staging two expanded copies of the exports for a full build.

## Querying MS observations

For Shapiro’s HAP1 study (PMID 40113210), the MS table records which peptides were
detected in each condition. From Hitlist 2.52, `curated_sample_typing` identifies
the candidate presenters from the named sample. The measured peptide restriction
remains blank. The B2M background-control detections retain empty candidate sets.

For KO/WT response magnitudes and their contributing replicates, open the
[HAP1 quantitative recipe](docs/evidence-store.md#hap1-machinery-response-recipe).
For Nanaware lymph and dendritic-cell measurements, use the
[Nanaware quantitative source and recipe](docs/nanaware-lymph.md), which preserve
charge features, preparation and acquisition provenance.

`load_observations` and `load_binding` accept the same filters and column
projections for a local bundle and a verified MHC evidence package. Pass
`package=path` or set `HITLIST_EVIDENCE_PACKAGE`. Gene queries use the
selected source's peptide mappings. Package results carry the manifest SHA-256
in `df.attrs["evidence_package_manifest_sha256"]`. To refresh the local bundle
before querying, call `ensure_observations_built(quiet=True)`.

| Query need | Observation fields |
| --- | --- |
| Peptide and assay | `peptide`, `peptide_modifications`, `has_ptm`, `assay_modality`, `ms_outcome_status`, `is_ms_observation` |
| Study and source | `pmid`, `source`, `assay_iri`, `provenance_id`, `epitope_mutation_raw` |
| MHC restriction | `mhc_class`, `mhc_species`, `mhc_restriction`, `mhc_allele_set`, `mhc_allele_provenance`, `restriction_evidence`, `serotypes`, `serotype_source`, `is_monoallelic` |
| Sample context | `source_tissue`, `cell_line_name`, `cell_type`, `disease`, `src_cancer`, `src_ex_vivo`, `src_cell_line`, `src_healthy_tissue`, `src_healthy_thymus`, `src_healthy_reproductive`, `antigen_expression_mode` |

Use `serotypes` for the ordered semicolon-delimited memberships. The loader
also serves the first membership as `serotype`. The writer retains the singular
field if any source row would lose information. Raw PTM text, reported MHC
class, host species and antigen-source species retain independent meanings.
Antigen expression mode describes the experimental sample. When a sample
index predates this field, rebuild the bundle to populate its curated modes.
Observation queries can recover the reviewed arms from older native row fields.

`find_mutant_ligands("TP53:R175H")` returns measured ligands for a requested
substitution. With no mutations, it searches host-reference mismatches seen in
cancer in at least two PMIDs and excludes peptides observed in healthy
compartments. Each row includes the wild-type sequence, flanks, one-based
protein position, zero-based peptide offset and separate mutant and wild-type
MS counts. A sequence match is a candidate origin. A CEDAR mutation claim
requires an explicit source field. In an older export without that field, an
empty claim gives no information about mutation status.

```sh
hitlist qc mutant-ligands --mutations TP53:R175H,KRAS:G12D
```


### Host protein coordinates

For bundles built with mappings in 2.51.0, `hitlist.host_flanks.load_host_protein_context(peptides, proteome_id="Homo sapiens", bundle=directory)` reads the reference sequence captured by the mapping worker. Each distinct mapped vertebrate protein is stored once in `host_protein_sequences.parquet`. The loader checks its SHA-256 and the peptide at the recorded zero-based position. It reports `reference_status`, nullable N/C terminal flags and `n_mappings`. Older generations expose their mapping coordinates and mark the sequence as unavailable.
