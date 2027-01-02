# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Canonical Arrow schemas and referential-integrity verifiers for Hitlist v2 (#1740).

Star-schema layout inside a single canonical release directory (``releases/vN/``):

- **5 reference / dimension tables** (small, pre-resolved once, integer FKs):
  1. ``mhc.parquet`` (PK: ``mhc_id: int32``)
  2. ``proteins.parquet`` (PK: ``protein_id: int32`` — content-deduplicated across releases)
  3. ``peptide_mappings.parquet`` (bridge: ``peptide`` <-> ``protein_id`` + flanks)
  4. ``expression.parquet`` (RNA TPM + bulk protein abundance keyed by ``expression_profile_id``)
  5. ``samples.parquet`` (PK: ``sample_id: int32`` — shared study/protocol/APC/split/embargo hub)

- **6 physics-scoped fact tables** sharing one identical 8-column core prefix:
  1. ``mhc_ms_peptides.parquet`` (MHC-eluted MS: presence, quant, replicates, LoD, charge, RT, 1/K0)
  2. ``bulk_ms_peptides.parquet`` (identical schema for non-MHC shotgun & synthetic MS libraries)
  3. ``pmhc_assays.parquet`` (quantitative affinity, qualitative binding, yeast display, stability)
  4. ``processing_assays.parquet`` (proteasome, TAP, ERAP, tapasin/TAPBPR, cathepsin)
  5. ``receptor_assays.parquet`` (T-cell, TCR, KIR, NKG2)
  6. ``paired_comparisons.parquet`` (paired KO/OE, DIA-vs-DDA, +/-HLA-DM, cytokine, isoform/allotype)

- **Optional audit sidecar:** ``provenance.parquet`` (not required for ML training).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq

from ..species_contexts import EFFECTOR_RECEPTOR_FAMILY_VALUES
from .ms_ontology import (
    DDA_ACQUISITION_SCHEMES as DDA_ACQUISITION_SCHEMES,
)
from .ms_ontology import (
    DIA_ACQUISITION_SCHEMES as DIA_ACQUISITION_SCHEMES,
)
from .ms_ontology import (
    MS_ACQUISITION_PARADIGM_VALUES as MS_ACQUISITION_PARADIGM_VALUES,
)
from .ms_ontology import (
    MS_ACQUISITION_SCHEME_TO_PARADIGM as MS_ACQUISITION_SCHEME_TO_PARADIGM,
)
from .ms_ontology import (
    MS_ACQUISITION_SCHEME_VALUES as MS_ACQUISITION_SCHEME_VALUES,
)
from .ms_ontology import (
    MS_ALKYLATION_STATE_VALUES as MS_ALKYLATION_STATE_VALUES,
)
from .ms_ontology import (
    MS_ALKYLATION_TIMING_VALUES as MS_ALKYLATION_TIMING_VALUES,
)
from .ms_ontology import (
    MS_ANALYZER_FAMILY_VALUES as MS_ANALYZER_FAMILY_VALUES,
)
from .ms_ontology import (
    MS_BINDING_POST_FILTER_VALUES as MS_BINDING_POST_FILTER_VALUES,
)
from .ms_ontology import (
    MS_DIA_WINDOW_TIER_VALUES as MS_DIA_WINDOW_TIER_VALUES,
)
from .ms_ontology import (
    MS_FDR_LEVEL_VALUES as MS_FDR_LEVEL_VALUES,
)
from .ms_ontology import (
    MS_FDR_TIER_VALUES as MS_FDR_TIER_VALUES,
)
from .ms_ontology import (
    MS_FRAGMENTATION_MODE_VALUES as MS_FRAGMENTATION_MODE_VALUES,
)
from .ms_ontology import (
    MS_ID_EVIDENCE_VALUES as MS_ID_EVIDENCE_VALUES,
)
from .ms_ontology import (
    MS_ION_MOBILITY_VALUES as MS_ION_MOBILITY_VALUES,
)
from .ms_ontology import (
    MS_LABELING_CHEMISTRY_VALUES as MS_LABELING_CHEMISTRY_VALUES,
)
from .ms_ontology import (
    MS_LIBRARY_PROVENANCE_VALUES as MS_LIBRARY_PROVENANCE_VALUES,
)
from .ms_ontology import (
    MS_PREP_PROTOCOL_VALUES as MS_PREP_PROTOCOL_VALUES,
)
from .ms_ontology import (
    MS_PROTOCOL_COLUMNS as MS_PROTOCOL_COLUMNS,
)
from .ms_ontology import (
    MS_QUANT_ION_SOURCE_VALUES as MS_QUANT_ION_SOURCE_VALUES,
)
from .ms_ontology import (
    MS_REDUCTION_REAGENT_VALUES as MS_REDUCTION_REAGENT_VALUES,
)
from .ms_ontology import (
    MS_RESCORING_METHOD_VALUES as MS_RESCORING_METHOD_VALUES,
)
from .ms_ontology import (
    MS_SAMPLE_FIELD_SPECS as MS_SAMPLE_FIELD_SPECS,
)
from .ms_ontology import (
    MS_SCOPE_VALUES as MS_SCOPE_VALUES,
)
from .ms_ontology import (
    MS_SEARCH_MODE_VALUES as MS_SEARCH_MODE_VALUES,
)
from .ms_ontology import (
    TARGETED_ACQUISITION_SCHEMES as TARGETED_ACQUISITION_SCHEMES,
)
from .ms_ontology import (
    acquisition_scheme_to_paradigm as acquisition_scheme_to_paradigm,
)
from .ms_ontology import (
    derive_ms_dia_window_tier as derive_ms_dia_window_tier,
)
from .ms_ontology import (
    validate_samples_ms_protocol as validate_samples_ms_protocol,
)

pc: Any = _pa_compute

FORMAT_NAME: str = "hitlist-release-v2"
ACCEPTED_FORMAT_NAMES: frozenset[str] = frozenset({FORMAT_NAME, "hitlist-release"})
SCHEMA_VERSION: int = 13

_BASE_DIMENSION_TABLES_V1_TO_V7: tuple[str, ...] = (
    "mhc.parquet",
    "proteins.parquet",
    "peptide_mappings.parquet",
    "expression.parquet",
    "samples.parquet",
)

DIMENSION_TABLES: tuple[str, ...] = (
    *_BASE_DIMENSION_TABLES_V1_TO_V7,
    "structural_registers.parquet",
)

FACT_TABLES: tuple[str, ...] = (
    "mhc_ms_peptides.parquet",
    "bulk_ms_peptides.parquet",
    "pmhc_assays.parquet",
    "processing_assays.parquet",
    "receptor_assays.parquet",
    "paired_comparisons.parquet",
)

OBSERVATION_FACT_TABLES: tuple[str, ...] = (
    "mhc_ms_peptides.parquet",
    "bulk_ms_peptides.parquet",
    "pmhc_assays.parquet",
    "processing_assays.parquet",
    "receptor_assays.parquet",
)

OPTIONAL_TABLES: tuple[str, ...] = (
    "provenance.parquet",
    "monomer_chemistry.parquet",
    "peptide_properties.parquet",
)

#: Allowed ``monomer_chemistry.kind`` values (#1790).
MONOMER_KIND_VALUES: frozenset[str] = frozenset({"amino_acid", "ptm", "ncaa"})

#: Allowed ``monomer_chemistry.smiles_scope`` values (#1790).
SMILES_SCOPE_VALUES: frozenset[str] = frozenset({"free_monomer", "substituent", "modified_residue"})

#: Allowed ``peptide_properties.topology`` values (#1790).
PEPTIDE_TOPOLOGY_VALUES: frozenset[str] = frozenset(
    {"linear", "head_to_tail_cyclic", "disulfide_cyclic", "stapled", "branched"}
)

#: Allowed ``peptide_properties.property_name`` values (#1790).
PEPTIDE_PROPERTY_NAME_VALUES: frozenset[str] = frozenset(
    {
        "irt",
        "rt_min",
        "ccs_a2",
        "inv_k0",
        "logp",
        "pampa_log_peff",
        "caco2_log_papp",
        "mdck_log_papp",
        "solubility_score",
        "aggregation_binary",
    }
)

#: Allowed ``peptide_properties.eval_regime`` values (#1790).
PEPTIDE_PROPERTY_EVAL_REGIME_VALUES: frozenset[str] = frozenset(
    {"in_distribution", "zero_shot_ptm_holdout"}
)

REQUIRED_TABLES: tuple[str, ...] = (*DIMENSION_TABLES, *FACT_TABLES)

#: Required tables in schema versions 1..4 before ``contrasts.parquet`` was renamed to
#: ``paired_comparisons.parquet`` in ``SCHEMA_VERSION = 5`` (#1778).
PRIOR_REQUIRED_TABLES_V1_TO_V4: tuple[str, ...] = (
    *_BASE_DIMENSION_TABLES_V1_TO_V7,
    *OBSERVATION_FACT_TABLES,
    "contrasts.parquet",
)

#: Required tables in schema versions 5..7 before ``structural_registers.parquet`` was added
#: in ``SCHEMA_VERSION = 8`` (#1795).
PRIOR_REQUIRED_TABLES_V5_TO_V7: tuple[str, ...] = (
    *_BASE_DIMENSION_TABLES_V1_TO_V7,
    *FACT_TABLES,
)

SPLIT_VALUES: frozenset[str] = frozenset({"train", "validation", "test"})

ALLELE_SET_COMPLETENESS_VALUES: frozenset[str] = frozenset(
    {"complete", "pooled_or_over_diploid", "partial_subset", "untyped", ""}
)

TYPING_RESOLUTION_VALUES: frozenset[str] = frozenset(
    {"single_allele", "multi_allele", "locus_only", "serotype_only", "class_only", ""}
)

#: Strict antigen processing and MHC-loading pathway vocabulary (#1786).
PROCESSING_PATHWAY_VALUES: frozenset[str] = frozenset(
    {
        "endogenous_mhc_presentation",
        "whole_antigen_uptake",
        "exogenous_peptide_loading",
        "cell_free_pmhc_loading",
        "preformed_pmhc",
        "covalent_sct_display",
        "cell_free_proteasome_digest",
        "intracellular_proteasome_mapp",
        "purified_tap_transport",
        "cell_free_erap_digest",
        "tapbpr_bound_intermediate",
        "allele_chaperone_dependence",
        "cell_free_endolysosomal_proteolysis",
        "cell_free_reconstituted_class2",
        "none_non_mhc",
        "unknown",
        "",
    }
)

#: Physical assay preparation systems (#1786).
ASSAY_PREPARATION_VALUES: frozenset[str] = frozenset(
    {"cellular", "purified", "cell_free", "lysate", "yeast_display", "phage_display", "unknown", ""}
)

#: Antigen/pMHC delivery format to the effector or MHC assay (#1786, #1883).
DELIVERY_MODE_VALUES: frozenset[str] = frozenset(
    {
        "endogenous",
        "exogenous_peptide",
        "whole_protein_or_organism",
        "preformed_pmhc_multimer",
        "recombinant_pmhc",
        "single_chain_trimer",
        "synthetic_peptide_library",
        "other",
        "unknown",
        "",
    }
)

#: Canonical ``samples.specimen_context`` tags (#1883).
SPECIMEN_CONTEXT_VALUES: frozenset[str] = frozenset(
    {
        "cancer",
        "adjacent_to_tumor",
        "healthy_tissue",
        "healthy_thymus",
        "healthy_reproductive",
        "cell_line",
        "ebv_lcl",
        "ex_vivo",
        "activated_apc",
    }
)

#: Canonical ``receptor_assays.receptor_family`` vocabulary (#1128, #1883).
RECEPTOR_FAMILY_VALUES: frozenset[str] = frozenset((*EFFECTOR_RECEPTOR_FAMILY_VALUES, "tcr", "nk"))

#: Strict MHC coreceptor vocabulary (never primary NK receptors like KIR or NKG2/CD94, #1786).
CORECEPTOR_VALUES: frozenset[str] = frozenset({"CD8", "CD4", ""})

#: Canonical self/foreign immunological antigen-origin taxonomy (#1711, #1786).
ANTIGEN_ORIGIN_VALUES: frozenset[str] = frozenset(
    {
        "host_self",
        "somatic_neoantigen",
        "viral",
        "bacterial",
        "fungal",
        "parasitic_or_protozoan",
        "synthetic",
        "other_foreign",
        "unknown",
        "",
    }
)

#: Sequence provenance for ``receptor_assays.tcr_alpha`` / ``tcr_beta`` (#1781, #722).
TCR_SEQUENCE_PROVENANCE_VALUES: frozenset[str] = frozenset(
    {
        "experimentally_observed_full_length",
        "reconstructed_from_vj_cdr3",
        "cdr3_vj_only",
        "missing",
    }
)

#: Biological/experimental origin of the effector receptor/TCR clone (#1781, #1786).
RECEPTOR_ORIGIN_VALUES: frozenset[str] = frozenset(
    {
        "polyclonal_repertoire",
        "tcr_clone_or_transduced",
        "endogenous_single_cell_paired",
        "endogenous_clone_or_bulk_paired",
        "fixed_chain_library",
        "phage_display_library",
        "yeast_display_library",
        "engineered_receptor_cell_line",
        "unspecified",
    }
)

#: Exact biophysical pMHC presentation format seen by the receptor (#1781, #1786).
PMHC_PRESENTATION_FORMAT_VALUES: frozenset[str] = frozenset(
    {
        "endogenous_cellular_pmhc",
        "pulsed_cellular_pmhc",
        "whole_antigen_cellular_pmhc",
        "pmhc_monomer",
        "pmhc_tetramer",
        "pmhc_dextramer",
        "pmhc_barcoded_multimer_pool",
        "pmhc_multimer_other",
        "immobilized_recombinant_pmhc",
        "yeast_sct_pmhc",
        "structural_complex",
        "unspecified",
    }
)

#: Highest-tier independent confirmation assay beyond primary identification (#1781, #1786).
VERIFICATION_ASSAY_VALUES: frozenset[str] = frozenset(
    {
        "structural_pdb",
        "direct_biophysical",
        "functional_endogenous_targets",
        "functional_pulsed_targets",
        "multimer_restain",
        "none",
    }
)

#: Ordinal source-database curation confidence rubrics (distinct from MS FDR, #1781, #1786).
CURATION_CONFIDENCE_TIER_VALUES: frozenset[str] = frozenset(
    {"vdjdb_score_0", "vdjdb_score_1", "vdjdb_score_2", "vdjdb_score_3", ""}
)

EXPRESSION_MODALITY_VALUES: frozenset[str] = frozenset(
    {
        "rna_gene",
        "rna_transcript",
        "translation_efficiency",
        "protein_synthesis_rate",
        "bulk_protein",
    }
)

#: Canonical biophysical quantity categories across OpenVax / PIRL-UNC (#1802).
BIOPHYSICAL_QUANTITY_VALUES: frozenset[str] = frozenset(
    {
        "mrna_abundance",
        "translation_efficiency",
        "protein_synthesis_rate",
        "protein_abundance",
    }
)

#: Canonical mRNA abundance column names (linear TPM >= 0, #1802).
MRNA_ABUNDANCE_COLUMNS: tuple[str, ...] = (
    "tpm",
    "gene_tpm",
    "transcript_tpm",
    "peptide_tpm",
    "alt_tpm",
)

#: Canonical nascent protein synthesis rate column names (turnover-free, #1802).
PROTEIN_SYNTHESIS_RATE_COLUMNS: tuple[str, ...] = (
    "protein_synthesis_rate",
    "alt_protein_synthesis_rate",
    "relative_protein_synthesis_rate",
)

#: Canonical steady-state MS proteomics column names (includes degradation/half-life, #1802).
PROTEIN_ABUNDANCE_COLUMNS: tuple[str, ...] = (
    "protein_abundance",
    "protein_log2_intensity",
    "protein_ppm",
    "protein_abundance_percentile",
    "protein_abundance_log2_normalized",
)

#: Allowed ``samples.mhc_class`` values (strictly canonicalized in ``SCHEMA_VERSION = 7``).
MHC_CLASS_VALUES: frozenset[str] = frozenset({"I", "II", "nonclassical", "mixed", ""})

#: Allowed ``samples.source_tissue`` anatomical tissue categories (``SCHEMA_VERSION = 7``).
ANATOMICAL_TISSUE_VALUES: frozenset[str] = frozenset(
    {
        "blood",
        "pbmc",
        "lymph_node",
        "spleen",
        "bone_marrow",
        "thymus",
        "tonsil",
        "bursa_of_fabricius",
        "mixed_lymphoid",
        "skin",
        "colon",
        "small_intestine",
        "esophagus",
        "stomach",
        "gallbladder",
        "liver",
        "pancreas",
        "tongue",
        "oral_mucosa",
        "salivary_gland",
        "lung",
        "trachea",
        "bronchoalveolar_lavage",
        "kidney",
        "bladder",
        "brain",
        "cerebellum",
        "spinal_cord",
        "peripheral_nerve",
        "adrenal_gland",
        "thyroid",
        "pituitary",
        "heart",
        "vascular",
        "skeletal_muscle",
        "bone_connective",
        "adipose",
        "breast",
        "ovary",
        "uterus",
        "cervix",
        "prostate",
        "testis",
        "placenta",
        "embryo",
        "plasma",
        "effusion_fluid",
        "csf",
        "cell_line_mixture",
        "other",
        "",
    }
)

#: Allowed ``samples.organ_system`` coarse anatomical systems (``SCHEMA_VERSION = 7``).
ORGAN_SYSTEM_VALUES: frozenset[str] = frozenset(
    {
        "hematopoietic_immune",
        "skin_integument",
        "gastrointestinal",
        "hepatobiliary",
        "respiratory",
        "nervous_cns",
        "nervous_pns",
        "renal_urinary",
        "endocrine",
        "cardiovascular",
        "musculoskeletal",
        "reproductive_female",
        "reproductive_male",
        "systemic_fluid",
        "mixed_or_other",
        "",
    }
)

#: Allowed ``samples.disease_category`` values (``SCHEMA_VERSION = 7``).
DISEASE_CATEGORY_VALUES: frozenset[str] = frozenset(
    {
        "healthy",
        "cancer",
        "infectious_viral",
        "infectious_bacterial",
        "infectious_fungal",
        "infectious_parasitic",
        "infectious_other",
        "autoimmune",
        "allergy",
        "transplant_or_graft",
        "metabolic_or_inflammatory",
        "other",
        "",
    }
)

#: Allowed ``samples.perturbation_mode`` values (``SCHEMA_VERSION = 7``).
PERTURBATION_MODE_VALUES: frozenset[str] = frozenset(
    {
        "none",
        "knockout",
        "knockdown",
        "overexpression",
        "cytokine",
        "inhibitor",
        "drug",
        "infection_or_antigen_pulse",
        "allotype_variant",
        "transfection",
        "other",
        "",
    }
)

#: Allowed ``samples.digestion_enzyme`` values (``SCHEMA_VERSION = 7``).
DIGESTION_ENZYME_VALUES: frozenset[str] = frozenset(
    {"trypsin", "chymotrypsin", "gluc", "lysc", "lysn", "aspn", "none", ""}
)

#: Allowed ``samples.assay_mechanism`` values (``SCHEMA_VERSION = 7``).
ASSAY_MECHANISM_VALUES: frozenset[str] = frozenset(
    {
        "mass_spectrometry",
        "elispot",
        "elisa",
        "ics",
        "multimer_binding",
        "multimer_sort",
        "proliferation_assay",
        "cytotoxicity_assay",
        "in_vivo_challenge",
        "in_vivo_skin_test",
        "direct_biophysical_binding",
        "competitive_binding",
        "peptide_microarray",
        "yeast_display_sort",
        "phage_display_panning",
        "proteasome_digest",
        "endolysosomal_digest",
        "erap_digest",
        "tap_transport",
        "chaperone_exchange",
        "functional_target_assay",
        "structural_determination",
        "reporter_assay",
        "flow_cytometry",
        "rna_dna_detection",
        "other",
        "unknown",
        "",
    }
)

#: Allowed ``samples.assay_detector`` values (``SCHEMA_VERSION = 7``).
ASSAY_DETECTOR_VALUES: frozenset[str] = frozenset(
    {
        "lc_ms_ms",
        "maldi_ms",
        "ifng_release",
        "il2_release",
        "tnf_release",
        "th2_cytokine_release",
        "il10_release",
        "il17_release",
        "chemokine_or_other_cytokine",
        "proliferation",
        "cytotoxicity_or_degranulation",
        "tcell_activation_or_reporter",
        "in_vivo_disease_or_burden",
        "flow_cytometry",
        "barcoded_multimer_sequencing",
        "fluorescence_or_luminescence",
        "radiometric",
        "spr_bli_itc",
        "x_ray_or_cryoem",
        "edman_degradation",
        "coelution",
        "phage_sequencing",
        "yeast_sequencing",
        "nucleic_acid_sequencing",
        "qualitative_binding",
        "other",
        "unknown",
        "",
    }
)

#: Allowed RNA ``expression.quantity_type`` units (#1778, #1802).
RNA_EXPRESSION_QUANTITY_TYPES: frozenset[str] = frozenset(
    {
        "tpm",
        "ptpm",
        "ntpm",
        "sc_ntpm",
        "sc_cpm",
        "fpkm",
        "cpm",
        "raw_counts",
        "normalized_counts",
    }
)

#: Allowed per-transcript translation efficiency / rate ``quantity_type`` units (#1802).
#: Explicit scale prefixes are mandatory — abbreviated ``te`` names are rejected.
TRANSLATION_EFFICIENCY_QUANTITY_TYPES: frozenset[str] = frozenset(
    {
        "ln_translation_efficiency_residual",
        "ln_translation_efficiency",
        "log2_translation_efficiency",
        "translation_rate",
        "linear_mean_ribosome_load",
    }
)

#: Allowed turnover-free nascent protein synthesis rate ``quantity_type`` units (#1802).
PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES: frozenset[str] = frozenset(
    {
        "protein_synthesis_rate",
        "relative_protein_synthesis_rate",
    }
)

#: Allowed steady-state MS proteomics ``quantity_type`` units (#1802).
PROTEIN_ABUNDANCE_QUANTITY_TYPES: frozenset[str] = frozenset(
    {
        "protein_abundance",
        "protein_log2_intensity",
        "protein_abundance_log2_normalized",
        "protein_ppm",
    }
)

#: Strict modality -> allowed ``quantity_type`` mapping (#1802).
EXPRESSION_MODALITY_ALLOWED_QUANTITY_TYPES: dict[str, frozenset[str]] = {
    "rna_gene": RNA_EXPRESSION_QUANTITY_TYPES,
    "rna_transcript": RNA_EXPRESSION_QUANTITY_TYPES,
    "translation_efficiency": TRANSLATION_EFFICIENCY_QUANTITY_TYPES,
    "protein_synthesis_rate": PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES,
    "bulk_protein": PROTEIN_ABUNDANCE_QUANTITY_TYPES,
}

#: Linear non-negative ``expression.value`` quantity types (rejecting values < 0, #1802).
_NONNEGATIVE_VALUE_QUANTITY_TYPES: frozenset[str] = frozenset(
    {
        "translation_rate",
        "linear_mean_ribosome_load",
        "protein_synthesis_rate",
        "relative_protein_synthesis_rate",
        "protein_abundance",
        "protein_ppm",
    }
)

#: Allowed ``expression.quantity_type`` units (``SCHEMA_VERSION >= 7``, extended in #1802).
EXPRESSION_QUANTITY_TYPE_VALUES: frozenset[str] = (
    RNA_EXPRESSION_QUANTITY_TYPES
    | TRANSLATION_EFFICIENCY_QUANTITY_TYPES
    | PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES
    | PROTEIN_ABUNDANCE_QUANTITY_TYPES
)

#: Allowed ``samples.expression_backend`` values (#1778).
#: Paired with ``samples.expression_match_tier`` (``0`` = same-study/same-specimen paired RNA-seq,
#: ``1`` = exact cell line, ``2`` = parental/engineered/perturbed baseline, ``3`` = line-family
#: proxy, ``4`` = cancer-type surrogate, ``5`` = healthy tissue median, ``6`` = unlinked ``"none"``).
EXPRESSION_BACKEND_VALUES: frozenset[str] = frozenset(
    {
        "study_rnaseq",
        "depmap_rna",
        "packaged_rnaseq",
        "hpa_cell_line",
        "encode_rnaseq",
        "gtex_rnaseq",
        "hpa_tissue",
        "reference_rnaseq",
        "mouse_rnaseq",
        "pirlygenes",
        "bulk_protein",
        "none",
    }
)

#: Backends whose indexed profiles are strictly human (``Homo sapiens``) (#1778).
HUMAN_ONLY_EXPRESSION_BACKENDS: frozenset[str] = frozenset(
    {
        "depmap_rna",
        "packaged_rnaseq",
        "hpa_cell_line",
        "encode_rnaseq",
        "gtex_rnaseq",
        "hpa_tissue",
        "pirlygenes",
        "bulk_protein",
    }
)

#: Canonical ``paired_comparisons.comparison_type`` values (#1783, #1786).
#:
#: Note on ``dm_editing_kinetics`` (direct biophysical pMHC +HLA-DM vs intrinsic
#: -HLA-DM kinetic/affinity ratios, #1783):
#: - Arm A (``sample_id_a``, ``obs_id_a``, ``value_a``) is always ``+HLA-DM``.
#: - Arm B (``sample_id_b``, ``obs_id_b``, ``value_b``) is always intrinsic (``-HLA-DM``).
#: - ``delta_value`` and ``target_log2_fc`` report ``log2(value_a / value_b)`` under
#:   ``delta_unit = f"log2_{endpoint}_ratio"`` (e.g. ``A=2, B=8 -> -2.0``; ``A=8, B=2 -> +2.0``).
COMPARISON_TYPE_VALUES: frozenset[str] = frozenset(
    {
        "apc_perturbation",
        "dia_vs_dda",
        "dia_search_mode",
        "dm_editing",
        "dm_editing_kinetics",
        "cytokine_stimulation",
        "proteasome_isoform",
        "erap_allotype",
        "elution_or_compartment",
    }
)

FC_CENSOR_STATUS_VALUES: frozenset[str] = frozenset(
    {"exact", "left_censored", "right_censored", "both_missing"}
)

# ── 5 Reference / Dimension Table Schemas ────────────────────────────────────

MHC_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("mhc_id", pa.int32(), nullable=False),
        pa.field("canonical_allele", pa.string(), nullable=False),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("gene", pa.string(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("species_category", pa.string(), nullable=False),
        pa.field("is_mutant", pa.bool_(), nullable=False),
        pa.field("groove1", pa.string(), nullable=False),
        pa.field("groove2", pa.string(), nullable=False),
        pa.field("stalk1", pa.string(), nullable=False),
        pa.field("stalk2", pa.string(), nullable=False),
        pa.field("binding_groove", pa.string(), nullable=False),
        pa.field("groove_surface", pa.string(), nullable=False),
        pa.field("aliases", pa.string(), nullable=False),
    ]
)

PROTEINS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("protein_id", pa.int32(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("sequence_sha256", pa.string(), nullable=False),
        pa.field("sequence_length", pa.int32(), nullable=False),
        pa.field("canonical_accession", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("gene_biotype", pa.string(), nullable=False),
        pa.field("transcript_id", pa.string(), nullable=False),
        pa.field("transcript_ids", pa.list_(pa.string()), nullable=False),
        pa.field("is_canonical_transcript", pa.bool_(), nullable=False),
        pa.field("source_releases", pa.list_(pa.string()), nullable=False),
        pa.field("is_default_background", pa.bool_(), nullable=False),
        pa.field("subcellular_localization", pa.string(), nullable=False),
        pa.field("primary_subcellular_localization", pa.string(), nullable=False),
    ]
)

PEPTIDE_MAPPINGS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("protein_id", pa.int32(), nullable=False),
        pa.field("start_pos", pa.int32(), nullable=False),
        pa.field("n_flank", pa.string(), nullable=False),
        pa.field("c_flank", pa.string(), nullable=False),
        pa.field("n_terminus", pa.bool_(), nullable=False),
        pa.field("c_terminus", pa.bool_(), nullable=False),
        pa.field("is_primary", pa.bool_(), nullable=False),
    ]
)

EXPRESSION_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("expression_profile_id", pa.string(), nullable=False),
        pa.field("modality", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("quantity_type", pa.string(), nullable=False),
        pa.field("gene_id", pa.string(), nullable=False),
        pa.field("gene_name", pa.string(), nullable=False),
        pa.field("transcript_id", pa.string(), nullable=False),
        pa.field("protein_accession", pa.string(), nullable=False),
        pa.field("value", pa.float32(), nullable=True),
        pa.field("tpm", pa.float32(), nullable=True),
        pa.field("log2_tpm", pa.float32(), nullable=True),
        pa.field("protein_log2_intensity", pa.float32(), nullable=True),
        pa.field("protein_ppm", pa.float32(), nullable=True),
    ]
)

SAMPLES_SCHEMA: pa.Schema = pa.schema(
    [
        # Identity, study, embargo & splits
        pa.field("sample_id", pa.int32(), nullable=False),
        pa.field("sample_key", pa.string(), nullable=False),
        pa.field("study_id", pa.string(), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("pmid", pa.int64(), nullable=True),
        pa.field("reference_year", pa.int32(), nullable=True),
        pa.field("benchmark_partition", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("unseen_study_val", pa.bool_(), nullable=False),
        # Biology & expression profile FK
        pa.field("species_apc", pa.string(), nullable=False),
        pa.field("species_mhc", pa.string(), nullable=False),
        pa.field("species_antigen", pa.string(), nullable=False),
        pa.field("cell_line_name", pa.string(), nullable=False),
        pa.field("source_tissue", pa.string(), nullable=False),
        pa.field("organ_system", pa.string(), nullable=False),
        pa.field("disease", pa.string(), nullable=False),
        pa.field("disease_category", pa.string(), nullable=False),
        pa.field("expression_profile_id", pa.string(), nullable=False),
        pa.field("expression_match_tier", pa.int8(), nullable=False),
        pa.field("expression_backend", pa.string(), nullable=False),
        pa.field("bulk_protein_profile_id", pa.string(), nullable=False),
        # Host/APC MHC genotype & typing provenance (#1773)
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("mhc_resolution_status", pa.string(), nullable=False),
        pa.field("is_monoallelic", pa.bool_(), nullable=False),
        pa.field("has_predicted_restriction", pa.bool_(), nullable=False),
        pa.field("mhc_allele_set_completeness", pa.string(), nullable=False),
        pa.field("mhc_typing_resolution", pa.string(), nullable=False),
        pa.field("allele_pairing_status", pa.string(), nullable=False),
        pa.field("mhc_capture_locus", pa.string(), nullable=False),
        pa.field("capture_clone", pa.string(), nullable=False),
        pa.field("fdr_tier", pa.string(), nullable=False),
        pa.field("fdr_level", pa.string(), nullable=False),
        pa.field("specimen_context", pa.list_(pa.string()), nullable=False),
        # APC machinery & perturbation
        pa.field("processing_pathway", pa.string(), nullable=False),
        pa.field("active_machinery", pa.string(), nullable=False),
        pa.field("absent_machinery", pa.string(), nullable=False),
        pa.field("cytokines", pa.string(), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("perturbation_mode", pa.string(), nullable=False),
        # Orthogonal MS protocol ontology + canonical protease (#1881, SCHEMA_VERSION = 13)
        pa.field("ms_scope", pa.string(), nullable=False),
        pa.field("ms_acquisition_scheme", pa.string(), nullable=False),
        pa.field("ms_acquisition_paradigm", pa.string(), nullable=False),
        pa.field("ms_analyzer_family", pa.string(), nullable=False),
        pa.field("ms_ion_mobility", pa.string(), nullable=False),
        pa.field("ms_fragmentation_mode", pa.string(), nullable=False),
        pa.field("ms_alkylation_state", pa.string(), nullable=False),
        pa.field("ms_reduction_reagent", pa.string(), nullable=False),
        pa.field("ms_alkylation_timing", pa.string(), nullable=False),
        pa.field("ms_labeling_chemistry", pa.string(), nullable=False),
        pa.field("ms_prep_protocol", pa.string(), nullable=False),
        pa.field("ms_search_mode", pa.string(), nullable=False),
        pa.field("ms_rescoring_method", pa.string(), nullable=False),
        pa.field("ms_id_evidence", pa.string(), nullable=False),
        pa.field("ms_quant_ion_source", pa.string(), nullable=False),
        pa.field("ms_dia_window_tier", pa.string(), nullable=False),
        pa.field("ms_dia_window_width_th", pa.float32(), nullable=True),
        pa.field("ms_library_provenance", pa.string(), nullable=False),
        pa.field("ms_binding_post_filter", pa.string(), nullable=False),
        pa.field("digestion_enzyme", pa.string(), nullable=False),
        # Physical assay context
        pa.field("assay_preparation", pa.string(), nullable=False),
        pa.field("assay_mechanism", pa.string(), nullable=False),
        pa.field("assay_detector", pa.string(), nullable=False),
        pa.field("delivery_mode", pa.string(), nullable=False),
        pa.field("temperature_c", pa.float32(), nullable=True),
        pa.field("ph", pa.float32(), nullable=True),
        pa.field("incubation_time_min", pa.float32(), nullable=True),
    ]
)

# ── Shared 8-column Core Prefix on All 5 Primary Observation Fact Tables ─────

_COMMON_OBS_FIELDS: tuple[pa.Field, ...] = (
    pa.field("obs_id", pa.int64(), nullable=False),
    pa.field("sample_id", pa.int32(), nullable=False),
    pa.field("peptide", pa.string(), nullable=False),
    pa.field("peptide_proforma", pa.string(), nullable=False),
    pa.field("wt_peptide", pa.string(), nullable=False),
    # Nullable override: null => inherit samples.mhc_ids[sample_id].
    pa.field("mhc_ids", pa.list_(pa.int32()), nullable=True),
    pa.field("source_record_id", pa.string(), nullable=False),
    pa.field("training_set_overlap", pa.list_(pa.string()), nullable=False),
)

#: MS observation eligibility statuses that represent rejected records, technical standards,
#: controls, or pre-aggregated differential summaries rather than primary biological observations
#: (#1854, pirl-unc/presto#299). Consumers training elution/processing models should exclude
#: these roles unless specifically evaluating controls or summaries.
NON_TRAINING_MS_ELIGIBILITY_STATUSES: frozenset[str] = frozenset(
    {
        "reverse_decoy_flagged",
        "contaminant_flagged",
        "excluded_batch_per_author_legend",
        "exceeds_methods_pep_0_1",
        "unresolved_header_alias",
        "background_control",
        "calibration_standard",
        "technical_standard_irt",
        "differential_summary",
        "source_evidence_not_training_admitted",
    }
)

#: Identical schema shared by ``mhc_ms_peptides.parquet`` and ``bulk_ms_peptides.parquet``.
MS_PEPTIDES_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("is_primary_precursor", pa.bool_(), nullable=False),
        pa.field("detected", pa.bool_(), nullable=False),
        pa.field("is_predicted_restriction", pa.bool_(), nullable=False),
        pa.field("is_potential_contaminant", pa.bool_(), nullable=False),
        pa.field("ms_id_evidence", pa.string(), nullable=False),
        pa.field("ms_confidence_tier", pa.string(), nullable=False),
        pa.field("n_psms", pa.int32(), nullable=True),
        pa.field("qvalue", pa.float32(), nullable=True),
        pa.field("pep", pa.float32(), nullable=True),
        pa.field("n_replicates_detected", pa.int16(), nullable=True),
        pa.field("n_replicates_total", pa.int16(), nullable=True),
        pa.field("intensity", pa.float64(), nullable=True),
        pa.field("intensity_unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
        pa.field("lod_basis", pa.string(), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        pa.field("retention_time_min", pa.float32(), nullable=True),
        pa.field("irt", pa.float32(), nullable=True),
        pa.field("irt_predicted", pa.float32(), nullable=True),
        pa.field("ion_mobility_inv_k0", pa.float32(), nullable=True),
        pa.field("ccs_a2", pa.float32(), nullable=True),
        # Schema 12 (#1853, #1854, #1855): preserve per-record eligibility, upstream
        # measurement identity, analytical pool, evidence provenance, and protein-group analyte key.
        pa.field("source_measurement_id", pa.string(), nullable=False),
        pa.field("measured_pool", pa.string(), nullable=False),
        pa.field("eligibility_status", pa.string(), nullable=False),
        pa.field("quant_evidence_type", pa.string(), nullable=False),
        pa.field("quantity_kind", pa.string(), nullable=False),
        pa.field("protein_group_id", pa.string(), nullable=False),
    ]
)

#: Canonical ``pmhc_assays.qualifier_provenance`` labels (#1814, #1837, SCHEMA_VERSION >= 10).
#: Distinguishes genuinely reported exact/inequality operators from source-reviewed
#: bounds/intervals, source-transform clamps, and omitted interior operators.
QUALIFIER_PROVENANCE_VALUES: frozenset[str] = frozenset(
    {
        "reported_exact",
        "reported_inequality",
        "reported_in_source_table",
        "unreported_in_source_table",
        "source_reviewed_operator",
        "source_reviewed_interval",
        "conflict_unresolved",
        "source_transform_omits_operator",
        "log50k_floor_clamped_ge_50000nm",
        "log50k_ceiling_clamped_le_1nm",
        "unknown",
    }
)

#: Canonical ``pmhc_assays.measurement_relation`` semantics (#1837, #1838, SCHEMA_VERSION = 11).
MEASUREMENT_RELATION_VALUES: frozenset[str] = frozenset(
    {
        "exact",
        "upper_bound",
        "lower_bound",
        "interval",
        "ordinal",
        "unreported",
        "conflict",
        "unavailable",
    }
)

#: Canonical ``pmhc_assays.operator_review_status`` values (#1837, #1392, SCHEMA_VERSION = 11).
OPERATOR_REVIEW_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "reviewed",
        "provider_only",
        "control",
        "conflict",
        "comparison_mismatch",
        "unreviewed",
    }
)

#: Allowed ``pmhc_assays.qualifier`` tokens (#1837, SCHEMA_VERSION = 11).
PMHC_QUALIFIER_VALUES: frozenset[str] = frozenset(
    {"", "=", "<", "<=", ">", ">=", "interval", "ordinal"}
)

PMHC_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
        pa.field("unit_review_status", pa.string(), nullable=False),
        pa.field("qualifier_provenance", pa.string(), nullable=True),
        # Schema 11 (#1837, #1838): explicit relation, two-sided bounds, inclusivity,
        # submitted raw value/operator, provider vs reviewed provenance, and source category.
        pa.field("measurement_relation", pa.string(), nullable=False),
        pa.field("value_lower", pa.float64(), nullable=True),
        pa.field("value_upper", pa.float64(), nullable=True),
        pa.field("lower_inclusive", pa.bool_(), nullable=True),
        pa.field("upper_inclusive", pa.bool_(), nullable=True),
        pa.field("raw_value", pa.float64(), nullable=True),
        pa.field("raw_qualifier", pa.string(), nullable=False),
        pa.field("provider_qualifier", pa.string(), nullable=False),
        pa.field("operator_review_status", pa.string(), nullable=False),
        pa.field("operator_review_revision", pa.string(), nullable=False),
        pa.field("operator_evidence", pa.string(), nullable=False),
        pa.field("source_category", pa.string(), nullable=False),
        # Schema 11 (#1839): reference-level provenance independent of sample identity
        # and optional source-reviewed protocol key from binding_assay_protocol_registry.json.
        pa.field("source_reference_id", pa.string(), nullable=False),
        pa.field("protocol_id", pa.string(), nullable=False),
    ]
)

PROCESSING_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("processing_stage", pa.string(), nullable=False),
        pa.field("substrate_protein_id", pa.int32(), nullable=True),
        pa.field("precursor_peptide", pa.string(), nullable=False),
        pa.field("cleavage_site", pa.int16(), nullable=True),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("is_below_lod", pa.bool_(), nullable=False),
        pa.field("lod_value", pa.float64(), nullable=True),
    ]
)

RECEPTOR_ASSAYS_SCHEMA: pa.Schema = pa.schema(
    [
        *_COMMON_OBS_FIELDS,
        pa.field("receptor_family", pa.string(), nullable=False),
        pa.field("coreceptor", pa.string(), nullable=False),
        pa.field("receptor_gene", pa.string(), nullable=False),
        pa.field("assay_family", pa.string(), nullable=False),
        pa.field("in_vivo_exposure", pa.string(), nullable=False),
        pa.field("apc_context", pa.string(), nullable=False),
        pa.field("antigen_origin", pa.string(), nullable=False),
        pa.field("effector_tcr_name", pa.string(), nullable=False),
        pa.field("tcr_alpha", pa.string(), nullable=False),
        pa.field("tcr_beta", pa.string(), nullable=False),
        pa.field("tcr_cdr3_alpha", pa.string(), nullable=False),
        pa.field("tcr_cdr3_beta", pa.string(), nullable=False),
        pa.field("tcr_sequence_provenance", pa.string(), nullable=False),
        pa.field("receptor_origin", pa.string(), nullable=False),
        pa.field("pmhc_presentation_format", pa.string(), nullable=False),
        pa.field("verification_assay", pa.string(), nullable=False),
        pa.field("curation_confidence_tier", pa.string(), nullable=False),
        pa.field("evidence_criteria", pa.list_(pa.string()), nullable=False),
        pa.field("clonal_frequency", pa.float32(), nullable=True),
        pa.field("host_mhc_genotype", pa.string(), nullable=False),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("n_subjects_tested", pa.int32(), nullable=True),
        pa.field("n_subjects_responded", pa.int32(), nullable=True),
    ]
)

PAIRED_COMPARISONS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("comparison_id", pa.int64(), nullable=False),
        pa.field("comparison_type", pa.string(), nullable=False),
        pa.field("sample_id_a", pa.int32(), nullable=False),
        pa.field("sample_id_b", pa.int32(), nullable=False),
        pa.field("obs_id_a", pa.int64(), nullable=True),
        pa.field("obs_id_b", pa.int64(), nullable=True),
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("peptide_proforma", pa.string(), nullable=False),
        pa.field("protein_group_id", pa.string(), nullable=False),
        pa.field("quantity_kind", pa.string(), nullable=False),
        pa.field("mhc_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("perturbation_target", pa.string(), nullable=False),
        pa.field("condition_a", pa.string(), nullable=False),
        pa.field("condition_b", pa.string(), nullable=False),
        pa.field("value_a", pa.float64(), nullable=True),
        pa.field("value_b", pa.float64(), nullable=True),
        pa.field("delta_value", pa.float32(), nullable=True),
        pa.field("delta_unit", pa.string(), nullable=False),
        pa.field("fc_censor_status", pa.string(), nullable=False),
        pa.field("target_log2_fc", pa.float32(), nullable=True),
        pa.field("p_value", pa.float32(), nullable=True),
        pa.field("q_value", pa.float32(), nullable=True),
    ]
)

STRUCTURAL_REGISTERS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("register_id", pa.int32(), nullable=False),
        pa.field("pdb_id", pa.string(), nullable=False),
        pa.field("mhc_id", pa.int32(), nullable=True),
        pa.field("mhc_class", pa.string(), nullable=False),
        pa.field("species", pa.string(), nullable=False),
        pa.field("mhc_allele", pa.string(), nullable=False),
        pa.field("groove1", pa.string(), nullable=False),
        pa.field("groove2", pa.string(), nullable=False),
        pa.field("alpha_chain", pa.string(), nullable=False),
        pa.field("beta_chain", pa.string(), nullable=False),
        pa.field("peptide_chain", pa.string(), nullable=False),
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("core_start", pa.int16(), nullable=False),
        pa.field("core_9mer", pa.string(), nullable=False),
        pa.field("binding_span", pa.string(), nullable=False),
        pa.field("p2_pos", pa.int16(), nullable=True),
        pa.field("p_omega_pos", pa.int16(), nullable=True),
        pa.field("bulge_len", pa.int16(), nullable=True),
        pa.field("n_pfr_len", pa.int16(), nullable=False),
        pa.field("c_pfr_len", pa.int16(), nullable=False),
        pa.field("d_p1_a", pa.float32(), nullable=True),
        pa.field("d_p4_a", pa.float32(), nullable=True),
        pa.field("d_p6_a", pa.float32(), nullable=True),
        pa.field("d_p9_a", pa.float32(), nullable=True),
        pa.field("d_p2_a", pa.float32(), nullable=True),
        pa.field("d_p_omega_a", pa.float32(), nullable=True),
        pa.field("margin_a", pa.float32(), nullable=True),
        pa.field("is_tethered", pa.bool_(), nullable=False),
        pa.field("resolution_a", pa.float32(), nullable=True),
        pa.field("release_date", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)

PROVENANCE_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("obs_id", pa.int64(), nullable=True),
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_row", pa.int64(), nullable=True),
        pa.field("assay_iri", pa.string(), nullable=False),
        pa.field("relationship", pa.string(), nullable=False),
    ]
)

MONOMER_CHEMISTRY_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("monomer_id", pa.string(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
        pa.field("proforma_tag", pa.string(), nullable=False),
        pa.field("ptm_family", pa.string(), nullable=False),
        pa.field("target_residues", pa.string(), nullable=False),
        pa.field("is_isotopic_label", pa.bool_(), nullable=False),
        pa.field("delta_c", pa.int16(), nullable=False),
        pa.field("delta_h", pa.int16(), nullable=False),
        pa.field("delta_n", pa.int16(), nullable=False),
        pa.field("delta_o", pa.int16(), nullable=False),
        pa.field("delta_s", pa.int16(), nullable=False),
        pa.field("delta_p", pa.int16(), nullable=False),
        pa.field("delta_f", pa.int16(), nullable=False),
        pa.field("delta_c13", pa.int16(), nullable=False),
        pa.field("delta_n15", pa.int16(), nullable=False),
        pa.field("monoisotopic_mass_delta_da", pa.float64(), nullable=False),
        pa.field("formal_charge_ph74", pa.float32(), nullable=False),
        pa.field("smiles", pa.string(), nullable=False),
        pa.field("smiles_scope", pa.string(), nullable=False),
        pa.field("logp_crippen", pa.float32(), nullable=False),
        pa.field("tpsa_a2", pa.float32(), nullable=False),
        pa.field("hbd", pa.int16(), nullable=False),
        pa.field("hba", pa.int16(), nullable=False),
        pa.field("heavy_atom_count", pa.int16(), nullable=False),
        pa.field("rotatable_bonds", pa.int16(), nullable=False),
    ]
)

PEPTIDE_PROPERTIES_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("obs_id", pa.int64(), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("raw_file", pa.string(), nullable=False),
        pa.field("scan_number", pa.int64(), nullable=True),
        pa.field("package_name", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("eval_regime", pa.string(), nullable=False),
        pa.field("peptide", pa.string(), nullable=False),
        pa.field("peptide_proforma", pa.string(), nullable=False),
        pa.field("chem_notation", pa.string(), nullable=False),
        pa.field("topology", pa.string(), nullable=False),
        pa.field("is_tmt_labeled", pa.bool_(), nullable=False),
        pa.field("has_biological_ptm", pa.bool_(), nullable=False),
        pa.field("ptm_unimod_ids", pa.list_(pa.string()), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        pa.field("property_name", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=False),
        pa.field("retention_time_min", pa.float32(), nullable=True),
        pa.field("qualifier", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("solvent_or_ph", pa.string(), nullable=False),
        pa.field("matched_unmodified_obs_id", pa.int64(), nullable=True),
        pa.field("delta_vs_unmodified", pa.float64(), nullable=True),
    ]
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "mhc.parquet": MHC_SCHEMA,
    "proteins.parquet": PROTEINS_SCHEMA,
    "peptide_mappings.parquet": PEPTIDE_MAPPINGS_SCHEMA,
    "expression.parquet": EXPRESSION_SCHEMA,
    "samples.parquet": SAMPLES_SCHEMA,
    "structural_registers.parquet": STRUCTURAL_REGISTERS_SCHEMA,
    "mhc_ms_peptides.parquet": MS_PEPTIDES_SCHEMA,
    "bulk_ms_peptides.parquet": MS_PEPTIDES_SCHEMA,
    "pmhc_assays.parquet": PMHC_ASSAYS_SCHEMA,
    "processing_assays.parquet": PROCESSING_ASSAYS_SCHEMA,
    "receptor_assays.parquet": RECEPTOR_ASSAYS_SCHEMA,
    "paired_comparisons.parquet": PAIRED_COMPARISONS_SCHEMA,
    "provenance.parquet": PROVENANCE_SCHEMA,
    "monomer_chemistry.parquet": MONOMER_CHEMISTRY_SCHEMA,
    "peptide_properties.parquet": PEPTIDE_PROPERTIES_SCHEMA,
}


def empty_table(table_name: str) -> pa.Table:
    """Return an empty PyArrow table matching the canonical schema for ``table_name``."""
    schema = TABLE_SCHEMAS[table_name]
    return pa.Table.from_arrays(
        [pa.array([], type=field.type) for field in schema],
        schema=schema,
    )


def align_table_to_schema(table: pa.Table, table_name: str) -> pa.Table:
    """Cast/reorder columns of ``table`` to match ``TABLE_SCHEMAS[table_name]`` strictly."""
    schema = TABLE_SCHEMAS[table_name]
    missing = [f.name for f in schema if f.name not in table.column_names]
    if missing:
        raise ValueError(f"{table_name}: missing required column(s): {missing}")
    extra = [c for c in table.column_names if c not in schema.names]
    if extra:
        raise ValueError(f"{table_name}: unexpected extra column(s): {extra}")
    arrays: list[pa.ChunkedArray] = []
    for field in schema:
        col = table.column(field.name)
        if col.type != field.type:
            col = pc.cast(col, field.type)
        if not field.nullable and col.null_count > 0:
            raise ValueError(
                f"{table_name}.{field.name}: non-nullable field has {col.null_count} null(s)"
            )
        arrays.append(col)
    return pa.Table.from_arrays(arrays, schema=schema)


def validate_table_schema(table: pa.Table, table_name: str) -> None:
    """Assert that ``table`` matches the exact column names, types, and nullability."""
    expected = TABLE_SCHEMAS[table_name]
    if table.column_names != expected.names:
        raise ValueError(
            f"{table_name}: column mismatch; expected {expected.names}, got {table.column_names}"
        )
    for field in expected:
        actual = table.schema.field(field.name)
        if actual.type != field.type:
            raise ValueError(
                f"{table_name}.{field.name}: expected type {field.type}, got {actual.type}"
            )
        if not field.nullable and table.column(field.name).null_count > 0:
            raise ValueError(f"{table_name}.{field.name}: non-nullable column contains nulls")


def file_sha256(path: Path) -> str:
    """Streaming SHA-256 hex digest."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_fk_int_column(
    col: pa.ChunkedArray,
    valid_ids: np.ndarray,
    *,
    label: str,
    allow_null: bool = False,
) -> None:
    if len(col) == 0:
        return
    if not allow_null and col.null_count > 0:
        raise ValueError(f"{label}: contains {col.null_count} null foreign key(s)")
    non_null = pc.drop_null(col)
    if len(non_null) == 0:
        return
    arr = non_null.to_numpy(zero_copy_only=False)
    if len(valid_ids) == 0:
        raise ValueError(f"{label}: references {len(arr)} ID(s) against empty parent table")
    idx = np.searchsorted(valid_ids, arr)
    in_bounds = idx < len(valid_ids)
    matched = np.zeros(len(arr), dtype=bool)
    matched[in_bounds] = valid_ids[idx[in_bounds]] == arr[in_bounds]
    n_bad = int((~matched).sum())
    if n_bad:
        bad_sample = arr[~matched][:5].tolist()
        raise ValueError(f"{label}: {n_bad} dangling foreign key(s), sample={bad_sample}")


def _check_fk_list_int_column(
    col: pa.ChunkedArray,
    valid_ids: np.ndarray,
    *,
    label: str,
) -> None:
    if len(col) == 0:
        return
    flat = pc.list_flatten(col)
    if len(flat) == 0:
        return
    _check_fk_int_column(flat, valid_ids, label=label, allow_null=False)


def _check_expression_profiles(
    root: Path,
    samples: pa.Table,
    *,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Validate expression FKs, quantity_type/TPM invariants, uniqueness & multi-species rules (#1778)."""
    profiles = samples["expression_profile_id"].to_pylist()
    tiers = samples["expression_match_tier"].to_pylist()
    backends = samples["expression_backend"].to_pylist()
    bulk_profiles = samples["bulk_protein_profile_id"].to_pylist()
    species_list = (
        samples["species_apc"].to_pylist()
        if "species_apc" in samples.column_names
        else [""] * len(profiles)
    )

    bad_tiers = sorted({t for t in tiers if t is None or t < 0 or t > 6})
    if bad_tiers:
        raise ValueError(
            f"samples.expression_match_tier contains invalid value(s): {bad_tiers[:5]}"
        )
    bad_backends = sorted(set(backends) - EXPRESSION_BACKEND_VALUES)
    if bad_backends:
        raise ValueError(
            f"samples.expression_backend contains invalid value(s): {bad_backends[:5]}"
        )
    need_rna: set[str] = set()
    need_bulk: set[str] = {bp for bp in bulk_profiles if bp}
    for prof, tier, backend, bp_prof, sp_raw in zip(
        profiles, tiers, backends, bulk_profiles, species_list, strict=True
    ):
        sp_clean = str(sp_raw or "").strip()
        sp_low = sp_clean.lower()
        is_human = sp_low in {"", "homo sapiens", "human"}
        is_mouse = sp_low in {"", "mus musculus", "mouse"}
        if bp_prof and not is_human:
            raise ValueError(
                f"samples.bulk_protein_profile_id={bp_prof!r} linked to non-human species_apc={sp_raw!r}"
            )
        if not prof:
            if tier != 6 or backend != "none":
                raise ValueError(
                    "samples.expression_profile_id is empty but expression provenance "
                    f"reports tier={tier!r}, backend={backend!r}"
                )
        else:
            if tier == 6 or backend == "none":
                raise ValueError(
                    f"samples.expression_profile_id={prof!r} requires tier in 0..5 and a "
                    f"non-'none' backend (got tier={tier!r}, backend={backend!r})"
                )
            if backend in HUMAN_ONLY_EXPRESSION_BACKENDS and not is_human:
                raise ValueError(
                    f"Cross-species expression leak: human backend {backend!r} "
                    f"(profile={prof!r}) linked to non-human species_apc={sp_raw!r}"
                )
            if backend == "mouse_rnaseq" and not is_mouse:
                raise ValueError(
                    f"Cross-species expression leak: mouse_rnaseq profile {prof!r} "
                    f"linked to non-mouse species_apc={sp_raw!r}"
                )
            if backend == "reference_rnaseq" and sp_clean and not prof.startswith(f"{sp_clean}:"):
                raise ValueError(
                    f"Cross-species expression leak: reference_rnaseq profile {prof!r} "
                    f"does not match species_apc={sp_clean!r}"
                )
            if backend == "bulk_protein":
                need_bulk.add(prof)
            else:
                need_rna.add(prof)

    expr_path = root / "expression.parquet"
    expr_pf = pq.ParquetFile(expr_path)
    if expr_pf.metadata.num_rows == 0:
        if need_rna:
            raise ValueError(
                f"samples.expression_profile_id: dangling RNA foreign keys {sorted(need_rna)[:5]}"
            )
        if need_bulk:
            raise ValueError(
                "samples.expression_profile_id / bulk_protein_profile_id: dangling bulk_protein "
                f"foreign keys {sorted(need_bulk)[:5]}"
            )
        return

    # Single streaming pass over expression.parquet verifying:
    # 1. All referenced RNA & bulk_protein profiles exist with matching modality.
    # 2. Zero duplicate logical keys (profile, modality, source, entity) via exact collision check.
    # 3. quantity_type allowlist & strict TPM-only population rules + 1M-scale simplex bounds
    #    on full-transcriptome TPM/pTPM profiles (catches CAGE / mis-scaled matrices).
    import pandas as pd

    hash_chunks: list[np.ndarray] = []
    profile_stats: dict[tuple[str, str, str], list[float]] = {}
    seen_sources: set[str] = set()
    expr_cols = [
        "expression_profile_id",
        "modality",
        "source_id",
        "quantity_type",
        "gene_id",
        "gene_name",
        "transcript_id",
        "protein_accession",
        "value",
        "tpm",
        "log2_tpm",
        "protein_log2_intensity",
        "protein_ppm",
    ]

    def _batch_key_frame(batch_df: pd.DataFrame) -> pd.DataFrame:
        mod = batch_df["modality"].astype(str)
        gid = batch_df["gene_id"].astype(str)
        gname = batch_df["gene_name"].astype(str)
        tid = batch_df["transcript_id"].astype(str)
        acc = batch_df["protein_accession"].astype(str)
        is_tx = mod == "rna_transcript"
        is_bp = mod == "bulk_protein"
        is_te_or_syn = mod.isin(["translation_efficiency", "protein_synthesis_rate"])
        gene_or_sym = np.where(gid != "", gid, gname)
        te_ent = np.where(tid != "", tid, gene_or_sym)
        ent1 = np.where(
            is_tx, tid, np.where(is_bp, acc, np.where(is_te_or_syn, te_ent, gene_or_sym))
        )
        ent2 = np.where(is_bp, gname, "")
        return pd.DataFrame(
            {
                "p": batch_df["expression_profile_id"].astype(str),
                "m": mod,
                "s": batch_df["source_id"].astype(str),
                "e1": ent1,
                "e2": ent2,
            }
        )

    for batch in expr_pf.iter_batches(batch_size=250_000, columns=expr_cols):
        bdf = batch.to_pandas()
        if bdf.empty:
            continue
        seen_sources.update(bdf["source_id"].astype(str).unique().tolist())
        mod_vals = bdf["modality"].astype(str)
        qtype_vals = bdf["quantity_type"].astype(str)
        bad_mods = set(mod_vals.unique().tolist()) - EXPRESSION_MODALITY_VALUES
        if bad_mods:
            raise ValueError(
                f"expression.modality contains invalid value(s): {sorted(bad_mods)[:5]}"
            )
        bad_qtypes = set(qtype_vals.unique().tolist()) - EXPRESSION_QUANTITY_TYPE_VALUES
        if bad_qtypes:
            raise ValueError(
                f"expression.quantity_type contains invalid value(s): {sorted(bad_qtypes)[:5]}"
            )
        # Strict cross-repo biophysical segregation (#1802): modality <-> quantity_type
        for mod_name, allowed_qtypes in EXPRESSION_MODALITY_ALLOWED_QUANTITY_TYPES.items():
            m_mask = mod_vals == mod_name
            if m_mask.any():
                illegal_q = set(qtype_vals.loc[m_mask].unique().tolist()) - allowed_qtypes
                if illegal_q:
                    raise ValueError(
                        f"expression.parquet: modality={mod_name!r} forbids quantity_type="
                        f"{sorted(illegal_q)[:5]} (allowed: {sorted(allowed_qtypes)})"
                    )
        # Steady-state proteomics columns must be NULL on non-bulk_protein rows (#1802)
        non_bp = mod_vals != "bulk_protein"
        if non_bp.any():
            non_bp_df = bdf.loc[non_bp]
            if (
                non_bp_df["protein_log2_intensity"].notna().any()
                or non_bp_df["protein_ppm"].notna().any()
            ):
                raise ValueError(
                    "expression.parquet: protein_log2_intensity/protein_ppm must be NULL "
                    "unless modality == 'bulk_protein'"
                )
        normalized = qtype_vals.eq("protein_abundance_log2_normalized")
        if normalized.any():
            values = bdf.loc[normalized, "value"].to_numpy(dtype=np.float64, na_value=np.nan)
            if (
                not np.isfinite(values).all()
                or bdf.loc[normalized, ["protein_log2_intensity", "protein_ppm"]]
                .notna()
                .any()
                .any()
            ):
                raise ValueError(
                    "expression.parquet: expected finite normalized protein abundance in value only"
                )
        # Non-negative linear biophysical quantities (#1802)
        nonneg_mask = qtype_vals.isin(_NONNEGATIVE_VALUE_QUANTITY_TYPES)
        if nonneg_mask.any():
            v_arr = bdf.loc[nonneg_mask, "value"].to_numpy(dtype=np.float64, copy=False)
            v_fin = np.isfinite(v_arr)
            if v_fin.any() and bool(np.any(v_arr[v_fin] < 0.0)):
                raise ValueError(
                    "expression.parquet: negative value(s) detected for linear non-negative "
                    "quantity_type"
                )
        # 1. FK presence
        if need_rna or need_bulk:
            pairs = bdf[["expression_profile_id", "modality"]].drop_duplicates()
            for prof, mod in zip(
                pairs["expression_profile_id"].tolist(),
                pairs["modality"].tolist(),
                strict=True,
            ):
                if mod == "bulk_protein":
                    need_bulk.discard(prof)
                elif mod in {"rna_gene", "rna_transcript"}:
                    need_rna.discard(prof)

        # 2. Vectorized 64-bit hash for global duplicate detection (verified exactly below)
        kdf = _batch_key_frame(bdf)
        hash_chunks.append(
            pd.util.hash_pandas_object(kdf, index=False).to_numpy(dtype=np.uint64, copy=False)
        )

        # 3. quantity_type <-> tpm/log2_tpm strict unit segregation & simplex bounds
        is_tpm_qt = bdf["quantity_type"].isin(["tpm", "ptpm"])
        if (~is_tpm_qt).any():
            non_tpm = bdf.loc[~is_tpm_qt]
            if non_tpm["tpm"].notna().any() or non_tpm["log2_tpm"].notna().any():
                raise ValueError(
                    "expression.parquet: tpm/log2_tpm must be NULL when quantity_type is not "
                    "'tpm' or 'ptpm'"
                )
        rna_tpm_mask = bdf["modality"].isin(["rna_gene", "rna_transcript"]) & is_tpm_qt
        if rna_tpm_mask.any():
            rdf = bdf.loc[rna_tpm_mask]
            tpm_arr = rdf["tpm"].to_numpy(dtype=np.float64, copy=False)
            l2_arr = rdf["log2_tpm"].to_numpy(dtype=np.float64, copy=False)
            valid_tpm = np.isfinite(tpm_arr)
            if valid_tpm.any():
                if bool(np.any(tpm_arr[valid_tpm] < 0.0)):
                    raise ValueError("expression.parquet: negative TPM value(s) detected")
                both = valid_tpm & np.isfinite(l2_arr)
                if both.any():
                    err = np.max(np.abs(l2_arr[both] - np.log2(tpm_arr[both] + 1.0)))
                    if float(err) > 1e-2:
                        raise ValueError(
                            f"expression.parquet: log2_tpm disagrees with log2(tpm+1) "
                            f"(max abs error={err:.4g})"
                        )
            grp = rdf.groupby(["source_id", "modality", "expression_profile_id"], sort=False)[
                "tpm"
            ].agg(["size", "sum"])
            for (src, mod, prof), row in grp.iterrows():
                key = (str(src), str(mod), str(prof))
                cur = profile_stats.get(key)
                if cur is None:
                    profile_stats[key] = [float(row["size"]), float(row["sum"])]
                else:
                    cur[0] += float(row["size"])
                    cur[1] += float(row["sum"])

    if need_rna:
        raise ValueError(
            f"samples.expression_profile_id: dangling RNA foreign keys {sorted(need_rna)[:5]}"
        )
    if need_bulk:
        raise ValueError(
            "samples.expression_profile_id / bulk_protein_profile_id: dangling bulk_protein "
            f"foreign keys {sorted(need_bulk)[:5]}"
        )
    if manifest is not None and "expression_sources" in manifest:
        declared_sources = manifest.get("expression_sources")
        if not isinstance(declared_sources, dict):
            raise ValueError("manifest.expression_sources must be a JSON object")
        undocumented = sorted(seen_sources - set(declared_sources))
        if undocumented:
            raise ValueError(
                f"manifest.expression_sources missing metadata for source_id(s): {undocumented[:5]}"
            )
        for sid, smeta in declared_sources.items():
            if isinstance(smeta, dict) and "biophysical_quantity" in smeta:
                bq = smeta["biophysical_quantity"]
                if bq not in BIOPHYSICAL_QUANTITY_VALUES:
                    raise ValueError(
                        f"manifest.expression_sources[{sid!r}].biophysical_quantity={bq!r} "
                        f"invalid (allowed: {sorted(BIOPHYSICAL_QUANTITY_VALUES)})"
                    )

    # Verify global key uniqueness (exact collision check only if any 64-bit hash repeats).
    if hash_chunks:
        all_h = np.concatenate(hash_chunks) if len(hash_chunks) > 1 else hash_chunks[0]
        if len(all_h) > 1:
            sorted_h = np.sort(all_h)
            dup_mask = sorted_h[1:] == sorted_h[:-1]
            if bool(np.any(dup_mask)):
                cand_hashes = set(sorted_h[1:][dup_mask].tolist())
                seen_exact: set[tuple[str, str, str, str, str]] = set()
                for batch in expr_pf.iter_batches(batch_size=250_000, columns=expr_cols):
                    bdf = batch.to_pandas()
                    if bdf.empty:
                        continue
                    kdf = _batch_key_frame(bdf)
                    bh = pd.util.hash_pandas_object(kdf, index=False).to_numpy(
                        dtype=np.uint64, copy=False
                    )
                    hit_idx = np.flatnonzero(np.isin(bh, list(cand_hashes)))
                    for idx in hit_idx.tolist():
                        i = int(idx)
                        tup = (
                            str(kdf["p"].iat[i]),
                            str(kdf["m"].iat[i]),
                            str(kdf["s"].iat[i]),
                            str(kdf["e1"].iat[i]),
                            str(kdf["e2"].iat[i]),
                        )
                        if tup in seen_exact:
                            raise ValueError(f"expression.parquet: duplicate key detected {tup!r}")
                        seen_exact.add(tup)

    raw_expr_sources = manifest.get("expression_sources") if isinstance(manifest, dict) else None
    declared_expr_sources: dict[str, Any] = (
        raw_expr_sources if isinstance(raw_expr_sources, dict) else {}
    )
    # Full-transcriptome RNA profiles (>= 5,000 rows) must live on a genuine 1M-scale TPM simplex
    # (catches mislabeled CAGE / raw-count / unnormalized matrices like FANTOM5 E-MTAB-3579).
    # Sources declaring ``denominator_scope="protein_coding_subset_of_full_tpm"`` (e.g. HPA v24
    # 20,162-gene exports where full-transcriptome TPM includes non-coding/mitochondrial RNA)
    # legitimately sum below 500k in high-ncRNA/mitochondrial lines (e.g. SK-LU-1 at 323k TPM
    # with pTPM=999k) while remaining bounded in [200,000, 1,150,000] (#1834).
    for (src, mod, prof), (n_rows, sum_tpm) in profile_stats.items():
        if n_rows < 5_000:
            continue
        src_meta = declared_expr_sources.get(src)
        scope = src_meta.get("denominator_scope") if isinstance(src_meta, dict) else None
        min_sum = 200_000.0 if scope == "protein_coding_subset_of_full_tpm" else 500_000.0
        if not (min_sum <= sum_tpm <= 1_150_000.0):
            raise ValueError(
                f"expression.parquet: full-scale RNA profile ({src}, {mod}, {prof}) has "
                f"out-of-range sum(tpm)={sum_tpm:,.1f} across {int(n_rows):,} rows "
                f"(expected {min_sum:,.0f}..1,150,000 for valid TPM)"
            )


def _check_structural_registers(root: Path, valid_mhc_ids: np.ndarray) -> None:
    """Validate ``structural_registers.parquet`` FKs, slice invariants & I/L-disjoint splits (#1795)."""
    path = root / "structural_registers.parquet"
    tbl = pq.read_table(
        path,
        columns=[
            "register_id",
            "mhc_id",
            "mhc_class",
            "peptide",
            "core_start",
            "core_9mer",
            "split",
        ],
    )
    if tbl.num_rows == 0:
        return
    rids = np.sort(tbl.column("register_id").to_numpy(zero_copy_only=False))
    if len(rids) > 1 and bool(np.any(rids[1:] == rids[:-1])):
        raise ValueError("structural_registers.parquet: duplicate register_id primary keys")
    _check_fk_int_column(
        tbl.column("mhc_id"), valid_mhc_ids, label="structural_registers.mhc_id", allow_null=True
    )
    bad_cls = set(pc.unique(tbl.column("mhc_class")).to_pylist()) - {"I", "II"}
    if bad_cls:
        raise ValueError(f"structural_registers.mhc_class invalid value(s): {sorted(bad_cls)}")
    bad_sp = set(pc.unique(tbl.column("split")).to_pylist()) - SPLIT_VALUES
    if bad_sp:
        raise ValueError(f"structural_registers.split invalid value(s): {sorted(bad_sp)}")

    peps = tbl.column("peptide").to_pylist()
    starts = tbl.column("core_start").to_pylist()
    cores = tbl.column("core_9mer").to_pylist()
    splits = tbl.column("split").to_pylist()
    peps_by_split: dict[str, set[str]] = {}
    cores_by_split: dict[str, set[str]] = {}
    for pep, st, core, sp in zip(peps, starts, cores, splits, strict=True):
        if core:
            if len(core) != 9 or st < 0 or pep[st : st + 9] != core:
                raise ValueError(
                    f"structural_registers.parquet: core_9mer={core!r} does not match "
                    f"peptide[{st}:{st + 9}] for peptide={pep!r}"
                )
            cores_by_split.setdefault(sp, set()).add(core.upper().replace("I", "L"))
        peps_by_split.setdefault(sp, set()).add(pep.upper().replace("I", "L"))

    split_names = sorted(peps_by_split)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            ov_p = peps_by_split[s1] & peps_by_split[s2]
            if ov_p:
                raise ValueError(
                    f"structural_registers.parquet: I/L-collapsed peptide leakage between "
                    f"{s1!r} and {s2!r}: {sorted(ov_p)[:5]}"
                )
            ov_c = cores_by_split.get(s1, set()) & cores_by_split.get(s2, set())
            if ov_c:
                raise ValueError(
                    f"structural_registers.parquet: I/L-collapsed core_9mer leakage between "
                    f"{s1!r} and {s2!r}: {sorted(ov_c)[:5]}"
                )


def _check_observation_links(
    root: Path,
    paired_comparisons: pa.Table,
    ids: list[np.ndarray],
    owners: list[np.ndarray],
) -> None:
    """Check global ID uniqueness and the identity of each paired-comparison endpoint."""
    all_ids = np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)
    samples = np.concatenate(owners) if owners else np.empty(0, dtype=np.int32)
    order = np.argsort(all_ids)
    sorted_ids = all_ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Duplicate obs_id values across observation fact tables")

    for side in ("a", "b"):
        name = f"obs_id_{side}"
        linked = paired_comparisons.filter(pc.is_valid(paired_comparisons[name]))
        if not linked.num_rows:
            continue
        observations = linked[name]
        _check_fk_int_column(observations, sorted_ids, label=f"paired_comparisons.{name}")
        indices = np.searchsorted(sorted_ids, observations.to_numpy(zero_copy_only=False))
        expected = linked[f"sample_id_{side}"].to_numpy(zero_copy_only=False)
        if np.any(samples[order[indices]] != expected):
            raise ValueError(f"paired_comparisons.{name} belongs to a different sample")

    provenance = root / "provenance.parquet"
    if provenance.is_file():
        for batch in pq.ParquetFile(provenance).iter_batches(columns=["obs_id"]):
            _check_fk_int_column(
                pa.chunked_array([batch.column(0)]),
                sorted_ids,
                label="provenance.obs_id",
                allow_null=True,
            )


_IUPAC_MONOISOTOPIC_MASS: dict[str, float] = {
    "delta_c": 12.0,
    "delta_h": 1.00782503223,
    "delta_n": 14.00307400443,
    "delta_o": 15.99491461957,
    "delta_s": 31.9720711744,
    "delta_p": 30.97376199842,
    "delta_f": 18.99840316273,
    "delta_c13": 1.00335483507,
    "delta_n15": 0.9970348934,
}


def _check_monomer_chemistry(root: Path) -> set[str] | None:
    """Validate optional ``monomer_chemistry.parquet`` PKs, enums, and formula masses (#1790)."""
    path = root / "monomer_chemistry.parquet"
    if not path.is_file():
        return None
    tbl = pq.read_table(path)
    mids = tbl.column("monomer_id").to_pylist()
    if len(mids) != len(set(mids)):
        raise ValueError("monomer_chemistry.parquet: duplicate monomer_id primary keys")
    if any(not str(m).strip() for m in mids):
        raise ValueError("monomer_chemistry.parquet: empty monomer_id detected")
    bad_kinds = set(tbl.column("kind").to_pylist()) - MONOMER_KIND_VALUES
    if bad_kinds:
        raise ValueError(f"monomer_chemistry.kind invalid value(s): {sorted(bad_kinds)}")
    bad_scopes = set(tbl.column("smiles_scope").to_pylist()) - SMILES_SCOPE_VALUES
    if bad_scopes:
        raise ValueError(f"monomer_chemistry.smiles_scope invalid value(s): {sorted(bad_scopes)}")
    if tbl.num_rows > 0:
        calc_mass = np.zeros(tbl.num_rows, dtype=np.float64)
        for col_name, weight in _IUPAC_MONOISOTOPIC_MASS.items():
            calc_mass += (
                tbl.column(col_name).to_numpy(zero_copy_only=False).astype(np.float64) * weight
            )
        declared = tbl.column("monoisotopic_mass_delta_da").to_numpy(zero_copy_only=False)
        max_err = float(np.max(np.abs(calc_mass - declared)))
        if not np.isfinite(max_err) or max_err > 1e-2:
            raise ValueError(
                "monomer_chemistry.parquet: formula atomic composition disagrees with "
                f"monoisotopic_mass_delta_da (max abs error={max_err:.4g} Da)"
            )
    return set(mids)


def _check_peptide_properties(
    root: Path,
    *,
    known_monomer_ids: set[str] | None = None,
) -> None:
    """Validate optional ``peptide_properties.parquet`` PKs, enums, and matched ±PTM FKs (#1790)."""
    path = root / "peptide_properties.parquet"
    if not path.is_file():
        return
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows == 0:
        return

    obs_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    split_chunks: list[np.ndarray] = []
    pep_chunks: list[np.ndarray] = []
    tmt_chunks: list[np.ndarray] = []
    matched_chunks: list[np.ndarray] = []
    delta_chunks: list[np.ndarray] = []
    seen_unimods: set[str] = set()

    cols = [
        "obs_id",
        "split",
        "eval_regime",
        "topology",
        "property_name",
        "peptide",
        "is_tmt_labeled",
        "ptm_unimod_ids",
        "value",
        "matched_unmodified_obs_id",
        "delta_vs_unmodified",
    ]
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        bad_splits = set(pc.unique(batch.column("split")).to_pylist()) - SPLIT_VALUES
        if bad_splits:
            raise ValueError(f"peptide_properties.split invalid value(s): {sorted(bad_splits)}")
        bad_reg = (
            set(pc.unique(batch.column("eval_regime")).to_pylist())
            - PEPTIDE_PROPERTY_EVAL_REGIME_VALUES
        )
        if bad_reg:
            raise ValueError(f"peptide_properties.eval_regime invalid value(s): {sorted(bad_reg)}")
        bad_topo = set(pc.unique(batch.column("topology")).to_pylist()) - PEPTIDE_TOPOLOGY_VALUES
        if bad_topo:
            raise ValueError(f"peptide_properties.topology invalid value(s): {sorted(bad_topo)}")
        bad_prop = (
            set(pc.unique(batch.column("property_name")).to_pylist()) - PEPTIDE_PROPERTY_NAME_VALUES
        )
        if bad_prop:
            raise ValueError(
                f"peptide_properties.property_name invalid value(s): {sorted(bad_prop)}"
            )
        vals = batch.column("value").to_numpy(zero_copy_only=False)
        if not bool(np.all(np.isfinite(vals))):
            raise ValueError("peptide_properties.value must be finite on all rows")
        if known_monomer_ids is not None:
            flat_u = pc.list_flatten(batch.column("ptm_unimod_ids"))
            if len(flat_u) > 0:
                seen_unimods.update(pc.unique(flat_u).to_pylist())

        obs_chunks.append(batch.column("obs_id").to_numpy(zero_copy_only=False))
        val_chunks.append(vals)
        split_chunks.append(batch.column("split").to_numpy(zero_copy_only=False))
        pep_chunks.append(batch.column("peptide").to_numpy(zero_copy_only=False))
        tmt_chunks.append(batch.column("is_tmt_labeled").to_numpy(zero_copy_only=False))
        matched_chunks.append(
            batch.column("matched_unmodified_obs_id").to_pandas().to_numpy(dtype=object)
        )
        delta_chunks.append(batch.column("delta_vs_unmodified").to_numpy(zero_copy_only=False))

    if known_monomer_ids is not None:
        unknown_u = sorted(seen_unimods - known_monomer_ids)
        if unknown_u:
            raise ValueError(
                f"peptide_properties.ptm_unimod_ids unknown monomer_id(s): {unknown_u[:5]}"
            )

    all_obs = np.concatenate(obs_chunks)
    order = np.argsort(all_obs)
    sorted_obs = all_obs[order]
    if len(sorted_obs) > 1 and bool(np.any(sorted_obs[1:] == sorted_obs[:-1])):
        raise ValueError("peptide_properties.parquet: duplicate obs_id primary keys")

    all_matched_obj = np.concatenate(matched_chunks)
    has_match = np.array(
        [v is not None and not (isinstance(v, float) and np.isnan(v)) for v in all_matched_obj],
        dtype=bool,
    )
    if bool(np.any(has_match)):
        matched_ids = all_matched_obj[has_match].astype(np.int64)
        idx = np.searchsorted(sorted_obs, matched_ids)
        in_bounds = idx < len(sorted_obs)
        ok = np.zeros(len(matched_ids), dtype=bool)
        ok[in_bounds] = sorted_obs[idx[in_bounds]] == matched_ids[in_bounds]
        if not bool(np.all(ok)):
            bad = matched_ids[~ok][:5].tolist()
            raise ValueError(f"peptide_properties.matched_unmodified_obs_id dangling FK(s): {bad}")

        ref_pos = order[idx]
        all_splits = np.concatenate(split_chunks)
        all_peps = np.concatenate(pep_chunks)
        all_tmt = np.concatenate(tmt_chunks)
        all_vals = np.concatenate(val_chunks)
        all_deltas = np.concatenate(delta_chunks)

        if bool(np.any(all_splits[has_match] != all_splits[ref_pos])):
            raise ValueError(
                "peptide_properties.matched_unmodified_obs_id crosses split boundaries"
            )
        if bool(np.any(all_peps[has_match] != all_peps[ref_pos])):
            raise ValueError(
                "peptide_properties.matched_unmodified_obs_id points to a different base peptide"
            )
        if bool(np.any(all_tmt[has_match] != all_tmt[ref_pos])):
            raise ValueError(
                "peptide_properties.matched_unmodified_obs_id mixes TMT and non-TMT backbones"
            )
        expected_delta = all_vals[has_match] - all_vals[ref_pos]
        obs_delta = all_deltas[has_match]
        if (
            not bool(np.all(np.isfinite(obs_delta)))
            or float(np.max(np.abs(obs_delta - expected_delta))) > 1e-4
        ):
            raise ValueError(
                "peptide_properties.delta_vs_unmodified disagrees with value - matched_unmodified.value"
            )


def _check_pmhc_assays(tbl: pa.Table) -> None:
    """Validate pmhc_assays measurement relations, bounds, and review invariants (#1837, #1838)."""
    for col_name, allowed in (
        ("measurement_relation", MEASUREMENT_RELATION_VALUES),
        ("operator_review_status", OPERATOR_REVIEW_STATUS_VALUES),
        ("qualifier", PMHC_QUALIFIER_VALUES),
    ):
        bad_vals = set(pc.unique(tbl.column(col_name)).to_pylist()) - allowed
        if bad_vals:
            raise ValueError(
                f"pmhc_assays.{col_name} contains invalid value(s): {sorted(bad_vals)[:5]}"
            )
    qp_nonnull = pc.drop_null(tbl.column("qualifier_provenance"))
    if len(qp_nonnull) > 0:
        bad_qp = set(pc.unique(qp_nonnull).to_pylist()) - QUALIFIER_PROVENANCE_VALUES
        if bad_qp:
            raise ValueError(
                f"pmhc_assays.qualifier_provenance contains invalid value(s): {sorted(bad_qp)[:5]}"
            )

    rel = tbl.column("measurement_relation")
    qual = tbl.column("qualifier")
    val = tbl.column("value")
    vlo = tbl.column("value_lower")
    vhi = tbl.column("value_upper")
    rev_status = tbl.column("operator_review_status")

    # Reject non-finite bounds or inverted intervals (value_lower > value_upper).
    for bcol, bname in ((vlo, "value_lower"), (vhi, "value_upper")):
        valid_b = pc.drop_null(bcol)
        if len(valid_b) > 0 and bool(pc.any(pc.invert(pc.is_finite(valid_b))).as_py()):
            raise ValueError(f"pmhc_assays.{bname} contains non-finite value(s)")
    both_bounds = pc.and_(pc.is_valid(vlo), pc.is_valid(vhi))
    if bool(pc.any(both_bounds).as_py()):
        lo_f = pc.filter(vlo, both_bounds)
        hi_f = pc.filter(vhi, both_bounds)
        if bool(pc.any(pc.greater(lo_f, hi_f)).as_py()):
            raise ValueError(
                "pmhc_assays contains inverted interval(s) (value_lower > value_upper)"
            )

    # Interval rows must never present an exact point value to legacy readers.
    is_iv = pc.equal(rel, "interval")
    if bool(pc.any(is_iv).as_py()):
        if bool(pc.any(pc.and_(is_iv, pc.not_equal(qual, "interval"))).as_py()):
            raise ValueError(
                "pmhc_assays: measurement_relation='interval' requires qualifier='interval'"
            )
        if bool(pc.any(pc.and_(is_iv, pc.is_valid(val))).as_py()):
            raise ValueError(
                "pmhc_assays: measurement_relation='interval' requires null point value"
            )
        if bool(pc.any(pc.and_(is_iv, pc.or_(pc.is_null(vlo), pc.is_null(vhi)))).as_py()):
            raise ValueError(
                "pmhc_assays: measurement_relation='interval' requires both value_lower and value_upper"
            )

    # Conflict / ordinal rows must never carry qualifier='=' or point value.
    is_conf = pc.equal(rel, "conflict")
    if bool(pc.any(is_conf).as_py()) and bool(
        pc.any(pc.and_(is_conf, pc.or_(pc.not_equal(qual, ""), pc.is_valid(val)))).as_py()
    ):
        raise ValueError(
            "pmhc_assays: measurement_relation='conflict' requires qualifier='' and null value"
        )
    is_ord = pc.equal(rel, "ordinal")
    if bool(pc.any(is_ord).as_py()) and bool(
        pc.any(pc.and_(is_ord, pc.or_(pc.equal(qual, "="), pc.is_valid(val)))).as_py()
    ):
        raise ValueError(
            "pmhc_assays: measurement_relation='ordinal' must not carry qualifier='=' or point value"
        )

    # Provider-only candidates must stay distinct: never certified '=' and never auto-promoted '<'/'<='!
    is_prov_only = pc.equal(rev_status, "provider_only")
    if bool(pc.any(is_prov_only).as_py()) and bool(
        pc.any(pc.and_(is_prov_only, pc.not_equal(qual, ""))).as_py()
    ):
        raise ValueError(
            "pmhc_assays: operator_review_status='provider_only' must keep qualifier='' "
            "(do not certify equality or auto-promote unreviewed provider bounds)"
        )

    # One-sided bounds must populate their respective bound column.
    is_ub = pc.equal(rel, "upper_bound")
    if bool(pc.any(is_ub).as_py()) and bool(
        pc.any(
            pc.and_(
                is_ub,
                pc.or_(
                    pc.invert(pc.is_in(qual, value_set=pa.array(["<", "<="]))),
                    pc.is_null(vhi),
                ),
            )
        ).as_py()
    ):
        raise ValueError(
            "pmhc_assays: measurement_relation='upper_bound' requires qualifier in {'<', '<='} "
            "and non-null value_upper"
        )
    is_lb = pc.equal(rel, "lower_bound")
    if bool(pc.any(is_lb).as_py()) and bool(
        pc.any(
            pc.and_(
                is_lb,
                pc.or_(
                    pc.invert(pc.is_in(qual, value_set=pa.array([">", ">="]))),
                    pc.is_null(vlo),
                ),
            )
        ).as_py()
    ):
        raise ValueError(
            "pmhc_assays: measurement_relation='lower_bound' requires qualifier in {'>', '>='} "
            "and non-null value_lower"
        )


def verify_release_dir(
    release_dir: Path | str,
    *,
    check_hashes: bool = True,
    check_foreign_keys: bool = True,
) -> dict[str, Any]:
    """Verify a Hitlist v2 release directory's manifest, schemas, hashes, and FKs (#1740)."""
    root = Path(release_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") not in ACCEPTED_FORMAT_NAMES:
        raise ValueError(
            f"Unexpected format {manifest.get('format')!r}; "
            f"expected one of {sorted(ACCEPTED_FORMAT_NAMES)}"
        )
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version {manifest.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    tso_sources = manifest.get("training_set_overlap_sources")
    if tso_sources is not None:
        if not isinstance(tso_sources, dict):
            raise ValueError("manifest.json: training_set_overlap_sources must be a mapping")
        for key, entry in tso_sources.items():
            if not isinstance(entry, dict) or entry.get("status") not in {
                "loaded",
                "bundle_fallback",
                "not_fetched",
            }:
                raise ValueError(
                    f"manifest.json: invalid training_set_overlap_sources[{key!r}] entry"
                )

    files_meta = manifest.get("files") or {}
    row_counts: dict[str, int] = {}

    if not isinstance(files_meta, dict):
        raise ValueError("Invalid release file inventory")
    for table_name in files_meta:
        if table_name not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown table declared in manifest: {table_name}")
        if not (root / table_name).is_file():
            raise FileNotFoundError(f"Missing manifest-listed table: {table_name}")

    for table_name in REQUIRED_TABLES:
        path = root / table_name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required v2 table: {path}")
        if table_name not in files_meta:
            raise ValueError(f"manifest.json missing entry for {table_name}")

    present_tables = [
        name for name in (*REQUIRED_TABLES, *OPTIONAL_TABLES) if (root / name).is_file()
    ]
    for table_name in present_tables:
        path = root / table_name
        meta = files_meta.get(table_name)
        if not isinstance(meta, dict):
            raise ValueError(f"manifest.json missing file metadata for {table_name}")
        size_bytes = path.stat().st_size
        if meta.get("size_bytes") != size_bytes:
            raise ValueError(
                f"{table_name}: size mismatch (manifest={meta.get('size_bytes')}, actual={size_bytes})"
            )
        if check_hashes:
            digest = file_sha256(path)
            if meta.get("sha256") != digest:
                raise ValueError(f"{table_name}: SHA-256 mismatch")
        pf = pq.ParquetFile(path)
        actual_schema = pf.schema_arrow
        expected_schema = TABLE_SCHEMAS[table_name]
        if actual_schema.names != expected_schema.names:
            raise ValueError(
                f"{table_name}: schema column mismatch "
                f"(expected={expected_schema.names}, actual={actual_schema.names})"
            )
        for field in expected_schema:
            if actual_schema.field(field.name).type != field.type:
                raise ValueError(
                    f"{table_name}.{field.name}: type mismatch "
                    f"(expected={field.type}, actual={actual_schema.field(field.name).type})"
                )
        row_counts[table_name] = pf.metadata.num_rows
        if meta.get("n_rows") is not None and meta["n_rows"] != pf.metadata.num_rows:
            raise ValueError(
                f"{table_name}: row count mismatch "
                f"(manifest={meta['n_rows']}, parquet={pf.metadata.num_rows})"
            )

    if check_foreign_keys:
        mhc_ids = np.sort(
            pq.read_table(root / "mhc.parquet", columns=["mhc_id"])
            .column("mhc_id")
            .to_numpy(zero_copy_only=False)
        )
        if len(mhc_ids) > 1 and bool(np.any(mhc_ids[1:] == mhc_ids[:-1])):
            raise ValueError("mhc.parquet: duplicate mhc_id primary keys")

        protein_ids = np.sort(
            pq.read_table(root / "proteins.parquet", columns=["protein_id"])
            .column("protein_id")
            .to_numpy(zero_copy_only=False)
        )
        if len(protein_ids) > 1 and bool(np.any(protein_ids[1:] == protein_ids[:-1])):
            raise ValueError("proteins.parquet: duplicate protein_id primary keys")

        samples_tbl = pq.read_table(
            root / "samples.parquet",
            columns=[
                "sample_id",
                "dataset_id",
                "mhc_ids",
                "mhc_class",
                "split",
                "species_apc",
                "source_tissue",
                "organ_system",
                "disease_category",
                "expression_profile_id",
                "expression_match_tier",
                "expression_backend",
                "bulk_protein_profile_id",
                "mhc_allele_set_completeness",
                "mhc_typing_resolution",
                "ms_scope",
                *MS_PROTOCOL_COLUMNS,
                "fdr_tier",
                "fdr_level",
                "processing_pathway",
                "specimen_context",
                "assay_preparation",
                "assay_mechanism",
                "assay_detector",
                "delivery_mode",
                "perturbation_mode",
                "digestion_enzyme",
            ],
        )
        for col_name, allowed in (
            ("split", SPLIT_VALUES),
            ("mhc_class", MHC_CLASS_VALUES),
            ("mhc_allele_set_completeness", ALLELE_SET_COMPLETENESS_VALUES),
            ("mhc_typing_resolution", TYPING_RESOLUTION_VALUES),
            ("source_tissue", ANATOMICAL_TISSUE_VALUES),
            ("organ_system", ORGAN_SYSTEM_VALUES),
            ("disease_category", DISEASE_CATEGORY_VALUES),
            ("perturbation_mode", PERTURBATION_MODE_VALUES),
            ("digestion_enzyme", DIGESTION_ENZYME_VALUES),
            ("processing_pathway", PROCESSING_PATHWAY_VALUES),
            ("assay_preparation", ASSAY_PREPARATION_VALUES),
            ("assay_mechanism", ASSAY_MECHANISM_VALUES),
            ("assay_detector", ASSAY_DETECTOR_VALUES),
            ("delivery_mode", DELIVERY_MODE_VALUES),
        ):
            bad_vals = set(pc.unique(samples_tbl.column(col_name)).to_pylist()) - allowed
            if bad_vals:
                raise ValueError(
                    f"samples.{col_name} contains invalid value(s): {sorted(bad_vals)[:5]}"
                )
        validate_samples_ms_protocol(samples_tbl)
        bad_spec_ctx = (
            set(pc.unique(pc.list_flatten(samples_tbl.column("specimen_context"))).to_pylist())
            - SPECIMEN_CONTEXT_VALUES
        )
        if bad_spec_ctx:
            raise ValueError(
                f"samples.specimen_context contains invalid value(s): {sorted(bad_spec_ctx)[:5]} "
                f"(#1883)"
            )
        _check_expression_profiles(root, samples_tbl, manifest=manifest)
        sample_ids = np.sort(samples_tbl.column("sample_id").to_numpy(zero_copy_only=False))
        if len(sample_ids) > 1 and bool(np.any(sample_ids[1:] == sample_ids[:-1])):
            raise ValueError("samples.parquet: duplicate sample_id primary keys")
        _check_fk_list_int_column(samples_tbl.column("mhc_ids"), mhc_ids, label="samples.mhc_ids")

        _check_structural_registers(root, mhc_ids)

        pm_tbl = pq.read_table(root / "peptide_mappings.parquet", columns=["protein_id"])
        _check_fk_int_column(
            pm_tbl.column("protein_id"), protein_ids, label="peptide_mappings.protein_id"
        )

        # Verify all 5 observation fact tables: sample_id FK, mhc_ids FK, global obs_id uniqueness.
        unobserved_sample_ids = pa.array(
            pc.filter(
                samples_tbl.column("sample_id"),
                pc.equal(samples_tbl.column("ms_id_evidence"), "unobserved"),
            ).to_pylist(),
            type=pa.int32(),
        )
        obs_id_chunks: list[np.ndarray] = []
        owner_chunks: list[np.ndarray] = []
        for fact_name in OBSERVATION_FACT_TABLES:
            cols = ["obs_id", "sample_id", "mhc_ids"]
            if fact_name in {"mhc_ms_peptides.parquet", "pmhc_assays.parquet"}:
                cols.append("peptide")
            if fact_name in {"mhc_ms_peptides.parquet", "bulk_ms_peptides.parquet"}:
                cols.append("detected")
            if fact_name == "pmhc_assays.parquet":
                cols.extend(
                    [
                        "value",
                        "qualifier",
                        "qualifier_provenance",
                        "measurement_relation",
                        "value_lower",
                        "value_upper",
                        "operator_review_status",
                    ]
                )
            if fact_name == "processing_assays.parquet":
                cols.append("substrate_protein_id")
            if fact_name == "bulk_ms_peptides.parquet":
                cols.append("is_predicted_restriction")
            if fact_name == "receptor_assays.parquet":
                cols.extend(
                    [
                        "receptor_family",
                        "coreceptor",
                        "antigen_origin",
                        "tcr_sequence_provenance",
                        "receptor_origin",
                        "pmhc_presentation_format",
                        "verification_assay",
                        "curation_confidence_tier",
                        "clonal_frequency",
                    ]
                )
            tbl = pq.read_table(root / fact_name, columns=cols)
            _check_fk_int_column(
                tbl.column("sample_id"), sample_ids, label=f"{fact_name}.sample_id"
            )
            _check_fk_list_int_column(tbl.column("mhc_ids"), mhc_ids, label=f"{fact_name}.mhc_ids")
            if fact_name in {"mhc_ms_peptides.parquet", "pmhc_assays.parquet"} and tbl.num_rows > 0:
                bad_pep_mask = pc.match_substring_regex(tbl.column("peptide"), r"[\s+:]")
                if bool(pc.any(bad_pep_mask).as_py()):
                    bad_samples = pc.unique(
                        pc.filter(tbl.column("peptide"), bad_pep_mask)
                    ).to_pylist()[:5]
                    raise ValueError(
                        f"{fact_name}.peptide contains unstripped PTM suffix or non-peptide "
                        f"token(s) ({bad_samples}) (#1883)"
                    )
            if (
                fact_name in {"mhc_ms_peptides.parquet", "bulk_ms_peptides.parquet"}
                and tbl.num_rows > 0
                and len(unobserved_sample_ids) > 0
            ):
                bad_unobs = pc.and_(
                    tbl.column("detected"),
                    pc.is_in(tbl.column("sample_id"), value_set=unobserved_sample_ids),
                )
                if bool(pc.any(bad_unobs).as_py()):
                    n_bad = int(pc.sum(bad_unobs).as_py() or 0)
                    raise ValueError(
                        f"{fact_name}: {n_bad} detected row(s) belong to sample(s) labeled "
                        f"ms_id_evidence='unobserved' (#1855)"
                    )
            if fact_name == "bulk_ms_peptides.parquet" and tbl.num_rows > 0:
                non_empty = pc.greater(pc.list_value_length(tbl.column("mhc_ids")), 0)
                if bool(pc.any(non_empty).as_py()):
                    raise ValueError(
                        "bulk_ms_peptides.parquet: non-empty mhc_ids found on bulk/non-MHC MS rows"
                    )
                if bool(pc.any(tbl.column("is_predicted_restriction")).as_py()):
                    raise ValueError(
                        "bulk_ms_peptides.parquet: is_predicted_restriction must be False on bulk MS rows"
                    )
            if fact_name == "pmhc_assays.parquet" and tbl.num_rows > 0:
                _check_pmhc_assays(tbl)
            if fact_name == "processing_assays.parquet":
                _check_fk_int_column(
                    tbl.column("substrate_protein_id"),
                    protein_ids,
                    label="processing_assays.substrate_protein_id",
                    allow_null=True,
                )
            if fact_name == "receptor_assays.parquet" and tbl.num_rows > 0:
                for col_name, allowed in (
                    ("receptor_family", RECEPTOR_FAMILY_VALUES),
                    ("coreceptor", CORECEPTOR_VALUES),
                    ("antigen_origin", ANTIGEN_ORIGIN_VALUES),
                    ("tcr_sequence_provenance", TCR_SEQUENCE_PROVENANCE_VALUES),
                    ("receptor_origin", RECEPTOR_ORIGIN_VALUES),
                    ("pmhc_presentation_format", PMHC_PRESENTATION_FORMAT_VALUES),
                    ("verification_assay", VERIFICATION_ASSAY_VALUES),
                    ("curation_confidence_tier", CURATION_CONFIDENCE_TIER_VALUES),
                ):
                    bad_vals = set(pc.unique(tbl.column(col_name)).to_pylist()) - allowed
                    if bad_vals:
                        raise ValueError(
                            f"receptor_assays.{col_name} contains invalid value(s): "
                            f"{sorted(bad_vals)}"
                        )
                cf = tbl.column("clonal_frequency")
                valid_cf = pc.is_valid(cf)
                if bool(pc.any(valid_cf).as_py()):
                    cf_vals = pc.filter(cf, valid_cf)
                    bad_cf = pc.or_(
                        pc.is_nan(cf_vals),
                        pc.or_(pc.less(cf_vals, 0.0), pc.greater(cf_vals, 1.0)),
                    )
                    if bool(pc.any(bad_cf).as_py()):
                        raise ValueError(
                            "receptor_assays.clonal_frequency must be finite and within [0.0, 1.0]"
                        )
            if tbl.num_rows > 0:
                obs_id_chunks.append(tbl.column("obs_id").to_numpy(zero_copy_only=False))

                owner_chunks.append(tbl.column("sample_id").to_numpy(zero_copy_only=False))

        paired_tbl = pq.read_table(
            root / "paired_comparisons.parquet",
            columns=[
                "comparison_id",
                "comparison_type",
                "fc_censor_status",
                "sample_id_a",
                "sample_id_b",
                "mhc_ids",
                "obs_id_a",
                "obs_id_b",
                "peptide",
                "protein_group_id",
                "delta_value",
                "delta_unit",
            ],
        )
        _check_ms_fact_sanity(root, samples_tbl)
        _check_observation_links(root, paired_tbl, obs_id_chunks, owner_chunks)
        if paired_tbl.num_rows > 0:
            missing_analyte = pc.and_(
                pc.equal(paired_tbl.column("peptide"), ""),
                pc.equal(paired_tbl.column("protein_group_id"), ""),
            )
            if bool(pc.any(missing_analyte).as_py()):
                raise ValueError(
                    "paired_comparisons.parquet: blank-peptide comparison missing protein_group_id (#1853)"
                )
            is_lfc_unit = pc.is_in(
                paired_tbl.column("delta_unit"),
                value_set=pa.array(["log2_fold_change", "median_centered_log2_delta"]),
            )
            dv = paired_tbl.column("delta_value")
            lfc_valid = pc.and_(is_lfc_unit, pc.and_(pc.is_valid(dv), pc.is_finite(dv)))
            if bool(pc.any(lfc_valid).as_py()):
                lfc_abs = pc.abs(pc.filter(dv, lfc_valid))
                max_abs_lfc = float(pc.max(lfc_abs).as_py() or 0.0)
                if max_abs_lfc > 30.0:
                    raise ValueError(
                        "paired_comparisons.parquet: implausible log2 fold-change magnitude "
                        f"|delta_value|={max_abs_lfc:.2f} (> 30.0; possible locale decimal corruption, #1875)"
                    )
        cids = np.sort(paired_tbl.column("comparison_id").to_numpy(zero_copy_only=False))
        if len(cids) > 1 and bool(np.any(cids[1:] == cids[:-1])):
            raise ValueError("paired_comparisons.parquet: duplicate comparison_id primary keys")
        bad_ctypes = set(paired_tbl.column("comparison_type").to_pylist()) - COMPARISON_TYPE_VALUES
        if bad_ctypes:
            raise ValueError(
                f"paired_comparisons.comparison_type invalid value(s): {sorted(bad_ctypes)}"
            )
        bad_censor = (
            set(pc.unique(paired_tbl.column("fc_censor_status")).to_pylist())
            - FC_CENSOR_STATUS_VALUES
        )
        if bad_censor:
            raise ValueError(
                f"paired_comparisons.fc_censor_status invalid value(s): {sorted(bad_censor)}"
            )
        _check_fk_int_column(
            paired_tbl.column("sample_id_a"), sample_ids, label="paired_comparisons.sample_id_a"
        )
        _check_fk_int_column(
            paired_tbl.column("sample_id_b"), sample_ids, label="paired_comparisons.sample_id_b"
        )
        _check_fk_list_int_column(
            paired_tbl.column("mhc_ids"), mhc_ids, label="paired_comparisons.mhc_ids"
        )
        known_monomer_ids = _check_monomer_chemistry(root)
        _check_peptide_properties(root, known_monomer_ids=known_monomer_ids)

    return {
        "format": FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "release_dir": str(root),
        "row_counts": row_counts,
        "verified_hashes": check_hashes,
        "verified_foreign_keys": check_foreign_keys,
    }


def _check_ms_fact_sanity(root: Path, samples_tbl: pa.Table) -> None:
    """Streaming MS charge, intensity scale, and zero-variance sanity checks (#1875, #1876, #1878)."""
    sid_to_ds = dict(
        zip(
            samples_tbl.column("sample_id").to_pylist(),
            samples_tbl.column("dataset_id").to_pylist(),
            strict=True,
        )
    )
    linear_units = {
        "arbitrary_intensity",
        "peak_area",
        "tmt_reporter_intensity",
        "copies_per_cell",
        "fmol",
        "relative_abundance",
    }
    cols = [
        "sample_id",
        "precursor_charge",
        "intensity",
        "intensity_unit",
        "quantity_kind",
        "eligibility_status",
    ]
    for fact_name in ("mhc_ms_peptides.parquet", "bulk_ms_peptides.parquet"):
        pf = pq.ParquetFile(root / fact_name)
        if pf.metadata.num_rows == 0:
            continue
        # Track (count, min_val, max_val) per (dataset_id, intensity_unit) on admitted mhc_ms rows.
        ds_unit_stats: dict[tuple[str, str], list[float]] = {}
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            chg = pc.drop_null(batch.column("precursor_charge"))
            if len(chg) > 0:
                bad_chg = pc.or_(pc.less(chg, 1), pc.greater(chg, 10))
                if bool(pc.any(bad_chg).as_py()):
                    bad_vals = sorted(set(pc.filter(chg, bad_chg).to_pylist()))[:5]
                    raise ValueError(
                        f"{fact_name}.precursor_charge contains out-of-range charge state(s) "
                        f"outside [1, 10]: {bad_vals} (#1878)"
                    )

            bdf = batch.to_pandas()
            iv = bdf["intensity"].to_numpy(dtype=np.float64, copy=False)
            iu = bdf["intensity_unit"].astype(str)
            qk = bdf["quantity_kind"].astype(str)
            is_lin = (
                np.isfinite(iv)
                & (qk != "log2_fold_change")
                & (~iu.isin(["log2_fold_change", "log2_intensity"]))
            )
            if not bool(np.any(is_lin)):
                continue
            lin_df = bdf.loc[is_lin]
            lin_iv = lin_df["intensity"].to_numpy(dtype=np.float64, copy=False)
            lin_iu = lin_df["intensity_unit"].astype(str)
            lin_el = lin_df["eligibility_status"].astype(str)

            # Reject negative intensities on strictly non-negative linear MS units.
            nonneg_mask = lin_iu.isin(linear_units).to_numpy(dtype=bool)
            if bool(np.any(nonneg_mask)) and bool(np.any(lin_iv[nonneg_mask] < 0.0)):
                min_v = float(np.min(lin_iv[nonneg_mask]))
                raise ValueError(
                    f"{fact_name}.intensity contains negative value ({min_v:.4g}) on a linear unit"
                )

            # Reject implausible intensity explosions (> 1e14) on admitted rows (#1875).
            adm_mask = (lin_el == "admitted").to_numpy(dtype=bool)
            if bool(np.any(adm_mask)):
                max_v = float(np.max(lin_iv[adm_mask]))
                if max_v > 1e14:
                    bad_pos = int(np.flatnonzero(adm_mask & (lin_iv > 1e14))[0])
                    bad_ds = sid_to_ds.get(int(lin_df["sample_id"].iat[bad_pos]), "unknown")
                    raise ValueError(
                        f"{fact_name}.intensity contains implausible admitted value {max_v:.4g} "
                        f"(> 1e14) in dataset {bad_ds!r} (possible locale decimal corruption, #1875)"
                    )

            if fact_name == "mhc_ms_peptides.parquet" and bool(np.any(adm_mask)):
                adm_df = lin_df.loc[adm_mask].copy()
                adm_df = adm_df[~adm_df["intensity_unit"].astype(str).isin(["", "binary"])]
                if not adm_df.empty:
                    adm_df["_ds"] = adm_df["sample_id"].map(sid_to_ds).fillna("unknown")
                    grp = adm_df.groupby(["_ds", "intensity_unit"], sort=False)["intensity"].agg(
                        ["size", "min", "max"]
                    )
                    for (ds_name, unit_name), row in grp.iterrows():
                        key = (str(ds_name), str(unit_name))
                        cur = ds_unit_stats.get(key)
                        c_n = float(row["size"])
                        c_lo = float(row["min"])
                        c_hi = float(row["max"])
                        if cur is None:
                            ds_unit_stats[key] = [c_n, c_lo, c_hi]
                        else:
                            cur[0] += c_n
                            if c_lo < cur[1]:
                                cur[1] = c_lo
                            if c_hi > cur[2]:
                                cur[2] = c_hi

        if fact_name == "mhc_ms_peptides.parquet":
            for (ds_name, unit_name), (cnt, lo_v, hi_v) in sorted(ds_unit_stats.items()):
                if cnt >= 50 and lo_v == hi_v:
                    raise ValueError(
                        f"{fact_name}: dataset {ds_name!r} has {int(cnt)} constant zero-variance "
                        f"intensity rows (value={lo_v:.6g}, unit={unit_name!r}); presence-only "
                        "tables must emit NULL intensity (#1876)"
                    )


def check_release_split_immutability(
    previous_release_dir: Path | str,
    new_release_dir: Path | str,
) -> dict[str, Any]:
    """Verify that no existing sample changed train/validation/test split across releases (#1879).

    Compares ``samples.parquet`` across ``previous_release_dir`` and ``new_release_dir``
    on ``sample_key`` and raises ``ValueError`` if any shared sample drifted between splits.
    """
    prev_root = Path(previous_release_dir)
    new_root = Path(new_release_dir)
    cols = ["sample_key", "study_id", "dataset_id", "pmid", "split"]
    prev_df = pq.read_table(prev_root / "samples.parquet", columns=cols).to_pandas()
    new_df = pq.read_table(new_root / "samples.parquet", columns=cols).to_pandas()
    merged = prev_df.merge(new_df, on="sample_key", suffixes=("_prev", "_new"))
    drifted = merged[merged["split_prev"] != merged["split_new"]]
    if not drifted.empty:
        summary_rows = (
            drifted.groupby(
                ["study_id_prev", "dataset_id_prev", "split_prev", "split_new"], dropna=False
            )
            .size()
            .reset_index(name="n_samples")
            .sort_values("n_samples", ascending=False)
        )
        details = "; ".join(
            f"{r['study_id_prev']}/{r['dataset_id_prev']}: "
            f"{r['split_prev']}->{r['split_new']} ({int(r['n_samples'])} samples)"
            for _, r in summary_rows.head(10).iterrows()
        )
        raise ValueError(
            f"Split immutability violation between {prev_root.name} and {new_root.name}: "
            f"{len(drifted)}/{len(merged)} common sample(s) moved splits ({details}) (#1879)"
        )
    return {
        "previous_release_dir": str(prev_root),
        "new_release_dir": str(new_root),
        "n_common_samples": len(merged),
        "n_drifted_samples": 0,
    }
