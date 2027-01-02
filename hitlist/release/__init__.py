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

"""Hitlist release: unified star-schema release, bronze cache, and fast proteome mapping (#1740, #1829)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .ms_ontology import (
    DDA_ACQUISITION_SCHEMES,
    DIA_ACQUISITION_SCHEMES,
    MS_ACQUISITION_PARADIGM_VALUES,
    MS_ACQUISITION_SCHEME_TO_PARADIGM,
    MS_ACQUISITION_SCHEME_VALUES,
    MS_ALKYLATION_STATE_VALUES,
    MS_ALKYLATION_TIMING_VALUES,
    MS_ANALYZER_FAMILY_VALUES,
    MS_BINDING_POST_FILTER_VALUES,
    MS_DIA_WINDOW_TIER_VALUES,
    MS_FDR_LEVEL_VALUES,
    MS_FDR_TIER_VALUES,
    MS_FRAGMENTATION_MODE_VALUES,
    MS_ID_EVIDENCE_VALUES,
    MS_ION_MOBILITY_VALUES,
    MS_LABELING_CHEMISTRY_VALUES,
    MS_LIBRARY_PROVENANCE_VALUES,
    MS_PREP_PROTOCOL_VALUES,
    MS_PROTOCOL_COLUMNS,
    MS_QUANT_ION_SOURCE_VALUES,
    MS_REDUCTION_REAGENT_VALUES,
    MS_RESCORING_METHOD_VALUES,
    MS_SAMPLE_FIELD_SPECS,
    MS_SCOPE_VALUES,
    MS_SEARCH_MODE_VALUES,
    TARGETED_ACQUISITION_SCHEMES,
    MsSampleFieldSpec,
    acquisition_scheme_to_paradigm,
    derive_ms_dia_window_tier,
    finalize_sample_ms_protocol,
    normalize_ms_protocol,
    overlay_curated_ms_protocol,
    validate_samples_ms_protocol,
)
from .release import (
    QUANTITATIVE_AFFINITY_ENDPOINTS,
    HitlistRelease,
    exclude_training_pairs,
    open_release,
    write_release,
)
from .schema import (
    BIOPHYSICAL_QUANTITY_VALUES,
    DIMENSION_TABLES,
    EXPRESSION_MODALITY_VALUES,
    EXPRESSION_QUANTITY_TYPE_VALUES,
    FACT_TABLES,
    FORMAT_NAME,
    MONOMER_CHEMISTRY_SCHEMA,
    MONOMER_KIND_VALUES,
    MRNA_ABUNDANCE_COLUMNS,
    OPTIONAL_TABLES,
    PEPTIDE_PROPERTIES_SCHEMA,
    PEPTIDE_PROPERTY_EVAL_REGIME_VALUES,
    PEPTIDE_PROPERTY_NAME_VALUES,
    PEPTIDE_TOPOLOGY_VALUES,
    PROTEIN_ABUNDANCE_COLUMNS,
    PROTEIN_ABUNDANCE_QUANTITY_TYPES,
    PROTEIN_SYNTHESIS_RATE_COLUMNS,
    PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES,
    QUALIFIER_PROVENANCE_VALUES,
    RECEPTOR_FAMILY_VALUES,
    RNA_EXPRESSION_QUANTITY_TYPES,
    SCHEMA_VERSION,
    SMILES_SCOPE_VALUES,
    SPECIMEN_CONTEXT_VALUES,
    TABLE_SCHEMAS,
    TRANSLATION_EFFICIENCY_QUANTITY_TYPES,
    align_table_to_schema,
    check_release_split_immutability,
    empty_table,
    validate_table_schema,
    verify_release_dir,
)
from .vocab import (
    TRANSLATION_EFFICIENCY_SPECS,
    translation_efficiency_to_multiplier,
    validate_translation_efficiency_quantity_type,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BronzeArtifact": (".bronze", "BronzeArtifact"),
    "bronze_root": (".bronze", "bronze_root"),
    "ensure_bronze_table": (".bronze", "ensure_bronze_table"),
    "ingest_iedb_cedar_bronze": (".bronze", "ingest_iedb_cedar_bronze"),
    "ProteomeSourceSpec": (".proteome_mapper", "ProteomeSourceSpec"),
    "build_deduplicated_proteins": (".proteome_mapper", "build_deduplicated_proteins"),
    "map_peptides_fast": (".proteome_mapper", "map_peptides_fast"),
    "build_release": (".collate", "build_release"),
    "build_v2_release": (".collate", "build_v2_release"),
    "fetch_pmid_years_ncbi": (".collate", "fetch_pmid_years_ncbi"),
    "ImgtTcrGermlineCatalog": (".collate", "ImgtTcrGermlineCatalog"),
    "load_monomer_chemistry_entries": (".peptide_properties", "load_monomer_chemistry_entries"),
    "build_monomer_chemistry_table": (".peptide_properties", "build_monomer_chemistry_table"),
    "normalize_prospect_proforma": (".peptide_properties", "normalize_prospect_proforma"),
    "build_peptide_properties_from_prospect": (
        ".peptide_properties",
        "build_peptide_properties_from_prospect",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "BIOPHYSICAL_QUANTITY_VALUES",
    "DDA_ACQUISITION_SCHEMES",
    "DIA_ACQUISITION_SCHEMES",
    "DIMENSION_TABLES",
    "EXPRESSION_MODALITY_VALUES",
    "EXPRESSION_QUANTITY_TYPE_VALUES",
    "FACT_TABLES",
    "FORMAT_NAME",
    "MONOMER_CHEMISTRY_SCHEMA",
    "MONOMER_KIND_VALUES",
    "MRNA_ABUNDANCE_COLUMNS",
    "MS_ACQUISITION_PARADIGM_VALUES",
    "MS_ACQUISITION_SCHEME_TO_PARADIGM",
    "MS_ACQUISITION_SCHEME_VALUES",
    "MS_ALKYLATION_STATE_VALUES",
    "MS_ALKYLATION_TIMING_VALUES",
    "MS_ANALYZER_FAMILY_VALUES",
    "MS_BINDING_POST_FILTER_VALUES",
    "MS_DIA_WINDOW_TIER_VALUES",
    "MS_FDR_LEVEL_VALUES",
    "MS_FDR_TIER_VALUES",
    "MS_FRAGMENTATION_MODE_VALUES",
    "MS_ID_EVIDENCE_VALUES",
    "MS_ION_MOBILITY_VALUES",
    "MS_LABELING_CHEMISTRY_VALUES",
    "MS_LIBRARY_PROVENANCE_VALUES",
    "MS_PREP_PROTOCOL_VALUES",
    "MS_PROTOCOL_COLUMNS",
    "MS_QUANT_ION_SOURCE_VALUES",
    "MS_REDUCTION_REAGENT_VALUES",
    "MS_RESCORING_METHOD_VALUES",
    "MS_SAMPLE_FIELD_SPECS",
    "MS_SCOPE_VALUES",
    "MS_SEARCH_MODE_VALUES",
    "OPTIONAL_TABLES",
    "PEPTIDE_PROPERTIES_SCHEMA",
    "PEPTIDE_PROPERTY_EVAL_REGIME_VALUES",
    "PEPTIDE_PROPERTY_NAME_VALUES",
    "PEPTIDE_TOPOLOGY_VALUES",
    "PROTEIN_ABUNDANCE_COLUMNS",
    "PROTEIN_ABUNDANCE_QUANTITY_TYPES",
    "PROTEIN_SYNTHESIS_RATE_COLUMNS",
    "PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES",
    "QUALIFIER_PROVENANCE_VALUES",
    "QUANTITATIVE_AFFINITY_ENDPOINTS",
    "RECEPTOR_FAMILY_VALUES",
    "RNA_EXPRESSION_QUANTITY_TYPES",
    "SCHEMA_VERSION",
    "SMILES_SCOPE_VALUES",
    "SPECIMEN_CONTEXT_VALUES",
    "TABLE_SCHEMAS",
    "TARGETED_ACQUISITION_SCHEMES",
    "TRANSLATION_EFFICIENCY_QUANTITY_TYPES",
    "TRANSLATION_EFFICIENCY_SPECS",
    "BronzeArtifact",
    "HitlistRelease",
    "ImgtTcrGermlineCatalog",
    "MsSampleFieldSpec",
    "ProteomeSourceSpec",
    "acquisition_scheme_to_paradigm",
    "align_table_to_schema",
    "bronze_root",
    "build_deduplicated_proteins",
    "build_monomer_chemistry_table",
    "build_peptide_properties_from_prospect",
    "build_release",
    "build_v2_release",
    "check_release_split_immutability",
    "derive_ms_dia_window_tier",
    "empty_table",
    "ensure_bronze_table",
    "exclude_training_pairs",
    "fetch_pmid_years_ncbi",
    "finalize_sample_ms_protocol",
    "ingest_iedb_cedar_bronze",
    "load_monomer_chemistry_entries",
    "map_peptides_fast",
    "normalize_ms_protocol",
    "normalize_prospect_proforma",
    "open_release",
    "overlay_curated_ms_protocol",
    "translation_efficiency_to_multiplier",
    "validate_samples_ms_protocol",
    "validate_table_schema",
    "validate_translation_efficiency_quantity_type",
    "verify_release_dir",
    "write_release",
]
