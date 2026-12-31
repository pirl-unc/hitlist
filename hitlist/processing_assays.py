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

"""Unified partial-pathway / stage-isolated antigen processing assay schema & loaders (#1091).

Follows the #986 architecture contract: per-study metadata, pathway scope,
active/absent machinery declarations, explicit processing-stage inclusion/exclusion,
cell/species/MS-instrument provenance, license/availability status, and SHA-256-pinned
source assets live in YAML (:file:`hitlist/data/processing_assays.yaml`) rather than
bespoke per-paper Python modules, and normalized measurements land in one shared
SHA-256-verified modality table (``processing_assays.parquet``).

This module also defines the shared #1091 controlled vocabularies and metadata helpers
imported by :mod:`hitlist.quantitative_ms` so cellular perturbation immunopeptidomes and
cell-free / stage-isolated assays share one consistent training contract for Presto,
aligned with :mod:`hitlist.curation` and :file:`hitlist/data/ms_acquisition.yaml`.
"""

from __future__ import annotations

import contextlib
import ftplib
import hashlib
import io
import json
import math
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .curation import (
    MS1_RESOLUTION_TIER_VALUES,
    MS_ID_EVIDENCE_VALUES,
    classify_alkylation_state,
    classify_ion_mobility_mode,
    classify_ms1_resolution_tier,
    load_ms_acquisition,
    load_pmid_overrides,
    parse_fdr_metadata,
)
from .curation_yaml import load_curation_yaml
from .downloads import data_dir
from .parquet_io import atomic_write_parquet
from .species_contexts import EFFECTOR_RECEPTOR_FAMILY_VALUES

SCHEMA_VERSION: int = 5

#: Allowed processing pathway / assay scope values (#1091, #1097).
PROCESSING_PATHWAY_VALUES: frozenset[str] = frozenset(
    {
        "endogenous_whole_cell",
        "exogenous_peptide_loading",
        "cell_free_proteasome_digest",
        "intracellular_proteasome_mapp",
        "purified_tap_transport",
        "cell_free_erap_digest",
        "cytosolic_extract_rec_mhc_capture",
        "cytosolic_extract_rec_erap_mhc_capture",
        "tapbpr_bound_intermediate",
        "cell_free_endolysosomal_proteolysis",
        "cell_free_reconstituted_class2",
        "allele_chaperone_dependence",
        "purified_mhc_binding",
        "purified_mhc_stability",
        "cellular_mhc_binding",
        "cellular_mhc_stability",
        "lysate_mhc_binding",
        "lysate_mhc_stability",
        "innate_receptor_binding",
        "innate_receptor_activation",
        "synthetic_ms_library",
        "bulk_proteome",
        "unknown",
    }
)

#: Canonical antigen-processing & detection stages that an assay includes or bypasses (#1091).
PROCESSING_STAGE_VALUES: frozenset[str] = frozenset(
    {
        "proteasome",
        "cytosolic_peptidases",
        "tap_transport",
        "erap_trimming",
        "plc_tapasin_editing",
        "tapbpr_editing",
        "endolysosomal_proteolysis",
        "cd74_clip",
        "hla_dm_do_editing",
        "mhc_binding",
        "ms_detection",
    }
)

#: Default (included_stages, excluded_stages) per processing pathway for Class I / general assays.
DEFAULT_PATHWAY_STAGES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "endogenous_whole_cell": (
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "mhc_binding",
            "ms_detection",
        ),
        (),
    ),
    "exogenous_peptide_loading": (
        ("mhc_binding", "ms_detection"),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
        ),
    ),
    "cell_free_proteasome_digest": (
        ("proteasome", "ms_detection"),
        (
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "mhc_binding",
        ),
    ),
    "intracellular_proteasome_mapp": (
        ("proteasome", "ms_detection"),
        (
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "mhc_binding",
        ),
    ),
    "purified_tap_transport": (
        ("tap_transport",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "mhc_binding",
            "ms_detection",
        ),
    ),
    "cell_free_erap_digest": (
        ("erap_trimming",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "mhc_binding",
            "ms_detection",
        ),
    ),
    "cytosolic_extract_rec_mhc_capture": (
        ("proteasome", "cytosolic_peptidases", "mhc_binding", "ms_detection"),
        ("tap_transport", "erap_trimming", "plc_tapasin_editing"),
    ),
    "cytosolic_extract_rec_erap_mhc_capture": (
        ("proteasome", "cytosolic_peptidases", "erap_trimming", "mhc_binding", "ms_detection"),
        ("tap_transport", "plc_tapasin_editing"),
    ),
    "tapbpr_bound_intermediate": (
        ("tapbpr_editing", "mhc_binding"),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "ms_detection",
        ),
    ),
    "cell_free_endolysosomal_proteolysis": (
        ("endolysosomal_proteolysis",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "cd74_clip",
            "hla_dm_do_editing",
            "mhc_binding",
        ),
    ),
    "cell_free_reconstituted_class2": (
        ("endolysosomal_proteolysis", "hla_dm_do_editing", "mhc_binding", "ms_detection"),
        ("cd74_clip",),
    ),
    "allele_chaperone_dependence": (
        ("plc_tapasin_editing", "mhc_binding"),
        ("ms_detection",),
    ),
    "purified_mhc_binding": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "endolysosomal_proteolysis",
            "cd74_clip",
            "hla_dm_do_editing",
            "ms_detection",
        ),
    ),
    "purified_mhc_stability": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "endolysosomal_proteolysis",
            "cd74_clip",
            "hla_dm_do_editing",
            "ms_detection",
        ),
    ),
    "cellular_mhc_binding": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "ms_detection",
        ),
    ),
    "cellular_mhc_stability": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "ms_detection",
        ),
    ),
    "lysate_mhc_binding": (
        ("mhc_binding",),
        (
            "proteasome",
            "tap_transport",
            "ms_detection",
        ),
    ),
    "lysate_mhc_stability": (
        ("mhc_binding",),
        (
            "proteasome",
            "tap_transport",
            "ms_detection",
        ),
    ),
    "innate_receptor_binding": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "endolysosomal_proteolysis",
            "cd74_clip",
            "hla_dm_do_editing",
            "ms_detection",
        ),
    ),
    "innate_receptor_activation": (
        ("mhc_binding",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "endolysosomal_proteolysis",
            "cd74_clip",
            "hla_dm_do_editing",
            "ms_detection",
        ),
    ),
    "synthetic_ms_library": (
        ("ms_detection",),
        (
            "proteasome",
            "cytosolic_peptidases",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "endolysosomal_proteolysis",
            "cd74_clip",
            "hla_dm_do_editing",
            "mhc_binding",
        ),
    ),
    "bulk_proteome": (
        ("ms_detection",),
        (
            "tap_transport",
            "erap_trimming",
            "plc_tapasin_editing",
            "tapbpr_editing",
            "cd74_clip",
            "hla_dm_do_editing",
            "mhc_binding",
        ),
    ),
    "unknown": ((), ()),
}

_CLASS_II_WHOLE_CELL_STAGES: tuple[tuple[str, ...], tuple[str, ...]] = (
    (
        "endolysosomal_proteolysis",
        "cd74_clip",
        "hla_dm_do_editing",
        "mhc_binding",
        "ms_detection",
    ),
    ("tap_transport", "erap_trimming", "plc_tapasin_editing", "tapbpr_editing"),
)

#: Allowed MHC construct provenance values (#1091, #1097, #1126).
MHC_CONSTRUCT_VALUES: frozenset[str] = frozenset(
    {
        "native_endogenous",
        "mhc_transfectant",
        "mhc_transgenic",
        "soluble_recombinant",
        "disulfide_empty_recombinant",
        "tapbpr_assisted_recombinant",
        "uv_exchange_recombinant",
        "yeast_display_single_chain",
        "yeast_display_decoupled_peptide",
        "cell_surface_pulsed",
        "none",
        "unknown",
    }
)

#: Allowed MHC construct architecture classes (#1126).
MHC_CONSTRUCT_ARCHITECTURE_VALUES: frozenset[str] = frozenset(
    {
        "native_class1_heavy_b2m",
        "native_class2_heterodimer",
        "engineered_single_chain_class2",
        "engineered_single_chain_trimer_class1",
        "engineered_disulfide_empty_class1",
        "chimeric_groove_swap",
        "unknown",
    }
)

#: Allowed peptide/protein extraction method values (#1097).
EXTRACTION_METHOD_VALUES: frozenset[str] = frozenset(
    {
        "whole_cell_ip",
        "proteasome_mapp_ip",
        "mild_acid_elution",
        "digitonin_cytosol",
        "acid_heat_extract",
        "whole_cell_lysate",
        "microsomal_membrane",
        "purified_in_vitro",
        "biofluid_native",
        "synthetic_pool",
        "unknown",
    }
)

#: Allowed paired-arm perturbation modes (#1091, #1093-#1096).
PERTURBATION_MODE_VALUES: frozenset[str] = frozenset(
    {
        "",
        "none",
        "knockout",
        "knockdown",
        "overexpression",
        "transfection",
        "rescue",
        "inhibitor",
        "viral_inhibitor",
        "allotype_variant",
        "gain_of_function",
        "loss_of_function",
        "cytokine",
        "absent_vs_present",
        "drug",
        "infection",
        "other",
    }
)

#: Allowed proteasome splicing classifications (#1091, #1092).
SPLICE_TYPE_VALUES: frozenset[str] = frozenset({"", "none", "cis", "trans", "unknown"})

#: Allowed stage-isolated measurement endpoint families (#1091-#1097).
ENDPOINT_FAMILY_VALUES: frozenset[str] = frozenset(
    {
        "proteasome_cleavage",
        "tap_ic50",
        "tap_affinity",
        "tap_translocation",
        "erap_trimming_rate",
        "erap_endpoint_fraction",
        "erap_kinetic_parameter",
        "erap_time_course",
        "mhc_capture_detection",
        "mhc_capture_intensity",
        "endolysosomal_cleavage",
        "class2_cell_free_detection",
        "tapasin_dependence_score",
        "nkg2_cd94_binding",
        "nkg2_cd94_activation",
        "kir_binding",
        "nk_degranulation_ifng",
        "mhc_surface_stabilization",
        "yeast_display_mhc_binding",
        "mhc_binding_ic50",
        "peptide_microarray_fluorescence",
        "synthetic_ms1_response",
        "small_molecule_reporter",
        "other",
    }
)

#: Allowed inequality qualifiers for affinity / threshold endpoints.
QUALIFIER_VALUES: frozenset[str] = frozenset({"", "=", "<", "<=", ">", ">="})

#: Shared explicit value-status states (missing is NEVER silently coerced to 0).
ASSAY_VALUE_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "observed",
        "missing",
        "below_lod",
        "below_lloq",
        "zero_reported",
        "failed_qc",
        "unsearched",
        "non_numeric",
        "predicted_not_measured",
    }
)

#: Shared explicit LoD / LLOQ provenance basis values (#1120).
LOD_BASIS_VALUES: frozenset[str] = frozenset(
    {
        "reported_lloq",
        "reported_lod",
        "empirical_run_min",
        "unreported_not_detected",
        "not_applicable",
    }
)

#: Allowed MS1 resolution tier values (extends ``curation.MS1_RESOLUTION_TIER_VALUES`` with ``non_ms``).
ASSAY_MS1_RESOLUTION_TIER_VALUES: frozenset[str] = frozenset(
    (*MS1_RESOLUTION_TIER_VALUES, "non_ms")
)

#: Allowed MS identification evidence modes (aligned verbatim with ``curation.MS_ID_EVIDENCE_VALUES``).
ASSAY_MS_ID_EVIDENCE_VALUES: frozenset[str] = frozenset(MS_ID_EVIDENCE_VALUES)

#: Allowed effector receptor / coreceptor families on processing/innate assays (empty when none) (#1128).
ASSAY_EFFECTOR_RECEPTOR_FAMILY_VALUES: frozenset[str] = frozenset(
    ("", *EFFECTOR_RECEPTOR_FAMILY_VALUES)
)

#: Canonical column order for ``processing_assays.parquet`` (#1091, #1128).
PROCESSING_ASSAY_COLUMNS: tuple[str, ...] = (
    # Identity & primary-source provenance
    "assay_record_id",
    "assay_record_id_aliases",
    "dataset_id",
    "pmid",
    "doi",
    "study_label",
    "source_accession",
    "source_file",
    "source_locator",
    "source_url",
    "source_sha256",
    # Pathway & antigen-processing stage scope (#1091 #1, #1097)
    "processing_pathway",
    "included_processing_stages",
    "excluded_processing_stages",
    "active_machinery",
    "absent_machinery",
    "mhc_construct",
    "mhc_construct_architecture",
    "grooves_on_same_chain",
    "peptide_covalently_tethered",
    "extraction_method",
    "tapbpr_present",
    # Species, cell, tissue, MHC domain & effector-receptor identity (#1091, #1128)
    "organism_name",
    "source_organism",
    "mhc_species",
    "mhc_groove_species",
    "mhc_stalk_species",
    "mhc_stalk_allele",
    "b2m_species",
    "effector_species",
    "effector_receptor_family",
    "effector_receptor_name",
    "effector_receptor_reported_raw",
    "coreceptor",
    "receptor_gene",
    "cell_line_name",
    "source_tissue",
    "mhc_class",
    "mhc_allele_set",
    # Paired-arm & perturbation contrast linkage (#1091 #2)
    "contrast_group_id",
    "arm_id",
    "control_arm_id",
    "perturbation_target",
    "perturbation_mode",
    "inhibitor_compound",
    "inhibitor_concentration_um",
    "analyte_concentration_um",
    "analyte_concentration_raw",
    "analyte_concentration_unit_raw",
    # Biochemical & substrate provenance (#1091 #3)
    "enzyme_isoform",
    "peptide",
    "precursor_sequence",
    "peptide_modifications_raw",
    "substrate_sequence",
    "substrate_uniprot",
    "substrate_id",
    "start_pos",
    "end_pos",
    "n_flank_15",
    "c_flank_15",
    "is_substrate_n_term",
    "is_substrate_c_term",
    "is_spliced",
    "splice_type",
    "temperature_c",
    "ph",
    "incubation_time_min",
    # MS / analytical acquisition provenance (aligned with ms_acquisition.yaml & samples.parquet)
    "instrument",
    "acquisition_mode",
    "ms1_resolution_tier",
    "prep_protocol",
    "ip_antibody",
    "search_engine",
    "ms_id_evidence",
    # Quantitative measurement & censoring
    "endpoint",
    "assay_method",
    "quant_value",
    "quant_raw",
    "quant_unit",
    "qualifier",
    "value_status",
    "lod_value",
    "lloq_value",
    "upper_bound_value",
    "lod_basis",
    "log2_fc_vs_control",
    "display_enrichment_score",
    "enrichment_round",
    "adj_pvalue",
    "replicate_id",
    "eligibility_status",
    "source_conflict_note",
)

_FLOAT_COLUMNS: frozenset[str] = frozenset(
    {
        "inhibitor_concentration_um",
        "analyte_concentration_um",
        "temperature_c",
        "ph",
        "incubation_time_min",
        "quant_value",
        "lod_value",
        "lloq_value",
        "upper_bound_value",
        "log2_fc_vs_control",
        "display_enrichment_score",
        "adj_pvalue",
    }
)
_INT_COLUMNS: frozenset[str] = frozenset({"pmid", "start_pos", "end_pos", "enrichment_round"})
_BOOL_COLUMNS: frozenset[str] = frozenset(
    {
        "tapbpr_present",
        "grooves_on_same_chain",
        "peptide_covalently_tethered",
        "is_substrate_n_term",
        "is_substrate_c_term",
        "is_spliced",
    }
)
_NULLABLE_STRING_COLUMNS: frozenset[str] = frozenset({"coreceptor", "receptor_gene"})


def normalize_machinery_tokens(value: object) -> str:
    """Normalize a machinery or stage list / ``;``-separated string into sorted unique tokens."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    tokens: set[str] = set()
    if isinstance(value, str):
        parts: Iterable[object] = value.split(";")
    elif isinstance(value, Iterable):
        parts = value
    else:
        parts = (value,)
    for part in parts:
        cleaned = str(part or "").strip()
        if cleaned:
            tokens.add(cleaned)
    return ";".join(sorted(tokens))


def split_machinery_tokens(value: object) -> frozenset[str]:
    """Return the set of component/stage tokens from a cell value."""
    normalized = normalize_machinery_tokens(value)
    if not normalized:
        return frozenset()
    return frozenset(normalized.split(";"))


def derive_mhc_construct_architecture(mhc_construct: str, mhc_class: str = "") -> str:
    """Derive canonical :data:`MHC_CONSTRUCT_ARCHITECTURE_VALUES` from construct + MHC class (#1126)."""
    con = str(mhc_construct or "").strip()
    cls = str(mhc_class or "").strip().upper()
    if con == "yeast_display_single_chain":
        if cls == "II":
            return "engineered_single_chain_class2"
        if cls == "I":
            return "engineered_single_chain_trimer_class1"
        return "unknown"
    if con == "yeast_display_decoupled_peptide":
        if cls == "II":
            return "native_class2_heterodimer"
        if cls == "I":
            return "native_class1_heavy_b2m"
        return "unknown"
    if con == "disulfide_empty_recombinant":
        return "engineered_disulfide_empty_class1"
    if con in {
        "native_endogenous",
        "mhc_transfectant",
        "mhc_transgenic",
        "soluble_recombinant",
        "tapbpr_assisted_recombinant",
        "uv_exchange_recombinant",
        "cell_surface_pulsed",
    }:
        if cls == "I":
            return "native_class1_heavy_b2m"
        if cls == "II":
            return "native_class2_heterodimer"
    return "unknown"


def derive_grooves_on_same_chain(architecture: str) -> bool | None:
    """Derive ``grooves_on_same_chain`` boolean from construct architecture (#1126)."""
    arch = str(architecture or "").strip()
    if arch in {
        "native_class1_heavy_b2m",
        "engineered_single_chain_class2",
        "engineered_single_chain_trimer_class1",
        "engineered_disulfide_empty_class1",
    }:
        return True
    if arch == "native_class2_heterodimer":
        return False
    return None


def derive_peptide_covalently_tethered(mhc_construct: str) -> bool | None:
    """Derive ``peptide_covalently_tethered`` boolean from MHC construct (#1126)."""
    con = str(mhc_construct or "").strip()
    if con == "yeast_display_single_chain":
        return True
    if con in {
        "yeast_display_decoupled_peptide",
        "native_endogenous",
        "mhc_transfectant",
        "mhc_transgenic",
        "soluble_recombinant",
        "disulfide_empty_recombinant",
        "tapbpr_assisted_recombinant",
        "uv_exchange_recombinant",
        "cell_surface_pulsed",
    }:
        return False
    return None


def validate_machinery_disjoint(active_series: pd.Series, absent_series: pd.Series) -> None:
    """Assert that no row lists the same machinery component in both active and absent sets."""
    seen: set[tuple[str, str]] = set()
    for idx, (act_raw, abs_raw) in enumerate(
        zip(
            active_series.astype("string").fillna(""),
            absent_series.astype("string").fillna(""),
        )
    ):
        if not act_raw or not abs_raw:
            continue
        pair = (act_raw, abs_raw)
        if pair in seen:
            continue
        seen.add(pair)
        overlap = split_machinery_tokens(act_raw) & split_machinery_tokens(abs_raw)
        if overlap:
            raise ValueError(
                f"Row {idx} lists machinery component(s) in both active_machinery and "
                f"absent_machinery: {sorted(overlap)}"
            )


def validate_processing_stages(included_series: pd.Series, excluded_series: pd.Series) -> None:
    """Validate stage tokens against :data:`PROCESSING_STAGE_VALUES` and enforce disjointness."""
    seen: set[tuple[str, str]] = set()
    for idx, (inc_raw, exc_raw) in enumerate(
        zip(
            included_series.astype("string").fillna(""),
            excluded_series.astype("string").fillna(""),
        )
    ):
        pair = (inc_raw, exc_raw)
        if pair in seen:
            continue
        seen.add(pair)
        inc = split_machinery_tokens(inc_raw)
        exc = split_machinery_tokens(exc_raw)
        bad_inc = inc - PROCESSING_STAGE_VALUES
        if bad_inc:
            raise ValueError(
                f"Row {idx} has invalid included_processing_stages token(s): {sorted(bad_inc)}"
            )
        bad_exc = exc - PROCESSING_STAGE_VALUES
        if bad_exc:
            raise ValueError(
                f"Row {idx} has invalid excluded_processing_stages token(s): {sorted(bad_exc)}"
            )
        overlap = inc & exc
        if overlap:
            raise ValueError(
                f"Row {idx} lists stage(s) in both included_processing_stages and "
                f"excluded_processing_stages: {sorted(overlap)}"
            )


def derive_processing_stages(
    processing_pathway: str,
    *,
    mhc_class: str = "",
    absent_machinery: object = None,
    active_machinery: object = None,
) -> tuple[str, str]:
    """Derive canonical ``(included_processing_stages, excluded_processing_stages)`` for a row."""
    pw = str(processing_pathway or "unknown").strip() or "unknown"
    if pw == "endogenous_whole_cell" and str(mhc_class or "").strip().upper() == "II":
        base_inc, base_exc = _CLASS_II_WHOLE_CELL_STAGES
    else:
        base_inc, base_exc = DEFAULT_PATHWAY_STAGES.get(pw, ((), ()))

    inc = set(base_inc)
    exc = set(base_exc)
    absent = split_machinery_tokens(absent_machinery)
    active = split_machinery_tokens(active_machinery)

    # Reflect explicit single-stage KOs / exclusions in cellular arms.
    if absent & {"TAP1", "TAP2"}:
        inc.discard("tap_transport")
        exc.add("tap_transport")
    if "TAPBP" in absent:
        inc.discard("plc_tapasin_editing")
        exc.add("plc_tapasin_editing")
    if "TAPBPR" in absent or "TAPBPL" in absent:
        inc.discard("tapbpr_editing")
        exc.add("tapbpr_editing")
    if "ERAP1" in absent and "ERAP2" in absent:
        inc.discard("erap_trimming")
        exc.add("erap_trimming")
    if "CD74" in absent:
        inc.discard("cd74_clip")
        exc.add("cd74_clip")
    if absent & {"HLA-DM", "HLA-DMA", "HLA-DMB"}:
        inc.discard("hla_dm_do_editing")
        exc.add("hla_dm_do_editing")

    # Reflect explicit active chaperones if declared.
    if active & {"TAPBPR", "TAPBPL"}:
        exc.discard("tapbpr_editing")
        inc.add("tapbpr_editing")

    return normalize_machinery_tokens(inc), normalize_machinery_tokens(exc)


_MERGED_PMID_MS_ACQUISITION_KEYS: tuple[str, ...] = (
    "instrument",
    "fragmentation",
    "acquisition_mode",
    "ms1_resolution_tier",
    "prep_protocol",
    "ip_antibody",
    "search_engine",
    "search_mode",
    "fdr",
    "fdr_level",
    "search_modifications",
    "alkylation_state",
    "labeling",
    "ion_mobility_mode",
    "faims_cv_voltages",
)


def lookup_pmid_ms_acquisition(pmid: object) -> dict[str, Any]:
    """Look up primary-source MS acquisition defaults by PMID.

    Merges curated study entries in ``pmid_overrides.yaml`` on top of
    ``ms_acquisition.yaml`` and derives canonical ``alkylation_state``,
    ``fdr_tier``, ``ion_mobility_mode``, and ``faims_cv_voltages`` so
    ``quantitative_ms`` and ``processing_assays`` stay consistent with
    ``samples.parquet`` (#1272).
    """
    if pmid is None or (isinstance(pmid, float) and math.isnan(pmid)):
        return {}
    try:
        pmid_int = int(str(pmid))
    except (TypeError, ValueError):
        return {}
    merged: dict[str, Any] = dict(load_ms_acquisition().get("pmids", {}).get(pmid_int, {}))
    override_entry = load_pmid_overrides().get(pmid_int) or {}
    for key in _MERGED_PMID_MS_ACQUISITION_KEYS:
        val = override_entry.get(key)
        if val not in (None, "", []):
            merged[key] = val
    if not merged:
        return {}
    explicit_alk = merged.get("alkylation_state")
    merged["alkylation_state"] = classify_alkylation_state(
        merged.get("search_modifications"),
        explicit_state=str(explicit_alk) if explicit_alk is not None else None,
    )
    _, _, fdr_tier, _ = parse_fdr_metadata(
        str(merged.get("fdr")) if merged.get("fdr") is not None else None,
        explicit_level=str(merged.get("fdr_level"))
        if merged.get("fdr_level") is not None
        else None,
    )
    merged["fdr_tier"] = fdr_tier
    faims_cv = str(merged.get("faims_cv_voltages") or "").strip()
    merged["faims_cv_voltages"] = faims_cv
    explicit_im = merged.get("ion_mobility_mode")
    merged["ion_mobility_mode"] = classify_ion_mobility_mode(
        str(merged.get("instrument") or ""),
        str(merged.get("acquisition_mode") or ""),
        explicit_mode=str(explicit_im) if explicit_im is not None else None,
        faims_cv_voltages=faims_cv,
    )
    return merged


def resolve_ms1_resolution_tier(
    instrument: str | None,
    *,
    explicit_tier: str | None = None,
    acquisition_mode: str | None = None,
) -> str:
    """Resolve MS1 resolution tier consistently with :func:`hitlist.curation.classify_ms1_resolution_tier`."""
    tier = str(explicit_tier or "").strip()
    if tier == "non_ms":
        return "non_ms"
    if str(acquisition_mode or "").strip().lower() == "non_ms":
        return "non_ms"
    return classify_ms1_resolution_tier(instrument, explicit_tier=tier or None)


def index_source_assets(entry: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Map ``filename -> {url, sha256}`` for pinned assets declared on a YAML study entry."""
    out: dict[str, dict[str, str]] = {}
    for asset in entry.get("source_assets") or ():
        parent_url = str(asset.get("url") or "")
        fname = str(asset.get("filename") or "").strip()
        if fname:
            out[fname] = {
                "url": parent_url,
                "sha256": str(asset.get("sha256") or ""),
            }
        for member in asset.get("remote_zip_members") or ():
            mfname = str(member.get("filename") or "").strip()
            if mfname:
                out[mfname] = {
                    "url": parent_url,
                    "sha256": str(member.get("sha256") or ""),
                }
    return out


def _registry_path() -> Path:
    return Path(__file__).parent / "data" / "processing_assays.yaml"


def processing_assays_path() -> Path:
    """Default path for the shared ``processing_assays.parquet`` modality table."""
    return data_dir() / "processing_assays" / "processing_assays.parquet"


def processing_assays_meta_path() -> Path:
    """Default path for the SHA-256 manifest sidecar of ``processing_assays.parquet``."""
    return data_dir() / "processing_assays" / "processing_assays_meta.json"


def _deterministic_assay_record_id(dataset_id: str, parts: tuple[object, ...]) -> str:
    digest = hashlib.sha256(
        "\x1f".join([dataset_id, *(str(p or "") for p in parts)]).encode("utf-8")
    ).hexdigest()[:16]
    return f"pa:{dataset_id}:{digest}"


#: Allowed optional explicit study_label_kind classifications (#1255).
STUDY_LABEL_KIND_VALUES: frozenset[str] = frozenset(
    {
        "author",
        "consortium",
        "resource",
        "journal",
        "cell_line",
        "cohort",
        "accession",
    }
)


def validate_study_label_metadata(dataset_id: str, entry: Mapping[str, Any]) -> None:
    """Validate optional ``study_label_aliases`` and ``study_label_kind`` metadata (#1255)."""
    study_label = str(entry.get("study_label") or "").strip()
    kind = str(entry.get("study_label_kind") or "").strip()
    if kind and kind not in STUDY_LABEL_KIND_VALUES:
        raise ValueError(
            f"Dataset {dataset_id!r} declares unknown study_label_kind {kind!r}; "
            f"expected one of {sorted(STUDY_LABEL_KIND_VALUES)}"
        )
    if "study_label_aliases" in entry and entry["study_label_aliases"] is not None:
        raw_aliases = entry["study_label_aliases"]
        if not isinstance(raw_aliases, list):
            raise ValueError(
                f"Dataset {dataset_id!r} field 'study_label_aliases' must be a list of strings"
            )
        seen: set[str] = set()
        for idx, alias in enumerate(raw_aliases):
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(
                    f"Dataset {dataset_id!r} study_label_aliases[{idx}] must be a non-empty string"
                )
            cleaned = alias.strip()
            if study_label and cleaned == study_label:
                raise ValueError(
                    f"Dataset {dataset_id!r} study_label_aliases[{idx}] duplicates study_label "
                    f"{study_label!r}"
                )
            if cleaned in seen:
                raise ValueError(
                    f"Dataset {dataset_id!r} study_label_aliases contains duplicate {cleaned!r}"
                )
            seen.add(cleaned)
    if "author_surname_aliases" in entry and entry["author_surname_aliases"] is not None:
        raw_surname_aliases = entry["author_surname_aliases"]
        if not isinstance(raw_surname_aliases, list):
            raise ValueError(
                f"Dataset {dataset_id!r} field 'author_surname_aliases' must be a list of strings"
            )
        for idx, alias in enumerate(raw_surname_aliases):
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(
                    f"Dataset {dataset_id!r} author_surname_aliases[{idx}] must be a non-empty "
                    "string"
                )


@lru_cache(maxsize=4)
def load_processing_assays_registry(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate the YAML partial-pathway processing assay study registry."""
    target = Path(path) if path is not None else _registry_path()
    payload = load_curation_yaml(target) or {}
    studies = payload.get("studies") or []
    by_id: dict[str, dict[str, Any]] = {}
    for entry in studies:
        ds_id = str(entry.get("dataset_id") or "").strip()
        if not ds_id:
            raise ValueError(f"Entry in {target} missing required 'dataset_id'")
        if ds_id in by_id:
            raise ValueError(f"Duplicate dataset_id {ds_id!r} in {target}")
        validate_study_label_metadata(ds_id, entry)
        pathway = str(entry.get("processing_pathway") or "unknown").strip()
        if pathway not in PROCESSING_PATHWAY_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown processing_pathway {pathway!r}")
        construct = str(entry.get("mhc_construct") or "unknown").strip()
        if construct not in MHC_CONSTRUCT_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown mhc_construct {construct!r}")
        extraction = str(entry.get("extraction_method") or "unknown").strip()
        if extraction not in EXTRACTION_METHOD_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown extraction_method {extraction!r}")
        active = split_machinery_tokens(entry.get("active_machinery"))
        absent = split_machinery_tokens(entry.get("absent_machinery"))
        overlap = active & absent
        if overlap:
            raise ValueError(
                f"Dataset {ds_id!r} declares overlapping active/absent machinery: {sorted(overlap)}"
            )
        inc_stages = split_machinery_tokens(entry.get("included_processing_stages"))
        exc_stages = split_machinery_tokens(entry.get("excluded_processing_stages"))
        bad_stages = (inc_stages | exc_stages) - PROCESSING_STAGE_VALUES
        if bad_stages:
            raise ValueError(
                f"Dataset {ds_id!r} declares unknown processing stage(s): {sorted(bad_stages)}"
            )
        if inc_stages & exc_stages:
            raise ValueError(
                f"Dataset {ds_id!r} declares overlapping included/excluded stages: "
                f"{sorted(inc_stages & exc_stages)}"
            )
        tier = str(entry.get("ms1_resolution_tier") or "").strip()
        if tier and tier not in ASSAY_MS1_RESOLUTION_TIER_VALUES:
            raise ValueError(f"Dataset {ds_id!r} declares unknown ms1_resolution_tier {tier!r}")
        for endpoint in entry.get("endpoints") or ():
            if endpoint not in ENDPOINT_FAMILY_VALUES:
                raise ValueError(f"Dataset {ds_id!r} declares unknown endpoint {endpoint!r}")
        for idx, rule in enumerate(entry.get("lod_bounds") or ()):
            basis = str(rule.get("lod_basis") or "").strip()
            if basis not in {"reported_lloq", "reported_lod"}:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] invalid lod_basis {basis!r}; "
                    "expected 'reported_lloq' or 'reported_lod'"
                )
            ep_filter = str(rule.get("endpoint") or "").strip()
            if ep_filter and ep_filter not in ENDPOINT_FAMILY_VALUES:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] unknown endpoint {ep_filter!r}"
                )
            lod_v = rule.get("lod_value")
            lloq_v = rule.get("lloq_value")
            if lod_v is not None and (not isinstance(lod_v, (int, float)) or float(lod_v) <= 0.0):
                raise ValueError(f"Dataset {ds_id!r} lod_bounds[{idx}] lod_value must be > 0")
            if lloq_v is not None and (
                not isinstance(lloq_v, (int, float)) or float(lloq_v) <= 0.0
            ):
                raise ValueError(f"Dataset {ds_id!r} lod_bounds[{idx}] lloq_value must be > 0")
            if basis == "reported_lloq" and lloq_v is None:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] requires lloq_value for 'reported_lloq'"
                )
            if basis == "reported_lod" and lod_v is None:
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] requires lod_value for 'reported_lod'"
                )
            if lod_v is not None and lloq_v is not None and float(lod_v) > float(lloq_v):
                raise ValueError(
                    f"Dataset {ds_id!r} lod_bounds[{idx}] lod_value ({lod_v}) > lloq_value ({lloq_v})"
                )
        by_id[ds_id] = dict(entry)
    return by_id


def ingestible_processing_assay_datasets() -> list[str]:
    """Return ordered list of registered ``dataset_id`` values with active ingestion adapters."""
    registry = load_processing_assays_registry()
    return [
        ds_id
        for ds_id, entry in registry.items()
        if str(entry.get("ingestion_status") or "") == "ingestible"
    ]


def empty_processing_assays_frame() -> pd.DataFrame:
    """Return an empty DataFrame matching :data:`PROCESSING_ASSAY_COLUMNS`."""
    data: dict[str, pd.Series] = {}
    for col in PROCESSING_ASSAY_COLUMNS:
        if col in _FLOAT_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _INT_COLUMNS:
            data[col] = pd.Series(dtype="Int64")
        elif col in _BOOL_COLUMNS:
            data[col] = pd.Series(dtype="boolean")
        else:
            data[col] = pd.Series(dtype="string")
    return pd.DataFrame(data)


def validate_lod_bounds_frame(df: pd.DataFrame, *, allow_upper_bound: bool = False) -> None:
    """Validate explicit ``lod_basis``, ``lod_value``, ``lloq_value`` (and optional upper bound) (#1120)."""
    basis_s = df["lod_basis"].astype("string").fillna("")
    invalid_basis = set(basis_s.unique()) - LOD_BASIS_VALUES
    if invalid_basis:
        raise ValueError(f"Invalid lod_basis value(s): {sorted(invalid_basis)}")

    lod_s = pd.to_numeric(df["lod_value"], errors="coerce")
    lloq_s = pd.to_numeric(df["lloq_value"], errors="coerce")

    bad_lloq = basis_s.eq("reported_lloq") & lloq_s.isna()
    if bad_lloq.any():
        raise ValueError(
            f"{int(bad_lloq.sum())} row(s) have lod_basis='reported_lloq' with missing lloq_value"
        )
    bad_lod = basis_s.isin({"reported_lod", "empirical_run_min"}) & lod_s.isna()
    if bad_lod.any():
        raise ValueError(
            f"{int(bad_lod.sum())} row(s) have lod_basis in {{'reported_lod', 'empirical_run_min'}} "
            "with missing lod_value"
        )
    bad_none = basis_s.isin({"unreported_not_detected", "not_applicable"}) & (
        lod_s.notna() | lloq_s.notna()
    )
    if bad_none.any():
        raise ValueError(
            f"{int(bad_none.sum())} row(s) have lod_basis in "
            "{'unreported_not_detected', 'not_applicable'} with non-NaN lod_value/lloq_value"
        )
    bad_order = lod_s.notna() & lloq_s.notna() & (lod_s > lloq_s)
    if bad_order.any():
        raise ValueError(f"{int(bad_order.sum())} row(s) have lod_value > lloq_value")

    if allow_upper_bound and "upper_bound_value" in df.columns:
        up_s = pd.to_numeric(df["upper_bound_value"], errors="coerce")
        bad_up = lod_s.notna() & up_s.notna() & (lod_s > up_s)
        if bad_up.any():
            raise ValueError(f"{int(bad_up.sum())} row(s) have lod_value > upper_bound_value")


def validate_processing_assays_frame(df: pd.DataFrame) -> None:
    """Validate unified partial-pathway assay schema, enums, machinery/stage disjointness, and bounds."""
    missing_cols = [c for c in PROCESSING_ASSAY_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"processing_assays frame missing required columns: {missing_cols}")
    if df.empty:
        return

    enum_checks = (
        ("processing_pathway", PROCESSING_PATHWAY_VALUES),
        ("mhc_construct", MHC_CONSTRUCT_VALUES),
        ("mhc_construct_architecture", MHC_CONSTRUCT_ARCHITECTURE_VALUES),
        ("extraction_method", EXTRACTION_METHOD_VALUES),
        ("perturbation_mode", PERTURBATION_MODE_VALUES),
        ("splice_type", SPLICE_TYPE_VALUES),
        ("endpoint", ENDPOINT_FAMILY_VALUES),
        ("qualifier", QUALIFIER_VALUES),
        ("value_status", ASSAY_VALUE_STATUS_VALUES),
        ("ms1_resolution_tier", ASSAY_MS1_RESOLUTION_TIER_VALUES),
        ("ms_id_evidence", ASSAY_MS_ID_EVIDENCE_VALUES),
        ("effector_receptor_family", ASSAY_EFFECTOR_RECEPTOR_FAMILY_VALUES),
    )
    for col, allowed in enum_checks:
        invalid = set(df[col].astype("string").fillna("").unique()) - allowed
        if invalid:
            raise ValueError(f"Invalid {col} value(s): {sorted(invalid)}")

    from .species_contexts import CANONICAL_CORECEPTOR_VALUES

    corec_vals = {
        str(v) for v in df["coreceptor"].dropna().astype("string").unique() if str(v).strip()
    }
    invalid_corec = corec_vals - CANONICAL_CORECEPTOR_VALUES
    if invalid_corec:
        raise ValueError(f"Invalid coreceptor value(s): {sorted(invalid_corec)}")

    validate_machinery_disjoint(df["active_machinery"], df["absent_machinery"])
    validate_processing_stages(df["included_processing_stages"], df["excluded_processing_stages"])

    from .curation import STRINGIFIED_NULL_ALLELE_TOKENS

    raw_allele_vals = df["mhc_allele_set"].astype("string").fillna("").unique().tolist()
    bad_null_alleles = [
        tok
        for cell in raw_allele_vals
        for tok in str(cell).replace(",", ";").split(";")
        if tok.strip().casefold() in STRINGIFIED_NULL_ALLELE_TOKENS
    ]
    if bad_null_alleles:
        raise ValueError(
            f"Stringified null token(s) in processing_assays.mhc_allele_set: {sorted(set(bad_null_alleles))}"
        )

    # Invariant: missing and predicted_not_measured rows must have NaN quant_value
    # (missing is never coerced to 0.0; in-silico predictions never enter measured quant_value, #1210).
    status_s = df["value_status"].astype("string").fillna("")
    vals = pd.to_numeric(df["quant_value"], errors="coerce")
    bad_missing = status_s.eq("missing") & vals.notna()
    if bad_missing.any():
        raise ValueError(
            f"{int(bad_missing.sum())} row(s) have value_status='missing' with non-NaN "
            "quant_value; missing entries must never be coerced to zero"
        )
    bad_pred_val = status_s.eq("predicted_not_measured") & vals.notna()
    if bad_pred_val.any():
        raise ValueError(
            f"{int(bad_pred_val.sum())} row(s) have value_status='predicted_not_measured' "
            "with non-NaN quant_value; predictions must not populate measured values (#1210)"
        )
    elig_s = df["eligibility_status"].astype("string").fillna("")
    bad_pred_elig = status_s.eq("predicted_not_measured") & elig_s.eq("admitted")
    if bad_pred_elig.any():
        raise ValueError(
            f"{int(bad_pred_elig.sum())} row(s) have value_status='predicted_not_measured' "
            "marked eligibility_status='admitted' (#1210)"
        )

    # Invariant: is_spliced must be consistent with splice_type.
    spliced_s = df["is_spliced"].astype("boolean")
    splice_type_s = df["splice_type"].astype("string").fillna("")
    bad_spliced_true = spliced_s.fillna(False) & splice_type_s.eq("none")
    if bad_spliced_true.any():
        raise ValueError(
            f"{int(bad_spliced_true.sum())} row(s) have is_spliced=True with splice_type='none'"
        )
    bad_spliced_false = (~spliced_s).fillna(False) & splice_type_s.isin({"cis", "trans"})
    if bad_spliced_false.any():
        raise ValueError(
            f"{int(bad_spliced_false.sum())} row(s) have is_spliced=False with "
            "splice_type in {'cis', 'trans'}"
        )

    # Invariant: an arm cannot be its own control arm.
    arm_s = df["arm_id"].astype("string").fillna("")
    ctrl_s = df["control_arm_id"].astype("string").fillna("")
    self_ctrl = arm_s.ne("") & arm_s.eq(ctrl_s)
    if self_ctrl.any():
        raise ValueError(f"{int(self_ctrl.sum())} row(s) set control_arm_id equal to arm_id")

    # Physical / statistical domain bounds when finite.
    for nonneg_col in (
        "inhibitor_concentration_um",
        "analyte_concentration_um",
        "incubation_time_min",
    ):
        s = pd.to_numeric(df[nonneg_col], errors="coerce")
        bad = s.notna() & (s < 0)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} row(s) have negative {nonneg_col}")

    ph_s = pd.to_numeric(df["ph"], errors="coerce")
    bad_ph = ph_s.notna() & ((ph_s < 0.0) | (ph_s > 14.0))
    if bad_ph.any():
        raise ValueError(f"{int(bad_ph.sum())} row(s) have out-of-range ph outside [0, 14]")

    padj_s = pd.to_numeric(df["adj_pvalue"], errors="coerce")
    bad_padj = padj_s.notna() & ((padj_s < 0.0) | (padj_s > 1.0))
    if bad_padj.any():
        raise ValueError(
            f"{int(bad_padj.sum())} row(s) have out-of-range adj_pvalue outside [0, 1]"
        )

    rnd_s = pd.to_numeric(df["enrichment_round"], errors="coerce")
    bad_rnd = rnd_s.notna() & (rnd_s < 0)
    if bad_rnd.any():
        raise ValueError(f"{int(bad_rnd.sum())} row(s) have negative enrichment_round")

    # Invariant (#1126): single-chain architectures must not set grooves_on_same_chain=False.
    arch_s = df["mhc_construct_architecture"].astype("string").fillna("")
    same_s = df["grooves_on_same_chain"].astype("boolean")
    bad_sc = arch_s.isin(
        {"engineered_single_chain_class2", "engineered_single_chain_trimer_class1"}
    ) & (~same_s).fillna(False)
    if bad_sc.any():
        raise ValueError(
            f"{int(bad_sc.sum())} row(s) have single-chain MHC architecture with "
            "grooves_on_same_chain=False"
        )

    validate_lod_bounds_frame(df, allow_upper_bound=True)


def _apply_processing_assay_defaults(out: pd.DataFrame) -> None:
    """Backfill stage inclusion/exclusion, species, cell, provenance, and MS metadata from YAML."""
    registry = load_processing_assays_registry()
    n = len(out)
    if n == 0:
        return

    ds_vals = out["dataset_id"].tolist()
    pmid_vals = out["pmid"].tolist()
    file_vals = out["source_file"].tolist()
    url_vals = out["source_url"].tolist()
    sha_vals = out["source_sha256"].tolist()
    pw_vals = out["processing_pathway"].tolist()
    inc_vals = out["included_processing_stages"].tolist()
    exc_vals = out["excluded_processing_stages"].tolist()
    act_vals = out["active_machinery"].tolist()
    abs_vals = out["absent_machinery"].tolist()
    con_vals = out["mhc_construct"].tolist()
    arch_vals = out["mhc_construct_architecture"].tolist()
    same_chain_vals = out["grooves_on_same_chain"].tolist()
    tether_vals = out["peptide_covalently_tethered"].tolist()
    org_vals = out["organism_name"].tolist()
    src_org_vals = out["source_organism"].tolist()
    mhc_sp_vals = out["mhc_species"].tolist()
    cell_vals = out["cell_line_name"].tolist()
    tis_vals = out["source_tissue"].tolist()
    cls_vals = out["mhc_class"].tolist()
    inst_vals = out["instrument"].tolist()
    acq_vals = out["acquisition_mode"].tolist()
    tier_vals = out["ms1_resolution_tier"].tolist()
    prep_vals = out["prep_protocol"].tolist()
    ab_vals = out["ip_antibody"].tolist()
    eng_vals = out["search_engine"].tolist()
    ev_vals = out["ms_id_evidence"].tolist()

    asset_cache: dict[str, dict[str, dict[str, str]]] = {}
    ms_cache: dict[int, dict[str, Any]] = {}

    for i in range(n):
        ds_id = ds_vals[i]
        entry = registry.get(ds_id, {})
        if ds_id not in asset_cache:
            asset_cache[ds_id] = index_source_assets(entry)
        asset_info = asset_cache[ds_id].get(file_vals[i], {})

        if not url_vals[i] and asset_info.get("url"):
            url_vals[i] = asset_info["url"]
        if not sha_vals[i] and asset_info.get("sha256"):
            sha_vals[i] = asset_info["sha256"]

        # Species axes
        if not src_org_vals[i]:
            src_org_vals[i] = str(entry.get("source_organism") or org_vals[i] or "")
        if not mhc_sp_vals[i] and con_vals[i] != "none":
            mhc_sp_vals[i] = str(entry.get("mhc_species") or org_vals[i] or "")

        # Construct architecture & topology defaults (#1126): row > YAML > derived
        if not arch_vals[i] or arch_vals[i] == "unknown":
            derived_arch = derive_mhc_construct_architecture(con_vals[i], cls_vals[i])
            if derived_arch != "unknown":
                arch_vals[i] = derived_arch
            elif entry.get("mhc_construct_architecture"):
                arch_vals[i] = str(entry["mhc_construct_architecture"])
            else:
                arch_vals[i] = "unknown"
        if pd.isna(same_chain_vals[i]):
            derived_same = derive_grooves_on_same_chain(arch_vals[i])
            if derived_same is not None:
                same_chain_vals[i] = derived_same
            elif entry.get("grooves_on_same_chain") is not None:
                same_chain_vals[i] = bool(entry["grooves_on_same_chain"])
        if pd.isna(tether_vals[i]):
            derived_tether = derive_peptide_covalently_tethered(con_vals[i])
            if derived_tether is not None:
                tether_vals[i] = derived_tether
            elif entry.get("peptide_covalently_tethered") is not None:
                tether_vals[i] = bool(entry["peptide_covalently_tethered"])

        # Cell & tissue
        if not cell_vals[i] and entry.get("cell_line_name"):
            cell_vals[i] = str(entry["cell_line_name"])
        if not tis_vals[i] and entry.get("source_tissue"):
            tis_vals[i] = str(entry["source_tissue"])

        # Explicit processing-stage inclusion/exclusion
        if not inc_vals[i] and not exc_vals[i]:
            if entry.get("included_processing_stages") or entry.get("excluded_processing_stages"):
                inc_vals[i] = normalize_machinery_tokens(entry.get("included_processing_stages"))
                exc_vals[i] = normalize_machinery_tokens(entry.get("excluded_processing_stages"))
            else:
                inc_vals[i], exc_vals[i] = derive_processing_stages(
                    pw_vals[i],
                    mhc_class=cls_vals[i],
                    absent_machinery=abs_vals[i],
                    active_machinery=act_vals[i],
                )
        else:
            inc_vals[i] = normalize_machinery_tokens(inc_vals[i])
            exc_vals[i] = normalize_machinery_tokens(exc_vals[i])

        # MS acquisition metadata: row > YAML > ms_acquisition.yaml(pmid).
        # Never propagate study-level MS instrument/search_engine onto explicitly
        # non-MS endpoints (e.g. RMA-S flow cytometry in mixed-method studies, #1858).
        is_non_ms_row = acq_vals[i].strip().lower() == "non_ms" or any(
            tok in str(out["assay_method"].iloc[i] or "").lower()
            for tok in ("flow_cytometry", "fluorescence", "radiometric", "spr", "bli", "elisa")
        )
        if is_non_ms_row:
            if not acq_vals[i]:
                acq_vals[i] = "non_ms"
            if not prep_vals[i]:
                prep_vals[i] = "unknown"
            if not tier_vals[i]:
                tier_vals[i] = "non_ms"
            if not ev_vals[i]:
                ev_vals[i] = "unreported"
            continue

        ms_fb: dict[str, Any] = {}
        raw_pmid = pmid_vals[i]
        if pd.notna(raw_pmid):
            p_int = int(raw_pmid)
            if p_int not in ms_cache:
                ms_cache[p_int] = lookup_pmid_ms_acquisition(p_int)
            ms_fb = ms_cache[p_int]

        if not inst_vals[i]:
            inst_vals[i] = str(entry.get("instrument") or ms_fb.get("instrument") or "")
        if not acq_vals[i]:
            acq_vals[i] = str(
                entry.get("acquisition_mode") or ms_fb.get("acquisition_mode") or "unknown"
            )
        if not prep_vals[i]:
            prep_vals[i] = str(
                entry.get("prep_protocol") or ms_fb.get("prep_protocol") or "unknown"
            )
        if not ab_vals[i]:
            ab_vals[i] = str(entry.get("ip_antibody") or ms_fb.get("ip_antibody") or "")
        if not eng_vals[i]:
            eng_vals[i] = str(entry.get("search_engine") or ms_fb.get("search_engine") or "")
        if not tier_vals[i]:
            tier_vals[i] = resolve_ms1_resolution_tier(
                inst_vals[i],
                explicit_tier=str(
                    entry.get("ms1_resolution_tier") or ms_fb.get("ms1_resolution_tier") or ""
                )
                or None,
                acquisition_mode=acq_vals[i],
            )
        if not ev_vals[i]:
            ev_vals[i] = "unreported"

    out["source_url"] = pd.Series(url_vals, index=out.index, dtype="string")
    out["source_sha256"] = pd.Series(sha_vals, index=out.index, dtype="string")
    out["mhc_construct_architecture"] = pd.Series(arch_vals, index=out.index, dtype="string")
    out["grooves_on_same_chain"] = pd.Series(same_chain_vals, index=out.index, dtype="boolean")
    out["peptide_covalently_tethered"] = pd.Series(tether_vals, index=out.index, dtype="boolean")
    out["included_processing_stages"] = pd.Series(inc_vals, index=out.index, dtype="string")
    out["excluded_processing_stages"] = pd.Series(exc_vals, index=out.index, dtype="string")
    out["source_organism"] = pd.Series(src_org_vals, index=out.index, dtype="string")
    out["mhc_species"] = pd.Series(mhc_sp_vals, index=out.index, dtype="string")
    out["cell_line_name"] = pd.Series(cell_vals, index=out.index, dtype="string")
    out["source_tissue"] = pd.Series(tis_vals, index=out.index, dtype="string")
    out["instrument"] = pd.Series(inst_vals, index=out.index, dtype="string")
    out["acquisition_mode"] = pd.Series(acq_vals, index=out.index, dtype="string")
    out["ms1_resolution_tier"] = pd.Series(tier_vals, index=out.index, dtype="string")
    out["prep_protocol"] = pd.Series(prep_vals, index=out.index, dtype="string")
    out["ip_antibody"] = pd.Series(ab_vals, index=out.index, dtype="string")
    out["search_engine"] = pd.Series(eng_vals, index=out.index, dtype="string")
    out["ms_id_evidence"] = pd.Series(ev_vals, index=out.index, dtype="string")


_PA_EMPIRICAL_MIN_UNITS: frozenset[str] = frozenset(
    {"peak_intensity", "arbitrary_intensity", "peak_area", "lfq_intensity"}
)


def _apply_processing_assay_lod_defaults(out: pd.DataFrame) -> None:
    """Populate explicit ``lod_value``, ``lloq_value``, ``upper_bound_value``, and ``lod_basis`` (#1120)."""
    if out.empty:
        return

    registry = load_processing_assays_registry()
    qual_s = out["qualifier"].astype("string").fillna("")
    val_s = pd.to_numeric(out["quant_value"], errors="coerce")
    status_s = out["value_status"].astype("string").fillna("")

    # 1. Cell-level inequality censoring qualifiers (< / <= lower bound; > / >= upper ceiling).
    left_censor = qual_s.isin({"<", "<="}) & val_s.notna() & out["lod_value"].isna()
    if left_censor.any():
        out.loc[left_censor, "lod_value"] = val_s.loc[left_censor]
        blank_b = left_censor & out["lod_basis"].eq("")
        if blank_b.any():
            out.loc[blank_b, "lod_basis"] = "reported_lod"

    right_censor = qual_s.isin({">", ">="}) & val_s.notna() & out["upper_bound_value"].isna()
    if right_censor.any():
        out.loc[right_censor, "upper_bound_value"] = val_s.loc[right_censor]

    # 2. Declarative YAML primary-source lod_bounds rules.
    for ds_id in out["dataset_id"].dropna().unique():
        rules = (registry.get(str(ds_id)) or {}).get("lod_bounds") or ()
        if not rules:
            continue
        ds_mask = out["dataset_id"].eq(ds_id) & ~status_s.isin({"unsearched", "failed_qc"})
        for rule in rules:
            m = ds_mask.copy()
            ep_f = str(rule.get("endpoint") or "").strip()
            if ep_f:
                m &= out["endpoint"].eq(ep_f)
            u_f = str(rule.get("quant_unit") or "").strip()
            if u_f:
                m &= out["quant_unit"].eq(u_f)
            pep_f = str(rule.get("peptide") or "").strip().upper()
            if pep_f:
                m &= out["peptide"].eq(pep_f)
            if not m.any():
                continue
            if rule.get("lod_value") is not None:
                m_lod = m & out["lod_value"].isna()
                if m_lod.any():
                    out.loc[m_lod, "lod_value"] = float(rule["lod_value"])
            if rule.get("lloq_value") is not None:
                m_lloq = m & out["lloq_value"].isna()
                if m_lloq.any():
                    out.loc[m_lloq, "lloq_value"] = float(rule["lloq_value"])
            m_b = m & out["lod_basis"].eq("")
            if m_b.any():
                out.loc[m_b, "lod_basis"] = str(rule["lod_basis"])

    # 3. Empirical per-run minimum for continuous MS peak-intensity endpoints lacking reported bounds.
    emp_eligible = (
        out["quant_unit"].isin(_PA_EMPIRICAL_MIN_UNITS)
        & out["lod_basis"].eq("")
        & out["lod_value"].isna()
        & out["lloq_value"].isna()
        & ~status_s.isin({"unsearched", "failed_qc", "non_numeric"})
    )
    if emp_eligible.any():
        obs_pos = emp_eligible & status_s.eq("observed") & val_s.notna() & (val_s > 0.0)
        if obs_pos.any():
            group_cols = ["dataset_id", "arm_id", "replicate_id", "quant_unit"]
            run_mins = (
                out.loc[obs_pos, [*group_cols, "quant_value"]]
                .groupby(group_cols, sort=False)["quant_value"]
                .min()
            )
            keys = pd.MultiIndex.from_frame(out.loc[emp_eligible, group_cols])
            mapped = pd.Series(
                keys.map(run_mins.to_dict()),
                index=out.index[emp_eligible],
                dtype="float64",
            )
            has_min = mapped.notna()
            if has_min.any():
                idx_fill = mapped.index[has_min]
                out.loc[idx_fill, "lod_value"] = mapped.loc[idx_fill]
                out.loc[idx_fill, "lod_basis"] = "empirical_run_min"

    # 4. Finalize any remaining blank lod_basis values deterministically.
    blank = out["lod_basis"].eq("")
    if blank.any():
        has_lloq = blank & out["lloq_value"].notna()
        out.loc[has_lloq, "lod_basis"] = "reported_lloq"
        rem = out["lod_basis"].eq("")
        has_lod = rem & out["lod_value"].notna()
        out.loc[has_lod, "lod_basis"] = "reported_lod"
        rem = out["lod_basis"].eq("")
        is_missing = rem & status_s.isin({"missing", "below_lod", "below_lloq"})
        out.loc[is_missing, "lod_basis"] = "unreported_not_detected"
        rem = out["lod_basis"].eq("")
        out.loc[rem, "lod_basis"] = "not_applicable"


def _finalize_processing_assays_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_processing_assays_frame()
    cols: dict[str, pd.Series] = {}
    for col in PROCESSING_ASSAY_COLUMNS:
        if col in _FLOAT_COLUMNS:
            if col in df.columns:
                cols[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            else:
                cols[col] = pd.Series(np.nan, index=df.index, dtype="float64")
        elif col in _INT_COLUMNS:
            if col in df.columns:
                cols[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            else:
                cols[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        elif col in _BOOL_COLUMNS:
            if col in df.columns:
                cols[col] = df[col].astype("boolean")
            else:
                cols[col] = pd.Series(pd.NA, index=df.index, dtype="boolean")
        elif col in _NULLABLE_STRING_COLUMNS:
            if col in df.columns:
                raw_s = df[col].astype("string")
                cols[col] = raw_s.where(raw_s.fillna("").str.strip().ne(""), None)
            else:
                cols[col] = pd.Series(pd.NA, index=df.index, dtype="string")
        else:
            if col in df.columns:
                cols[col] = df[col].astype("string").fillna("")
            else:
                cols[col] = pd.Series("", index=df.index, dtype="string")
    out = pd.DataFrame(cols, index=df.index)

    # Populate canonical nullable coreceptor and receptor_gene from verified receptor fields (#1616).
    from .species_contexts import attach_canonical_coreceptor_columns

    attach_canonical_coreceptor_columns(out)

    # Canonicalize sorted machinery token strings and default required enum sentinels.
    out["active_machinery"] = (
        out["active_machinery"].map(normalize_machinery_tokens).astype("string")
    )
    out["absent_machinery"] = (
        out["absent_machinery"].map(normalize_machinery_tokens).astype("string")
    )
    out["processing_pathway"] = out["processing_pathway"].replace("", "unknown").astype("string")
    out["mhc_construct"] = out["mhc_construct"].replace("", "unknown").astype("string")
    out["extraction_method"] = out["extraction_method"].replace("", "unknown").astype("string")
    out["endpoint"] = out["endpoint"].replace("", "other").astype("string")
    out["value_status"] = out["value_status"].replace("", "missing").astype("string")

    from .curation import canonicalize_mhc_allele_set_series

    out = out.reset_index(drop=True)
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])
    _apply_processing_assay_defaults(out)
    _apply_processing_assay_lod_defaults(out)
    validate_processing_assays_frame(out)
    return out


def normalize_processing_assay_table(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    processing_pathway: str | None = None,
    active_machinery: Iterable[str] | str | None = None,
    absent_machinery: Iterable[str] | str | None = None,
    mhc_construct: str | None = None,
    extraction_method: str | None = None,
    endpoint: str = "other",
    assay_method: str = "",
    quant_unit: str = "",
    pmid: int | None = None,
    doi: str = "",
    study_label: str = "",
    source_accession: str = "",
    source_file: str = "",
    source_url: str = "",
    source_sha256: str = "",
    organism_name: str = "",
    source_organism: str = "",
    mhc_species: str = "",
    cell_line_name: str = "",
    source_tissue: str = "",
    mhc_class: str = "",
    instrument: str = "",
    acquisition_mode: str = "",
    ms1_resolution_tier: str = "",
    prep_protocol: str = "",
    ip_antibody: str = "",
    search_engine: str = "",
    peptide_col: str = "peptide",
    value_col: str | None = "quant_value",
    qualifier_col: str | None = None,
    contrast_group_id: str = "",
    arm_id_col: str | None = None,
    control_arm_id_col: str | None = None,
) -> pd.DataFrame:
    """Normalize a tabular partial-pathway assay DataFrame into ``processing_assays.parquet`` schema."""
    from .quantitative_ms import parse_quantitative_cell

    if df.empty:
        return empty_processing_assays_frame()

    reg = load_processing_assays_registry().get(dataset_id, {})
    eff_pmid = pmid if pmid is not None else reg.get("pmid")
    eff_doi = doi or str(reg.get("doi") or "")
    eff_label = study_label or str(reg.get("study_label") or dataset_id)
    eff_acc = source_accession or ";".join(reg.get("source_accessions") or ())
    eff_pathway = processing_pathway or str(reg.get("processing_pathway") or "unknown")
    eff_active = normalize_machinery_tokens(
        active_machinery if active_machinery is not None else reg.get("active_machinery")
    )
    eff_absent = normalize_machinery_tokens(
        absent_machinery if absent_machinery is not None else reg.get("absent_machinery")
    )
    eff_construct = mhc_construct or str(reg.get("mhc_construct") or "unknown")
    eff_extract = extraction_method or str(reg.get("extraction_method") or "unknown")
    eff_org = organism_name or str(reg.get("organism_name") or "")
    eff_src_org = source_organism or str(reg.get("source_organism") or eff_org)
    eff_mhc_sp = mhc_species or str(
        reg.get("mhc_species") or ("" if eff_construct == "none" else eff_org)
    )
    eff_cell = cell_line_name or str(reg.get("cell_line_name") or "")
    eff_tissue = source_tissue or str(reg.get("source_tissue") or "")
    eff_class = mhc_class or str(reg.get("mhc_class") or "")

    rows: list[dict[str, Any]] = []
    for row_idx, rec in enumerate(df.to_dict("records"), start=1):
        pep = str(rec.get(peptide_col) or "").strip().upper()
        raw_val = rec.get(value_col) if value_col and value_col in rec else None
        q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_val)
        qual = ""
        if qualifier_col and qualifier_col in rec and rec.get(qualifier_col) is not None:
            qual = str(rec.get(qualifier_col) or "").strip()
        elif v_status in {"below_lod", "below_lloq"}:
            qual = "<"
        elif v_status in {"observed", "zero_reported"}:
            qual = "="

        arm_id = (
            str(rec.get(arm_id_col) or "").strip()
            if arm_id_col and arm_id_col in rec
            else str(rec.get("arm_id") or "").strip()
        )
        ctrl_arm_id = (
            str(rec.get(control_arm_id_col) or "").strip()
            if control_arm_id_col and control_arm_id_col in rec
            else str(rec.get("control_arm_id") or "").strip()
        )
        rid = _deterministic_assay_record_id(
            dataset_id, (source_file, row_idx, pep, arm_id, endpoint, q_raw)
        )
        row_out: dict[str, Any] = {
            "assay_record_id": rid,
            "dataset_id": dataset_id,
            "pmid": eff_pmid,
            "doi": eff_doi,
            "study_label": eff_label,
            "source_accession": eff_acc,
            "source_file": source_file,
            "source_locator": str(rec.get("source_locator") or f"row:{row_idx}"),
            "source_url": str(rec.get("source_url") or source_url),
            "source_sha256": str(rec.get("source_sha256") or source_sha256),
            "processing_pathway": str(rec.get("processing_pathway") or eff_pathway),
            "included_processing_stages": str(rec.get("included_processing_stages") or ""),
            "excluded_processing_stages": str(rec.get("excluded_processing_stages") or ""),
            "active_machinery": normalize_machinery_tokens(
                rec.get("active_machinery") if "active_machinery" in rec else eff_active
            ),
            "absent_machinery": normalize_machinery_tokens(
                rec.get("absent_machinery") if "absent_machinery" in rec else eff_absent
            ),
            "mhc_construct": str(rec.get("mhc_construct") or eff_construct),
            "extraction_method": str(rec.get("extraction_method") or eff_extract),
            "tapbpr_present": rec.get("tapbpr_present", pd.NA),
            "organism_name": str(rec.get("organism_name") or eff_org),
            "source_organism": str(rec.get("source_organism") or eff_src_org),
            "mhc_species": str(rec.get("mhc_species") or eff_mhc_sp),
            "cell_line_name": str(rec.get("cell_line_name") or eff_cell),
            "source_tissue": str(rec.get("source_tissue") or eff_tissue),
            "mhc_class": str(rec.get("mhc_class") or eff_class),
            "mhc_allele_set": str(rec.get("mhc_allele_set") or ""),
            "contrast_group_id": str(rec.get("contrast_group_id") or contrast_group_id),
            "arm_id": arm_id,
            "control_arm_id": ctrl_arm_id,
            "perturbation_target": str(rec.get("perturbation_target") or ""),
            "perturbation_mode": str(rec.get("perturbation_mode") or ""),
            "inhibitor_compound": str(rec.get("inhibitor_compound") or ""),
            "inhibitor_concentration_um": rec.get("inhibitor_concentration_um", math.nan),
            "enzyme_isoform": str(rec.get("enzyme_isoform") or ""),
            "peptide": pep,
            "precursor_sequence": str(rec.get("precursor_sequence") or "").strip().upper(),
            "peptide_modifications_raw": str(rec.get("peptide_modifications_raw") or ""),
            "substrate_sequence": str(rec.get("substrate_sequence") or "").strip().upper(),
            "substrate_uniprot": str(rec.get("substrate_uniprot") or ""),
            "substrate_id": str(rec.get("substrate_id") or ""),
            "start_pos": rec.get("start_pos", pd.NA),
            "end_pos": rec.get("end_pos", pd.NA),
            "n_flank_15": str(rec.get("n_flank_15") or "").strip().upper(),
            "c_flank_15": str(rec.get("c_flank_15") or "").strip().upper(),
            "is_substrate_n_term": rec.get("is_substrate_n_term", pd.NA),
            "is_substrate_c_term": rec.get("is_substrate_c_term", pd.NA),
            "is_spliced": rec.get("is_spliced", pd.NA),
            "splice_type": str(rec.get("splice_type") or ""),
            "temperature_c": rec.get("temperature_c", math.nan),
            "ph": rec.get("ph", math.nan),
            "incubation_time_min": rec.get("incubation_time_min", math.nan),
            "instrument": str(rec.get("instrument") or instrument),
            "acquisition_mode": str(rec.get("acquisition_mode") or acquisition_mode),
            "ms1_resolution_tier": str(rec.get("ms1_resolution_tier") or ms1_resolution_tier),
            "prep_protocol": str(rec.get("prep_protocol") or prep_protocol),
            "ip_antibody": str(rec.get("ip_antibody") or ip_antibody),
            "search_engine": str(rec.get("search_engine") or search_engine),
            "ms_id_evidence": str(rec.get("ms_id_evidence") or ""),
            "endpoint": str(rec.get("endpoint") or endpoint),
            "assay_method": str(rec.get("assay_method") or assay_method),
            "quant_value": q_val,
            "quant_raw": q_raw,
            "quant_unit": str(rec.get("quant_unit") or quant_unit),
            "qualifier": qual,
            "value_status": v_status,
            "log2_fc_vs_control": rec.get("log2_fc_vs_control", math.nan),
            "adj_pvalue": rec.get("adj_pvalue", math.nan),
            "replicate_id": str(rec.get("replicate_id") or ""),
            "eligibility_status": str(
                rec.get("eligibility_status")
                or (
                    "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed"
                )
            ),
            "source_conflict_note": str(rec.get("source_conflict_note") or ""),
        }
        rows.append(row_out)

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def summarize_processing_assays(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-dataset, per-pathway, and per-endpoint summary counts."""
    if df.empty:
        return {
            "n_rows": 0,
            "n_datasets": 0,
            "n_peptides": 0,
            "n_contrast_groups": 0,
            "counts_by_pathway": {},
            "counts_by_endpoint": {},
            "counts_by_value_status": {},
            "counts_by_lod_basis": {},
            "n_rows_with_lod_value": 0,
            "n_rows_with_lloq_value": 0,
            "n_rows_with_upper_bound_value": 0,
            "by_dataset": [],
        }

    by_dataset: list[dict[str, Any]] = []
    for ds_id, grp in df.groupby("dataset_id", sort=True):
        by_dataset.append(
            {
                "dataset_id": str(ds_id),
                "n_rows": len(grp),
                "n_peptides": int(grp["peptide"].replace("", pd.NA).dropna().nunique()),
                "n_contrast_groups": int(
                    grp["contrast_group_id"].replace("", pd.NA).dropna().nunique()
                ),
                "n_observed_rows": int(
                    grp["value_status"].isin({"observed", "zero_reported"}).sum()
                ),
                "n_missing_rows": int(grp["value_status"].eq("missing").sum()),
                "pathways": sorted(
                    {str(p) for p in grp["processing_pathway"].dropna().unique() if str(p)}
                ),
                "endpoints": sorted({str(e) for e in grp["endpoint"].dropna().unique() if str(e)}),
            }
        )
    return {
        "n_rows": len(df),
        "n_datasets": int(df["dataset_id"].nunique()),
        "n_peptides": int(df["peptide"].replace("", pd.NA).dropna().nunique()),
        "n_contrast_groups": int(df["contrast_group_id"].replace("", pd.NA).dropna().nunique()),
        "counts_by_pathway": {
            str(k): int(v) for k, v in df["processing_pathway"].value_counts().items()
        },
        "counts_by_endpoint": {str(k): int(v) for k, v in df["endpoint"].value_counts().items()},
        "counts_by_value_status": {
            str(k): int(v) for k, v in df["value_status"].value_counts().items()
        },
        "counts_by_lod_basis": {str(k): int(v) for k, v in df["lod_basis"].value_counts().items()}
        if "lod_basis" in df.columns
        else {},
        "n_rows_with_lod_value": int(df["lod_value"].notna().sum())
        if "lod_value" in df.columns
        else 0,
        "n_rows_with_lloq_value": int(df["lloq_value"].notna().sum())
        if "lloq_value" in df.columns
        else 0,
        "n_rows_with_upper_bound_value": int(df["upper_bound_value"].notna().sum())
        if "upper_bound_value" in df.columns
        else 0,
        "by_dataset": by_dataset,
    }


def write_processing_assays_parquet(
    frames: list[pd.DataFrame] | pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    meta_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and atomically write ``processing_assays.parquet`` + SHA-256 metadata sidecar."""
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = [f for f in frames if f is not None and not f.empty]

    combined = (
        _finalize_processing_assays_frame(pd.concat(frame_list, ignore_index=True))
        if frame_list
        else empty_processing_assays_frame()
    )
    if not combined.empty:
        combined = combined.sort_values(
            ["dataset_id", "processing_pathway", "endpoint", "peptide", "assay_record_id"],
            kind="mergesort",
            ignore_index=True,
        )

    target = Path(out_path) if out_path is not None else processing_assays_path()
    meta_target = (
        Path(meta_path) if meta_path is not None else target.with_name(target.stem + "_meta.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(combined, target)

    sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "parquet_file": target.name,
        "sha256": sha256,
        "size_bytes": target.stat().st_size,
        **summarize_processing_assays(combined),
    }
    meta_target.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_processing_assays(
    path: str | Path | None = None,
    *,
    dataset_id: str | list[str] | None = None,
    pmid: int | list[int] | None = None,
    processing_pathway: str | list[str] | None = None,
    endpoint: str | list[str] | None = None,
    contrast_group_id: str | list[str] | None = None,
    included_stage: str | None = None,
    excluded_stage: str | None = None,
    is_spliced: bool | None = None,
    observed_only: bool = False,
    verify_sha256: bool = True,
) -> pd.DataFrame:
    """Load the unified ``processing_assays.parquet`` modality table with optional filters."""
    target = Path(path) if path is not None else processing_assays_path()
    if not target.is_file():
        raise FileNotFoundError(f"Processing assays parquet not found: {target}")

    if verify_sha256:
        meta_file = target.with_name(target.stem + "_meta.json")
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            expected = meta.get("sha256")
            if expected:
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                    )

    df = pd.read_parquet(target)
    if dataset_id is not None:
        ds_set = {dataset_id} if isinstance(dataset_id, str) else set(dataset_id)
        df = df[df["dataset_id"].isin(ds_set)]
    if pmid is not None:
        pmid_set = {int(pmid)} if isinstance(pmid, int) else {int(p) for p in pmid}
        df = df[df["pmid"].isin(pmid_set)]
    if processing_pathway is not None:
        pw_set = (
            {processing_pathway} if isinstance(processing_pathway, str) else set(processing_pathway)
        )
        df = df[df["processing_pathway"].isin(pw_set)]
    if endpoint is not None:
        ep_set = {endpoint} if isinstance(endpoint, str) else set(endpoint)
        df = df[df["endpoint"].isin(ep_set)]
    if contrast_group_id is not None:
        cg_set = (
            {contrast_group_id} if isinstance(contrast_group_id, str) else set(contrast_group_id)
        )
        df = df[df["contrast_group_id"].isin(cg_set)]
    if included_stage is not None and "included_processing_stages" in df.columns:
        df = df[
            df["included_processing_stages"].map(
                lambda v: included_stage in split_machinery_tokens(v)
            )
        ]
    if excluded_stage is not None and "excluded_processing_stages" in df.columns:
        df = df[
            df["excluded_processing_stages"].map(
                lambda v: excluded_stage in split_machinery_tokens(v)
            )
        ]
    if is_spliced is not None:
        df = df[df["is_spliced"].astype("boolean").eq(bool(is_spliced)).fillna(False)]
    if observed_only:
        df = df[df["value_status"].isin({"observed", "zero_reported"})]
    return df.reset_index(drop=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_ftp_to_file(url: str, dest: Path, *, timeout: float = 120.0) -> None:
    """Download an ``ftp://`` or ``ftps://`` asset using explicit TLS (FTPS) when supported."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"FTP URL missing hostname: {url!r}")
    port = parsed.port or 21
    remote_path = urllib.parse.unquote(parsed.path)
    ftp: ftplib.FTP | None = None
    try:
        ftp_tls = ftplib.FTP_TLS()
        ftp_tls.connect(host, port, timeout=timeout)
        try:
            ftp_tls.login()
            ftp_tls.prot_p()
            ftp = ftp_tls
        except ftplib.error_perm:
            with contextlib.suppress(Exception):
                ftp_tls.quit()
            ftp_plain = ftplib.FTP()
            ftp_plain.connect(host, port, timeout=timeout)
            ftp_plain.login()
            ftp = ftp_plain
        ftp.voidcmd("TYPE I")
        with dest.open("wb") as out:
            ftp.retrbinary(f"RETR {remote_path}", out.write, blocksize=1 << 20)
    finally:
        if ftp is not None:
            try:
                ftp.quit()
            except Exception:
                with contextlib.suppress(Exception):
                    ftp.close()


def _download_verified_asset(
    url: str,
    dest: Path,
    *,
    mirror_urls: Iterable[str] = (),
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file():
        if expected_sha256 and not allow_unverified_checksum:
            if _sha256_file(dest) == expected_sha256:
                return dest
        elif expected_size is None or dest.stat().st_size == expected_size:
            return dest

    candidate_urls = [url, *(str(u).strip() for u in mirror_urls if str(u or "").strip())]
    tmp = dest.with_name(f".{dest.name}.part")
    try:
        last_err: Exception | None = None
        for cand_url in candidate_urls:
            if verbose:
                print(f"Fetching {dest.name} from {cand_url} ...")
            is_ftp = cand_url.lower().startswith(("ftp://", "ftps://"))
            url_err: Exception | None = None
            for attempt in range(3):
                try:
                    if is_ftp:
                        _download_ftp_to_file(cand_url, tmp, timeout=180.0)
                    else:
                        req = urllib.request.Request(
                            cand_url, headers={"User-Agent": "hitlist-processing-assays/1.0"}
                        )
                        with (
                            urllib.request.urlopen(req, timeout=120) as resp,
                            tmp.open("wb") as out,
                        ):
                            while True:
                                chunk = resp.read(1 << 20)
                                if not chunk:
                                    break
                                out.write(chunk)
                    url_err = None
                    break
                except (
                    urllib.error.HTTPError,
                    urllib.error.URLError,
                    TimeoutError,
                    *ftplib.all_errors,
                ) as exc:
                    url_err = exc
                    if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                        break
                    if attempt < 2:
                        time.sleep(2.0 * (attempt + 1))
            if url_err is None:
                last_err = None
                break
            last_err = url_err
        if last_err is not None:
            raise last_err
        if expected_size is not None and not allow_unverified_checksum:
            actual_size = tmp.stat().st_size
            if actual_size != expected_size:
                raise ValueError(
                    f"Size mismatch for {dest.name}: expected {expected_size}, got {actual_size}"
                )
        if expected_sha256 and not allow_unverified_checksum:
            actual_sha = _sha256_file(tmp)
            if actual_sha != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
                )
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def _download_verified_remote_zip_members(
    url: str,
    zip_size_bytes: int,
    dest_dir: Path,
    members: list[dict[str, Any]],
    *,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> list[Path]:
    """Fetch and SHA-256-verify selected members from a remote HTTP-Range ZIP archive."""
    from .study_qualifications import _extract_remote_zip_members

    needed: dict[str, str] = {}
    spec_by_target: dict[str, dict[str, Any]] = {}
    outputs: list[Path] = []
    for spec in members:
        rel_out = str(spec["filename"])
        member_suffix = str(spec.get("member") or Path(rel_out).name)
        target_path = dest_dir / rel_out
        target_path.parent.mkdir(parents=True, exist_ok=True)
        outputs.append(target_path)
        exp_sha = spec.get("sha256")
        exp_size = spec.get("size_bytes")
        if not force and target_path.is_file():
            if exp_sha and not allow_unverified_checksum:
                if _sha256_file(target_path) == exp_sha:
                    continue
            elif exp_size is None or target_path.stat().st_size == int(exp_size):
                continue
        needed[rel_out] = member_suffix
        spec_by_target[rel_out] = spec

    if not needed:
        return outputs

    if verbose:
        print(f"HTTP-Range extracting {len(needed)} member(s) from {url} ...")
    last_err: Exception | None = None
    extracted: dict[str, bytes] = {}
    for attempt in range(3):
        try:
            extracted = _extract_remote_zip_members(url, int(zip_size_bytes), needed)
            last_err = None
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                raise
            last_err = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    if last_err is not None:
        raise last_err

    for rel_out, payload in extracted.items():
        spec = spec_by_target[rel_out]
        exp_size = spec.get("size_bytes")
        exp_sha = spec.get("sha256")
        if exp_size is not None and not allow_unverified_checksum and len(payload) != int(exp_size):
            raise ValueError(
                f"Size mismatch for {rel_out}: expected {exp_size}, got {len(payload)}"
            )
        actual_sha = hashlib.sha256(payload).hexdigest()
        if exp_sha and not allow_unverified_checksum and actual_sha != str(exp_sha):
            raise ValueError(
                f"SHA-256 mismatch for {rel_out}: expected {exp_sha}, got {actual_sha}"
            )
        target_path = dest_dir / rel_out
        tmp = target_path.with_name(f".{target_path.name}.part")
        tmp.write_bytes(payload)
        tmp.replace(target_path)
    return outputs


def fetch_processing_assay_sources(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    force: bool = False,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Download and SHA-256-verify pinned public assets for registered processing-assay datasets."""
    registry = load_processing_assays_registry()
    ds_ids = list(datasets) if datasets is not None else ingestible_processing_assay_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "processing_assay_sources"
    resolved: dict[str, Path] = {}
    for ds_id in ds_ids:
        if ds_id not in registry:
            raise ValueError(f"Unknown processing assay dataset_id: {ds_id!r}")
        ds_dir = root / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        for spec in registry[ds_id].get("source_assets") or ():
            if spec.get("remote_zip_members"):
                _download_verified_remote_zip_members(
                    spec["url"],
                    int(spec["zip_size_bytes"]),
                    ds_dir,
                    list(spec["remote_zip_members"]),
                    force=force,
                    allow_unverified_checksum=allow_unverified_checksum,
                    verbose=verbose,
                )
            else:
                _download_verified_asset(
                    spec["url"],
                    ds_dir / spec["filename"],
                    mirror_urls=spec.get("mirror_urls") or (),
                    expected_sha256=spec.get("sha256"),
                    expected_size=spec.get("size_bytes"),
                    force=force,
                    allow_unverified_checksum=allow_unverified_checksum,
                    verbose=verbose,
                )
        resolved[ds_id] = ds_dir
    return resolved


def resolve_processing_assay_mirror_source(identifier: str) -> str | None:
    """Resolve a source URL, mirror URL, accession, DOI, or SHA-256 to one canonical ``dataset_id``.

    Ensures mirrored repositories (e.g., Zenodo record ``3978922`` and Dryad
    ``doi:10.5061/dryad.tqjq2bvvv`` for Østerbye 2020, #1841) collapse to a single
    canonical source instead of double-importing.
    """
    token = str(identifier or "").strip()
    if not token:
        return None
    low = token.lower()
    norm_doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:|dryad:)", "", low).strip()
    registry = load_processing_assays_registry()
    for ds_id, entry in registry.items():
        if low == ds_id.lower():
            return ds_id
        for acc in (
            *(entry.get("source_accessions") or ()),
            *(entry.get("mirror_accessions") or ()),
        ):
            acc_low = str(acc or "").strip().lower()
            if not acc_low:
                continue
            acc_norm = re.sub(r"^(?:dryad:|zenodo:|doi:)", "", acc_low)
            if low == acc_low or (norm_doi and norm_doi in (acc_low, acc_norm)):
                return ds_id
        entry_doi = str(entry.get("doi") or "").strip().lower()
        if entry_doi and (low == entry_doi or norm_doi == entry_doi):
            return ds_id
        for spec in entry.get("source_assets") or ():
            sha = str(spec.get("sha256") or "").strip().lower()
            if sha and low == sha:
                return ds_id
            urls = [str(spec.get("url") or "").strip().lower()]
            urls.extend(str(u or "").strip().lower() for u in (spec.get("mirror_urls") or ()) if u)
            if low in urls:
                return ds_id
    return None


def parse_peters_ds613_tap_table(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse DS613 quantitative human microsomal TAP binding affinity table (#1093)."""
    import openpyxl

    from .quantitative_ms import parse_quantitative_cell

    path = Path(xlsx_path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        header = [str(c or "").strip() for c in next(it, ())]
        h_idx = {h: i for i, h in enumerate(header)}
        pep_col = h_idx.get("peptide")
        ic50_col = h_idx.get("IC50(nM)")
        log_col = h_idx.get("log(IC50_relative)")
        bin_col = h_idx.get("binary_label")
        if pep_col is None or ic50_col is None:
            raise ValueError(f"{path.name} missing required DS613 columns: {header}")

        reg = load_processing_assays_registry().get("peters_2003_tap_affinity", {})
        rows: list[dict[str, Any]] = []
        for r_idx, row in enumerate(it, start=2):
            if not row or pep_col >= len(row) or not row[pep_col]:
                continue
            pep = re.sub(r"[^A-Z]", "", str(row[pep_col]).strip().upper())
            if not pep:
                continue
            raw_ic50 = row[ic50_col] if ic50_col < len(row) else None
            q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_ic50)
            log_rel = row[log_col] if log_col is not None and log_col < len(row) else None
            bin_lbl = row[bin_col] if bin_col is not None and bin_col < len(row) else None
            loc = f"{ws.title}!R{r_idx};log_ic50_rel={log_rel};binary_label={bin_lbl}"
            rid = _deterministic_assay_record_id(
                "peters_2003_tap_affinity", (path.name, r_idx, pep)
            )
            rows.append(
                {
                    "assay_record_id": rid,
                    "dataset_id": "peters_2003_tap_affinity",
                    "pmid": reg.get("pmid", 12902473),
                    "doi": str(reg.get("doi") or "10.4049/jimmunol.171.4.1741"),
                    "study_label": str(reg.get("study_label") or "Peters 2003 / DS613"),
                    "source_accession": "DS613",
                    "source_file": path.name,
                    "source_locator": loc,
                    "processing_pathway": "purified_tap_transport",
                    "active_machinery": "TAP1;TAP2",
                    "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAPBP;proteasome",
                    "mhc_construct": "none",
                    "extraction_method": "microsomal_membrane",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "",
                    "mhc_class": "I",
                    "contrast_group_id": "human_tap_ds613_ic50",
                    "arm_id": "human_tap_microsomal_binding",
                    "control_arm_id": "",
                    "perturbation_mode": "none",
                    "peptide": pep,
                    "endpoint": "tap_ic50",
                    "assay_method": "microsomal_tap_binding",
                    "quant_value": q_val,
                    "quant_raw": q_raw,
                    "quant_unit": "nM",
                    "qualifier": "=" if v_status in {"observed", "zero_reported"} else "",
                    "value_status": v_status,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                }
            )
    finally:
        wb.close()
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_deeptap_ds868_table(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse DeepTAP DS868 length-diverse (6-17 aa) human TAP binding classification table (#1093)."""
    import openpyxl

    from .quantitative_ms import parse_quantitative_cell

    path = Path(xlsx_path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        header = [str(c or "").strip() for c in next(it, ())]
        h_idx = {h: i for i, h in enumerate(header)}
        pep_col = h_idx.get("peptide")
        lbl_col = h_idx.get("label")
        src_col = h_idx.get("source")
        ov_col = h_idx.get("overlap")
        if pep_col is None or lbl_col is None:
            raise ValueError(f"{path.name} missing required DS868 columns: {header}")

        reg = load_processing_assays_registry().get("deeptap_2023_tap_classification", {})
        rows: list[dict[str, Any]] = []
        for r_idx, row in enumerate(it, start=2):
            if not row or pep_col >= len(row) or not row[pep_col]:
                continue
            pep = re.sub(r"[^A-Z]", "", str(row[pep_col]).strip().upper())
            if not pep:
                continue
            raw_lbl = row[lbl_col] if lbl_col < len(row) else None
            q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_lbl)
            src_txt = (
                str(row[src_col] or "").strip()
                if src_col is not None and src_col < len(row)
                else ""
            )
            ov_txt = (
                str(row[ov_col] or "").strip() if ov_col is not None and ov_col < len(row) else ""
            )
            loc = f"{ws.title}!R{r_idx};source={src_txt};ds613_overlap={ov_txt}"
            rid = _deterministic_assay_record_id(
                "deeptap_2023_tap_classification", (path.name, r_idx, pep)
            )
            rows.append(
                {
                    "assay_record_id": rid,
                    "dataset_id": "deeptap_2023_tap_classification",
                    "pmid": reg.get("pmid", 37454505),
                    "doi": str(reg.get("doi") or "10.1016/j.compbiomed.2023.107247"),
                    "study_label": str(reg.get("study_label") or "Zhang 2023 / DS868"),
                    "source_accession": "DS868",
                    "source_file": path.name,
                    "source_locator": loc,
                    "processing_pathway": "purified_tap_transport",
                    "active_machinery": "TAP1;TAP2",
                    "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAPBP;proteasome",
                    "mhc_construct": "none",
                    "extraction_method": "microsomal_membrane",
                    "organism_name": "Homo sapiens",
                    "source_organism": "Homo sapiens",
                    "mhc_species": "",
                    "mhc_class": "I",
                    "contrast_group_id": "human_tap_ds868_classification",
                    "arm_id": "human_tap_microsomal_binding_binary",
                    "control_arm_id": "",
                    "perturbation_mode": "none",
                    "peptide": pep,
                    "endpoint": "tap_affinity",
                    "assay_method": "microsomal_tap_binding",
                    "quant_value": q_val,
                    "quant_raw": q_raw,
                    "quant_unit": "binary_binder",
                    "qualifier": "=" if v_status in {"observed", "zero_reported"} else "",
                    "value_status": v_status,
                    "eligibility_status": "admitted"
                    if v_status in {"observed", "zero_reported"}
                    else "retained_non_observed",
                }
            )
    finally:
        wb.close()
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def _registry_display_host(dataset_id: str) -> str:
    """Resolve display host ``cell_line_name`` from ``processing_assays.yaml`` (#1245)."""
    reg = load_processing_assays_registry().get(dataset_id, {})
    return str(reg.get("cell_line_name") or "").strip()


_MARIJT_2018_EXPERIMENTAL_SUPPORT: dict[str, str] = {
    "p14": "tcell_tetramer_and_t2_binding_and_518a2_tap1_ko",
    "p29": "tcell_tetramer_and_t2_binding_failed",
    "p34": "tcell_tetramer_and_t2_binding_positive",
    "p35": "tcell_tetramer_and_t2_binding_positive",
    "p55": "tcell_tetramer_and_t2_binding_positive",
}


def parse_marijt_2018_teipp_xml(xml_path: str | Path) -> pd.DataFrame:
    """Parse Marijt 2018 (PMID 30115740, PMC6122969) Table 1 TEIPP candidate panel (#1093, #1210).

    Table 1 column 5 ('HLA-A2 affinity (IC50)c') is explicitly annotated in
    Table 1 footnote c as NetMHC predicted HLA-A*02:01 binding affinity rather
    than an experimental capture/binding measurement. Predictions are therefore
    excluded from measured supervision (``quant_value=NaN``,
    ``value_status='predicted_not_measured'``,
    ``eligibility_status='excluded_in_silico_prediction'``) while preserving the
    raw candidate values, footnote provenance, and per-candidate experimental
    validation tier in ``source_locator`` (#1210).
    """
    path = Path(xml_path)
    xml_txt = path.read_text(encoding="utf-8", errors="replace")
    tables = re.findall(r"<table-wrap[^>]*>(.*?)</table-wrap>", xml_txt, re.S)
    if not tables:
        raise ValueError(f"{path.name} contains no <table-wrap> elements")

    foot_match = re.search(r"<table-wrap-foot[^>]*>(.*?)</table-wrap-foot>", tables[0], re.S)
    foot_text = (
        re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", foot_match.group(1))).strip()
        if foot_match
        else ""
    )
    footnote_provenance = (
        "footnote_c=predicted_hla_a2_affinity_confirmed"
        if "predicted" in foot_text.casefold()
        else "footnote_c=predicted_hla_a2_affinity_curated"
    )

    reg = load_processing_assays_registry().get("marijt_2018_teipp_panel", {})
    rows: list[dict[str, Any]] = []
    cur_group = "teipp"
    for r_idx, tr in enumerate(re.findall(r"<tr[^>]*>(.*?)</tr>", tables[0], re.S), start=1):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)
        ]
        if not cells:
            continue
        if len(cells) == 1:
            low = cells[0].lower()
            if "ubiquitous" in low:
                cur_group = "ubiquitous_teipp"
            elif "tissue-specific" in low or "tissue specific" in low:
                cur_group = "tissue_specific_teipp"
            continue
        if not re.match(r"^p\d+$", cells[0], re.I) or len(cells) < 5:
            continue
        cand_id, gene, raw_pep, uniprot, raw_ic50 = cells[:5]
        pep = re.sub(r"[^A-Z]", "", raw_pep.upper())
        if not pep:
            continue
        tissue_scope = cells[5] if len(cells) > 5 else ""
        tcell_rep = cells[8] if len(cells) > 8 else ""
        exp_support = _MARIJT_2018_EXPERIMENTAL_SUPPORT.get(
            cand_id.lower(), "tcell_tetramer_screen_only"
        )
        raw_text = str(raw_ic50 or "").strip()
        rid = _deterministic_assay_record_id("marijt_2018_teipp_panel", (path.name, cand_id, pep))
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "marijt_2018_teipp_panel",
                "pmid": reg.get("pmid", 30115740),
                "doi": str(reg.get("doi") or "10.1084/jem.20180577"),
                "study_label": str(
                    reg.get("study_label")
                    or "Marijt 2018 — Table 1 in-silico-predicted TEIPP candidates (not measured capture)"
                ),
                "source_accession": "PMC6122969",
                "source_file": path.name,
                "source_locator": (
                    f"Table1:r{r_idx}:{cand_id};tissue={tissue_scope};"
                    f"tcell_repertoire={tcell_rep};{footnote_provenance};"
                    f"experimental_support={exp_support}"
                ),
                "processing_pathway": "unknown",
                "active_machinery": "",
                "absent_machinery": "",
                "mhc_construct": "unknown",
                "extraction_method": "unknown",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "",
                "source_tissue": "",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "contrast_group_id": "marijt_2018_table1_teipp_candidates",
                "arm_id": f"table1_candidate_{cur_group}",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "",
                "peptide": pep,
                "substrate_uniprot": uniprot,
                "substrate_id": gene,
                "endpoint": "other",
                "assay_method": "in_silico_netmhc_predicted_hla_a2_ic50",
                "quant_value": float("nan"),
                "quant_raw": raw_text,
                "quant_unit": "nM",
                "qualifier": "",
                "value_status": "predicted_not_measured",
                "eligibility_status": "excluded_in_silico_prediction",
            }
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_MCSHAN_PEPTIDE_SPECS: dict[str, tuple[str, str, str]] = {
    "TAX8": ("LFGYPVYV", "Human T-lymphotropic virus 1", "HTLV1_Tax_12_19"),
    "TAX9": ("LLFGYPVYV", "Human T-lymphotropic virus 1", "HTLV1_Tax_11_19"),
    "TAX10": ("LLFGGYPVYV", "Human T-lymphotropic virus 1", "HTLV1_Tax_10mer_G_ins"),
    "TAX11": ("LLFGGGYPVYV", "Human T-lymphotropic virus 1", "HTLV1_Tax_11mer_GG_ins"),
    "TAX12": ("LLFGGGGYPVYV", "Human T-lymphotropic virus 1", "HTLV1_Tax_12mer_GGG_ins"),
    "KLL15": ("KLLEIPDPDKNWATL", "Homo sapiens", "KLL15"),
}


def _normalize_tapbpr_isoform(raw_label: str) -> tuple[str, str]:
    cleaned = raw_label.replace(" ", "").upper()
    if "WT" in cleaned:
        return "TAPBPR_WT", "none"
    if "ALAS" in cleaned:
        return "TAPBPR_dALAS", "loss_of_function"
    if "G24" in cleaned or "R36" in cleaned:
        return "TAPBPR_dG24-R36", "loss_of_function"
    return raw_label.strip(), "other"


def parse_mcshan_morozov_2021_tapbpr_workbook(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse McShan / Morozov 2021 (PMID 34039964) TAPBPR competitive peptide-loading FP curves (#1097)."""
    import openpyxl

    from .quantitative_ms import parse_quantitative_cell

    path = Path(xlsx_path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    reg = load_processing_assays_registry().get("mcshan_morozov_2021_tapbpr", {})
    rows: list[dict[str, Any]] = []

    try:
        for sheet_name in ("Figure 5", "Supplementary Fig 8"):
            if sheet_name not in wb.sheetnames:
                continue
            ws = wb[sheet_name]
            grid = [list(r) for r in ws.iter_rows(values_only=True)]
            panel_name = sheet_name.lower().replace(" ", "_")
            cur_panel_tag = panel_name
            r_idx = 0
            while r_idx < len(grid):
                row = grid[r_idx]
                first = str(row[0] or "").strip() if row else ""
                low = first.lower()
                if low.startswith(("figure 5d", "supplementary fig 8")):
                    cur_panel_tag = re.sub(r"[^a-z0-9]+", "_", low.split("(")[0]).strip("_")
                    r_idx += 1
                    continue
                if low != "log [peptide] nm":
                    r_idx += 1
                    continue

                # Discover (start_col, peptide_key, tapbpr_isoform, pert_mode) triplets on this header row.
                series_specs: list[tuple[int, str, str, str]] = []
                for c_idx in range(1, len(row)):
                    cell_txt = str(row[c_idx] or "").strip()
                    if not cell_txt or "-" not in cell_txt:
                        continue
                    pep_part, iso_part = [p.strip() for p in cell_txt.split("-", 1)]
                    pep_key = pep_part.upper()
                    if pep_key not in _MCSHAN_PEPTIDE_SPECS:
                        continue
                    isoform, p_mode = _normalize_tapbpr_isoform(iso_part)
                    series_specs.append((c_idx, pep_key, isoform, p_mode))

                # Read subsequent numeric concentration rows until blank / non-numeric col 0.
                data_r = r_idx + 1
                while data_r < len(grid):
                    drow = grid[data_r]
                    if not drow or drow[0] is None:
                        break
                    try:
                        log_nm = float(str(drow[0]).strip())
                    except ValueError:
                        break
                    if math.isnan(log_nm) or math.isinf(log_nm):
                        break
                    conc_um = (10.0**log_nm) * 1e-3

                    for start_c, pep_key, isoform, p_mode in series_specs:
                        pep_seq, src_org, sub_id = _MCSHAN_PEPTIDE_SPECS[pep_key]
                        cg_id = f"mcshan2021_{cur_panel_tag}_{pep_key.lower()}"
                        arm_id = f"{cur_panel_tag}_{pep_key.lower()}_{isoform.lower()}"
                        # Supplementary Fig 8c ΔALAS curves explicitly reference the paired
                        # TAPBPR WT series in Supplementary Fig 8b on the same sheet (#1227).
                        ctrl_panel_tag = (
                            cur_panel_tag.replace("supplementary_fig_8c", "supplementary_fig_8b", 1)
                            if cur_panel_tag.startswith("supplementary_fig_8c")
                            else cur_panel_tag
                        )
                        ctrl_arm_id = (
                            ""
                            if isoform == "TAPBPR_WT"
                            else f"{ctrl_panel_tag}_{pep_key.lower()}_tapbpr_wt"
                        )
                        for rep_i in range(3):
                            col_c = start_c + rep_i
                            raw_val = drow[col_c] if col_c < len(drow) else None
                            q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(raw_val)
                            rid = _deterministic_assay_record_id(
                                "mcshan_morozov_2021_tapbpr",
                                (sheet_name, data_r + 1, col_c + 1, pep_seq, isoform, rep_i + 1),
                            )
                            rows.append(
                                {
                                    "assay_record_id": rid,
                                    "dataset_id": "mcshan_morozov_2021_tapbpr",
                                    "pmid": reg.get("pmid", 34039964),
                                    "doi": str(reg.get("doi") or "10.1038/s41467-021-23225-6"),
                                    "study_label": str(
                                        reg.get("study_label") or "McShan / Morozov 2021 TAPBPR"
                                    ),
                                    "source_accession": "PMC8154891",
                                    "source_file": path.name,
                                    "source_locator": f"{sheet_name}!R{data_r + 1}C{col_c + 1};log_nM={log_nm:.6g}",
                                    "processing_pathway": "tapbpr_bound_intermediate",
                                    "active_machinery": "B2M;MHC;TAPBPR",
                                    "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                                    "mhc_construct": "tapbpr_assisted_recombinant",
                                    "extraction_method": "purified_in_vitro",
                                    "tapbpr_present": True,
                                    "organism_name": "Homo sapiens",
                                    "source_organism": src_org,
                                    "mhc_species": "Homo sapiens",
                                    "mhc_class": "I",
                                    "mhc_allele_set": "HLA-A*02:01",
                                    "contrast_group_id": cg_id,
                                    "arm_id": arm_id,
                                    "control_arm_id": ctrl_arm_id,
                                    "perturbation_target": ""
                                    if isoform == "TAPBPR_WT"
                                    else "TAPBPR",
                                    "perturbation_mode": p_mode,
                                    "inhibitor_concentration_um": conc_um,
                                    "enzyme_isoform": isoform,
                                    "peptide": pep_seq,
                                    "substrate_id": sub_id,
                                    "endpoint": "mhc_capture_intensity",
                                    "assay_method": "fluorescence_polarization_competition",
                                    "quant_value": q_val,
                                    "quant_raw": q_raw,
                                    "quant_unit": "mP",
                                    "qualifier": "="
                                    if v_status in {"observed", "zero_reported"}
                                    else "",
                                    "value_status": v_status,
                                    "replicate_id": str(rep_i + 1),
                                    "eligibility_status": "admitted"
                                    if v_status in {"observed", "zero_reported"}
                                    else "retained_non_observed",
                                }
                            )
                    data_r += 1
                r_idx = data_r
    finally:
        wb.close()
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_maben_2021_erap1_zip(zip_path: str | Path) -> pd.DataFrame:
    """Parse Maben 2021 (PMID 34489420) purified ERAP1 biochemical trimming panels (#1094).

    Strictly honors ``erap1_biochemical_inventory.json``:
    - Fig 2h: 12 LF9 (LVAFKARKF) concentrations x 3 isoforms (WT, C404S, C443S) x 2 reps = 72 slots
      (preserving blank cells H14/I15 as ``value_status="missing"`` with ``NaN``).
    - Fig S8d: 9 timepoints x 2 substrates (LVAFKARKF, LLKHHAFSFK-BPA) x 2 reps = 36 slots
      (preserving blank cell D5 as ``missing`` and never clipping values above 100%).
    """
    import openpyxl

    from .quantitative_ms import parse_quantitative_cell

    path = Path(zip_path)
    reg = load_processing_assays_registry().get("maben_2021_erap1_kinetics", {})
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(path) as zf:
        members = {Path(m).name: m for m in zf.namelist() if not m.startswith("__MACOSX")}

        # 1. Fig 2h (initial hydrolysis rate of LVAFKARKF by ERAP1 WT, C404S, C443S)
        main_member = members.get("Source Data_Main Figures.xlsx")
        if main_member is not None:
            wb = openpyxl.load_workbook(
                io.BytesIO(zf.read(main_member)), read_only=True, data_only=True
            )
            try:
                if "Fig 2h" in wb.sheetnames:
                    ws = wb["Fig 2h"]
                    iso_specs = [
                        ("ERAP1_WT", "none", "", "", (3, 4)),
                        (
                            "ERAP1_C404S",
                            "loss_of_function",
                            "ERAP1",
                            "maben2021_fig2h_erap1_wt",
                            (5, 6),
                        ),
                        (
                            "ERAP1_C443S",
                            "loss_of_function",
                            "ERAP1",
                            "maben2021_fig2h_erap1_wt",
                            (7, 8),
                        ),
                    ]
                    for r_idx, row in enumerate(
                        ws.iter_rows(min_row=5, max_row=16, values_only=True), start=5
                    ):
                        if not row or len(row) <= 2 or row[2] is None:
                            continue
                        conc_m = float(str(row[2]))
                        conc_um = conc_m * 1e6
                        for isoform, p_mode, p_target, ctrl_arm, col_pair in iso_specs:
                            for rep_i, c_idx in enumerate(col_pair, start=1):
                                raw_val = row[c_idx] if c_idx < len(row) else None
                                q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(
                                    raw_val
                                )
                                rid = _deterministic_assay_record_id(
                                    "maben_2021_erap1_kinetics",
                                    ("Fig 2h", r_idx, c_idx + 1, isoform, rep_i),
                                )
                                rows.append(
                                    {
                                        "assay_record_id": rid,
                                        "dataset_id": "maben_2021_erap1_kinetics",
                                        "pmid": reg.get("pmid", 34489420),
                                        "doi": str(reg.get("doi") or "10.1038/s41467-021-25564-w"),
                                        "study_label": str(
                                            reg.get("study_label") or "Maben 2021 ERAP1"
                                        ),
                                        "source_accession": "MOESM3",
                                        "source_file": path.name,
                                        "source_locator": f"Source Data_Main Figures.xlsx#Fig 2h!R{r_idx}C{c_idx + 1};substrate_uM={conc_um:.4g}",
                                        "processing_pathway": "cell_free_erap_digest",
                                        "active_machinery": "ERAP1",
                                        "absent_machinery": "B2M;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome",
                                        "mhc_construct": "none",
                                        "extraction_method": "purified_in_vitro",
                                        "organism_name": "Homo sapiens",
                                        "source_organism": "Homo sapiens",
                                        "mhc_species": "",
                                        "mhc_class": "",
                                        "contrast_group_id": "maben_2021_fig2h_lf9_hydrolysis",
                                        "arm_id": f"maben2021_fig2h_{isoform.lower()}",
                                        "control_arm_id": ctrl_arm,
                                        "perturbation_target": p_target,
                                        "perturbation_mode": p_mode,
                                        "enzyme_isoform": isoform,
                                        "peptide": "VAFKARKF",
                                        "precursor_sequence": "LVAFKARKF",
                                        "substrate_sequence": "LVAFKARKF",
                                        "substrate_id": "LF9",
                                        "start_pos": 2,
                                        "end_pos": 9,
                                        "n_flank_15": "L",
                                        "is_substrate_n_term": False,
                                        "is_substrate_c_term": True,
                                        "endpoint": "erap_trimming_rate",
                                        "assay_method": "recombinant_erap1_peptide_hydrolysis",
                                        "quant_value": q_val,
                                        "quant_raw": q_raw,
                                        "quant_unit": "hydrolysis_rate",
                                        "qualifier": "="
                                        if v_status in {"observed", "zero_reported"}
                                        else "",
                                        "value_status": v_status,
                                        "replicate_id": str(rep_i),
                                        "eligibility_status": "admitted"
                                        if v_status in {"observed", "zero_reported"}
                                        else "retained_non_observed",
                                    }
                                )
            finally:
                wb.close()

        # 2. Fig S8d (time-course trimming of LVAFKARKF & LLKHHAFSFK-BPA at 20 uM)
        supp_member = members.get("Source Data_Supplementary Figures.xlsx")
        if supp_member is not None:
            wb = openpyxl.load_workbook(
                io.BytesIO(zf.read(supp_member)), read_only=True, data_only=True
            )
            try:
                if "Fig S8d" in wb.sheetnames:
                    ws = wb["Fig S8d"]
                    panel_specs = [
                        ("LF9", "LVAFKARKF", "VAFKARKF", "", 2, (3, 4)),
                        ("LLKHHAFSFK-BPA", "LLKHHAFSFK", "LKHHAFSFK", "C-term BPA", 7, (8, 9)),
                    ]
                    for r_idx, row in enumerate(
                        ws.iter_rows(min_row=5, max_row=13, values_only=True), start=5
                    ):
                        if not row:
                            continue
                        for sub_id, prec_seq, prod_seq, mod_raw, time_col, col_pair in panel_specs:
                            if time_col >= len(row) or row[time_col] is None:
                                continue
                            t_min = float(str(row[time_col]))
                            for rep_i, c_idx in enumerate(col_pair, start=1):
                                raw_val = row[c_idx] if c_idx < len(row) else None
                                q_val, q_raw, v_status, _lod, _lloq = parse_quantitative_cell(
                                    raw_val
                                )
                                rid = _deterministic_assay_record_id(
                                    "maben_2021_erap1_kinetics",
                                    ("Fig S8d", r_idx, c_idx + 1, sub_id, rep_i),
                                )
                                rows.append(
                                    {
                                        "assay_record_id": rid,
                                        "dataset_id": "maben_2021_erap1_kinetics",
                                        "pmid": reg.get("pmid", 34489420),
                                        "doi": str(reg.get("doi") or "10.1038/s41467-021-25564-w"),
                                        "study_label": str(
                                            reg.get("study_label") or "Maben 2021 ERAP1"
                                        ),
                                        "source_accession": "MOESM3",
                                        "source_file": path.name,
                                        "source_locator": f"Source Data_Supplementary Figures.xlsx#Fig S8d!R{r_idx}C{c_idx + 1};substrate_uM=20",
                                        "processing_pathway": "cell_free_erap_digest",
                                        "active_machinery": "ERAP1",
                                        "absent_machinery": "B2M;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome",
                                        "mhc_construct": "none",
                                        "extraction_method": "purified_in_vitro",
                                        "organism_name": "Homo sapiens",
                                        "source_organism": "Homo sapiens",
                                        "mhc_species": "",
                                        "mhc_class": "",
                                        "contrast_group_id": "maben_2021_figs8d_bpa_probe_timecourse",
                                        "arm_id": f"maben2021_figs8d_{sub_id.lower().replace('-', '_')}",
                                        "control_arm_id": ""
                                        if sub_id == "LF9"
                                        else "maben2021_figs8d_lf9",
                                        "perturbation_mode": "none" if sub_id == "LF9" else "other",
                                        "enzyme_isoform": "ERAP1_WT",
                                        "peptide": prod_seq,
                                        "precursor_sequence": prec_seq,
                                        "peptide_modifications_raw": mod_raw,
                                        "substrate_sequence": prec_seq,
                                        "substrate_id": sub_id,
                                        "start_pos": 2,
                                        "end_pos": len(prec_seq),
                                        "n_flank_15": prec_seq[0],
                                        "is_substrate_n_term": False,
                                        "is_substrate_c_term": True,
                                        "incubation_time_min": t_min,
                                        "endpoint": "erap_time_course",
                                        "assay_method": "recombinant_erap1_trimming_timecourse",
                                        "quant_value": q_val,
                                        "quant_raw": q_raw,
                                        "quant_unit": "percent_trimmed",
                                        "qualifier": "="
                                        if v_status in {"observed", "zero_reported"}
                                        else "",
                                        "value_status": v_status,
                                        "replicate_id": str(rep_i),
                                        "eligibility_status": "admitted"
                                        if v_status in {"observed", "zero_reported"}
                                        else "retained_non_observed",
                                    }
                                )
            finally:
                wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_INVITROSPI_NON_AA_RE = re.compile(r"[^A-Z]")


_INVITROSPI_ISOFORM_MAP: dict[str, tuple[str, str, str, str]] = {
    # raw protIsotype -> (enzyme_isoform, active_machinery, pert_target, pert_mode)
    "20S standard": ("c20S", "PSMB5;PSMB6;PSMB7;proteasome", "", "none"),
    "20S K562": ("c20S_K562", "PSMB5;PSMB6;PSMB7;proteasome", "", "allotype_variant"),
    "20S immuno": (
        "i20S",
        "PSMB8;PSMB9;PSMB10;proteasome",
        "PSMB8;PSMB9;PSMB10",
        "allotype_variant",
    ),
    "26S standard": ("c26S", "PSMB5;PSMB6;PSMB7;proteasome", "26S_cap", "allotype_variant"),
    "26S immuno": (
        "i26S",
        "PSMB8;PSMB9;PSMB10;proteasome",
        "PSMB8;PSMB9;PSMB10",
        "allotype_variant",
    ),
}

_INVITROSPI_SPECIES_MAP: dict[str, str] = {
    "human": "Homo sapiens",
    "HHV-4": "Human gammaherpesvirus 4",
    "MuHV-1": "Murid betaherpesvirus 1",
    "HIV-1": "Human immunodeficiency virus 1",
    "Listeria monocytogenes": "Listeria monocytogenes",
    "Mycobacterium tuberculosis": "Mycobacterium tuberculosis",
}

_INVITROSPI_INSTRUMENT_MAP: dict[str, str] = {
    "XL_IT": "LTQ Orbitrap XL (IT-CID)",
    "XL_FT": "LTQ Orbitrap XL (FT-HCD)",
    "QE_FT": "Q Exactive",
    "Fusion": "Orbitrap Fusion",
}


def _classify_invitrospi_splice_type(product_type: str, raw_splice: str) -> tuple[bool, str]:
    if product_type == "PCP":
        return False, "none"
    tokens = {t.strip().lower() for t in raw_splice.split(";") if t.strip()}
    if not tokens:
        return True, "unknown"
    if tokens <= {"cis", "revcis"}:
        return True, "cis"
    if tokens == {"trans"}:
        return True, "trans"
    return True, "unknown"


def parse_invitrospi_proteasomedb(csv_path: str | Path) -> pd.DataFrame:
    """Parse Roetschke 2023 (PMID 36627305) invitroSPI ``ProteasomeDB.csv`` (#1092).

    Aggregates PSM rows by ``(substrate, proteasome isoform, digest time, instrument,
    peptide product, splice classification, positions, PTM, synthesis-error flag)`` into
    ``processing_assays.parquet`` rows with ``endpoint="proteasome_cleavage"`` and
    ``quant_unit="psm_count"``. For non-spliced ``PCP`` products, restores native
    ``I``/``L`` residues directly from ``substrateSeq[start_pos-1:end_pos]`` and derives
    exact 15-mer N/C flanking sequences and substrate-terminus flags.
    """
    path = Path(csv_path)
    reg = load_processing_assays_registry().get("invitrospi_2023_proteasome", {})
    pmid = int(reg.get("pmid", 36627305))
    doi = str(reg.get("doi") or "10.1038/s41597-022-01890-6")
    study_label = str(
        reg.get("study_label")
        or "Roetschke 2023 — invitroSPI purified 20S & immunoproteasome digest atlas"
    )
    accession = ";".join(
        reg.get("source_accessions") or ("PMC9832164", "10.6084/m9.figshare.17143865.v1")
    )
    conflict_note = (
        "ProteasomeDB.csv substitutes I->L in pepSeq; native I/L residues are restored "
        "from substrateSeq for non-spliced PCP rows (0 mismatches), while spliced PSP "
        "rows retain reported I->L sequences and synErrSR2='yes' rows carry "
        "eligibility_status='synthesis_error_flagged' (#1092)."
    )

    raw = pd.read_csv(path, low_memory=False)
    if raw.empty:
        return empty_processing_assays_frame()

    # Track substrates assayed across multiple proteasome isoforms for contrast linkage.
    iso_counts = raw.groupby("substrateID")["protIsotype"].nunique()
    multi_iso_subs = {str(sub_id) for sub_id in iso_counts[iso_counts > 1].index}
    c20s_sub_times = {
        (str(sub_id), float(t_h))
        for sub_id, t_h in raw.loc[
            raw["protIsotype"].astype(str) == "20S standard", ["substrateID", "digestTime"]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
        if pd.notna(t_h)
    }

    grp_cols = [
        "substrateID",
        "substrateSeq",
        "substrateOrigin",
        "substrateSpecies",
        "protIsotype",
        "digestTime",
        "proteasomeSpecies",
        "instrument",
        "fragmentation",
        "pepSeq",
        "productType",
        "spliceType",
        "positions",
        "PTM",
        "synErrSR2",
    ]
    for col in grp_cols:
        if col not in raw.columns:
            raw[col] = ""
    raw["_qval_num"] = (
        pd.to_numeric(raw["qValue"], errors="coerce") if "qValue" in raw.columns else np.nan
    )
    raw["_ion_num"] = (
        pd.to_numeric(raw["ionScore"], errors="coerce") if "ionScore" in raw.columns else np.nan
    )
    raw["_run_key"] = (
        raw["sampleID"].astype(str)
        if "sampleID" in raw.columns
        else pd.Series("", index=raw.index, dtype="string")
    )

    agg = (
        raw.groupby(grp_cols, dropna=False, sort=False)
        .agg(
            n_psms=("pepSeq", "size"),
            best_qvalue=("_qval_num", "min"),
            best_ion_score=("_ion_num", "max"),
            n_samples=("_run_key", "nunique"),
        )
        .reset_index()
    )

    rows: list[dict[str, Any]] = []
    for rec in agg.to_dict("records"):
        sub_id = str(rec["substrateID"] or "").strip()
        sub_seq = _INVITROSPI_NON_AA_RE.sub("", str(rec["substrateSeq"] or "").strip().upper())
        sub_origin = str(rec["substrateOrigin"] or "").strip()
        sub_uniprot = sub_origin.split("|", 1)[0].strip() if "|" in sub_origin else ""
        if sub_uniprot.lower() in {"nan", "na", "none"}:
            sub_uniprot = ""
        sub_sp_raw = str(rec["substrateSpecies"] or "").strip()
        src_org = _INVITROSPI_SPECIES_MAP.get(sub_sp_raw, sub_sp_raw or "Homo sapiens")
        prot_sp_raw = str(rec["proteasomeSpecies"] or "human").strip()
        org_name = _INVITROSPI_SPECIES_MAP.get(prot_sp_raw, "Homo sapiens")

        iso_raw = str(rec["protIsotype"] or "").strip()
        isoform, act_mach, pert_target, pert_mode = _INVITROSPI_ISOFORM_MAP.get(
            iso_raw, (iso_raw or "proteasome", "proteasome", "", "other")
        )
        t_h_raw = rec["digestTime"]
        t_h = float(t_h_raw) if pd.notna(t_h_raw) else math.nan
        inc_min = t_h * 60.0 if not math.isnan(t_h) else math.nan
        t_slug = f"{int(t_h)}h" if not math.isnan(t_h) else "na"

        inst_raw = str(rec["instrument"] or "").strip()
        inst_name = _INVITROSPI_INSTRUMENT_MAP.get(inst_raw, inst_raw)
        frag_raw = str(rec["fragmentation"] or "").strip()

        prod_type = str(rec["productType"] or "").strip().upper()
        raw_splice = "" if pd.isna(rec["spliceType"]) else str(rec["spliceType"]).strip()
        pos_str = "" if pd.isna(rec["positions"]) else str(rec["positions"]).strip()
        ptm_raw = "" if pd.isna(rec["PTM"]) else str(rec["PTM"]).strip()
        syn_err = "" if pd.isna(rec["synErrSR2"]) else str(rec["synErrSR2"]).strip().lower()
        pep_raw = _INVITROSPI_NON_AA_RE.sub("", str(rec["pepSeq"] or "").strip().upper())
        if not pep_raw:
            continue

        is_spliced, splice_type = _classify_invitrospi_splice_type(prod_type, raw_splice)
        pep_out = pep_raw
        start_pos: Any = pd.NA
        end_pos: Any = pd.NA
        n_flank = ""
        c_flank = ""
        is_n_term: Any = pd.NA
        is_c_term: Any = pd.NA

        if not is_spliced and pos_str and ";" not in pos_str and "_" in pos_str and sub_seq:
            parts = pos_str.split("_")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                s_pos, e_pos = int(parts[0]), int(parts[1])
                if 1 <= s_pos <= e_pos <= len(sub_seq):
                    native_slice = sub_seq[s_pos - 1 : e_pos]
                    if native_slice.replace("I", "L") == pep_raw.replace("I", "L"):
                        pep_out = native_slice
                    start_pos = s_pos
                    end_pos = e_pos
                    n_flank = sub_seq[max(0, s_pos - 16) : s_pos - 1]
                    c_flank = sub_seq[e_pos : e_pos + 15]
                    is_n_term = s_pos == 1
                    is_c_term = e_pos == len(sub_seq)

        in_contrast = sub_id in multi_iso_subs
        arm_id = f"{sub_id.lower()}_{isoform.lower()}_{t_slug}"
        ctrl_arm = ""
        cg_id = ""
        if in_contrast:
            cg_id = f"invitrospi_{sub_id.lower()}_isoform"
            if isoform != "c20S" and not math.isnan(t_h) and (sub_id, t_h) in c20s_sub_times:
                ctrl_arm = f"{sub_id.lower()}_c20s_{t_slug}"
            elif isoform == "c20S":
                pert_target = ""
                pert_mode = "none"
        else:
            pert_target = ""
            pert_mode = "none"

        q_best = float(rec["best_qvalue"]) if pd.notna(rec["best_qvalue"]) else math.nan
        if not math.isnan(q_best):
            q_best = min(max(q_best, 0.0), 1.0)
        ion_best = float(rec["best_ion_score"]) if pd.notna(rec["best_ion_score"]) else math.nan
        n_psms = int(rec["n_psms"])
        n_samples = int(rec["n_samples"])
        elig = "synthesis_error_flagged" if syn_err == "yes" else "admitted"
        ion_txt = f"{ion_best:.2f}" if not math.isnan(ion_best) else "na"
        loc = (
            f"substrate={sub_id};isoform={iso_raw};time_h={t_slug};frag={frag_raw};"
            f"pos={pos_str};raw_splice={raw_splice or 'none'};"
            f"best_ion_score={ion_txt};n_samples={n_samples}"
        )
        rid = _deterministic_assay_record_id(
            "invitrospi_2023_proteasome",
            (
                sub_id,
                iso_raw,
                t_slug,
                inst_raw,
                frag_raw,
                pep_out,
                prod_type,
                raw_splice,
                pos_str,
                ptm_raw,
                syn_err,
            ),
        )
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "invitrospi_2023_proteasome",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": accession,
                "source_file": path.name,
                "source_locator": loc,
                "processing_pathway": "cell_free_proteasome_digest",
                "active_machinery": act_mach,
                "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP",
                "mhc_construct": "none",
                "extraction_method": "purified_in_vitro",
                "organism_name": org_name,
                "source_organism": src_org,
                "mhc_species": "",
                "mhc_class": "",
                "contrast_group_id": cg_id,
                "arm_id": arm_id,
                "control_arm_id": ctrl_arm,
                "perturbation_target": pert_target,
                "perturbation_mode": pert_mode,
                "enzyme_isoform": isoform,
                "peptide": pep_out,
                "peptide_modifications_raw": ptm_raw,
                "substrate_sequence": sub_seq,
                "substrate_uniprot": sub_uniprot,
                "substrate_id": sub_id,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "n_flank_15": n_flank,
                "c_flank_15": c_flank,
                "is_substrate_n_term": is_n_term,
                "is_substrate_c_term": is_c_term,
                "is_spliced": is_spliced,
                "splice_type": splice_type,
                "incubation_time_min": inc_min,
                "instrument": inst_name,
                "acquisition_mode": "DDA",
                "ms1_resolution_tier": "high_res",
                "prep_protocol": "enzymatic_digest",
                "ip_antibody": "none",
                "search_engine": "Mascot;invitroSPI",
                "ms_id_evidence": "msms",
                "endpoint": "proteasome_cleavage",
                "assay_method": "purified_proteasome_in_vitro_digest_lcms",
                "quant_value": float(n_psms),
                "quant_raw": str(n_psms),
                "quant_unit": "psm_count",
                "qualifier": "=",
                "value_status": "observed",
                "adj_pvalue": q_best,
                "eligibility_status": elig,
                "source_conflict_note": conflict_note,
            }
        )

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_bashirova_2020_tapasin_dependence() -> pd.DataFrame:
    """Emit all 97 Bashirova 2020 (PMID 33097667) Table S1 HLA-I tapasin-dependence scores (#1095).

    Values are ``MFI ratio (+tpn/-tpn)`` measured in 721.220+tapasin vs. 721.220 cells
    (higher ratio = stronger tapasin dependence, e.g. ``HLA-B*44:02 = 190.40`` vs.
    ``HLA-B*44:05 = 1.82``; ``log2_fc_vs_control = log2(mfi_ratio)``).
    """
    reg = load_processing_assays_registry().get("bashirova_2020_tapasin_dependence", {})
    pmid = int(reg.get("pmid", 33097667))
    doi = str(reg.get("doi") or "10.1073/pnas.2013554117")
    study_label = str(
        reg.get("study_label")
        or "Bashirova 2020 — Quantitative HLA class I allele tapasin-dependence scores"
    )
    entries = reg.get("table_s1_alleles") or []
    rows: list[dict[str, Any]] = []
    for rec in entries:
        allele = str(rec["allele"]).strip()
        ratio = float(rec["mfi_ratio"])
        sd = float(rec["sd"])
        rid = _deterministic_assay_record_id("bashirova_2020_tapasin_dependence", (allele,))
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "bashirova_2020_tapasin_dependence",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": "PMC7668082",
                "source_file": "pnas.2013554117.sapp.pdf",
                "source_locator": f"Table S1!{allele};sd={sd:.2f}",
                "processing_pathway": "allele_chaperone_dependence",
                "active_machinery": "MHC;TAPBP",
                "absent_machinery": "",
                "mhc_construct": "mhc_transfectant",
                "extraction_method": "unknown",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "721.220",
                "source_tissue": "EBV-LCL",
                "mhc_class": "I",
                "mhc_allele_set": allele,
                "contrast_group_id": "bashirova_2020_721_220_tpn_panel",
                "arm_id": f"bashirova2020_{allele.lower().replace('*', '_').replace(':', '_').replace('-', '_')}",
                "control_arm_id": "",
                "perturbation_target": "TAPBP",
                "perturbation_mode": "absent_vs_present",
                "peptide": "",
                "endpoint": "tapasin_dependence_score",
                "assay_method": "flow_cytometry_surface_mfi_ratio_721_220_plus_over_minus_tpn",
                "quant_value": ratio,
                "quant_raw": f"{ratio:.2f}",
                "quant_unit": "mfi_ratio_tpn_plus_over_minus",
                "qualifier": "=",
                "value_status": "observed",
                "log2_fc_vs_control": math.log2(ratio) if ratio > 0 else math.nan,
                "eligibility_status": "admitted",
            }
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_hartman_2010_cell_free_class2() -> pd.DataFrame:
    """Emit Hartman 2010 (PMID 21037588) cell-free CatB/H/S + HLA-DR1 + HLA-DM epitopes (#1096)."""
    reg = load_processing_assays_registry().get("hartman_2010_cell_free_class2", {})
    pmid = int(reg.get("pmid", 21037588))
    doi = str(reg.get("doi") or "10.1038/nm.2248")
    study_label = str(
        reg.get("study_label")
        or "Hartman 2010 — Cell-free reconstituted Class II processing (CatB/H/S + DR1 +/- DM)"
    )
    substrates: dict[str, dict[str, Any]] = reg.get("substrates") or {}
    epitopes: list[dict[str, Any]] = reg.get("epitopes") or []
    rows: list[dict[str, Any]] = []
    for rec in epitopes:
        sub_id = str(rec["substrate_id"]).strip()
        sub_meta = substrates.get(sub_id, {})
        sub_seq = str(sub_meta.get("sequence") or "").strip().upper()
        src_org = str(sub_meta.get("source_organism") or "Homo sapiens").strip()
        pep = str(rec["peptide"]).strip().upper()
        mod_raw = str(rec.get("modifications") or "").strip()
        locator = str(rec.get("locator") or "").strip()
        mass_da = float(rec["mass_da"]) if rec.get("mass_da") is not None else math.nan

        start_pos: Any = pd.NA
        end_pos: Any = pd.NA
        n_flank = ""
        c_flank = ""
        is_n_term: Any = pd.NA
        is_c_term: Any = pd.NA
        if sub_seq and pep in sub_seq:
            idx = sub_seq.find(pep)
            s_pos = idx + 1
            e_pos = idx + len(pep)
            start_pos = s_pos
            end_pos = e_pos
            n_flank = sub_seq[max(0, idx - 15) : idx]
            c_flank = sub_seq[e_pos : e_pos + 15]
            is_n_term = s_pos == 1
            is_c_term = e_pos == len(sub_seq)

        rid = _deterministic_assay_record_id(
            "hartman_2010_cell_free_class2",
            (sub_id, pep, mod_raw, locator),
        )
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "hartman_2010_cell_free_class2",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": "PMC3058316",
                "source_file": "NIHMS224657-supplement-1.pdf",
                "source_locator": f"{locator};mass_da={mass_da:.2f}"
                if not math.isnan(mass_da)
                else locator,
                "processing_pathway": "cell_free_reconstituted_class2",
                "active_machinery": "CTSB;CTSH;CTSS;HLA-DM;HLA-DR1",
                "absent_machinery": "CD74;HLA-DOA;HLA-DOB;IFI30;LGMN",
                "mhc_construct": "soluble_recombinant",
                "extraction_method": "purified_in_vitro",
                "organism_name": "Homo sapiens",
                "source_organism": src_org,
                "mhc_species": "Homo sapiens",
                "mhc_class": "II",
                "mhc_allele_set": "HLA-DRA*01:01/DRB1*01:01",
                "contrast_group_id": f"hartman_2010_{sub_id.lower()}_dr1_dm",
                "arm_id": f"hartman2010_{sub_id.lower()}_catbhs_dr1_dm_plus",
                "control_arm_id": "",
                "perturbation_target": "HLA-DM",
                "perturbation_mode": "absent_vs_present",
                "enzyme_isoform": "CTSB;CTSH;CTSS",
                "peptide": pep,
                "peptide_modifications_raw": mod_raw,
                "substrate_sequence": sub_seq,
                "substrate_id": sub_id,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "n_flank_15": n_flank,
                "c_flank_15": c_flank,
                "is_substrate_n_term": is_n_term,
                "is_substrate_c_term": is_c_term,
                "temperature_c": 37.0,
                "ph": 5.0,
                "instrument": "MALDI-TOF/TOF",
                "acquisition_mode": "DDA",
                "ms1_resolution_tier": "medium_res",
                "prep_protocol": "enzymatic_digest",
                "ip_antibody": "L243",
                "ms_id_evidence": "msms",
                "endpoint": "class2_cell_free_detection",
                "assay_method": "cell_free_cathepsin_b_h_s_rec_hla_dr1_dm_maldi",
                "quant_value": 1.0,
                "quant_raw": "detected",
                "quant_unit": "binary_detected",
                "qualifier": "=",
                "value_status": "observed",
                "eligibility_status": "admitted",
            }
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_zittlau_2025_intact_degradomics(source_dir: str | Path) -> pd.DataFrame:
    """Parse Zittlau 2025 (PMID 39964708 / PXD058121) 20S intact degradomics workbooks (#1092)."""
    import openpyxl

    root = Path(source_dir)
    reg = load_processing_assays_registry().get("zittlau_2025_intact_degradomics", {})
    pmid = int(reg.get("pmid", 39964708))
    doi = str(reg.get("doi") or "10.1073/pnas.2419607122")
    study_label = str(
        reg.get("study_label")
        or "Zittlau 2025 — Cross-organ mouse 20S proteasome intact degradomics of alpha-synuclein"
    )
    sub_uniprot = str(reg.get("substrate_uniprot") or "P37840").strip()
    sub_seq = str(
        reg.get("substrate_sequence")
        or (
            "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVV"
            "TGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
        )
    ).strip()

    f1_re = re.compile(r"^(20S_AlphaSyn|AlphaSyn)_(\d+)min_R(\d+)$")
    f2_re = re.compile(r"^20S_AlphaSyn_(\d+)min_R(\d+)$")
    f3_re = re.compile(r"^(Brain|Liver|Spleen)_20S_aSyn_(\d+)min_(\d+)$")

    workbooks = (
        ("F1_SF2_SF3_SF4_SF5_SearchResults.xlsx", "f1"),
        ("F2_SF6_SearchResults.xlsx", "f2"),
        ("F3_SF7_SearchResults.xlsx", "f3"),
    )
    rows: list[dict[str, Any]] = []
    for fname, fig_tag in workbooks:
        fpath = root / fname
        if not fpath.is_file():
            continue
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                all_rows = list(ws.iter_rows(values_only=True))
                if len(all_rows) < 2:
                    continue
                hdr = [str(c or "").strip() for c in all_rows[0]]
                if "Sequence" not in hdr:
                    continue
                h_idx = {h: i for i, h in enumerate(hdr) if h}
                seq_i = h_idx["Sequence"]
                start_i = h_idx.get("Start AA")
                end_i = h_idx.get("End AA")
                int_i = h_idx.get("Intensity")
                frag_i = h_idx.get("Frag Type")
                mod_i = h_idx.get("Localized Mod")
                err_i = h_idx.get("Error")
                mm_i = h_idx.get("MultiMass Assignment")

                is_no_enzyme = False
                if fig_tag == "f1":
                    m1 = f1_re.match(sheet_name)
                    if not m1:
                        continue
                    cond_tok, t_str, rep_str = m1.groups()
                    time_min = float(t_str)
                    if cond_tok == "AlphaSyn":
                        is_no_enzyme = True
                        isoform = "none"
                        contrast_group = f"zittlau_2025_f1_20s_vs_ctrl_{int(time_min)}min"
                        arm_id = f"f1_asyn_only_{int(time_min)}min"
                        ctrl_arm = ""
                        pert_target = ""
                        pert_mode = "none"
                        tissue = ""
                    else:
                        isoform = "mouse_liver_20S"
                        contrast_group = f"zittlau_2025_f1_20s_vs_ctrl_{int(time_min)}min"
                        arm_id = f"f1_liver_20s_{int(time_min)}min"
                        ctrl_arm = f"f1_asyn_only_{int(time_min)}min"
                        pert_target = "proteasome"
                        pert_mode = "absent_vs_present"
                        tissue = "Liver"
                elif fig_tag == "f2":
                    m2 = f2_re.match(sheet_name)
                    if not m2:
                        continue
                    t_str, rep_str = m2.groups()
                    time_min = float(t_str)
                    isoform = "mouse_liver_20S"
                    contrast_group = "zittlau_2025_f2_liver_20s_timecourse"
                    arm_id = f"f2_liver_20s_{int(time_min)}min"
                    ctrl_arm = "f2_liver_20s_0min" if time_min > 0 else ""
                    pert_target = ""
                    pert_mode = "none"
                    tissue = "Liver"
                else:
                    m3 = f3_re.match(sheet_name)
                    if not m3:
                        continue
                    organ, t_str, rep_str = m3.groups()
                    time_min = float(t_str)
                    organ_lc = organ.lower()
                    iso_map = {
                        "brain": "mouse_brain_c20S",
                        "liver": "mouse_liver_20S",
                        "spleen": "mouse_spleen_i20S",
                    }
                    isoform = iso_map[organ_lc]
                    contrast_group = f"zittlau_2025_f3_organ_20s_{int(time_min)}min"
                    arm_id = f"f3_{organ_lc}_20s_{int(time_min)}min"
                    ctrl_arm = f"f3_brain_20s_{int(time_min)}min" if organ_lc != "brain" else ""
                    pert_target = "proteasome_isoform" if organ_lc != "brain" else ""
                    pert_mode = "allotype_variant" if organ_lc != "brain" else "none"
                    tissue = organ

                for r_idx, row in enumerate(all_rows[1:], start=2):
                    if len(row) <= seq_i or not row[seq_i]:
                        continue
                    raw_seq = str(row[seq_i]).strip().upper()
                    pep = re.sub(r"[^A-Z]", "", raw_seq)
                    if not pep:
                        continue
                    raw_start = row[start_i] if start_i is not None and len(row) > start_i else None
                    s_pos = int(raw_start) if isinstance(raw_start, (int, float)) else -1
                    raw_end = row[end_i] if end_i is not None and len(row) > end_i else None
                    e_pos = int(raw_end) if isinstance(raw_end, (int, float)) else -1
                    if s_pos >= 1 and e_pos >= s_pos and e_pos <= len(sub_seq):
                        n_flank = sub_seq[max(0, s_pos - 16) : s_pos - 1]
                        c_flank = sub_seq[e_pos : min(len(sub_seq), e_pos + 15)]
                        is_nterm = s_pos == 1
                        is_cterm = e_pos == len(sub_seq)
                    else:
                        n_flank = ""
                        c_flank = ""
                        is_nterm = False
                        is_cterm = False

                    raw_int = row[int_i] if int_i is not None and len(row) > int_i else None
                    q_val = (
                        float(raw_int)
                        if isinstance(raw_int, (int, float)) and not math.isnan(float(raw_int))
                        else math.nan
                    )
                    v_status = "observed" if not math.isnan(q_val) else "missing"
                    raw_mm = row[mm_i] if mm_i is not None and len(row) > mm_i else None
                    mm_n = int(raw_mm) if isinstance(raw_mm, (int, float)) else 1
                    frag_type = (
                        str(row[frag_i] or "").strip()
                        if frag_i is not None and len(row) > frag_i
                        else ""
                    )
                    mod_val = (
                        str(row[mod_i] or "").strip()
                        if mod_i is not None and len(row) > mod_i and row[mod_i] not in (None, 0)
                        else ""
                    )
                    err_val = (
                        f"{float(row[err_i]):.2f}ppm"
                        if err_i is not None
                        and len(row) > err_i
                        and isinstance(row[err_i], (int, float))
                        else ""
                    )

                    if is_no_enzyme:
                        elig = "negative_control_no_enzyme"
                    elif mm_n > 1:
                        elig = "ambiguous_multimass"
                    else:
                        elig = "admitted"

                    rid = _deterministic_assay_record_id(
                        "zittlau_2025_intact_degradomics",
                        (fig_tag, sheet_name, r_idx, pep, s_pos, e_pos),
                    )
                    rows.append(
                        {
                            "assay_record_id": rid,
                            "dataset_id": "zittlau_2025_intact_degradomics",
                            "pmid": pmid,
                            "doi": doi,
                            "study_label": study_label,
                            "source_accession": "PXD058121;PMC11874349",
                            "source_file": fname,
                            "source_locator": f"{sheet_name}!R{r_idx}"
                            + (f";{frag_type}" if frag_type else "")
                            + (f";err={err_val}" if err_val else "")
                            + (f";multimass={mm_n}" if mm_n > 1 else ""),
                            "processing_pathway": "cell_free_proteasome_digest",
                            "active_machinery": "" if is_no_enzyme else "20S_proteasome",
                            "absent_machinery": (
                                "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome"
                                if is_no_enzyme
                                else "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP"
                            ),
                            "mhc_construct": "none",
                            "extraction_method": "purified_in_vitro",
                            "organism_name": "Mus musculus",
                            "source_organism": "Homo sapiens",
                            "mhc_species": "",
                            "cell_line_name": "",
                            "source_tissue": tissue,
                            "mhc_class": "",
                            "mhc_allele_set": "",
                            "peptide": pep,
                            "peptide_modifications_raw": mod_val,
                            "substrate_uniprot": sub_uniprot,
                            "substrate_sequence": sub_seq,
                            "start_pos": s_pos,
                            "end_pos": e_pos,
                            "n_flank_15": n_flank,
                            "c_flank_15": c_flank,
                            "is_substrate_n_term": is_nterm,
                            "is_substrate_c_term": is_cterm,
                            "is_spliced": False,
                            "splice_type": "none",
                            "enzyme_isoform": isoform,
                            "temperature_c": 37.0,
                            "ph": 7.4,
                            "incubation_time_min": time_min,
                            "contrast_group_id": contrast_group,
                            "arm_id": arm_id,
                            "control_arm_id": ctrl_arm,
                            "perturbation_target": pert_target,
                            "perturbation_mode": pert_mode,
                            "biological_replicate": rep_str,
                            "endpoint": "proteasome_cleavage",
                            "quant_value": q_val,
                            "quant_unit": "peak_intensity",
                            "quant_raw": "" if math.isnan(q_val) else f"{q_val:.6g}",
                            "qualifier": "=",
                            "value_status": v_status,
                            "instrument": "Q Exactive UHMR",
                            "acquisition_mode": "native_top_down_intact_ms",
                            "prep_protocol": "purified_20s_intact_degradomics",
                            "search_engine": "ClipsMS",
                            "ms_id_evidence": "msms",
                            "eligibility_status": elig,
                        }
                    )
        finally:
            wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_MEROPS_STAGE5_PROTEASES: dict[str, tuple[str, str]] = {
    "C01.034": ("CTSS", "cathepsin S"),
    "C01.032": ("CTSL", "cathepsin L"),
    "C13.004": ("LGMN", "legumain (AEP)"),
    "C01.036": ("CTSK", "cathepsin K"),
    "C01.009": ("CTSV", "cathepsin V (L2)"),
    "A01.010": ("CTSE", "cathepsin E"),
    "A01.009": ("CTSD", "cathepsin D"),
    "C01.060": ("CTSB", "cathepsin B"),
    "S01.133": ("CTSG", "cathepsin G"),
    "C01.040": ("CTSH", "cathepsin H"),
    "C01.070": ("CTSC", "cathepsin C (DPPI)"),
}

_AA3_TO_1: dict[str, str] = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
}


def _normalize_merops_organism(raw_org: str) -> str:
    text = raw_org.strip()
    if not text or text.upper() == "NULL":
        return ""
    if text == "Mus musculus (Mouse)":
        return "Mus musculus"
    if text == "Homo sapiens (Human)":
        return "Homo sapiens"
    return text


def _fetch_uniprot_sequences(
    accessions: Iterable[str],
    *,
    cache_path: Path | None = None,
    batch_size: int = 200,
    timeout: float = 60.0,
) -> dict[str, str]:
    """Fetch canonical protein sequences from UniProtKB REST in batches, with local JSON caching (#1143)."""
    cached: dict[str, str] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached = {str(k).strip(): str(v).strip() for k, v in loaded.items() if k}
        except (OSError, ValueError):
            cached = {}

    wanted = sorted({str(a).strip() for a in accessions if str(a or "").strip()})
    missing = [acc for acc in wanted if acc not in cached]
    if missing:
        fetched_any = False
        for idx in range(0, len(missing), batch_size):
            batch = missing[idx : idx + batch_size]
            url = (
                "https://rest.uniprot.org/uniprotkb/accessions?accessions="
                + urllib.parse.quote(",".join(batch))
                + "&format=fasta"
            )
            last_err: Exception | None = None
            text = ""
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "hitlist-processing-assays/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        text = resp.read().decode("utf-8", errors="replace")
                    last_err = None
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                    if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                        last_err = None
                        text = ""
                        break
                    last_err = exc
                    if attempt < 2:
                        time.sleep(2.0 * (attempt + 1))
            if last_err is not None:
                raise last_err
            cur_acc: str | None = None
            cur_parts: list[str] = []
            for line in text.splitlines():
                if line.startswith(">"):
                    if cur_acc is not None:
                        cached[cur_acc] = "".join(cur_parts)
                        fetched_any = True
                    toks = line[1:].split("|")
                    cur_acc = toks[1].strip() if len(toks) >= 2 else line[1:].split()[0].strip()
                    cur_parts = []
                elif line.strip():
                    cur_parts.append(line.strip())
            if cur_acc is not None:
                cached[cur_acc] = "".join(cur_parts)
                fetched_any = True
        # Mark unresolved accessions as empty string in cache so repeated builds don't re-query.
        for acc in missing:
            if acc not in cached:
                cached[acc] = ""
                fetched_any = True
        if cache_path is not None and fetched_any:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f".{cache_path.name}.part")
            tmp.write_text(json.dumps(cached, sort_keys=True), encoding="utf-8")
            tmp.replace(cache_path)

    return {acc: seq for acc, seq in cached.items() if seq}


def parse_merops_endolysosomal_proteases(
    substrate_search_txt: str | Path,
    *,
    substrate_sequences: Mapping[str, str] | None = None,
    fetch_uniprot: bool = False,
    uniprot_cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Parse EMBL-EBI MEROPS Substrate_search.txt for Stage 5 endolysosomal proteases (#1096, #1143).

    Extracts all cleavage sites for the 11 canonical MHC-II endolysosomal proteases
    (CTSS, CTSL, LGMN/AEP, CTSK, CTSV, CTSE, CTSD, CTSB, CTSG, CTSH, CTSC). When
    ``substrate_sequences`` are supplied (or ``fetch_uniprot=True`` resolves them via
    UniProtKB REST with local caching), each cleavage site's ``P4..P1 | P1'..P4'`` motif
    is verified at 1-based ``start_pos`` (P1); exact matches populate ``substrate_sequence``,
    true up-to-15-aa ``n_flank_15`` (P15..P1) and ``c_flank_15`` (P1'..P15'), and exact
    ``is_substrate_n_term`` / ``is_substrate_c_term`` flags. Unresolved or coordinate-mismatched
    rows preserve MEROPS's original P4..P1 / P1'..P4' flanks verbatim without fabrication.
    """
    path = Path(substrate_search_txt)
    reg = load_processing_assays_registry().get("merops_2022_endolysosomal_proteases", {})
    pmid = int(reg.get("pmid", 29145643))
    doi = str(reg.get("doi") or "10.1093/nar/gkx1134")
    study_label = str(
        reg.get("study_label")
        or "MEROPS 12 — Curated endolysosomal protease cleavage sites (CTSS/L/B/H/D/E/V/K/G/C & LGMN)"
    )

    def _unquote(tok: str) -> str:
        s = tok.strip()
        if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
            s = s[1:-1]
        return "" if s.upper() == "NULL" else s.strip()

    raw_text = path.read_bytes().decode("latin-1")
    parsed_lines: list[tuple[str, str, list[str], str, str, str, int, str, str, str]] = []
    uniprot_ids: set[str] = set()
    for line in raw_text.splitlines():
        parts = line.split("\t")
        if len(parts) < 23:
            continue
        m_code = _unquote(parts[1])
        if m_code not in _MEROPS_STAGE5_PROTEASES:
            continue
        cle_id = _unquote(parts[0])
        p_raw = [_unquote(parts[i]) for i in range(4, 12)]
        n_flank = "".join(_AA3_TO_1.get(tok, "") for tok in p_raw[:4])
        c_flank = "".join(_AA3_TO_1.get(tok, "") for tok in p_raw[4:])
        if not (n_flank + c_flank):
            continue
        citation = _unquote(parts[12])
        uniprot = _unquote(parts[13])
        p1_pos_raw = _unquote(parts[14])
        p1_pos = int(p1_pos_raw) if p1_pos_raw.isdigit() else -1
        src_org = _normalize_merops_organism(_unquote(parts[15]))
        method = _unquote(parts[20])
        cleavage_type = _unquote(parts[22]).lower()
        if uniprot:
            uniprot_ids.add(uniprot)
        parsed_lines.append(
            (
                m_code,
                cle_id,
                p_raw,
                n_flank,
                c_flank,
                citation,
                p1_pos,
                uniprot,
                src_org,
                f"{method}\t{cleavage_type}",
            )
        )

    seq_map: dict[str, str] = {}
    if substrate_sequences is not None:
        seq_map = {
            str(k).strip(): str(v).strip().upper()
            for k, v in substrate_sequences.items()
            if k and v
        }
    elif fetch_uniprot and uniprot_ids:
        cache_p = (
            Path(uniprot_cache_path)
            if uniprot_cache_path is not None
            else path.parent / "merops_uniprot_substrates.json"
        )
        seq_map = _fetch_uniprot_sequences(uniprot_ids, cache_path=cache_p)

    rows: list[dict[str, Any]] = []
    for (
        m_code,
        cle_id,
        p_raw,
        n_flank,
        c_flank,
        citation,
        p1_pos,
        uniprot,
        src_org,
        meta_pair,
    ) in parsed_lines:
        method, cleavage_type = meta_pair.split("\t", 1)
        gene_sym, _prot_label = _MEROPS_STAGE5_PROTEASES[m_code]
        p1_aa = _AA3_TO_1.get(p_raw[3], "")
        p1p_aa = _AA3_TO_1.get(p_raw[4], "")
        has_canon_scissile = bool(p1_aa and p1p_aa)
        window = n_flank + c_flank

        if cleavage_type == "theoretical":
            elig = "theoretical_prediction_excluded"
        elif not has_canon_scissile:
            elig = "non_canonical_p1_p1prime"
        elif cleavage_type == "synthetic":
            elig = "synthetic_substrate"
        else:
            elig = "admitted"

        substrate_seq = ""
        n_flank_out = n_flank
        c_flank_out = c_flank
        is_n_term = p1_pos == 1
        is_c_term = False
        if seq_map and uniprot and p1_pos > 0:
            candidate_seq = seq_map.get(uniprot) or seq_map.get(uniprot.split("-")[0], "")
            if candidate_seq and p1_pos <= len(candidate_seq):
                got_n = candidate_seq[max(0, p1_pos - len(n_flank)) : p1_pos]
                got_c = candidate_seq[p1_pos : p1_pos + len(c_flank)]
                if got_n == n_flank and got_c == c_flank:
                    substrate_seq = candidate_seq
                    n_flank_out = candidate_seq[max(0, p1_pos - 15) : p1_pos]
                    c_flank_out = candidate_seq[p1_pos : p1_pos + 15]
                    is_n_term = p1_pos == 1
                    is_c_term = p1_pos == len(candidate_seq)

        is_ms = method == "MS"
        rows.append(
            {
                "assay_record_id": f"merops2022:{cle_id}",
                "dataset_id": "merops_2022_endolysosomal_proteases",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": f"MEROPS:{m_code}",
                "source_file": path.name,
                "source_locator": (
                    f"{path.name}:{cle_id};code={m_code};type={cleavage_type or 'unknown'}"
                    + (f";method={method}" if method else "")
                    + (f";ref={citation[:80]}" if citation else "")
                ),
                "processing_pathway": "cell_free_endolysosomal_proteolysis",
                "active_machinery": gene_sym,
                "absent_machinery": "CD74;HLA-DM;HLA-DOA;HLA-DOB;MHC",
                "mhc_construct": "none",
                "extraction_method": "purified_in_vitro",
                "organism_name": src_org or "Homo sapiens",
                "source_organism": src_org or "Homo sapiens",
                "mhc_species": "",
                "cell_line_name": "",
                "source_tissue": "",
                "mhc_class": "II",
                "mhc_allele_set": "",
                "peptide": window,
                "peptide_modifications_raw": (
                    ";".join(
                        f"{lbl}={tok}"
                        for lbl, tok in zip(
                            ("P4", "P3", "P2", "P1", "P1'", "P2'", "P3'", "P4'"), p_raw, strict=True
                        )
                        if tok and tok != "-" and tok not in _AA3_TO_1
                    )
                ),
                "substrate_uniprot": uniprot,
                "substrate_sequence": substrate_seq,
                "start_pos": p1_pos,
                "end_pos": p1_pos,
                "n_flank_15": n_flank_out,
                "c_flank_15": c_flank_out,
                "is_substrate_n_term": is_n_term,
                "is_substrate_c_term": is_c_term,
                "is_spliced": False,
                "splice_type": "none",
                "enzyme_isoform": gene_sym,
                "contrast_group_id": "",
                "arm_id": f"merops_{gene_sym.lower()}_{cleavage_type or 'experimental'}",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "endpoint": "endolysosomal_cleavage",
                "quant_value": 1.0,
                "quant_unit": "cleavage_detected",
                "quant_raw": "1",
                "qualifier": "=",
                "value_status": "observed",
                "instrument": "",
                "acquisition_mode": "ms_cleavage_profiling" if is_ms else "non_ms",
                "ms1_resolution_tier": "unknown" if is_ms else "non_ms",
                "prep_protocol": "pics_tails_or_merops_curated_cleavage",
                "search_engine": "",
                "ms_id_evidence": "msms" if is_ms else "unreported",
                "eligibility_status": elig,
            }
        )

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


# ── #1128 Wave B: Non-classical MHC & innate-receptor assay parsers ─────────

_HUISMAN_2023_ROUND_SPECS: tuple[tuple[str, int, int, str, str, str], ...] = (
    # (sheet, seq_col_idx, cnt_col_idx, arm_id, receptor_family, selection_label)
    ("9mer peptides", 15, 16, "9mer_nkg2a_r3", "nkg2a_cd94", "CD94/NKG2A_round3"),
    ("9mer peptides", 18, 19, "9mer_nkg2c_r3", "nkg2c_cd94", "CD94/NKG2C_round3"),
    ("9mer peptides", 21, 22, "9mer_nkg2a_to_nkg2a_r4", "nkg2a_cd94", "CD94/NKG2A_to_NKG2A_round4"),
    ("9mer peptides", 24, 25, "9mer_nkg2a_to_nkg2c_r4", "nkg2c_cd94", "CD94/NKG2A_to_NKG2C_round4"),
    ("9mer peptides", 27, 28, "9mer_nkg2c_to_nkg2a_r4", "nkg2a_cd94", "CD94/NKG2C_to_NKG2A_round4"),
    ("9mer peptides", 30, 31, "9mer_nkg2c_to_nkg2c_r4", "nkg2c_cd94", "CD94/NKG2C_to_NKG2C_round4"),
    ("10mer peptides", 9, 10, "10mer_nkg2c_r3", "nkg2c_cd94", "CD94/NKG2C_10mer_round3"),
)

_CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def parse_huisman_2023_hlae_nkg2x(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Huisman et al. 2023 (PMID 37558657) HLA-E*01:03 CD94/NKG2A & NKG2C library (#1128).

    Ingests enriched selection rounds (9-mer A3, C3, AA4, AC4, CA4, CC4 and 10-mer C3)
    from Supplementary Data 1 (``41467_2023_40220_MOESM3_ESM.xlsx``), explicitly separating
    ``nkg2a_cd94`` vs ``nkg2c_cd94`` receptor selection arms without mixing unselected
    random R0 background reads.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("huisman_2023_hlae_nkg2x", {})
    pmid = int(reg.get("pmid", 37558657))
    doi = str(reg.get("doi") or "10.1038/s41467-023-40220-1")
    study_label = str(
        reg.get("study_label")
        or "Huisman 2023 — HLA-E*01:03 yeast-display CD94/NKG2A & CD94/NKG2C peptide library"
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        by_sheet: dict[str, list[tuple[int, int, str, str, str]]] = {}
        for sheet, scol, ccol, arm_id, rec_fam, sel_lbl in _HUISMAN_2023_ROUND_SPECS:
            by_sheet.setdefault(sheet, []).append((scol, ccol, arm_id, rec_fam, sel_lbl))
        for sheet, specs in by_sheet.items():
            if sheet not in wb.sheetnames:
                continue
            ws = wb[sheet]
            for row_idx, raw_row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
                n_cols = len(raw_row)
                for scol, ccol, arm_id, rec_fam, sel_lbl in specs:
                    if ccol >= n_cols:
                        continue
                    seq_val = raw_row[scol]
                    cnt_val = raw_row[ccol]
                    if seq_val is None or cnt_val is None:
                        continue
                    pep = str(seq_val).strip().upper()
                    if not pep or not _CANONICAL_AA_RE.fullmatch(pep):
                        continue
                    try:
                        cnt = float(cnt_val)
                    except (TypeError, ValueError):
                        continue
                    rows.append(
                        {
                            "assay_record_id": _deterministic_assay_record_id(
                                "huisman_2023_hlae_nkg2x", (arm_id, pep)
                            ),
                            "dataset_id": "huisman_2023_hlae_nkg2x",
                            "pmid": pmid,
                            "doi": doi,
                            "study_label": study_label,
                            "source_accession": "PMC10412585",
                            "source_file": path.name,
                            "source_locator": f"{path.name}!{sheet}:r{row_idx}:{sel_lbl}",
                            "processing_pathway": "innate_receptor_binding",
                            "active_machinery": "B2M;HLA-E;KLRD1;"
                            + ("KLRC1" if rec_fam == "nkg2a_cd94" else "KLRC2"),
                            "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                            "mhc_construct": "yeast_display_single_chain",
                            "extraction_method": "synthetic_pool",
                            "organism_name": "Homo sapiens",
                            "source_organism": "synthetic",
                            "mhc_species": "Homo sapiens",
                            "mhc_groove_species": "Homo sapiens",
                            "mhc_stalk_species": "Homo sapiens",
                            "mhc_stalk_allele": "",
                            "b2m_species": "Homo sapiens",
                            "effector_species": "Homo sapiens",
                            "effector_receptor_family": rec_fam,
                            "effector_receptor_name": (
                                "NKG2A_CD94" if rec_fam == "nkg2a_cd94" else "NKG2C_CD94"
                            ),
                            "cell_line_name": _registry_display_host("huisman_2023_hlae_nkg2x"),
                            "source_tissue": "",
                            "mhc_class": "non-classical",
                            "mhc_allele_set": "HLA-E*01:03",
                            "contrast_group_id": f"huisman_2023_{sheet.split()[0]}_nkg2x",
                            "arm_id": arm_id,
                            "control_arm_id": "",
                            "perturbation_target": rec_fam,
                            "perturbation_mode": "none",
                            "peptide": pep,
                            "endpoint": "nkg2_cd94_binding",
                            "assay_method": "yeast_display_nkg2x_tetramer_selection_ngs",
                            "quant_value": cnt,
                            "quant_raw": str(int(cnt)) if cnt.is_integer() else str(cnt),
                            "quant_unit": "ngs_read_count",
                            "qualifier": "=",
                            "value_status": "observed",
                            "acquisition_mode": "non_ms",
                            "ms1_resolution_tier": "non_ms",
                            "prep_protocol": "yeast_display_single_chain_trimer",
                            "ms_id_evidence": "unreported",
                            "eligibility_status": "admitted",
                        }
                    )
    finally:
        wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


# Verified 9-mer signal peptides from Lin et al. 2023 Table 1 (PMID 37264229 / PMC10690437).
_LIN_2023_SP_PEPTIDES: dict[str, str] = {
    "1A/3A/4A/2C": "VMAPRTLLL",
    "1A": "VMAPRTLLL",
    "3A": "VMAPRTLLL",
    "4A": "VMAPRTLLL",
    "2C": "VMAPRTLLL",
    "2A": "VMAPRTLVL",
    "5A": "VMPPRTLLL",
    "1B/4B": "VTAPRTLLL",
    "1B": "VTAPRTLLL",
    "4B": "VTAPRTLLL",
    "2B/3B/5B": "VTAPRTVLL",
    "2B": "VTAPRTVLL",
    "3B": "VTAPRTVLL",
    "5B": "VTAPRTVLL",
    "6B/7B": "VMAPRTVLL",
    "6B": "VMAPRTVLL",
    "7B": "VMAPRTVLL",
    "1C": "VMAPRTLIL",
    "3C": "VMAPRALLL",
    "4C": "VMAPQALLL",
    "G": "VMAPRTLFL",
}


def parse_lin_2023_hlae_sp_nkg2(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Lin et al. 2023 (PMID 37264229) HLA-I signal peptide CD94/NKG2A & NKG2C activation (#1128).

    Ingests Figure 2b (synthetic peptide-pulsed HLA-E*01:03 vs Jurkat-NKG2A/NKG2C) and
    Figure 2c (endogenous signal-peptide transfected HLA-E*01:01 & HLA-E*01:03 vs
    Jurkat-NKG2A/NKG2C %CD69+ activation) from ``41590_2023_1523_MOESM8_ESM.xlsx``.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("lin_2023_hlae_sp_nkg2", {})
    pmid = int(reg.get("pmid", 37264229))
    doi = str(reg.get("doi") or "10.1038/s41590-023-01523-z")
    study_label = str(
        reg.get("study_label")
        or "Lin 2023 — HLA-I signal peptide polymorphism & CD94/NKG2A vs NKG2C HLA-E activation"
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        # Sheet 'b': synthetic VL9 peptide pulsing on RMA-S/HLA-E*01:03 -> Jurkat-NKG2A vs Jurkat-NKG2C
        if "b" in wb.sheetnames:
            ws = wb["b"]
            b_blocks = (
                (1, 4, "nkg2a_cd94", "jurkat_nkg2a_pulsed_e0103", "KLRC1"),
                (5, 8, "nkg2c_cd94", "jurkat_nkg2c_pulsed_e0103", "KLRC2"),
            )
            for row_idx, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
                sp_label = str(r[0] or "").strip()
                is_dmso_ctrl = sp_label.lower() == "dmso"
                pep = "" if is_dmso_ctrl else _LIN_2023_SP_PEPTIDES.get(sp_label, "")
                if not pep and not is_dmso_ctrl:
                    continue
                for start_col, p_col, rec_fam, arm_id, rec_gene in b_blocks:
                    pval = r[p_col] if p_col < len(r) else None
                    pval_f = float(pval) if isinstance(pval, (int, float)) else np.nan
                    row_arm_id = "dmso_vehicle" if is_dmso_ctrl else arm_id
                    row_ctrl_arm = "" if is_dmso_ctrl else "dmso_vehicle"
                    for rep_idx, col_idx in enumerate(range(start_col, start_col + 3), start=1):
                        val = r[col_idx] if col_idx < len(r) else None
                        if not isinstance(val, (int, float)):
                            continue
                        rows.append(
                            {
                                "assay_record_id": _deterministic_assay_record_id(
                                    "lin_2023_hlae_sp_nkg2",
                                    ("fig2b", sp_label, arm_id, rep_idx),
                                ),
                                "dataset_id": "lin_2023_hlae_sp_nkg2",
                                "pmid": pmid,
                                "doi": doi,
                                "study_label": study_label,
                                "source_accession": "PMC10690437",
                                "source_file": path.name,
                                "source_locator": f"{path.name}!b:r{row_idx}:sp={sp_label}:rep={rep_idx}",
                                "processing_pathway": "innate_receptor_activation",
                                "active_machinery": f"B2M;HLA-E;{rec_gene};KLRD1",
                                "absent_machinery": "TAP1;TAP2",
                                "mhc_construct": "cell_surface_pulsed",
                                "extraction_method": "synthetic_pool",
                                "organism_name": "Homo sapiens",
                                "source_organism": "Homo sapiens",
                                "mhc_species": "Homo sapiens",
                                "mhc_groove_species": "Homo sapiens",
                                "mhc_stalk_species": "Homo sapiens",
                                "mhc_stalk_allele": "",
                                "b2m_species": "Homo sapiens",
                                "effector_species": "Homo sapiens",
                                "effector_receptor_family": rec_fam,
                                "effector_receptor_name": (
                                    "NKG2A_CD94" if rec_fam == "nkg2a_cd94" else "NKG2C_CD94"
                                ),
                                "cell_line_name": "Jurkat-NKG2x_vs_K562-HLA-E*01:03",
                                "source_tissue": "",
                                "mhc_class": "non-classical",
                                "mhc_allele_set": "HLA-E*01:03",
                                "contrast_group_id": (
                                    "lin_2023_fig2b_dmso_vehicle"
                                    if is_dmso_ctrl
                                    else f"lin_2023_fig2b_{sp_label}"
                                ),
                                "arm_id": row_arm_id,
                                "control_arm_id": row_ctrl_arm,
                                "perturbation_target": ""
                                if is_dmso_ctrl
                                else f"signal_peptide_{sp_label}",
                                "perturbation_mode": "none" if is_dmso_ctrl else "allotype_variant",
                                "peptide": pep,
                                "endpoint": "nkg2_cd94_activation",
                                "assay_method": "jurkat_cd94_nkg2x_cd69_flow_cytometry",
                                "quant_value": float(val),
                                "quant_raw": str(val),
                                "quant_unit": "percent_cd69_positive",
                                "qualifier": "=",
                                "value_status": "observed",
                                "adj_pvalue": pval_f,
                                "replicate_id": f"rep{rep_idx}",
                                "acquisition_mode": "non_ms",
                                "ms1_resolution_tier": "non_ms",
                                "prep_protocol": "synthetic_peptide_pulsing",
                                "ms_id_evidence": "unreported",
                                "eligibility_status": (
                                    "negative_control_vehicle" if is_dmso_ctrl else "admitted"
                                ),
                            }
                        )

        # Sheet 'c': endogenous HLA-I signal peptide constructs on HLA-E*01:01 vs HLA-E*01:03
        if "c" in wb.sheetnames:
            ws = wb["c"]
            c_blocks = (
                (1, 4, "nkg2a_cd94", "HLA-E*01:01", "jurkat_nkg2a_endog_e0101", "KLRC1"),
                (6, 9, "nkg2a_cd94", "HLA-E*01:03", "jurkat_nkg2a_endog_e0103", "KLRC1"),
                (11, 14, "nkg2c_cd94", "HLA-E*01:01", "jurkat_nkg2c_endog_e0101", "KLRC2"),
                (16, 19, "nkg2c_cd94", "HLA-E*01:03", "jurkat_nkg2c_endog_e0103", "KLRC2"),
            )
            for row_idx, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
                sp_label = str(r[0] or "").strip()
                is_vec_ctrl = sp_label.lower() in {"vector ctrl", "vector control"}
                pep = "" if is_vec_ctrl else _LIN_2023_SP_PEPTIDES.get(sp_label, "")
                if not pep and not is_vec_ctrl:
                    continue
                for start_col, p_col, rec_fam, allele, arm_id, rec_gene in c_blocks:
                    pval = r[p_col] if p_col < len(r) else None
                    pval_f = float(pval) if isinstance(pval, (int, float)) else np.nan
                    row_arm_id = "vector_ctrl" if is_vec_ctrl else arm_id
                    row_ctrl_arm = "" if is_vec_ctrl else "vector_ctrl"
                    for rep_idx, col_idx in enumerate(range(start_col, start_col + 3), start=1):
                        val = r[col_idx] if col_idx < len(r) else None
                        if not isinstance(val, (int, float)):
                            continue
                        rows.append(
                            {
                                "assay_record_id": _deterministic_assay_record_id(
                                    "lin_2023_hlae_sp_nkg2", ("fig2c", sp_label, arm_id, rep_idx)
                                ),
                                "dataset_id": "lin_2023_hlae_sp_nkg2",
                                "pmid": pmid,
                                "doi": doi,
                                "study_label": study_label,
                                "source_accession": "PMC10690437",
                                "source_file": path.name,
                                "source_locator": f"{path.name}!c:r{row_idx}:sp={sp_label}:rep={rep_idx}",
                                "processing_pathway": "innate_receptor_activation",
                                "active_machinery": f"B2M;HLA-E;{rec_gene};KLRD1;SPP",
                                "absent_machinery": "",
                                "mhc_construct": "mhc_transfectant",
                                "extraction_method": "whole_cell_lysate",
                                "organism_name": "Homo sapiens",
                                "source_organism": "Homo sapiens",
                                "mhc_species": "Homo sapiens",
                                "mhc_groove_species": "Homo sapiens",
                                "mhc_stalk_species": "Homo sapiens",
                                "mhc_stalk_allele": "",
                                "b2m_species": "Homo sapiens",
                                "effector_species": "Homo sapiens",
                                "effector_receptor_family": rec_fam,
                                "effector_receptor_name": (
                                    "NKG2A_CD94" if rec_fam == "nkg2a_cd94" else "NKG2C_CD94"
                                ),
                                "cell_line_name": f"Jurkat-NKG2x_vs_221-{allele}",
                                "source_tissue": "",
                                "mhc_class": "non-classical",
                                "mhc_allele_set": allele,
                                "contrast_group_id": (
                                    f"lin_2023_fig2c_vector_ctrl_{allele}"
                                    if is_vec_ctrl
                                    else f"lin_2023_fig2c_{sp_label}_{allele}"
                                ),
                                "arm_id": row_arm_id,
                                "control_arm_id": row_ctrl_arm,
                                "perturbation_target": ""
                                if is_vec_ctrl
                                else f"signal_peptide_{sp_label}",
                                "perturbation_mode": "none" if is_vec_ctrl else "allotype_variant",
                                "peptide": pep,
                                "endpoint": "nkg2_cd94_activation",
                                "assay_method": "jurkat_cd94_nkg2x_cd69_flow_cytometry",
                                "quant_value": float(val),
                                "quant_raw": str(val),
                                "quant_unit": "percent_cd69_positive",
                                "qualifier": "=",
                                "value_status": "observed",
                                "adj_pvalue": pval_f,
                                "replicate_id": f"rep{rep_idx}",
                                "acquisition_mode": "non_ms",
                                "ms1_resolution_tier": "non_ms",
                                "prep_protocol": "endogenous_signal_peptide_transfection",
                                "ms_id_evidence": "unreported",
                                "eligibility_status": (
                                    "negative_control_vehicle" if is_vec_ctrl else "admitted"
                                ),
                            }
                        )
    finally:
        wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_murakoshi_2025_kir2dl2_hlac12(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Chikata/Murakoshi et al. 2025 (PMID 41198628) KIR2DL2/KIR2DL3/KIR2DS2 HLA-C*12:02 data (#1128, #1264).

    Ingests Fig. 4a SPR equilibrium binding RU curves (``HLA-C*12:02`` presenting HIV
    PolIY10 ``ILKEPVHGVY`` vs PolIY11 ``ILKEPVHGVYY`` against 0.21-108 uM KIR2DL2,
    KIR2DL3, and KIR2DS2 analytes) and Table S3 primary human NK cell CD107a/IFN-gamma
    degranulation across 12 KIR-typed donor panels against RMA-S-HLA-C*12:02 pulsed with
    PolIY10 vs escape mutant PolIY10-9A (``ILKEPVHGAY``).

    Reconciles source workbook ``Fig4`` header typos against PMC12592487 Figure 4a and
    legend (#1264): workbook cells ``D3``/``D16`` read ``KIR3DL3`` where Figure 4a and
    legend identify ``KIR2DL3`` (``Kd = 39.9 +/- 18.2 uM``), and cells ``B3``/``B16``
    read ``(mM)`` where Figure 4a and legend specify ``0.21-108 uM`` (numeric values are
    already in uM). Preserves both spellings/units, separates analyte concentration from
    ``inhibitor_concentration_um``, uses receptor-independent Excel coordinates in
    ``source_locator`` and ``assay_record_id``, and retains legacy IDs in
    ``assay_record_id_aliases``.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("murakoshi_2025_kir2dl2_hlac12", {})
    pmid = int(reg.get("pmid", 41198628))
    doi = str(reg.get("doi") or "10.1038/s41467-025-64768-2")
    study_label = str(
        reg.get("study_label")
        or "Chikata 2025 — KIR2DL2/KIR2DL3/KIR2DS2 recognition of HLA-C*12:02 HIV-1 Pol peptides"
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    unit_re = re.compile(r"\(([^)]+)\)")
    kir_re = re.compile(r"\b(KIR[0-9A-Z]+)\b")
    try:
        # Fig4: SPR equilibrium binding RU curves for KIR2DL2, KIR2DL3, KIR2DS2 vs PolIY10 & PolIY11
        if "Fig4" in wb.sheetnames:
            ws = wb["Fig4"]
            cur_pep = ""
            cur_label = ""
            hdr_row_idx = 0
            conc_hdr_raw = ""
            conc_unit_raw = ""
            # Column index -> (col_letter, reconciled_default, legacy_id_name)
            col_specs = (
                (2, "C", "KIR2DL2", "KIR2DL2"),
                (3, "D", "KIR2DL3", "KIR3DL3"),
                (4, "E", "KIR2DS2", "KIR2DS2"),
            )
            col_hdr_raw: dict[int, str] = {}
            col_reported_kir: dict[int, str] = {}
            for row_idx, r in enumerate(ws.iter_rows(min_row=1, values_only=True), start=1):
                col0 = str(r[0] or "").strip() if len(r) > 0 else ""
                col1 = str(r[1] or "").strip() if len(r) > 1 else ""
                if "Fig.4" in col0 and "4a" not in col0:
                    break
                if "PolIY10" in col1:
                    cur_pep, cur_label = "ILKEPVHGVY", "PolIY10"
                    hdr_row_idx = 0
                    conc_hdr_raw = ""
                    conc_unit_raw = ""
                    col_hdr_raw = {}
                    col_reported_kir = {}
                    continue
                if "PolIY11" in col1:
                    cur_pep, cur_label = "ILKEPVHGVYY", "PolIY11"
                    hdr_row_idx = 0
                    conc_hdr_raw = ""
                    conc_unit_raw = ""
                    col_hdr_raw = {}
                    col_reported_kir = {}
                    continue
                if not cur_pep or len(r) < 5:
                    continue
                # Header row immediately above each panel's titration table (e.g. Fig4 rows 3 & 16)
                if not isinstance(r[1], (int, float)):
                    if col1 and any("KIR" in str(r[c] or "") for c in (2, 3, 4)):
                        hdr_row_idx = row_idx
                        conc_hdr_raw = col1
                        u_match = unit_re.search(col1)
                        conc_unit_raw = u_match.group(1).strip() if u_match else ""
                        for col_idx, _col_letter, rec_default, _legacy_name in col_specs:
                            raw_hdr = str(r[col_idx] or "").strip()
                            col_hdr_raw[col_idx] = raw_hdr
                            k_match = kir_re.search(raw_hdr)
                            col_reported_kir[col_idx] = k_match.group(1) if k_match else rec_default
                    continue
                conc_um = float(r[1])
                conc_raw = str(r[1]).strip()
                for col_idx, col_letter, rec_default, legacy_kir in col_specs:
                    ru = r[col_idx]
                    if not isinstance(ru, (int, float)):
                        continue
                    raw_hdr = col_hdr_raw.get(col_idx, "")
                    reported_kir = col_reported_kir.get(col_idx, rec_default)
                    # Reconcile Fig4!D3/D16 workbook typo 'KIR3DL3' -> 'KIR2DL3' per PMC12592487 Fig. 4a
                    reconciled_kir = (
                        "KIR2DL3"
                        if col_idx == 3 and reported_kir in {"KIR3DL3", "KIR2DL3"}
                        else reported_kir
                    )
                    notes: list[str] = []
                    if reported_kir != reconciled_kir:
                        hdr_ref = (
                            f"Fig4!{col_letter}{hdr_row_idx}"
                            if hdr_row_idx
                            else f"Fig4!{col_letter}"
                        )
                        notes.append(
                            f"Workbook {hdr_ref} labels column '{raw_hdr or reported_kir}' "
                            f"({reported_kir}), whereas PMC12592487 Fig. 4a and legend identify "
                            f"{reconciled_kir} (Kd = 39.9 +/- 18.2 uM vs HLA-C*12:02-PolIY10); "
                            f"reconciled to {reconciled_kir} with verbatim workbook spelling "
                            "preserved in effector_receptor_reported_raw."
                        )
                    if conc_unit_raw and conc_unit_raw.lower() not in {"um", "μm", "µm"}:
                        b_ref = f"Fig4!B{hdr_row_idx}" if hdr_row_idx else "Fig4!B"
                        notes.append(
                            f"Workbook {b_ref} labels x-axis '{conc_hdr_raw}' ({conc_unit_raw}), "
                            "whereas PMC12592487 Fig. 4a and legend specify 0.21-108 uM "
                            "(Kd = 21.1 +/- 5.49 uM for KIR2DL2, 39.9 +/- 18.2 uM for KIR2DL3); "
                            "numeric values verified in uM and stored unscaled in "
                            "analyte_concentration_um (not inhibitor_concentration_um)."
                        )
                    legacy_rid = _deterministic_assay_record_id(
                        "murakoshi_2025_kir2dl2_hlac12",
                        ("fig4a_spr", cur_label, legacy_kir, conc_um),
                    )
                    coord_rid = _deterministic_assay_record_id(
                        "murakoshi_2025_kir2dl2_hlac12",
                        ("fig4a_spr", cur_label, f"col{col_letter}", conc_um),
                    )
                    hdr_coord = (
                        f";hdr={col_letter}{hdr_row_idx},B{hdr_row_idx}" if hdr_row_idx else ""
                    )
                    rows.append(
                        {
                            "assay_record_id": coord_rid,
                            "assay_record_id_aliases": legacy_rid,
                            "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                            "pmid": pmid,
                            "doi": doi,
                            "study_label": study_label,
                            "source_accession": "PMC12592487",
                            "source_file": path.name,
                            "source_locator": (
                                f"{path.name}!Fig4:{col_letter}{row_idx};conc=B{row_idx}{hdr_coord}"
                            ),
                            "processing_pathway": "innate_receptor_binding",
                            "active_machinery": f"B2M;HLA-C;{reconciled_kir}",
                            "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                            "mhc_construct": "soluble_recombinant",
                            "extraction_method": "purified_in_vitro",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Human immunodeficiency virus 1",
                            "mhc_species": "Homo sapiens",
                            "mhc_groove_species": "Homo sapiens",
                            "mhc_stalk_species": "Homo sapiens",
                            "mhc_stalk_allele": "",
                            "b2m_species": "Homo sapiens",
                            "effector_species": "Homo sapiens",
                            "effector_receptor_family": "kir",
                            "effector_receptor_name": reconciled_kir,
                            "effector_receptor_reported_raw": reported_kir,
                            "cell_line_name": "",
                            "source_tissue": "",
                            "mhc_class": "I",
                            "mhc_allele_set": "HLA-C*12:02",
                            "contrast_group_id": f"murakoshi_2025_spr_{reconciled_kir}",
                            "arm_id": (
                                f"spr_{reconciled_kir.lower()}_{cur_label.lower()}_{conc_um:g}um"
                            ),
                            "control_arm_id": "",
                            "perturbation_target": reconciled_kir,
                            "perturbation_mode": "none",
                            "inhibitor_concentration_um": math.nan,
                            "analyte_concentration_um": conc_um,
                            "analyte_concentration_raw": conc_raw,
                            "analyte_concentration_unit_raw": conc_unit_raw,
                            "peptide": cur_pep,
                            "endpoint": "kir_binding",
                            "assay_method": "surface_plasmon_resonance",
                            "quant_value": float(ru),
                            "quant_raw": str(ru),
                            "quant_unit": "response_units_ru",
                            "qualifier": "=",
                            "value_status": "observed",
                            "acquisition_mode": "non_ms",
                            "ms1_resolution_tier": "non_ms",
                            "prep_protocol": "recombinant_refolded_pmhc_spr",
                            "ms_id_evidence": "unreported",
                            "eligibility_status": "admitted",
                            "source_conflict_note": " ".join(notes),
                        }
                    )

        # Table S3: Donor NK cell CD107a/IFNg on RMA-S-HLA-C*12:02 pulsed with no peptide / PolIY10 / PolIY10-9A (#1227)
        if "Table S3" in wb.sheetnames:
            ws = wb["Table S3"]
            pep_blocks = (
                (3, "", "no_peptide", "none"),
                (6, "ILKEPVHGVY", "PolIY10", "none"),
                (9, "ILKEPVHGAY", "PolIY10_9A", "allotype_variant"),
            )
            for row_idx, r in enumerate(ws.iter_rows(min_row=4, values_only=True), start=4):
                if len(r) < 12 or not r[1] or not r[2]:
                    continue
                donor_id = str(r[1]).strip()
                kir_pheno = str(r[2]).strip()
                for start_col, pep, pep_label, pert_mode in pep_blocks:
                    is_no_pep = pep_label == "no_peptide"
                    for rep_idx, col_idx in enumerate(range(start_col, start_col + 3), start=1):
                        val = r[col_idx]
                        if not isinstance(val, (int, float)):
                            continue
                        rows.append(
                            {
                                "assay_record_id": _deterministic_assay_record_id(
                                    "murakoshi_2025_kir2dl2_hlac12",
                                    ("table_s3", donor_id, kir_pheno, pep_label, rep_idx),
                                ),
                                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                                "pmid": pmid,
                                "doi": doi,
                                "study_label": study_label,
                                "source_accession": "PMC12592487",
                                "source_file": path.name,
                                "source_locator": (
                                    f"{path.name}!Table S3:r{row_idx}:{donor_id}:{kir_pheno}:{pep_label}"
                                ),
                                "processing_pathway": "innate_receptor_activation",
                                "active_machinery": "B2M;HLA-C;KIR2DL2;KIR2DL3;KIR2DS2",
                                "absent_machinery": "TAP1;TAP2",
                                "mhc_construct": "cell_surface_pulsed",
                                "extraction_method": "synthetic_pool",
                                "organism_name": "Mus musculus",
                                "source_organism": ""
                                if is_no_pep
                                else "Human immunodeficiency virus 1",
                                "mhc_species": "Homo sapiens",
                                "mhc_groove_species": "Homo sapiens",
                                "mhc_stalk_species": "Homo sapiens",
                                "mhc_stalk_allele": "",
                                "b2m_species": "Homo sapiens",
                                "effector_species": "Homo sapiens",
                                "effector_receptor_family": "kir",
                                "effector_receptor_name": (
                                    "KIR2DL3" if kir_pheno == "2DL2-2DS2-2DL3+" else ""
                                ),
                                "effector_receptor_reported_raw": kir_pheno,
                                "cell_line_name": "RMA-S-HLA-C*12:02",
                                "source_tissue": "PBMC",
                                "mhc_class": "I",
                                "mhc_allele_set": "HLA-C*12:02",
                                "contrast_group_id": f"murakoshi_2025_nk_{donor_id}_{kir_pheno}",
                                "arm_id": f"{donor_id}_{kir_pheno}_{pep_label}",
                                "control_arm_id": (
                                    "" if is_no_pep else f"{donor_id}_{kir_pheno}_no_peptide"
                                ),
                                "perturbation_target": "" if is_no_pep else kir_pheno,
                                "perturbation_mode": pert_mode,
                                "peptide": pep,
                                "endpoint": "nk_degranulation_ifng",
                                "assay_method": "primary_nk_cd107a_ifng_flow_cytometry",
                                "quant_value": float(val),
                                "quant_raw": str(val),
                                "quant_unit": "percent_cd107a_or_ifng_positive",
                                "qualifier": "=",
                                "value_status": "observed",
                                "replicate_id": f"rep{rep_idx}",
                                "acquisition_mode": "non_ms",
                                "ms1_resolution_tier": "non_ms",
                                "prep_protocol": "rma_s_peptide_pulsing",
                                "ms_id_evidence": "unreported",
                                "eligibility_status": (
                                    "negative_control_no_peptide" if is_no_pep else "admitted"
                                ),
                            }
                        )
    finally:
        wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_sim_2021_kir2dl2_3_hlac(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Sim et al. 2021 (PMID 33846289) KIR2DL2 & KIR2DL3 HLA-C binding mutagenesis (#1128).

    Ingests Fig. 3B (``HLA-C*07:02``-``RYRPGTVAL`` RL9) and Fig. 3C
    (``HLA-C*03:04``-``GAVDPLLAL`` GL9) normalized KIR2DL2 vs KIR2DL3 binding across
    WT and alanine-substituted KIR mutants from ``41467_2021_22359_MOESM4_ESM.xlsx``.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("sim_2021_kir2dl2_3_hlac", {})
    pmid = int(reg.get("pmid", 33846289))
    doi = str(reg.get("doi") or "10.1038/s41467-021-22359-x")
    study_label = str(
        reg.get("study_label")
        or "Moradi 2021 — KIR2DL2 vs KIR2DL3 peptide-HLA-C*07:02 / HLA-C*03:04 docking & binding"
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    sheet_specs = (
        ("Fig3B", "HLA-C*07:02", "RYRPGTVAL", "RL9", (1, 5), (6, 9)),
        ("Fig3C", "HLA-C*03:04", "GAVDPLLAL", "GL9", (1, 5), (6, 9)),
    )
    try:
        for sheet, allele, pep, pep_lbl, l2_range, l3_range in sheet_specs:
            if sheet not in wb.sheetnames:
                continue
            ws = wb[sheet]
            for row_idx, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
                mut = str(r[0] or "").strip()
                if not mut:
                    continue
                for kir_name, (c0, c1) in (("KIR2DL2", l2_range), ("KIR2DL3", l3_range)):
                    for rep_idx, col_idx in enumerate(range(c0, c1 + 1), start=1):
                        if col_idx >= len(r):
                            continue
                        val = r[col_idx]
                        if not isinstance(val, (int, float)):
                            continue
                        rows.append(
                            {
                                "assay_record_id": _deterministic_assay_record_id(
                                    "sim_2021_kir2dl2_3_hlac",
                                    (sheet, kir_name, mut, rep_idx),
                                ),
                                "dataset_id": "sim_2021_kir2dl2_3_hlac",
                                "pmid": pmid,
                                "doi": doi,
                                "study_label": study_label,
                                "source_accession": "PMC8041999",
                                "source_file": path.name,
                                "source_locator": f"{path.name}!{sheet}:r{row_idx}:{kir_name}:{mut}",
                                "processing_pathway": "innate_receptor_binding",
                                "active_machinery": f"B2M;HLA-C;{kir_name}",
                                "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                                "mhc_construct": "soluble_recombinant",
                                "extraction_method": "purified_in_vitro",
                                "organism_name": "Homo sapiens",
                                "source_organism": "Homo sapiens",
                                "mhc_species": "Homo sapiens",
                                "mhc_groove_species": "Homo sapiens",
                                "mhc_stalk_species": "Homo sapiens",
                                "mhc_stalk_allele": "",
                                "b2m_species": "Homo sapiens",
                                "effector_species": "Homo sapiens",
                                "effector_receptor_family": "kir",
                                "effector_receptor_name": kir_name,
                                "effector_receptor_reported_raw": kir_name,
                                "cell_line_name": "HEK293T",
                                "source_tissue": "",
                                "mhc_class": "I",
                                "mhc_allele_set": allele,
                                "contrast_group_id": f"sim_2021_{allele}_{pep_lbl}_{kir_name}",
                                "arm_id": f"{kir_name.lower()}_{mut.lower()}_{pep_lbl.lower()}",
                                "control_arm_id": (
                                    ""
                                    if mut == "WT"
                                    else f"{kir_name.lower()}_wt_{pep_lbl.lower()}"
                                ),
                                "perturbation_target": f"{kir_name}_{mut}",
                                "perturbation_mode": "none" if mut == "WT" else "allotype_variant",
                                "peptide": pep,
                                "endpoint": "kir_binding",
                                "assay_method": "pmhc_tetramer_kir_transfectant_binding",
                                "quant_value": float(val),
                                "quant_raw": str(val),
                                "quant_unit": "normalized_binding_vs_wt",
                                "qualifier": "=",
                                "value_status": "observed",
                                "replicate_id": f"rep{rep_idx}",
                                "acquisition_mode": "non_ms",
                                "ms1_resolution_tier": "non_ms",
                                "prep_protocol": "recombinant_pmhc_tetramer_staining",
                                "ms_id_evidence": "unreported",
                                "eligibility_status": "admitted",
                            }
                        )
    finally:
        wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_STAR_RATING_SCORE: dict[str, float] = {"-": 0.0, "*": 1.0, "**": 2.0, "***": 3.0}


def parse_morales_2025_hlag_hcmv(zip_path: str | Path) -> pd.DataFrame:
    """Parse Morales et al. 2025 (PMID 40347012) HLA-G HCMV eluted peptides & RMA-S binding (#1128).

    Ingests Table S3 (``TAN-105-e70089-s002.xlsx``: naturally eluted HCMV peptides from
    infected human MSR3-HLA-G1m cells) and Table S6 (``TAN-105-e70089-s007.xlsx``:
    paired RMA-S/HLA-G1m and RMA-S/HLA-E peptide stabilization ratings) from the
    EuropePMC supplementary archive (``PMC12065092``).
    """
    import openpyxl

    path = Path(zip_path)
    reg = load_processing_assays_registry().get("morales_2025_hlag_hcmv", {})
    pmid = int(reg.get("pmid", 40347012))
    doi = str(reg.get("doi") or "10.1111/tan.70089")
    study_label = str(
        reg.get("study_label")
        or "Altadill 2025 — HLA-G*01:01 HCMV immunopeptidome & RMA-S/HLA-G vs HLA-E stabilization"
    )

    rows: list[dict[str, Any]] = []
    name_to_seq: dict[str, str] = {}
    s002_bytes: bytes | None = None
    s007_bytes: bytes | None = None
    s002_source_file = path.name
    s007_source_file = path.name
    if path.is_dir():
        f2 = path / "TAN-105-e70089-s002.xlsx"
        f7 = path / "TAN-105-e70089-s007.xlsx"
        if f2.is_file():
            s002_bytes = f2.read_bytes()
            s002_source_file = f2.name
        if f7.is_file():
            s007_bytes = f7.read_bytes()
            s007_source_file = f7.name
    else:
        with zipfile.ZipFile(path) as zf:
            if "TAN-105-e70089-s002.xlsx" in zf.namelist():
                s002_bytes = zf.read("TAN-105-e70089-s002.xlsx")
            if "TAN-105-e70089-s007.xlsx" in zf.namelist():
                s007_bytes = zf.read("TAN-105-e70089-s007.xlsx")

    if s002_bytes is not None:
        wb = openpyxl.load_workbook(io.BytesIO(s002_bytes), read_only=True, data_only=True)
        try:
            ws = wb.active
            if ws is not None:
                for row_idx, r in enumerate(ws.iter_rows(min_row=4, values_only=True), start=4):
                    if len(r) < 7 or not r[1]:
                        continue
                    pep_name = str(r[0] or "").strip()
                    pep = str(r[1]).strip().upper()
                    if not _CANONICAL_AA_RE.fullmatch(pep):
                        continue
                    if pep_name:
                        name_to_seq[pep_name] = pep
                    pos_raw = str(r[5] or "").strip()
                    start_p, end_p = pd.NA, pd.NA
                    if "-" in pos_raw:
                        parts = pos_raw.split("-", 1)
                        if parts[0].strip().isdigit() and parts[1].strip().isdigit():
                            start_p, end_p = int(parts[0].strip()), int(parts[1].strip())
                    uniprot = str(r[6] or "").strip()
                    rows.append(
                        {
                            "assay_record_id": _deterministic_assay_record_id(
                                "morales_2025_hlag_hcmv", ("table_s3_ms", pep_name, pep)
                            ),
                            "dataset_id": "morales_2025_hlag_hcmv",
                            "pmid": pmid,
                            "doi": doi,
                            "study_label": study_label,
                            "source_accession": "PMC12065092",
                            "source_file": s002_source_file,
                            "source_locator": f"TAN-105-e70089-s002.xlsx:r{row_idx}:{pep_name}",
                            "processing_pathway": "endogenous_whole_cell",
                            "active_machinery": "B2M;ERAP1;HLA-G;TAP1;TAP2;TAPBP;proteasome",
                            "absent_machinery": "",
                            "mhc_construct": "mhc_transfectant",
                            "extraction_method": "whole_cell_ip",
                            "organism_name": "Homo sapiens",
                            "source_organism": "Human cytomegalovirus",
                            "mhc_species": "Homo sapiens",
                            "mhc_groove_species": "Homo sapiens",
                            "mhc_stalk_species": "Homo sapiens",
                            "mhc_stalk_allele": "",
                            "b2m_species": "Homo sapiens",
                            "effector_species": "",
                            "effector_receptor_family": "",
                            "cell_line_name": "MSR3-HLA-G1m",
                            "source_tissue": "",
                            "mhc_class": "non-classical",
                            "mhc_allele_set": "HLA-G*01:01",
                            "contrast_group_id": "morales_2025_hlag_hcmv_elution",
                            "arm_id": "msr3_hla_g1m_hcmv_ab8_infected",
                            "control_arm_id": "",
                            "perturbation_target": "",
                            "perturbation_mode": "none",
                            "peptide": pep,
                            "substrate_uniprot": uniprot,
                            "substrate_id": str(r[4] or "").strip(),
                            "start_pos": start_p,
                            "end_pos": end_p,
                            "endpoint": "mhc_capture_detection",
                            "assay_method": "hla_g_immunopeptidomics_lc_msms",
                            "quant_value": 1.0,
                            "quant_raw": "detected",
                            "quant_unit": "binary_detection",
                            "qualifier": "=",
                            "value_status": "observed",
                            "acquisition_mode": "DDA",
                            "ms1_resolution_tier": "high_res",
                            "prep_protocol": "hla_g_ip_elution",
                            "ip_antibody": "MEM-G/9",
                            "ms_id_evidence": "msms",
                            "eligibility_status": "admitted",
                        }
                    )
        finally:
            wb.close()

    if s007_bytes is not None:
        wb = openpyxl.load_workbook(io.BytesIO(s007_bytes), read_only=True, data_only=True)
        try:
            ws = wb.active
            if ws is not None:
                for row_idx, r in enumerate(ws.iter_rows(min_row=5, values_only=True), start=5):
                    if len(r) < 4 or not r[0]:
                        continue
                    pep_name = str(r[0]).strip()
                    pep = name_to_seq.get(pep_name, "")
                    if not pep:
                        continue
                    for col_idx, allele, arm_id in (
                        (2, "HLA-G*01:01", "rma_s_hla_g1m_stabilization"),
                        (3, "HLA-E*01:03", "rma_s_hla_e_stabilization"),
                    ):
                        raw_rating = str(r[col_idx] or "").strip()
                        if raw_rating not in _STAR_RATING_SCORE:
                            continue
                        score = _STAR_RATING_SCORE[raw_rating]
                        rows.append(
                            {
                                "assay_record_id": _deterministic_assay_record_id(
                                    "morales_2025_hlag_hcmv",
                                    ("table_s6_stab", pep_name, allele),
                                ),
                                "dataset_id": "morales_2025_hlag_hcmv",
                                "pmid": pmid,
                                "doi": doi,
                                "study_label": study_label,
                                "source_accession": "PMC12065092",
                                "source_file": s007_source_file,
                                "source_locator": (
                                    f"TAN-105-e70089-s007.xlsx:r{row_idx}:{pep_name}:{allele}"
                                ),
                                "processing_pathway": "purified_mhc_binding",
                                "active_machinery": f"B2M;{allele.split('*')[0]}",
                                "absent_machinery": "TAP1;TAP2",
                                "mhc_construct": "cell_surface_pulsed",
                                "extraction_method": "synthetic_pool",
                                "organism_name": "Mus musculus",
                                "source_organism": "Human cytomegalovirus",
                                "mhc_species": "Homo sapiens",
                                "mhc_groove_species": "Homo sapiens",
                                "mhc_stalk_species": "Homo sapiens",
                                "mhc_stalk_allele": "",
                                "b2m_species": "Homo sapiens",
                                "effector_species": "",
                                "effector_receptor_family": "",
                                "cell_line_name": (
                                    "RMA-S/HLA-G1m" if "HLA-G" in allele else "RMA-S/HLA-E"
                                ),
                                "source_tissue": "",
                                "mhc_class": "non-classical",
                                "mhc_allele_set": allele,
                                "contrast_group_id": f"morales_2025_stab_{pep_name}",
                                "arm_id": arm_id,
                                "control_arm_id": "",
                                "perturbation_target": "",
                                "perturbation_mode": "none",
                                "peptide": pep,
                                "endpoint": "mhc_surface_stabilization",
                                "assay_method": "rma_s_surface_stabilization_flow_cytometry",
                                "quant_value": score,
                                "quant_raw": raw_rating,
                                "quant_unit": "ordinal_stabilization_tier_0_to_3",
                                "qualifier": "=",
                                "value_status": "observed",
                                "acquisition_mode": "non_ms",
                                "ms1_resolution_tier": "non_ms",
                                "prep_protocol": "rma_s_peptide_pulsing",
                                "ms_id_evidence": "unreported",
                                "eligibility_status": "admitted",
                            }
                        )
        finally:
            wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


# ── #1128 Wave C: Expanded non-mammalian vertebrate MHC parsers ──────────────

_HALABI_2021_FILES: tuple[tuple[str, str, str, str], ...] = (
    # (filename, arm_id, infection_state, source_organism)
    (
        "pbio.3001057.s015.xlsx",
        "m11_b2_2018_rb1b",
        "RB-1B_MDV_2018",
        "Gallus gallus;Gallid alphaherpesvirus 2",
    ),
    ("pbio.3001057.s016.xlsx", "m11_b2_2019_uninfected", "uninfected_2019", "Gallus gallus"),
    (
        "pbio.3001057.s017.xlsx",
        "m11_b2_2019_rb1b",
        "RB-1B_MDV_2019",
        "Gallus gallus;Gallid alphaherpesvirus 2",
    ),
    (
        "pbio.3001057.s018.xlsx",
        "m11_b2_2019_cvi988",
        "CVI988_vaccine_2019",
        "Gallus gallus;Gallid alphaherpesvirus 2",
    ),
    (
        "pbio.3001057.s019.xlsx",
        "m11_b2_2020_rb1b",
        "RB-1B_MDV_2020",
        "Gallus gallus;Gallid alphaherpesvirus 2",
    ),
    (
        "pbio.3001057.s020.xlsx",
        "m11_b2_2020_cvi988",
        "CVI988_vaccine_2020",
        "Gallus gallus;Gallid alphaherpesvirus 2",
    ),
)

_PARENS_MOD_RE = re.compile(r"\([^)]*\)")


def parse_halabi_2021_chicken_blb2(source_dir: str | Path) -> pd.DataFrame:
    """Parse Halabi & Kaufman 2021 (PMID 33901176) chicken MHC-II BLB2/BLB1 elutions (#1128).

    Ingests S1-S6 Data workbooks (``pbio.3001057.s015.xlsx`` through ``s020.xlsx``) from
    M11 (B2/B2) chicken bursal B cells (2G11 mAb IP, ``Gaga-BLB1*02:01;Gaga-BLB2*02:01``)
    across uninfected, virulent RB-1B MDV, and CVI988 vaccine arms. Lowercase ``m``
    denoting oxidized methionine is normalized to uppercase ``M`` with
    ``peptide_modifications_raw='Met_ox'``.
    """
    import openpyxl

    src = Path(source_dir)
    reg = load_processing_assays_registry().get("halabi_2021_chicken_blb2", {})
    controls = {
        asset["filename"]: asset["control_arm_id"]
        for asset in reg.get("source_assets", ())
        if asset.get("control_arm_id")
    }
    pmid = int(reg.get("pmid", 33901176))
    doi = str(reg.get("doi") or "10.1371/journal.pbio.3001057")
    study_label = str(
        reg.get("study_label")
        or "Halabi & Kaufman 2021 — Chicken MHC class II (Gaga-BLB2*02:01 / BLB1*02:01) immunopeptidome"
    )

    rows: list[dict[str, Any]] = []
    for filename, arm_id, infection_state, src_org in _HALABI_2021_FILES:
        fpath = src / filename
        if not fpath.is_file():
            continue
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        try:
            ws = wb.active
            if ws is None:
                continue
            header_idx: int | None = None
            col_map: dict[str, int] = {}
            for row_idx, r in enumerate(ws.iter_rows(min_row=1, values_only=True), start=1):
                if header_idx is None:
                    norm_cells = [str(c or "").strip().lower() for c in r]
                    if "sequence" in norm_cells:
                        header_idx = row_idx
                        for idx, name in enumerate(norm_cells):
                            if name:
                                col_map[name] = idx
                    continue
                seq_i = col_map.get("sequence", 1)
                if seq_i >= len(r) or not r[seq_i]:
                    continue
                raw_seq = str(r[seq_i]).strip()
                has_met_ox = "m" in raw_seq
                pep = raw_seq.upper()
                if not _CANONICAL_AA_RE.fullmatch(pep):
                    continue
                gene_i = col_map.get("gene")
                acc_i = col_map.get("protein group accessions")
                motif_i = col_map.get("blb motif")
                gene_val = (
                    str(r[gene_i] or "").strip() if gene_i is not None and gene_i < len(r) else ""
                )
                acc_val = (
                    str(r[acc_i] or "").strip() if acc_i is not None and acc_i < len(r) else ""
                )
                motif_val = (
                    str(r[motif_i] or "").strip()
                    if motif_i is not None and motif_i < len(r)
                    else ""
                )
                uniprot_primary = acc_val.split(";")[0].strip() if acc_val else ""
                rows.append(
                    {
                        "assay_record_id": _deterministic_assay_record_id(
                            "halabi_2021_chicken_blb2", (arm_id, row_idx, raw_seq)
                        ),
                        "dataset_id": "halabi_2021_chicken_blb2",
                        "pmid": pmid,
                        "doi": doi,
                        "study_label": study_label,
                        "source_accession": "PXD023954",
                        "source_file": filename,
                        "source_locator": (
                            f"{filename}:r{row_idx}:arm={arm_id}"
                            + (f":motif={motif_val}" if motif_val and motif_val != "-" else "")
                        ),
                        "processing_pathway": "endogenous_whole_cell",
                        "active_machinery": "BLB1;BLB2;DMA;DMB",
                        "absent_machinery": "",
                        "mhc_construct": "native_endogenous",
                        "extraction_method": "whole_cell_ip",
                        "organism_name": "Gallus gallus",
                        "source_organism": src_org,
                        "mhc_species": "Gallus gallus",
                        "mhc_groove_species": "Gallus gallus",
                        "mhc_stalk_species": "Gallus gallus",
                        "mhc_stalk_allele": "",
                        "b2m_species": "",
                        "effector_species": "",
                        "effector_receptor_family": "",
                        "cell_line_name": "M11_B2_bursal_B_cells",
                        "source_tissue": "bursa of Fabricius",
                        "mhc_class": "II",
                        "mhc_allele_set": "Gaga-BLB1*02:01;Gaga-BLB2*02:01",
                        "contrast_group_id": "halabi_2021_m11_b2_bursal_b",
                        "arm_id": arm_id,
                        "control_arm_id": controls.get(filename, ""),
                        "perturbation_target": infection_state,
                        "perturbation_mode": "none" if "uninfected" in arm_id else "other",
                        "peptide": pep,
                        "peptide_modifications_raw": "Met_ox" if has_met_ox else "",
                        "substrate_uniprot": uniprot_primary,
                        "substrate_id": gene_val,
                        "endpoint": "mhc_capture_detection",
                        "assay_method": "mhc_ii_2g11_ip_lc_msms",
                        "quant_value": 1.0,
                        "quant_raw": "detected",
                        "quant_unit": "binary_detection",
                        "qualifier": "=",
                        "value_status": "observed",
                        "instrument": "Orbitrap Fusion Lumos",
                        "acquisition_mode": "DDA",
                        "ms1_resolution_tier": "high_res",
                        "prep_protocol": "2g11_anti_chicken_mhc_ii_ip",
                        "ip_antibody": "2G11",
                        "search_engine": "Proteome Discoverer",
                        "ms_id_evidence": "msms",
                        "eligibility_status": "admitted",
                    }
                )
        finally:
            wb.close()

    # Partial imports can omit the baseline workbook or yield no usable rows from it.
    measured_arms = {row["arm_id"] for row in rows}
    for row in rows:
        if row["control_arm_id"] not in measured_arms:
            row["control_arm_id"] = ""
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_harrison_2026_chicken_bf2_2101(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Harrison, Chappell, Kaufman & Ternette 2026 (PMID 42970346) chicken BF2*21:01 elutions (#1128).

    Ingests Figure 17-source data 1 (``elife-111098-fig17-data1-v1.xlsx``): immunopeptidomics
    of promiscuous chicken MHC Class I ``Gaga-BF2*21:01`` from AVOL-1 (B21) cells with
    PEAKS ``-10lgP`` scores and UniProt protein accessions.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("harrison_2026_chicken_bf2_2101", {})
    pmid = int(reg.get("pmid", 42970346))
    doi = str(reg.get("doi") or "10.7554/eLife.111098")
    study_label = str(
        reg.get("study_label")
        or "Harrison & Kaufman 2026 — Promiscuous chicken MHC class I (Gaga-BF2*21:01) immunopeptidome"
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        ws = wb["Immunopeptidomics"] if "Immunopeptidomics" in wb.sheetnames else wb.active
        if ws is not None:
            for row_idx, r in enumerate(ws.iter_rows(min_row=4, values_only=True), start=4):
                if not r or not r[0]:
                    continue
                raw_pep = str(r[0]).strip()
                mods = ";".join(_PARENS_MOD_RE.findall(raw_pep))
                pep = _PARENS_MOD_RE.sub("", raw_pep).strip().upper()
                if not pep or not _CANONICAL_AA_RE.fullmatch(pep):
                    continue
                score = r[1] if len(r) > 1 else None
                score_f = float(score) if isinstance(score, (int, float)) else np.nan
                inst = str(r[7] or "").strip() if len(r) > 7 else ""
                acc = str(r[9] or "").strip() if len(r) > 9 else ""
                uniprot_primary = acc.split(":")[0].split("|")[0].strip() if acc else ""
                rows.append(
                    {
                        "assay_record_id": _deterministic_assay_record_id(
                            "harrison_2026_chicken_bf2_2101", (row_idx, raw_pep)
                        ),
                        "dataset_id": "harrison_2026_chicken_bf2_2101",
                        "pmid": pmid,
                        "doi": doi,
                        "study_label": study_label,
                        "source_accession": "PMC13727077",
                        "source_file": path.name,
                        "source_locator": f"{path.name}!Immunopeptidomics:r{row_idx}",
                        "processing_pathway": "endogenous_whole_cell",
                        "active_machinery": "B2M;BF2;TAP1;TAP2;TAPBP;proteasome",
                        "absent_machinery": "",
                        "mhc_construct": "native_endogenous",
                        "extraction_method": "whole_cell_ip",
                        "organism_name": "Gallus gallus",
                        "source_organism": "Gallus gallus",
                        "mhc_species": "Gallus gallus",
                        "mhc_groove_species": "Gallus gallus",
                        "mhc_stalk_species": "Gallus gallus",
                        "mhc_stalk_allele": "",
                        "b2m_species": "Gallus gallus",
                        "effector_species": "",
                        "effector_receptor_family": "",
                        "cell_line_name": "AVOL-1",
                        "source_tissue": "",
                        "mhc_class": "I",
                        "mhc_allele_set": "Gaga-BF2*021:01",
                        "contrast_group_id": "harrison_2026_avol1_bf2_2101",
                        "arm_id": "avol1_b21_class1_elution",
                        "control_arm_id": "",
                        "perturbation_target": "",
                        "perturbation_mode": "none",
                        "peptide": pep,
                        "peptide_modifications_raw": mods,
                        "substrate_uniprot": uniprot_primary,
                        "endpoint": "mhc_capture_detection",
                        "assay_method": "chicken_mhc_i_f21_2_ip_lc_msms",
                        "quant_value": score_f if not math.isnan(score_f) else 1.0,
                        "quant_raw": str(score) if score is not None else "detected",
                        "quant_unit": "peaks_minus10lgp",
                        "qualifier": "=",
                        "value_status": "observed",
                        "instrument": "TripleTOF 5600 / Q Exactive" if inst else "LC-MS/MS",
                        "acquisition_mode": "DDA",
                        "ms1_resolution_tier": "high_res",
                        "prep_protocol": "f21_2_anti_chicken_mhc_i_ip",
                        "ip_antibody": "F21-2",
                        "search_engine": "PEAKS",
                        "ms_id_evidence": "msms",
                        "eligibility_status": "admitted",
                    }
                )
    finally:
        wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def parse_cagi_2026_cyhv2_mhcii(zip_path: str | Path) -> pd.DataFrame:
    """Parse 2026 J Virol (PMID 41459947 / PXD066128) Carassius gibelio MHC-II CyHV-2 peptides (#1128).

    Ingests Table S1 (``jvi.01870-25-s0004.xlsx``) from the EuropePMC supplementary archive
    (``PMC12911862``): naturally presented Cyprinid herpesvirus 2 (CyHV-2) peptides bound
    to teleost gibel carp (*Carassius gibelio*) MHC Class II (``Cagi-DDA;Cagi-DFA``).
    """
    import openpyxl

    path = Path(zip_path)
    reg = load_processing_assays_registry().get("cagi_2026_cyhv2_mhcii", {})
    pmid = int(reg.get("pmid", 41459947))
    doi = str(reg.get("doi") or "10.1128/jvi.01870-25")
    study_label = str(
        reg.get("study_label")
        or "J Virol 2026 — Teleost Carassius gibelio MHC class II (Cagi-DDA/DFA) CyHV-2 immunopeptidome"
    )

    rows: list[dict[str, Any]] = []
    xlsx_bytes: bytes | None = None
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            if "jvi.01870-25-s0004.xlsx" in zf.namelist():
                xlsx_bytes = zf.read("jvi.01870-25-s0004.xlsx")
    else:
        xlsx_bytes = path.read_bytes()

    if xlsx_bytes is not None:
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
        try:
            ws = wb.active
            if ws is not None:
                for row_idx, r in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
                    if not r or not r[0]:
                        continue
                    pep = str(r[0]).strip().upper()
                    if not _CANONICAL_AA_RE.fullmatch(pep):
                        continue
                    score = r[1] if len(r) > 1 else None
                    score_f = float(score) if isinstance(score, (int, float)) else np.nan
                    prot = str(r[2] or "").strip() if len(r) > 2 else ""
                    rows.append(
                        {
                            "assay_record_id": _deterministic_assay_record_id(
                                "cagi_2026_cyhv2_mhcii", (row_idx, pep, prot)
                            ),
                            "dataset_id": "cagi_2026_cyhv2_mhcii",
                            "pmid": pmid,
                            "doi": doi,
                            "study_label": study_label,
                            "source_accession": "PXD066128",
                            "source_file": path.name,
                            "source_locator": f"jvi.01870-25-s0004.xlsx:r{row_idx}:{prot}",
                            "processing_pathway": "endogenous_whole_cell",
                            "active_machinery": "Cagi-DDA;Cagi-DFA",
                            "absent_machinery": "",
                            "mhc_construct": "native_endogenous",
                            "extraction_method": "whole_cell_ip",
                            "organism_name": "Carassius gibelio",
                            "source_organism": "Cyprinid herpesvirus 2",
                            "mhc_species": "Carassius gibelio",
                            "mhc_groove_species": "Carassius gibelio",
                            "mhc_stalk_species": "Carassius gibelio",
                            "mhc_stalk_allele": "",
                            "b2m_species": "",
                            "effector_species": "",
                            "effector_receptor_family": "",
                            "cell_line_name": "Carassius_gibelio_primary_tissue",
                            "source_tissue": "kidney/spleen",
                            "mhc_class": "II",
                            "mhc_allele_set": "CarassiusGibelio-DDA;CarassiusGibelio-DFA",
                            "contrast_group_id": "cagi_2026_cyhv2_mhcii",
                            "arm_id": "cagi_cyhv2_infected_mhcii_ip",
                            "control_arm_id": "",
                            "perturbation_target": "CyHV-2_infection",
                            "perturbation_mode": "other",
                            "peptide": pep,
                            "substrate_id": prot,
                            "endpoint": "mhc_capture_detection",
                            "assay_method": "anti_cagi_dda_dfa_ip_lc_msms",
                            "quant_value": score_f if not math.isnan(score_f) else 1.0,
                            "quant_raw": str(score) if score is not None else "detected",
                            "quant_unit": "psm_score",
                            "qualifier": "=",
                            "value_status": "observed",
                            "acquisition_mode": "DDA",
                            "ms1_resolution_tier": "high_res",
                            "prep_protocol": "anti_cagi_dda_dfa_pab_ip",
                            "ip_antibody": "anti-Cagi-DDA/DFA pAb",
                            "ms_id_evidence": "msms",
                            "eligibility_status": "admitted",
                        }
                    )
        finally:
            wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_XLSX_COL_REF_RE = re.compile(r"^([A-Z]+)")


def _xlsx_col_index(cell_ref: str) -> int:
    m = _XLSX_COL_REF_RE.match(cell_ref)
    if not m:
        return -1
    idx = 0
    for ch in m.group(1):
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def _resolve_xlsx_sheet_target(zf: zipfile.ZipFile, sheet_name: str) -> str:
    """Resolve an Excel worksheet name to its internal ``xl/...xml`` zip member path."""
    rel_map: dict[str, str] = {}
    rels_path = "xl/_rels/workbook.xml.rels"
    if rels_path in zf.namelist():
        rels_root = ET.fromstring(zf.read(rels_path))
        for elem in rels_root:
            if elem.tag.endswith("}Relationship"):
                rid = elem.attrib.get("Id", "")
                target = elem.attrib.get("Target", "")
                if rid and target:
                    rel_map[rid] = target
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    for elem in wb_root.iter():
        if elem.tag.endswith("}sheet") and elem.attrib.get("name") == sheet_name:
            rid = ""
            for k, v in elem.attrib.items():
                if k.endswith("}id") or k == "r:id":
                    rid = v
                    break
            target = rel_map.get(rid, "")
            if target:
                cleaned = target.lstrip("/")
                return cleaned if cleaned.startswith("xl/") else f"xl/{cleaned}"
    raise KeyError(f"Worksheet {sheet_name!r} not found in workbook")


def _load_xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: list[str] = []
    with zf.open("xl/sharedStrings.xml") as handle:
        for _ev, elem in ET.iterparse(handle, events=("end",)):
            if elem.tag.endswith("}si"):
                strings.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")))
                elem.clear()
    return strings


def _iter_xlsx_sheet_rows_xml(
    zf: zipfile.ZipFile,
    sheet_name: str,
    shared_strings: list[str],
    *,
    max_col: int | None = None,
) -> Iterable[tuple[int, dict[int, str]]]:
    """Stream sparse ``(1-based row_num, {0-based col_idx: str_val})`` from an XLSX sheet."""
    target = _resolve_xlsx_sheet_target(zf, sheet_name)
    with zf.open(target) as handle:
        row_num = 0
        for _ev, elem in ET.iterparse(handle, events=("end",)):
            if elem.tag.endswith("}row"):
                r_attr = elem.attrib.get("r")
                row_num = int(r_attr) if r_attr and r_attr.isdigit() else row_num + 1
                row_vals: dict[int, str] = {}
                for cell in elem:
                    if not cell.tag.endswith("}c"):
                        continue
                    ci = _xlsx_col_index(cell.attrib.get("r", ""))
                    if ci < 0 or (max_col is not None and ci >= max_col):
                        continue
                    ctype = cell.attrib.get("t", "")
                    val: str | None = None
                    for child in cell:
                        if child.tag.endswith("}v") and child.text is not None:
                            if ctype == "s":
                                val = shared_strings[int(child.text)]
                            else:
                                val = child.text
                        elif child.tag.endswith("}is"):
                            val = "".join(
                                x.text or "" for x in child.iter() if x.tag.endswith("}t")
                            )
                    if val is not None and val != "":
                        row_vals[ci] = val
                elem.clear()
                if row_vals:
                    yield row_num, row_vals


def _parse_ic50_cell(raw: object) -> tuple[str, float]:
    """Parse a measured/estimated IC50 string such as ``'< 10'`` or ``'75.95'``."""
    if raw is None:
        return "", float("nan")
    if isinstance(raw, (int, float)):
        v = float(raw)
        return ("=", v) if not math.isnan(v) else ("", float("nan"))
    s = str(raw).strip()
    if not s or s.lower() in {"na", "nan", "nd", "none", "-"}:
        return "", float("nan")
    qual = "="
    for prefix in ("<=", ">=", "<", ">"):
        if s.startswith(prefix):
            qual = prefix
            s = s[len(prefix) :].strip()
            break
    try:
        return qual, float(s.replace(",", ""))
    except ValueError:
        return "", float("nan")


def parse_rappazzo_2020_scmhc2_yeast(
    source_dir: str | Path,
    *,
    min_round: int = 4,
) -> pd.DataFrame:
    """Parse Rappazzo, Huisman & Birnbaum 2020 single-chain MHC-II yeast display & IC50 validation (#1126).

    Reads ``41467_2020_18204_MOESM4_ESM.xlsx`` (multi-round R0-R5 scMHC-II yeast libraries across
    ``HLA-DRB1*04:01`` 9-mer ± HLA-DM, ``HLA-DRB1*04:01`` 13-mer + HLA-DM, and ``HLA-DRB1*04:02``
    9-mer + HLA-DM, emitting all canonical 20-AA peptides surviving to ``enrichment_round >= min_round``)
    plus optional ``41467_2020_18204_MOESM6_ESM.xlsx`` soluble free-peptide IC50 validation tables.
    """
    src = Path(source_dir)
    moesm4 = src / "41467_2020_18204_MOESM4_ESM.xlsx"
    if not moesm4.is_file():
        raise FileNotFoundError(f"Rappazzo 2020 MOESM4 workbook not found: {moesm4}")

    entry = load_processing_assays_registry().get("rappazzo_2020_scmhc2_yeast", {})
    pmid = int(entry.get("pmid", 32887877))
    doi = str(entry.get("doi", "10.1038/s41467-020-18204-2"))
    study_label = str(entry.get("study_label", "Rappazzo 2020"))

    arm_specs: tuple[dict[str, str], ...] = (
        {
            "arm_id": "dr401_9mer_plus_dm",
            "control_arm_id": "dr401_9mer_minus_dm",
            "contrast_group_id": "rappazzo2020_dr401_9mer_hla_dm",
            "allele": "HLA-DRB1*04:01",
            "active": "HLA-DM;HLA-DRA*01:01;HLA-DRB1*04:01",
            "absent": "",
            "pert_target": "HLA-DM",
            "pert_mode": "absent_vs_present",
            "lib_label": "9mer_plus_DM",
        },
        {
            "arm_id": "dr401_9mer_minus_dm",
            "control_arm_id": "",
            "contrast_group_id": "rappazzo2020_dr401_9mer_hla_dm",
            "allele": "HLA-DRB1*04:01",
            "active": "HLA-DRA*01:01;HLA-DRB1*04:01",
            "absent": "HLA-DM",
            "pert_target": "HLA-DM",
            "pert_mode": "absent_vs_present",
            "lib_label": "9mer_minus_DM",
        },
        {
            "arm_id": "dr401_13mer_plus_dm",
            "control_arm_id": "",
            "contrast_group_id": "rappazzo2020_dr401_13mer",
            "allele": "HLA-DRB1*04:01",
            "active": "HLA-DM;HLA-DRA*01:01;HLA-DRB1*04:01",
            "absent": "",
            "pert_target": "",
            "pert_mode": "none",
            "lib_label": "13mer_plus_DM",
        },
        {
            "arm_id": "dr402_9mer_plus_dm",
            "control_arm_id": "",
            "contrast_group_id": "rappazzo2020_dr402_9mer",
            "allele": "HLA-DRB1*04:02",
            "active": "HLA-DM;HLA-DRA*01:01;HLA-DRB1*04:02",
            "absent": "",
            "pert_target": "HLA-DRB1*04:02",
            "pert_mode": "allotype_variant",
            "lib_label": "9mer_plus_DM",
        },
    )

    arm_max_round: list[dict[str, int]] = [{}, {}, {}, {}]
    with zipfile.ZipFile(moesm4) as zf:
        ss = _load_xlsx_shared_strings(zf)
        for row_num, row_vals in _iter_xlsx_sheet_rows_xml(zf, "Sheet1", ss, max_col=24):
            if row_num < 3:
                continue
            for ci, raw_val in row_vals.items():
                pep = raw_val.strip().upper()
                if not pep or not _CANONICAL_AA_RE.match(pep):
                    continue
                arm_i = ci // 6
                rnd = ci % 6
                bucket = arm_max_round[arm_i]
                prev = bucket.get(pep, -1)
                if rnd > prev:
                    bucket[pep] = rnd

    cols: dict[str, list[Any]] = {
        "assay_record_id": [],
        "dataset_id": [],
        "pmid": [],
        "doi": [],
        "study_label": [],
        "source_accession": [],
        "source_file": [],
        "source_locator": [],
        "processing_pathway": [],
        "active_machinery": [],
        "absent_machinery": [],
        "mhc_construct": [],
        "mhc_construct_architecture": [],
        "grooves_on_same_chain": [],
        "peptide_covalently_tethered": [],
        "extraction_method": [],
        "organism_name": [],
        "source_organism": [],
        "mhc_species": [],
        "mhc_groove_species": [],
        "mhc_stalk_species": [],
        "cell_line_name": [],
        "mhc_class": [],
        "mhc_allele_set": [],
        "contrast_group_id": [],
        "arm_id": [],
        "control_arm_id": [],
        "perturbation_target": [],
        "perturbation_mode": [],
        "peptide": [],
        "endpoint": [],
        "assay_method": [],
        "quant_value": [],
        "quant_raw": [],
        "quant_unit": [],
        "qualifier": [],
        "value_status": [],
        "display_enrichment_score": [],
        "enrichment_round": [],
        "acquisition_mode": [],
        "ms1_resolution_tier": [],
        "prep_protocol": [],
        "ms_id_evidence": [],
        "eligibility_status": [],
    }

    for spec, bucket in zip(arm_specs, arm_max_round):
        arm_id = spec["arm_id"]
        for pep, max_r in sorted(bucket.items()):
            if max_r < min_round:
                continue
            cols["assay_record_id"].append(
                _deterministic_assay_record_id("rappazzo_2020_scmhc2_yeast", (arm_id, pep))
            )
            cols["dataset_id"].append("rappazzo_2020_scmhc2_yeast")
            cols["pmid"].append(pmid)
            cols["doi"].append(doi)
            cols["study_label"].append(study_label)
            cols["source_accession"].append("PMC7473865")
            cols["source_file"].append(moesm4.name)
            cols["source_locator"].append(f"Sheet1:{spec['lib_label']}:max_R{max_r}")
            cols["processing_pathway"].append("purified_mhc_binding")
            cols["active_machinery"].append(spec["active"])
            cols["absent_machinery"].append(spec["absent"])
            cols["mhc_construct"].append("yeast_display_single_chain")
            cols["mhc_construct_architecture"].append("engineered_single_chain_class2")
            cols["grooves_on_same_chain"].append(True)
            cols["peptide_covalently_tethered"].append(True)
            cols["extraction_method"].append("purified_in_vitro")
            cols["organism_name"].append("Homo sapiens")
            cols["source_organism"].append("synthetic_library")
            cols["mhc_species"].append("Homo sapiens")
            cols["mhc_groove_species"].append("Homo sapiens")
            cols["mhc_stalk_species"].append("Homo sapiens")
            cols["cell_line_name"].append(_registry_display_host("rappazzo_2020_scmhc2_yeast"))
            cols["mhc_class"].append("II")
            cols["mhc_allele_set"].append(spec["allele"])
            cols["contrast_group_id"].append(spec["contrast_group_id"])
            cols["arm_id"].append(arm_id)
            cols["control_arm_id"].append(spec["control_arm_id"])
            cols["perturbation_target"].append(spec["pert_target"])
            cols["perturbation_mode"].append(spec["pert_mode"])
            cols["peptide"].append(pep)
            cols["endpoint"].append("yeast_display_mhc_binding")
            cols["assay_method"].append("yeast_display_scmhc2_3c_cleavage_selection")
            cols["quant_value"].append(float(max_r))
            cols["quant_raw"].append(f"Round {max_r}")
            cols["quant_unit"].append("selection_round")
            cols["qualifier"].append("=")
            cols["value_status"].append("observed")
            cols["display_enrichment_score"].append(float("nan"))
            cols["enrichment_round"].append(max_r)
            cols["acquisition_mode"].append("non_ms")
            cols["ms1_resolution_tier"].append("non_ms")
            cols["prep_protocol"].append("yeast_display_scmhc2_3c_cleavage_hla_dm_exchange")
            cols["ms_id_evidence"].append("unreported")
            cols["eligibility_status"].append("admitted")

    # Optional MOESM6 soluble competitive-binding IC50 validation tables.
    moesm6 = src / "41467_2020_18204_MOESM6_ESM.xlsx"
    if moesm6.is_file():
        import openpyxl

        wb = openpyxl.load_workbook(moesm6, read_only=True, data_only=True)
        try:
            ic50_sheets = (
                ("Fig3B", "Measured IC50 (nM)"),
                ("Fig5F", "Estimated IC50 (nM)"),
                ("SuppFig6C", "Measured IC50 (nM)"),
                ("SuppFig10", "Measured IC50 (nM)"),
            )
            seen_ic50: set[tuple[str, str]] = set()
            for sheet_name, target_hdr in ic50_sheets:
                if sheet_name not in wb.sheetnames:
                    continue
                ws = wb[sheet_name]
                rows_iter = ws.iter_rows(values_only=True)
                hdr = next(rows_iter, None)
                if not hdr:
                    continue
                hdr_norm = [str(h or "").strip() for h in hdr]
                pep_col = next((i for i, h in enumerate(hdr_norm) if h.lower() == "peptide"), None)
                val_col = next(
                    (i for i, h in enumerate(hdr_norm) if h.lower() == target_hdr.lower()),
                    None,
                )
                if pep_col is None or val_col is None:
                    continue
                for r_idx, row in enumerate(rows_iter, start=2):
                    if pep_col >= len(row) or val_col >= len(row):
                        continue
                    raw_pep = str(row[pep_col] or "").strip()
                    pep_token = raw_pep.split("(")[0].strip().upper()
                    if not pep_token or not _CANONICAL_AA_RE.match(pep_token):
                        continue
                    qual, val_nm = _parse_ic50_cell(row[val_col])
                    if not qual or math.isnan(val_nm):
                        continue
                    key = (sheet_name, pep_token)
                    if key in seen_ic50:
                        continue
                    seen_ic50.add(key)
                    cols["assay_record_id"].append(
                        _deterministic_assay_record_id(
                            "rappazzo_2020_scmhc2_yeast", ("ic50", sheet_name, pep_token)
                        )
                    )
                    cols["dataset_id"].append("rappazzo_2020_scmhc2_yeast")
                    cols["pmid"].append(pmid)
                    cols["doi"].append(doi)
                    cols["study_label"].append(study_label)
                    cols["source_accession"].append("PMC7473865")
                    cols["source_file"].append(moesm6.name)
                    cols["source_locator"].append(f"{sheet_name}:r{r_idx}")
                    cols["processing_pathway"].append("purified_mhc_binding")
                    cols["active_machinery"].append("HLA-DRA*01:01;HLA-DRB1*04:01")
                    cols["absent_machinery"].append("HLA-DM")
                    cols["mhc_construct"].append("soluble_recombinant")
                    cols["mhc_construct_architecture"].append("native_class2_heterodimer")
                    cols["grooves_on_same_chain"].append(False)
                    cols["peptide_covalently_tethered"].append(False)
                    cols["extraction_method"].append("purified_in_vitro")
                    cols["organism_name"].append("Homo sapiens")
                    cols["source_organism"].append("synthetic_library")
                    cols["mhc_species"].append("Homo sapiens")
                    cols["mhc_groove_species"].append("Homo sapiens")
                    cols["mhc_stalk_species"].append("Homo sapiens")
                    cols["cell_line_name"].append("cell_free_recombinant")
                    cols["mhc_class"].append("II")
                    cols["mhc_allele_set"].append("HLA-DRB1*04:01")
                    cols["contrast_group_id"].append(f"rappazzo2020_ic50_{sheet_name.lower()}")
                    cols["arm_id"].append(f"dr401_soluble_ic50_{sheet_name.lower()}")
                    cols["control_arm_id"].append("")
                    cols["perturbation_target"].append("")
                    cols["perturbation_mode"].append("none")
                    cols["peptide"].append(pep_token)
                    cols["endpoint"].append("mhc_binding_ic50")
                    cols["assay_method"].append("fluorescence_polarization_competition_ic50")
                    cols["quant_value"].append(val_nm)
                    cols["quant_raw"].append(str(row[val_col]))
                    cols["quant_unit"].append("nM")
                    cols["qualifier"].append(qual)
                    cols["value_status"].append("observed")
                    cols["display_enrichment_score"].append(float("nan"))
                    cols["enrichment_round"].append(pd.NA)
                    cols["acquisition_mode"].append("non_ms")
                    cols["ms1_resolution_tier"].append("non_ms")
                    cols["prep_protocol"].append("soluble_mhc2_fp_competition")
                    cols["ms_id_evidence"].append("unreported")
                    cols["eligibility_status"].append("admitted")
        finally:
            wb.close()

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


def parse_huisman_2022_pathogen_scmhc2(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Huisman et al. 2022 eLife pathogen-proteome single-chain MHC-II yeast display (#1126).

    Reads ``1A-SARS-CoV-2+SARS-CoV`` (designed viral 15-mers where ``doped_match == 0`` across
    ``HLA-DRB1*04:01``, ``*04:02``, ``*04:04``) and ``1C-Dengue`` (designed Dengue 1-4, Zika, and
    control 15-mers where ``name != 0`` across ``HLA-DRB1*04:01`` and ``*04:02``), aggregating
    read counts per unique canonical 20-AA peptide and computing log2 positive-vs-negative sort-gate
    enrichment scores (preserving both binders and explicit non-binders).
    """
    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"Huisman 2022 eLife workbook not found: {path}")

    entry = load_processing_assays_registry().get("huisman_2022_pathogen_scmhc2", {})
    pmid = int(entry.get("pmid", 35781135))
    doi = str(entry.get("doi", "10.7554/eLife.78589"))
    study_label = str(entry.get("study_label", "Huisman 2022"))

    def _to_int(raw: str | None) -> int:
        if not raw:
            return 0
        try:
            return int(float(raw))
        except ValueError:
            return 0

    def _infer_dengue_organism(name_str: str) -> str:
        low = name_str.lower()
        if "zika" in low:
            return "Zika virus"
        if "dengue" in low:
            return "Dengue virus"
        return "synthetic_library"

    # Per-(sheet_tag, allele, peptide): [undoped_r0, undoped_r3_pos, undoped_r3_neg, doped_r0, doped_r4]
    agg: dict[tuple[str, str, str], list[int]] = {}
    org_map: dict[tuple[str, str, str], str] = {}

    with zipfile.ZipFile(path) as zf:
        ss = _load_xlsx_shared_strings(zf)

        # Sheet 1A: SARS-CoV-2 + SARS-CoV (3 alleles)
        sars_alleles = (
            ("HLA-DRB1*04:01", 4, 16, 19, 34, 37),
            ("HLA-DRB1*04:02", 5, 17, 20, 35, 38),
            ("HLA-DRB1*04:04", 6, 18, 21, 36, 39),
        )
        for row_num, row_vals in _iter_xlsx_sheet_rows_xml(
            zf, "1A-SARS-CoV-2+SARS-CoV", ss, max_col=40
        ):
            if row_num < 2:
                continue
            if str(row_vals.get(2, "")).strip() != "0":
                continue
            pep = str(row_vals.get(3, "")).strip().upper()
            if not pep or not _CANONICAL_AA_RE.match(pep):
                continue
            for allele, c_dr0, c_dr4, c_ur0, c_up3, c_un3 in sars_alleles:
                key = ("sars_cov", allele, pep)
                rec = agg.get(key)
                if rec is None:
                    rec = [0, 0, 0, 0, 0]
                    agg[key] = rec
                    org_map[key] = "Severe acute respiratory syndrome coronavirus 2"
                rec[0] += _to_int(row_vals.get(c_ur0))
                rec[1] += _to_int(row_vals.get(c_up3))
                rec[2] += _to_int(row_vals.get(c_un3))
                rec[3] += _to_int(row_vals.get(c_dr0))
                rec[4] += _to_int(row_vals.get(c_dr4))

        # Sheet 1C: Dengue 1-4 + Zika + controls (2 alleles)
        dengue_alleles = (
            ("HLA-DRB1*04:01", 3, 7, 13, 23, 25),
            ("HLA-DRB1*04:02", 8, 12, 14, 24, 26),
        )
        for row_num, row_vals in _iter_xlsx_sheet_rows_xml(zf, "1C-Dengue", ss, max_col=27):
            if row_num < 2:
                continue
            name_val = str(row_vals.get(1, "")).strip()
            if not name_val or name_val == "0":
                continue
            pep = str(row_vals.get(2, "")).strip().upper()
            if not pep or not _CANONICAL_AA_RE.match(pep):
                continue
            src_org = _infer_dengue_organism(name_val)
            for allele, c_dr0, c_dr4, c_ur0, c_up3, c_un3 in dengue_alleles:
                key = ("dengue_zika", allele, pep)
                rec = agg.get(key)
                if rec is None:
                    rec = [0, 0, 0, 0, 0]
                    agg[key] = rec
                    org_map[key] = src_org
                rec[0] += _to_int(row_vals.get(c_ur0))
                rec[1] += _to_int(row_vals.get(c_up3))
                rec[2] += _to_int(row_vals.get(c_un3))
                rec[3] += _to_int(row_vals.get(c_dr0))
                rec[4] += _to_int(row_vals.get(c_dr4))

    cols: dict[str, list[Any]] = {
        "assay_record_id": [],
        "dataset_id": [],
        "pmid": [],
        "doi": [],
        "study_label": [],
        "source_accession": [],
        "source_file": [],
        "source_locator": [],
        "processing_pathway": [],
        "active_machinery": [],
        "absent_machinery": [],
        "mhc_construct": [],
        "mhc_construct_architecture": [],
        "grooves_on_same_chain": [],
        "peptide_covalently_tethered": [],
        "extraction_method": [],
        "organism_name": [],
        "source_organism": [],
        "mhc_species": [],
        "mhc_groove_species": [],
        "mhc_stalk_species": [],
        "cell_line_name": [],
        "mhc_class": [],
        "mhc_allele_set": [],
        "contrast_group_id": [],
        "arm_id": [],
        "control_arm_id": [],
        "perturbation_target": [],
        "perturbation_mode": [],
        "peptide": [],
        "endpoint": [],
        "assay_method": [],
        "quant_value": [],
        "quant_raw": [],
        "quant_unit": [],
        "qualifier": [],
        "value_status": [],
        "display_enrichment_score": [],
        "enrichment_round": [],
        "acquisition_mode": [],
        "ms1_resolution_tier": [],
        "prep_protocol": [],
        "ms_id_evidence": [],
        "eligibility_status": [],
    }

    for (sheet_tag, allele, pep), rec in sorted(agg.items()):
        src_org = org_map[(sheet_tag, allele, pep)]
        ur0, up3, un3, dr0, dr4 = rec
        if (ur0 + up3 + un3 + dr0 + dr4) == 0:
            continue
        if (up3 + un3) > 0:
            enr = math.log2((up3 + 1.0) / (un3 + 1.0))
            val_status = "observed"
            q_val = enr
            rnd = 3
        elif (dr4 + dr0) > 0:
            enr = math.log2((dr4 + 1.0) / (dr0 + 1.0))
            val_status = "observed"
            q_val = enr
            rnd = 4
        else:
            enr = float("nan")
            val_status = "below_lod"
            q_val = float("nan")
            rnd = 3
        allele_slug = allele.replace("HLA-", "").replace("*", "").replace(":", "").lower()
        arm_id = f"{sheet_tag}_{allele_slug}"
        cols["assay_record_id"].append(
            _deterministic_assay_record_id("huisman_2022_pathogen_scmhc2", (sheet_tag, allele, pep))
        )
        cols["dataset_id"].append("huisman_2022_pathogen_scmhc2")
        cols["pmid"].append(pmid)
        cols["doi"].append(doi)
        cols["study_label"].append(study_label)
        cols["source_accession"].append("PMC9292997")
        cols["source_file"].append(path.name)
        cols["source_locator"].append(
            "1A-SARS-CoV-2+SARS-CoV" if sheet_tag == "sars_cov" else "1C-Dengue"
        )
        cols["processing_pathway"].append("purified_mhc_binding")
        cols["active_machinery"].append(f"HLA-DM;HLA-DRA*01:01;{allele}")
        cols["absent_machinery"].append("")
        cols["mhc_construct"].append("yeast_display_single_chain")
        cols["mhc_construct_architecture"].append("engineered_single_chain_class2")
        cols["grooves_on_same_chain"].append(True)
        cols["peptide_covalently_tethered"].append(True)
        cols["extraction_method"].append("purified_in_vitro")
        cols["organism_name"].append("Homo sapiens")
        cols["source_organism"].append(src_org)
        cols["mhc_species"].append("Homo sapiens")
        cols["mhc_groove_species"].append("Homo sapiens")
        cols["mhc_stalk_species"].append("Homo sapiens")
        cols["cell_line_name"].append(_registry_display_host("huisman_2022_pathogen_scmhc2"))
        cols["mhc_class"].append("II")
        cols["mhc_allele_set"].append(allele)
        cols["contrast_group_id"].append(f"huisman2022_{sheet_tag}")
        cols["arm_id"].append(arm_id)
        cols["control_arm_id"].append("")
        cols["perturbation_target"].append(allele)
        cols["perturbation_mode"].append("allotype_variant")
        cols["peptide"].append(pep)
        cols["endpoint"].append("yeast_display_mhc_binding")
        cols["assay_method"].append("yeast_display_scmhc2_pathogen_tiled_sort")
        cols["quant_value"].append(q_val)
        cols["quant_raw"].append(f"uR0={ur0};uR3pos={up3};uR3neg={un3};dR0={dr0};dR4={dr4}")
        cols["quant_unit"].append("log2_enrichment")
        cols["qualifier"].append("=" if val_status == "observed" else "")
        cols["value_status"].append(val_status)
        cols["display_enrichment_score"].append(enr)
        cols["enrichment_round"].append(rnd)
        cols["acquisition_mode"].append("non_ms")
        cols["ms1_resolution_tier"].append("non_ms")
        cols["prep_protocol"].append("yeast_display_scmhc2_pathogen_tiled_library")
        cols["ms_id_evidence"].append("unreported")
        cols["eligibility_status"].append("admitted")

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


def parse_huisman_2023_peptide_display_mhc2(source_path: str | Path) -> pd.DataFrame:
    """Parse Huisman, Balivada & Birnbaum 2023 JBC decoupled linear peptide display (#1126).

    Accepts either the EuropePMC archive ``PMC9971316_supplementaryFiles.zip`` (containing
    ``mmc1.xlsx``) or ``mmc1.xlsx`` directly. Ingests all 6 decoupled MHC-II arms
    (``HLA-DRB1*04:01`` tetramer & monomer, ``HLA-DRB1*15:01``, ``HLA-DPA1*01:03/DPB1*04:01``,
    ``HLA-DQA1*01:02/DQB1*06:02``, ``HLA-DQA1*01:02/DQB1*06:03``) normalized against the
    ``Unselected`` Round 0 baseline library.
    """
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(f"Huisman 2023 JBC source not found: {path}")

    entry = load_processing_assays_registry().get("huisman_2023_peptide_display_mhc2", {})
    pmid = int(entry.get("pmid", 36649909))
    doi = str(entry.get("doi", "10.1016/j.jbc.2023.102913"))
    study_label = str(entry.get("study_label", "Huisman 2023 JBC"))

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as outer:
            xlsx_bytes = outer.read("mmc1.xlsx")
        xlsx_ctx: zipfile.ZipFile = zipfile.ZipFile(io.BytesIO(xlsx_bytes))
    else:
        xlsx_ctx = zipfile.ZipFile(path)

    arm_specs: tuple[dict[str, Any], ...] = (
        {
            "col": 0,
            "arm_id": "dr401_tetramer_r3",
            "control_arm_id": "",
            "contrast_group_id": "huisman2023_jbc_dr401_valency",
            "allele": "HLA-DRB1*04:01",
            "active": "HLA-DRA*01:01;HLA-DRB1*04:01",
            "pert_target": "",
            "pert_mode": "none",
        },
        {
            "col": 4,
            "arm_id": "dr15_tetramer_r3",
            "control_arm_id": "",
            "contrast_group_id": "huisman2023_jbc_mhc2_panel",
            "allele": "HLA-DRB1*15:01",
            "active": "HLA-DRA*01:01;HLA-DRB1*15:01",
            "pert_target": "HLA-DRB1*15:01",
            "pert_mode": "allotype_variant",
        },
        {
            "col": 8,
            "arm_id": "dp401_tetramer_r3",
            "control_arm_id": "",
            "contrast_group_id": "huisman2023_jbc_mhc2_panel",
            "allele": "HLA-DPA1*01:03/DPB1*04:01",
            "active": "HLA-DPA1*01:03;HLA-DPB1*04:01",
            "pert_target": "HLA-DPB1*04:01",
            "pert_mode": "allotype_variant",
        },
        {
            "col": 12,
            "arm_id": "dq0602_tetramer_r3",
            "control_arm_id": "",
            "contrast_group_id": "huisman2023_jbc_mhc2_panel",
            "allele": "HLA-DQA1*01:02/DQB1*06:02",
            "active": "HLA-DQA1*01:02;HLA-DQB1*06:02",
            "pert_target": "HLA-DQB1*06:02",
            "pert_mode": "allotype_variant",
        },
        {
            "col": 16,
            "arm_id": "dq0603_tetramer_r3",
            "control_arm_id": "",
            "contrast_group_id": "huisman2023_jbc_mhc2_panel",
            "allele": "HLA-DQA1*01:02/DQB1*06:03",
            "active": "HLA-DQA1*01:02;HLA-DQB1*06:03",
            "pert_target": "HLA-DQB1*06:03",
            "pert_mode": "allotype_variant",
        },
        {
            "col": 20,
            "arm_id": "dr401_monomer_r3",
            "control_arm_id": "dr401_tetramer_r3",
            "contrast_group_id": "huisman2023_jbc_dr401_valency",
            "allele": "HLA-DRB1*04:01",
            "active": "HLA-DRA*01:01;HLA-DRB1*04:01",
            "pert_target": "multimer_valency",
            "pert_mode": "other",
        },
    )

    r0_counts: dict[str, int] = {}
    r0_total = 0
    arm_entries: list[list[tuple[str, int, str]]] = [[] for _ in arm_specs]
    arm_totals: list[int] = [0 for _ in arm_specs]

    with xlsx_ctx as zf:
        ss = _load_xlsx_shared_strings(zf)
        # Round 0 unselected baseline
        try:
            for row_num, row_vals in _iter_xlsx_sheet_rows_xml(zf, "Unselected", ss, max_col=2):
                if row_num < 2:
                    continue
                pep = str(row_vals.get(0, "")).strip().upper()
                if not pep or not _CANONICAL_AA_RE.match(pep):
                    continue
                try:
                    cnt = int(float(row_vals.get(1, "0")))
                except ValueError:
                    cnt = 0
                if cnt > 0:
                    r0_counts[pep] = r0_counts.get(pep, 0) + cnt
                    r0_total += cnt
        except KeyError:
            pass

        # Round 3 enriched arms
        for row_num, row_vals in _iter_xlsx_sheet_rows_xml(zf, "Enriched", ss, max_col=23):
            if row_num < 2:
                continue
            for idx, spec in enumerate(arm_specs):
                c0 = int(spec["col"])
                raw_pep = row_vals.get(c0)
                if not raw_pep:
                    continue
                pep = raw_pep.strip().upper()
                if not pep or not _CANONICAL_AA_RE.match(pep):
                    continue
                try:
                    cnt = int(float(row_vals.get(c0 + 1, "1")))
                except ValueError:
                    cnt = 1
                reg = str(row_vals.get(c0 + 2, "")).strip()
                arm_entries[idx].append((pep, cnt, reg))
                arm_totals[idx] += max(cnt, 0)

    cols: dict[str, list[Any]] = {
        "assay_record_id": [],
        "dataset_id": [],
        "pmid": [],
        "doi": [],
        "study_label": [],
        "source_accession": [],
        "source_file": [],
        "source_locator": [],
        "processing_pathway": [],
        "active_machinery": [],
        "absent_machinery": [],
        "mhc_construct": [],
        "mhc_construct_architecture": [],
        "grooves_on_same_chain": [],
        "peptide_covalently_tethered": [],
        "extraction_method": [],
        "organism_name": [],
        "source_organism": [],
        "mhc_species": [],
        "mhc_groove_species": [],
        "mhc_stalk_species": [],
        "cell_line_name": [],
        "mhc_class": [],
        "mhc_allele_set": [],
        "contrast_group_id": [],
        "arm_id": [],
        "control_arm_id": [],
        "perturbation_target": [],
        "perturbation_mode": [],
        "peptide": [],
        "endpoint": [],
        "assay_method": [],
        "quant_value": [],
        "quant_raw": [],
        "quant_unit": [],
        "qualifier": [],
        "value_status": [],
        "display_enrichment_score": [],
        "enrichment_round": [],
        "acquisition_mode": [],
        "ms1_resolution_tier": [],
        "prep_protocol": [],
        "ms_id_evidence": [],
        "eligibility_status": [],
    }

    for spec, items, arm_tot in zip(arm_specs, arm_entries, arm_totals):
        arm_id = str(spec["arm_id"])
        seen_pep: set[str] = set()
        for pep, cnt, reg in items:
            if pep in seen_pep:
                continue
            seen_pep.add(pep)
            if r0_total > 0 and arm_tot > 0:
                r0_c = r0_counts.get(pep, 0)
                enr = math.log2(((cnt + 0.5) / (arm_tot + 0.5)) / ((r0_c + 0.5) / (r0_total + 0.5)))
            else:
                r0_c = 0
                enr = float("nan")
            cols["assay_record_id"].append(
                _deterministic_assay_record_id("huisman_2023_peptide_display_mhc2", (arm_id, pep))
            )
            cols["dataset_id"].append("huisman_2023_peptide_display_mhc2")
            cols["pmid"].append(pmid)
            cols["doi"].append(doi)
            cols["study_label"].append(study_label)
            cols["source_accession"].append("PMC9971316")
            cols["source_file"].append(path.name)
            cols["source_locator"].append(
                f"mmc1.xlsx:Enriched:{arm_id}:reg={reg}" if reg else f"mmc1.xlsx:Enriched:{arm_id}"
            )
            cols["processing_pathway"].append("purified_mhc_binding")
            cols["active_machinery"].append(str(spec["active"]))
            cols["absent_machinery"].append("HLA-DM")
            cols["mhc_construct"].append("yeast_display_decoupled_peptide")
            cols["mhc_construct_architecture"].append("native_class2_heterodimer")
            cols["grooves_on_same_chain"].append(False)
            cols["peptide_covalently_tethered"].append(False)
            cols["extraction_method"].append("purified_in_vitro")
            cols["organism_name"].append("Homo sapiens")
            cols["source_organism"].append("synthetic_library")
            cols["mhc_species"].append("Homo sapiens")
            cols["mhc_groove_species"].append("Homo sapiens")
            cols["mhc_stalk_species"].append("Homo sapiens")
            cols["cell_line_name"].append(
                _registry_display_host("huisman_2023_peptide_display_mhc2")
            )
            cols["mhc_class"].append("II")
            cols["mhc_allele_set"].append(str(spec["allele"]))
            cols["contrast_group_id"].append(str(spec["contrast_group_id"]))
            cols["arm_id"].append(arm_id)
            cols["control_arm_id"].append(str(spec["control_arm_id"]))
            cols["perturbation_target"].append(str(spec["pert_target"]))
            cols["perturbation_mode"].append(str(spec["pert_mode"]))
            cols["peptide"].append(pep)
            cols["endpoint"].append("yeast_display_mhc_binding")
            cols["assay_method"].append("yeast_display_decoupled_linear_peptide_mhc2_binding")
            cols["quant_value"].append(float(cnt))
            cols["quant_raw"].append(f"R3={cnt};R0={r0_c};reg={reg}")
            cols["quant_unit"].append("read_count")
            cols["qualifier"].append("=")
            cols["value_status"].append("observed")
            cols["display_enrichment_score"].append(enr)
            cols["enrichment_round"].append(3)
            cols["acquisition_mode"].append("non_ms")
            cols["ms1_resolution_tier"].append("non_ms")
            cols["prep_protocol"].append("yeast_display_linear_peptide_soluble_mhc2_tetramer")
            cols["ms_id_evidence"].append("unreported")
            cols["eligibility_status"].append("admitted")

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


_HOLEC_2025_ALLELE_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("HLA-A*02:01", "A0201", ("49",), ("51", "52")),
    ("HLA-A*24:02", "A2402", ("53",), ("55", "56")),
    ("HLA-A*68:01", "A6801", ("57",), ("59", "60")),
    ("HLA-B*35:02", "B3502", ("61",), ("63", "64")),
    ("HLA-B*35:03", "B3503", ("65",), ("67", "68")),
    ("HLA-C*04:01", "C0401", ("69",), ("71", "72")),
    ("HLA-B*52:01", "B5201", ("73",), ("75", "76")),
    ("HLA-B*55:02", "B5502", ("77",), ("79", "80")),
    ("HLA-B*57:01", "B5701", ("81",), ("83", "84")),
    ("HLA-C*01:02", "C0102", ("85",), ("87", "88")),
    ("HLA-C*06:02", "C0602", ("89",), ("91", "92")),
    ("HLA-C*12:02", "C1202", ("93",), ("95", "96")),
)


def parse_holec_2025_sct_class1_yeast(csv_path: str | Path) -> pd.DataFrame:
    """Parse Holec et al. 2025 PNAS Class I single-chain trimer yeast display across 12 HLA-I alleles (#1126)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Holec 2025 twist_ladder_complete.csv not found: {path}")

    entry = load_processing_assays_registry().get("holec_2025_sct_class1_yeast", {})
    pmid = int(entry.get("pmid", 41264236))
    doi = str(entry.get("doi", "10.1073/pnas.2514741122"))
    study_label = str(entry.get("study_label", "Holec 2025"))

    df = pd.read_csv(path)
    pep_col = "pmhc" if "pmhc" in df.columns else "Unnamed: 0"
    if pep_col not in df.columns:
        raise ValueError(f"Expected peptide column 'pmhc' or 'Unnamed: 0' in {path}")

    peps = df[pep_col].astype("string").fillna("").str.strip().str.upper()
    valid_mask = peps.str.match(r"^[ACDEFGHIKLMNPQRSTVWY]{8,15}$")
    df = df.loc[valid_mask].copy().reset_index(drop=True)
    peps = peps.loc[valid_mask].reset_index(drop=True)
    psets = (
        df["pset"].astype("string").fillna("unknown").str.strip()
        if "pset" in df.columns
        else pd.Series("unknown", index=df.index, dtype="string")
    )

    cols: dict[str, list[Any]] = {
        "assay_record_id": [],
        "dataset_id": [],
        "pmid": [],
        "doi": [],
        "study_label": [],
        "source_accession": [],
        "source_file": [],
        "source_locator": [],
        "processing_pathway": [],
        "active_machinery": [],
        "absent_machinery": [],
        "mhc_construct": [],
        "mhc_construct_architecture": [],
        "grooves_on_same_chain": [],
        "peptide_covalently_tethered": [],
        "extraction_method": [],
        "organism_name": [],
        "source_organism": [],
        "mhc_species": [],
        "mhc_groove_species": [],
        "mhc_stalk_species": [],
        "b2m_species": [],
        "cell_line_name": [],
        "mhc_class": [],
        "mhc_allele_set": [],
        "contrast_group_id": [],
        "arm_id": [],
        "control_arm_id": [],
        "perturbation_target": [],
        "perturbation_mode": [],
        "peptide": [],
        "endpoint": [],
        "assay_method": [],
        "quant_value": [],
        "quant_raw": [],
        "quant_unit": [],
        "qualifier": [],
        "value_status": [],
        "display_enrichment_score": [],
        "enrichment_round": [],
        "acquisition_mode": [],
        "ms1_resolution_tier": [],
        "prep_protocol": [],
        "ms_id_evidence": [],
        "eligibility_status": [],
    }

    for allele, short_code, after_cols, before_cols in _HOLEC_2025_ALLELE_SPECS:
        if any(c not in df.columns for c in (*after_cols, *before_cols)):
            continue
        after_arr = pd.Series(0.0, index=df.index, dtype="float64")
        for c in after_cols:
            after_arr = after_arr + pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        before_arr = pd.Series(0.0, index=df.index, dtype="float64")
        for c in before_cols:
            before_arr = before_arr + pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        arm_id = f"sct_{short_code.lower()}_twist_ladder"
        seen_pep: set[str] = set()
        for pep, pset, a_val, b_val in zip(
            peps.tolist(),
            psets.tolist(),
            after_arr.tolist(),
            before_arr.tolist(),
        ):
            if pep in seen_pep or (a_val <= 0.0 and b_val <= 0.0):
                continue
            seen_pep.add(pep)
            if a_val > 0.0 and b_val > 0.0:
                enr = math.log2(a_val / b_val)
                q_val = enr
                v_status = "observed"
                qual = "="
            elif a_val == 0.0 and b_val > 0.0:
                enr = float("nan")
                q_val = float("nan")
                v_status = "below_lod"
                qual = ""
            else:
                enr = float("nan")
                q_val = float("nan")
                v_status = "missing"
                qual = ""
            cols["assay_record_id"].append(
                _deterministic_assay_record_id("holec_2025_sct_class1_yeast", (short_code, pep))
            )
            cols["dataset_id"].append("holec_2025_sct_class1_yeast")
            cols["pmid"].append(pmid)
            cols["doi"].append(doi)
            cols["study_label"].append(study_label)
            cols["source_accession"].append("PMC12663924")
            cols["source_file"].append(path.name)
            cols["source_locator"].append(f"twist_ladder:{short_code}:pset={pset}")
            cols["processing_pathway"].append("purified_mhc_binding")
            cols["active_machinery"].append(f"B2M;{allele}")
            cols["absent_machinery"].append("")
            cols["mhc_construct"].append("yeast_display_single_chain")
            cols["mhc_construct_architecture"].append("engineered_single_chain_trimer_class1")
            cols["grooves_on_same_chain"].append(True)
            cols["peptide_covalently_tethered"].append(True)
            cols["extraction_method"].append("purified_in_vitro")
            cols["organism_name"].append("Homo sapiens")
            cols["source_organism"].append("synthetic_library")
            cols["mhc_species"].append("Homo sapiens")
            cols["mhc_groove_species"].append("Homo sapiens")
            cols["mhc_stalk_species"].append("Homo sapiens")
            cols["b2m_species"].append("Homo sapiens")
            cols["cell_line_name"].append(_registry_display_host("holec_2025_sct_class1_yeast"))
            cols["mhc_class"].append("I")
            cols["mhc_allele_set"].append(allele)
            cols["contrast_group_id"].append("holec2025_sct_class1_12_alleles")
            cols["arm_id"].append(arm_id)
            cols["control_arm_id"].append("")
            cols["perturbation_target"].append(allele)
            cols["perturbation_mode"].append("allotype_variant")
            cols["peptide"].append(pep)
            cols["endpoint"].append("yeast_display_mhc_binding")
            cols["assay_method"].append("yeast_display_sct_class1_enrichment")
            cols["quant_value"].append(q_val)
            cols["quant_raw"].append(f"after={a_val:.6g};before={b_val:.6g};pset={pset}")
            cols["quant_unit"].append("log2_enrichment")
            cols["qualifier"].append(qual)
            cols["value_status"].append(v_status)
            cols["display_enrichment_score"].append(enr)
            cols["enrichment_round"].append(1)
            cols["acquisition_mode"].append("non_ms")
            cols["ms1_resolution_tier"].append("non_ms")
            cols["prep_protocol"].append("yeast_display_single_chain_trimer_class1_defined_library")
            cols["ms_id_evidence"].append("unreported")
            cols["eligibility_status"].append("admitted")

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


# ── #1143: Soh 2024 20S proteasome kinetics & ProteomeTools nontryptic MS1 ──

_SOH2024_SUBSTRATE_META: dict[str, tuple[str, str, str, float]] = {
    # context_key -> (source_organism, substrate_uniprot, default_instrument, substrate_conc_um)
    "aSPIRE_AnnexinA1": ("Homo sapiens", "P04083", "Q Exactive HF-X", 5.0),
    "aSPIRE_CaM": ("Homo sapiens", "", "Orbitrap Fusion", 5.0),
    "aSPIRE_FFH_12p5": ("Escherichia coli", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_FFH_25": ("Escherichia coli", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_FFH_6p25": ("Escherichia coli", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_H2A": ("Homo sapiens", "", "Orbitrap Fusion", 5.0),
    "aSPIRE_H2B": ("Homo sapiens", "", "Orbitrap Fusion", 5.0),
    "aSPIRE_H3": ("Homo sapiens", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_H4": ("Homo sapiens", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_IF2": ("Escherichia coli", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_IL37b": ("Homo sapiens", "Q9NZH6", "Q Exactive HF-X", 5.0),
    "aSPIRE_LEDGF": ("Homo sapiens", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_RF1": ("Escherichia coli", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_UBE2K": ("Homo sapiens", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_UBE2S": ("Homo sapiens", "", "Q Exactive HF-X", 5.0),
    "aSPIRE_aSyn": ("Homo sapiens", "P37840", "Q Exactive HF-X", 7.0),
    "aSPIRE_hTau": ("Homo sapiens", "P10636-8", "Q Exactive HF-X", 5.0),
}


def _classify_soh2024_splice_type(product_type: str, splice_raw: str) -> tuple[bool, str]:
    pt = product_type.strip().upper()
    if pt == "PCP":
        return False, "none"
    if pt != "PSP":
        return False, "unknown"
    tokens = {tok.strip().lower() for tok in splice_raw.split(";") if tok.strip()}
    has_cis = bool(tokens & {"cis", "revcis"})
    has_trans = "trans" in tokens
    if has_cis and not has_trans:
        return True, "cis"
    if has_trans and not has_cis:
        return True, "trans"
    return True, "unknown"


def _parse_soh2024_kinetics_csv(
    fh: io.TextIOBase,
    *,
    context_key: str,
    source_file: str,
    member_name: str,
    pmid: int,
    doi: str,
    study_label: str,
    instrument: str,
    source_organism: str,
    substrate_uniprot: str,
    cols: dict[str, list[Any]],
) -> None:
    import csv as _csv

    reader = _csv.DictReader(fh)
    is_rf1 = context_key == "aSPIRE_RF1"
    for row_idx, r in enumerate(reader, start=2):
        bio_rep = str(r.get("biological_replicate") or "").strip()
        times_raw = str(r.get("digestTimes") or "").strip()
        ints_raw = str(r.get("intensities") or "").strip()
        if not bio_rep or bio_rep == "NA" or not times_raw or times_raw == "NA":
            continue
        raw_pep = str(r.get("pepSeq") or "").strip().upper()
        if not raw_pep:
            continue
        sub_id = str(r.get("substrateID") or "").strip() or context_key.removeprefix("aSPIRE_")
        sub_seq = str(r.get("substrateSeq") or "").strip().upper()
        prod_type = str(r.get("productType") or "").strip()
        splice_raw = str(r.get("spliceType") or "").strip()
        positions_raw = str(r.get("positions") or "").strip()
        is_spliced, splice_type = _classify_soh2024_splice_type(prod_type, splice_raw)

        pep_out = raw_pep
        start_pos = -1
        end_pos = -1
        n_flank_15 = ""
        c_flank_15 = ""
        is_n_term: bool | Any = pd.NA
        is_c_term: bool | Any = pd.NA
        if not is_spliced and sub_seq and positions_raw and positions_raw != "NA":
            first_pos = positions_raw.split(";")[0]
            pos_parts = first_pos.split("_")
            if len(pos_parts) == 2 and pos_parts[0].isdigit() and pos_parts[1].isdigit():
                s_idx, e_idx = int(pos_parts[0]), int(pos_parts[1])
                if 1 <= s_idx <= e_idx <= len(sub_seq):
                    native_slice = sub_seq[s_idx - 1 : e_idx]
                    if native_slice.replace("I", "L") == raw_pep.replace("I", "L"):
                        pep_out = native_slice
                        start_pos = s_idx
                        end_pos = e_idx
                        n_flank_15 = sub_seq[max(0, s_idx - 16) : s_idx - 1]
                        c_flank_15 = sub_seq[e_idx : e_idx + 15]
                        is_n_term = s_idx == 1
                        is_c_term = e_idx == len(sub_seq)

        # Parse minimum q-value if available
        min_qval = float("nan")
        qvals_raw = str(r.get("qValues") or "").strip()
        if qvals_raw and qvals_raw != "NA":
            parsed_q = []
            for qtok in qvals_raw.split(";"):
                try:
                    qv = float(qtok.strip())
                    if math.isfinite(qv):
                        parsed_q.append(qv)
                except ValueError:
                    pass
            if parsed_q:
                min_qval = min(parsed_q)

        # Modifications summary (unique modified forms if any contain '[')
        mods_raw = str(r.get("modifications") or "").strip()
        mod_forms = sorted({m.strip() for m in mods_raw.split(";") if m.strip() and "[" in m})
        mod_str = ";".join(mod_forms[:5])

        time_toks = [t.strip() for t in times_raw.split(";")]
        int_toks = [v.strip() for v in ints_raw.split(";")]
        if len(time_toks) != len(int_toks):
            continue
        has_dup_times = len(time_toks) != len(set(time_toks))

        for slot_idx, (t_tok, v_tok) in enumerate(zip(time_toks, int_toks)):
            try:
                t_hours = float(t_tok)
            except ValueError:
                continue
            if not math.isfinite(t_hours) or t_hours < 0.0:
                continue
            t_min = t_hours * 60.0

            q_val = float("nan")
            v_status = "missing"
            qual = ""
            elig = "admitted"
            conflict_note = ""
            if v_tok in ("", "NA", "#N/A", "NaN", "nan"):
                v_status = "missing"
                elig = "postprocessing_missing"
            else:
                try:
                    num = float(v_tok)
                except ValueError:
                    v_status = "non_numeric"
                    elig = "non_numeric_value"
                else:
                    if not math.isfinite(num):
                        v_status = "non_numeric"
                        elig = "non_numeric_value"
                    elif t_hours == 0.0 and num == 0.0:
                        q_val = 0.0
                        v_status = "zero_reported"
                        qual = "="
                        elig = "postprocessing_forced_zero"
                    elif num > 0.0:
                        q_val = num
                        v_status = "observed"
                        qual = "="
                    else:
                        q_val = num
                        v_status = "zero_reported" if num == 0.0 else "failed_qc"
                        qual = "=" if num == 0.0 else ""

            if is_rf1 and bio_rep == "b1":
                elig = "rf1_b1_time_conflict"
                conflict_note = "RF1_b1_0h_raw_quantity_labeled_1h_in_source"
            elif has_dup_times:
                conflict_note = "repeated_source_time_slots"

            arm_id = f"{context_key}_{bio_rep}_t{t_tok}h"
            ctrl_arm_id = "" if t_hours == 0.0 else f"{context_key}_{bio_rep}_t0h"
            cols["assay_record_id"].append(
                _deterministic_assay_record_id(
                    "soh2024_digestion",
                    (context_key, bio_rep, pep_out, str(slot_idx), t_tok),
                )
            )
            cols["dataset_id"].append("soh2024_digestion")
            cols["pmid"].append(pmid)
            cols["doi"].append(doi)
            cols["study_label"].append(study_label)
            cols["source_accession"].append("MSV000092631;PXD044463")
            cols["source_file"].append(source_file)
            cols["source_locator"].append(f"{member_name}:row={row_idx}:slot={slot_idx}:t={t_tok}h")
            cols["processing_pathway"].append("cell_free_proteasome_digest")
            cols["active_machinery"].append("PSMB5;PSMB6;PSMB7")
            cols["absent_machinery"].append(
                "ERAP1;ERAP2;MHC;PSMB8;PSMB9;PSMB10;TAP1;TAP2;TAPBP;TAPBPL"
            )
            cols["mhc_construct"].append("none")
            cols["extraction_method"].append("purified_in_vitro")
            cols["organism_name"].append("Homo sapiens")
            cols["source_organism"].append(source_organism)
            cols["mhc_species"].append("")
            cols["mhc_class"].append("I")
            cols["mhc_allele_set"].append("")
            cols["contrast_group_id"].append(f"soh2024_{context_key}")
            cols["arm_id"].append(arm_id)
            cols["control_arm_id"].append(ctrl_arm_id)
            cols["perturbation_target"].append("")
            cols["perturbation_mode"].append("none")
            cols["enzyme_isoform"].append("c20S")
            cols["peptide"].append(pep_out)
            cols["peptide_modifications_raw"].append(mod_str)
            cols["substrate_sequence"].append(sub_seq)
            cols["substrate_uniprot"].append(substrate_uniprot)
            cols["substrate_id"].append(sub_id)
            cols["start_pos"].append(start_pos)
            cols["end_pos"].append(end_pos)
            cols["n_flank_15"].append(n_flank_15)
            cols["c_flank_15"].append(c_flank_15)
            cols["is_substrate_n_term"].append(is_n_term)
            cols["is_substrate_c_term"].append(is_c_term)
            cols["is_spliced"].append(is_spliced)
            cols["splice_type"].append(splice_type)
            cols["temperature_c"].append(37.0)
            cols["ph"].append(7.2)
            cols["incubation_time_min"].append(t_min)
            cols["instrument"].append(instrument)
            cols["acquisition_mode"].append("dda_lfq")
            cols["ms1_resolution_tier"].append("high_res")
            cols["prep_protocol"].append("purified_human_hela_20s_proteasome_timecourse_aspire")
            cols["search_engine"].append("Mascot+inSPIRE1.5+aSPIRE")
            cols["ms_id_evidence"].append("msms")
            cols["endpoint"].append("proteasome_cleavage")
            cols["assay_method"].append("cell_free_20s_proteasome_aspire_kinetics")
            cols["quant_value"].append(q_val)
            cols["quant_raw"].append(v_tok)
            cols["quant_unit"].append("peak_area")
            cols["qualifier"].append(qual)
            cols["value_status"].append(v_status)
            cols["adj_pvalue"].append(min_qval)
            cols["replicate_id"].append(bio_rep)
            cols["eligibility_status"].append(elig)
            cols["source_conflict_note"].append(conflict_note)


def parse_soh2024_digestion(source_path: str | Path) -> pd.DataFrame:
    """Parse Soh et al. 2024 (PMID 38326304, MSV000092631) purified 20S proteasome kinetics (#1143).

    Accepts either ``aSPIRE_outputs_zip.zip`` directly or a directory containing
    ``aSPIRE_outputs_zip.zip`` (or unpacked ``*_finalKinetics.csv`` files for tests).
    Reads all ``*_finalKinetics.csv`` tables in pure Python without invoking R, restores
    exact native ``I``/``L`` residues from ``substrateSeq`` on 100% of PCP products,
    slices true 15-aa flanks, tags spliced PSP products explicitly, and preserves
    ``postprocessing_forced_zero``, ``postprocessing_missing``, and RF1 ``b1`` time-conflict
    caveats transparently.
    """
    path = Path(source_path)
    reg = load_processing_assays_registry().get("soh2024_digestion", {})
    pmid = int(reg.get("pmid", 38326304))
    doi = str(reg.get("doi") or "10.1038/s41467-024-45339-3")
    study_label = str(
        reg.get("study_label")
        or "Soh et al. 2024 — Human 20S proteasome time-course digests of 15 recombinant substrates (aSPIRE)"
    )

    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "assay_record_id",
            "dataset_id",
            "pmid",
            "doi",
            "study_label",
            "source_accession",
            "source_file",
            "source_locator",
            "processing_pathway",
            "active_machinery",
            "absent_machinery",
            "mhc_construct",
            "extraction_method",
            "organism_name",
            "source_organism",
            "mhc_species",
            "mhc_class",
            "mhc_allele_set",
            "contrast_group_id",
            "arm_id",
            "control_arm_id",
            "perturbation_target",
            "perturbation_mode",
            "enzyme_isoform",
            "peptide",
            "peptide_modifications_raw",
            "substrate_sequence",
            "substrate_uniprot",
            "substrate_id",
            "start_pos",
            "end_pos",
            "n_flank_15",
            "c_flank_15",
            "is_substrate_n_term",
            "is_substrate_c_term",
            "is_spliced",
            "splice_type",
            "temperature_c",
            "ph",
            "incubation_time_min",
            "instrument",
            "acquisition_mode",
            "ms1_resolution_tier",
            "prep_protocol",
            "search_engine",
            "ms_id_evidence",
            "endpoint",
            "assay_method",
            "quant_value",
            "quant_raw",
            "quant_unit",
            "qualifier",
            "value_status",
            "adj_pvalue",
            "replicate_id",
            "eligibility_status",
            "source_conflict_note",
        )
    }

    zip_file = path / "aSPIRE_outputs_zip.zip" if path.is_dir() else path
    if zip_file.is_file() and zipfile.is_zipfile(zip_file):
        with zipfile.ZipFile(zip_file) as outer:
            inner_zips = sorted(
                n for n in outer.namelist() if n.endswith(".zip") and not n.startswith("__MACOSX")
            )
            for iz in inner_zips:
                ctx_key = Path(iz).stem
                src_org, sub_up, inst, _ = _SOH2024_SUBSTRATE_META.get(
                    ctx_key, ("Homo sapiens", "", "Q Exactive HF-X", 5.0)
                )
                with zipfile.ZipFile(io.BytesIO(outer.read(iz))) as inner:
                    for fk in sorted(inner.namelist()):
                        if not fk.endswith("finalKinetics.csv") or fk.startswith("__MACOSX"):
                            continue
                        with inner.open(fk) as raw_fh:
                            _parse_soh2024_kinetics_csv(
                                io.TextIOWrapper(raw_fh, encoding="utf-8-sig"),
                                context_key=ctx_key,
                                source_file=zip_file.name,
                                member_name=f"{Path(iz).name}:{fk}",
                                pmid=pmid,
                                doi=doi,
                                study_label=study_label,
                                instrument=inst,
                                source_organism=src_org,
                                substrate_uniprot=sub_up,
                                cols=cols,
                            )
    elif path.is_dir():
        for csv_path in sorted(path.rglob("*finalKinetics.csv")):
            ctx_key = csv_path.parent.name
            if ctx_key not in _SOH2024_SUBSTRATE_META:
                stem = csv_path.stem.replace("_finalKinetics", "")
                ctx_key = f"aSPIRE_{stem}"
            src_org, sub_up, inst, _ = _SOH2024_SUBSTRATE_META.get(
                ctx_key, ("Homo sapiens", "", "Q Exactive HF-X", 5.0)
            )
            with csv_path.open("r", encoding="utf-8-sig") as fh:
                _parse_soh2024_kinetics_csv(
                    fh,
                    context_key=ctx_key,
                    source_file=csv_path.name,
                    member_name=csv_path.name,
                    pmid=pmid,
                    doi=doi,
                    study_label=study_label,
                    instrument=inst,
                    source_organism=src_org,
                    substrate_uniprot=sub_up,
                    cols=cols,
                )
    else:
        raise FileNotFoundError(f"Soh 2024 aSPIRE_outputs_zip.zip not found: {source_path}")

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


_PROTEOMETOOLS_MAPPING_SHEETS: dict[str, tuple[int, str]] = {
    "HLA Class I": (168689, "I"),
    "HLA Class II": (73465, "II"),
    "AspN": (31745, ""),
    "LysN": (31436, ""),
}


def parse_proteometools_ms1(source_dir: str | Path) -> pd.DataFrame:
    """Parse ProteomeTools nontryptic synthetic HLA-I/II MS1 panel (PMID 34099720, PXD021013) (#1143).

    Reads staged pool directories under ``<source_dir>/pools/<pool_name>/`` containing
    MaxQuant ``peptides.txt`` (plus optional ``modificationSpecificPeptides.txt`` and
    ``summary.txt``) and cross-references ``41467_2021_23713_MOESM4_ESM.xlsx`` when present
    to label intended unmodified ``PEP < 0.01`` synthetic peptides (``admitted``),
    modified/high-PEP intended peptides (``intended_modified_or_high_pep``), off-planned
    identifications (``off_planned_identification``), and planned-but-unobserved peptides
    (``planned_unobserved_synthesis_or_ms``, ``value_status='missing'`` — never fabricating
    detector zeros).
    """
    import csv as _csv

    root = Path(source_dir)
    reg = load_processing_assays_registry().get("proteometools_ms1", {})
    pmid = int(reg.get("pmid", 34099720))
    doi = str(reg.get("doi") or "10.1038/s41467-021-23713-9")
    study_label = str(
        reg.get("study_label")
        or "Wilhelm / Zolg et al. 2021 — ProteomeTools nontryptic synthetic HLA-I/II MS1 panel (PXD021013)"
    )

    pools_root = root / "pools"
    if not pools_root.is_dir():
        raise FileNotFoundError(f"ProteomeTools staged pools directory not found: {pools_root}")
    pool_dirs = sorted(
        p for p in pools_root.iterdir() if p.is_dir() and (p / "peptides.txt").is_file()
    )
    if not pool_dirs:
        raise FileNotFoundError(f"No pool peptides.txt files found under: {pools_root}")
    staged_pool_names = {p.name for p in pool_dirs}

    # Build pool -> library_origin from registry metadata and/or planned-peptides workbook.
    pool_meta: dict[str, tuple[str, str]] = {}
    for spec in reg.get("source_assets") or ():
        pname = str(spec.get("pool_name") or "").strip()
        if pname:
            pool_meta[pname] = (
                str(spec.get("library_origin") or "").strip(),
                str(spec.get("c_term_aa") or "").strip(),
            )

    planned_by_pool: dict[str, set[str]] = {}
    planned_xlsx = root / "41467_2021_23713_MOESM4_ESM.xlsx"
    if planned_xlsx.is_file():
        import openpyxl

        wb = openpyxl.load_workbook(planned_xlsx, read_only=True, data_only=True)
        try:
            for sname, (max_r, _cls) in _PROTEOMETOOLS_MAPPING_SHEETS.items():
                if sname not in wb.sheetnames:
                    continue
                ws = wb[sname]
                it = ws.iter_rows(
                    max_row=min(ws.max_row or max_r, max_r), max_col=2, values_only=True
                )
                next(it, None)
                for pool_val, seq_val in it:
                    if not pool_val or not seq_val:
                        continue
                    p_str = str(pool_val).strip()
                    if p_str not in staged_pool_names:
                        continue
                    s_str = str(seq_val).strip().upper()
                    if s_str:
                        planned_by_pool.setdefault(p_str, set()).add(s_str)
                        if p_str not in pool_meta:
                            pool_meta[p_str] = (sname, s_str[-1])
        finally:
            wb.close()

    caveat_note = (
        "crude_synthesis_unresolved_200_vs_500fmol_load_and_single_cterm_per_pool;"
        "unobserved_planned_confounds_synthesis_handling_and_ms"
    )
    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "assay_record_id",
            "dataset_id",
            "pmid",
            "doi",
            "study_label",
            "source_accession",
            "source_file",
            "source_locator",
            "processing_pathway",
            "active_machinery",
            "absent_machinery",
            "mhc_construct",
            "extraction_method",
            "organism_name",
            "source_organism",
            "mhc_species",
            "mhc_class",
            "mhc_allele_set",
            "contrast_group_id",
            "arm_id",
            "control_arm_id",
            "perturbation_target",
            "perturbation_mode",
            "peptide",
            "peptide_modifications_raw",
            "instrument",
            "acquisition_mode",
            "ms1_resolution_tier",
            "prep_protocol",
            "search_engine",
            "ms_id_evidence",
            "endpoint",
            "assay_method",
            "quant_value",
            "quant_raw",
            "quant_unit",
            "qualifier",
            "value_status",
            "adj_pvalue",
            "replicate_id",
            "eligibility_status",
            "source_conflict_note",
        )
    }

    for pdir in pool_dirs:
        pool_name = pdir.name
        lib_origin, cterm_aa = pool_meta.get(pool_name, ("", ""))
        if not lib_origin:
            if pool_name.startswith("TUM_HLA2_"):
                lib_origin = "HLA Class II"
            elif pool_name.startswith("TUM_HLA_"):
                lib_origin = "HLA Class I"
            elif pool_name.startswith("TUM_aspn_"):
                lib_origin = "AspN"
            elif pool_name.startswith("TUM_lysn_"):
                lib_origin = "LysN"
            else:
                lib_origin = "unknown"
        mhc_cls = _PROTEOMETOOLS_MAPPING_SHEETS.get(lib_origin, (0, ""))[1]
        lib_slug = re.sub(r"[^a-z0-9]+", "_", lib_origin.lower()).strip("_") or "unknown"
        planned_set = planned_by_pool.get(pool_name, set())
        has_planned = bool(planned_set)

        # Read modificationSpecificPeptides.txt for unmodified-form gating when available.
        mods_by_pep: dict[str, set[str]] = {}
        msp_path = pdir / "modificationSpecificPeptides.txt"
        if msp_path.is_file():
            with msp_path.open("r", encoding="utf-8-sig", newline="") as mfh:
                for mr in _csv.DictReader(mfh, delimiter="\t"):
                    if mr.get("Reverse") == "+" or mr.get("Potential contaminant") == "+":
                        continue
                    mseq = str(mr.get("Sequence") or "").strip().upper()
                    mmod = str(mr.get("Modifications") or "").strip()
                    if mseq:
                        mods_by_pep.setdefault(mseq, set()).add(mmod or "Unmodified")

        src_rel = f"pools/{pool_name}/peptides.txt"
        seen_observed: set[str] = set()
        with (pdir / "peptides.txt").open("r", encoding="utf-8-sig", newline="") as pfh:
            for row_idx, pr in enumerate(_csv.DictReader(pfh, delimiter="\t"), start=2):
                if pr.get("Reverse") == "+" or pr.get("Potential contaminant") == "+":
                    continue
                pep = str(pr.get("Sequence") or "").strip().upper()
                if not pep or pep in seen_observed:
                    continue
                seen_observed.add(pep)

                raw_int = str(pr.get("Intensity") or "").strip()
                raw_pep_score = str(pr.get("PEP") or "").strip()
                q_val = float("nan")
                v_status = "missing"
                qual = ""
                if raw_int:
                    try:
                        num = float(raw_int)
                    except ValueError:
                        v_status = "non_numeric"
                    else:
                        if math.isfinite(num):
                            q_val = num
                            v_status = "observed" if num > 0.0 else "zero_reported"
                            qual = "="
                pep_score = float("nan")
                if raw_pep_score:
                    try:
                        ps = float(raw_pep_score)
                        if math.isfinite(ps):
                            pep_score = ps
                    except ValueError:
                        pass

                mod_set = mods_by_pep.get(pep, set())
                is_unmod_only = (not mod_set) or (mod_set == {"Unmodified"})
                mod_str = ";".join(sorted(m for m in mod_set if m != "Unmodified"))
                in_planned = (not has_planned) or (pep in planned_set)
                if not in_planned:
                    elig = "off_planned_identification"
                elif (
                    v_status == "observed"
                    and math.isfinite(pep_score)
                    and 0.0 <= pep_score < 0.01
                    and is_unmod_only
                ):
                    elig = "admitted"
                else:
                    elig = "intended_modified_or_high_pep"

                cols["assay_record_id"].append(
                    _deterministic_assay_record_id("proteometools_ms1", (pool_name, pep))
                )
                cols["dataset_id"].append("proteometools_ms1")
                cols["pmid"].append(pmid)
                cols["doi"].append(doi)
                cols["study_label"].append(study_label)
                cols["source_accession"].append("PXD021013;PMC8184761")
                cols["source_file"].append(src_rel)
                cols["source_locator"].append(
                    f"{pool_name}:peptides.txt:row={row_idx}:lib={lib_slug}"
                    + (f":cterm={cterm_aa}" if cterm_aa else "")
                )
                cols["processing_pathway"].append("synthetic_ms_library")
                cols["active_machinery"].append("")
                cols["absent_machinery"].append(
                    "ERAP1;ERAP2;HLA-DM;HLA-DOA;HLA-DOB;MHC;PSMB5;PSMB6;PSMB7;"
                    "PSMB8;PSMB9;PSMB10;TAP1;TAP2;TAPBP;TAPBPL"
                )
                cols["mhc_construct"].append("none")
                cols["extraction_method"].append("synthetic_pool")
                cols["organism_name"].append("Homo sapiens")
                cols["source_organism"].append("synthetic_library")
                cols["mhc_species"].append("")
                cols["mhc_class"].append(mhc_cls)
                cols["mhc_allele_set"].append("")
                cols["contrast_group_id"].append(f"pxd021013_{lib_slug}")
                cols["arm_id"].append(pool_name)
                cols["control_arm_id"].append("")
                cols["perturbation_target"].append("")
                cols["perturbation_mode"].append("none")
                cols["peptide"].append(pep)
                cols["peptide_modifications_raw"].append(mod_str)
                cols["instrument"].append("Orbitrap Fusion Lumos")
                cols["acquisition_mode"].append("dda_lfq")
                cols["ms1_resolution_tier"].append("high_res")
                cols["prep_protocol"].append("synthetic_peptide_pool_crude_200_or_500fmol_lcms1")
                cols["search_engine"].append("MaxQuant")
                cols["ms_id_evidence"].append("msms")
                cols["endpoint"].append("synthetic_ms1_response")
                cols["assay_method"].append("synthetic_peptide_pool_dda_ms1")
                cols["quant_value"].append(q_val)
                cols["quant_raw"].append(raw_int)
                cols["quant_unit"].append("peak_intensity")
                cols["qualifier"].append(qual)
                cols["value_status"].append(v_status)
                cols["adj_pvalue"].append(pep_score)
                cols["replicate_id"].append("R1")
                cols["eligibility_status"].append(elig)
                cols["source_conflict_note"].append(caveat_note)

        # Record planned-but-unobserved intended peptides honestly (value_status='missing', never 0).
        for missing_pep in sorted(planned_set - seen_observed):
            cols["assay_record_id"].append(
                _deterministic_assay_record_id("proteometools_ms1", (pool_name, missing_pep))
            )
            cols["dataset_id"].append("proteometools_ms1")
            cols["pmid"].append(pmid)
            cols["doi"].append(doi)
            cols["study_label"].append(study_label)
            cols["source_accession"].append("PXD021013;PMC8184761")
            cols["source_file"].append("41467_2021_23713_MOESM4_ESM.xlsx")
            cols["source_locator"].append(
                f"{pool_name}:planned_unobserved:lib={lib_slug}"
                + (f":cterm={cterm_aa}" if cterm_aa else "")
            )
            cols["processing_pathway"].append("synthetic_ms_library")
            cols["active_machinery"].append("")
            cols["absent_machinery"].append(
                "ERAP1;ERAP2;HLA-DM;HLA-DOA;HLA-DOB;MHC;PSMB5;PSMB6;PSMB7;"
                "PSMB8;PSMB9;PSMB10;TAP1;TAP2;TAPBP;TAPBPL"
            )
            cols["mhc_construct"].append("none")
            cols["extraction_method"].append("synthetic_pool")
            cols["organism_name"].append("Homo sapiens")
            cols["source_organism"].append("synthetic_library")
            cols["mhc_species"].append("")
            cols["mhc_class"].append(mhc_cls)
            cols["mhc_allele_set"].append("")
            cols["contrast_group_id"].append(f"pxd021013_{lib_slug}")
            cols["arm_id"].append(pool_name)
            cols["control_arm_id"].append("")
            cols["perturbation_target"].append("")
            cols["perturbation_mode"].append("none")
            cols["peptide"].append(missing_pep)
            cols["peptide_modifications_raw"].append("")
            cols["instrument"].append("Orbitrap Fusion Lumos")
            cols["acquisition_mode"].append("dda_lfq")
            cols["ms1_resolution_tier"].append("high_res")
            cols["prep_protocol"].append("synthetic_peptide_pool_crude_200_or_500fmol_lcms1")
            cols["search_engine"].append("MaxQuant")
            cols["ms_id_evidence"].append("unreported")
            cols["endpoint"].append("synthetic_ms1_response")
            cols["assay_method"].append("synthetic_peptide_pool_dda_ms1")
            cols["quant_value"].append(float("nan"))
            cols["quant_raw"].append("")
            cols["quant_unit"].append("peak_intensity")
            cols["qualifier"].append("")
            cols["value_status"].append("missing")
            cols["adj_pvalue"].append(float("nan"))
            cols["replicate_id"].append("R1")
            cols["eligibility_status"].append("planned_unobserved_synthesis_or_ms")
            cols["source_conflict_note"].append(caveat_note)

    return _finalize_processing_assays_frame(pd.DataFrame(cols))


_RPLD_MOD_RE = re.compile(r"\([^)]*\)")
_RPLD_NON_AA_RE = re.compile(r"[^A-Z]")


def parse_wang_2024_bat_mhci_rpld(source_dir: str | Path) -> pd.DataFrame:
    """Parse Wang et al. 2024 (PMID 38755285) Bat MHC-I in-vitro RPLD-MS CSVs (#980)."""
    root = Path(source_dir)
    reg = load_processing_assays_registry().get("wang_2024_bat_mhci_rpld", {})
    pmid = int(reg.get("pmid", 38755285))
    doi = str(reg.get("doi") or "10.1038/s42003-024-06292-5")
    study_label = str(
        reg.get("study_label")
        or "Wang 2024 — Bat MHC-I (Ptal-N*01:01, Mylu-B*67:01 WT & ΔMQQPW) in-vitro RPLD-MS"
    )
    specs = (
        (
            "Ptal-N-0101.csv",
            "PXD046952",
            "Pteropus alecto",
            "Ptal-N*01:01",
            "wang_2024_bat_rpld_ptal",
            "ptal_n0101_wt",
            "",
            "",
            "none",
        ),
        (
            "Mylu-B-67.csv",
            "PXD047090",
            "Myotis lucifugus",
            "MyotisLucifugus-B*67:01",
            "wang_2024_bat_rpld_mylu_mqqpw",
            "mylu_b67_01_wt",
            "",
            "Mylu-B*67:01_MQQPW_insertion",
            "none",
        ),
        (
            "Mylu-B-67-MQQPW.csv",
            "PXD047017",
            "Myotis lucifugus",
            "MyotisLucifugus-B*67:01",
            "wang_2024_bat_rpld_mylu_mqqpw",
            "mylu_b67_01_dmqqpw",
            "mylu_b67_01_wt",
            "Mylu-B*67:01_MQQPW_insertion",
            "loss_of_function",
        ),
    )

    parts: list[pd.DataFrame] = []
    for fname, acc, species, allele, cg_id, arm_id, ctrl_arm, ptarget, pmode in specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        raw = pd.read_csv(fpath)
        if raw.empty:
            continue
        alc = pd.to_numeric(raw["ALC (%)"], errors="coerce")
        keep = alc.notna() & (alc >= 50.0)
        raw = raw.loc[keep].reset_index(drop=True)
        alc = alc.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        pep_raw = raw["Peptide"].astype("string").fillna("").str.strip()
        peps = (
            pep_raw.str.replace(_RPLD_MOD_RE, "", regex=True)
            .str.upper()
            .str.replace(_RPLD_NON_AA_RE, "", regex=True)
        )
        valid = peps.str.len() >= 5
        raw = raw.loc[valid].reset_index(drop=True)
        alc = alc.loc[valid].reset_index(drop=True)
        peps = peps.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        area = pd.to_numeric(raw["Area"], errors="coerce").astype("float64")
        val_status = pd.Series("observed", index=raw.index, dtype="string")
        val_status = val_status.where(area.notna(), "missing")
        val_status = val_status.where(~area.eq(0.0), "zero_reported")
        ptms = raw["PTM"].astype("string").fillna("").str.strip()
        scans = raw["Scan"].astype("string").fillna("").str.strip()
        rt_s = raw["RT"].astype("string").fillna("").str.strip()
        z_s = raw["z"].astype("string").fillna("").str.strip()
        row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype("string")
        conflict_note = (
            "CID de novo MS cannot resolve isobaric Ile/Leu residues; ΔMQQPW arm deletes "
            "bat-specific 5-aa alpha-1 insertion relative to WT MyotisLucifugus-B*67:01; "
            "refolded with shared Pteropus alecto B2M (XP_006920478.1 / PDB 8HSM chain B)."
            if arm_id == "mylu_b67_01_dmqqpw"
            else (
                "CID de novo MS cannot resolve isobaric Ile/Leu residues; ALC >= 50% filter "
                "applied; refolded with shared Pteropus alecto B2M (XP_006920478.1 / PDB 8HSM chain B)."
                if species == "Myotis lucifugus"
                else "CID de novo MS cannot resolve isobaric Ile/Leu residues; ALC >= 50% filter applied."
            )
        )
        parts.append(
            pd.DataFrame(
                {
                    "assay_record_id": f"pa:wang_2024_bat_mhci_rpld:{arm_id}:" + row_idx,
                    "dataset_id": "wang_2024_bat_mhci_rpld",
                    "pmid": pmid,
                    "doi": doi,
                    "study_label": study_label,
                    "source_accession": acc,
                    "source_file": fname,
                    "source_locator": "row="
                    + row_idx
                    + ";scan="
                    + scans
                    + ";alc="
                    + alc.astype("string")
                    + ";rt="
                    + rt_s
                    + ";z="
                    + z_s,
                    "processing_pathway": "purified_mhc_binding",
                    "active_machinery": f"B2M;{allele}",
                    "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                    "mhc_construct": "soluble_recombinant",
                    "mhc_construct_architecture": "native_class1_heavy_b2m",
                    "extraction_method": "purified_in_vitro",
                    "organism_name": species,
                    "source_organism": "synthetic_random_library",
                    "mhc_species": species,
                    "mhc_groove_species": species,
                    "mhc_stalk_species": species,
                    "b2m_species": "Pteropus alecto",
                    "mhc_class": "I",
                    "mhc_allele_set": allele,
                    "contrast_group_id": cg_id,
                    "arm_id": arm_id,
                    "control_arm_id": ctrl_arm,
                    "perturbation_target": ptarget,
                    "perturbation_mode": pmode,
                    "peptide": peps,
                    "peptide_modifications_raw": ptms,
                    "instrument": "Orbitrap",
                    "acquisition_mode": "DDA",
                    "ms1_resolution_tier": "high_res",
                    "prep_protocol": "in_vitro_refolding_random_peptide_library_acid_elution",
                    "search_engine": "PEAKS De Novo",
                    "ms_id_evidence": "msms",
                    "endpoint": "mhc_capture_intensity",
                    "assay_method": "rpld_ms_de_novo",
                    "quant_value": area,
                    "quant_raw": raw["Area"].astype("string").fillna(""),
                    "quant_unit": "peak_area",
                    "qualifier": np.where(area.notna(), "=", ""),
                    "value_status": val_status,
                    "eligibility_status": "admitted",
                    "source_conflict_note": conflict_note,
                }
            )
        )

    if not parts:
        raise FileNotFoundError(f"No Wang 2024 bat RPLD-MS CSVs found in {root}")
    return _finalize_processing_assays_frame(pd.concat(parts, ignore_index=True))


def parse_wei_2021_swine_sla1_rpld(source_dir: str | Path) -> pd.DataFrame:
    """Parse Wei et al. 2021 (PMID 33717070, PXD019523) Swine SLA-I RPLD-MS workbooks (#980)."""
    import openpyxl

    root = Path(source_dir)
    reg = load_processing_assays_registry().get("wei_2021_swine_sla1_rpld", {})
    pmid = int(reg.get("pmid", 33717070))
    doi = str(reg.get("doi") or "10.3389/fimmu.2021.592447")
    study_label = str(
        reg.get("study_label")
        or "Wei 2021 — Swine SLA-1*04:01 / SLA-1*13:01 WT & pocket-mutant (R156A, F99Y) RPLD-MS"
    )
    specs = (
        (
            "SLA-1-0401.xlsx",
            "SLA-1*04:01",
            "wei_2021_sla1_0401_r156a",
            "sla_1_04_01_wt",
            "",
            "SLA-1*04:01_R156A",
            "none",
        ),
        (
            "SLA-1-0401R156A.xlsx",
            "SLA-1*04:01 R156A mutant",
            "wei_2021_sla1_0401_r156a",
            "sla_1_04_01_r156a",
            "sla_1_04_01_wt",
            "SLA-1*04:01_R156A",
            "allotype_variant",
        ),
        (
            "SLA-1-1301.xlsx",
            "SLA-1*13:01",
            "wei_2021_sla1_1301_f99y",
            "sla_1_13_01_wt",
            "",
            "SLA-1*13:01_F99Y",
            "none",
        ),
        (
            "SLA-1-1301F99Y.xlsx",
            "SLA-1*13:01 F99Y mutant",
            "wei_2021_sla1_1301_f99y",
            "sla_1_13_01_f99y",
            "sla_1_13_01_wt",
            "SLA-1*13:01_F99Y",
            "allotype_variant",
        ),
    )

    parts: list[pd.DataFrame] = []
    for fname, allele, cg_id, arm_id, ctrl_arm, ptarget, pmode in specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        wb = openpyxl.load_workbook(fpath, read_only=True)
        try:
            sheet_name = wb.sheetnames[0]
        finally:
            wb.close()
        raw = pd.read_excel(fpath, sheet_name=sheet_name)
        if raw.empty:
            continue

        scores = pd.to_numeric(raw["Denovo Score"], errors="coerce").astype("float64")
        keep = scores.notna() & (scores >= 50.0)
        raw = raw.loc[keep].reset_index(drop=True)
        scores = scores.loc[keep].reset_index(drop=True)
        if raw.empty:
            continue

        pep_raw = raw["Peptide"].astype("string").fillna("").str.strip()
        peps = (
            pep_raw.str.replace(_RPLD_MOD_RE, "", regex=True)
            .str.upper()
            .str.replace(_RPLD_NON_AA_RE, "", regex=True)
        )
        valid = peps.str.len() >= 5
        raw = raw.loc[valid].reset_index(drop=True)
        scores = scores.loc[valid].reset_index(drop=True)
        peps = peps.loc[valid].reset_index(drop=True)
        if raw.empty:
            continue

        ptms = raw["PTM"].astype("string").fillna("").str.strip()
        scans = raw["Scan"].astype("string").fillna("").str.strip()
        rt_s = raw["RT"].astype("string").fillna("").str.strip()
        z_s = raw["z"].astype("string").fillna("").str.strip()
        row_idx = pd.Series(np.arange(1, len(raw) + 1), index=raw.index).astype("string")
        parts.append(
            pd.DataFrame(
                {
                    "assay_record_id": f"pa:wei_2021_swine_sla1_rpld:{arm_id}:" + row_idx,
                    "dataset_id": "wei_2021_swine_sla1_rpld",
                    "pmid": pmid,
                    "doi": doi,
                    "study_label": study_label,
                    "source_accession": "PXD019523",
                    "source_file": fname,
                    "source_locator": f"{sheet_name}:row="
                    + row_idx
                    + ";scan="
                    + scans
                    + ";rt="
                    + rt_s
                    + ";z="
                    + z_s,
                    "processing_pathway": "purified_mhc_binding",
                    "active_machinery": "B2M;SLA-1",
                    "absent_machinery": "ERAP1;ERAP2;TAP1;TAP2;TAPBP;proteasome",
                    "mhc_construct": "soluble_recombinant",
                    "mhc_construct_architecture": "native_class1_heavy_b2m",
                    "extraction_method": "purified_in_vitro",
                    "organism_name": "Sus scrofa",
                    "source_organism": "synthetic_random_library",
                    "mhc_species": "Sus scrofa",
                    "mhc_groove_species": "Sus scrofa",
                    "mhc_stalk_species": "Sus scrofa",
                    "b2m_species": "Sus scrofa",
                    "mhc_class": "I",
                    "mhc_allele_set": allele,
                    "contrast_group_id": cg_id,
                    "arm_id": arm_id,
                    "control_arm_id": ctrl_arm,
                    "perturbation_target": ptarget,
                    "perturbation_mode": pmode,
                    "peptide": peps,
                    "peptide_modifications_raw": ptms,
                    "instrument": "Orbitrap",
                    "acquisition_mode": "DDA",
                    "ms1_resolution_tier": "high_res",
                    "prep_protocol": "in_vitro_refolding_random_peptide_library_acid_elution",
                    "search_engine": "PEAKS De Novo",
                    "ms_id_evidence": "msms",
                    "endpoint": "mhc_capture_detection",
                    "assay_method": "rpld_ms_de_novo",
                    "quant_value": scores,
                    "quant_raw": raw["Denovo Score"].astype("string").fillna(""),
                    "quant_unit": "percent",
                    "qualifier": "=",
                    "value_status": "observed",
                    "eligibility_status": "admitted",
                    "source_conflict_note": (
                        "HCD de novo MS cannot resolve isobaric Ile/Leu residues; "
                        "Denovo Score >= 50% filter applied."
                    ),
                }
            )
        )

    if not parts:
        raise FileNotFoundError(f"No Wei 2021 swine SLA-I RPLD-MS workbooks found in {root}")
    return _finalize_processing_assays_frame(pd.concat(parts, ignore_index=True))


# ── #1710: Direct i20S/c20S proteasome, ERAP1/ERAP2/IRAP, and murine TAP ──────

_WINTER_2017_SEARCH_RE = re.compile(
    r"^(?P<file_id>T\d+-\d+)_(?P<cond>PA28|i20S-\d+-\d+|c20S-\d+-\d+)_(?P<time>\d+)$"
)


def parse_winter_2017_proteasome_mhc_cleavage(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Winter 2017 (PMID 29182146, PMC5705213) Fig 4 human i20S vs c20S cleavage (#1710).

    Reads ``elife-27364-fig4-data1-v1.xlsx`` (``MHC Library FASTA``, ``Peptide Report 1``,
    and ``Peptide Report 2``), deduplicates the shared PA28 no-enzyme control runs that
    appear in both report sheets, restores exact 1-based substrate coordinates and 15-mer
    flanks directly against the 95-peptide MHC-I precursor FASTA, flags cleaved fragments
    observed in PA28 no-enzyme controls (``nec_background_present``), and links matched
    ``i20S`` vs ``c20S`` time-point arms.
    """
    import openpyxl

    path = Path(xlsx_path)
    reg = load_processing_assays_registry().get("winter_2017_proteasome_mhc_cleavage", {})
    pmid = int(reg.get("pmid", 29182146))
    doi = str(reg.get("doi") or "10.7554/eLife.27364")
    study_label = str(
        reg.get("study_label")
        or "Winter 2017 — Purified human i20S vs c20S (+PA28-alpha) MHC-I precursor library cleavage"
    )
    conflict_note = (
        "MHC-I precursor 15-mers carry D-Arg at C-terminal position 15 (Fmoc-D-Arg-Wang resin) "
        "and positions 1-14 natural L-amino acids (positions 1-7 = MHC-I C-term, 8-14 = "
        "downstream parent flank); 20S proteasomes activated with PA28-alpha (PSME1) in 20 mM "
        "Tris-HCl pH 8.0, 0.5 mM EDTA at 37 C (PMC5705213 Methods). Cleaved fragments also "
        "detected in PA28-only No-Enzyme Controls are tagged 'nec_background_present' (#1710)."
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if "MHC Library FASTA" not in wb.sheetnames:
            raise ValueError(f"{path.name} missing required 'MHC Library FASTA' sheet")
        fasta: dict[str, str] = {}
        cur_id: str | None = None
        for r in wb["MHC Library FASTA"].iter_rows(values_only=True):
            token = str(r[0] or "").strip() if r else ""
            if not token:
                continue
            if token.startswith(">"):
                cur_id = token[1:].split("|", 1)[0].strip()
            elif cur_id:
                fasta[cur_id] = fasta.get(cur_id, "") + _INVITROSPI_NON_AA_RE.sub("", token.upper())
        if not fasta:
            raise ValueError(f"{path.name} 'MHC Library FASTA' contained no sequences")

        # Aggregate PSMs across Peptide Report 1 and Peptide Report 2 (skipping duplicated PA28 in Report 2).
        # Key: (acc, enz, rep_id, time_min, db_pep, mod_raw) -> [n_psms, best_score, best_expect, rt_sum, n_rt, sheet_tag]
        agg: dict[tuple[str, str, str, int, str, str], list[Any]] = {}
        nec_cleaved_pairs: set[tuple[str, str]] = set()
        seen_runs: set[str] = set()

        for sname in ("Peptide Report 1", "Peptide Report 2"):
            if sname not in wb.sheetnames:
                continue
            ws = wb[sname]
            block_cols: list[tuple[int, str, str, str, int]] = []
            for r in ws.iter_rows(values_only=True):
                if not block_cols:
                    if r and r[0] is None and len(r) > 12 and r[2] is not None and "/" in str(r[2]):
                        parsed_blocks: list[tuple[int, str, str, str, int]] = []
                        for col_start in range(2, len(r), 10):
                            raw_hdr = r[col_start]
                            if raw_hdr is None:
                                continue
                            run_tok = str(raw_hdr).strip().split("/")[-1]
                            m = _WINTER_2017_SEARCH_RE.match(run_tok)
                            if not m:
                                continue
                            if run_tok in seen_runs:
                                continue
                            seen_runs.add(run_tok)
                            cond = m.group("cond")
                            t_min = int(m.group("time"))
                            if cond == "PA28":
                                enz, rep_id = "NEC_PA28", "1"
                            elif cond.startswith("i20S-"):
                                enz, rep_id = "i20S", cond[len("i20S-") :]
                            elif cond.startswith("c20S-"):
                                enz, rep_id = "c20S", cond[len("c20S-") :]
                            else:
                                continue
                            parsed_blocks.append((col_start, run_tok, enz, rep_id, t_min))
                        block_cols = parsed_blocks
                    continue
                if not r or len(r) < 2:
                    continue
                acc = str(r[1] or "").strip()
                if not acc or acc == "Acc #" or acc not in fasta:
                    continue
                sub_seq = fasta[acc]
                for col_start, run_tok, enz, rep_id, t_min in block_cols:
                    if col_start + 9 >= len(r):
                        continue
                    raw_db_pep = r[col_start + 3]
                    if not raw_db_pep:
                        continue
                    db_pep = _INVITROSPI_NON_AA_RE.sub("", str(raw_db_pep).strip().upper())
                    if not db_pep:
                        continue
                    raw_mod_pep = str(r[col_start + 4] or "").strip()
                    mod_raw = "" if raw_mod_pep.upper() == db_pep else raw_mod_pep
                    raw_rt = r[col_start + 7]
                    raw_score = r[col_start + 8]
                    raw_expect = r[col_start + 9]
                    rt_val = (
                        float(raw_rt)
                        if isinstance(raw_rt, (int, float)) and math.isfinite(float(raw_rt))
                        else math.nan
                    )
                    score_val = (
                        float(raw_score)
                        if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score))
                        else math.nan
                    )
                    expect_val = (
                        float(raw_expect)
                        if isinstance(raw_expect, (int, float)) and math.isfinite(float(raw_expect))
                        else math.nan
                    )
                    if enz == "NEC_PA28" and db_pep != sub_seq:
                        nec_cleaved_pairs.add((acc, db_pep))
                    key = (acc, enz, rep_id, t_min, db_pep, mod_raw)
                    slot = agg.get(key)
                    if slot is None:
                        agg[key] = [
                            1,
                            score_val,
                            expect_val,
                            0.0 if math.isnan(rt_val) else rt_val,
                            0 if math.isnan(rt_val) else 1,
                            run_tok,
                        ]
                    else:
                        slot[0] += 1
                        if not math.isnan(score_val) and (
                            math.isnan(slot[1]) or score_val > slot[1]
                        ):
                            slot[1] = score_val
                        if not math.isnan(expect_val) and (
                            math.isnan(slot[2]) or expect_val < slot[2]
                        ):
                            slot[2] = expect_val
                        if not math.isnan(rt_val):
                            slot[3] += rt_val
                            slot[4] += 1
    finally:
        wb.close()

    if not agg:
        return empty_processing_assays_frame()

    c20s_times = {t_min for (_a, enz, _r, t_min, _p, _m) in agg if enz == "c20S"}
    rows: list[dict[str, Any]] = []
    for (acc, enz, rep_id, t_min, db_pep, mod_raw), (
        n_psms,
        best_score,
        best_expect,
        rt_sum,
        n_rt,
        run_tok,
    ) in sorted(agg.items()):
        sub_seq = fasta[acc]
        pos0 = sub_seq.find(db_pep)
        if pos0 >= 0:
            s_pos: Any = pos0 + 1
            e_pos: Any = pos0 + len(db_pep)
            n_flank = sub_seq[max(0, pos0 - 15) : pos0]
            c_flank = sub_seq[e_pos : e_pos + 15]
            is_n_term: Any = s_pos == 1
            is_c_term: Any = e_pos == len(sub_seq)
        else:
            s_pos, e_pos = pd.NA, pd.NA
            n_flank, c_flank = "", ""
            is_n_term, is_c_term = pd.NA, pd.NA

        is_intact = db_pep == sub_seq
        if enz == "i20S":
            act_mach = "PSMB8;PSMB9;PSMB10;PSME1;proteasome"
            abs_mach = "B2M;ERAP1;ERAP2;MHC;PSMB5;PSMB6;PSMB7;TAP1;TAP2;TAPBP"
            arm_id = f"winter2017_i20s_{t_min}m"
            ctrl_arm = f"winter2017_c20s_{t_min}m" if t_min in c20s_times else ""
            pert_target = "PSMB8;PSMB9;PSMB10"
            pert_mode = "allotype_variant"
        elif enz == "c20S":
            act_mach = "PSMB5;PSMB6;PSMB7;PSME1;proteasome"
            abs_mach = "B2M;ERAP1;ERAP2;MHC;PSMB8;PSMB9;PSMB10;TAP1;TAP2;TAPBP"
            arm_id = f"winter2017_c20s_{t_min}m"
            ctrl_arm = ""
            pert_target = ""
            pert_mode = "none"
        else:
            act_mach = "PSME1"
            abs_mach = "B2M;ERAP1;ERAP2;MHC;PSMB5;PSMB6;PSMB7;PSMB8;PSMB9;PSMB10;TAP1;TAP2;TAPBP;proteasome"
            arm_id = f"winter2017_nec_pa28_{t_min}m"
            ctrl_arm = ""
            pert_target = ""
            pert_mode = "none"

        if is_intact:
            elig = "uncleaved_intact_precursor"
        elif enz == "NEC_PA28":
            elig = "negative_control_no_enzyme"
        elif (acc, db_pep) in nec_cleaved_pairs:
            elig = "nec_background_present"
        else:
            elig = "admitted"

        mean_rt = (rt_sum / n_rt) if n_rt > 0 else math.nan
        score_txt = f"{best_score:.2f}" if not math.isnan(best_score) else "na"
        expect_txt = f"{best_expect:.3g}" if not math.isnan(best_expect) else "na"
        rt_txt = f"{mean_rt:.2f}" if not math.isnan(mean_rt) else "na"
        rid = _deterministic_assay_record_id(
            "winter_2017_proteasome_mhc_cleavage", (acc, enz, rep_id, t_min, db_pep, mod_raw)
        )
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "winter_2017_proteasome_mhc_cleavage",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": "PMC5705213",
                "source_file": path.name,
                "source_locator": (
                    f"run={run_tok};substrate={acc};best_score={score_txt};"
                    f"best_expect={expect_txt};mean_rt_min={rt_txt}"
                ),
                "processing_pathway": "cell_free_proteasome_digest",
                "active_machinery": act_mach,
                "absent_machinery": abs_mach,
                "mhc_construct": "none",
                "extraction_method": "purified_in_vitro",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "",
                "mhc_class": "I",
                "contrast_group_id": f"winter2017_mhc_cleavage_{t_min}m",
                "arm_id": arm_id,
                "control_arm_id": ctrl_arm,
                "perturbation_target": pert_target,
                "perturbation_mode": pert_mode,
                "enzyme_isoform": enz,
                "peptide": db_pep,
                "precursor_sequence": sub_seq,
                "peptide_modifications_raw": mod_raw,
                "substrate_sequence": sub_seq,
                "substrate_id": acc,
                "start_pos": s_pos,
                "end_pos": e_pos,
                "n_flank_15": n_flank,
                "c_flank_15": c_flank,
                "is_substrate_n_term": is_n_term,
                "is_substrate_c_term": is_c_term,
                "is_spliced": False,
                "splice_type": "none",
                "temperature_c": 37.0,
                "ph": 8.0,
                "incubation_time_min": float(t_min),
                "instrument": "LTQ Orbitrap",
                "acquisition_mode": "DDA",
                "ms1_resolution_tier": "high_res",
                "prep_protocol": "enzymatic_digest",
                "ip_antibody": "none",
                "search_engine": "Protein Prospector",
                "ms_id_evidence": "msms",
                "endpoint": "proteasome_cleavage",
                "assay_method": "purified_20s_pa28_mhc_precursor_digest",
                "quant_value": float(n_psms),
                "quant_raw": str(n_psms),
                "quant_unit": "psm_count",
                "qualifier": "=",
                "value_status": "observed",
                "replicate_id": rep_id,
                "eligibility_status": elig,
                "source_conflict_note": conflict_note,
            }
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_STAMATAKIS_P0DTC2_15MER_ENDS: frozenset[int] = frozenset(range(15, 1273, 4)) | {1273}
_P0DTC2_POS_RE = re.compile(r"P0DTC2\s*\[(\d+)-(\d+)\]")


def _stamatakis_p0dtc2_coordinates(
    seq: str, start_pos: int | None, end_pos: int | None, p0dtc2_seq: str
) -> tuple[Any, Any, str, str, Any, Any, str]:
    """Derive P0DTC2 coordinates, 15-aa flanks, and on-grid 15-mer precursor sequence (#1710)."""
    if (
        p0dtc2_seq
        and start_pos is not None
        and end_pos is not None
        and 1 <= start_pos <= end_pos <= len(p0dtc2_seq)
        and p0dtc2_seq[start_pos - 1 : end_pos] == seq
    ):
        n_flank = p0dtc2_seq[max(0, start_pos - 16) : start_pos - 1]
        c_flank = p0dtc2_seq[end_pos : end_pos + 15]
        is_n = start_pos == 1
        is_c = end_pos == len(p0dtc2_seq)
        prec = ""
        if len(seq) <= 15 and end_pos in _STAMATAKIS_P0DTC2_15MER_ENDS and end_pos >= 15:
            prec = p0dtc2_seq[end_pos - 15 : end_pos]
        return start_pos, end_pos, n_flank, c_flank, is_n, is_c, prec
    return pd.NA, pd.NA, "", "", pd.NA, pd.NA, ""


def _parse_stamatakis_2021_workbook(
    xlsx_path: Path,
    *,
    cond_slug: str,
    enzyme_conc_nm: float,
    reg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Parse one Stamatakis 2021 Proteome Discoverer PeptideGroups workbook (100 nM or 300 nM)."""
    import openpyxl

    pmid = int(reg.get("pmid", 34688668))
    doi = str(reg.get("doi") or "10.1016/j.jbc.2021.101329")
    study_label = str(
        reg.get("study_label")
        or "Stamatakis 2021 — Purified human ERAP1 allotypes (Hap1-Hap10) SARS-CoV-2 Spike 15-mer library"
    )
    p0_seq = str(reg.get("substrate_sequence") or "").strip().upper()
    conc_um = enzyme_conc_nm * 1e-3
    conc_raw = f"{int(enzyme_conc_nm)}"
    cg_id = f"stamatakis2021_erap1_{cond_slug}"
    ctrl_arm_id = f"stamatakis2021_{cond_slug}_no_enzyme_control"

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        header = [str(c or "").strip() for c in next(it, ())]
        if not header:
            return []
        h_idx = {h: i for i, h in enumerate(header)}
        seq_col = h_idx.get("Sequence")
        if seq_col is None:
            raise ValueError(f"{xlsx_path.name} missing 'Sequence' column")
        mod_col = h_idx.get("Modifications")
        pos_col = h_idx.get("Positions in Master Proteins")
        conf_col = h_idx.get("Confidence")
        rt_col = h_idx.get("Top Apex RT [min]")
        qval_col = h_idx.get("Qvality q-value")

        # Map grouped abundance, ratio, adj p-value, and Found-in-Sample columns per arm token.
        # mmc1 (100 nM) uses tokens 'Control', '1'..'10'; mmc2 (300 nM) uses 'Buffer', 'Hap1'..'Hap10'.
        arm_specs: list[dict[str, Any]] = []
        for col_i, col_name in enumerate(header):
            if not col_name.startswith("Abundances (Grouped):"):
                continue
            raw_tok = col_name.split(":", 1)[1].strip()
            low_tok = raw_tok.lower()
            is_ctrl = low_tok in {"control", "buffer"}
            if is_ctrl:
                hap_num: int | None = None
                arm_id = ctrl_arm_id
                isoform = "no_enzyme_control"
            else:
                m_hap = re.match(r"^(?:hap)?(\d+)$", low_tok)
                if not m_hap:
                    continue
                hap_num = int(m_hap.group(1))
                arm_id = f"stamatakis2021_{cond_slug}_erap1_hap{hap_num}"
                isoform = f"ERAP1_Hap{hap_num}"
            ratio_col = None
            padj_col = None
            if not is_ctrl:
                for cand_ctrl in ("Control", "Buffer"):
                    r_name = f"Abundance Ratio: ({raw_tok}) / ({cand_ctrl})"
                    p_name = f"Abundance Ratio Adj. P-Value: ({raw_tok}) / ({cand_ctrl})"
                    if r_name in h_idx:
                        ratio_col = h_idx[r_name]
                    if p_name in h_idx:
                        padj_col = h_idx[p_name]
            found_cols = [
                j
                for j, cname in enumerate(header)
                if cname.startswith("Found in Sample:") and f", {raw_tok}, " in cname
            ]
            arm_specs.append(
                {
                    "raw_tok": raw_tok,
                    "is_ctrl": is_ctrl,
                    "hap_num": hap_num,
                    "arm_id": arm_id,
                    "isoform": isoform,
                    "abund_col": col_i,
                    "ratio_col": ratio_col,
                    "padj_col": padj_col,
                    "found_cols": found_cols,
                }
            )

        for r_idx, row in enumerate(it, start=2):
            if not row or seq_col >= len(row) or not row[seq_col]:
                continue
            seq = _INVITROSPI_NON_AA_RE.sub("", str(row[seq_col]).strip().upper())
            if not seq:
                continue
            mod_raw = (
                str(row[mod_col] or "").strip()
                if mod_col is not None and mod_col < len(row)
                else ""
            )
            pos_txt = (
                str(row[pos_col] or "").strip()
                if pos_col is not None and pos_col < len(row)
                else ""
            )
            conf_txt = (
                str(row[conf_col] or "").strip()
                if conf_col is not None and conf_col < len(row)
                else ""
            )
            rt_val = (
                row[rt_col]
                if rt_col is not None
                and rt_col < len(row)
                and isinstance(row[rt_col], (int, float))
                else None
            )
            qval_txt = (
                f"{float(row[qval_col]):.3g}"
                if qval_col is not None
                and qval_col < len(row)
                and isinstance(row[qval_col], (int, float))
                else "na"
            )
            m_pos = _P0DTC2_POS_RE.search(pos_txt)
            s_in = int(m_pos.group(1)) if m_pos else None
            e_in = int(m_pos.group(2)) if m_pos else None
            s_pos, e_pos, n_flank, c_flank, is_n, is_c, prec_seq = _stamatakis_p0dtc2_coordinates(
                seq, s_in, e_in, p0_seq
            )
            grid_tag = "on_grid" if prec_seq else "off_grid"
            rt_txt = f"{float(rt_val):.2f}" if rt_val is not None else "na"

            for spec in arm_specs:
                abund_raw = row[spec["abund_col"]] if spec["abund_col"] < len(row) else None
                if (
                    isinstance(abund_raw, (int, float))
                    and math.isfinite(float(abund_raw))
                    and float(abund_raw) > 0.0
                ):
                    q_val = float(abund_raw)
                    q_raw = f"{q_val:.6g}"
                    v_status = "observed"
                    qual = "="
                else:
                    q_val = math.nan
                    q_raw = "" if abund_raw is None else str(abund_raw).strip()
                    v_status = "missing"
                    qual = ""

                log2_fc = math.nan
                if spec["ratio_col"] is not None and spec["ratio_col"] < len(row):
                    rv = row[spec["ratio_col"]]
                    if isinstance(rv, (int, float)) and math.isfinite(float(rv)) and float(rv) > 0:
                        log2_fc = math.log2(float(rv))
                padj = math.nan
                if spec["padj_col"] is not None and spec["padj_col"] < len(row):
                    pv = row[spec["padj_col"]]
                    if isinstance(pv, (int, float)) and math.isfinite(float(pv)):
                        padj = min(max(float(pv), 0.0), 1.0)

                found_states = [
                    str(row[fc] or "").strip() for fc in spec["found_cols"] if fc < len(row)
                ]
                n_high = sum(1 for st in found_states if st == "High")
                n_peak = sum(1 for st in found_states if st == "Peak Found")
                if n_high > 0:
                    ms_ev = "msms"
                elif n_peak > 0:
                    ms_ev = "match_between_runs"
                else:
                    ms_ev = "unreported"

                is_ctrl = bool(spec["is_ctrl"])
                if v_status != "observed":
                    elig = "retained_non_observed"
                elif is_ctrl:
                    elig = "negative_control_no_enzyme"
                else:
                    elig = "admitted"

                rid = _deterministic_assay_record_id(
                    "stamatakis_2021_erap1_allotypes",
                    (xlsx_path.name, r_idx, seq, mod_raw, spec["arm_id"]),
                )
                rows.append(
                    {
                        "assay_record_id": rid,
                        "dataset_id": "stamatakis_2021_erap1_allotypes",
                        "pmid": pmid,
                        "doi": doi,
                        "study_label": study_label,
                        "source_accession": "PMC8530767;PXD027006",
                        "source_file": xlsx_path.name,
                        "source_locator": (
                            f"PeptideGroups!R{r_idx};arm={spec['raw_tok']};conc={conc_raw}nM;"
                            f"grid={grid_tag};conf={conf_txt};qval={qval_txt};rt_min={rt_txt};"
                            f"reps_msms={n_high}/{len(found_states)};reps_mbr={n_peak}"
                        ),
                        "processing_pathway": "cell_free_erap_digest",
                        "active_machinery": "" if is_ctrl else "ERAP1",
                        "absent_machinery": (
                            "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome"
                            if is_ctrl
                            else "B2M;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome"
                        ),
                        "mhc_construct": "none",
                        "extraction_method": "purified_in_vitro",
                        "organism_name": "Homo sapiens",
                        "source_organism": "Severe acute respiratory syndrome coronavirus 2",
                        "mhc_species": "",
                        "mhc_class": "I",
                        "contrast_group_id": cg_id,
                        "arm_id": spec["arm_id"],
                        "control_arm_id": "" if is_ctrl else ctrl_arm_id,
                        "perturbation_target": "" if is_ctrl else "ERAP1",
                        "perturbation_mode": "none" if is_ctrl else "allotype_variant",
                        "analyte_concentration_um": 0.0 if is_ctrl else conc_um,
                        "analyte_concentration_raw": "0" if is_ctrl else conc_raw,
                        "analyte_concentration_unit_raw": "nM",
                        "enzyme_isoform": spec["isoform"],
                        "peptide": seq,
                        "precursor_sequence": prec_seq,
                        "peptide_modifications_raw": mod_raw,
                        "substrate_sequence": p0_seq,
                        "substrate_uniprot": "P0DTC2",
                        "substrate_id": "P0DTC2",
                        "start_pos": s_pos,
                        "end_pos": e_pos,
                        "n_flank_15": n_flank,
                        "c_flank_15": c_flank,
                        "is_substrate_n_term": is_n,
                        "is_substrate_c_term": is_c,
                        "is_spliced": False,
                        "splice_type": "none",
                        "temperature_c": 37.0,
                        "ph": 7.0,
                        "incubation_time_min": 120.0,
                        "instrument": "Q Exactive HF-X",
                        "acquisition_mode": "dda_lfq",
                        "ms1_resolution_tier": "high_res",
                        "prep_protocol": "enzymatic_digest",
                        "ip_antibody": "none",
                        "search_engine": "Proteome Discoverer;Sequest HT",
                        "ms_id_evidence": ms_ev,
                        "endpoint": "erap_endpoint_fraction",
                        "assay_method": "purified_erap1_allotype_library_lcms_lfq",
                        "quant_value": q_val,
                        "quant_raw": q_raw,
                        "quant_unit": "peak_area",
                        "qualifier": qual,
                        "value_status": v_status,
                        "log2_fc_vs_control": log2_fc,
                        "adj_pvalue": padj,
                        "replicate_id": "grouped_n3",
                        "eligibility_status": elig,
                        "source_conflict_note": (
                            "315-peptide SARS-CoV-2 Spike (P0DTC2) synthetic 15-mer pool (48 uM) "
                            "trimmed in 10 mM Hepes pH 7.0, 150 mM NaCl (37 C, 120 min, n=3); "
                            "No-Enzyme Control/Buffer arms retain minor synthesis-error <15-mers "
                            "explicitly as negative_control_no_enzyme (#1710)."
                        ),
                    }
                )
    finally:
        wb.close()
    return rows


def parse_stamatakis_2021_erap1_allotypes(source_dir: str | Path) -> pd.DataFrame:
    """Parse Stamatakis 2021 (PMID 34688668, PXD027006) ERAP1 Hap1-Hap10 workbooks (#1710)."""
    root = Path(source_dir)
    reg = load_processing_assays_registry().get("stamatakis_2021_erap1_allotypes", {})
    rows: list[dict[str, Any]] = []
    specs = (
        ("stamatakis2021_mmc1.xlsx", "low_100nm", 100.0),
        ("stamatakis2021_mmc2.xlsx", "high_300nm", 300.0),
    )
    found_any = False
    for fname, cond_slug, conc_nm in specs:
        fpath = root / fname
        if not fpath.is_file():
            continue
        found_any = True
        rows.extend(
            _parse_stamatakis_2021_workbook(
                fpath, cond_slug=cond_slug, enzyme_conc_nm=conc_nm, reg=reg
            )
        )
    if not found_any:
        raise FileNotFoundError(
            f"No Stamatakis 2021 ERAP1 workbooks (stamatakis2021_mmc1/mmc2.xlsx) found in {root}"
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_STAMATAKIS_2020_ARM_SPECS: tuple[tuple[str, str, str, str, str, str, tuple[str, ...]], ...] = (
    # (arm_key, arm_id, isoform, active_machinery, absent_machinery, pert_target, experiment_names)
    (
        "Neg_Control",
        "stamatakis2020_no_enzyme_control",
        "no_enzyme_control",
        "",
        "B2M;ERAP1;ERAP2;LNPEP;MHC;TAP1;TAP2;TAPBP;proteasome",
        "",
        ("Neg_Control_1_1", "Neg_Control_1_2", "Neg_Control_2", "Neg_Control_3"),
    ),
    (
        "ERAP1",
        "stamatakis2020_erap1",
        "ERAP1",
        "ERAP1",
        "B2M;ERAP2;LNPEP;MHC;TAP1;TAP2;TAPBP;proteasome",
        "ERAP1",
        ("ERAP1_1", "ERAP1_2", "ERAP1_3"),
    ),
    (
        "ERAP2",
        "stamatakis2020_erap2",
        "ERAP2",
        "ERAP2",
        "B2M;ERAP1;LNPEP;MHC;TAP1;TAP2;TAPBP;proteasome",
        "ERAP2",
        ("ERAP2_1", "ERAP2_2", "ERAP2_3"),
    ),
    (
        "ERAP1_ERAP2",
        "stamatakis2020_erap1_erap2",
        "ERAP1+ERAP2",
        "ERAP1;ERAP2",
        "B2M;LNPEP;MHC;TAP1;TAP2;TAPBP;proteasome",
        "ERAP1;ERAP2",
        ("ERAP1_ERAP2_1", "ERAP1_ERAP2_2", "ERAP1_ERAP2_3"),
    ),
    (
        "IRAP",
        "stamatakis2020_irap",
        "IRAP",
        "LNPEP",
        "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome",
        "LNPEP",
        ("IRAP_1", "IRAP_2", "IRAP_3"),
    ),
)


def parse_stamatakis_2020_erap1_erap2_irap(source_dir: str | Path) -> pd.DataFrame:
    """Parse Stamatakis 2020 (PMID 32931291, PXD019901) ERAP1/ERAP2/ERAP1+2/IRAP MaxQuant table (#1710)."""
    root = Path(source_dir)
    pep_path = root / "txt" / "peptides.txt"
    if not pep_path.is_file():
        pep_path = root / "peptides.txt"
    if not pep_path.is_file():
        raise FileNotFoundError(f"PXD019901 peptides.txt not found under {root}")

    reg = load_processing_assays_registry().get("stamatakis_2020_erap1_erap2_irap", {})
    pmid = int(reg.get("pmid", 32931291))
    doi = str(reg.get("doi") or "10.1021/acs.jproteome.0c00457")
    study_label = str(
        reg.get("study_label")
        or "Stamatakis 2020 — Purified human ERAP1, ERAP2, ERAP1+ERAP2, and IRAP Spike 15-mer library"
    )
    p0_seq = str(reg.get("substrate_sequence") or "").strip().upper()

    # Optional modification lookup from txt/modificationSpecificPeptides.txt
    mods_by_seq: dict[str, set[str]] = {}
    msp_path = root / "txt" / "modificationSpecificPeptides.txt"
    if not msp_path.is_file():
        msp_path = root / "modificationSpecificPeptides.txt"
    if msp_path.is_file():
        with msp_path.open("r", encoding="utf-8", errors="replace") as fh:
            m_hdr = fh.readline().rstrip("\r\n").split("\t")
            m_idx = {c: i for i, c in enumerate(m_hdr)}
            ms_i = m_idx.get("Sequence")
            mm_i = m_idx.get("Modifications")
            if ms_i is not None and mm_i is not None:
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if ms_i >= len(parts) or mm_i >= len(parts):
                        continue
                    s_val = _INVITROSPI_NON_AA_RE.sub("", parts[ms_i].strip().upper())
                    m_val = parts[mm_i].strip()
                    if s_val and m_val and m_val != "Unmodified":
                        mods_by_seq.setdefault(s_val, set()).add(m_val)

    raw = pd.read_csv(pep_path, sep="\t", dtype=str, keep_default_na=False, low_memory=False)
    if raw.empty:
        return empty_processing_assays_frame()

    ctrl_arm_id = "stamatakis2020_no_enzyme_control"
    rows: list[dict[str, Any]] = []
    src_rel = "txt/peptides.txt"

    for r_idx, rec in enumerate(raw.to_dict("records"), start=2):
        seq = _INVITROSPI_NON_AA_RE.sub("", str(rec.get("Sequence") or "").strip().upper())
        if not seq:
            continue
        prot = str(rec.get("Proteins") or "").strip()
        is_rev = str(rec.get("Reverse") or "").strip() == "+"
        is_cont = str(rec.get("Potential contaminant") or "").strip() == "+"
        is_target = (prot == "P0DTC2") and (not is_rev) and (not is_cont)

        s_raw = str(rec.get("Start position") or "").strip()
        e_raw = str(rec.get("End position") or "").strip()
        s_in = int(s_raw) if s_raw.isdigit() else None
        e_in = int(e_raw) if e_raw.isdigit() else None
        if is_target:
            s_pos, e_pos, n_flank, c_flank, is_n, is_c, prec_seq = _stamatakis_p0dtc2_coordinates(
                seq, s_in, e_in, p0_seq
            )
        else:
            s_pos, e_pos, n_flank, c_flank, is_n, is_c, prec_seq = (
                pd.NA,
                pd.NA,
                "",
                "",
                pd.NA,
                pd.NA,
                "",
            )
        mod_str = ";".join(sorted(mods_by_seq.get(seq, ())))
        pep_score_raw = str(rec.get("PEP") or "").strip()
        try:
            pep_pval = float(pep_score_raw)
            if not math.isfinite(pep_pval):
                pep_pval = math.nan
            else:
                pep_pval = min(max(pep_pval, 0.0), 1.0)
        except ValueError:
            pep_pval = math.nan
        score_txt = str(rec.get("Score") or "").strip() or "na"

        # Compute mean positive LFQ per arm for paired log2_fc_vs_control
        arm_means: dict[str, float] = {}
        for arm_key, _aid, _iso, _act, _abs, _pt, exp_names in _STAMATAKIS_2020_ARM_SPECS:
            pos_vals: list[float] = []
            for exp in exp_names:
                lfq_col = f"LFQ intensity {exp}"
                raw_v = str(rec.get(lfq_col) or "").strip()
                if raw_v:
                    try:
                        fv = float(raw_v)
                        if math.isfinite(fv) and fv > 0.0:
                            pos_vals.append(fv)
                    except ValueError:
                        pass
            if pos_vals:
                arm_means[arm_key] = sum(pos_vals) / len(pos_vals)
        ctrl_mean = arm_means.get("Neg_Control", math.nan)

        for (
            arm_key,
            arm_id,
            isoform,
            act_mach,
            abs_mach,
            pert_target,
            exp_names,
        ) in _STAMATAKIS_2020_ARM_SPECS:
            is_ctrl = arm_key == "Neg_Control"
            arm_mean = arm_means.get(arm_key, math.nan)
            log2_fc = (
                math.log2(arm_mean / ctrl_mean)
                if (
                    not is_ctrl
                    and not math.isnan(arm_mean)
                    and not math.isnan(ctrl_mean)
                    and ctrl_mean > 0.0
                )
                else math.nan
            )
            for exp in exp_names:
                lfq_col = f"LFQ intensity {exp}"
                int_col = f"Intensity {exp}"
                exp_cnt_col = f"Experiment {exp}"
                if lfq_col not in rec and int_col not in rec:
                    continue
                raw_lfq = str(rec.get(lfq_col) or "").strip()
                raw_int = str(rec.get(int_col) or "").strip()
                raw_cnt = str(rec.get(exp_cnt_col) or "").strip()
                q_val = math.nan
                try:
                    fv = float(raw_lfq) if raw_lfq else 0.0
                    if math.isfinite(fv) and fv > 0.0:
                        q_val = fv
                except ValueError:
                    q_val = math.nan

                if not math.isnan(q_val):
                    v_status = "observed"
                    qual = "="
                    try:
                        msms_cnt = int(float(raw_cnt)) if raw_cnt else 0
                    except ValueError:
                        msms_cnt = 0
                    ms_ev = "msms" if msms_cnt > 0 else "match_between_runs"
                else:
                    v_status = "missing"
                    qual = ""
                    ms_ev = "unreported"

                if not is_target:
                    elig = "contaminant_or_decoy_excluded"
                elif v_status != "observed":
                    elig = "retained_non_observed"
                elif is_ctrl:
                    elig = "negative_control_no_enzyme"
                else:
                    elig = "admitted"

                rep_id = exp[len(arm_key) + 1 :] if exp.startswith(f"{arm_key}_") else exp
                rid = _deterministic_assay_record_id(
                    "stamatakis_2020_erap1_erap2_irap", (r_idx, seq, exp)
                )
                rows.append(
                    {
                        "assay_record_id": rid,
                        "dataset_id": "stamatakis_2020_erap1_erap2_irap",
                        "pmid": pmid,
                        "doi": doi,
                        "study_label": study_label,
                        "source_accession": "PXD019901",
                        "source_file": src_rel,
                        "source_locator": (
                            f"txt/peptides.txt:row={r_idx};exp={exp};protein={prot};"
                            f"raw_intensity={raw_int or '0'};msms_count={raw_cnt or '0'};"
                            f"score={score_txt};grid={'on_grid' if prec_seq else 'off_grid'}"
                        ),
                        "processing_pathway": "cell_free_erap_digest",
                        "active_machinery": act_mach,
                        "absent_machinery": abs_mach,
                        "mhc_construct": "none",
                        "extraction_method": "purified_in_vitro",
                        "organism_name": "Homo sapiens",
                        "source_organism": (
                            "Severe acute respiratory syndrome coronavirus 2" if is_target else ""
                        ),
                        "mhc_species": "",
                        "mhc_class": "I",
                        "contrast_group_id": "stamatakis2020_aminopeptidase_panel_50nm",
                        "arm_id": arm_id,
                        "control_arm_id": "" if is_ctrl else ctrl_arm_id,
                        "perturbation_target": pert_target,
                        "perturbation_mode": "none" if is_ctrl else "absent_vs_present",
                        "analyte_concentration_um": 0.0 if is_ctrl else 0.05,
                        "analyte_concentration_raw": "0" if is_ctrl else "50",
                        "analyte_concentration_unit_raw": "nM",
                        "enzyme_isoform": isoform,
                        "peptide": seq,
                        "precursor_sequence": prec_seq,
                        "peptide_modifications_raw": mod_str,
                        "substrate_sequence": p0_seq if is_target else "",
                        "substrate_uniprot": "P0DTC2" if is_target else "",
                        "substrate_id": prot or "P0DTC2",
                        "start_pos": s_pos,
                        "end_pos": e_pos,
                        "n_flank_15": n_flank,
                        "c_flank_15": c_flank,
                        "is_substrate_n_term": is_n,
                        "is_substrate_c_term": is_c,
                        "is_spliced": False,
                        "splice_type": "none",
                        "temperature_c": 37.0,
                        "ph": 7.0,
                        "incubation_time_min": 120.0,
                        "instrument": "Q Exactive HF-X",
                        "acquisition_mode": "dda_lfq",
                        "ms1_resolution_tier": "high_res",
                        "prep_protocol": "enzymatic_digest",
                        "ip_antibody": "none",
                        "search_engine": "MaxQuant",
                        "ms_id_evidence": ms_ev,
                        "endpoint": "erap_endpoint_fraction",
                        "assay_method": "purified_aminopeptidase_library_lcms_lfq",
                        "quant_value": q_val,
                        "quant_raw": raw_lfq,
                        "quant_unit": "lfq_intensity",
                        "qualifier": qual,
                        "value_status": v_status,
                        "log2_fc_vs_control": log2_fc,
                        "adj_pvalue": pep_pval,
                        "replicate_id": rep_id,
                        "eligibility_status": elig,
                        "source_conflict_note": (
                            "315-peptide SARS-CoV-2 Spike (P0DTC2) synthetic 15-mer pool (48 uM) "
                            "digested with 50 nM ERAP1, ERAP2, ERAP1+ERAP2, or IRAP (LNPEP) in "
                            "10 mM Hepes pH 7.0, 100 mM NaCl (37 C, 120 min, PRIDE PXD019901); "
                            "MaxQuant 0 LFQ intensities represent undetected features (missing/NaN) "
                            "and 37 contaminant rows are excluded (#1710)."
                        ),
                    }
                )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


def _read_xls_first_sheet_biff8(path: Path) -> list[list[object]]:
    """Zero-dependency pure-Python OLE2/BIFF8 reader for the first worksheet of a legacy ``.xls`` file."""
    data = path.read_bytes()
    if data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError(f"{path.name} is not an OLE2 BIFF8 .xls workbook")
    sec_shift = struct.unpack_from("<H", data, 30)[0]
    sec_size = 1 << sec_shift
    dir_start = struct.unpack_from("<i", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    difat_start = struct.unpack_from("<i", data, 68)[0]
    fat_sectors = [s for s in struct.unpack_from("<109i", data, 76) if s >= 0]
    cur = difat_start
    while cur >= 0:
        off = (cur + 1) * sec_size
        vals = struct.unpack_from(f"<{sec_size // 4}i", data, off)
        fat_sectors.extend(s for s in vals[:-1] if s >= 0)
        cur = vals[-1]
    fat: list[int] = []
    for s in fat_sectors:
        off = (s + 1) * sec_size
        fat.extend(struct.unpack_from(f"<{sec_size // 4}i", data, off))

    def _read_stream(start_sec: int, size: int | None = None) -> bytes:
        chunks: list[bytes] = []
        s_cur = start_sec
        while 0 <= s_cur < len(fat):
            off = (s_cur + 1) * sec_size
            chunks.append(data[off : off + sec_size])
            s_cur = fat[s_cur]
        raw_bytes = b"".join(chunks)
        return raw_bytes if size is None else raw_bytes[:size]

    dir_bytes = _read_stream(dir_start)
    wb_stream = b""
    for pos in range(0, len(dir_bytes), 128):
        entry = dir_bytes[pos : pos + 128]
        if len(entry) < 128:
            break
        name_len = struct.unpack_from("<H", entry, 64)[0]
        if name_len < 2 or name_len > 64:
            continue
        name = entry[: name_len - 2].decode("utf-16le", errors="ignore")
        if name.lower() in {"workbook", "book"}:
            s_sec = struct.unpack_from("<i", entry, 116)[0]
            s_size = struct.unpack_from("<I", entry, 120)[0]
            if s_size >= mini_cutoff:
                wb_stream = _read_stream(s_sec, s_size)
            break
    if not wb_stream:
        raise ValueError(f"Could not locate BIFF8 Workbook stream in {path.name}")

    records: list[tuple[int, bytes]] = []
    pos = 0
    while pos + 4 <= len(wb_stream):
        rec_id, rec_len = struct.unpack_from("<HH", wb_stream, pos)
        payload = wb_stream[pos + 4 : pos + 4 + rec_len]
        pos += 4 + rec_len
        records.append((rec_id, payload))

    def _decode_rk(rk: int) -> float:
        if rk & 0x02:
            val = float(struct.unpack("<i", struct.pack("<I", rk & 0xFFFFFFFC))[0] >> 2)
        else:
            val = struct.unpack("<d", b"\x00\x00\x00\x00" + struct.pack("<I", rk & 0xFFFFFFFC))[0]
        if rk & 0x01:
            val /= 100.0
        return val

    sst: list[str] = []
    for idx, (rec_id, payload) in enumerate(records):
        if rec_id != 0x00FC:
            continue
        chunks = [payload]
        j = idx + 1
        while j < len(records) and records[j][0] == 0x003C:
            chunks.append(records[j][1])
            j += 1
        c_idx = 0
        off = 8
        n_unique = struct.unpack_from("<I", chunks[0], 4)[0]
        for _ in range(n_unique):
            while off >= len(chunks[c_idx]) and c_idx + 1 < len(chunks):
                c_idx += 1
                off = 0
            cch = struct.unpack_from("<H", chunks[c_idx], off)[0]
            flags = chunks[c_idx][off + 2]
            off += 3
            rt_runs = 0
            ext_len = 0
            if flags & 0x08:
                rt_runs = struct.unpack_from("<H", chunks[c_idx], off)[0]
                off += 2
            if flags & 0x04:
                ext_len = struct.unpack_from("<I", chunks[c_idx], off)[0]
                off += 4
            is_utf16 = bool(flags & 0x01)
            chars_left = cch
            parts: list[str] = []
            while chars_left > 0:
                if off >= len(chunks[c_idx]):
                    c_idx += 1
                    is_utf16 = bool(chunks[c_idx][0] & 0x01)
                    off = 1
                bpc = 2 if is_utf16 else 1
                avail = (len(chunks[c_idx]) - off) // bpc
                take = min(chars_left, avail)
                raw_s = chunks[c_idx][off : off + take * bpc]
                parts.append(raw_s.decode("utf-16le" if is_utf16 else "latin-1"))
                off += take * bpc
                chars_left -= take
            skip = rt_runs * 4 + ext_len
            while skip > 0:
                rem = len(chunks[c_idx]) - off
                if skip <= rem:
                    off += skip
                    skip = 0
                else:
                    skip -= rem
                    c_idx += 1
                    off = 0
            sst.append("".join(parts))
        break

    sheet_bof: int | None = None
    for rec_id, payload in records:
        if rec_id == 0x0085 and len(payload) >= 4:
            sheet_bof = struct.unpack_from("<I", payload, 0)[0]
            break
    if sheet_bof is None:
        raise ValueError(f"No BIFF8 worksheet found in {path.name}")

    cells: dict[tuple[int, int], object] = {}
    pos = sheet_bof
    max_r = 0
    max_c = 0
    while pos + 4 <= len(wb_stream):
        rec_id, rec_len = struct.unpack_from("<HH", wb_stream, pos)
        payload = wb_stream[pos + 4 : pos + 4 + rec_len]
        pos += 4 + rec_len
        if rec_id == 0x000A:
            break
        if rec_id == 0x00FD and len(payload) >= 10:
            r, c, _xf, s_idx = struct.unpack_from("<HHHI", payload, 0)
            cells[(r, c)] = sst[s_idx] if s_idx < len(sst) else ""
            max_r, max_c = max(max_r, r), max(max_c, c)
        elif rec_id == 0x0203 and len(payload) >= 14:
            r, c, _xf, val = struct.unpack_from("<HHHd", payload, 0)
            cells[(r, c)] = val
            max_r, max_c = max(max_r, r), max(max_c, c)
        elif rec_id == 0x027E and len(payload) >= 10:
            r, c, _xf, rk = struct.unpack_from("<HHHI", payload, 0)
            cells[(r, c)] = _decode_rk(rk)
            max_r, max_c = max(max_r, r), max(max_c, c)
        elif rec_id == 0x00BD and len(payload) >= 6:
            r, c_first = struct.unpack_from("<HH", payload, 0)
            c_last = struct.unpack_from("<H", payload, len(payload) - 2)[0]
            for k in range(c_last - c_first + 1):
                _xf, rk = struct.unpack_from("<HI", payload, 4 + 6 * k)
                cells[(r, c_first + k)] = _decode_rk(rk)
            max_r, max_c = max(max_r, r), max(max_c, c_last)
        elif rec_id == 0x0204 and len(payload) >= 9:
            r, c, _xf, cch = struct.unpack_from("<HHHH", payload, 0)
            is_u16 = bool(payload[8] & 0x01)
            raw_s = payload[9 : 9 + cch * (2 if is_u16 else 1)]
            cells[(r, c)] = raw_s.decode("utf-16le" if is_u16 else "latin-1")
            max_r, max_c = max(max_r, r), max(max_c, c)

    return [[cells.get((r, c), "") for c in range(max_c + 1)] for r in range(max_r + 1)]


def parse_burgevin_2008_mouse_tap(xls_path: str | Path) -> pd.DataFrame:
    """Parse Burgevin 2008 (PMID 18545702, PMC2408963) Table S1 murine TAP binding affinities (#1710).

    Converts ``log10(IC50 / IC50_R9L)`` to calibrated nM using ``KD(R9L) = 400 nM`` (matching
    :func:`parse_peters_ds613_tap_table` and PMC2408963 Results), preserving exact ``=`` and
    right-censored ``>`` inequalities (which populate ``upper_bound_value`` for non-binders).
    """
    path = Path(xls_path)
    reg = load_processing_assays_registry().get("burgevin_2008_mouse_tap", {})
    pmid = int(reg.get("pmid", 18545702))
    doi = str(reg.get("doi") or "10.1371/journal.pone.0002402")
    study_label = str(
        reg.get("study_label")
        or "Burgevin 2008 — Quantitative murine TAP (TAP1/TAP2) binding affinity (8-11mers)"
    )

    if path.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            grid = [list(r) for r in wb[wb.sheetnames[0]].iter_rows(values_only=True)]
        finally:
            wb.close()
    elif path.suffix.lower() in {".tsv", ".csv"}:
        df_txt = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", header=None)
        grid = df_txt.fillna("").values.tolist()
    else:
        grid = _read_xls_first_sheet_biff8(path)

    rows: list[dict[str, Any]] = []
    section = "9mer"
    for r_idx, row in enumerate(grid, start=1):
        if not row:
            continue
        first = str(row[0] or "").strip()
        if "8, 10 and 11-mer" in first.lower():
            section = "8_10_11mer"
            continue
        if first not in {"=", ">", "<", "<=", ">="} or len(row) < 3:
            continue
        pep = _INVITROSPI_NON_AA_RE.sub("", str(row[2] or "").strip().upper())
        if not pep:
            continue
        raw_log = row[1]
        try:
            log_rel = float(str(raw_log).strip())
        except ValueError:
            continue
        if not math.isfinite(log_rel):
            continue
        ic50_nm = 400.0 * (10.0**log_rel)
        rid = _deterministic_assay_record_id(
            "burgevin_2008_mouse_tap", (path.name, r_idx, pep, first, f"{log_rel:.6g}")
        )
        rows.append(
            {
                "assay_record_id": rid,
                "dataset_id": "burgevin_2008_mouse_tap",
                "pmid": pmid,
                "doi": doi,
                "study_label": study_label,
                "source_accession": "PMC2408963",
                "source_file": path.name,
                "source_locator": (
                    f"mur-tap-9NO!R{r_idx};section={section};log10_ic50_rel_r9l={log_rel:.6g}"
                ),
                "processing_pathway": "purified_tap_transport",
                "active_machinery": "TAP1;TAP2",
                "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAPBP;proteasome",
                "mhc_construct": "none",
                "extraction_method": "microsomal_membrane",
                "organism_name": "Mus musculus",
                "source_organism": "synthetic",
                "mhc_species": "",
                "mhc_class": "I",
                "contrast_group_id": "mouse_tap_burgevin2008_ic50",
                "arm_id": "mouse_tap_microsomal_binding",
                "control_arm_id": "",
                "perturbation_mode": "none",
                "peptide": pep,
                "endpoint": "tap_ic50",
                "assay_method": "microsomal_tap_fp_r9l_competition",
                "quant_value": ic50_nm,
                "quant_raw": f"{first}{log_rel:.6g} log10(IC50/R9L)",
                "quant_unit": "nM",
                "qualifier": first,
                "value_status": "observed",
                "eligibility_status": "admitted",
            }
        )
    return _finalize_processing_assays_frame(pd.DataFrame(rows))


_OSTERBYE_2020_SLIDE_SPECS: dict[str, dict[str, str]] = {
    "DRB1*01:01": {
        "allele_set": "HLA-DRA*01:01/DRB1*01:01",
        "active_machinery": "HLA-DRA*01:01;HLA-DRB1*01:01",
        "arm_id": "array_16439_DRB1_0101",
        "slide_id": "HD_Peptide_array_16439.DRB1_0101",
        "short_code": "DRB1_0101",
        "canonical_filename": "HD_Peptide_array_16439.DRB1_0101.txt",
    },
    "DRB1*03:01": {
        "allele_set": "HLA-DRA*01:01/DRB1*03:01",
        "active_machinery": "HLA-DRA*01:01;HLA-DRB1*03:01",
        "arm_id": "array_16439_DRB1_0301",
        "slide_id": "HD-peptide_array_16439.DRB1_0301",
        "short_code": "DRB1_0301",
        "canonical_filename": "HD-peptide_array_16439.DRB1_0301.txt",
    },
}
_OSTERBYE_HEADER_ALLELE_RE = re.compile(r"DRB1[:*_]?(\d{2})[:_]?(\d{2})", re.IGNORECASE)
_OSTERBYE_CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def _infer_osterbye_allele_key(path: Path, first_comment_line: str) -> str:
    for text in (first_comment_line, path.name):
        m = _OSTERBYE_HEADER_ALLELE_RE.search(text)
        if m is not None:
            key = f"DRB1*{m.group(1)}:{m.group(2)}"
            if key in _OSTERBYE_2020_SLIDE_SPECS:
                return key
    raise ValueError(
        f"Could not determine Østerbye 2020 HLA-DRB1 allele from header {first_comment_line!r} "
        f"or filename {path.name!r}"
    )


def parse_osterbye_2020_class2_microarray(
    source: str | Path | Iterable[str | Path],
) -> pd.DataFrame:
    """Parse Østerbye et al. 2020 (PMID 32482711, PMC7313418) Class II peptide microarray spots (#1841).

    Ingests the CC0-1.0 high-density PepArray 16439 spot files (Zenodo ``3978922`` /
    Dryad ``doi:10.5061/dryad.tqjq2bvvv``) as an unaggregated relative 8-bit fluorescence
    assay (``endpoint='peptide_microarray_fluorescence'``, ``quant_unit='au_8bit_fluorescence'``):

    - Deduplicates identical-SHA-256 mirror copies (Zenodo + Dryad) into one canonical import
      and rejects conflicting payloads claiming the same slide/allele.
    - Preserves every physical spot row (191,406 per slide: 63,794 sequences spotted 3x and
      4 sequences spotted 6x across sectors) with slide, sector, row, col, group, design copy
      count, and 1-based replicate identity.
    - Distinguishes image-QC flagged ``-0001`` (``-1``) spots (``value_status='failed_qc'``,
      ``quant_value=NaN``, raw string preserved in ``quant_raw`` — never log-transformed),
      genuine ``00000`` (``0``) signals (``value_status='zero_reported'``, ``quant_value=0.0``),
      blank/missing cells (``value_status='missing'``), and positive 8-bit signals (``observed``).
    - Distinct from Wendorff 2020 (PMID 32903714, HLA-DP binary microarray); never backfills
      Wendorff's absent quantitative signals.
    """
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_dir():
            cand_paths = sorted(
                p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
            )
        elif src_path.is_file():
            cand_paths = [src_path]
        else:
            raise FileNotFoundError(f"Østerbye 2020 microarray source not found: {src_path}")
    else:
        cand_paths = []
        for item in source:
            p = Path(item)
            if p.is_dir():
                cand_paths.extend(
                    sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".txt")
                )
            elif p.is_file():
                cand_paths.append(p)
            else:
                raise FileNotFoundError(f"Østerbye 2020 microarray source file not found: {p}")

    if not cand_paths:
        raise FileNotFoundError("No Østerbye 2020 microarray .txt spot files found")

    reg = load_processing_assays_registry().get("osterbye_2020_class2_microarray", {})
    pmid = int(reg.get("pmid", 32482711))
    doi = str(reg.get("doi") or "10.4049/jimmunol.2000224")
    study_label = str(
        reg.get("study_label")
        or "Østerbye 2020 — High-density recombinant HLA-DRB1*01:01 & DRB1*03:01 peptide microarray"
    )
    source_accession = ";".join(
        str(a)
        for a in (
            reg.get("source_accessions")
            or ("PMC7313418", "zenodo:3978922", "dryad:10.5061/dryad.tqjq2bvvv")
        )
    )
    absent_mach = normalize_machinery_tokens(
        reg.get("absent_machinery")
        or (
            "CD74",
            "ERAP1",
            "ERAP2",
            "HLA-DM",
            "HLA-DO",
            "TAP1",
            "TAP2",
            "TAPBP",
            "TAPBPR",
            "cathepsins",
            "endolysosomal_proteases",
            "proteasome",
        )
    )
    url_by_fname = {
        str(spec.get("filename") or ""): str(spec.get("url") or "")
        for spec in (reg.get("source_assets") or ())
    }

    # Deduplicate mirror files by content SHA-256 and allele key (fail closed on conflict).
    selected_by_allele: dict[str, tuple[Path, str]] = {}
    for p in cand_paths:
        sha = _sha256_file(p)
        first_comment = ""
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("#") and not s.lower().startswith("#signal"):
                    first_comment = s
                    break
        allele_key = _infer_osterbye_allele_key(p, first_comment)
        prev = selected_by_allele.get(allele_key)
        if prev is not None:
            prev_path, prev_sha = prev
            if prev_sha == sha:
                # Byte-identical mirror copy (e.g. Zenodo + Dryad) -> resolve to one canonical source.
                continue
            raise ValueError(
                f"Conflicting Østerbye 2020 files for {allele_key}: {prev_path.name} "
                f"(sha256={prev_sha[:12]}...) vs {p.name} (sha256={sha[:12]}...)"
            )
        selected_by_allele[allele_key] = (p, sha)

    col_data: dict[str, list[Any]] = {
        "assay_record_id": [],
        "dataset_id": [],
        "pmid": [],
        "doi": [],
        "study_label": [],
        "source_accession": [],
        "source_file": [],
        "source_locator": [],
        "source_url": [],
        "source_sha256": [],
        "processing_pathway": [],
        "active_machinery": [],
        "absent_machinery": [],
        "mhc_construct": [],
        "mhc_construct_architecture": [],
        "grooves_on_same_chain": [],
        "peptide_covalently_tethered": [],
        "extraction_method": [],
        "organism_name": [],
        "source_organism": [],
        "mhc_species": [],
        "mhc_groove_species": [],
        "mhc_stalk_species": [],
        "mhc_class": [],
        "mhc_allele_set": [],
        "contrast_group_id": [],
        "arm_id": [],
        "control_arm_id": [],
        "perturbation_mode": [],
        "analyte_concentration_um": [],
        "analyte_concentration_raw": [],
        "analyte_concentration_unit_raw": [],
        "peptide": [],
        "acquisition_mode": [],
        "ms1_resolution_tier": [],
        "prep_protocol": [],
        "ms_id_evidence": [],
        "endpoint": [],
        "assay_method": [],
        "quant_value": [],
        "quant_raw": [],
        "quant_unit": [],
        "qualifier": [],
        "value_status": [],
        "lod_basis": [],
        "replicate_id": [],
        "eligibility_status": [],
        "source_conflict_note": [],
    }

    for allele_key in sorted(selected_by_allele):
        path, sha = selected_by_allele[allele_key]
        spec = _OSTERBYE_2020_SLIDE_SPECS[allele_key]
        canonical_fname = spec["canonical_filename"]
        canonical_url = url_by_fname.get(canonical_fname, "")
        slide_id = spec["slide_id"]
        arm_id = spec["arm_id"]
        short_code = spec["short_code"]
        allele_set = spec["allele_set"]
        active_mach = spec["active_machinery"]

        # Pass 1: parse spots, validate uniqueness of physical coordinates, count design copies.
        parsed_spots: list[tuple[str, str, int, int, int, str]] = []
        pep_totals: dict[str, int] = {}
        seen_coords: set[tuple[int, int, int]] = set()
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = raw_line.rstrip("\r\n").split("\t")
                if len(parts) < 5:
                    raise ValueError(
                        f"{path.name}:{line_no} expected >=5 tab-separated fields, got {len(parts)}"
                    )
                raw_sig = parts[0].strip()
                pep = parts[1].strip().upper()
                if not _OSTERBYE_CANONICAL_AA_RE.match(pep):
                    raise ValueError(f"{path.name}:{line_no} invalid non-canonical peptide {pep!r}")
                sec_i = int(parts[2].strip())
                row_i = int(parts[3].strip())
                col_i = int(parts[4].strip())
                coord = (sec_i, row_i, col_i)
                if coord in seen_coords:
                    raise ValueError(
                        f"{path.name}:{line_no} duplicate physical spot coordinate {coord}"
                    )
                seen_coords.add(coord)
                grp_clean = (parts[5].strip() if len(parts) > 5 else "").rstrip("]").strip()
                parsed_spots.append((raw_sig, pep, sec_i, row_i, col_i, grp_clean))
                pep_totals[pep] = pep_totals.get(pep, 0) + 1

        if not parsed_spots:
            raise ValueError(f"{path.name} contained 0 microarray spot rows")

        n_spots = len(parsed_spots)
        pep_seen: dict[str, int] = {}

        # Extend constant columns in bulk for speed on 382k spots.
        col_data["dataset_id"].extend(["osterbye_2020_class2_microarray"] * n_spots)
        col_data["pmid"].extend([pmid] * n_spots)
        col_data["doi"].extend([doi] * n_spots)
        col_data["study_label"].extend([study_label] * n_spots)
        col_data["source_accession"].extend([source_accession] * n_spots)
        col_data["source_file"].extend([canonical_fname] * n_spots)
        col_data["source_url"].extend([canonical_url] * n_spots)
        col_data["source_sha256"].extend([sha] * n_spots)
        col_data["processing_pathway"].extend(["purified_mhc_binding"] * n_spots)
        col_data["active_machinery"].extend([active_mach] * n_spots)
        col_data["absent_machinery"].extend([absent_mach] * n_spots)
        col_data["mhc_construct"].extend(["soluble_recombinant"] * n_spots)
        col_data["mhc_construct_architecture"].extend(["native_class2_heterodimer"] * n_spots)
        col_data["grooves_on_same_chain"].extend([False] * n_spots)
        col_data["peptide_covalently_tethered"].extend([False] * n_spots)
        col_data["extraction_method"].extend(["purified_in_vitro"] * n_spots)
        col_data["organism_name"].extend(["Homo sapiens"] * n_spots)
        col_data["source_organism"].extend(["synthetic"] * n_spots)
        col_data["mhc_species"].extend(["Homo sapiens"] * n_spots)
        col_data["mhc_groove_species"].extend(["Homo sapiens"] * n_spots)
        col_data["mhc_stalk_species"].extend(["Homo sapiens"] * n_spots)
        col_data["mhc_class"].extend(["II"] * n_spots)
        col_data["mhc_allele_set"].extend([allele_set] * n_spots)
        col_data["contrast_group_id"].extend(
            ["osterbye_2020_array_16439_relative_fluorescence"] * n_spots
        )
        col_data["arm_id"].extend([arm_id] * n_spots)
        col_data["control_arm_id"].extend([""] * n_spots)
        col_data["perturbation_mode"].extend(["none"] * n_spots)
        col_data["analyte_concentration_um"].extend([0.5] * n_spots)
        col_data["analyte_concentration_raw"].extend(["500"] * n_spots)
        col_data["analyte_concentration_unit_raw"].extend(["nM"] * n_spots)
        col_data["acquisition_mode"].extend(["non_ms"] * n_spots)
        col_data["ms1_resolution_tier"].extend(["non_ms"] * n_spots)
        col_data["prep_protocol"].extend(
            ["peparray_16439_de_novo_refolding_innoscan900_534nm"] * n_spots
        )
        col_data["ms_id_evidence"].extend(["unreported"] * n_spots)
        col_data["endpoint"].extend(["peptide_microarray_fluorescence"] * n_spots)
        col_data["assay_method"].extend(["high_density_peptide_microarray_fluorescence"] * n_spots)
        col_data["quant_unit"].extend(["au_8bit_fluorescence"] * n_spots)

        a_rid = col_data["assay_record_id"].append
        a_loc = col_data["source_locator"].append
        a_pep = col_data["peptide"].append
        a_qv = col_data["quant_value"].append
        a_qr = col_data["quant_raw"].append
        a_qual = col_data["qualifier"].append
        a_vs = col_data["value_status"].append
        a_lb = col_data["lod_basis"].append
        a_rep = col_data["replicate_id"].append
        a_elig = col_data["eligibility_status"].append
        a_note = col_data["source_conflict_note"].append

        for raw_sig, pep, sec_i, row_i, col_i, grp_clean in parsed_spots:
            rep_idx = pep_seen.get(pep, 0) + 1
            pep_seen[pep] = rep_idx
            design_copies = pep_totals[pep]

            a_rid(
                f"osterbye2020:{short_code}:s{sec_i:02d}:r{row_i:04d}:c{col_i:04d}:"
                f"rep{rep_idx}of{design_copies}"
            )
            a_loc(
                f"slide={slide_id};sector={sec_i:02d};row={row_i:04d};col={col_i:04d};"
                f"group={grp_clean};design_copies={design_copies};agg=spot_level_unaggregated"
            )
            a_pep(pep)
            a_qr(raw_sig)
            a_rep(f"{arm_id}:rep{rep_idx}_of_{design_copies}")

            sig_low = raw_sig.lower()
            if not raw_sig or sig_low in {"na", "n/a", "nan", "null", "none"}:
                a_qv(float("nan"))
                a_qual("")
                a_vs("missing")
                a_lb("unreported_not_detected")
                a_elig("retained_non_observed")
                a_note("")
            else:
                try:
                    sig_val = float(raw_sig)
                except ValueError:
                    a_qv(float("nan"))
                    a_qual("")
                    a_vs("non_numeric")
                    a_lb("not_applicable")
                    a_elig("retained_non_observed")
                    a_note(f"non_numeric_microarray_signal:{raw_sig}")
                else:
                    if not math.isfinite(sig_val):
                        a_qv(float("nan"))
                        a_qual("")
                        a_vs("missing")
                        a_lb("unreported_not_detected")
                        a_elig("retained_non_observed")
                        a_note("")
                    elif sig_val < 0.0:
                        # Verified image-QC flagged invalid spot sentinel (-0001 -> -1):
                        # NEVER log-transform or emit as a measured negative fluorescence value.
                        a_qv(float("nan"))
                        a_qual("")
                        a_vs("failed_qc")
                        a_lb("not_applicable")
                        a_elig("retained_non_observed")
                        a_note(
                            "image_qc_flagged_invalid_spot_sentinel_minus_1"
                            if sig_val == -1.0
                            else f"negative_qc_flagged_spot_sentinel:{raw_sig}"
                        )
                    elif sig_val == 0.0:
                        # Verified genuine 8-bit zero fluorescence (00000 -> 0.0), distinct
                        # from missing, failed_qc, and below_lod.
                        a_qv(0.0)
                        a_qual("=")
                        a_vs("zero_reported")
                        a_lb("not_applicable")
                        a_elig("admitted")
                        a_note("")
                    else:
                        a_qv(sig_val)
                        a_qual("=")
                        a_vs("observed")
                        a_lb("not_applicable")
                        a_elig("admitted")
                        a_note("")

    return _finalize_processing_assays_frame(pd.DataFrame(col_data))


def ingest_processing_assay_dataset(dataset_id: str, source_dir: str | Path) -> pd.DataFrame:
    """Compile and normalize one registered partial-pathway dataset from verified source files."""
    registry = load_processing_assays_registry()
    if dataset_id not in registry:
        raise ValueError(f"Unknown processing assay dataset_id: {dataset_id!r}")
    src = Path(source_dir)
    if dataset_id == "hartman_2010_cell_free_class2":
        return parse_hartman_2010_cell_free_class2()
    if dataset_id == "bashirova_2020_tapasin_dependence":
        return parse_bashirova_2020_tapasin_dependence()
    if dataset_id == "invitrospi_2023_proteasome":
        target = src / "ProteasomeDB.csv"
        if not target.is_file():
            raise FileNotFoundError(f"invitroSPI ProteasomeDB.csv not found: {target}")
        return parse_invitrospi_proteasomedb(target)
    if dataset_id == "zittlau_2025_intact_degradomics":
        return parse_zittlau_2025_intact_degradomics(src)
    if dataset_id == "merops_2022_endolysosomal_proteases":
        target = src / "Substrate_search.txt"
        if not target.is_file():
            raise FileNotFoundError(f"MEROPS Substrate_search.txt not found: {target}")
        cache_p = src / "merops_uniprot_substrates.json"
        return parse_merops_endolysosomal_proteases(
            target, fetch_uniprot=True, uniprot_cache_path=cache_p
        )
    if dataset_id == "maben_2021_erap1_kinetics":
        target = src / "41467_2021_25564_MOESM3_ESM.zip"
        if not target.is_file():
            raise FileNotFoundError(f"Maben 2021 ERAP1 source ZIP not found: {target}")
        return parse_maben_2021_erap1_zip(target)
    if dataset_id == "peters_2003_tap_affinity":
        target = src / "regression_DS613.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"DS613 TAP affinity table not found: {target}")
        return parse_peters_ds613_tap_table(target)
    if dataset_id == "deeptap_2023_tap_classification":
        target = src / "classification_DS868.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"DS868 TAP classification table not found: {target}")
        return parse_deeptap_ds868_table(target)
    if dataset_id == "marijt_2018_teipp_panel":
        target = src / "PMC6122969.1.xml"
        if not target.is_file():
            raise FileNotFoundError(f"Marijt 2018 PMC XML not found: {target}")
        return parse_marijt_2018_teipp_xml(target)
    if dataset_id == "mcshan_morozov_2021_tapbpr":
        target = src / "41467_2021_23225_MOESM4_ESM.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"McShan/Morozov 2021 source workbook not found: {target}")
        return parse_mcshan_morozov_2021_tapbpr_workbook(target)
    if dataset_id == "huisman_2023_hlae_nkg2x":
        target = src / "41467_2023_40220_MOESM3_ESM.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"Huisman 2023 HLA-E NKG2x workbook not found: {target}")
        return parse_huisman_2023_hlae_nkg2x(target)
    if dataset_id == "lin_2023_hlae_sp_nkg2":
        target = src / "41590_2023_1523_MOESM8_ESM.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"Lin 2023 HLA-E signal peptide workbook not found: {target}")
        return parse_lin_2023_hlae_sp_nkg2(target)
    if dataset_id == "murakoshi_2025_kir2dl2_hlac12":
        target = src / "41467_2025_64768_MOESM4_ESM.xlsx"
        if not target.is_file():
            raise FileNotFoundError(
                f"Chikata 2025 (dataset murakoshi_2025_kir2dl2_hlac12) KIR2DL2 source workbook "
                f"not found: {target}"
            )
        return parse_murakoshi_2025_kir2dl2_hlac12(target)
    if dataset_id == "sim_2021_kir2dl2_3_hlac":
        target = src / "41467_2021_22359_MOESM4_ESM.xlsx"
        if not target.is_file():
            raise FileNotFoundError(
                f"Moradi 2021 (dataset sim_2021_kir2dl2_3_hlac) KIR2DL2/3 source workbook "
                f"not found: {target}"
            )
        return parse_sim_2021_kir2dl2_3_hlac(target)
    if dataset_id == "morales_2025_hlag_hcmv":
        legacy_zip = src / "PMC12065092_supplementaryFiles.zip"
        if (src / "TAN-105-e70089-s002.xlsx").is_file() or (
            src / "TAN-105-e70089-s007.xlsx"
        ).is_file():
            return parse_morales_2025_hlag_hcmv(src)
        if legacy_zip.is_file():
            return parse_morales_2025_hlag_hcmv(legacy_zip)
        raise FileNotFoundError(
            f"Altadill 2025 (dataset morales_2025_hlag_hcmv) HLA-G source files not found in: {src}"
        )
    if dataset_id == "halabi_2021_chicken_blb2":
        return parse_halabi_2021_chicken_blb2(src)
    if dataset_id == "harrison_2026_chicken_bf2_2101":
        target = src / "elife-111098-fig17-data1-v1.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"Harrison 2026 chicken BF2*21:01 workbook not found: {target}")
        return parse_harrison_2026_chicken_bf2_2101(target)
    if dataset_id == "cagi_2026_cyhv2_mhcii":
        xlsx_target = src / "jvi.01870-25-s0004.xlsx"
        zip_target = src / "PMC12911862_supplementaryFiles.zip"
        if xlsx_target.is_file():
            return parse_cagi_2026_cyhv2_mhcii(xlsx_target)
        if zip_target.is_file():
            return parse_cagi_2026_cyhv2_mhcii(zip_target)
        raise FileNotFoundError(f"Carassius gibelio MHC-II source not found in: {src}")
    if dataset_id == "rappazzo_2020_scmhc2_yeast":
        return parse_rappazzo_2020_scmhc2_yeast(src)
    if dataset_id == "huisman_2022_pathogen_scmhc2":
        target = src / "elife-78589-supp1-v2.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"Huisman 2022 eLife workbook not found: {target}")
        return parse_huisman_2022_pathogen_scmhc2(target)
    if dataset_id == "huisman_2023_peptide_display_mhc2":
        xlsx_target = src / "mmc1.xlsx"
        zip_target = src / "PMC9971316_supplementaryFiles.zip"
        if xlsx_target.is_file():
            return parse_huisman_2023_peptide_display_mhc2(xlsx_target)
        if zip_target.is_file():
            return parse_huisman_2023_peptide_display_mhc2(zip_target)
        raise FileNotFoundError(f"Huisman 2023 JBC source not found in: {src}")
    if dataset_id == "holec_2025_sct_class1_yeast":
        target = src / "twist_ladder_complete.csv"
        if not target.is_file():
            raise FileNotFoundError(f"Holec 2025 Twist ladder CSV not found: {target}")
        return parse_holec_2025_sct_class1_yeast(target)
    if dataset_id == "soh2024_digestion":
        return parse_soh2024_digestion(src)
    if dataset_id == "proteometools_ms1":
        return parse_proteometools_ms1(src)
    if dataset_id == "wang_2024_bat_mhci_rpld":
        return parse_wang_2024_bat_mhci_rpld(src)
    if dataset_id == "wei_2021_swine_sla1_rpld":
        return parse_wei_2021_swine_sla1_rpld(src)
    if dataset_id == "winter_2017_proteasome_mhc_cleavage":
        target = src / "elife-27364-fig4-data1-v1.xlsx"
        if not target.is_file():
            raise FileNotFoundError(f"Winter 2017 Fig 4 MHC cleavage workbook not found: {target}")
        return parse_winter_2017_proteasome_mhc_cleavage(target)
    if dataset_id == "stamatakis_2021_erap1_allotypes":
        return parse_stamatakis_2021_erap1_allotypes(src)
    if dataset_id == "stamatakis_2020_erap1_erap2_irap":
        return parse_stamatakis_2020_erap1_erap2_irap(src)
    if dataset_id == "burgevin_2008_mouse_tap":
        target = src / "pone.0002402.s001.xls"
        if not target.is_file():
            raise FileNotFoundError(f"Burgevin 2008 Table S1 murine TAP table not found: {target}")
        return parse_burgevin_2008_mouse_tap(target)
    if dataset_id == "osterbye_2020_class2_microarray":
        return parse_osterbye_2020_class2_microarray(src)
    status = str(registry[dataset_id].get("ingestion_status") or "")
    raise ValueError(
        f"No processing assay ingestion adapter registered for dataset_id={dataset_id!r} "
        f"(ingestion_status={status!r})"
    )


def build_processing_assays(
    datasets: list[str] | None = None,
    *,
    source_root: str | Path | None = None,
    out_path: str | Path | None = None,
    force: bool = False,
    fetch: bool = True,
    allow_unverified_checksum: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fetch, verify, ingest, and write the unified ``processing_assays.parquet`` artifact (#1091)."""
    ds_ids = list(datasets) if datasets is not None else ingestible_processing_assay_datasets()
    root = Path(source_root) if source_root is not None else data_dir() / "processing_assay_sources"
    if fetch and ds_ids:
        source_dirs = fetch_processing_assay_sources(
            ds_ids,
            source_root=root,
            force=force,
            allow_unverified_checksum=allow_unverified_checksum,
            verbose=verbose,
        )
    else:
        source_dirs = {ds_id: root / ds_id for ds_id in ds_ids}

    frames: list[pd.DataFrame] = []
    for ds_id in ds_ids:
        if verbose:
            print(f"Ingesting {ds_id} from {source_dirs[ds_id]} ...")
        df = ingest_processing_assay_dataset(ds_id, source_dirs[ds_id])
        if verbose:
            print(f"  -> {len(df):,} rows")
        if not df.empty:
            frames.append(df)

    return write_processing_assays_parquet(frames, out_path=out_path)
