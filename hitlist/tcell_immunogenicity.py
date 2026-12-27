"""Multi-modality, context-rich, multi-species T-cell immunogenicity bundles (#944, #947).

Extends the pinned v1 ``hitlist-human-tcell-training-v1`` contract without
breaking backward compatibility:

- Routes cell-free TCR-pMHC biophysical assays (SPR, BLI, 3D structure, KD,
  kon/koff) out of cellular immunogenicity tracks into ``biophysics.parquet``.
- Exposes granular biological modalities (``pmhc_multimer``, ``th1_cytokine``,
  ``th2_cytokine``, ``th17_cytokine``, ``treg_regulatory_cytokine``,
  ``cytotoxicity``, ``degranulation``, ``proliferation``, ``activation_aim``).
- Exposes normalized ordinal intensity, subject-level binomial counts
  ``(n_subjects_positive, n_subjects_tested)``, quantitative readouts, priming
  and disease context, ``effector_repertoire_type`` (``endogenous_polyclonal``
  vs ``tcr_clone_or_transduced``), ``antigen_delivery_mode``, ``apc_lineage``,
  ``antigen_category``, and coordinate-verified ``wt_peptide`` for CEDAR
  somatic neoantigens.
- Exposes both strict experimental single-allele ``mhc_allele`` and unified
  condition-level ``mhc_allele_set`` (with provenance, cardinality,
  ``mhc_species``, ``host_species``, and ``is_chimeric_mhc_host``) across human
  and non-human species.
- Supports ``source_verification_mode="reconcile"`` so live refreshed IEDB/CEDAR
  ZIPs record structured provenance instead of aborting on byte-pin drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .curation_yaml import load_curation_yaml
from .mhc_genotypes import (
    infer_host_species,
    parse_mhc_allele_list,
    resolve_condition_mhc_genotype,
)
from .species_contexts import (
    classify_effector_receptor_family,
    resolve_canonical_coreceptor,
    resolve_mhc_construct_domains,
)
from .tcell_assays import (
    CATALOG_PATH,
    SOURCE_VERIFICATION_MODES,
    _iter_assays_with_cells,
)
from .tcell_peptides import CANONICAL_PEPTIDE, HUMAN_TAXON_IRI, QUALITATIVE_RESULTS
from .version import __version__

FORMAT = "hitlist-tcell-immunogenicity-v2"
SCHEMA_VERSION: int = 3
TASK = "multi_modality_tcell_immunogenicity"


def tcell_immunogenicity_path() -> Path:
    """Default path for the locally built ``tcell_immunogenicity/training.parquet`` cache (#1731)."""
    from .downloads import data_dir

    return data_dir() / "tcell_immunogenicity" / "training.parquet"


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
    }
)

MUTATION_TYPE_VALUES: frozenset[str] = frozenset(
    {
        "snv_missense",
        "indel_or_frameshift",
        "multi_aa_substitution",
        "unmutated",
        "unknown",
    }
)

_REQUIRED_PEPTIDE_FIELDS = (
    "Epitope | Source Organism IRI",
    "Epitope | Object Type",
    "Epitope | Name",
    "Epitope | Modified residues",
    "Epitope | Modifications",
    "Assay Antigen | Epitope Relation",
    "Assay Antigen | Name",
    "Assay Antigen | Source Organism IRI",
)

_OPTIONAL_CONTEXT_FIELDS = (
    "Epitope | Source Organism",
    "Epitope | Starting Position",
    "Epitope | Ending Position",
    "Epitope | Related Object",
    "Assay Antigen | Source Organism",
    "Assay | Response Frequency (%)",
    "Host | MHC Present",
    "1st in vivo Process | Process Type",
    "1st in vivo Process | Disease",
    "Effector Cell | TCR Name",
    "Reference | Date",
)

_CEDAR_OPTIONAL_FIELDS = ("Epitope | Mutation",)

_ORDINAL_RANK: dict[str, tuple[str, int | None]] = {
    "Negative": ("Negative", 0),
    "Positive-Low": ("Positive-Low", 1),
    "Positive-Intermediate": ("Positive-Intermediate", 2),
    "Positive-High": ("Positive-High", 3),
    "Positive": ("Positive-Ungraded", None),
}

_TH1_CYTOKINES: tuple[tuple[str, str], ...] = (
    ("ifng", "IFNG"),
    ("ifn-g", "IFNG"),
    ("ifn-gamma", "IFNG"),
    ("interferon-gamma", "IFNG"),
    ("tnfa", "TNFA"),
    ("tnf-a", "TNFA"),
    ("tnf-alpha", "TNFA"),
    ("tnf ", "TNFA"),
    ("il-2 ", "IL2"),
    ("il2 ", "IL2"),
    ("granzyme b", "GZMB"),
    ("granzyme", "GZMB"),
    ("perforin", "PRF1"),
    ("gm-csf", "CSF2"),
    ("mip-1", "CCL3_4"),
)

_TH2_CYTOKINES: tuple[tuple[str, str], ...] = (
    ("il-4", "IL4"),
    ("il4", "IL4"),
    ("il-5", "IL5"),
    ("il5", "IL5"),
    ("il-13", "IL13"),
    ("il13", "IL13"),
)

_TH17_CYTOKINES: tuple[tuple[str, str], ...] = (
    ("il-17a", "IL17A"),
    ("il-17f", "IL17F"),
    ("il-17", "IL17"),
    ("il17", "IL17"),
    ("il-21", "IL21"),
    ("il-22", "IL22"),
)

_TREG_CYTOKINES: tuple[tuple[str, str], ...] = (
    ("il-10", "IL10"),
    ("il10", "IL10"),
    ("tgfb", "TGFB"),
    ("tgf-b", "TGFB"),
    ("tgf-beta", "TGFB"),
)

_MUTATION_SUB_RE = re.compile(r"^(?:p\.)?([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")

_CLONE_TOKENS = (
    "t cell clone",
    "t-cell clone",
    "clone",
    "cloned",
    "transduced",
    "jurkat",
    "hybridoma",
    "tcr-transduced",
    "tcr transduced",
    "tcr engineered",
)

IMMUNOGENICITY_COLUMNS = (
    "example_id",
    "example_unit",
    "task",
    "target_value",
    "ordinal_intensity",
    "ordinal_intensity_rank",
    "source_qualitative_result",
    "label_consistency_status",
    "peptide",
    "wt_peptide",
    "wt_peptide_provenance",
    "cedar_mutation_raw",
    "mutation_position",
    "mutation_type",
    "wt_edit_distance",
    "antigen_format",
    "antigen_delivery_mode",
    "antigen_delivery",
    "antigen_category",
    "antigen_origin",
    "antigen_origin_basis",
    "epitope_source_organism",
    "epitope_source_organism_iri",
    "assay_family",
    "immunogenicity_modality",
    "cytokine_or_readout",
    "assay_method",
    "response_measured",
    "quantitative_value",
    "quantitative_measurement",
    "measurement_inequality",
    "measurement_units",
    "n_subjects_tested",
    "n_subjects_positive",
    "reported_response_frequency_pct",
    "in_vivo_process_type",
    "in_vivo_process_type_raw",
    "in_vivo_exposure",
    "disease_context",
    "in_vitro_process_type",
    "in_vitro_process_type_raw",
    "culture_protocol",
    "effector_repertoire_type",
    "effector_tcr_name",
    "effector_cell_name",
    "effector_culture_condition",
    "apc_lineage",
    "apc_context",
    "apc_name",
    "apc_culture_condition",
    "mhc_allele",
    "mhc_allele_set",
    "mhc_allele_set_size",
    "mhc_allele_cardinality",
    "mhc_allele_set_provenance",
    "reported_mhc_name",
    "reported_mhc_class",
    "restriction_evidence_code",
    "mhc_assignment_status",
    "is_predicted_restriction",
    "mhc_species",
    "host_species",
    "is_chimeric_mhc_host",
    "mhc_construct_id",
    "mhc_groove_species",
    "mhc_stalk_species",
    "mhc_stalk_allele",
    "b2m_species",
    "is_chimeric_stalk",
    "effector_species",
    "effector_receptor_family",
    "coreceptor",
    "receptor_gene",
    "host_name",
    "host_mhc_genotype",
    "host_mhc_genotype_provenance",
    "donor_id",
    "pmhc_binding_confirmed",
    "source_assay_id",
    "source_dataset",
    "source_reference_id",
    "reference_pmid",
    "reference_year",
    "study_group_id",
    "cedar_present",
)

_BOOL_COLS = frozenset(
    {
        "target_value",
        "is_predicted_restriction",
        "is_chimeric_mhc_host",
        "is_chimeric_stalk",
        "pmhc_binding_confirmed",
        "cedar_present",
    }
)
_INT_COLS = frozenset(
    {
        "ordinal_intensity_rank",
        "mutation_position",
        "wt_edit_distance",
        "n_subjects_tested",
        "n_subjects_positive",
        "mhc_allele_set_size",
        "reference_year",
    }
)
_FLOAT_COLS = frozenset({"quantitative_value", "reported_response_frequency_pct"})

IMMUNOGENICITY_SCHEMA = pa.schema(
    [
        (
            name,
            pa.bool_()
            if name in _BOOL_COLS
            else pa.int64()
            if name in _INT_COLS
            else pa.float64()
            if name in _FLOAT_COLS
            else pa.string(),
        )
        for name in IMMUNOGENICITY_COLUMNS
    ]
)

EXCLUDED_SCHEMA = pa.schema(
    [
        ("source_assay_id", pa.string()),
        ("source_reference_id", pa.string()),
        ("assay_family", pa.string()),
        ("reason", pa.string()),
    ]
)

BIOPHYSICS_SCHEMA = pa.schema(
    [
        ("source_assay_id", pa.string()),
        ("source_reference_id", pa.string()),
        ("reference_pmid", pa.string()),
        ("peptide", pa.string()),
        ("reported_mhc_name", pa.string()),
        ("mhc_species", pa.string()),
        ("assay_method", pa.string()),
        ("response_measured", pa.string()),
        ("qualitative_measurement", pa.string()),
        ("quantitative_value", pa.float64()),
        ("quantitative_measurement", pa.string()),
        ("measurement_inequality", pa.string()),
        ("measurement_units", pa.string()),
        ("effector_tcr_name", pa.string()),
        ("cedar_present", pa.bool_()),
    ]
)


def classify_immunogenicity_modality(
    assay_family_name: str, assay_method: str, response_measured: str
) -> tuple[str, str]:
    """Return ``(immunogenicity_modality, cytokine_or_readout)`` for an assay."""
    if assay_family_name == "tcr_pmhc_biophysics":
        return "tcr_pmhc_biophysics", (response_measured or assay_method or "biophysics").strip()
    if assay_family_name == "pmhc_multimer":
        return "pmhc_multimer", "multimer_binding"
    resp = (response_measured or "").strip().casefold()
    meth = (assay_method or "").strip().casefold()
    if assay_family_name == "cytotoxicity" or "cytotox" in resp or "51cr" in meth:
        return "cytotoxicity", "cytotoxicity"
    if "degranulation" in resp or "cd107" in resp or "lamp-1" in resp:
        return "degranulation", "CD107A"
    if "proliferation" in resp or "thymidine" in meth or "cfse" in meth or "brdu" in meth:
        return "proliferation", "proliferation"
    if (
        "activation" in resp
        or "aim" in meth
        or any(marker in resp for marker in ("cd69", "cd137", "4-1bb", "ox40", "cd154", "cd40l"))
    ):
        return "activation_aim", "activation"
    if resp.endswith(" release") or assay_family_name == "soluble_factor_release":
        padded = f"{resp} "
        for token, canonical in _TH1_CYTOKINES:
            if token in padded:
                return "th1_cytokine", canonical
        for token, canonical in _TH2_CYTOKINES:
            if token in padded:
                return "th2_cytokine", canonical
        for token, canonical in _TH17_CYTOKINES:
            if token in padded:
                return "th17_cytokine", canonical
        for token, canonical in _TREG_CYTOKINES:
            if token in padded:
                return "treg_regulatory_cytokine", canonical
        return "other_cytokine", resp.removesuffix(" release").strip() or "cytokine"
    return "other_cellular_tcell", resp or "other"


def classify_in_vivo_process(process_type: str, disease: str) -> str:
    """Normalize ``1st in vivo Process | Process Type`` + disease context."""
    proc = (process_type or "").strip().casefold()
    dis = (disease or "").strip().casefold()
    if not proc and not dis:
        return "unreported"
    if "no immunization" in proc or "unprimed" in proc or "naive" in proc:
        return "no_immunization"
    if "prophylactic vaccination" in proc or "vaccin" in proc:
        return "vaccination"
    if "cancer" in proc or "tumor" in proc or "carcinoma" in dis or "melanoma" in dis:
        return "cancer"
    if "infectious disease" in proc or "infection" in proc:
        return "infectious_disease"
    if "allergy" in proc or "allergic" in proc:
        return "allergy"
    if "autoimmun" in proc or "autoimmun" in dis or "diabetes" in dis:
        return "autoimmunity"
    if "environmental exposure" in proc:
        return "environmental_exposure"
    if "administration in vivo" in proc:
        return "administration_in_vivo"
    return "other_in_vivo"


def classify_in_vitro_process(in_vitro_process: str) -> str:
    """Normalize ``In vitro Process | Process Type`` into priming vs recall vs ex-vivo."""
    proc = (in_vitro_process or "").strip().casefold()
    if not proc:
        return "ex_vivo_direct"
    if "primary induction" in proc or "primary priming" in proc:
        return "primary_induction_in_vitro"
    if "restimulation" in proc:
        return "restimulation_in_vitro"
    return "other_in_vitro"


def classify_effector_repertoire(
    effector_tcr_name: str, effector_cell_name: str, effector_culture_condition: str
) -> str:
    """Separate endogenous polyclonal repertoires from TCR clones/transduced lines (#947)."""
    if (effector_tcr_name or "").strip():
        return "tcr_clone_or_transduced"
    combined = f"{effector_cell_name or ''} {effector_culture_condition or ''}".casefold()
    if any(token in combined for token in _CLONE_TOKENS):
        return "tcr_clone_or_transduced"
    return "endogenous_polyclonal"


def classify_antigen_delivery_mode(
    antigen_object_type: str, epitope_relation: str, apc_culture_condition: str
) -> str:
    """Distinguish exogenous synthetic peptide pulsing from endogenous antigen processing."""
    obj = (antigen_object_type or "").strip().casefold()
    rel = (epitope_relation or "").strip().casefold()
    apc_cond = (apc_culture_condition or "").strip().casefold()
    if any(
        token in obj or token in apc_cond
        for token in (
            "minigene",
            "mrna",
            "dna",
            "transfect",
            "transduc",
            "infected",
            "tumor cell",
            "endogenous",
        )
    ):
        return "endogenous_processed"
    if obj == "linear peptide" and rel in {"epitope", "analog", ""}:
        return "exogenous_peptide"
    if obj in {"protein", "organism", "whole protein", "peptide pool", "cell", "lysate"} or rel in {
        "source antigen",
        "source organism",
    }:
        return "whole_protein_or_organism"
    if obj == "linear peptide":
        return "exogenous_peptide"
    return "other"


def classify_apc_lineage(apc_name: str) -> str:
    """Normalize ``Antigen Presenting Cell | Name`` into controlled APC lineages."""
    name = (apc_name or "").strip().casefold()
    if not name:
        return "unreported"
    if "pbmc" in name or "peripheral blood mononuclear" in name:
        return "pbmc"
    if "splenocyte" in name or "spleen" in name:
        return "splenocyte"
    if "ebv" in name or "lcl" in name or "721.221" in name or "jy" in name:
        return "ebv_lcl"
    if "dendritic" in name or re.search(r"\b(mo)?dc\b", name):
        return "dc"
    if "macrophage" in name:
        return "macrophage"
    if "monocyte" in name:
        return "monocyte"
    if re.search(r"\bt2\b", name):
        return "t2"
    if "k562" in name or "k-562" in name:
        return "k562"
    if "c1r" in name:
        return "c1r"
    if "b cell" in name or "b-cell" in name or "b lymphocyte" in name or "raji" in name:
        return "b_cell"
    if any(
        tok in name
        for tok in ("tumor", "melanoma", "carcinoma", "hela", "a549", "el4", "el-4", "p815")
    ):
        return "tumor_cell"
    return "other"


def classify_antigen_delivery(
    *,
    assay_family: str,
    antigen_delivery_mode: str,
) -> str | None:
    """Map T-cell assay delivery evidence to canonical nullable ``antigen_delivery`` (#1616)."""
    if assay_family == "pmhc_multimer":
        return "preformed_pmhc_multimer"
    mapping = {
        "endogenous_processed": "endogenous",
        "exogenous_peptide": "exogenous_peptide",
        "whole_protein_or_organism": "whole_protein_or_organism",
    }
    return mapping.get(antigen_delivery_mode)


def classify_culture_protocol(
    *,
    repertoire_type: str,
    in_vitro_process_raw: str,
    in_vitro_process_type: str,
    effector_culture_condition: str,
) -> str | None:
    """Map explicit culture/priming evidence to canonical nullable ``culture_protocol`` (#1616)."""
    if repertoire_type == "tcr_clone_or_transduced":
        return "clone_or_hybridoma"
    if in_vitro_process_type == "primary_induction_in_vitro":
        return "in_vitro_primed"
    if in_vitro_process_type == "restimulation_in_vitro":
        return "in_vitro_restimulated"
    cond = f"{in_vitro_process_raw or ''} {effector_culture_condition or ''}".casefold()
    if "direct ex vivo" in cond or "ex vivo" in cond:
        return "direct_ex_vivo"
    return None


def classify_in_vivo_exposure(in_vivo_process_type: str) -> str | None:
    """Map explicit in-vivo exposure context to canonical nullable ``in_vivo_exposure`` (#1616)."""
    mapping = {
        "no_immunization": "healthy_naive",
        "infectious_disease": "infection",
        "vaccination": "vaccination",
        "cancer": "cancer",
        "autoimmunity": "autoimmunity",
        "allergy": "allergy",
        "environmental_exposure": "environmental_exposure",
        "administration_in_vivo": "in_vivo_administration",
    }
    return mapping.get(in_vivo_process_type)


def classify_apc_context(
    *,
    assay_family: str,
    apc_lineage: str,
    apc_name: str,
) -> str | None:
    """Map explicit APC context to canonical nullable ``apc_context`` (#1616)."""
    raw_name = (apc_name or "").strip().casefold()
    if assay_family == "pmhc_multimer" and not raw_name:
        return "none_multimer"
    if not raw_name or apc_lineage == "unreported":
        return None
    if apc_lineage == "t2":
        return "t2_tap_deficient"
    if apc_lineage == "dc":
        if "monocyte" in raw_name or "modc" in raw_name or "mo-dc" in raw_name:
            return "modc"
        return "dc"
    if apc_lineage == "pbmc":
        return "pbmc"
    if apc_lineage == "ebv_lcl":
        return "b_lcl"
    if apc_lineage in {"k562", "c1r"} or "monoallelic" in raw_name:
        return "monoallelic_line"
    if apc_lineage == "tumor_cell":
        return "tumor_target"
    if apc_lineage in {"splenocyte", "macrophage", "monocyte", "b_cell"}:
        return apc_lineage
    return None


def classify_antigen_category(
    *,
    cedar_present: bool,
    cedar_mutation: str,
    epitope_origin_iri: str,
    epitope_organism: str,
    in_vivo_category: str,
    disease_context: str,
) -> str:
    """Classify antigen biological category (neoantigen, cancer, pathogen, allergen, self)."""
    if (cedar_mutation or "").strip():
        return "mutated_neoantigen"
    org = (epitope_organism or "").strip().casefold()
    dis = (disease_context or "").strip().casefold()
    is_human_origin = epitope_origin_iri == HUMAN_TAXON_IRI or "homo sapiens" in org
    if cedar_present:
        if not is_human_origin and any(
            v in org for v in ("virus", "hpv", "ebv", "hbv", "hcv", "merkel", "herpes")
        ):
            return "viral_oncoantigen"
        return "cancer_associated"
    if in_vivo_category == "allergy" or "allerg" in dis:
        return "allergen"
    if in_vivo_category == "autoimmunity" or (is_human_origin and "autoimmun" in dis):
        return "autoantigen"
    if is_human_origin:
        if in_vivo_category == "cancer":
            return "cancer_associated"
        return "human_self_unmutated"
    if org or epitope_origin_iri:
        return "pathogen_or_nonhuman"
    return "other"


def _derive_wt_peptide(
    peptide: str,
    *,
    cedar_mutation: str,
    start_pos: str,
    end_pos: str,
    related_object: str,
) -> tuple[str, str]:
    """Derive wild-type counterpart strictly when explicitly reported or coordinate-verified."""
    related = (related_object or "").strip().upper()
    if related and related != peptide and CANONICAL_PEPTIDE.fullmatch(related):
        return related, "reported_related_object"
    mut = (cedar_mutation or "").strip()
    if mut and start_pos.isdecimal() and end_pos.isdecimal():
        match = _MUTATION_SUB_RE.fullmatch(mut)
        if match:
            ref_aa, pos_str, alt_aa = match.groups()
            pos = int(pos_str)
            start = int(start_pos)
            end = int(end_pos)
            idx = pos - start
            if (
                start <= pos <= end
                and end - start + 1 == len(peptide)
                and 0 <= idx < len(peptide)
                and peptide[idx] == alt_aa
                and ref_aa != alt_aa
            ):
                wt = peptide[:idx] + ref_aa + peptide[idx + 1 :]
                return wt, "reconstructed_from_cedar_mutation_coords"
    return "", ""


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wt_mutant_diff(
    peptide: str,
    wt_peptide: str,
    *,
    raw_mutation_type: str = "",
    is_mutated: bool = False,
) -> tuple[int | None, str, int | None]:
    """Compute ``(mutation_position, mutation_type, wt_edit_distance)`` for WT/mutant pairs (#1711)."""
    raw_kind = (raw_mutation_type or "").strip().casefold()
    is_raw_indel = any(
        tok in raw_kind for tok in ("frameshift", "indel", "insertion", "deletion", "stoploss")
    )
    is_raw_missense = any(tok in raw_kind for tok in ("missense", "nonsynonymous", "snv"))
    if wt_peptide and wt_peptide != peptide:
        if len(peptide) == len(wt_peptide):
            diffs = [i + 1 for i, (w, m) in enumerate(zip(wt_peptide, peptide)) if w != m]
            edit_dist = len(diffs)
            mut_pos = diffs[0] if len(diffs) == 1 else None
            if is_raw_indel:
                mut_type = "indel_or_frameshift"
            elif len(diffs) == 1:
                mut_type = "snv_missense"
            else:
                mut_type = "multi_aa_substitution"
            return mut_pos, mut_type, edit_dist
        return None, "indel_or_frameshift", _levenshtein_distance(wt_peptide, peptide)
    if is_raw_indel:
        return None, "indel_or_frameshift", None
    if is_raw_missense:
        return None, "snv_missense", None
    if is_mutated:
        return None, "unknown", None
    return None, "unmutated", None


_VIRAL_SUBTYPE_RE = re.compile(r"\b(?:h\d{1,2}n\d{1,2}|zikv|denv|ebov|lasv|sars-cov|mcpyv)\b")

_VIRAL_TOKENS: tuple[str, ...] = (
    "virus",
    "viral",
    "phage",
    "coronavirus",
    "sars",
    "mers",
    "influenza",
    "hepatitis ",
    "hepacivirus",
    "flavivirus",
    "dengue",
    "zika",
    "west nile",
    "yellow fever",
    "ebola",
    "marburg",
    "lassa",
    "hiv",
    "siv",
    "htlv",
    "hpv",
    "ebv",
    "cmv",
    "hsv",
    "vzv",
    "hhv",
    "herpes",
    "papilloma",
    "polyoma",
    "adeno",
    "pox",
    "vaccinia",
    "variola",
    "monkeypox",
    "measles",
    "mumps",
    "rubella",
    "rabies",
    "polio",
    "enterovirus",
    "rhinovirus",
    "rotavirus",
    "norovirus",
    "chikungunya",
    "hantavirus",
    "rift valley",
    "crimean",
    "nipah",
    "hendra",
    "respiratory syncytial",
    "metapneumovirus",
    "parainfluenza",
    "cytomegalovirus",
    "epstein",
    "varicella",
    "merkel cell",
    "simian immunodeficiency",
    "feline immunodeficiency",
    "equine infectious",
    "foot-and-mouth",
    "bluetongue",
    "african swine fever",
    "classical swine",
    "bovine viral",
    "porcine reproductive",
    "newcastle disease",
    "marek",
    "rous sarcoma",
    "murine leukemia",
    "vesicular stomatitis",
    "sindbis",
    "semliki",
    "ross river",
    "japanese encephalitis",
    "tick-borne encephalitis",
    "st. louis encephalitis",
    "murray valley",
    "kyasanur",
    "omsk",
    "pichinde",
    "junin",
    "machupo",
    "lymphocytic choriomeningitis",
    "borna",
    "lentivirus",
    "retrovirus",
    "orthopox",
    "betaherpes",
    "alphaherpes",
    "gammaherpes",
    "orthoflavivirus",
    "orthohantavirus",
    "orthobunyavirus",
    "orthohepadnavirus",
    "orthohepevirus",
    "orthomyxovirus",
    "paramyxovirus",
    "rhabdovirus",
    "filovirus",
    "arenavirus",
    "bunyavirus",
    "togavirus",
    "picornavirus",
    "calicivirus",
    "reovirus",
    "parvovirus",
    "circovirus",
    "anellovirus",
    "astrovirus",
    "hepadnavirus",
    "deltavirus",
    "mammarenavirus",
    "henipavirus",
    "lyssavirus",
    "morbillivirus",
    "respirovirus",
    "rubulavirus",
    "pneumovirus",
    "orthopneumovirus",
    "mardivirus",
    "simplexvirus",
    "varicellovirus",
    "lymphocryptovirus",
    "rhadinovirus",
    "roseolovirus",
    "alphapapillomavirus",
    "betapapillomavirus",
    "alphapolyomavirus",
    "betapolyomavirus",
    "mastadenovirus",
    "vesiculovirus",
    "alphavirus",
    "phlebovirus",
    "nairovirus",
    "orbivirus",
    "cardiovirus",
    "aphthovirus",
    "hepatovirus",
    "parechovirus",
    "kobuvirus",
    "sapovirus",
    "betacoronavirus",
    "alphacoronavirus",
    "gammacoronavirus",
    "deltacoronavirus",
    "pegivirus",
    "pestivirus",
    "primate t-lymphotropic",
    "human immunodeficiency",
    "human t-cell",
    "human t-lymphotropic",
    "avian leukosis",
    "bovine leukemia",
    "feline leukemia",
    "jaagsiekte",
    "visna",
    "caprine arthritis",
    "mason-pfizer",
    "mouse mammary tumor",
)

_BACTERIAL_TOKENS: tuple[str, ...] = (
    "mycobacterium",
    "mycolicibacterium",
    "mycolicibacter",
    "bordetella",
    "clostridium",
    "clostridioides",
    "burkholderia",
    "francisella",
    "salmonella",
    "escherichia",
    "staphylococcus",
    "streptococcus",
    "pseudomonas",
    "chlamydia",
    "chlamydophila",
    "listeria",
    "brucella",
    "bacillus",
    "yersinia",
    "borrelia",
    "borreliella",
    "treponema",
    "neisseria",
    "haemophilus",
    "helicobacter",
    "campylobacter",
    "vibrio",
    "shigella",
    "klebsiella",
    "enterococcus",
    "acinetobacter",
    "legionella",
    "coxiella",
    "rickettsia",
    "orientia",
    "ehrlichia",
    "anaplasma",
    "bartonella",
    "mycoplasma",
    "ureaplasma",
    "corynebacterium",
    "nocardia",
    "actinomyces",
    "propionibacterium",
    "cutibacterium",
    "bacteroides",
    "prevotella",
    "porphyromonas",
    "fusobacterium",
    "lactobacillus",
    "bifidobacterium",
    "akkermansia",
    "faecalibacterium",
    "roseburia",
    "ruminococcus",
    "peptostreptococcus",
    "veillonella",
    "pasteurella",
    "mannheimia",
    "moraxella",
    "stenotrophomonas",
    "serratia",
    "proteus",
    "enterobacter",
    "citrobacter",
    "morganella",
    "providencia",
    "aeromonas",
    "edwardsiella",
    "cronobacter",
    "pantoea",
    "ralstonia",
    "cupriavidus",
    "achromobacter",
    "alcaligenes",
    "leptospira",
    "brachyspira",
    "spirochaeta",
    "gardnerella",
    "mobiluncus",
    "tropheryma",
    "rhodococcus",
    "prescottella",
    "lederbergia",
    "gordonia",
    "tsukamurella",
    "streptomyces",
    "bacterium",
    "bacteria",
    "lactococcus",
    "leuconostoc",
    "pediococcus",
    "weissella",
    "micrococcus",
    "kocuria",
    "rothia",
    "granulicatella",
    "abiotrophia",
    "gemella",
    "eubacterium",
    "blautia",
    "coprococcus",
    "dorea",
    "lachnospira",
    "oscillibacter",
    "parabacteroides",
    "alistipes",
    "odoribacter",
    "barnesiella",
    "tannerella",
    "capnocytophaga",
    "kingella",
    "eikenella",
    "cardiobacterium",
    "aggregatibacter",
    "actinobacillus",
    "chromobacterium",
    "elizabethkingia",
    "chryseobacterium",
    "flavobacterium",
    "sphingomonas",
    "methylobacterium",
    "ochrobactrum",
    "agrobacterium",
    "rhizobium",
    "sinorhizobium",
    "caulobacter",
    "paracoccus",
    "rhodobacter",
    "desulfovibrio",
    "geobacter",
    "synechococcus",
    "thermus",
    "deinococcus",
    "archaea",
    "methanobrevibacter",
    "halobacterium",
    "sulfolobus",
    "pyrococcus",
    "wolbachia",
    "erwinia",
    "xanthomonas",
    "paenibacillus",
    "brevibacillus",
    "geobacillus",
    "lysinibacillus",
    "finegoldia",
    "parvimonas",
    "anaerococcus",
    "peptoniphilus",
    "dialister",
    "megasphaera",
    "erysipelothrix",
    "eggerthella",
    "collinsella",
    "atopobium",
    "shewanella",
    "sutterella",
    "oxalobacter",
    "delftia",
    "comamonas",
    "acidovorax",
    "lawsonia",
    "bilophila",
    "piscirickettsia",
)

_FUNGAL_TOKENS: tuple[str, ...] = (
    "aspergillus",
    "candida",
    "cryptococcus",
    "alternaria",
    "cladosporium",
    "penicillium",
    "fusarium",
    "histoplasma",
    "coccidioides",
    "blastomyces",
    "paracoccidioides",
    "talaromyces",
    "pneumocystis",
    "malassezia",
    "trichophyton",
    "microsporum",
    "epidermophyton",
    "sporothrix",
    "saccharomyces",
    "schizosaccharomyces",
    "pichia",
    "komagataella",
    "kluyveromyces",
    "yarrowia",
    "debaryomyces",
    "rhodotorula",
    "trichosporon",
    "geotrichum",
    "mucor",
    "rhizopus",
    "lichtheimia",
    "absidia",
    "scedosporium",
    "lomentospora",
    "exophiala",
    "cladophialophora",
    "fonsecaea",
    "curvularia",
    "bipolaris",
    "exserohilum",
    "stachybotrys",
    "neurospora",
    "magnaporthe",
    "botrytis",
    "ustilago",
    "puccinia",
    "agaricus",
    "coprinus",
    "pleurotus",
    "lentinula",
    "ganoderma",
    "epicoccum",
    "helminthosporium",
    "aureobasidium",
    "paecilomyces",
    "acremonium",
    "trichoderma",
    "beauveria",
    "fungus",
    "fungi",
    "yeast",
    "microsporidia",
    "encephalitozoon",
    "enterocytozoon",
)

_PARASITIC_TOKENS: tuple[str, ...] = (
    "plasmodium",
    "toxoplasma",
    "trypanosoma",
    "leishmania",
    "schistosoma",
    "giardia",
    "entamoeba",
    "cryptosporidium",
    "babesia",
    "theileria",
    "eimeria",
    "neospora",
    "sarcocystis",
    "trichomonas",
    "naegleria",
    "acanthamoeba",
    "cyclospora",
    "isospora",
    "balantidium",
    "blastocystis",
    "brugia",
    "wuchereria",
    "onchocerca",
    "loa loa",
    "dirofilaria",
    "trichinella",
    "trichuris",
    "ascaris",
    "toxocara",
    "anisakis",
    "ancylostoma",
    "necator",
    "strongyloides",
    "enterobius",
    "haemonchus",
    "ostertagia",
    "teladorsagia",
    "trichostrongylus",
    "fasciola",
    "clonorchis",
    "opisthorchis",
    "paragonimus",
    "taenia",
    "echinococcus",
    "hymenolepis",
    "heligmosomoides",
    "nippostrongylus",
    "litomosoides",
    "caenorhabditis",
    "nematode",
    "cestode",
    "trematode",
    "helminth",
    "protozoa",
)

_VERTEBRATE_TAXON_SPECIES: dict[str, str] = {
    "NCBITaxon_9606": "Homo sapiens",
    "NCBITaxon_10090": "Mus musculus",
    "NCBITaxon_10116": "Rattus norvegicus",
    "NCBITaxon_9913": "Bos taurus",
    "NCBITaxon_72004": "Bos mutus",
    "NCBITaxon_9031": "Gallus gallus",
    "NCBITaxon_9823": "Sus scrofa",
    "NCBITaxon_9940": "Ovis aries",
    "NCBITaxon_9925": "Capra hircus",
    "NCBITaxon_9796": "Equus caballus",
    "NCBITaxon_9615": "Canis lupus familiaris",
    "NCBITaxon_9612": "Canis lupus familiaris",
    "NCBITaxon_9685": "Felis catus",
    "NCBITaxon_9986": "Oryctolagus cuniculus",
    "NCBITaxon_10141": "Cavia porcellus",
    "NCBITaxon_9544": "Macaca mulatta",
    "NCBITaxon_9541": "Macaca fascicularis",
    "NCBITaxon_9598": "Pan troglodytes",
    "NCBITaxon_10036": "Mesocricetus auratus",
}

_VERTEBRATE_NAME_SPECIES: tuple[tuple[str, str], ...] = (
    ("homo sapiens", "Homo sapiens"),
    ("mus musculus", "Mus musculus"),
    ("rattus norvegicus", "Rattus norvegicus"),
    ("bos taurus", "Bos taurus"),
    ("bos mutus", "Bos mutus"),
    ("gallus gallus", "Gallus gallus"),
    ("sus scrofa", "Sus scrofa"),
    ("ovis aries", "Ovis aries"),
    ("capra hircus", "Capra hircus"),
    ("equus caballus", "Equus caballus"),
    ("canis lupus", "Canis lupus familiaris"),
    ("canis familiaris", "Canis lupus familiaris"),
    ("felis catus", "Felis catus"),
    ("oryctolagus cuniculus", "Oryctolagus cuniculus"),
    ("cavia porcellus", "Cavia porcellus"),
    ("macaca mulatta", "Macaca mulatta"),
    ("macaca fascicularis", "Macaca fascicularis"),
    ("pan troglodytes", "Pan troglodytes"),
    ("mesocricetus auratus", "Mesocricetus auratus"),
    ("gorilla gorilla", "Gorilla gorilla"),
    ("papio ", "Papio"),
    ("chlorocebus", "Chlorocebus"),
    ("danio rerio", "Danio rerio"),
    ("xenopus ", "Xenopus"),
    ("salmo salar", "Salmo salar"),
    ("tetronarce californica", "Tetronarce californica"),
)


def _normalize_vertebrate_species(org: str, iri: str) -> str:
    iri_tail = (iri or "").strip().rsplit("/", 1)[-1]
    if iri_tail in _VERTEBRATE_TAXON_SPECIES:
        return _VERTEBRATE_TAXON_SPECIES[iri_tail]
    low = (org or "").strip().casefold()
    for token, canonical in _VERTEBRATE_NAME_SPECIES:
        if token in low:
            return canonical
    return ""


def _canonical_host_species_for_origin(host_species: str) -> str:
    hs = (host_species or "").strip()
    if not hs:
        return ""
    matched = _normalize_vertebrate_species(hs, "")
    return matched or hs


def classify_antigen_origin(
    *,
    cedar_mutation: str = "",
    epitope_source_organism: str = "",
    epitope_source_organism_iri: str = "",
    assay_antigen_source_organism: str = "",
    assay_antigen_source_organism_iri: str = "",
    host_species: str = "",
) -> tuple[str, str]:
    """Classify species-generalizing ``(antigen_origin, antigen_origin_basis)`` (#1711).

    Evaluates mutated neoantigens and infectious pathogens before comparing
    vertebrate source species against ``host_species``, so human proteins tested
    in mouse hosts are honestly marked ``other_foreign`` (xenogeneic) while
    syngeneic human-in-human or mouse-in-mouse self proteins map to ``host_self``.
    """
    if (cedar_mutation or "").strip():
        return "somatic_neoantigen", "somatic_mutation_reported"

    org = (epitope_source_organism or "").strip()
    iri = (epitope_source_organism_iri or "").strip()
    fallback_prefix = ""
    if not org and not iri:
        org = (assay_antigen_source_organism or "").strip()
        iri = (assay_antigen_source_organism_iri or "").strip()
        if org or iri:
            fallback_prefix = "assay_antigen_organism_fallback:"

    if not org and not iri:
        return "unknown", "unreported"
    low = org.casefold()
    if low in {"unidentified", "unknown", "unclassified"} or iri.endswith("NCBITaxon_32644"):
        return "unknown", "unreported"
    if "synthetic" in low or "artificial" in low or iri.endswith("NCBITaxon_32630"):
        return "synthetic", f"{fallback_prefix}organism_taxonomy_synthetic"
    if _VIRAL_SUBTYPE_RE.search(low) or any(tok in low for tok in _VIRAL_TOKENS):
        return "viral", f"{fallback_prefix}organism_taxonomy_viral"
    if any(tok in low for tok in _BACTERIAL_TOKENS):
        return "bacterial", f"{fallback_prefix}organism_taxonomy_bacterial"
    if any(tok in low for tok in _FUNGAL_TOKENS):
        return "fungal", f"{fallback_prefix}organism_taxonomy_fungal"
    if any(tok in low for tok in _PARASITIC_TOKENS):
        return "parasitic_or_protozoan", f"{fallback_prefix}organism_taxonomy_parasitic"

    src_species = _normalize_vertebrate_species(org, iri)
    if src_species:
        norm_host = _canonical_host_species_for_origin(host_species)
        if not norm_host:
            return "unknown", f"{fallback_prefix}host_species_unreported_for_vertebrate_source"
        if src_species.casefold() == norm_host.casefold():
            return "host_self", f"{fallback_prefix}same_species_as_host"
        return "other_foreign", f"{fallback_prefix}xenogeneic_vertebrate_vs_host"

    return "other_foreign", f"{fallback_prefix}organism_taxonomy_other_foreign"


def _resolve_host_mhc_genotype(
    *,
    raw_host_mhc: str,
    resolved_mhc,
) -> tuple[str, str]:
    parsed = parse_mhc_allele_list(raw_host_mhc)
    if parsed:
        return ";".join(parsed), "iedb_host_mhc_present"
    if resolved_mhc.mhc_allele_set_provenance == "inbred_strain_haplotype" and (
        resolved_mhc.mhc_allele_set
    ):
        return resolved_mhc.mhc_allele_set, "inbred_strain_haplotype"
    return "", ""


def _build_iedb_immunogenicity_row(
    metadata: dict,
    cells: dict,
    *,
    resolved_mhc,
    host_species: str,
    n_tested: int | None,
    n_positive: int | None,
    target_value: bool,
    enrichment: dict | None = None,
) -> dict:
    """Single shared row builder for both streaming iteration and Parquet writing (#1722)."""
    family = metadata["assay_family"]
    peptide = cells["Epitope | Name"]
    ordinal_label, ordinal_rank = _ORDINAL_RANK[metadata["qualitative_measurement"]]
    modality, readout = classify_immunogenicity_modality(
        family, metadata["assay_method"], metadata["response_measured"]
    )
    in_vivo_raw = cells.get("1st in vivo Process | Process Type", "")
    disease_raw = cells.get("1st in vivo Process | Disease", "")
    in_vivo_norm = classify_in_vivo_process(in_vivo_raw, disease_raw)
    in_vitro_raw = metadata["in_vitro_process_type"]
    in_vitro_norm = classify_in_vitro_process(in_vitro_raw)
    tcr_name = cells.get("Effector Cell | TCR Name", "")
    repertoire_type = classify_effector_repertoire(
        tcr_name, metadata["effector_cell_name"], metadata["effector_culture_condition"]
    )
    delivery_mode = classify_antigen_delivery_mode(
        metadata["antigen_object_type"],
        cells["Assay Antigen | Epitope Relation"],
        metadata["apc_culture_condition"],
    )
    apc_lineage = classify_apc_lineage(metadata["apc_name"])
    cedar_mutation = cells.get("CEDAR::Epitope | Mutation", "")
    wt_peptide, wt_prov = _derive_wt_peptide(
        peptide,
        cedar_mutation=cedar_mutation,
        start_pos=cells.get("Epitope | Starting Position", ""),
        end_pos=cells.get("Epitope | Ending Position", ""),
        related_object=cells.get("Epitope | Related Object", ""),
    )
    antigen_category = classify_antigen_category(
        cedar_present=metadata["cedar_present"],
        cedar_mutation=cedar_mutation,
        epitope_origin_iri=cells["Epitope | Source Organism IRI"],
        epitope_organism=cells.get("Epitope | Source Organism", ""),
        in_vivo_category=in_vivo_norm,
        disease_context=disease_raw,
    )
    antigen_origin, antigen_origin_basis = classify_antigen_origin(
        cedar_mutation=cedar_mutation,
        epitope_source_organism=cells.get("Epitope | Source Organism", ""),
        epitope_source_organism_iri=cells["Epitope | Source Organism IRI"],
        assay_antigen_source_organism=cells.get("Assay Antigen | Source Organism", ""),
        assay_antigen_source_organism_iri=cells.get("Assay Antigen | Source Organism IRI", ""),
        host_species=host_species,
    )
    mut_pos, mut_type, edit_dist = compute_wt_mutant_diff(
        peptide,
        wt_peptide,
        is_mutated=bool(cedar_mutation.strip()),
    )
    host_mhc_genotype, host_mhc_genotype_prov = _resolve_host_mhc_genotype(
        raw_host_mhc=cells.get("Host | MHC Present", ""),
        resolved_mhc=resolved_mhc,
    )
    donor_id = ""
    epitope_org = cells.get("Epitope | Source Organism", "")
    epitope_org_iri = cells["Epitope | Source Organism IRI"]

    # Optional in-place author-table enrichment when paired external screens are loaded (#1711).
    if enrichment:
        pmid = metadata["reference_pmid"]
        if pmid == "38633261" and target_value and resolved_mhc.experimental_mhc_allele:
            imp_hit = (enrichment.get("improve_pos_by_key") or {}).get(
                (peptide, resolved_mhc.experimental_mhc_allele)
            )
            if imp_hit is not None:
                if not wt_peptide and imp_hit["wt_peptide"]:
                    wt_peptide = imp_hit["wt_peptide"]
                    wt_prov = imp_hit["wt_peptide_provenance"]
                elif not wt_prov and imp_hit["wt_peptide_provenance"]:
                    wt_prov = imp_hit["wt_peptide_provenance"]
                if not cedar_mutation and imp_hit["cedar_mutation_raw"]:
                    cedar_mutation = imp_hit["cedar_mutation_raw"]
                mut_pos = imp_hit["mutation_position"]
                mut_type = imp_hit["mutation_type"]
                edit_dist = imp_hit["wt_edit_distance"]
                antigen_origin = "somatic_neoantigen"
                antigen_origin_basis = "external_source_curated"
                antigen_category = "mutated_neoantigen"
                if not epitope_org:
                    epitope_org = "Homo sapiens"
                    epitope_org_iri = HUMAN_TAXON_IRI
                if imp_hit["donor_id"]:
                    donor_id = imp_hit["donor_id"]
                if not host_mhc_genotype and imp_hit["host_mhc_genotype"]:
                    host_mhc_genotype = imp_hit["host_mhc_genotype"]
                    host_mhc_genotype_prov = imp_hit["host_mhc_genotype_provenance"]
                if not disease_raw and imp_hit["disease_context"]:
                    disease_raw = imp_hit["disease_context"]
        elif not wt_peptide and (
            metadata["cedar_present"] or antigen_origin == "somatic_neoantigen"
        ):
            g_hit = (enrichment.get("gartner_wt_by_peptide") or {}).get(peptide)
            if g_hit is not None:
                g_wt, g_pos, g_type, g_ed, g_aa = g_hit
                wt_peptide = g_wt
                wt_prov = "author_reported_wt_counterpart"
                mut_pos = g_pos
                mut_type = g_type
                edit_dist = g_ed
                if not cedar_mutation and g_aa:
                    cedar_mutation = g_aa
                if antigen_origin == "unknown":
                    antigen_origin = "somatic_neoantigen"
                    antigen_origin_basis = "external_source_curated"

    mhc_status = (
        "single_allele_experimental_restriction_evidence"
        if resolved_mhc.experimental_mhc_allele is not None
        else "predicted_restriction_only"
        if resolved_mhc.is_predicted_restriction
        else resolved_mhc.mhc_allele_set_provenance
    )
    mhc_domains = resolve_mhc_construct_domains(
        host_name=metadata["host_name"],
        apc_name=metadata["apc_name"],
        mhc_species=resolved_mhc.mhc_species,
        host_species=host_species,
        mhc_class=metadata["reported_mhc_class"],
    )
    effector_receptor = classify_effector_receptor_family(
        effector_cell_name=metadata["effector_cell_name"],
        effector_tcr_name=tcr_name,
        effector_culture_condition=metadata["effector_culture_condition"],
        assay_method=metadata["assay_method"],
        response_measured=metadata["response_measured"],
        reported_mhc_name=cells["MHC Restriction | Name"],
    )
    coreceptor, receptor_gene = resolve_canonical_coreceptor(
        effector_receptor_family=effector_receptor,
        effector_cell_name=metadata["effector_cell_name"],
        effector_tcr_name=tcr_name,
        effector_culture_condition=metadata["effector_culture_condition"],
        assay_method=metadata["assay_method"],
        response_measured=metadata["response_measured"],
    )
    antigen_delivery = classify_antigen_delivery(
        assay_family=family,
        antigen_delivery_mode=delivery_mode,
    )
    culture_protocol = classify_culture_protocol(
        repertoire_type=repertoire_type,
        in_vitro_process_raw=in_vitro_raw,
        in_vitro_process_type=in_vitro_norm,
        effector_culture_condition=metadata["effector_culture_condition"],
    )
    in_vivo_exposure = classify_in_vivo_exposure(in_vivo_norm)
    apc_context = classify_apc_context(
        assay_family=family,
        apc_lineage=apc_lineage,
        apc_name=metadata["apc_name"],
    )
    return {
        "example_id": f"iedb:tcell:{metadata['source_assay_id']}",
        "example_unit": "assay",
        "task": TASK,
        "target_value": target_value,
        "ordinal_intensity": ordinal_label,
        "ordinal_intensity_rank": ordinal_rank,
        "source_qualitative_result": metadata["qualitative_measurement"],
        "label_consistency_status": (
            "agrees_with_reported_subject_count"
            if n_positive is not None
            else "subject_count_not_reported"
        ),
        "peptide": peptide,
        "wt_peptide": wt_peptide,
        "wt_peptide_provenance": wt_prov,
        "cedar_mutation_raw": cedar_mutation,
        "mutation_position": mut_pos,
        "mutation_type": mut_type,
        "wt_edit_distance": edit_dist,
        "antigen_format": (
            "direct_linear_peptide"
            if metadata["antigen_object_type"] == "Linear peptide"
            and cells["Assay Antigen | Epitope Relation"] == "Epitope"
            and cells["Assay Antigen | Name"] == peptide
            else "indirect_or_processed_antigen"
        ),
        "antigen_delivery_mode": delivery_mode,
        "antigen_delivery": antigen_delivery,
        "antigen_category": antigen_category,
        "antigen_origin": antigen_origin,
        "antigen_origin_basis": antigen_origin_basis,
        "epitope_source_organism": epitope_org,
        "epitope_source_organism_iri": epitope_org_iri,
        "assay_family": family,
        "immunogenicity_modality": modality,
        "cytokine_or_readout": readout,
        "assay_method": metadata["assay_method"],
        "response_measured": metadata["response_measured"],
        "quantitative_value": _parse_optional_float(metadata["quantitative_measurement"]),
        "quantitative_measurement": metadata["quantitative_measurement"],
        "measurement_inequality": metadata["measurement_inequality"],
        "measurement_units": metadata["measurement_units"],
        "n_subjects_tested": n_tested,
        "n_subjects_positive": n_positive,
        "reported_response_frequency_pct": _parse_optional_float(
            cells.get("Assay | Response Frequency (%)", "")
        ),
        "in_vivo_process_type": in_vivo_norm,
        "in_vivo_process_type_raw": in_vivo_raw,
        "in_vivo_exposure": in_vivo_exposure,
        "disease_context": disease_raw,
        "in_vitro_process_type": in_vitro_norm,
        "in_vitro_process_type_raw": in_vitro_raw,
        "culture_protocol": culture_protocol,
        "effector_repertoire_type": repertoire_type,
        "effector_tcr_name": tcr_name,
        "effector_cell_name": metadata["effector_cell_name"],
        "effector_culture_condition": metadata["effector_culture_condition"],
        "apc_lineage": apc_lineage,
        "apc_context": apc_context,
        "apc_name": metadata["apc_name"],
        "apc_culture_condition": metadata["apc_culture_condition"],
        "mhc_allele": resolved_mhc.experimental_mhc_allele,
        "mhc_allele_set": resolved_mhc.mhc_allele_set,
        "mhc_allele_set_size": resolved_mhc.mhc_allele_set_size,
        "mhc_allele_cardinality": resolved_mhc.mhc_allele_cardinality,
        "mhc_allele_set_provenance": resolved_mhc.mhc_allele_set_provenance,
        "reported_mhc_name": cells["MHC Restriction | Name"],
        "reported_mhc_class": metadata["reported_mhc_class"],
        "restriction_evidence_code": metadata["restriction_evidence_code"],
        "mhc_assignment_status": mhc_status,
        "is_predicted_restriction": resolved_mhc.is_predicted_restriction,
        "mhc_species": resolved_mhc.mhc_species,
        "host_species": host_species,
        "is_chimeric_mhc_host": resolved_mhc.is_chimeric_mhc_host,
        "mhc_construct_id": mhc_domains.construct_id,
        "mhc_groove_species": mhc_domains.mhc_groove_species,
        "mhc_stalk_species": mhc_domains.mhc_stalk_species,
        "mhc_stalk_allele": mhc_domains.mhc_stalk_allele,
        "b2m_species": mhc_domains.b2m_species,
        "is_chimeric_stalk": mhc_domains.is_chimeric_stalk,
        "effector_species": host_species,
        "effector_receptor_family": effector_receptor,
        "coreceptor": coreceptor,
        "receptor_gene": receptor_gene,
        "host_name": metadata["host_name"],
        "host_mhc_genotype": host_mhc_genotype,
        "host_mhc_genotype_provenance": host_mhc_genotype_prov,
        "donor_id": donor_id,
        "pmhc_binding_confirmed": None,
        "source_assay_id": metadata["source_assay_id"],
        "source_dataset": "IEDB",
        "source_reference_id": metadata["source_reference_id"],
        "reference_pmid": metadata["reference_pmid"],
        "reference_year": _parse_reference_year(cells.get("Reference | Date", "")),
        "study_group_id": metadata["source_reference_id"],
        "cedar_present": metadata["cedar_present"],
    }


_REF_YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d{2}|2100)\b")


def _parse_reference_year(value: str) -> int | None:
    """Extract a 4-digit publication year from IEDB/CEDAR ``Reference | Date`` (#1780)."""
    text = (value or "").strip()
    if not text:
        return None
    m = _REF_YEAR_RE.search(text)
    if m is None:
        return None
    return int(m.group(1))


def _parse_optional_int(value: str) -> tuple[int | None, bool]:
    if not value:
        return None, True
    if not value.isascii() or not value.isdecimal():
        return None, False
    number = int(value)
    if number > 2**63 - 1:
        return None, False
    return number, True


def _parse_optional_float(value: str) -> float | None:
    if not value:
        return None
    cleaned = value.strip().lstrip("<>=").strip()
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _file_digest(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _flush(writer, path: Path, rows: list[dict], schema: pa.Schema):
    if writer is None:
        writer = pq.ParquetWriter(path, schema, compression="zstd")
    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    rows.clear()
    return writer


def _species_matches(
    species_filter: str | Collection[str] | None, *, host_species: str, mhc_species: str
) -> bool:
    if species_filter is None or species_filter == "all":
        return True
    if isinstance(species_filter, str):
        targets = {species_filter.strip().casefold()}
    else:
        targets = {str(s).strip().casefold() for s in species_filter if str(s).strip()}
    if not targets or "all" in targets:
        return True
    if "human" in targets:
        targets.add("homo sapiens")
    if "mouse" in targets:
        targets.add("mus musculus")
    candidates = {s.casefold() for s in (host_species, mhc_species) if s}
    return bool(candidates & targets)


def iter_tcell_immunogenicity_assays(
    *,
    species_filter: str | Collection[str] | None = "all",
    include_biophysics: bool = False,
    iedb_path=None,
    cedar_path=None,
    data_root=None,
    catalog_path=None,
    source_verification_mode: str = "pinned",
    reconciliation_out: dict | None = None,
    external_sources_dir=None,
    improve_path=None,
    jci_mcc_path=None,
    gartner_training_path=None,
    gartner_testing_path=None,
    verify_external_pins: bool = True,
) -> Iterator[dict]:
    """Yield enriched, multi-modality, multi-species T-cell immunogenicity rows."""
    external_rows: list[dict] = []
    enrichment: dict | None = None
    if any(
        p is not None
        for p in (
            external_sources_dir,
            improve_path,
            jci_mcc_path,
            gartner_training_path,
            gartner_testing_path,
        )
    ):
        from .tcell_sources import load_external_tcell_datasets

        external_rows, enrichment = load_external_tcell_datasets(
            external_sources_dir,
            improve_path=improve_path,
            jci_mcc_path=jci_mcc_path,
            gartner_training_path=gartner_training_path,
            gartner_testing_path=gartner_testing_path,
            verify_pin=verify_external_pins,
        )

    seen_pmid_pep_mhc_target: set[tuple[str, str, str, bool]] = set()
    seen_pep_target: set[tuple[str, bool]] = set()

    for metadata, cells in _iter_assays_with_cells(
        iedb_path=iedb_path,
        cedar_path=cedar_path,
        data_root=data_root,
        catalog_path=catalog_path,
        extra_fields=_REQUIRED_PEPTIDE_FIELDS,
        optional_fields=_OPTIONAL_CONTEXT_FIELDS,
        cedar_extra_fields=_CEDAR_OPTIONAL_FIELDS,
        source_verification_mode=source_verification_mode,
        reconciliation_out=reconciliation_out,
    ):
        family = metadata["assay_family"]
        if family == "tcr_pmhc_biophysics" and not include_biophysics:
            continue
        peptide = cells["Epitope | Name"]
        if (
            cells["Epitope | Object Type"] != "Linear peptide"
            or CANONICAL_PEPTIDE.fullmatch(peptide) is None
            or cells["Epitope | Modified residues"]
            or cells["Epitope | Modifications"]
            or metadata["qualitative_measurement"] not in QUALITATIVE_RESULTS
        ):
            continue

        resolved_mhc = resolve_condition_mhc_genotype(
            reported_mhc_name=cells["MHC Restriction | Name"],
            restriction_evidence_code=metadata["restriction_evidence_code"],
            reported_mhc_class=metadata["reported_mhc_class"],
            host_mhc_types=cells.get("Host | MHC Present", ""),
            apc_name=metadata["apc_name"],
            host_name=metadata["host_name"],
        )
        host_species = resolved_mhc.host_species or infer_host_species(metadata["host_name"])
        if not _species_matches(
            species_filter, host_species=host_species, mhc_species=resolved_mhc.mhc_species
        ):
            continue

        n_tested, tested_ok = _parse_optional_int(metadata["reported_n_subjects_tested"])
        n_positive, pos_ok = _parse_optional_int(metadata["reported_n_subjects_positive"])
        target_value = metadata["qualitative_measurement"] != "Negative"
        if not tested_ok or not pos_ok:
            continue
        if n_tested is not None and n_positive is not None and n_positive > n_tested:
            continue
        if n_positive is not None and target_value != (n_positive > 0):
            continue

        row = _build_iedb_immunogenicity_row(
            metadata,
            cells,
            resolved_mhc=resolved_mhc,
            host_species=host_species,
            n_tested=n_tested,
            n_positive=n_positive,
            target_value=target_value,
            enrichment=enrichment,
        )
        if external_rows:
            seen_pmid_pep_mhc_target.add(
                (row["reference_pmid"], row["peptide"], row["mhc_allele"] or "", target_value)
            )
            seen_pep_target.add((row["peptide"], target_value))
        yield row

    for ext_row in external_rows:
        if not _species_matches(
            species_filter,
            host_species=ext_row["host_species"],
            mhc_species=ext_row["mhc_species"],
        ):
            continue
        if _is_external_row_deduplicated(
            ext_row,
            seen_pmid_pep_mhc_target=seen_pmid_pep_mhc_target,
            seen_pep_target=seen_pep_target,
        ):
            continue
        yield ext_row


def _is_external_row_deduplicated(
    ext_row: dict,
    *,
    seen_pmid_pep_mhc_target: set[tuple[str, str, str, bool]],
    seen_pep_target: set[tuple[str, bool]],
) -> bool:
    src = ext_row["source_dataset"]
    if src == "GARTNER_2021_NCI":
        return (ext_row["peptide"], bool(ext_row["target_value"])) in seen_pep_target
    return (
        ext_row["reference_pmid"],
        ext_row["peptide"],
        ext_row["mhc_allele"] or "",
        bool(ext_row["target_value"]),
    ) in seen_pmid_pep_mhc_target


def write_tcell_immunogenicity_bundle(
    output_dir,
    *,
    species_filter: str | Collection[str] | None = "all",
    iedb_path=None,
    cedar_path=None,
    data_root=None,
    catalog_path=None,
    batch_size: int = 25000,
    source_verification_mode: str = "pinned",
    external_sources_dir=None,
    improve_path=None,
    jci_mcc_path=None,
    gartner_training_path=None,
    gartner_testing_path=None,
    verify_external_pins: bool = True,
) -> dict:
    """Write multi-modality cellular immunogenicity + separate TCR-pMHC biophysics tables."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if source_verification_mode not in SOURCE_VERIFICATION_MODES:
        raise ValueError(
            f"source_verification_mode must be one of {sorted(SOURCE_VERIFICATION_MODES)}"
        )
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    catalog = load_curation_yaml(catalog_path or CATALOG_PATH)
    reconciliation: dict = {}

    external_rows: list[dict] = []
    enrichment: dict | None = None
    external_datasets_loaded: list[str] = []
    if any(
        p is not None
        for p in (
            external_sources_dir,
            improve_path,
            jci_mcc_path,
            gartner_training_path,
            gartner_testing_path,
        )
    ):
        from .tcell_sources import load_external_tcell_datasets

        external_rows, enrichment = load_external_tcell_datasets(
            external_sources_dir,
            improve_path=improve_path,
            jci_mcc_path=jci_mcc_path,
            gartner_training_path=gartner_training_path,
            gartner_testing_path=gartner_testing_path,
            verify_pin=verify_external_pins,
        )
        external_datasets_loaded = list(enrichment.get("datasets_loaded") or ())

    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staging = Path(tmp)
        training_path = staging / "training.parquet"
        biophysics_path = staging / "biophysics.parquet"
        excluded_path = staging / "excluded.parquet"
        training_writer = biophysics_writer = excluded_writer = None
        training_rows: list[dict] = []
        biophysics_rows: list[dict] = []
        excluded_rows: list[dict] = []

        counts = Counter()
        modality_counts: dict[str, Counter] = defaultdict(Counter)
        species_counts = Counter()
        cardinality_counts = Counter()
        repertoire_counts = Counter()
        receptor_counts = Counter()
        origin_counts = Counter()
        exclusion_counts = Counter()
        external_source_counts: dict[str, Counter] = defaultdict(Counter)
        studies: set[str] = set()
        seen_pmid_pep_mhc_target: set[tuple[str, str, str, bool]] = set()
        seen_pep_target: set[tuple[str, bool]] = set()

        def _record_training_row(example: dict) -> None:
            nonlocal training_writer
            training_rows.append(example)
            counts["n_training_examples"] += 1
            counts["n_positive_examples"] += int(bool(example["target_value"]))
            counts["n_examples_with_experimental_mhc"] += int(example["mhc_allele"] is not None)
            counts["n_examples_with_mhc_allele_set"] += int(
                (example["mhc_allele_set_size"] or 0) > 0
            )
            counts["n_chimeric_mhc_host_examples"] += int(bool(example["is_chimeric_mhc_host"]))
            counts["n_chimeric_stalk_examples"] += int(bool(example["is_chimeric_stalk"]))
            counts["n_examples_with_wt_peptide"] += int(bool(example["wt_peptide"]))
            counts["n_examples_with_host_mhc_genotype"] += int(bool(example["host_mhc_genotype"]))
            modality = example["immunogenicity_modality"]
            modality_counts[modality]["n_examples"] += 1
            modality_counts[modality]["n_positive_examples"] += int(bool(example["target_value"]))
            species_counts[example["host_species"] or "unknown"] += 1
            cardinality_counts[example["mhc_allele_cardinality"]] += 1
            repertoire_counts[example["effector_repertoire_type"]] += 1
            receptor_counts[example["effector_receptor_family"]] += 1
            origin_counts[example["antigen_origin"]] += 1
            studies.add(example["study_group_id"])
            if len(training_rows) >= batch_size:
                training_writer = _flush(
                    training_writer, training_path, training_rows, IMMUNOGENICITY_SCHEMA
                )

        try:
            for metadata, cells in _iter_assays_with_cells(
                iedb_path=iedb_path,
                cedar_path=cedar_path,
                data_root=data_root,
                catalog_path=catalog_path,
                extra_fields=_REQUIRED_PEPTIDE_FIELDS,
                optional_fields=_OPTIONAL_CONTEXT_FIELDS,
                cedar_extra_fields=_CEDAR_OPTIONAL_FIELDS,
                source_verification_mode=source_verification_mode,
                reconciliation_out=reconciliation,
            ):
                counts["n_source_assays"] += 1
                family = metadata["assay_family"]
                peptide = cells["Epitope | Name"]

                if family == "tcr_pmhc_biophysics":
                    resolved_bio = resolve_condition_mhc_genotype(
                        reported_mhc_name=cells["MHC Restriction | Name"],
                        restriction_evidence_code=metadata["restriction_evidence_code"],
                        reported_mhc_class=metadata["reported_mhc_class"],
                        host_name=metadata["host_name"],
                    )
                    biophysics_rows.append(
                        {
                            "source_assay_id": metadata["source_assay_id"],
                            "source_reference_id": metadata["source_reference_id"],
                            "reference_pmid": metadata["reference_pmid"],
                            "peptide": peptide,
                            "reported_mhc_name": cells["MHC Restriction | Name"],
                            "mhc_species": resolved_bio.mhc_species,
                            "assay_method": metadata["assay_method"],
                            "response_measured": metadata["response_measured"],
                            "qualitative_measurement": metadata["qualitative_measurement"],
                            "quantitative_value": _parse_optional_float(
                                metadata["quantitative_measurement"]
                            ),
                            "quantitative_measurement": metadata["quantitative_measurement"],
                            "measurement_inequality": metadata["measurement_inequality"],
                            "measurement_units": metadata["measurement_units"],
                            "effector_tcr_name": cells.get("Effector Cell | TCR Name", ""),
                            "cedar_present": metadata["cedar_present"],
                        }
                    )
                    counts["n_biophysics_assays"] += 1
                    excluded_rows.append(
                        {
                            "source_assay_id": metadata["source_assay_id"],
                            "source_reference_id": metadata["source_reference_id"],
                            "assay_family": family,
                            "reason": "non_cellular_tcr_pmhc_biophysics",
                        }
                    )
                    exclusion_counts["non_cellular_tcr_pmhc_biophysics"] += 1
                    if len(biophysics_rows) >= batch_size:
                        biophysics_writer = _flush(
                            biophysics_writer, biophysics_path, biophysics_rows, BIOPHYSICS_SCHEMA
                        )
                    if len(excluded_rows) >= batch_size:
                        excluded_writer = _flush(
                            excluded_writer, excluded_path, excluded_rows, EXCLUDED_SCHEMA
                        )
                    continue

                reason = None
                if cells["Epitope | Object Type"] != "Linear peptide":
                    reason = "epitope_not_linear_peptide"
                elif CANONICAL_PEPTIDE.fullmatch(peptide) is None:
                    reason = "noncanonical_or_unknown_sequence"
                elif cells["Epitope | Modified residues"] or cells["Epitope | Modifications"]:
                    reason = "modified_epitope"
                elif metadata["qualitative_measurement"] not in QUALITATIVE_RESULTS:
                    reason = "qualitative_result_unavailable"

                resolved_mhc = None
                host_species = ""
                if reason is None:
                    resolved_mhc = resolve_condition_mhc_genotype(
                        reported_mhc_name=cells["MHC Restriction | Name"],
                        restriction_evidence_code=metadata["restriction_evidence_code"],
                        reported_mhc_class=metadata["reported_mhc_class"],
                        host_mhc_types=cells.get("Host | MHC Present", ""),
                        apc_name=metadata["apc_name"],
                        host_name=metadata["host_name"],
                    )
                    host_species = resolved_mhc.host_species or infer_host_species(
                        metadata["host_name"]
                    )
                    if not _species_matches(
                        species_filter,
                        host_species=host_species,
                        mhc_species=resolved_mhc.mhc_species,
                    ):
                        reason = "filtered_by_species"

                n_tested = n_positive = None
                target_value = metadata["qualitative_measurement"] != "Negative"
                if reason is None:
                    n_tested, tested_ok = _parse_optional_int(
                        metadata["reported_n_subjects_tested"]
                    )
                    n_positive, pos_ok = _parse_optional_int(
                        metadata["reported_n_subjects_positive"]
                    )
                    if not tested_ok or not pos_ok:
                        reason = "invalid_reported_subject_count"
                    elif n_tested is not None and n_positive is not None and n_positive > n_tested:
                        reason = "positive_subjects_exceed_tested"
                    elif n_positive is not None and target_value != (n_positive > 0):
                        reason = "qualitative_subject_count_disagreement"

                if reason is not None:
                    excluded_rows.append(
                        {
                            "source_assay_id": metadata["source_assay_id"],
                            "source_reference_id": metadata["source_reference_id"],
                            "assay_family": family,
                            "reason": reason,
                        }
                    )
                    exclusion_counts[reason] += 1
                    if len(excluded_rows) >= batch_size:
                        excluded_writer = _flush(
                            excluded_writer, excluded_path, excluded_rows, EXCLUDED_SCHEMA
                        )
                    continue

                assert resolved_mhc is not None
                example = _build_iedb_immunogenicity_row(
                    metadata,
                    cells,
                    resolved_mhc=resolved_mhc,
                    host_species=host_species,
                    n_tested=n_tested,
                    n_positive=n_positive,
                    target_value=target_value,
                    enrichment=enrichment,
                )
                counts["n_iedb_training_examples"] += 1
                if external_rows:
                    seen_pmid_pep_mhc_target.add(
                        (
                            example["reference_pmid"],
                            example["peptide"],
                            example["mhc_allele"] or "",
                            target_value,
                        )
                    )
                    seen_pep_target.add((example["peptide"], target_value))
                _record_training_row(example)

            for ext_row in external_rows:
                counts["n_external_source_rows_loaded"] += 1
                src_label = ext_row["source_dataset"]
                if not _species_matches(
                    species_filter,
                    host_species=ext_row["host_species"],
                    mhc_species=ext_row["mhc_species"],
                ):
                    external_source_counts[src_label]["n_filtered_by_species"] += 1
                    continue
                if _is_external_row_deduplicated(
                    ext_row,
                    seen_pmid_pep_mhc_target=seen_pmid_pep_mhc_target,
                    seen_pep_target=seen_pep_target,
                ):
                    counts["n_external_deduplicated_against_iedb"] += 1
                    external_source_counts[src_label]["n_deduplicated_against_iedb"] += 1
                    continue
                counts["n_external_training_examples"] += 1
                external_source_counts[src_label]["n_examples"] += 1
                external_source_counts[src_label]["n_positive_examples"] += int(
                    bool(ext_row["target_value"])
                )
                _record_training_row(ext_row)

            if training_rows or training_writer is None:
                training_writer = _flush(
                    training_writer, training_path, training_rows, IMMUNOGENICITY_SCHEMA
                )
            if biophysics_rows or biophysics_writer is None:
                biophysics_writer = _flush(
                    biophysics_writer, biophysics_path, biophysics_rows, BIOPHYSICS_SCHEMA
                )
            if excluded_rows or excluded_writer is None:
                excluded_writer = _flush(
                    excluded_writer, excluded_path, excluded_rows, EXCLUDED_SCHEMA
                )
        finally:
            for writer in (training_writer, biophysics_writer, excluded_writer):
                if writer is not None:
                    writer.close()

        files = {
            name: _file_digest(staging / name)
            for name in ("training.parquet", "biophysics.parquet", "excluded.parquet")
        }
        manifest = {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "hitlist_version": __version__,
            "source_observed": catalog["observed"],
            "sources": (
                reconciliation["actual_sources"]
                if source_verification_mode == "reconcile"
                else catalog["files"]
            ),
            "source_verification_mode": source_verification_mode,
            "species_filter": (
                species_filter
                if isinstance(species_filter, str) or species_filter is None
                else sorted(species_filter)
            ),
            "files": files,
            "n_source_assays": counts["n_source_assays"],
            "n_iedb_training_examples": counts["n_iedb_training_examples"],
            "n_external_source_rows_loaded": counts["n_external_source_rows_loaded"],
            "n_external_training_examples": counts["n_external_training_examples"],
            "n_external_deduplicated_against_iedb": counts["n_external_deduplicated_against_iedb"],
            "external_datasets_loaded": external_datasets_loaded,
            "external_source_counts": {
                name: {
                    "n_examples": value["n_examples"],
                    "n_positive_examples": value["n_positive_examples"],
                    "n_negative_examples": value["n_examples"] - value["n_positive_examples"],
                    "n_deduplicated_against_iedb": value["n_deduplicated_against_iedb"],
                }
                for name, value in sorted(external_source_counts.items())
            },
            "n_training_examples": counts["n_training_examples"],
            "n_positive_examples": counts["n_positive_examples"],
            "n_negative_examples": counts["n_training_examples"] - counts["n_positive_examples"],
            "n_biophysics_assays": counts["n_biophysics_assays"],
            "n_excluded_assays": sum(exclusion_counts.values()),
            "exclusion_counts": dict(sorted(exclusion_counts.items())),
            "n_examples_with_experimental_mhc": counts["n_examples_with_experimental_mhc"],
            "n_examples_with_mhc_allele_set": counts["n_examples_with_mhc_allele_set"],
            "n_examples_with_wt_peptide": counts["n_examples_with_wt_peptide"],
            "n_examples_with_host_mhc_genotype": counts["n_examples_with_host_mhc_genotype"],
            "n_chimeric_mhc_host_examples": counts["n_chimeric_mhc_host_examples"],
            "n_chimeric_stalk_examples": counts["n_chimeric_stalk_examples"],
            "modality_coverage": {
                name: {
                    "n_examples": value["n_examples"],
                    "n_positive_examples": value["n_positive_examples"],
                    "n_negative_examples": value["n_examples"] - value["n_positive_examples"],
                }
                for name, value in sorted(modality_counts.items())
            },
            "antigen_origin_coverage": dict(sorted(origin_counts.items())),
            "host_species_coverage": dict(sorted(species_counts.items())),
            "mhc_cardinality_coverage": dict(sorted(cardinality_counts.items())),
            "repertoire_coverage": dict(sorted(repertoire_counts.items())),
            "effector_receptor_family_coverage": dict(sorted(receptor_counts.items())),
            "n_study_groups": len(studies),
            "target_policy": TASK,
            "biophysics_policy": "separated_from_cellular_immunogenicity_training_track",
        }
        if source_verification_mode == "reconcile":
            manifest["source_reconciliation"] = reconciliation
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staging, destination)
    return manifest


def verify_tcell_immunogenicity_bundle(directory, *, catalog_path=None) -> dict:
    """Verify file hashes, schemas, row counts, and source provenance of a v3 bundle."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unknown T-cell immunogenicity bundle format")
    catalog = load_curation_yaml(catalog_path or CATALOG_PATH)
    mode = manifest.get("source_verification_mode", "pinned")
    if mode == "pinned":
        if manifest.get("sources") != catalog["files"]:
            raise ValueError("T-cell immunogenicity source pins differ from catalog")
    elif mode == "reconcile":
        reconciliation = manifest.get("source_reconciliation")
        if not isinstance(reconciliation, dict) or manifest.get("sources") != reconciliation.get(
            "actual_sources"
        ):
            raise ValueError(
                "Reconciled T-cell immunogenicity bundle missing source_reconciliation"
            )
    else:
        raise ValueError(f"Unknown source_verification_mode: {mode}")

    expected_files = {"training.parquet", "biophysics.parquet", "excluded.parquet"}
    if set(manifest.get("files", {})) != expected_files:
        raise ValueError("T-cell immunogenicity bundle file inventory differs")
    for name, expected in manifest["files"].items():
        if _file_digest(root / name) != expected:
            raise ValueError(f"T-cell immunogenicity bundle file hash differs: {name}")

    training = pq.read_table(root / "training.parquet")
    biophysics = pq.read_table(root / "biophysics.parquet")
    excluded = pq.read_table(root / "excluded.parquet")
    if (
        training.schema != IMMUNOGENICITY_SCHEMA
        or biophysics.schema != BIOPHYSICS_SCHEMA
        or excluded.schema != EXCLUDED_SCHEMA
    ):
        raise ValueError("T-cell immunogenicity bundle schema differs")
    if (
        training.num_rows != manifest["n_training_examples"]
        or biophysics.num_rows != manifest["n_biophysics_assays"]
        or excluded.num_rows != manifest["n_excluded_assays"]
    ):
        raise ValueError("T-cell immunogenicity bundle row count differs")
    n_iedb_train = int(manifest.get("n_iedb_training_examples", training.num_rows))
    n_ext_train = int(manifest.get("n_external_training_examples", 0))
    if n_iedb_train + n_ext_train != training.num_rows:
        raise ValueError("T-cell immunogenicity IEDB + external training row counts disagree")
    if n_iedb_train + excluded.num_rows != manifest["n_source_assays"]:
        raise ValueError("T-cell immunogenicity routing omitted source assays")
    if any(fam == "tcr_pmhc_biophysics" for fam in training.column("assay_family").to_pylist()):
        raise ValueError("Non-cellular biophysics rows leaked into cellular training.parquet")
    bad_origins = set(training.column("antigen_origin").to_pylist()) - ANTIGEN_ORIGIN_VALUES
    if bad_origins:
        raise ValueError(
            f"Invalid antigen_origin values in training.parquet: {sorted(bad_origins)}"
        )
    bad_mut_types = set(training.column("mutation_type").to_pylist()) - MUTATION_TYPE_VALUES
    if bad_mut_types:
        raise ValueError(
            f"Invalid mutation_type values in training.parquet: {sorted(bad_mut_types)}"
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--species", default="all")
    parser.add_argument("--iedb", type=Path)
    parser.add_argument("--cedar", type=Path)
    parser.add_argument("--external-sources-dir", type=Path)
    parser.add_argument(
        "--verification-mode",
        choices=sorted(SOURCE_VERIFICATION_MODES),
        default="pinned",
    )
    args = parser.parse_args()
    manifest = write_tcell_immunogenicity_bundle(
        args.output_dir,
        species_filter=args.species,
        iedb_path=args.iedb,
        cedar_path=args.cedar,
        external_sources_dir=args.external_sources_dir,
        source_verification_mode=args.verification_mode,
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "n_training_examples",
                    "n_external_training_examples",
                    "n_biophysics_assays",
                    "n_examples_with_mhc_allele_set",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
