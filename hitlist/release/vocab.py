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

"""Canonical controlled-vocabulary normalizers for Hitlist v2 ``SCHEMA_VERSION = 7`` (#1778).

Turns heterogeneous source-specific free text from IEDB, CEDAR, VDJdb, quantitative MS,
bulk proteomics, and processing assays into orthogonal, strictly verified categories
without losing immunological precision.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from .schema import (
    ANATOMICAL_TISSUE_VALUES,
    ASSAY_DETECTOR_VALUES,
    ASSAY_MECHANISM_VALUES,
    BIOPHYSICAL_QUANTITY_VALUES,
    DIGESTION_ENZYME_VALUES,
    DISEASE_CATEGORY_VALUES,
    EXPRESSION_MODALITY_VALUES,
    MHC_CLASS_VALUES,
    MRNA_ABUNDANCE_COLUMNS,
    ORGAN_SYSTEM_VALUES,
    PERTURBATION_MODE_VALUES,
    PROTEIN_ABUNDANCE_COLUMNS,
    PROTEIN_ABUNDANCE_QUANTITY_TYPES,
    PROTEIN_SYNTHESIS_RATE_COLUMNS,
    PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES,
    RNA_EXPRESSION_QUANTITY_TYPES,
    TRANSLATION_EFFICIENCY_QUANTITY_TYPES,
)

# ── Dataset & MHC Class ──────────────────────────────────────────────────────


def normalize_dataset_id(raw: str) -> str:
    """Canonicalize dataset_id casing for major public hubs (``IEDB`` -> ``iedb``)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in {"iedb", "cedar", "vdjdb", "supplement"}:
        return low
    return s


def normalize_mhc_class_v2(raw: str) -> str:
    """Normalize MHC class tokens strictly into :data:`MHC_CLASS_VALUES`."""
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower().replace("-", "").replace("_", "").replace(" ", "")
    if low in {"i", "1", "classi", "mhci", "hlai"}:
        return "I"
    if low in {"ii", "2", "classii", "mhcii", "hlaii"}:
        return "II"
    if low in {"nonclassical", "nonclassicali", "ib", "classib", "hlae", "hlag"}:
        return "nonclassical"
    if low in {"mixed", "both", "iandii", "i;ii", "i/ii"}:
        return "mixed"
    return s if s in MHC_CLASS_VALUES else ""


# ── Anatomical Tissue & Organ System ─────────────────────────────────────────

_TISSUE_MAP: dict[str, str] = {
    # Hematopoietic & immune
    "blood": "blood",
    "whole blood": "blood",
    "umbilical cord blood": "blood",
    "blood_immune": "blood",
    "pbmc": "pbmc",
    "pbmcs": "pbmc",
    "pbmc,tcl": "pbmc",
    "monocyte-derived dendritic cell": "pbmc",
    "mddc": "pbmc",
    "b-cell": "blood",
    "b cell": "blood",
    "ebv-lcl": "blood",
    "t2 hybrid (cem x 721.174)": "blood",
    "til": "blood",
    "tils": "blood",
    "tcl": "blood",
    "tcl culture": "blood",
    "ctl": "blood",
    "ctl culture": "blood",
    "cultured t-cells": "blood",
    "clone": "blood",
    "stem-cell-graft,tcl": "bone_marrow",
    "t-all": "blood",
    "myeloid leukemia": "bone_marrow",
    "bone marrow": "bone_marrow",
    "bone_marrow": "bone_marrow",
    "lymph node": "lymph_node",
    "lymph_node": "lymph_node",
    "lymph": "lymph_node",
    "lymphoid": "lymph_node",
    "cervical lymph node": "lymph_node",
    "mesenteric lymph node": "lymph_node",
    "mediastinal lymph node": "lymph_node",
    "inguinal lymph node": "lymph_node",
    "spleen": "spleen",
    "spleen and lymph nodes": "mixed_lymphoid",
    "spleen and lymph node": "mixed_lymphoid",
    "ln,spleen": "mixed_lymphoid",
    "kidney/spleen": "mixed_lymphoid",
    "thymus": "thymus",
    "tonsil": "tonsil",
    "bursa of fabricius": "bursa_of_fabricius",
    "bursa_of_fabricius": "bursa_of_fabricius",
    # Skin / integument
    "skin": "skin",
    "melanoma": "skin",
    "cutaneous melanoma": "skin",
    "melanoma til": "skin",
    # GI & hepatobiliary
    "colon": "colon",
    "large intestine": "colon",
    "rectum": "colon",
    "cecum": "colon",
    "gut": "colon",
    "gi_tract": "colon",
    "gastrointestinal tract": "colon",
    "small intestine": "small_intestine",
    "small_intestine": "small_intestine",
    "duodenum": "small_intestine",
    "jejunum": "small_intestine",
    "ileum": "small_intestine",
    "intestine": "small_intestine",
    "esophagus": "esophagus",
    "stomach": "stomach",
    "gallbladder": "gallbladder",
    "liver": "liver",
    "fibrolamellar carcinoma": "liver",
    "pancreas": "pancreas",
    "pancrease": "pancreas",
    # Upper aerodigestive & respiratory
    "tongue": "tongue",
    "upper_aerodigestive": "tongue",
    "mouth": "oral_mucosa",
    "oral mucosa": "oral_mucosa",
    "oral_mucosa": "oral_mucosa",
    "oropharynx": "oral_mucosa",
    "nasopharynx": "oral_mucosa",
    "salivary gland": "salivary_gland",
    "salivary_gland": "salivary_gland",
    "lung": "lung",
    "trachea": "trachea",
    "bal": "bronchoalveolar_lavage",
    "bronchial aveolar lavage (bal)": "bronchoalveolar_lavage",
    "bronchoalveolar lavage": "bronchoalveolar_lavage",
    "bronchoalveolar_lavage": "bronchoalveolar_lavage",
    # Renal & urinary
    "kidney": "kidney",
    "embryonic kidney": "kidney",
    "renal cortex": "kidney",
    "bladder": "bladder",
    "urinary bladder": "bladder",
    # Nervous system
    "brain": "brain",
    "brain_cns": "brain",
    "central nervous system (cns)": "brain",
    "central nervous system": "brain",
    "cns": "brain",
    "meningioma": "brain",
    "cerebellum": "cerebellum",
    "spinal cord": "spinal_cord",
    "spinal_cord": "spinal_cord",
    "peripheral nervous system": "peripheral_nerve",
    "peripheral_nervous": "peripheral_nerve",
    "peripheral_nerve": "peripheral_nerve",
    # Endocrine
    "adrenal gland": "adrenal_gland",
    "adrenal_gland": "adrenal_gland",
    "adrenal": "adrenal_gland",
    "endocrine": "adrenal_gland",
    "thyroid": "thyroid",
    "thyroid gland": "thyroid",
    "pituitary": "pituitary",
    "pituitary gland": "pituitary",
    # Cardiovascular & musculoskeletal
    "heart": "heart",
    "aorta": "vascular",
    "blood vessel": "vascular",
    "vascular": "vascular",
    "muscle": "skeletal_muscle",
    "skeletal muscle": "skeletal_muscle",
    "skeletal_muscle": "skeletal_muscle",
    "bone": "bone_connective",
    "bone_connective": "bone_connective",
    "connective tissue": "bone_connective",
    "adipose": "adipose",
    "adipose tissue": "adipose",
    # Reproductive & developmental
    "breast": "breast",
    "mammary gland": "breast",
    "mammary_gland": "breast",
    "ovary": "ovary",
    "reproductive_female": "ovary",
    "uterus": "uterus",
    "endometrium": "uterus",
    "cervix": "cervix",
    "uterine cervix": "cervix",
    "prostate": "prostate",
    "reproductive_male": "prostate",
    "testis": "testis",
    "reproductive_privileged": "testis",
    "placenta": "placenta",
    "embryo": "embryo",
    # Systemic fluids & mixtures
    "plasma": "plasma",
    "serum": "plasma",
    "effusion_fluid": "effusion_fluid",
    "pleural effusion": "effusion_fluid",
    "peritoneal fluid": "effusion_fluid",
    "ascitic fluid": "effusion_fluid",
    "ascites": "effusion_fluid",
    "synovial fluid": "effusion_fluid",
    "sinovial_fluid": "effusion_fluid",
    "csf": "csf",
    "cell-line mixture": "cell_line_mixture",
    "cell_line_mixture": "cell_line_mixture",
    # Unspecified / generic
    "other": "other",
    "tumor": "other",
    "metastatic site": "other",
    "unspecified": "",
    "unknown": "",
    "none": "",
    "n/a": "",
    "na": "",
}

_TISSUE_TO_ORGAN_SYSTEM: dict[str, str] = {
    "blood": "hematopoietic_immune",
    "pbmc": "hematopoietic_immune",
    "lymph_node": "hematopoietic_immune",
    "spleen": "hematopoietic_immune",
    "bone_marrow": "hematopoietic_immune",
    "thymus": "hematopoietic_immune",
    "tonsil": "hematopoietic_immune",
    "bursa_of_fabricius": "hematopoietic_immune",
    "mixed_lymphoid": "hematopoietic_immune",
    "skin": "skin_integument",
    "colon": "gastrointestinal",
    "small_intestine": "gastrointestinal",
    "esophagus": "gastrointestinal",
    "stomach": "gastrointestinal",
    "tongue": "gastrointestinal",
    "oral_mucosa": "gastrointestinal",
    "salivary_gland": "gastrointestinal",
    "liver": "hepatobiliary",
    "gallbladder": "hepatobiliary",
    "pancreas": "endocrine",
    "lung": "respiratory",
    "trachea": "respiratory",
    "bronchoalveolar_lavage": "respiratory",
    "kidney": "renal_urinary",
    "bladder": "renal_urinary",
    "brain": "nervous_cns",
    "cerebellum": "nervous_cns",
    "spinal_cord": "nervous_cns",
    "csf": "nervous_cns",
    "peripheral_nerve": "nervous_pns",
    "adrenal_gland": "endocrine",
    "thyroid": "endocrine",
    "pituitary": "endocrine",
    "heart": "cardiovascular",
    "vascular": "cardiovascular",
    "skeletal_muscle": "musculoskeletal",
    "bone_connective": "musculoskeletal",
    "adipose": "musculoskeletal",
    "breast": "reproductive_female",
    "ovary": "reproductive_female",
    "uterus": "reproductive_female",
    "cervix": "reproductive_female",
    "placenta": "reproductive_female",
    "prostate": "reproductive_male",
    "testis": "reproductive_male",
    "plasma": "systemic_fluid",
    "effusion_fluid": "systemic_fluid",
    "embryo": "mixed_or_other",
    "cell_line_mixture": "mixed_or_other",
    "other": "mixed_or_other",
}


def normalize_source_tissue_and_organ(raw_tissue: str, *, cell_line: str = "") -> tuple[str, str]:
    """Normalize ``source_tissue`` strictly into ``(ANATOMICAL_TISSUE_VALUES, ORGAN_SYSTEM_VALUES)``."""
    raw = str(raw_tissue or "").strip()
    if not raw:
        if cell_line.strip().lower() == "cell-line mixture":
            return "cell_line_mixture", "mixed_or_other"
        return "", ""
    low = raw.casefold()
    canon = _TISSUE_MAP.get(low)
    if canon is None:
        slug = low.replace("-", "_").replace(" ", "_")
        if slug in ANATOMICAL_TISSUE_VALUES:
            canon = slug
        else:
            canon = "other"
    if canon not in ANATOMICAL_TISSUE_VALUES:
        canon = "other"
    organ_sys = _TISSUE_TO_ORGAN_SYSTEM.get(canon, "")
    if organ_sys not in ORGAN_SYSTEM_VALUES:
        organ_sys = ""
    return canon, organ_sys


# ── Disease Category ─────────────────────────────────────────────────────────

_CANCER_TOKENS: tuple[str, ...] = (
    "cancer",
    "carcinoma",
    "melanoma",
    "leukemia",
    "leukaemia",
    "lymphoma",
    "myeloma",
    "sarcoma",
    "glioma",
    "glioblastoma",
    "neuroblastoma",
    "meningioma",
    "adenoma",
    "blastoma",
    "mesothelioma",
    "neoplasm",
    "tumor",
    "tumour",
    "malignan",
    "myelodysplastic",
    "myeloproliferative",
    "ependymoma",
    "medulloblastoma",
    "cholangiocarcinoma",
    "hepatoblastoma",
    "osteosarcoma",
    "seminoma",
    "teratoma",
    "t-all",
    "aml",
    "cll",
    "cml",
)

_VIRAL_TOKENS: tuple[str, ...] = (
    "virus",
    "viral",
    "covid",
    "sars",
    "influenza",
    "hepatitis",
    "hiv",
    "htlv",
    "ebv",
    "cmv",
    "herpes",
    "dengue",
    "zika",
    "ebola",
    "yellow fever",
    "west nile",
    "measles",
    "mumps",
    "rubella",
    "rabies",
    "smallpox",
    "vaccinia",
    "monkeypox",
    "mpox",
    "papilloma",
    "polyoma",
    "adenovir",
    "enterovir",
    "rotavir",
    "norovir",
    "hantavir",
    "lassa",
    "chikungunya",
    "rsv",
    "respiratory syncytial",
    "aids",
    "mononucleosis",
    "shingles",
    "varicella",
    "polio",
    "lcmv",
)

_BACTERIAL_TOKENS: tuple[str, ...] = (
    "tuberculosis",
    "lyme",
    "bacterial",
    "bacterium",
    "salmonella",
    "listeria",
    "staphylococc",
    "streptococc",
    "mycobacter",
    "chlamydia",
    "borrelia",
    "brucella",
    "francisella",
    "helicobacter",
    "pseudomonas",
    "klebsiella",
    "escherichia",
    "shigella",
    "vibrio",
    "cholera",
    "typhoid",
    "plague",
    "anthrax",
    "leprosy",
    "tetanus",
    "diphtheria",
    "pertussis",
    "syphilis",
    "gonorrhea",
    "meningitis",
    "pneumonia",
    "sepsis",
    "tularemia",
    "q fever",
    "brucellosis",
    "melioidosis",
    "burkholderia",
    "rickettsia",
)

_PARASITIC_TOKENS: tuple[str, ...] = (
    "malaria",
    "plasmodium",
    "toxoplasm",
    "leishmani",
    "trypanosom",
    "chagas",
    "schistosom",
    "theileria",
    "babesia",
    "filaria",
    "helminth",
    "parasit",
    "protozo",
)

_FUNGAL_TOKENS: tuple[str, ...] = (
    "fungal",
    "fungus",
    "mycos",
    "aspergill",
    "candida",
    "cryptococc",
    "coccidioid",
    "histoplasm",
)

_AUTOIMMUNE_TOKENS: tuple[str, ...] = (
    "autoimmune",
    "diabetes",
    "prediabetes",
    "multiple sclerosis",
    "rheumatoid arthritis",
    "arthritis",
    "lupus",
    "celiac",
    "coeliac",
    "thyroiditis",
    "graves",
    "hashimoto",
    "myasthenia",
    "vitiligo",
    "psoriasis",
    "crohn",
    "colitis",
    "spondyloarthritis",
    "ankylosing",
    "sjogren",
    "scleroderma",
    "pemphigus",
    "vasculitis",
    "uveitis",
    "neuritis",
    "myocarditis",
    "encephalomyelitis",
    "narcolepsy",
    "behcet",
    "sarcoidosis",
    "alopecia",
    "addison",
    "biliary cholangitis",
    "antiphospholipid",
    "goodpasture",
    "guillain",
)

_ALLERGY_TOKENS: tuple[str, ...] = (
    "allerg",
    "asthma",
    "hypersensitivity",
    "anaphylaxis",
    "atopic",
    "eczema",
    "rhinitis",
    "urticaria",
    "hay fever",
    "pollinosis",
)

_TRANSPLANT_TOKENS: tuple[str, ...] = (
    "graft",
    "transplant",
    "gvhd",
    "rejection",
    "alloimmun",
)


def classify_disease_category(disease: str) -> str:
    """Classify free-text ``disease`` into strict :data:`DISEASE_CATEGORY_VALUES`."""
    low = str(disease or "").strip().lower()
    if not low or low in {"unknown", "unspecified", "none", "n/a", "na"}:
        return ""
    if low in {"healthy", "normal", "healthy donor", "control", "none / healthy"}:
        return "healthy"
    if any(tok in low for tok in _CANCER_TOKENS):
        return "cancer"
    if any(tok in low for tok in _ALLERGY_TOKENS):
        return "allergy"
    if any(tok in low for tok in _AUTOIMMUNE_TOKENS):
        return "autoimmune"
    if any(tok in low for tok in _TRANSPLANT_TOKENS):
        return "transplant_or_graft"
    if any(tok in low for tok in _VIRAL_TOKENS):
        return "infectious_viral"
    if any(tok in low for tok in _BACTERIAL_TOKENS):
        return "infectious_bacterial"
    if any(tok in low for tok in _FUNGAL_TOKENS):
        return "infectious_fungal"
    if any(tok in low for tok in _PARASITIC_TOKENS):
        return "infectious_parasitic"
    if "infect" in low:
        return "infectious_other"
    if any(
        tok in low
        for tok in (
            "inflamm",
            "atheroscler",
            "alzheimer",
            "parkinson",
            "obesity",
            "metabolic",
            "hypertension",
            "fibrosis",
            "cardiomyopath",
            "neurodegenerat",
        )
    ):
        return "metabolic_or_inflammatory"
    out = "other"
    return out if out in DISEASE_CATEGORY_VALUES else "other"


# ── Perturbation Mode & Digestion Enzyme ─────────────────────────────────────

_PERT_MODE_MAP: dict[str, str] = {
    "": "",
    "none": "none",
    "baseline": "none",
    "untreated": "none",
    "control": "none",
    "vehicle": "none",
    "knockout": "knockout",
    "ko": "knockout",
    "loss_of_function": "knockout",
    "deletion": "knockout",
    "knockdown": "knockdown",
    "kd": "knockdown",
    "overexpression": "overexpression",
    "oe": "overexpression",
    "cytokine": "cytokine",
    "drug": "drug",
    "inhibitor": "inhibitor",
    "drug_or_inhibitor": "inhibitor",
    "infection": "infection_or_antigen_pulse",
    "antigen_pulse": "infection_or_antigen_pulse",
    "infection_or_antigen_pulse": "infection_or_antigen_pulse",
    "allotype_variant": "allotype_variant",
    "transfection": "transfection",
    "transduction": "transfection",
    "perturbed": "other",
    "absent_vs_present": "other",
    "other": "other",
    "perturbed_other": "other",
}


def normalize_perturbation_mode(raw: str) -> str:
    """Normalize ``perturbation_mode`` strictly into :data:`PERTURBATION_MODE_VALUES`."""
    low = str(raw or "").strip().lower()
    if not low or low in {"false", "true", "nan", "null"}:
        return ""
    out = _PERT_MODE_MAP.get(low, "other")
    return out if out in PERTURBATION_MODE_VALUES else "other"


def normalize_digestion_enzyme(raw: str) -> str:
    """Normalize ``digestion_enzyme`` strictly into :data:`DIGESTION_ENZYME_VALUES`."""
    low = str(raw or "").strip().lower()
    if not low:
        return ""
    if low in {"none", "no_enzyme", "unspecific"}:
        return "none"
    if "chymotrypsin" in low:
        return "chymotrypsin"
    if "trypsin" in low:
        return "trypsin"
    if "gluc" in low or "glu-c" in low or "v8" in low:
        return "gluc"
    if "lysc" in low or "lys-c" in low:
        return "lysc"
    if "lysn" in low or "lys-n" in low:
        return "lysn"
    if "aspn" in low or "asp-n" in low:
        return "aspn"
    return low if low in DIGESTION_ENZYME_VALUES else ""


# ── Capture Clone & MHC Capture Locus ────────────────────────────────────────

_CLONE_ALIASES: dict[str, str] = {
    "hb-95": "W6/32",
    "hb95": "W6/32",
    "w6/32": "W6/32",
    "w6-32": "W6/32",
    "hb-55": "L243",
    "hb55": "L243",
    "l243": "L243",
    "hb-145": "IVA12",
    "hb145": "IVA12",
    "hb245": "IVA12",
    "iva12": "IVA12",
    "tu39": "Tu39",
    "tü39": "Tu39",
    "tu36": "Tu36",
    "tü36": "Tu36",
    "b7/21": "B7/21",
    "spv-l3": "SPV-L3",
    "spvl3": "SPV-L3",
    "bb7.2": "BB7.2",
    "lb3.1": "LB3.1",
    "3d12": "3D12",
    "y-3": "Y-3",
    "y3": "Y-3",
    "y3p": "Y-3P",
    "y-3p": "Y-3P",
    "b22-249": "B22-249.R1",
    "b22-249.r1": "B22-249.R1",
    "28-14-8s": "28-14-8S",
    "34-1-2s": "34-1-2S",
    "14-4-4s": "14-4-4S",
    "20-8-4s": "20-8-4S",
    "m5/114": "M5/114",
    "m5/114.15.2": "M5/114",
    "k9-178": "K9-178",
    "me1": "ME1",
    "pa2.1": "PA2.1",
    "b1.23.2": "B1.23.2",
    "g46-2.6": "G46-2.6",
    "tal1b5": "TAL1B5",
    "pt85a": "PT85A",
    "ila88": "IL-A88",
    "il-a88": "IL-A88",
    "il-a21": "IL-A21",
    "ila21": "IL-A21",
    "2g11": "2G11",
    "ag2.42.7": "AG2.42.7",
    "13-34-38": "13-34-38",
    "strep-tactin": "strep_tactin_tag",
    "strep_tactin_tag": "strep_tactin_tag",
    "anti-flag": "anti_flag_tag",
    "anti_flag_tag": "anti_flag_tag",
    "pan-hla-ii": "pan_hla_ii",
    "pan_hla_ii": "pan_hla_ii",
}

_CLONE_TO_LOCUS: dict[str, str] = {
    "W6/32": "HLA-I",
    "BB7.2": "HLA-A",
    "PA2.1": "HLA-A",
    "B1.23.2": "HLA-B",
    "ME1": "HLA-B",
    "3D12": "HLA-E",
    "L243": "HLA-DR",
    "LB3.1": "HLA-DR",
    "TAL1B5": "HLA-DR",
    "SPV-L3": "HLA-DQ",
    "B7/21": "HLA-DP",
    "Tu39": "HLA-II",
    "IVA12": "HLA-II",
    "pan_hla_ii": "HLA-II",
    "Y-3": "H2-K",
    "K9-178": "H2-K",
    "B22-249.R1": "H2-D",
    "28-14-8S": "H2-D",
    "M5/114": "H2-II",
    "14-4-4S": "H2-IE",
    "Y-3P": "H2-IA",
    "PT85A": "SLA-I",
    "IL-A88": "BoLA-I",
    "IL-A21": "BoLA-II",
}

_PAREN_RE = re.compile(r"\([^)]*\)")
_CLONE_SPLIT_RE = re.compile(r"[;+,]")


def normalize_capture_clone_and_locus(raw_clone: str, raw_locus: str) -> tuple[str, str]:
    """Canonicalize antibody clone strings (merging ATCC aliases) and infer capture locus."""
    clone_s = str(raw_clone or "").strip()
    locus_s = str(raw_locus or "").strip()

    clones: set[str] = set()
    if clone_s and clone_s.lower() not in {"none", "unknown", "n/a", "na"}:
        low_full = clone_s.lower()
        if "strep-tactin" in low_full or "strepii" in low_full:
            clones.add("strep_tactin_tag")
        elif "13-34-38" in low_full:
            clones.add("13-34-38")
        else:
            cleaned = _PAREN_RE.sub("", clone_s)
            for part in _CLONE_SPLIT_RE.split(cleaned):
                tok = part.strip()
                if not tok:
                    continue
                low_t = tok.lower()
                if low_t in {"none", "unknown", "allele-specific for h-2kd"}:
                    continue
                if low_t in _CLONE_ALIASES:
                    clones.add(_CLONE_ALIASES[low_t])
                elif "/" in tok and not tok.upper().startswith(("W6/", "B7/", "M5/")):
                    # Handle slash-joined clone pairs like "HB95/W6/32" or "HB145/L243"
                    sub_found = False
                    for sub in re.split(r"/(?=[A-Za-z])", tok):
                        st = sub.strip()
                        if st.lower() in _CLONE_ALIASES:
                            clones.add(_CLONE_ALIASES[st.lower()])
                            sub_found = True
                    if not sub_found:
                        clones.add(tok)
                else:
                    clones.add(tok)

    canon_clone = ";".join(sorted(clones))

    if not locus_s and clones:
        inferred = {_CLONE_TO_LOCUS[c] for c in clones if c in _CLONE_TO_LOCUS}
        if len(inferred) == 1:
            locus_s = next(iter(inferred))
        elif len(inferred) > 1:
            if inferred <= {"HLA-A", "HLA-B", "HLA-C", "HLA-E", "HLA-I"}:
                locus_s = "HLA-I"
            elif inferred <= {"HLA-DR", "HLA-DQ", "HLA-DP", "HLA-II"}:
                locus_s = "HLA-II"
            elif inferred <= {"H2-K", "H2-D", "H2-L"}:
                locus_s = "H2-I"
            elif inferred <= {"H2-IA", "H2-IE", "H2-II"}:
                locus_s = "H2-II"
            else:
                locus_s = "mixed"

    return canon_clone, locus_s


# ── Assay Mechanism & Assay Detector ─────────────────────────────────────────


def normalize_assay_mechanism(raw: str) -> str:
    """Normalize heterogeneous ``assay_mechanism`` strings into :data:`ASSAY_MECHANISM_VALUES`."""
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in ASSAY_MECHANISM_VALUES:
        return low
    if low in {"unspecified", "unknown", "na", "n/a"}:
        return "unknown"
    if "mass_spectrometry" in low or "lcms" in low or "ms1" in low or "dda" in low:
        if "proteasome" in low:
            return "proteasome_digest"
        if "erap" in low:
            return "erap_digest"
        if "endolysosomal" in low or "cathepsin" in low:
            return "endolysosomal_digest"
        return "mass_spectrometry"
    if "proteasome" in low or "aspire" in low:
        return "proteasome_digest"
    if "endolysosomal" in low or "cathepsin" in low or "proteolysis" in low:
        return "endolysosomal_digest"
    if "erap" in low:
        return "erap_digest"
    if "tap_transport" in low or "microsomal_tap" in low or "tap_binding" in low:
        return "tap_transport"
    if "tapbpr" in low or "tapasin" in low or "tpn" in low or "chaperone" in low or "hla_dm" in low:
        return "chaperone_exchange"
    if "elispot" in low:
        return "elispot"
    if "elisa" in low or "cytometric bead array" in low or "luminex" in low or low == "ifng":
        return "elisa"
    if low == "ics" or "intracellular" in low:
        return "ics"
    if "phage" in low:
        return "phage_display_panning"
    if "yeast" in low or "yamtad" in low:
        return "yeast_display_sort"
    if any(
        tok in low
        for tok in (
            "tetramer-sort",
            "dextramer-sort",
            "dextramer-umi",
            "pentamer-sort",
            "streptamer-sort",
            "monomer-sort",
            "multimer-sort",
        )
    ):
        return "multimer_sort"
    if any(tok in low for tok in ("multimer", "tetramer", "dextramer", "pentamer", "streptamer")):
        return "multimer_binding"
    if any(tok in low for tok in ("thymidine", "cfse", "brdu", "proliferation", "edu", "ki67")):
        return "proliferation_assay"
    if any(tok in low for tok in ("chromium", "51 cr", "cytotox", "ldh", "calcein", "cd107a")):
        return "cytotoxicity_assay"
    if "skin test" in low or "dth" in low:
        return "in_vivo_skin_test"
    if "in vivo" in low or "adoptive transfer" in low:
        return "in_vivo_challenge"
    if "structural" in low or "x-ray" in low or "cryo" in low:
        return "structural_determination"
    if "microarray" in low or "peparray" in low:
        return "peptide_microarray"
    if "competitive" in low or "competition" in low:
        return "competitive_binding"
    if (
        low == "direct"
        or "surface_plasmon" in low
        or "spr" in low
        or "bli" in low
        or "itc" in low
        or "thermal" in low
        or "scintillation" in low
        or "fluorescence_polarization" in low
        or "binding assay" in low
    ):
        return "direct_biophysical_binding"
    if any(
        tok in low
        for tok in (
            "antigen-loaded-targets",
            "antigen-expressing-targets",
            "t-scan",
            "cultured-t-cells",
            "limiting-dilution",
            "biological activity",
            "bioassay",
            "in vitro assay",
            "tnf secretion",
            "cd137",
        )
    ):
        return "functional_target_assay"
    if "reporter" in low or "nfat" in low or "luciferase" in low or "luminescence" in low:
        return "reporter_assay"
    if "flow" in low or "facs" in low or "mfi" in low:
        return "flow_cytometry"
    if "rna/dna" in low or "pcr" in low or "sequencing" in low:
        return "rna_dna_detection"
    return "other"


def normalize_assay_detector(raw: str) -> str:
    """Normalize heterogeneous ``assay_detector`` strings into :data:`ASSAY_DETECTOR_VALUES`."""
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in ASSAY_DETECTOR_VALUES:
        return low
    if low in {"unspecified", "unknown", "na", "n/a"}:
        return "unknown"
    if "maldi" in low:
        return "maldi_ms"
    if "lc_ms" in low or "mass_spec" in low or "erap1_trimming" in low or "erap1_peptide" in low:
        return "lc_ms_ms"
    if "dextramer_umi" in low or "barcoded" in low:
        return "barcoded_multimer_sequencing"
    if "phage" in low:
        return "phage_sequencing"
    if "yeast" in low:
        return "yeast_sequencing"
    if "x_ray" in low or "cryoem" in low or "structural" in low:
        return "x_ray_or_cryoem"
    if "edman" in low:
        return "edman_degradation"
    if "coelut" in low:
        return "coelution"
    if "surface_plasmon" in low or "spr" in low or "bli" in low or "itc" in low:
        return "spr_bli_itc"
    if "ifng" in low or "ifn-g" in low or "ifn_g" in low or "interferon gamma" in low:
        return "ifng_release"
    if "il-2 " in low or "il2" in low or low == "il-2 release":
        return "il2_release"
    if "tnf" in low:
        return "tnf_release"
    if any(tok in low for tok in ("il-4", "il-5", "il-13")):
        return "th2_cytokine_release"
    if "il-10" in low:
        return "il10_release"
    if "il-17" in low:
        return "il17_release"
    if any(
        tok in low
        for tok in (
            "gm-csf",
            "ccl",
            "cxcl",
            "mip-1",
            "rantes",
            "mcp-1",
            "il-1",
            "il-3",
            "il-6",
            "il-8",
            "il-9",
            "il-12",
            "il-16",
            "il-18",
            "il-21",
            "il-22",
            "tgfb",
            "ifna",
            "ifnb",
            "cytokine release",
        )
    ):
        return "chemokine_or_other_cytokine"
    if "proliferation" in low:
        return "proliferation"
    if any(
        tok in low
        for tok in ("cytotox", "degranul", "granzyme", "perforin", "granulysin", "cd107a")
    ):
        return "cytotoxicity_or_degranulation"
    if any(
        tok in low
        for tok in (
            "disease",
            "pathogen burden",
            "tumor burden",
            "survival",
            "protection from",
            "hypersensitivity",
            "dth",
            "tolerance",
            "suppression",
            "antibody help",
            "t cell help",
        )
    ):
        return "in_vivo_disease_or_burden"
    if any(
        tok in low
        for tok in ("functional_target_activation", "activation", "nfat", "cd69", "cd137")
    ):
        return "tcell_activation_or_reporter"
    if "flow_cytometry" in low or "kir_transfectant" in low or "mfi" in low:
        return "flow_cytometry"
    if "fluorescence" in low or "luminescence" in low or "fp_" in low or "tap_fp" in low:
        return "fluorescence_or_luminescence"
    if "radioactiv" in low or "tap_binding" in low:
        return "radiometric"
    if "sanger" in low or "seq" in low:
        return "nucleic_acid_sequencing"
    if "qualitative binding" in low or "binding" in low:
        return "qualitative_binding"
    return "other"


# ── Cross-Repo Abundance & Translation-Efficiency Vocabulary (#1802) ─────────

#: Canonical per-transcript translation efficiency / rate specifications (#1802).
#: Aligned with ``orfdata#292``, ``isovar#1044``, ``topiary``, ``vaxrank#1376``,
#: ``tsamerge#37``, and ``oncoref#974``.  Abbreviated ``te`` names are rejected.
TRANSLATION_EFFICIENCY_SPECS: dict[str, dict[str, Any]] = {
    "ln_translation_efficiency_residual": {
        "units": "ln_compositional_regression_residual",
        "scale": "ln_residual",
        "neutral_value": 0.0,
        "calibrated": False,
        "supports_alpha": False,
        "multiplier_column": "relative_translation_weight",
        "synthesis_rate_column": "relative_protein_synthesis_rate",
    },
    "ln_translation_efficiency": {
        "units": "ln_translation_efficiency",
        "scale": "ln_ratio",
        "neutral_value": 0.0,
        "calibrated": True,
        "supports_alpha": True,
        "multiplier_column": "translation_rate",
        "synthesis_rate_column": "protein_synthesis_rate",
    },
    "log2_translation_efficiency": {
        "units": "log2_translation_efficiency",
        "scale": "log2_ratio",
        "neutral_value": 0.0,
        "calibrated": True,
        "supports_alpha": True,
        "multiplier_column": "translation_rate",
        "synthesis_rate_column": "protein_synthesis_rate",
    },
    "translation_rate": {
        "units": "linear_translation_rate",
        "scale": "linear",
        "neutral_value": 1.0,
        "calibrated": True,
        "supports_alpha": False,
        "multiplier_column": "translation_rate",
        "synthesis_rate_column": "protein_synthesis_rate",
    },
    "linear_mean_ribosome_load": {
        "units": "linear_mean_ribosome_load",
        "scale": "linear",
        "neutral_value": 1.0,
        "calibrated": False,
        "supports_alpha": False,
        "multiplier_column": "linear_mean_ribosome_load",
        "synthesis_rate_column": "relative_protein_synthesis_rate",
    },
}


def validate_translation_efficiency_quantity_type(quantity_type: str) -> str:
    """Validate an explicit ``#1802`` translation-efficiency quantity name.

    Rejects abbreviated ``te`` / ``predicted_te`` / ``mean_te`` tokens and any
    unrecognized scale name so log-residual, calibrated log-ratio, linear
    ``RPF / mRNA``, and polysome MRL scales can never be silently conflated.
    """
    q = str(quantity_type or "").strip()
    if q in TRANSLATION_EFFICIENCY_QUANTITY_TYPES:
        return q
    allowed = ", ".join(sorted(TRANSLATION_EFFICIENCY_QUANTITY_TYPES))
    raise ValueError(
        f"Invalid translation efficiency quantity_type {quantity_type!r}; abbreviated 'te' "
        f"and unprefixed names are disallowed (#1802). Use one of: {allowed}"
    )


def translation_efficiency_to_multiplier(
    values: Sequence[float] | np.ndarray,
    quantity_type: str,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, str, str]:
    """Convert per-transcript translation efficiency scores into linear multipliers (#1802).

    Returns ``(multipliers, multiplier_column, synthesis_rate_column)``:

    - ``ln_translation_efficiency_residual`` -> ``exp(score)`` ->
      ``("relative_translation_weight", "relative_protein_synthesis_rate")``
    - ``ln_translation_efficiency`` -> ``exp(alpha * score)`` ->
      ``("translation_rate", "protein_synthesis_rate")``
    - ``log2_translation_efficiency`` -> ``2 ** (alpha * score)`` ->
      ``("translation_rate", "protein_synthesis_rate")``
    - ``translation_rate`` -> linear ``score`` (>= 0) ->
      ``("translation_rate", "protein_synthesis_rate")``
    - ``linear_mean_ribosome_load`` -> linear ``score`` (>= 0, never exponentiated) ->
      ``("linear_mean_ribosome_load", "relative_protein_synthesis_rate")``

    Missing ``NaN`` entries remain ``NaN`` and are never coerced to ``0.0`` or ``1.0``.
    """
    q = validate_translation_efficiency_quantity_type(quantity_type)
    spec = TRANSLATION_EFFICIENCY_SPECS[q]
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be a finite positive float, got {alpha!r}")
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        raise ValueError(f"alpha must be strictly positive, got {alpha!r}")
    if not spec["supports_alpha"] and not math.isclose(alpha_f, 1.0):
        raise ValueError(
            f"alpha={alpha!r} is only valid for calibrated log-scale translation efficiency "
            f"(ln_translation_efficiency, log2_translation_efficiency), not {q!r}"
        )

    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if q == "ln_translation_efficiency_residual":
        out[finite] = np.exp(arr[finite])
    elif q == "ln_translation_efficiency":
        out[finite] = np.exp(alpha_f * arr[finite])
    elif q == "log2_translation_efficiency":
        out[finite] = np.power(2.0, alpha_f * arr[finite])
    else:
        if bool(np.any(arr[finite] < 0.0)):
            raise ValueError(f"{q} contains negative linear value(s); expected >= 0")
        out[finite] = arr[finite]
    return out, str(spec["multiplier_column"]), str(spec["synthesis_rate_column"])


__all__ = [
    "ANATOMICAL_TISSUE_VALUES",
    "ASSAY_DETECTOR_VALUES",
    "ASSAY_MECHANISM_VALUES",
    "BIOPHYSICAL_QUANTITY_VALUES",
    "DIGESTION_ENZYME_VALUES",
    "DISEASE_CATEGORY_VALUES",
    "EXPRESSION_MODALITY_VALUES",
    "MHC_CLASS_VALUES",
    "MRNA_ABUNDANCE_COLUMNS",
    "ORGAN_SYSTEM_VALUES",
    "PERTURBATION_MODE_VALUES",
    "PROTEIN_ABUNDANCE_COLUMNS",
    "PROTEIN_ABUNDANCE_QUANTITY_TYPES",
    "PROTEIN_SYNTHESIS_RATE_COLUMNS",
    "PROTEIN_SYNTHESIS_RATE_QUANTITY_TYPES",
    "RNA_EXPRESSION_QUANTITY_TYPES",
    "TRANSLATION_EFFICIENCY_QUANTITY_TYPES",
    "TRANSLATION_EFFICIENCY_SPECS",
    "translation_efficiency_to_multiplier",
    "validate_translation_efficiency_quantity_type",
]
