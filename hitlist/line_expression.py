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

"""Per-line RNA/transcript expression anchors for sample-aware exports.

``ms_samples`` curation in ``pmid_overrides.yaml`` names many line-like
human systems (C1R, 721.221, T2, JY and sibling donor EBV-LCLs, HAP1,
HeLa, HEK293, THP-1, SaOS-2, A375, ...) that do not map cleanly onto the
tumor/normal-tissue references used for whole-organism CTA work.

This module adds a dedicated expression-anchor layer so a downstream
sample-aware export can attach per-sample RNA evidence to every peptide
observation and, crucially, preserve *how trustworthy* that evidence is
via explicit provenance columns.

Three building blocks live here:

1. **Registry** — ``line_expression_anchors.yaml`` (per-line backend +
   aliases + parent-line + family). Parsed by
   :func:`load_line_expression_anchors`.

2. **Resolver** — :func:`resolve_sample_expression_anchor` applies the
   6-tier fallback hierarchy from issue #140:

   ===  =================================================  =====================
   1    exact line RNA / transcript quant                   registry hit w/ data
   2    parent-line or engineered-derivative RNA            follow ``parent_line``
   3    line-family stand-in (EBV-LCL → GM12878,            ``line_family``
        mono-allelic host → K562)
   4    cancer-type surrogate (pirlygenes)                  caller-supplied backend
   5    broad tissue / lineage surrogate (HPA)              ``lineage_tissue``
   6    no_expression_anchor                                tier-6 sentinel
   ===  =================================================  =====================

   Returns a :class:`SampleExpressionAnchor` carrying
   ``expression_backend``, ``expression_key``, ``expression_match_tier``,
   and ``expression_parent_key`` — the provenance contract from #140.

3. **Data** — ``line_expression.parquet`` in the data directory (built by
   :func:`hitlist.builder.build_line_expression`).  Without an index, reads
   use the packaged CSVs under ``hitlist/data/line_expression/`` enriched by
   :func:`enrich_line_expression_rows` to the same row shape a build writes,
   so pure-registry workflows work out-of-the-box.

   :func:`write_line_expression_index` stamps the index with the packaged
   build inputs' fingerprint and :data:`LINE_EXPRESSION_BUILD_VERSION`.  An
   index stamped by another build version, or not at all, is not used; one
   that differs only in packaged inputs contributes its downloaded rows for
   (line, source) pairs the current registry lists, alongside this release's
   packaged rows.  Either way the first read warns once, saying what was
   left out; reads never rebuild (#577).

Typical usage::

    from hitlist.line_expression import resolve_sample_expression_anchor

    anchor = resolve_sample_expression_anchor("JY (EBV-LCL)", pmid=28099872)
    # → SampleExpressionAnchor(expression_backend='packaged_rnaseq',
    #                          expression_key='JY',
    #                          expression_match_tier=1,
    #                          expression_parent_key=None, ...)

    from hitlist.line_expression import load_line_expression

    tpm = load_line_expression(line_key=anchor.expression_key,
                               gene_name=['TP53', 'MYC'])
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, SupportsInt

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import ArrowInvalid

from .curation_yaml import load_curation_yaml
from .dataset import dataset_path
from .parquet_io import atomic_write_parquet, concat_non_empty

_DATA_MODULE = "hitlist.data.line_expression"
_ANCHORS_RESOURCE = "hitlist.data"
_ANCHORS_FILE = "line_expression_anchors.yaml"

#: Column order of ``line_expression.parquet``: the canonical row every reader
#: sees, whether it came from a built index or from the packaged sources.
LINE_EXPRESSION_COLUMNS = (
    "backend",
    "source_id",
    "pmid",
    "reference",
    "study_label",
    "line_key",
    "parent_line_key",
    "granularity",
    "gene_id",
    "gene_name",
    "transcript_id",
    "profile_id",
    "tpm",
    "log2_tpm",
    "normalization",
    "quantifier",
    "species",
    "species_taxon_id",
    "license",
)

#: Version of the build logic and output schema of ``line_expression.parquet``.
#: Bump it whenever :func:`hitlist.builder.build_line_expression` or
#: :func:`enrich_line_expression_rows` changes what a row holds or how it is
#: derived: an index stamped with another version is not used at all, while
#: one that differs only in packaged inputs keeps its downloaded rows (#577).
LINE_EXPRESSION_BUILD_VERSION = 1

#: Parquet key-value metadata key holding :func:`line_expression_index_stamp`
#: as JSON.  It travels inside the file, so a copied or downloaded index (the
#: CI corpus, a colleague's build) carries its own provenance.
INDEX_STAMP_METADATA_KEY = b"hitlist_line_expression_index"

#: Packaged ENSG -> HGNC symbol map that fills blank ``gene_name`` values.
#: Pre-resolved offline (Ensembl 75 -> 112 -> 90, mygene.info for the tail), so
#: filling needs no pyensembl release data — which a read path must not need.
_GENE_NAME_MAP_FILE = "ensembl_gene_id_symbol.csv"

# Tier-3 class anchors — mapped by ``line_family``.  Keys MUST exist as a
# ``name`` entry in the registry so downstream resolution has a target.
_LINE_FAMILY_CLASS_ANCHOR: dict[str, str] = {
    "ebv_lcl": "GM12878",
    "mono_allelic_host": "K562",
}

#: Source ID for the GTEx v8 54-tissue median gene TPM matrix (#56).
GTEX_V8_SOURCE_ID = "GTEx_v8_tissue_median_gene"

#: Casefolded canonical tissue / lineage names → GTEx v8 ``line_key`` (``GTEx:<tissue>``).
GTEX_V8_TISSUE_ALIASES: dict[str, str] = {
    "adipose": "GTEx:Adipose - Subcutaneous",
    "adipose tissue": "GTEx:Adipose - Subcutaneous",
    "adrenal": "GTEx:Adrenal Gland",
    "adrenal gland": "GTEx:Adrenal Gland",
    "aorta": "GTEx:Artery - Aorta",
    "artery": "GTEx:Artery - Aorta",
    "blood vessel": "GTEx:Artery - Aorta",
    "vascular": "GTEx:Artery - Aorta",
    "bladder": "GTEx:Bladder",
    "urinary bladder": "GTEx:Bladder",
    "blood": "GTEx:Whole Blood",
    "blood_immune": "GTEx:Whole Blood",
    "whole blood": "GTEx:Whole Blood",
    "blood, myeloid": "GTEx:Whole Blood",
    "blood, lymphocyte": "GTEx:Whole Blood",
    "blood, b lymphocyte": "GTEx:Cells - EBV-transformed lymphocytes",
    "melanoma til": "GTEx:Whole Blood",
    "t-all": "GTEx:Whole Blood",
    "pbmc": "GTEx:Whole Blood",
    "brain": "GTEx:Brain - Cortex",
    "brain_cns": "GTEx:Brain - Cortex",
    "central nervous system": "GTEx:Brain - Cortex",
    "central nervous system (cns)": "GTEx:Brain - Cortex",
    "cns": "GTEx:Brain - Cortex",
    "cerebellum": "GTEx:Brain - Cerebellum",
    "meningioma": "GTEx:Brain - Cortex",
    "breast": "GTEx:Breast - Mammary Tissue",
    "mammary gland": "GTEx:Breast - Mammary Tissue",
    "cervix": "GTEx:Cervix - Ectocervix",
    "cervix, uterine": "GTEx:Cervix - Ectocervix",
    "colon": "GTEx:Colon - Transverse",
    "gi_tract": "GTEx:Colon - Transverse",
    "gastrointestinal tract": "GTEx:Colon - Transverse",
    "large intestine": "GTEx:Colon - Transverse",
    "ebv-lcl": "GTEx:Cells - EBV-transformed lymphocytes",
    "endocrine": "GTEx:Thyroid",
    "endometrium": "GTEx:Uterus",
    "esophagus": "GTEx:Esophagus - Mucosa",
    "fallopian tube": "GTEx:Fallopian Tube",
    "fibroblast": "GTEx:Cells - Cultured fibroblasts",
    "heart": "GTEx:Heart - Left Ventricle",
    "kidney": "GTEx:Kidney - Cortex",
    "liver": "GTEx:Liver",
    "lung": "GTEx:Lung",
    "muscle": "GTEx:Muscle - Skeletal",
    "skeletal muscle": "GTEx:Muscle - Skeletal",
    "nerve": "GTEx:Nerve - Tibial",
    "peripheral nervous system": "GTEx:Nerve - Tibial",
    "peripheral_nervous": "GTEx:Nerve - Tibial",
    "ovary": "GTEx:Ovary",
    "pancreas": "GTEx:Pancreas",
    "pituitary": "GTEx:Pituitary",
    "prostate": "GTEx:Prostate",
    "reproductive_female": "GTEx:Ovary",
    "reproductive_male": "GTEx:Prostate",
    "reproductive_privileged": "GTEx:Testis",
    "salivary gland": "GTEx:Minor Salivary Gland",
    "skin": "GTEx:Skin - Not Sun Exposed (Suprapubic)",
    "cutaneous melanoma": "GTEx:Skin - Sun Exposed (Lower leg)",
    "melanoma": "GTEx:Skin - Sun Exposed (Lower leg)",
    "small intestine": "GTEx:Small Intestine - Terminal Ileum",
    "spinal cord": "GTEx:Brain - Spinal cord (cervical c-1)",
    "spleen": "GTEx:Spleen",
    "stomach": "GTEx:Stomach",
    "testis": "GTEx:Testis",
    "thyroid": "GTEx:Thyroid",
    "thyroid gland": "GTEx:Thyroid",
    "umbilical cord blood": "GTEx:Whole Blood",
    "uterus": "GTEx:Uterus",
    "vagina": "GTEx:Vagina",
}

#: Source ID for the Human Protein Atlas v24 40-tissue gene TPM matrix (#56).
HPA_V24_TISSUE_SOURCE_ID = "HPA_v24_tissue_gene"

#: Source ID for the Human Protein Atlas v24 human cell-line gene TPM matrix (#1818, #1821).
HPA_V24_CELL_LINE_SOURCE_ID = "HPA_v24_cell_line_gene"

#: Exact-name catalog covering all DepMap 24Q4 RNA-seq and non-DepMap HPA human cell lines.
_CELL_LINE_CATALOG_FILE = "cell_line_catalog.yaml"

#: Casefolded canonical tissue / lineage names → HPA v24 ``line_key`` (``HPA:<tissue>``).
HPA_V24_TISSUE_ALIASES: dict[str, str] = {
    "appendix": "HPA:appendix",
    "bone marrow": "HPA:bone marrow",
    "cervical lymph node": "HPA:lymph node",
    "choroid plexus": "HPA:choroid plexus",
    "duodenum": "HPA:duodenum",
    "epididymis": "HPA:epididymis",
    "gallbladder": "HPA:gallbladder",
    "lymph node": "HPA:lymph node",
    "lymphoid": "HPA:lymph node",
    "mesenteric lymph node": "HPA:lymph node",
    "parathyroid": "HPA:parathyroid gland",
    "parathyroid gland": "HPA:parathyroid gland",
    "placenta": "HPA:placenta",
    "rectum": "HPA:rectum",
    "seminal vesicle": "HPA:seminal vesicle",
    "smooth muscle": "HPA:smooth muscle",
    "thymus": "HPA:thymus",
    "tongue": "HPA:tongue",
    "tonsil": "HPA:tonsil",
    "upper_aerodigestive": "HPA:tongue",
}

#: Shared casefolded anatomical organ aliases for non-human vertebrate ``reference_rnaseq``
#: profiles keyed as ``<Binomial>:<organ>`` (e.g. ``Mus musculus:spleen``, ``Bos taurus:spleen``,
#: ``Rattus norvegicus:thymus``, ``Gallus gallus:liver``, ``Sus scrofa:lung``) (#1778).
SPECIES_ORGAN_ALIASES: dict[str, str] = {
    "adrenal": "adrenal_gland",
    "adrenal gland": "adrenal_gland",
    "adrenal_gland": "adrenal_gland",
    "alveolar macrophage": "lung",
    "aorta": "aorta",
    "artery": "aorta",
    "avol-1": "spleen",
    "b cell": "spleen",
    "b-cell": "spleen",
    "bladder": "bladder",
    "blood": "spleen",
    "blood vessel": "aorta",
    "blood, b lymphocyte": "spleen",
    "blood, lymphocyte": "spleen",
    "blood, myeloid": "spleen",
    "blood_immune": "spleen",
    "bone": "bone",
    "bone marrow": "bone",
    "bone_marrow": "bone",
    "bone_connective": "bone",
    "brain": "brain",
    "brain_cns": "brain",
    "breast": "mammary_gland",
    "bursa of fabricius": "spleen",
    "bursa_of_fabricius": "spleen",
    "cecum": "colon",
    "central nervous system": "brain",
    "central nervous system (cns)": "brain",
    "cerebellum": "brain",
    "cervical lymph node": "lymph_node",
    "cns": "brain",
    "colon": "colon",
    "cortex": "brain",
    "cutaneous melanoma": "skin",
    "dc 2.4": "spleen",
    "dc2.4": "spleen",
    "dendritic cell": "spleen",
    "duodenum": "small_intestine",
    "endocrine": "adrenal_gland",
    "endometrium": "uterus",
    "epididymis": "epididymis",
    "gastrointestinal tract": "colon",
    "gi_tract": "colon",
    "heart": "heart",
    "heart muscle": "heart",
    "ileum": "small_intestine",
    "immune": "spleen",
    "inguinal lymph node": "lymph_node",
    "intestine": "small_intestine",
    "jejunum": "small_intestine",
    "kidney": "kidney",
    "kidney cortex": "kidney",
    "lactating breast": "mammary_gland",
    "large intestine": "colon",
    "liver": "liver",
    "lung": "lung",
    "lymph node": "lymph_node",
    "lymph_node": "lymph_node",
    "lymphoblast": "spleen",
    "lymphocyte": "spleen",
    "lymphoid": "lymph_node",
    "macrophage": "spleen",
    "mammary gland": "mammary_gland",
    "mammary_gland": "mammary_gland",
    "melanoma": "skin",
    "mesenteric lymph node": "lymph_node",
    "mixed_lymphoid": "spleen",
    "muscle": "skeletal_muscle",
    "ovary": "ovary",
    "pancreas": "pancreas",
    "pancreatic beta cell": "pancreas",
    "pancreatic islet": "pancreas",
    "pbmc": "spleen",
    "pbmcs": "spleen",
    "pituitary": "pituitary",
    "pituitary gland": "pituitary",
    "pk15": "kidney",
    "prostate": "prostate",
    "rectum": "colon",
    "renal cortex": "kidney",
    "reproductive_female": "ovary",
    "reproductive_male": "prostate",
    "reproductive_privileged": "testis",
    "skeletal muscle": "skeletal_muscle",
    "skeletal_muscle": "skeletal_muscle",
    "skin": "skin",
    "small intestine": "small_intestine",
    "small_intestine": "small_intestine",
    "spinal cord": "spinal_cord",
    "spinal_cord": "spinal_cord",
    "spleen": "spleen",
    "splenocyte": "spleen",
    "stomach": "stomach",
    "t cell": "spleen",
    "t-cell": "spleen",
    "testis": "testis",
    "thymus": "thymus",
    "tongue": "tongue",
    "upper_aerodigestive": "tongue",
    "urinary bladder": "bladder",
    "uterus": "uterus",
    "vagina": "vagina",
    "vascular": "aorta",
    "whole blood": "spleen",
}

#: Legacy mouse tissue alias dictionary preserved for backward compatibility.
MOUSE_TISSUE_ALIASES: dict[str, str] = {
    k: f"Mus musculus:{v}" for k, v in SPECIES_ORGAN_ALIASES.items()
}


def resolve_species_tissue_key(species: str | None, tissue_label: str | None) -> str | None:
    """Map ``(species, tissue_label)`` to a canonical ``<Binomial>:<organ>`` ``line_key`` (#1778)."""
    raw = str(tissue_label or "").strip()
    sp_raw = str(species or "").strip()
    if not raw or not sp_raw:
        return None
    from .curation import canonical_binomial_species

    sp_canon = canonical_binomial_species(sp_raw) or sp_raw
    if sp_canon == "Canis lupus familiaris":
        sp_canon = "Canis lupus"
    prefix = f"{sp_canon}:"
    if raw.startswith(prefix):
        return raw
    if sp_canon == "Mus musculus" and raw.startswith("Mouse:"):
        bare_m = raw[6:].strip().casefold().replace(" ", "_")
        return f"Mus musculus:{SPECIES_ORGAN_ALIASES.get(bare_m, bare_m)}"
    low = raw.casefold()
    organ = SPECIES_ORGAN_ALIASES.get(low) or SPECIES_ORGAN_ALIASES.get(low.replace("_", " "))
    if organ:
        return f"{sp_canon}:{organ}"
    for src in _load_sources_yaml():
        if src.get("backend") in {"reference_rnaseq", "mouse_rnaseq"} and (
            canonical_binomial_species(str(src.get("species") or "")) == sp_canon
        ):
            for cov in src.get("cell_lines_covered") or []:
                cov_str = str(cov)
                if ":" in cov_str:
                    _, bare = cov_str.split(":", 1)
                    if bare.casefold() in {low, low.replace(" ", "_")}:
                        return cov_str
    return None


def resolve_mouse_tissue_key(tissue_label: str | None) -> str | None:
    """Map a mouse tissue/organ label to canonical ``Mus musculus:<organ>`` ``line_key`` (#1778)."""
    return resolve_species_tissue_key("Mus musculus", tissue_label)


def load_expression_source_metadata() -> dict[str, dict]:
    """Return declarative pipeline/reference metadata keyed by ``source_id`` for v2 manifests (#1778, #1821).

    Reads all RNA-seq pipeline/reference fields directly from
    ``hitlist/data/line_expression/sources.yaml`` (with ``study_rnaseq.yaml``
    fallback for study-level ``library_prep``) and bulk proteomics provenance
    from ``hitlist/data/bulk_proteomics/sources.yaml``.
    """
    study_by_id = {
        str(s.get("source_id") or ""): s for s in _load_study_rnaseq_yaml() if s.get("source_id")
    }
    out: dict[str, dict] = {}
    for src in _load_sources_yaml():
        sid = str(src.get("source_id") or "").strip()
        if not sid:
            continue
        backend = str(src.get("backend") or "").strip()
        gran = str(src.get("granularity") or "gene").strip()
        norm = str(src.get("normalization") or "tpm").strip()
        quant = str(src.get("quantifier") or "").strip()
        study_extra = study_by_id.get(sid, {})
        lib_prep = str(
            src.get("library_prep") or study_extra.get("library_prep") or "polyA_bulk_rnaseq"
        )
        qtype = str(src.get("quantity_type") or ("fpkm" if norm == "fpkm" else "tpm"))
        denom = str(src.get("denominator_scope") or "full_transcriptome")
        strandedness = str(src.get("strandedness") or "unknown")
        genome_build = str(src.get("genome_build") or "unknown")
        ref_annot = str(src.get("reference_annotation") or "unknown")
        agg = str(src.get("aggregation") or "unknown")
        quant_version = str(src.get("quantifier_version") or quant or "unknown")
        zeros_retained = src.get("zeros_retained")
        out[sid] = {
            "species": str(src.get("species") or "Homo sapiens"),
            "backend": backend,
            "modality": "rna_transcript" if gran == "transcript" else "rna_gene",
            "biophysical_quantity": "mrna_abundance",
            "assay_type": "bulk_rna_seq",
            "quantity_type": qtype,
            "native_transform": norm,
            "length_normalized": True,
            "denominator_scope": denom,
            "quantifier": quant or "unknown",
            "quantifier_version": quant_version,
            "library_prep": lib_prep,
            "strandedness": strandedness,
            "genome_build": genome_build,
            "reference_annotation": ref_annot,
            "aggregation": agg,
            "zeros_retained": zeros_retained,
            "pmid": src.get("pmid"),
            "reference": str(src.get("reference") or ""),
            "license": str(src.get("license") or ""),
        }
    # Bulk proteomics baselines in expression.parquet (authoritative PMID/reference
    # sourced from hitlist/data/bulk_proteomics/sources.yaml; #1821).
    bulk_sources_by_id: dict[str, dict] = {}
    bulk_yaml_path = Path(str(files("hitlist.data.bulk_proteomics") / "sources.yaml"))
    if bulk_yaml_path.is_file():
        bulk_doc = load_curation_yaml(bulk_yaml_path) or {}
        for bs in bulk_doc.get("sources") or []:
            bsid = str(bs.get("source_id") or "").strip()
            if bsid:
                bulk_sources_by_id[bsid] = bs

    bj_meta = bulk_sources_by_id.get("Bekker-Jensen_2017", {})
    out.setdefault(
        "Bekker-Jensen_2017",
        {
            "species": str(bj_meta.get("species") or "Homo sapiens"),
            "backend": "bulk_protein",
            "modality": "bulk_protein",
            "biophysical_quantity": "protein_abundance",
            "assay_type": "bulk_shotgun_proteomics",
            "quantity_type": "protein_log2_intensity",
            "native_transform": "log2_lfq_intensity",
            "length_normalized": False,
            "denominator_scope": "detected_proteome",
            "quantifier": "maxquant_lfq",
            "quantifier_version": str(bj_meta.get("search_engine") or "MaxQuant 1.5.3.19"),
            "library_prep": "trypsin_high_ph_rp_46f",
            "strandedness": "na",
            "genome_build": "GRCh38",
            "reference_annotation": "UniProt_human",
            "aggregation": "deepest_trypsin_whole_cell_arm",
            "zeros_retained": False,
            "pmid": bj_meta.get("pmid", 28601559),
            "reference": str(bj_meta.get("reference") or "PMID:28601559"),
            "license": "CC BY 4.0",
        },
    )
    ccle_meta = bulk_sources_by_id.get("CCLE_Nusinow_2020", {})
    out.setdefault(
        "CCLE_Nusinow_2020",
        {
            "species": str(ccle_meta.get("species") or "Homo sapiens"),
            "backend": "bulk_protein",
            "modality": "bulk_protein",
            "biophysical_quantity": "protein_abundance",
            "assay_type": "bulk_tmt_proteomics",
            "quantity_type": "protein_abundance_log2_normalized",
            "native_transform": "tmt_normalized_log2_ratio",
            "length_normalized": False,
            "denominator_scope": "detected_proteome",
            "quantifier": "tmt10plex_bridge_normalized",
            "quantifier_version": str(ccle_meta.get("search_engine") or "COMET + Mascot"),
            "library_prep": "trypsin_basic_rp_12f",
            "strandedness": "na",
            "genome_build": "GRCh38",
            "reference_annotation": "UniProt_human",
            "aggregation": "line_protein_relative_abundance",
            "zeros_retained": False,
            "pmid": ccle_meta.get("pmid", 31978347),
            "reference": str(ccle_meta.get("reference") or "PMID:31978347"),
            "license": "CC BY 4.0",
        },
    )
    return out


def resolve_hpa_tissue_key(tissue_label: str | None) -> str | None:
    """Map a tissue/lineage label to a canonical HPA v24 ``line_key`` (``HPA:<tissue>``) (#56, #1867)."""
    raw = str(tissue_label or "").strip()
    if not raw:
        return None
    if raw.startswith("HPA:"):
        return raw
    low = raw.casefold()
    low_sp = low.replace("_", " ")
    if low in HPA_V24_TISSUE_ALIASES:
        return HPA_V24_TISSUE_ALIASES[low]
    if low_sp in HPA_V24_TISSUE_ALIASES:
        return HPA_V24_TISSUE_ALIASES[low_sp]
    for src in _load_sources_yaml():
        if src.get("source_id") == HPA_V24_TISSUE_SOURCE_ID:
            for cov in src.get("cell_lines_covered") or []:
                cov_str = str(cov)
                bare = cov_str[4:] if cov_str.startswith("HPA:") else cov_str
                if bare.casefold() in {low, low_sp}:
                    return cov_str
    return None


def resolve_gtex_tissue_key(tissue_label: str | None) -> str | None:
    """Map a tissue/lineage label to a canonical GTEx v8 ``line_key`` (``GTEx:<tissue>``).

    Accepts exact ``GTEx:<tissue>`` keys, raw GTEx tissue names (e.g. ``"Liver"``,
    ``"Whole Blood"``, ``"Brain - Cortex"``), canonical underscore organ names
    (e.g. ``"small_intestine"``), or common hitlist ``source_tissue`` /
    ``lineage_tissue`` aliases (e.g. ``"blood"``, ``"central nervous system (CNS)"``).
    Returns ``None`` when no GTEx v8 tissue matches (#1867).
    """
    raw = str(tissue_label or "").strip()
    if not raw:
        return None
    if raw.startswith("GTEx:"):
        return raw
    low = raw.casefold()
    low_sp = low.replace("_", " ")
    if low in GTEX_V8_TISSUE_ALIASES:
        return GTEX_V8_TISSUE_ALIASES[low]
    if low_sp in GTEX_V8_TISSUE_ALIASES:
        return GTEX_V8_TISSUE_ALIASES[low_sp]
    # Exact match against GTEx v8 tissue names from sources.yaml
    for src in _load_sources_yaml():
        if src.get("source_id") == GTEX_V8_SOURCE_ID:
            for cov in src.get("cell_lines_covered") or []:
                cov_str = str(cov)
                bare = cov_str[5:] if cov_str.startswith("GTEx:") else cov_str
                if bare.casefold() in {low, low_sp}:
                    return cov_str
    return None


# ── Paths ───────────────────────────────────────────────────────────────────


def line_expression_path() -> Path:
    """Path to the built ``line_expression.parquet`` in ``data_dir()``."""
    from .downloads import data_dir

    return dataset_path("line_expression.parquet", root=data_dir())


def is_line_expression_built() -> bool:
    """Whether a ``line_expression.parquet`` file exists — nothing more.

    Kept as a plain existence check, like ``observations.is_built()``: it
    does not say whether reads will *use* the file.  Ask
    :func:`line_expression_index_is_current` for that; an unstamped, stale or
    unreadable index exists but is not current.  Nothing in hitlist uses this
    predicate to decide whether to rebuild.
    """
    return line_expression_path().exists()


# ── YAML loaders ────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _load_anchors_yaml() -> list[dict]:
    data = load_curation_yaml(files(_ANCHORS_RESOURCE) / _ANCHORS_FILE)
    return list(data.get("lines", []) or [])


@lru_cache(maxsize=1)
def _load_sources_yaml() -> list[dict]:
    data = load_curation_yaml(files(_DATA_MODULE) / "sources.yaml")
    return list(data.get("sources", []) or [])


@lru_cache(maxsize=1)
def _load_study_rnaseq_yaml() -> list[dict]:
    path = files(_DATA_MODULE) / "study_rnaseq.yaml"
    data = load_curation_yaml(path)
    return list(data.get("studies", []) or [])


@lru_cache(maxsize=1)
def _load_cell_line_catalog_yaml() -> list[dict]:
    path = Path(str(files(_DATA_MODULE) / _CELL_LINE_CATALOG_FILE))
    if not path.is_file():
        return []
    data = load_curation_yaml(path)
    return list((data or {}).get("lines", []) or [])


def load_line_expression_anchors() -> list[dict]:
    """Return the line-expression anchor registry (one dict per line)."""
    # Defensive copy so callers mutating the dicts never corrupt the cache.
    return [dict(entry) for entry in _load_anchors_yaml()]


def load_cell_line_expression_catalog() -> list[dict]:
    """Return exact-match cell-line expression catalog entries (DepMap 24Q4 + non-DepMap HPA) (#1818)."""
    return [dict(entry) for entry in _load_cell_line_catalog_yaml()]


def load_line_expression_sources() -> list[dict]:
    """Return per-source metadata from ``line_expression/sources.yaml``."""
    return [dict(entry) for entry in _load_sources_yaml()]


def load_study_rnaseq_studies() -> list[dict]:
    """Return declarative Tier-0/same-study RNA-seq contracts from ``study_rnaseq.yaml`` (#1778)."""
    return [dict(entry) for entry in _load_study_rnaseq_yaml()]


@lru_cache(maxsize=1)
def _cell_line_catalog_index() -> tuple[dict[str, dict], dict[str, dict]]:
    """O(1) exact-name index over ``cell_line_catalog.yaml`` (never used for prose substring scans)."""
    exact: dict[str, dict] = {}
    compact_hits: dict[str, list[dict]] = {}
    for entry in _load_cell_line_catalog_yaml():
        key = str(entry.get("expression_key") or "").strip()
        backend = str(entry.get("expression_backend") or "").strip()
        if not key or not backend or backend == "none":
            continue
        tokens = [
            str(entry.get("name") or "").strip(),
            key,
            *(str(a).strip() for a in (entry.get("aliases") or [])),
        ]
        seen_compact: set[str] = set()
        for tok in tokens:
            if not tok:
                continue
            low = tok.casefold()
            exact.setdefault(low, entry)
            comp = _compact_line_token(low)
            if len(comp) >= 4 and not comp.isdigit() and comp not in seen_compact:
                seen_compact.add(comp)
                compact_hits.setdefault(comp, []).append(entry)
    compact_unique = {k: v[0] for k, v in compact_hits.items() if len(v) == 1}
    return exact, compact_unique


def _lookup_catalog_entry_exact(label: str | None) -> tuple[dict, str] | None:
    """Resolve an exact cell-line identifier against ``cell_line_catalog.yaml`` (#1818)."""
    raw = str(label or "").strip()
    if not raw:
        return None
    exact_idx, compact_idx = _cell_line_catalog_index()
    # Try raw label and minimal cell-suffix stripping only (never arbitrary prose substrings).
    candidates = [raw]
    stripped_cells = re.sub(r"\s+cells?$", "", raw, flags=re.IGNORECASE).strip()
    if stripped_cells and stripped_cells != raw:
        candidates.append(stripped_cells)
    no_paren = re.sub(r"\s*\([^)]*\)\s*$", "", stripped_cells or raw).strip()
    if no_paren and no_paren not in candidates:
        candidates.append(no_paren)
    for cand in candidates:
        low = cand.casefold()
        hit = exact_idx.get(low)
        if hit is not None:
            return hit, cand
    for cand in candidates:
        comp = _compact_line_token(cand)
        if comp:
            hit = compact_idx.get(comp)
            if hit is not None:
                return hit, cand
    return None


@lru_cache(maxsize=1)
def _alias_to_expression_key() -> dict[str, str]:
    """Casefolded alias / canonical-name → ``expression_key`` lookup.

    Used by the builder to harmonize external line identifiers (e.g. DepMap
    ``StrippedCellLineName``, HPA cell-line names) onto the stable keys the
    registry expects. Entries with ``expression_backend == "none"`` are
    skipped — they carry no data and shouldn't claim a ``line_key``.
    """
    m: dict[str, str] = {}
    for entry in _load_anchors_yaml():
        key = entry.get("expression_key")
        backend = entry.get("expression_backend") or ""
        if not key or backend == "none":
            continue
        for alias in entry.get("aliases") or []:
            a = str(alias).casefold().strip()
            if a:
                m.setdefault(a, str(key))
        name = entry.get("name")
        if name:
            m.setdefault(str(name).casefold().strip(), str(key))
            # Also map with hyphens/dots stripped so DepMap's
            # ``StrippedCellLineName`` (e.g. "SAOS2", "THP1") matches
            # registry names like "SaOS-2", "THP-1".
            stripped = "".join(c for c in str(name) if c.isalnum()).casefold()
            if stripped:
                m.setdefault(stripped, str(key))
    # Extend with O(1) exact catalog lines (DepMap 24Q4 + non-DepMap HPA),
    # never overriding curated anchor keys.
    for entry in _load_cell_line_catalog_yaml():
        key = str(entry.get("expression_key") or "").strip()
        backend = str(entry.get("expression_backend") or "").strip()
        if not key or not backend or backend == "none":
            continue
        for tok in (
            str(entry.get("name") or "").strip(),
            key,
            *(str(a).strip() for a in (entry.get("aliases") or [])),
        ):
            if not tok:
                continue
            low = tok.casefold()
            m.setdefault(low, key)
            stripped = "".join(c for c in low if c.isalnum())
            if len(stripped) >= 4 and not stripped.isdigit():
                m.setdefault(stripped, key)
    return m


def resolve_line_key(label: str) -> str | None:
    """Map an external label (e.g. DepMap name) to the registry ``expression_key``.

    Returns the stable ``expression_key`` when ``label`` matches a registered
    alias, the canonical line name, or the punctuation-stripped canonical
    name. ``None`` on no match. Case-insensitive.
    """
    if not label:
        return None
    lookup = _alias_to_expression_key()
    low = str(label).casefold().strip()
    if low in lookup:
        return lookup[low]
    stripped = "".join(c for c in low if c.isalnum())
    return lookup.get(stripped)


# ── Resolver ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SampleExpressionAnchor:
    """Outcome of :func:`resolve_sample_expression_anchor`.

    Attributes
    ----------
    expression_backend
        Backend identifier matching the registry (``depmap_rna``,
        ``packaged_rnaseq``, ``encode_rnaseq``, or ``none``).
    expression_key
        Key joined against the line-expression parquet's ``line_key``
        column.  Empty string when ``expression_backend == "none"``.
    expression_match_tier
        1 = exact line, 2 = parent-line, 3 = line-family class anchor,
        4 = cancer-type surrogate (pirlygenes), 5 = broad tissue
        surrogate (HPA), 6 = no anchor available.
    expression_parent_key
        Canonical line that actually provided the data when the match
        was a fallback (tier ≥ 2).  ``None`` at tier 1 and tier 6.
    source_ids
        Source IDs contributing the resolved line's data (from the
        anchor registry).  Empty when resolution is tier ≥ 4 or tier 6.
    reason
        Short human-readable explanation of why this tier fired.
    matched_alias
        The alias (substring) that matched the input label, if any.
    """

    expression_backend: str
    expression_key: str
    expression_match_tier: int
    expression_parent_key: str | None = None
    source_ids: tuple[str, ...] = ()
    reason: str = ""
    matched_alias: str | None = None


def _anchor_by_name(name: str) -> dict | None:
    if not name:
        return None
    for entry in _load_anchors_yaml():
        if entry.get("name") == name:
            return entry
    return None


def _compact_line_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def resolve_expression_parent_profile_key(
    parent_key: str | None,
    expression_backend: str = "",
    *,
    available_profiles: Collection[tuple[str, str]] | None = None,
    anchors: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, str] | None:
    """Resolve a display ``expression_parent_key`` spelling to its indexed profile key (#1203).

    Keeps the submitted display spelling (e.g. ``"Raji"``, ``"SaOS-2"``,
    ``"HCT 116"``, ``"SCaBER"``) available for display while resolving it to the
    canonical ``(line_key, expression_backend)`` profile identifier (e.g.
    ``("RAJI", "depmap_rna")``, ``("SAOS2", "depmap_rna")``,
    ``("HCT116", "depmap_rna")``, ``("SCABER", "depmap_rna")``) for joins.

    Raises :class:`ValueError` if an alias resolves ambiguously to more than one
    distinct profile. Returns ``None`` for blank or unindexed/unrecognized keys.
    """
    raw = str(parent_key or "").strip()
    if not raw:
        return None
    backend = str(expression_backend or "").strip()
    if backend == "none":
        backend = ""
    profiles_set: set[tuple[str, str]] | None = (
        {(str(k).strip(), str(b).strip()) for k, b in available_profiles}
        if available_profiles is not None
        else None
    )

    # 1. Exact direct profile match in available_profiles when present.
    if profiles_set is not None:
        if backend:
            if (raw, backend) in profiles_set:
                return (raw, backend)
        else:
            direct = sorted({(k, b) for k, b in profiles_set if k == raw})
            if len(direct) == 1:
                return direct[0]
            if len(direct) > 1:
                raise ValueError(
                    f"Ambiguous expression_parent_key {raw!r} matches multiple indexed profiles: "
                    f"{direct}"
                )

    # 2. Registry alias/name/expression_key resolution (case- and separator-normalized).
    raw_cf = raw.casefold()
    raw_compact = _compact_line_token(raw)
    registry_entries = anchors if anchors is not None else _load_anchors_yaml()
    by_name = {
        str(e.get("name") or "").strip(): e
        for e in registry_entries
        if str(e.get("name") or "").strip()
    }

    exact_candidates: set[tuple[str, str]] = set()
    compact_candidates: set[tuple[str, str]] = set()
    for entry in registry_entries:
        e_name = str(entry.get("name") or "").strip()
        e_key = str(entry.get("expression_key") or "").strip()
        e_backend = str(entry.get("expression_backend") or "").strip()
        if not e_key or not e_backend:
            p_name = str(entry.get("parent_line") or "").strip()
            parent_entry = by_name.get(p_name) if p_name else None
            if parent_entry is not None:
                e_key = str(parent_entry.get("expression_key") or "").strip()
                e_backend = str(parent_entry.get("expression_backend") or "").strip()
        if not e_key or not e_backend or e_backend == "none":
            continue
        if backend and e_backend != backend:
            continue
        if profiles_set is not None and (e_key, e_backend) not in profiles_set:
            continue

        tokens = [
            tok
            for tok in (
                e_name,
                e_key,
                *(str(a).strip() for a in (entry.get("aliases") or ()) if str(a).strip()),
            )
            if tok
        ]
        if any(tok.casefold() == raw_cf for tok in tokens):
            exact_candidates.add((e_key, e_backend))
        elif raw_compact and any(_compact_line_token(tok) == raw_compact for tok in tokens):
            compact_candidates.add((e_key, e_backend))

    candidates = exact_candidates or compact_candidates
    if len(candidates) == 1:
        return next(iter(candidates))
    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous expression_parent_key alias {raw!r} resolves to multiple profiles: "
            f"{sorted(candidates)}"
        )

    # 3. Fallback case-/separator-folded match against available_profiles when supplied.
    if profiles_set is not None:
        prof_exact = sorted(
            {
                (k, b)
                for k, b in profiles_set
                if (not backend or b == backend) and k.casefold() == raw_cf
            }
        )
        if len(prof_exact) == 1:
            return prof_exact[0]
        if len(prof_exact) > 1:
            raise ValueError(
                f"Ambiguous expression_parent_key {raw!r} matches multiple indexed profiles: "
                f"{prof_exact}"
            )
        if raw_compact:
            prof_compact = sorted(
                {
                    (k, b)
                    for k, b in profiles_set
                    if (not backend or b == backend) and _compact_line_token(k) == raw_compact
                }
            )
            if len(prof_compact) == 1:
                return prof_compact[0]
            if len(prof_compact) > 1:
                raise ValueError(
                    f"Ambiguous expression_parent_key {raw!r} matches multiple indexed profiles: "
                    f"{prof_compact}"
                )

    return None


def _is_alias_boundary_ok(alias: str, label: str, pos: int) -> bool:
    """Word-boundary check for a substring hit.

    Required on the left only when the alias starts with an alphanumeric
    character; ditto on the right for the last character.  Aliases that
    already begin (or end) with punctuation (``.221``, ``hla-b*51:01``)
    provide their own boundary, so forcing an additional one would break
    matches like ``".221"`` inside ``"721.221-HLA-A*11:01"``.

    This rule lets us drop the trailing-space hack from the YAML while
    still rejecting false positives like ``"jy"`` inside ``"JYH"``.
    """
    first, last = alias[0], alias[-1]
    if first.isalnum() and pos > 0 and label[pos - 1].isalnum():
        return False
    end = pos + len(alias)
    return not (last.isalnum() and end < len(label) and label[end].isalnum())


_FEEDER_SUFFIX_RE = re.compile(r"^\s+feeders?\b")


def _find_all_anchors_by_label(label: str) -> list[tuple[dict, str]]:
    """Return one best ``(entry, matched_alias)`` per distinct reference line in *label*.

    Applies word-boundary matching (:func:`_is_alias_boundary_ok`), skips hits
    explicitly tagged as feeder cells (e.g. ``"A549 feeders"`` in cross-presentation
    assays), and collapses derivative entries sharing the same :func:`_reference_line`
    (keeping the longest matching alias, e.g. ``C1R-HLA`` over ``C1R``).

    Returning >1 entry signals a multi-line or disjunctive group label (e.g.
    ``"MAVER-1 / DOHH2"``, ``"PC-9, NCI-H1975, RA007"``, ``"MUTZ3 ... and THP1"``)
    that must not silently pick one line's Tier 1 profile (#1232).
    """
    if not label:
        return []
    low = label.casefold()
    by_ref: dict[str, tuple[dict, str, int, int]] = {}
    for order, entry in enumerate(_load_anchors_yaml()):
        ref_line = _reference_line(entry)
        for alias in entry.get("aliases", []) or []:
            a = str(alias).casefold().strip()
            if not a:
                continue
            idx = 0
            hit_pos = -1
            while True:
                i = low.find(a, idx)
                if i < 0:
                    break
                end = i + len(a)
                if _is_alias_boundary_ok(a, low, i) and not _FEEDER_SUFFIX_RE.match(low[end:]):
                    hit_pos = i
                    break
                idx = i + 1
            if hit_pos >= 0:
                prev = by_ref.get(ref_line)
                if prev is None or len(a) > prev[2]:
                    by_ref[ref_line] = (entry, str(alias), len(a), order)
    ordered = sorted(by_ref.values(), key=lambda item: (-item[2], item[3]))
    return [(entry, alias) for entry, alias, _, _ in ordered]


def _find_anchor_by_label(label: str) -> tuple[dict, str] | None:
    """Return the (entry, matched_alias) for the longest alias that hits.

    Matches aliases with word-boundary awareness (see
    :func:`_is_alias_boundary_ok`): a substring hit only counts when it's
    flanked by punctuation / whitespace / string-boundary on the side(s)
    where the alias is alphanumeric.  Longest winning alias wins; ties
    are resolved deterministically by YAML entry order.
    """
    hits = _find_all_anchors_by_label(label)
    return hits[0] if hits else None


def _resolve_single_line_anchor(
    *,
    sample_label: str = "",
    cell_name: str | None = None,
) -> tuple[tuple[dict, str] | None, str | None]:
    """Resolve an unambiguous single cell-line anchor, specimen-first (#1232).

    Resolution order:
    1. Explicit ``cell_name`` first (raw label, exact anchor name, and parsed
       ``cell_line_name`` stripping IEDB ``"<line> cell (...)"`` wrappers).
       If ``cell_name`` identifies a single reference line ``R``, ``sample_label``
       may refine it ONLY to a more specific derivative of that *same* reference
       line ``R`` (e.g. ``HeLa`` -> ``HeLa.ABC-KO``, ``C1R`` -> ``C1R-HLA``);
       an incompatible or multi-line ``sample_label`` can never hijack ``cell_name``.
    2. If ``cell_name`` is a registered distinct cell line in ``cell_lines.yaml``
       without an expression anchor entry yet, refuse to borrow another cell
       line's anchor from ``sample_label``.
    3. Otherwise (blank or generic ``cell_name`` such as ``"lymphoblast"``,
       ``"epithelial cell"``, ``"dendritic cell"``), inspect ``sample_label``:
       accept only when ``sample_label`` resolves to **exactly one** distinct
       reference line. Multi-line / disjunctive group labels (>=2 reference
       lines) return ``(None, reason)`` so callers fall back to tissue/class or
       unresolved rather than picking an arbitrary line at Tier 1.
    """
    from .cell_name_parser import parse_cell_name
    from .curation import registry_verdict

    cell_str = str(cell_name or "").strip()
    label_str = str(sample_label or "").strip()

    cell_hits: list[tuple[dict, str]] = []
    if cell_str:
        cell_hits = _find_all_anchors_by_label(cell_str)
        if not cell_hits:
            exact_cell = _anchor_by_name(cell_str)
            if exact_cell is not None:
                cell_hits = [(exact_cell, str(exact_cell.get("name") or "").lower())]
        if not cell_hits:
            parsed_line = parse_cell_name(cell_str).cell_line_name.strip()
            if parsed_line and parsed_line != cell_str:
                cell_hits = _find_all_anchors_by_label(parsed_line)
                if not cell_hits:
                    exact_parsed = _anchor_by_name(parsed_line)
                    if exact_parsed is not None:
                        cell_hits = [(exact_parsed, str(exact_parsed.get("name") or "").lower())]

    label_hits = _find_all_anchors_by_label(label_str) if label_str else []

    if len(cell_hits) == 1:
        cell_match = cell_hits[0]
        cell_ref = _reference_line(cell_match[0])
        if (
            len(label_hits) == 1
            and _reference_line(label_hits[0][0]) == cell_ref
            and (
                len(label_hits[0][1]) > len(cell_match[1])
                or (label_hits[0][0].get("parent_line") and not cell_match[0].get("parent_line"))
            )
        ):
            # Same reference line — prefer the more specific derivative entry
            # (e.g. cell_name="HeLa" + sample_label="HeLa.ABC-KO-HLA-B*51:01").
            return label_hits[0], None
        return cell_match, None

    if len(cell_hits) > 1:
        names = ", ".join(sorted({_reference_line(e) for e, _ in cell_hits}))
        return None, f"ambiguous multi-line cell_name ({names})"

    # Unmatched by curated anchors: check exact-name cell_line_catalog.yaml on
    # explicit cell_name first (never substring-scanning free-text prose!).
    if cell_str:
        parsed_line = parse_cell_name(cell_str).cell_line_name.strip()
        for cand in (parsed_line, cell_str):
            if not cand:
                continue
            cat_hit = _lookup_catalog_entry_exact(cand)
            if cat_hit is not None:
                return cat_hit, None
        # If cell_name explicitly names a distinct registered cell line in
        # cell_lines.yaml without an expression anchor or catalog entry, refuse
        # to steal another cell line's profile from a comparator/group sample_label.
        if parsed_line and registry_verdict(parsed_line) is not None:
            return None, f"registered cell line '{parsed_line}' has no exact expression anchor"

    if len(label_hits) == 1:
        return label_hits[0], None
    if len(label_hits) > 1:
        names = ", ".join(sorted({_reference_line(e) for e, _ in label_hits}))
        return None, f"ambiguous multi-line sample_label ({names}); refusing arbitrary line anchor"

    # Finally, allow an exact full-string match of sample_label against
    # cell_line_catalog.yaml (e.g. resolve_sample_expression_anchor("NCI-H460")
    # or "BT-474 cells"), without ever substring-matching inside free-text prose.
    if label_str:
        cat_label_hit = _lookup_catalog_entry_exact(label_str)
        if cat_label_hit is not None:
            return cat_label_hit, None
    return None, None


def _entry_has_exact_line_data(entry: dict) -> bool:
    """True iff the entry has a backend and a source with rows for its key."""
    backend = entry.get("expression_backend") or ""
    key = entry.get("expression_key") or ""
    if not backend or backend == "none" or not key:
        return False
    source_ids = [str(s) for s in (entry.get("source_ids") or [])]
    if not source_ids:
        return False
    available = _available_expression_sources()
    return any((str(key), sid) in available for sid in source_ids)


def _available_expression_sources() -> frozenset[tuple[str, str]]:
    path = line_expression_path()
    return _expression_sources_at(
        str(path), _artifact_signature(path), packaged_line_expression_fingerprint()
    )


@lru_cache(maxsize=4)
def _expression_sources_at(
    path: str, signature: tuple[int, int, int] | None, fingerprint: str
) -> frozenset[tuple[str, str]]:
    """Source availability, read once per artifact identity and packaged inputs."""
    state, _ = _index_status(path, signature, fingerprint)
    if state == "current":
        pairs = _index_pairs(path)
        if pairs is not None:
            return pairs
    elif state != "absent":
        _warn_about_index(path, signature, fingerprint)
    packaged = _pairs(_packaged_rows(fingerprint))
    if signature is not None and state in ("legacy", "inputs_changed"):
        return packaged | _carry_plan(path, signature, fingerprint).kept
    return packaged


#: Outcomes of :func:`_curated_engineering`.  ``unresolved`` means the label
#: names no curated arm; it comes with the reference lines of the study's
#: engineered arms, and a row anchored to one of those lines is not known to
#: be unmodified, so it must not claim exact-line RNA.
_ENGINEERED, _NOT_ENGINEERED, _UNRESOLVED = "engineered", "not_engineered", "unresolved"


def _reference_line(entry: dict) -> str:
    """The root registry line an entry derives from, following ``parent_line``.

    ``HAP1-KO`` -> ``HAP1``; a root entry is its own reference line.  This is
    how two labels are compared as *lines*: through the registry the resolver
    matches them against, not as strings.
    """
    visited: set[str] = set()
    current = entry
    while True:
        parent_name = current.get("parent_line")
        parent = _anchor_by_name(parent_name) if parent_name else None
        if parent is None or not parent_name or parent_name in visited:
            return str(current.get("name") or "")
        visited.add(parent_name)
        current = parent


def _curated_engineering(pmid: object, sample_label: str) -> tuple[str, frozenset[str]]:
    """What curation says about the material behind ``(pmid, sample_label)``.

    Returns ``(state, engineered_lines)``.  ``engineered`` / ``not_engineered``
    when the label names curated arms of that study (no curated study reuses a
    label across arms that disagree; if one did, any engineered arm wins,
    since tier 1 would claim a measurement its curation cannot back).  When it
    names no arm — a row ``_consensus_meta`` could not assign — the state is
    ``unresolved`` with the reference lines (:func:`_reference_line`) the
    study's engineered arms resolve to, possibly none, and the caller demotes
    only a row anchored to one of *those* lines: an unassigned HAP1 row in
    HAP1's wild-type-plus-knockout study, but not a JY row in a study whose
    only engineered arm is a Raji transfectant.  A missing or uncurated
    ``pmid`` gives ``not_engineered``.
    """
    none = frozenset()
    if pmid is None or pd.isna(pmid):
        return _NOT_ENGINEERED, none
    from .conditions import is_engineered_material
    from .curation import load_pmid_overrides

    if not isinstance(pmid, (SupportsInt, str)):
        return _NOT_ENGINEERED, none
    study = load_pmid_overrides().get(int(pmid))
    if not study:
        return _NOT_ENGINEERED, none
    arms = study.get("ms_samples") or []
    label = str(sample_label or "").strip()
    named = [a for a in arms if label and str(a.get("sample_label") or "").strip() == label]
    if named:
        engineered = any(is_engineered_material(a) for a in named)
        return (_ENGINEERED if engineered else _NOT_ENGINEERED), none
    lines = frozenset(
        _reference_line(entry)
        for arm in arms
        if is_engineered_material(arm)
        for entry, _ in _find_all_anchors_by_label(str(arm.get("sample_label") or ""))
    )
    return _UNRESOLVED, lines


def _entry_is_available(
    entry: dict,
    available_profiles: frozenset[tuple[str, str]] | None = None,
) -> bool:
    """Whether ``entry`` has an indexed profile available for resolution (#1586)."""
    if available_profiles is None:
        return _entry_has_exact_line_data(entry)
    backend = str(entry.get("expression_backend") or "").strip()
    key = str(entry.get("expression_key") or "").strip()
    if not backend or backend == "none" or not key:
        return False
    return (key, backend) in available_profiles


def _resolve_via_parent(
    entry: dict,
    available_profiles: frozenset[tuple[str, str]] | None = None,
) -> tuple[dict, str] | None:
    """Walk ``parent_line`` until a parent with exact-line data is found."""
    visited: set[str] = set()
    current = entry
    while True:
        parent_name = current.get("parent_line")
        if not parent_name or parent_name in visited:
            return None
        visited.add(parent_name)
        parent = _anchor_by_name(parent_name)
        if parent is None:
            return None
        if _entry_is_available(parent, available_profiles):
            return parent, parent_name
        current = parent


_GENERIC_EBV_LCL_RE = re.compile(
    r"(?<![a-z0-9])"
    r"(?:ebv[\s_-]*lcl|b[\s_-]*lcl|ebv[\s_-]*transformed\s+b[\s_-]*lymphoblastoid)"
    r"(?![a-z0-9])"
)


def _is_generic_ebv_lcl(
    *,
    sample_label: str,
    cell_name: str | None,
    lineage_tissue: str | None,
    unresolved_reason: str | None,
) -> tuple[bool, str]:
    """Identify an unanchored human EBV-LCL / B-LCL eligible for Tier-3 GM12878 (#1867).

    Never overrides a multi-line collision or a non-EBV registered cell line.
    """
    if unresolved_reason and unresolved_reason.startswith("ambiguous multi-line"):
        return False, ""

    cell_str = str(cell_name or "").strip()
    if cell_str:
        from .cell_name_parser import parse_cell_name
        from .curation import canonical_binomial_species, registry_verdict

        parsed_line = parse_cell_name(cell_str).cell_line_name.strip() or cell_str
        verdict = registry_verdict(parsed_line)
        if verdict is not None:
            sp = canonical_binomial_species(str(verdict.get("species") or ""))
            if bool(verdict.get("is_ebv_lcl")) and sp in {"", "Homo sapiens"}:
                return True, parsed_line
            return False, ""

    if unresolved_reason:
        return False, ""

    for cand in (cell_str, str(sample_label or "").strip(), str(lineage_tissue or "").strip()):
        if cand and _GENERIC_EBV_LCL_RE.search(cand.casefold()):
            return True, cand
    return False, ""


def _resolve_via_class_anchor(
    entry: dict,
    available_profiles: frozenset[tuple[str, str]] | None = None,
) -> tuple[dict, str] | None:
    """Resolve tier-3 via ``line_family``."""
    family = entry.get("line_family")
    anchor_name = _LINE_FAMILY_CLASS_ANCHOR.get(family or "")
    if not anchor_name:
        return None
    anchor = _anchor_by_name(anchor_name)
    if anchor is None or not _entry_is_available(anchor, available_profiles):
        return None
    return anchor, anchor_name


def _tier_source_ids(
    entry: dict,
    available_profiles: frozenset[tuple[str, str]] | None = None,
) -> tuple[str, ...]:
    if available_profiles is not None:
        return tuple(str(source_id) for source_id in (entry.get("source_ids") or []))
    available = _available_expression_sources()
    return tuple(
        str(source_id)
        for source_id in (entry.get("source_ids") or [])
        if (str(entry.get("expression_key") or ""), str(source_id)) in available
    )


_STUDY_CONTROL_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "untreated",
        "control",
        "ctrl",
        "vehicle",
        "dmso",
        "mock",
        "wt",
        "wildtype",
        "wild-type",
        "wild_type",
        "baseline",
        "unperturbed",
        "unmodified",
        "na",
        "n/a",
    }
)


def _study_cell_line_matches(
    rule_lines: Sequence[str], *, cell_line_name: str, sample_label: str
) -> bool:
    if not rule_lines:
        return True
    cl_low = cell_line_name.strip().casefold()
    cl_compact = _compact_line_token(cell_line_name)
    lbl_low = sample_label.strip().casefold()
    for target in rule_lines:
        t_low = str(target).strip().casefold()
        if not t_low:
            continue
        t_compact = _compact_line_token(t_low)
        if cl_low and (cl_low == t_low or (t_compact and cl_compact == t_compact)):
            return True
        if lbl_low:
            pos = lbl_low.find(t_low)
            if pos >= 0 and _is_alias_boundary_ok(t_low, lbl_low, pos):
                return True
    return False


def resolve_study_rnaseq_anchor(
    *,
    pmid: int | None,
    species: str = "",
    cell_line_name: str = "",
    sample_label: str = "",
    mhc_alleles: Collection[str] = (),
    perturbation: str = "",
    cytokines: str = "",
    available_profiles: Collection[tuple[str, str]] | None = None,
) -> SampleExpressionAnchor | None:
    """Resolve same-study paired RNA-seq (Tier 0 or same-study Tier 2) from ``study_rnaseq.yaml`` (#1778)."""
    if pmid is None or pd.isna(pmid):
        return None
    pmid_int = int(pmid)
    sp_canon = ""
    if species and str(species).strip():
        from .curation import canonical_binomial_species

        sp_canon = canonical_binomial_species(str(species))
    profiles_filter: frozenset[tuple[str, str]] | None = (
        frozenset(available_profiles) if available_profiles is not None else None
    )
    available_sources = _available_expression_sources() if profiles_filter is None else None

    alleles_cf = {str(a).strip().casefold() for a in mhc_alleles if str(a).strip()}
    pert_clean = str(perturbation or "").strip()
    cyto_clean = str(cytokines or "").strip()
    lbl_clean = str(sample_label or "").strip()
    pert_blob = f"{pert_clean} {cyto_clean} {lbl_clean}".casefold()
    is_perturbed = (bool(pert_clean) and pert_clean.casefold() not in _STUDY_CONTROL_TOKENS) or (
        bool(cyto_clean) and cyto_clean.casefold() not in _STUDY_CONTROL_TOKENS
    )

    for study in _load_study_rnaseq_yaml():
        if study.get("pmid") != pmid_int:
            continue
        study_sp = str(study.get("species") or "").strip()
        if sp_canon and study_sp and sp_canon != study_sp:
            continue
        source_id = str(study.get("source_id") or "").strip()
        for rule in study.get("match_rules") or []:
            prof_id = str(rule.get("expression_profile_id") or "").strip()
            if not prof_id:
                continue
            has_profile = (
                (prof_id, "study_rnaseq") in profiles_filter
                if profiles_filter is not None
                else bool(available_sources and (prof_id, source_id) in available_sources)
            )
            if not has_profile:
                continue
            if not _study_cell_line_matches(
                rule.get("cell_lines") or (),
                cell_line_name=cell_line_name,
                sample_label=lbl_clean,
            ):
                continue
            req_alleles = [str(a).strip().casefold() for a in (rule.get("mhc_alleles") or []) if a]
            if req_alleles and not any(a in alleles_cf for a in req_alleles):
                continue
            excl = [
                str(s).strip().casefold()
                for s in (rule.get("exclude_perturbation_substrings") or [])
                if s
            ]
            if excl and any(tok in pert_blob for tok in excl):
                continue
            req_pert = [
                str(s).strip().casefold() for s in (rule.get("perturbation_substrings") or []) if s
            ]
            if req_pert and not any(tok in pert_blob for tok in req_pert):
                continue
            req_all_pert = [
                str(s).strip().casefold()
                for s in (rule.get("all_perturbation_substrings") or [])
                if s
            ]
            if req_all_pert and not all(tok in pert_blob for tok in req_all_pert):
                continue
            if rule.get("require_unperturbed") and is_perturbed:
                continue
            tier = int(rule.get("expression_match_tier", 0))
            return SampleExpressionAnchor(
                expression_backend="study_rnaseq",
                expression_key=prof_id,
                expression_match_tier=tier,
                expression_parent_key=None if tier == 0 else prof_id,
                source_ids=(source_id,) if source_id else (),
                reason=f"same-study paired RNA-seq ({study.get('geo_accession') or source_id}) → '{prof_id}'",
                matched_alias=None,
            )
    return None


def resolve_sample_expression_anchor(
    sample_label: str,
    *,
    cell_name: str | None = None,
    pmid: int | None = None,
    study_label: str | None = None,
    engineered: bool | None = None,
    lineage_tissue: str | None = None,
    cancer_type: str | None = None,
    cancer_type_backend: Callable[[str], dict] | None = None,
    available_profiles: frozenset[tuple[str, str]] | set[tuple[str, str]] | None = None,
    species: str | None = None,
) -> SampleExpressionAnchor:
    """Resolve a sample to its best available expression anchor.

    Applies the 6-tier fallback hierarchy from issue pirl-unc/hitlist#140
    and returns a :class:`SampleExpressionAnchor` whose fields are written
    as provenance columns on downstream export rows.

    Parameters
    ----------
    sample_label
        Free-text sample label (from ``ms_samples[].sample_label``).  The
        primary key matched against the registry's ``aliases``.
    cell_name
        Optional additional matchable label (e.g. IEDB ``cell_name``).
        Merged with ``sample_label`` for alias lookup.
    pmid
        With ``sample_label``, identifies a curated ``ms_samples`` arm, from
        which ``engineered=None`` derives whether the material is engineered.
        Missing (``None``, NaN, ``pd.NA``) or uncurated means no lookup.
    study_label
        Currently unused for resolution, accepted for forward compatibility
        with study-level overrides.
    engineered
        Whether the sample's own material is engineered — a genetic
        intervention or introduced MHC, per
        :data:`hitlist.conditions.ENGINEERING_CONDITION_COLUMNS`.  ``None``
        (the default) derives it from curation when ``pmid`` and
        ``sample_label`` name a curated ``ms_samples`` arm.  A label that
        names no arm is treated as possibly engineered (tier 2, reason says
        the arm is unresolved) when the study has an engineered arm of the
        same reference line as this sample's anchor; anything else reads as
        not engineered.  ``True`` / ``False`` override.  An engineered
        sample never resolves at tier 1: a label can match the reference
        line's alias — ``HeLa-CIITA (Mock)`` hits ``hela``, ``K562
        transfectant DPB1*01:01`` hits ``k562`` — and registry derivative
        entries are catch-alls (``HAP1-KO`` covers eleven knockouts), so RNA
        registered under any entry is at best the reference material's.  Such
        a hit resolves at tier 2 against the same data with
        ``expression_parent_key`` naming that material (#576).
    lineage_tissue
        Fallback-5 tissue bucket when the sample doesn't hit the line
        registry at all and the caller has an explicit HPA tissue label.
    cancer_type
        Fallback-4 cancer-type surrogate label.  Passed into
        ``cancer_type_backend`` when provided.
    cancer_type_backend
        Optional callable ``cancer_type -> {expression_backend,
        expression_key, source_ids?}`` for tier-4 resolution (pirlygenes
        integration).  When ``None``, tier 4 is skipped.

    Returns
    -------
    SampleExpressionAnchor
        Never ``None``; tier-6 is the no-match sentinel.
    """
    if engineered is None:
        engineering, engineered_lines = _curated_engineering(pmid, sample_label)
    else:
        engineering = _ENGINEERED if engineered else _NOT_ENGINEERED
        engineered_lines = frozenset()

    match, unresolved_reason = _resolve_single_line_anchor(
        sample_label=sample_label,
        cell_name=cell_name,
    )

    profiles_filter: frozenset[tuple[str, str]] | None = (
        frozenset(available_profiles) if available_profiles is not None else None
    )

    # Species-aware guard (#1778): non-human samples must never match human cell-line
    # or GTEx/HPA profiles. Any non-human vertebrate species resolves against its
    # canonical ``<Binomial>:<organ>`` profiles under ``backend="reference_rnaseq"``
    # (with legacy ``("Mouse:<organ>", "mouse_rnaseq")`` compatibility for older fixtures).
    sp_raw = str(species or "").strip()
    if sp_raw:
        from .curation import canonical_binomial_species

        sp_canon = canonical_binomial_species(sp_raw)
        if sp_canon == "Canis lupus familiaris":
            sp_canon = "Canis lupus"
        if sp_canon != "Homo sapiens":
            raw_tissue = str(lineage_tissue or "").strip()
            sp_candidates = [raw_tissue]
            if cell_name and str(cell_name).strip():
                sp_candidates.append(str(cell_name).strip())
            available_sources = _available_expression_sources() if profiles_filter is None else None
            sp_source_ids = tuple(
                str(s.get("source_id"))
                for s in _load_sources_yaml()
                if s.get("backend") in {"reference_rnaseq", "mouse_rnaseq"}
                and canonical_binomial_species(str(s.get("species") or "")) == sp_canon
                and s.get("source_id")
            )
            for cand in sp_candidates:
                if not cand or cand.lower() in {
                    "other",
                    "unknown",
                    "unidentified",
                    "n/a",
                    "na",
                    "effusion_fluid",
                    "plasma",
                }:
                    continue
                sp_key = resolve_species_tissue_key(sp_canon, cand)
                if not sp_key:
                    continue
                # Ordered candidate (key, backend) pairs: canonical <Binomial>:<organ>
                # first; hematopoietic bone_marrow and secondary lymphoid lymph_node ->
                # spleen fallback (without routing skeletal/fibroblast bone_connective
                # to spleen); legacy Mouse:* fallback for older unit-test profile sets.
                cand_norm = cand.casefold().replace("_", " ").strip()
                hematopoietic_spleen_fallback = sp_key == f"{sp_canon}:lymph_node" or (
                    sp_key == f"{sp_canon}:bone" and cand_norm == "bone marrow"
                )
                try_pairs: list[tuple[str, str]] = [(sp_key, "reference_rnaseq")]
                if hematopoietic_spleen_fallback:
                    try_pairs.append((f"{sp_canon}:spleen", "reference_rnaseq"))
                if sp_canon == "Mus musculus":
                    bare = sp_key.split(":", 1)[1].replace("_", " ")
                    try_pairs.append((f"Mouse:{bare}", "mouse_rnaseq"))
                    if hematopoietic_spleen_fallback:
                        try_pairs.append(("Mouse:spleen", "mouse_rnaseq"))
                for try_key, try_backend in try_pairs:
                    m_hit = (
                        (try_key, try_backend) in profiles_filter
                        if profiles_filter is not None
                        else any(
                            available_sources is not None and (try_key, sid) in available_sources
                            for sid in sp_source_ids
                        )
                    )
                    if m_hit:
                        matched_sids = tuple(
                            sid
                            for sid in sp_source_ids
                            if available_sources is None or (try_key, sid) in available_sources
                        )
                        return SampleExpressionAnchor(
                            expression_backend=try_backend,
                            expression_key=try_key,
                            expression_match_tier=5,
                            expression_parent_key=None,
                            source_ids=matched_sids,
                            reason=f"{sp_canon} reference tissue surrogate via '{cand}' → '{try_key}'",
                            matched_alias=None,
                        )
            return SampleExpressionAnchor(
                expression_backend="none",
                expression_key="",
                expression_match_tier=6,
                expression_parent_key=None,
                source_ids=(),
                reason=f"no expression anchor available for species '{sp_canon}'",
                matched_alias=None,
            )

    if match is not None:
        entry, matched_alias = match

        # Tier 1 — registry hit with exact-line data, unless the material is
        # engineered or may be: then the same data is the reference
        # material's, reported at tier 2 with that material as parent (#576).
        if _entry_is_available(entry, profiles_filter):
            name = str(entry.get("name") or entry["expression_key"])
            unresolved = engineering == _UNRESOLVED and _reference_line(entry) in engineered_lines
            demoted = engineering == _ENGINEERED or unresolved
            if engineering == _ENGINEERED:
                reason = (
                    f"engineered material matched '{name}' on alias "
                    f"'{matched_alias}'; its reference RNA stands in"
                )
            elif unresolved:
                reason = (
                    f"arm unresolved in a study that includes engineered arms of "
                    f"'{_reference_line(entry)}'; '{name}' reference RNA stands in "
                    f"(alias '{matched_alias}')"
                )
            else:
                reason = f"exact line match on alias '{matched_alias}'"
            return SampleExpressionAnchor(
                expression_backend=str(entry["expression_backend"]),
                expression_key=str(entry["expression_key"]),
                expression_match_tier=2 if demoted else 1,
                expression_parent_key=name if demoted else None,
                source_ids=_tier_source_ids(entry, profiles_filter),
                reason=reason,
                matched_alias=matched_alias,
            )

        # Tier 2 — parent-line has data.
        parent_hit = _resolve_via_parent(entry, profiles_filter)
        if parent_hit is not None:
            parent_entry, parent_name = parent_hit
            return SampleExpressionAnchor(
                expression_backend=str(parent_entry["expression_backend"]),
                expression_key=str(parent_entry["expression_key"]),
                expression_match_tier=2,
                expression_parent_key=parent_name,
                source_ids=_tier_source_ids(parent_entry, profiles_filter),
                reason=(f"parent-line fallback: '{entry.get('name')}' → '{parent_name}'"),
                matched_alias=matched_alias,
            )

        # Tier 3 — line-family class anchor (EBV-LCL, mono-allelic host).
        class_hit = _resolve_via_class_anchor(entry, profiles_filter)
        if class_hit is not None:
            anchor_entry, anchor_name = class_hit
            return SampleExpressionAnchor(
                expression_backend=str(anchor_entry["expression_backend"]),
                expression_key=str(anchor_entry["expression_key"]),
                expression_match_tier=3,
                expression_parent_key=anchor_name,
                source_ids=_tier_source_ids(anchor_entry, profiles_filter),
                reason=(
                    f"line-family class anchor: '{entry.get('name')}' "
                    f"(family '{entry.get('line_family')}') → '{anchor_name}'"
                ),
                matched_alias=matched_alias,
            )

        # Inherit the registry entry's cancer_type / lineage_tissue when the
        # caller didn't supply explicit values — the registry is the
        # authoritative biology source.
        cancer_type = cancer_type or entry.get("cancer_type") or None
        lineage_tissue = lineage_tissue or entry.get("lineage_tissue") or None
    else:
        # Tier 3 — unnamed B-LCL / registered human EBV-LCL without exact-line RNA
        # resolves via the EBV-LCL class anchor (GM12878) when available (#1867).
        is_ebv, ebv_label = _is_generic_ebv_lcl(
            sample_label=sample_label,
            cell_name=cell_name,
            lineage_tissue=lineage_tissue,
            unresolved_reason=unresolved_reason,
        )
        if is_ebv:
            class_hit = _resolve_via_class_anchor({"line_family": "ebv_lcl"}, profiles_filter)
            if class_hit is not None:
                anchor_entry, anchor_name = class_hit
                return SampleExpressionAnchor(
                    expression_backend=str(anchor_entry["expression_backend"]),
                    expression_key=str(anchor_entry["expression_key"]),
                    expression_match_tier=3,
                    expression_parent_key=anchor_name,
                    source_ids=_tier_source_ids(anchor_entry, profiles_filter),
                    reason=(
                        f"line-family class anchor: '{ebv_label}' "
                        f"(family 'ebv_lcl') → '{anchor_name}'"
                    ),
                    matched_alias=None,
                )

    # Tier 4 — cancer-type surrogate (pirlygenes) via caller-supplied backend.
    if cancer_type and cancer_type_backend is not None:
        try:
            result = cancer_type_backend(cancer_type) or {}
        except Exception as exc:
            warnings.warn(
                f"cancer_type_backend raised {exc!r}; skipping tier 4",
                RuntimeWarning,
                stacklevel=2,
            )
            result = {}
        backend = result.get("expression_backend")
        key = result.get("expression_key")
        if backend and key:
            return SampleExpressionAnchor(
                expression_backend=str(backend),
                expression_key=str(key),
                expression_match_tier=4,
                expression_parent_key=None,
                source_ids=tuple(result.get("source_ids") or ()),
                reason=f"cancer-type surrogate for '{cancer_type}'",
                matched_alias=match[1] if match else None,
            )

    # Tier 5 — broad tissue / lineage surrogate (GTEx v8 -> HPA v24).
    # Requires an indexed profile in the active line_expression index before
    # emitting a join key (#1586); unresolved or unindexed tissue labels fall
    # through to Tier 6 with an empty key while keeping the original tissue and
    # any lookup hint in ``reason`` as evidence. Uninformative tissue sentinels
    # ("other", "unknown", etc.) cannot supply a tissue surrogate (#1232).
    raw_tissue = str(lineage_tissue).strip() if lineage_tissue else ""
    if raw_tissue and raw_tissue.lower() not in {
        "other",
        "unknown",
        "unidentified",
        "n/a",
        "na",
    }:
        available_sources = _available_expression_sources() if profiles_filter is None else None
        gtex_key = resolve_gtex_tissue_key(raw_tissue)
        gtex_hit = (
            bool(gtex_key and (gtex_key, "gtex_rnaseq") in profiles_filter)
            if profiles_filter is not None
            else bool(
                gtex_key
                and available_sources is not None
                and (gtex_key, GTEX_V8_SOURCE_ID) in available_sources
            )
        )
        if gtex_hit and gtex_key:
            return SampleExpressionAnchor(
                expression_backend="gtex_rnaseq",
                expression_key=gtex_key,
                expression_match_tier=5,
                expression_parent_key=None,
                source_ids=(GTEX_V8_SOURCE_ID,),
                reason=f"GTEx v8 tissue surrogate via '{raw_tissue}' → '{gtex_key}'",
                matched_alias=match[1] if match else None,
            )
        hpa_key = resolve_hpa_tissue_key(raw_tissue)
        hpa_hit = (
            bool(hpa_key and (hpa_key, "hpa_tissue") in profiles_filter)
            if profiles_filter is not None
            else bool(
                hpa_key
                and available_sources is not None
                and (hpa_key, HPA_V24_TISSUE_SOURCE_ID) in available_sources
            )
        )
        if hpa_hit and hpa_key:
            return SampleExpressionAnchor(
                expression_backend="hpa_tissue",
                expression_key=hpa_key,
                expression_match_tier=5,
                expression_parent_key=None,
                source_ids=(HPA_V24_TISSUE_SOURCE_ID,),
                reason=f"HPA v24 tissue surrogate via '{raw_tissue}' → '{hpa_key}'",
                matched_alias=match[1] if match else None,
            )
        hints = [h for h in (gtex_key, hpa_key) if h]
        hint_note = f"; lookup hint {', '.join(hints)}" if hints else ""
        tissue_reason = (
            f"unindexed tissue '{raw_tissue}' (no profile in line_expression index{hint_note})"
        )
        unresolved_reason = (
            f"{unresolved_reason}; {tissue_reason}" if unresolved_reason else tissue_reason
        )

    # Tier 6 — no anchor.
    return SampleExpressionAnchor(
        expression_backend="none",
        expression_key="",
        expression_match_tier=6,
        expression_parent_key=None,
        source_ids=(),
        reason=unresolved_reason or "no expression anchor available",
        matched_alias=match[1] if match else None,
    )


# ── Packaged CSV loaders + parquet with fallback ────────────────────────────


def _iter_packaged_csvs() -> Iterable[tuple[str, Path]]:
    """Yield (source_id, path) for every packaged CSV referenced by sources.yaml."""
    for source in _load_sources_yaml():
        if source.get("build_status") != "packaged":
            continue
        fname = source.get("file")
        if not fname:
            continue
        path = files(_DATA_MODULE) / fname
        yield str(source.get("source_id", "")), Path(str(path))


@lru_cache(maxsize=8)
def _load_packaged_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    df = pd.read_csv(
        path,
        compression="gzip" if path.name.endswith(".gz") else None,
    )
    # Harmonize dtypes — gene_name / transcript_id may be empty strings in
    # the CSV; pandas reads them as NaN which is fine downstream.
    return df


def _resolve_packaged_csv(path: Path) -> Path | None:
    """Return local packaged CSV, or fetch externalized copy via datacache (#1788)."""
    if path.is_file():
        return path
    from .downloads import EXTERNAL_DATA_ASSETS, packaged_or_fetched

    if path.name in EXTERNAL_DATA_ASSETS:
        return packaged_or_fetched(path, path.name)
    return None


def _load_packaged_union() -> pd.DataFrame:
    """Concatenate every packaged CSV into one long-form frame."""
    frames: list[pd.DataFrame] = []
    for source_id, path in _iter_packaged_csvs():
        resolved = _resolve_packaged_csv(path)
        if resolved is None or not resolved.exists():
            continue
        df = _load_packaged_csv(str(resolved)).copy()
        # Guarantee the source_id column even if a CSV omits it.
        if "source_id" not in df.columns or df["source_id"].isna().all():
            df["source_id"] = source_id
        frames.append(df)
    # All-NaN columns (e.g. a gene-only CSV's transcript_id) must not pick the
    # result dtype: pandas 2.x warns and will change behaviour (#583 review).
    return concat_non_empty(
        frames,
        (
            "line_key",
            "source_id",
            "granularity",
            "gene_id",
            "gene_name",
            "transcript_id",
            "tpm",
            "log2_tpm",
        ),
        sort=False,
    )


# ── Canonical rows ──────────────────────────────────────────────────────────


def _source_stamp(source: dict) -> dict:
    """Per-source metadata stamped onto every row of that source."""
    from .curation import canonical_binomial_species, canonical_species_taxon_id

    pmid_raw = source.get("pmid")
    species = canonical_binomial_species(source.get("species") or "")
    taxon_id = canonical_species_taxon_id(species)
    return {
        "backend": source.get("backend") or "",
        "source_id": source.get("source_id") or "",
        "pmid": int(pmid_raw) if pmid_raw is not None else pd.NA,
        "reference": source.get("reference") or "",
        "study_label": source.get("study_label") or "",
        "normalization": source.get("normalization") or "",
        "quantifier": source.get("quantifier") or "",
        "species": species,
        "species_taxon_id": int(taxon_id) if taxon_id is not None else pd.NA,
        "license": source.get("license") or "",
    }


def _parent_line_lookup() -> dict[str, str]:
    """Map each ``expression_key`` to the registry's canonical line name."""
    out = {
        str(entry.get("expression_key")): str(entry.get("name", ""))
        for entry in _load_cell_line_catalog_yaml()
        if entry.get("expression_key")
    }
    out.update(
        {
            str(entry.get("expression_key")): str(entry.get("name", ""))
            for entry in _load_anchors_yaml()
            if entry.get("expression_key")
        }
    )
    return out


@lru_cache(maxsize=1)
def _gene_name_map() -> dict[str, str]:
    """The packaged ENSG (version-stripped) -> HGNC symbol map."""
    m = pd.read_csv(Path(str(files(_DATA_MODULE) / _GENE_NAME_MAP_FILE)), dtype=str).fillna("")
    return {gid.split(".")[0]: nm for gid, nm in zip(m["gene_id"], m["gene_name"]) if gid and nm}


def _fill_gene_names_from_packaged_map(df: pd.DataFrame) -> pd.DataFrame:
    """Fill blank ``gene_name`` from :data:`_GENE_NAME_MAP_FILE`, in place.

    IDs absent from the map stay blank; the builder's optional pyensembl pass
    retries those.
    """
    gn = df["gene_name"].astype("string").fillna("")
    gid = df["gene_id"].astype("string").fillna("")
    need = (gn.str.strip() == "") & gid.str.match(r"^ENSG[0-9]", na=False)
    if need.any():
        id2name = _gene_name_map()
        df.loc[need, "gene_name"] = (
            gid[need]
            .map(lambda g: id2name.get(g.split(".")[0], "") if isinstance(g, str) else "")
            .to_numpy()
        )
    return df


def enrich_line_expression_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Canonical index rows from value rows: the one definition of a row.

    Stamps each row's source metadata from ``sources.yaml`` (by ``source_id``),
    ``parent_line_key`` from the anchor registry and blank ``gene_name`` from
    the packaged ENSG -> HGNC map, then normalizes dtypes and orders
    :data:`LINE_EXPRESSION_COLUMNS`.  The builder applies it to everything it
    writes, and every read that cannot use a built index applies it to the
    packaged sources — so a reader without an index sees the rows a build
    would write, less only the builder's optional pyensembl backfill, which a
    read path must not need (#577).
    """
    out = rows.copy()
    for column in LINE_EXPRESSION_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA if column in {"pmid", "species_taxon_id", "tpm", "log2_tpm"} else ""
    stamps = {str(s.get("source_id") or ""): _source_stamp(s) for s in _load_sources_yaml()}
    source_ids = out["source_id"].astype(str)
    for column, default in _source_stamp({}).items():
        if column == "source_id":
            continue
        values = {sid: stamp[column] for sid, stamp in stamps.items()}
        out[column] = source_ids.map(values).where(source_ids.isin(values), default)
    out["parent_line_key"] = out["line_key"].astype(str).map(_parent_line_lookup()).fillna("")
    out = _fill_gene_names_from_packaged_map(out)
    out["pmid"] = pd.to_numeric(out["pmid"], errors="coerce").astype("Int64")
    out["species_taxon_id"] = pd.to_numeric(out["species_taxon_id"], errors="coerce").astype(
        "Int64"
    )
    out["tpm"] = pd.to_numeric(out["tpm"], errors="coerce").astype("float64")
    out["log2_tpm"] = pd.to_numeric(out["log2_tpm"], errors="coerce").astype("float64")
    out["profile_id"] = out["profile_id"].fillna("")
    return out[list(LINE_EXPRESSION_COLUMNS)].reset_index(drop=True)


@lru_cache(maxsize=2)
def _packaged_rows(fingerprint: str) -> pd.DataFrame:
    """Every packaged source as canonical rows, cached per packaged-input content.

    Keyed on :func:`packaged_line_expression_fingerprint` so an edited packaged
    input is re-read, not served from a stale cache.  Callers must not mutate
    the returned frame.
    """
    return enrich_line_expression_rows(_load_packaged_union())


# ── Index stamp and staleness (#577) ────────────────────────────────────────


def _packaged_input_paths() -> dict[str, Path]:
    """Every packaged file a built index is derived from, keyed by file name.

    The anchor registry, ``sources.yaml`` and every CSV in the packaged
    line-expression directory — the source CSVs *and* the ENSG -> HGNC map:
    every packaged *build input*, not only the sources that contribute rows,
    because each of them changes the bytes a build writes (#582).  Listed from
    disk rather than from the cached ``sources.yaml`` loader, so an in-process
    edit that adds a CSV is seen.  Optional DepMap matrices are deliberately
    absent: they are user-local, so an index that carries them is richer than
    the packaged sources, not inconsistent with them.
    """
    data = Path(str(files(_DATA_MODULE)))
    paths = {
        _ANCHORS_FILE: Path(str(files(_ANCHORS_RESOURCE) / _ANCHORS_FILE)),
        "sources.yaml": data / "sources.yaml",
        "study_rnaseq.yaml": data / "study_rnaseq.yaml",
    }
    cat_path = data / _CELL_LINE_CATALOG_FILE
    if cat_path.is_file():
        paths[_CELL_LINE_CATALOG_FILE] = cat_path
    for csv in sorted(data.glob("*.csv*")):
        paths[csv.name] = csv
    return paths


def _fingerprint_of(paths: dict[str, Path]) -> str:
    """Name-aware digest of files' contents, streamed rather than held in memory."""
    digest = hashlib.sha256()
    for name, path in sorted(paths.items()):
        content = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                content.update(chunk)
        digest.update(f"{name}\0".encode())
        digest.update(content.digest())
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _fingerprint_at(stats: tuple[tuple[str, str, str, int, int, int], ...]) -> str:
    digest = hashlib.sha256()
    for name, kind, value, *_stat in sorted(stats):
        digest.update(f"{name}\0".encode())
        if kind == "sha256":
            digest.update(bytes.fromhex(value))
        else:
            content = hashlib.sha256()
            with open(value, "rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    content.update(chunk)
            digest.update(content.digest())
    return digest.hexdigest()


def packaged_line_expression_fingerprint() -> str:
    """Content fingerprint of this release's packaged line-expression build inputs.

    A hash, not a version or an mtime: an index is built on one machine and
    read on another (a downloaded CI corpus, a shared cache), so only the
    bytes the build consumed can say whether it is the index this release
    would produce.  The hash is cached per file identity (inode, mtime, size),
    so contents are re-read only when one of them changes — an in-process edit
    to a packaged input still invalidates everything keyed on this value,
    including the observations cache (#577).

    When a packaged source CSV is externalized from the PyPI wheel (#1788) and
    absent locally, a cached datacache copy is hashed if present; otherwise its
    pinned SHA-256 digest from ``data_assets.yaml`` is folded in directly so
    offline wheel installs compute the exact same fingerprint without network
    access.
    """
    from .downloads import data_assets, packaged_or_cached

    paths = dict(_packaged_input_paths())
    pinned_digests: dict[str, str] = {}
    data = Path(str(files(_DATA_MODULE)))
    assets = data_assets()
    for source in _load_sources_yaml():
        if source.get("build_status") != "packaged":
            continue
        fname = str(source.get("file") or "")
        if not fname or fname in paths:
            continue
        cached = packaged_or_cached(data / fname, fname)
        if cached is not None:
            paths[fname] = cached
        elif fname in assets:
            pinned_digests[fname] = str(assets[fname]["sha256"])

    entries: list[tuple[str, str, str, int, int, int]] = []
    for name in sorted(set(paths) | set(pinned_digests)):
        if name in paths:
            path = paths[name]
            stat = path.stat()
            entries.append((name, "path", str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size))
        else:
            entries.append((name, "sha256", pinned_digests[name], 0, 0, 0))
    return _fingerprint_at(tuple(entries))


def line_expression_index_stamp() -> dict:
    """What an index built by this release is stamped with.

    ``packaged_inputs`` is :func:`packaged_line_expression_fingerprint` and
    ``build_version`` is :data:`LINE_EXPRESSION_BUILD_VERSION`.  The builder's
    observations cache records the same mapping, so the rebuild a stale-index
    warning asks for is one ``hitlist build observations`` agrees is needed.
    """
    return {
        "packaged_inputs": packaged_line_expression_fingerprint(),
        "build_version": LINE_EXPRESSION_BUILD_VERSION,
    }


def _line_expression_arrow_schema(metadata: dict[bytes, bytes] | None = None):
    """Canonical PyArrow schema for ``line_expression.parquet`` (#1805)."""
    import pyarrow as pa

    int_cols = {"pmid", "species_taxon_id"}
    float_cols = {"tpm", "log2_tpm"}
    fields = [
        pa.field(
            col,
            pa.int64() if col in int_cols else (pa.float64() if col in float_cols else pa.string()),
            nullable=True,
        )
        for col in LINE_EXPRESSION_COLUMNS
    ]
    return pa.schema(fields, metadata=metadata)


def _df_to_line_expression_arrow_table(frame: pd.DataFrame, schema):
    """Convert an enriched line-expression chunk DataFrame into a schema-aligned Arrow Table."""
    import pyarrow as pa

    int_cols = {"pmid", "species_taxon_id"}
    float_cols = {"tpm", "log2_tpm"}
    arrays = []
    for field in schema:
        col = field.name
        if col in int_cols:
            vals = pd.to_numeric(frame[col], errors="coerce").astype("Int64")
            arrays.append(pa.array(vals, type=pa.int64(), from_pandas=True))
        elif col in float_cols:
            vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype="float64", copy=False)
            arrays.append(pa.array(vals, type=pa.float64(), from_pandas=True))
        else:
            vals = frame[col].astype("string").fillna("")
            arrays.append(pa.array(vals, type=pa.string(), from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=schema)


def summarize_line_expression_index(path: Path) -> tuple[int, int, pd.DataFrame]:
    """Stream row count, distinct line count, and unique ``(line_key, backend)`` pairs (#1805).

    Reads only ``line_key`` and ``backend`` in row-group batches so callers like
    ``build_observations()`` and ``build_bundle_tables()`` never load tens of
    millions of transcript TPM rows into memory just to compute sample availability.
    """
    import pyarrow.parquet as pq

    p = Path(path)
    if not p.is_file():
        return 0, 0, pd.DataFrame(columns=["line_key", "backend"])
    pf = pq.ParquetFile(p)
    n_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
    avail = set(pf.schema_arrow.names)
    read_cols = [c for c in ("line_key", "backend") if c in avail]
    if not read_cols or n_rows == 0:
        return n_rows, 0, pd.DataFrame(columns=["line_key", "backend"])
    pairs: set[tuple[str, str]] = set()
    lines: set[str] = set()
    has_backend = "backend" in read_cols
    for batch in pf.iter_batches(batch_size=262_144, columns=read_cols):
        df_b = batch.to_pandas()
        if df_b.empty:
            continue
        if has_backend:
            dedup = df_b[["line_key", "backend"]].drop_duplicates()
            for lk_raw, be_raw in zip(
                dedup["line_key"].astype("string").fillna("").str.strip().tolist(),
                dedup["backend"].astype("string").fillna("").str.strip().tolist(),
            ):
                if lk_raw:
                    lines.add(lk_raw)
                if lk_raw or be_raw:
                    pairs.add((lk_raw, be_raw))
        else:
            for lk_raw in (
                df_b["line_key"].astype("string").fillna("").str.strip().unique().tolist()
            ):
                if lk_raw:
                    lines.add(lk_raw)
                    pairs.add((lk_raw, ""))
    summary_df = pd.DataFrame(sorted(pairs), columns=["line_key", "backend"])
    return n_rows, len(lines), summary_df


def write_line_expression_index_streaming(
    chunks: Iterable[pd.DataFrame],
    *,
    path: Path | None = None,
    omitted: bool = False,
    already_enriched: bool = False,
    sources_updates: dict[str, Any] | None = None,
) -> tuple[Path, int, int, pd.DataFrame]:
    """Stream canonical chunks into ``line_expression.parquet`` with bounded RAM (#1805).

    Writes each chunk directly to a single ZSTD ``ParquetWriter`` without
    concatenating the full multi-million-row table in memory. When ``omitted=True``,
    writes a valid 0-row schema-aligned Parquet stamped with ``{"omitted": True}``
    so MS-only bundles remain hash-verifiable while ``line_expression_index_is_current()``
    honestly reports ``False``.
    """
    import pyarrow.parquet as pq

    from .dataset import STORE_NAME, update_dataset
    from .downloads import data_dir

    stamp_doc = line_expression_index_stamp()
    if omitted:
        stamp_doc["omitted"] = True
    stamp = json.dumps(stamp_doc, sort_keys=True).encode()
    schema = _line_expression_arrow_schema(metadata={INDEX_STAMP_METADATA_KEY: stamp})

    def _stream_to(target: Path) -> tuple[Path, int, int, pd.DataFrame]:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".line_expr_", suffix=".parquet", dir=target.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        n_rows = 0
        pairs: set[tuple[str, str]] = set()
        lines: set[str] = set()
        try:
            with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
                wrote_any = False
                for raw_chunk in chunks:
                    if raw_chunk is None or raw_chunk.empty:
                        continue
                    chunk = (
                        raw_chunk if already_enriched else enrich_line_expression_rows(raw_chunk)
                    )
                    if chunk.empty:
                        continue
                    dedup = chunk[["line_key", "backend"]].drop_duplicates()
                    for lk_raw, be_raw in zip(
                        dedup["line_key"].astype("string").fillna("").str.strip().tolist(),
                        dedup["backend"].astype("string").fillna("").str.strip().tolist(),
                    ):
                        if lk_raw:
                            lines.add(lk_raw)
                        if lk_raw or be_raw:
                            pairs.add((lk_raw, be_raw))
                    tbl = _df_to_line_expression_arrow_table(chunk, schema)
                    writer.write_table(tbl)
                    n_rows += tbl.num_rows
                    wrote_any = True
                if not wrote_any:
                    empty = enrich_line_expression_rows(
                        pd.DataFrame(columns=list(LINE_EXPRESSION_COLUMNS))
                    )
                    writer.write_table(_df_to_line_expression_arrow_table(empty, schema))
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        summary_df = pd.DataFrame(sorted(pairs), columns=["line_key", "backend"])
        return target, n_rows, len(lines), summary_df

    if path is not None:
        out = Path(path)
        managed = data_dir().absolute() / STORE_NAME / "bundles"
        if managed not in out.absolute().parents:
            return _stream_to(out)
        if out.absolute() != line_expression_path().absolute():
            raise ValueError(
                "Published dataset generations are immutable; rebuild the current index"
            )

    stats_box: list[tuple[int, int, pd.DataFrame]] = []

    def write() -> Path:
        written_path, n_rows, n_lines, summary_df = _stream_to(line_expression_path())
        stats_box.append((n_rows, n_lines, summary_df))
        return written_path

    meta_updates: dict[str, Any] = {"include_line_expression": not omitted}

    def _write_with_meta() -> Path:
        p = write()
        n_rows, n_lines, _ = stats_box[-1]
        meta_updates["n_line_expression_rows"] = n_rows
        meta_updates["n_line_expression_lines"] = n_lines
        return p

    published_path = update_dataset(
        ("line_expression.parquet",),
        _write_with_meta,
        metadata_updates=meta_updates,
        sources_updates=sources_updates,
    )
    n_rows, n_lines, summary_df = stats_box[-1]
    return published_path, n_rows, n_lines, summary_df


def write_line_expression_index(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Write ``df`` as a line-expression index stamped for this release.

    The one writer of ``line_expression.parquet``.  It shapes ``df`` with
    :func:`enrich_line_expression_rows` before writing, so anything carrying
    this release's stamp is a real index in the canonical row shape — the
    builder's output and a test fixture alike.  Atomic: concurrent readers
    never see a half-written index.
    """
    from .dataset import STORE_NAME, update_dataset
    from .downloads import data_dir

    frame = enrich_line_expression_rows(df)
    stamp = json.dumps(line_expression_index_stamp(), sort_keys=True).encode()

    def write():
        return atomic_write_parquet(
            frame, line_expression_path(), metadata={INDEX_STAMP_METADATA_KEY: stamp}
        )

    if path is not None:
        out = Path(path)
        managed = data_dir().absolute() / STORE_NAME / "bundles"
        if managed not in out.absolute().parents:
            # Explicit independent outputs do not depend on the current cache,
            # which may be absent or damaged. Only managed generations are immutable.
            return atomic_write_parquet(frame, out, metadata={INDEX_STAMP_METADATA_KEY: stamp})
        if out.absolute() != line_expression_path().absolute():
            raise ValueError(
                "Published dataset generations are immutable; rebuild the current index"
            )
    return update_dataset(
        ("line_expression.parquet",),
        write,
        metadata_updates={
            "n_line_expression_rows": len(frame),
            "n_line_expression_lines": int(frame.line_key.nunique()) if len(frame) else 0,
        },
    )


def _artifact_signature(path: Path) -> tuple[int, int, int] | None:
    """Identity of the file on disk, so a rebuild invalidates cached reads."""
    if not path.exists():
        return None
    stat = path.stat()
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _index_status(
    path: str, signature: tuple[int, int, int] | None, fingerprint: str
) -> tuple[str, str]:
    """Classify a built index: ``(state, detail)``.  Pure — never warns.

    ``absent``; ``unreadable`` (including a stamp that is not a JSON object);
    ``current``; ``inputs_changed`` (this build version, other packaged
    inputs); ``legacy`` (no stamp: every index written before #577);
    ``other_version`` (stamped by another build version).  Cached per
    artifact identity and packaged-input fingerprint.
    """
    if signature is None:
        return ("absent", "")
    import pyarrow.parquet as pq

    try:
        raw = (pq.read_schema(path).metadata or {}).get(INDEX_STAMP_METADATA_KEY)
        stamp = json.loads(raw) if raw else None
    except (ArrowInvalid, OSError, ValueError) as exc:
        return ("unreadable", str(exc))
    if stamp is None:
        return ("legacy", "")
    if not isinstance(stamp, dict):
        return ("unreadable", f"its build stamp is not a JSON object: {raw!r}")
    if stamp.get("omitted"):
        return ("omitted", "built with --no-line-expression")
    if stamp.get("build_version") != LINE_EXPRESSION_BUILD_VERSION:
        return (
            "other_version",
            f"index format {stamp.get('build_version')}; this release writes "
            f"{LINE_EXPRESSION_BUILD_VERSION}",
        )
    if stamp.get("packaged_inputs") != fingerprint:
        return ("inputs_changed", "")
    return ("current", "")


def _status_of(path: Path) -> tuple[tuple[int, int, int] | None, str, str, str]:
    signature = _artifact_signature(path)
    fingerprint = packaged_line_expression_fingerprint()
    state, detail = _index_status(str(path), signature, fingerprint)
    return signature, fingerprint, state, detail


def line_expression_index_is_current(path: Path | None = None) -> bool:
    """Whether a built index carries this release's stamp.

    ``False`` when it is missing, unreadable, unstamped, or stamped with other
    packaged inputs or another :data:`LINE_EXPRESSION_BUILD_VERSION`.  A pure
    check: it never warns, so asking does not consume the one warning a read
    of a stale index emits.
    """
    p = Path(path) if path is not None else line_expression_path()
    return _status_of(p)[2] == "current"


def _registered_pairs() -> frozenset[tuple[str, str]]:
    """Every (line_key, source_id) pair listed by the anchor, catalog, or tissue registries."""
    pairs = {
        (str(entry["expression_key"]), str(source_id))
        for entry in _load_anchors_yaml()
        if entry.get("expression_key")
        for source_id in entry.get("source_ids") or []
    }
    for entry in _load_cell_line_catalog_yaml():
        ek = str(entry.get("expression_key") or "").strip()
        if not ek:
            continue
        for source_id in entry.get("source_ids") or []:
            pairs.add((ek, str(source_id)))
    for src in _load_sources_yaml():
        if src.get("backend") in {
            "gtex_rnaseq",
            "hpa_tissue",
            "reference_rnaseq",
            "study_rnaseq",
        } and src.get("source_id"):
            sid = str(src["source_id"])
            for cov in src.get("cell_lines_covered") or []:
                pairs.add((str(cov), sid))
    return frozenset(pairs)


def _packaged_source_ids() -> frozenset[str]:
    return frozenset(
        str(s.get("source_id") or "")
        for s in _load_sources_yaml()
        if s.get("build_status") == "packaged"
    )


def _warn_read_failure(path: str, exc: Exception) -> None:
    warnings.warn(
        f"Failed to read built line expression parquet at {path}; "
        f"falling back to packaged sources. {exc}",
        RuntimeWarning,
        stacklevel=4,
    )


def _index_pairs(path: str, *, check_profiles: bool = False) -> frozenset | None:
    """Read distinct provenance in bounded batches, without loading expression values."""
    pairs = set()
    try:
        with pq.ParquetFile(path) as parquet:
            columns = ["line_key", "source_id"]
            if check_profiles:
                columns.extend(["granularity", "profile_id"])
            for batch in parquet.iter_batches(columns=columns, batch_size=131_072):
                table = pa.Table.from_batches([batch])
                # The same profile can occur once for each of hundreds of thousands
                # of genes or transcripts. Reduce before converting to pandas.
                distinct = table.group_by(table.column_names).aggregate([]).to_pandas()
                if check_profiles:
                    distinct["profiled"] = _built_with_default_profiles(distinct)
                    distinct = distinct[["line_key", "source_id", "profiled"]]
                pairs.update(distinct.itertuples(index=False, name=None))
    except (ArrowInvalid, OSError, ValueError, KeyError) as exc:
        _warn_read_failure(path, exc)
        return None
    return frozenset(pairs)


def _built_with_default_profiles(rows: pd.DataFrame) -> pd.Series:
    """Rows whose provenance shows the default-profile DepMap build (#357).

    Since #357 the builder takes DepMap's *default* RNA profile per model and
    records it: every transcript row carries its ``PR-...`` ``profile_id``,
    and gene rows (one per model in DepMap's matrix, so there is no profile to
    choose) carry an empty one.  An index without the column predates that
    selection and may pool a model's old profiles, so none of its downloaded
    rows can be trusted; a transcript row without a profile cannot either.
    """
    if "profile_id" not in rows.columns:
        return pd.Series(False, index=rows.index)
    profiled = rows["profile_id"].fillna("").astype(str).str.startswith("PR-")
    return rows["granularity"].astype(str).ne("transcript") | profiled


@dataclass(frozen=True)
class _CarryPlan:
    """What a non-current index contributes to reads, decided once per index."""

    kept: frozenset[tuple[str, str]]
    unregistered: frozenset[tuple[str, str]]
    unprofiled: frozenset[tuple[str, str]]


def _pairs(rows: pd.DataFrame) -> frozenset[tuple[str, str]]:
    return frozenset(
        rows[["line_key", "source_id"]]
        .astype(str)
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )


@lru_cache(maxsize=2)
def _carry_plan(path: str, signature: tuple[int, int, int], fingerprint: str) -> _CarryPlan:
    """Cache only the pair sets needed by warnings and anchor resolution."""
    packaged = _packaged_source_ids()
    registered = _registered_pairs()
    kept, unregistered, unprofiled = set(), set(), set()
    for line, source, profiled in _index_pairs(path, check_profiles=True) or ():
        if source in packaged:
            continue
        pair = (line, source)
        if pair not in registered:
            unregistered.add(pair)
        elif profiled:
            kept.add(pair)
        else:
            unprofiled.add(pair)
    return _CarryPlan(frozenset(kept), frozenset(unregistered), frozenset(unprofiled))


def _describe_pairs(pairs: frozenset[tuple[str, str]]) -> str:
    lines = sorted({line for line, _ in pairs})
    sources = sorted({source for _, source in pairs})
    shown = ", ".join(lines[:6]) + (f" and {len(lines) - 6} more" if len(lines) > 6 else "")
    return f"{shown} ({', '.join(sources)})"


#: The cheapest real rebuild when no downloaded rows are at stake: local,
#: needs no IEDB export, and reads only packaged data plus registered files.
_LOCAL_REBUILD = (
    "`python -c 'from hitlist.builder import build_line_expression; build_line_expression()'`"
)


def _rebuild_hint(had_downloads: bool) -> str:
    """The cheapest command that restores a current index, and what it costs."""
    if not had_downloads:
        return f"Rebuild it locally with {_LOCAL_REBUILD}."
    from .downloads import unregistered_depmap_files

    missing = unregistered_depmap_files()
    if not missing:
        return (
            "`hitlist data fetch depmap` rebuilds it locally from the registered "
            "DepMap files, downloading nothing."
        )
    return (
        f"{_LOCAL_REBUILD} rebuilds it locally from the DepMap files still "
        f"registered; `hitlist data fetch depmap` would first download only the "
        f"missing {', '.join(missing)}."
    )


@lru_cache(maxsize=8)
def _warn_about_index(path: str, signature, fingerprint: str) -> None:
    """The one warning a read of a non-current index emits, per artifact identity.

    Says what the reader actually loses, and mentions DepMap only to someone
    whose index held downloaded rows.
    """
    state, detail = _index_status(path, signature, fingerprint)
    if state == "unreadable":
        message = (
            f"Failed to read built line expression parquet at {path}; "
            f"falling back to packaged sources. {detail}"
        )
        warnings.warn(message, RuntimeWarning, stacklevel=4)
        return
    if state == "omitted":
        message = (
            f"Line expression index at {path} was omitted during an MS-only bundle build "
            f"(--no-line-expression); reads use this release's packaged sources. "
            f"Run `hitlist build line-expression` or {_LOCAL_REBUILD} to materialize "
            "registered RNA-seq expression."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=4)
        return
    if state == "other_version":
        packaged = _packaged_source_ids()
        held = frozenset(p for p in _index_pairs(path) or () if p[1] not in packaged)
        message = (
            f"Line expression index at {path} was written by another index format "
            f"({detail}), so reads use the packaged sources instead"
        )
        message += (
            f"; its downloaded rows for {_describe_pairs(held)} are not used until it is rebuilt."
            if held
            else ", which hold everything it contained."
        )
    else:
        plan = _carry_plan(path, signature, fingerprint)
        held = plan.kept | plan.unregistered | plan.unprofiled
        origin = (
            "predates index stamping"
            if state == "legacy"
            else "was built from other packaged line-expression inputs"
        )
        message = (
            f"Line expression index at {path} {origin}; reads use this release's packaged sources"
        )
        if plan.kept:
            message += f" plus its downloaded rows for {_describe_pairs(plan.kept)}"
        dropped = []
        if plan.unregistered:
            dropped.append(
                f"rows for {_describe_pairs(plan.unregistered)}, which the registry no longer lists"
            )
        if plan.unprofiled:
            dropped.append(
                f"rows for {_describe_pairs(plan.unprofiled)}, built before DepMap "
                f"default-profile selection (#357)"
            )
        if dropped:
            message += ", leaving out " + " and ".join(dropped)
        if not held:
            message += ", which hold everything it contained"
        message += "."
    message += " " + _rebuild_hint(bool(held))
    warnings.warn(message, RuntimeWarning, stacklevel=4)


def _filtered_rows(rows: pd.DataFrame, filters: dict[str, list[str]]) -> pd.DataFrame:
    for name, values in filters.items():
        if name in rows:
            rows = rows[rows[name].isin(values)]
    return rows


_INDEX_VALUE_COLUMNS = {"gene_id", "gene_name", "transcript_id", "tpm", "log2_tpm"}
_INDEX_PROVENANCE_COLUMNS = ("line_key", "source_id", "granularity", "profile_id")


def _read_index(
    path: Path,
    columns: list[str] | None,
    filters: dict[str, list[str]],
    *,
    carry: _CarryPlan | None = None,
) -> pd.DataFrame | None:
    """Push filters and the requested projection into both index read paths."""
    try:
        available = pq.read_schema(path).names
        selected = list(dict.fromkeys(columns or available))
        predicate = None
        if carry is not None:
            # Only value columns survive enrichment. Registry metadata is refreshed.
            selected = [name for name in selected if name in _INDEX_VALUE_COLUMNS]
            selected.extend(_INDEX_PROVENANCE_COLUMNS)
            if "gene_name" in filters or "gene_name" in selected:
                selected.extend(["gene_id", "gene_name"])
            pairs = [
                pair
                for pair in carry.kept
                if ("line_key" not in filters or pair[0] in filters["line_key"])
                and ("source_id" not in filters or pair[1] in filters["source_id"])
            ]
            if not pairs:
                return None
            predicate = pc.field("source_id").isin(sorted({source for _, source in pairs}))
        elif "species_taxon_id" in selected and "species_taxon_id" not in available:
            selected.append("species")
        for name, values in filters.items():
            if name not in available:
                continue
            field = pc.field(name)
            term = field.isin(values) if values else pc.scalar(False)
            if carry is not None and name == "gene_name" and values:
                # A blank symbol can acquire its name from the current ENSG map.
                trimmed = pc.utf8_trim_whitespace(field)  # ty: ignore[missing-attribute]
                term = term | field.is_null() | (trimmed == "")
            predicate = term if predicate is None else predicate & term
        read_columns = [name for name in dict.fromkeys(selected) if name in available]
        rows = pq.read_table(path, columns=read_columns, filters=predicate).to_pandas()
    except (ArrowInvalid, OSError, ValueError) as exc:
        _warn_read_failure(str(path), exc)
        return None
    if carry is None:
        return rows
    # A pair can have a mix of valid and unprofiled transcript rows. Check
    # each row and preserve exact pairs even for multi-line requests.
    keys = pd.MultiIndex.from_frame(rows[["line_key", "source_id"]])
    valid = keys.isin(pairs) & _built_with_default_profiles(rows)
    # Only check names that can change during enrichment or were absent
    # from the legacy schema. Other filter columns may have been projected out.
    residual = {k: v for k, v in filters.items() if k == "gene_name" or k not in available}
    rows = rows[valid]
    if (
        columns
        and not residual
        and "gene_name" not in columns
        and set(columns) <= set(rows.columns)
    ):
        # A batched value lookup can return millions of rows. Avoid expanding
        # each one to the full set of source annotations only to discard them.
        for name in ("tpm", "log2_tpm"):
            if name in columns:
                rows[name] = pd.to_numeric(rows[name], errors="coerce").astype("float64")
        if "profile_id" in columns:
            rows["profile_id"] = rows["profile_id"].fillna("")
        return rows[list(dict.fromkeys(columns))]
    return _filtered_rows(enrich_line_expression_rows(rows), residual)


def _line_expression_rows(
    path: Path, columns: list[str] | None, filters: dict[str, list[str]]
) -> pd.DataFrame:
    """The rows every reader sees — the one decision about the built index (#577).

    ``current``: the index itself.  ``legacy`` or ``inputs_changed``: this
    release's packaged rows plus the index's downloaded rows that the current
    registry lists and that meet the current builder's invariants — neither an
    upgrade nor an anchors edit costs a DepMap user HeLa or K562.
    ``other_version``, ``unreadable`` or ``absent``: packaged rows.  Warns once
    per index per process, only here on the read path, and never writes: a
    read that rebuilt the index would rebuild under whichever process
    happened to read first.  The returned frame may be cached: callers must
    not mutate it.
    """
    signature, fingerprint, state, _detail = _status_of(path)
    if state == "current":
        rows = _read_index(path, columns, filters)
        if rows is not None:
            if "species" in rows.columns:
                from .curation import canonical_binomial_species, canonical_species_taxon_id

                raw_sp = rows["species"].astype("string").fillna("")
                uniq = raw_sp.unique().tolist()
                cmap = {v: canonical_binomial_species(v) for v in uniq}
                need_norm = any(cmap[v] != v for v in uniq)
                need_tax = (
                    not columns or "species_taxon_id" in columns
                ) and "species_taxon_id" not in rows.columns
                if need_norm or need_tax:
                    rows = rows.copy()
                    canon_sp = raw_sp.map(cmap)
                    if need_norm:
                        rows["species"] = canon_sp.astype(object)
                    if need_tax:
                        tmap = {v: canonical_species_taxon_id(v) for v in set(cmap.values())}
                        rows["species_taxon_id"] = pd.Series(
                            canon_sp.map(tmap), index=rows.index, dtype="Int64"
                        )
            return rows
    elif state != "absent":
        _warn_about_index(str(path), signature, fingerprint)
    rows = _filtered_rows(_packaged_rows(fingerprint), filters)
    if signature is not None and state in ("legacy", "inputs_changed"):
        plan = _carry_plan(str(path), signature, fingerprint)
        carried = _read_index(path, columns, filters, carry=plan)
        if carried is not None and not carried.empty:
            if columns:
                requested = [name for name in dict.fromkeys(columns) if name in rows]
                if requested:
                    rows, carried = rows[requested], carried[requested]
            return concat_non_empty([rows, carried], LINE_EXPRESSION_COLUMNS, sort=False)
    return rows


def load_line_expression(
    line_key: str | Iterable[str] | None = None,
    gene_name: str | Iterable[str] | None = None,
    gene_id: str | Iterable[str] | None = None,
    transcript_id: str | Iterable[str] | None = None,
    granularity: str | None = None,
    source_id: str | Iterable[str] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load per-line RNA/transcript TPM with optional filters.

    Reads ``line_expression.parquet`` when it matches this release, and the
    packaged sources under ``hitlist/data/line_expression/`` — enriched to the
    same row shape — when it is absent or stale (see
    :func:`line_expression_index_is_current`).

    Parameters
    ----------
    line_key
        One or more ``line_key`` values from the anchor registry
        (e.g. ``"HeLa"``, ``"GM12878"``, ``"C1R"``).
    gene_name
        Filter to HGNC gene symbols.
    gene_id
        Filter to Ensembl gene IDs (``ENSG...``), unversioned.
    transcript_id
        Filter to Ensembl transcript IDs (``ENST...``), unversioned.
    granularity
        ``"gene"`` or ``"transcript"``.
    source_id
        Restrict to one or more sources from ``sources.yaml``.
    columns
        Project to a subset of columns.
    """
    filters = {
        name: [values] if isinstance(values, str) else list(values)
        for name, values in (
            ("line_key", line_key),
            ("gene_name", gene_name),
            ("gene_id", gene_id),
            ("transcript_id", transcript_id),
            ("source_id", source_id),
            ("granularity", granularity),
        )
        if values is not None
    }
    df = _line_expression_rows(line_expression_path(), columns, filters)

    if columns:
        present = [c for c in columns if c in df.columns]
        df = df[present]

    return df.reset_index(drop=True)


# ── Peptide-origin assignment ──────────────────────────────────────────────


_EMPTY_PEPTIDE_ORIGIN = {
    "peptide_origin_gene": "",
    "peptide_origin_gene_id": "",
    "peptide_origin_tpm": float("nan"),
    "peptide_origin_log2_tpm": float("nan"),
    "peptide_origin_dominant_transcript": "",
    "peptide_origin_n_supporting_transcripts": 0,
    "peptide_origin_resolution": "no_anchor",
}


def _gene_tpm_from_line_expression(
    line_expression_df: pd.DataFrame,
) -> pd.Series:
    """Return a Series gene_name -> tpm from gene-granularity rows."""
    if line_expression_df.empty or "granularity" not in line_expression_df.columns:
        return pd.Series(dtype=float)
    gene_rows = line_expression_df[line_expression_df["granularity"] == "gene"]
    if gene_rows.empty:
        return pd.Series(dtype=float)
    # If multiple sources cover the same gene (e.g. GM12878 ENCODE + DepMap
    # GM12878 via different release), keep the max.  The resolver picks a
    # single backend upstream so this is rarely exercised.
    return gene_rows.groupby("gene_name")["tpm"].max()


def _transcript_tpm_for_gene(
    gene_name: str,
    line_expression_df: pd.DataFrame,
) -> pd.Series:
    """Return a Series transcript_id -> tpm for one gene."""
    if line_expression_df.empty or "granularity" not in line_expression_df.columns:
        return pd.Series(dtype=float)
    tx = line_expression_df[
        (line_expression_df["granularity"] == "transcript")
        & (line_expression_df["gene_name"] == gene_name)
    ]
    if tx.empty:
        return pd.Series(dtype=float)
    return tx.groupby("transcript_id")["tpm"].max()


def compute_peptide_origin(
    peptide: str,
    candidate_genes: list[str] | list[dict],
    line_expression_df: pd.DataFrame,
    *,
    transcript_lookup: Callable[[str], list[tuple[str, str]]] | None = None,
) -> dict:
    """Pick the most-likely source gene for a peptide in a given sample.

    The caller passes the line-expression rows already filtered to the
    sample's resolved ``line_key``; this function does no anchor
    resolution of its own.

    Scoring:

    - When transcript-granularity rows are present AND a
      ``transcript_lookup`` is provided, per-gene score = sum of TPM of
      transcripts whose protein translation contains the peptide at
      least once.  A transcript encoding the peptide at multiple
      positions contributes its TPM *once* (the transcript is either
      present at that abundance or not — copy number within a transcript
      is already folded into TPM).  Transcripts that splice out the
      peptide's exon(s) contribute zero.  Resolution tag:
      ``transcript_isoform_sum``.

    - Otherwise, per-gene score = gene-level TPM from
      ``line_expression_df``; resolution tag ``gene_only``.

    Ties broken deterministically by gene_name (alphabetical).

    Parameters
    ----------
    peptide
        The peptide sequence (used only on the transcript path to
        verify which isoforms encode it).
    candidate_genes
        Either a flat list of ``gene_name`` strings or a list of dicts
        with at least ``gene_name`` and optionally ``gene_id``.
    line_expression_df
        Long-form TPM rows filtered to one sample's ``line_key``.
    transcript_lookup
        Optional ``gene_name -> [(transcript_id, protein_seq), ...]``
        callable.  Injected so tests can exercise the transcript path
        without needing pyensembl; production callers pass a
        pyensembl-backed closure.

    Returns
    -------
    dict
        Keys: ``peptide_origin_gene``, ``peptide_origin_gene_id``,
        ``peptide_origin_tpm``, ``peptide_origin_log2_tpm``,
        ``peptide_origin_dominant_transcript``,
        ``peptide_origin_n_supporting_transcripts``,
        ``peptide_origin_resolution``.
    """
    import math

    if not candidate_genes:
        return dict(_EMPTY_PEPTIDE_ORIGIN)

    gene_entries: list[dict[str, str]] = [
        {"gene_name": g, "gene_id": ""}
        if isinstance(g, str)
        else {
            "gene_name": str(g.get("gene_name") or ""),
            "gene_id": str(g.get("gene_id") or ""),
        }
        for g in candidate_genes
    ]
    # Deduplicate while preserving gene_id when available.
    seen: dict[str, dict] = {}
    for entry in gene_entries:
        gname = entry["gene_name"]
        if not gname:
            continue
        if gname not in seen:
            seen[gname] = entry
        elif entry["gene_id"] and not seen[gname]["gene_id"]:
            seen[gname]["gene_id"] = entry["gene_id"]
    if not seen:
        return dict(_EMPTY_PEPTIDE_ORIGIN)

    has_transcript_rows = (
        not line_expression_df.empty
        and "granularity" in line_expression_df.columns
        and (line_expression_df["granularity"] == "transcript").any()
    )

    best_gene: str = ""
    best_gene_id: str = ""
    best_tpm: float = -1.0
    best_dominant_tx: str = ""
    best_n_supporting: int = 0
    resolution = "gene_only"

    if has_transcript_rows and transcript_lookup is not None:
        resolution = "transcript_isoform_sum"
        for gname in sorted(seen.keys()):
            tx_tpm = _transcript_tpm_for_gene(gname, line_expression_df)
            if tx_tpm.empty:
                continue
            isoforms = transcript_lookup(gname) or []
            encoding_tx: list[tuple[str, float]] = []
            for tid, seq in isoforms:
                if not seq or peptide not in seq:
                    continue
                # Strip version from parquet transcript IDs if present.
                lookup_id = str(tid).split(".")[0]
                if lookup_id in tx_tpm.index:
                    encoding_tx.append((lookup_id, float(tx_tpm[lookup_id])))
                elif str(tid) in tx_tpm.index:
                    encoding_tx.append((str(tid), float(tx_tpm[str(tid)])))
            if not encoding_tx:
                continue
            total = sum(tpm for _, tpm in encoding_tx)
            dom_tid = max(encoding_tx, key=lambda t: t[1])[0]
            if total > best_tpm or (
                math.isclose(total, best_tpm) and (best_gene == "" or gname < best_gene)
            ):
                best_tpm = total
                best_gene = gname
                best_gene_id = seen[gname]["gene_id"]
                best_dominant_tx = dom_tid
                best_n_supporting = len(encoding_tx)

    if best_gene == "":
        # Gene-only path (either no transcript backend or no lookup function).
        resolution = "gene_only"
        gene_series = _gene_tpm_from_line_expression(line_expression_df)
        if gene_series.empty:
            return dict(_EMPTY_PEPTIDE_ORIGIN)
        for gname in sorted(seen.keys()):
            if gname not in gene_series.index:
                continue
            tpm = float(gene_series[gname])
            if tpm > best_tpm or (
                math.isclose(tpm, best_tpm) and (best_gene == "" or gname < best_gene)
            ):
                best_tpm = tpm
                best_gene = gname
                best_gene_id = seen[gname]["gene_id"]
                best_dominant_tx = ""
                best_n_supporting = 0

    if best_gene == "":
        return dict(_EMPTY_PEPTIDE_ORIGIN)

    log2 = math.log2(best_tpm + 1.0) if best_tpm >= 0 else float("nan")
    return {
        "peptide_origin_gene": best_gene,
        "peptide_origin_gene_id": best_gene_id,
        "peptide_origin_tpm": best_tpm,
        "peptide_origin_log2_tpm": log2,
        "peptide_origin_dominant_transcript": best_dominant_tx,
        "peptide_origin_n_supporting_transcripts": best_n_supporting,
        "peptide_origin_resolution": resolution,
    }


# ── Sample-matched (sample_id, gene_id) -> TPM linkage (#1617) ─────────────


SAMPLE_EXPRESSION_LINK_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "line_key",
    "expression_backend",
    "expression_match_tier",
    "expression_parent_key",
    "n_genes_available",
    "n_gene_ids_available",
    "granularity_available",
)

SAMPLE_GENE_TPM_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "gene_id",
    "gene_name",
    "tpm",
    "log2_tpm",
    "expression_backend",
    "expression_match_tier",
    "line_key",
    "source_id",
)

_NULLISH_STR_TOKENS = frozenset({"", "nan", "none", "<na>", "null"})


def _clean_id_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").fillna("").str.strip()
    return cleaned.where(~cleaned.str.casefold().isin(_NULLISH_STR_TOKENS), "")


def _unambiguous_symbol_to_ensg_map(
    df: pd.DataFrame,
    *,
    extra_symbol_to_gene_ids: Mapping[str, Collection[str]] | None = None,
) -> dict[str, str]:
    """Build a strict 1:1 HGNC ``gene_name -> ENSG`` map with zero multi-ENSG collisions.

    Combines human ``ENSG...`` rows already present in *df*, the packaged
    ``ensembl_gene_id_symbol.csv`` map, and any caller-supplied mapping. Any
    symbol associated with more than one distinct unversioned ``ENSG`` ID is
    excluded so paralogs and ambiguous aliases are never collapsed (#1208, #1366, #1617).
    """
    candidates: dict[str, set[str]] = {}

    for gid, sym in _gene_name_map().items():
        clean_gid = gid.split(".", 1)[0].strip()
        clean_sym = sym.strip()
        if (
            len(clean_gid) > 4
            and clean_gid.startswith("ENSG")
            and clean_gid[4].isdigit()
            and clean_sym
        ):
            candidates.setdefault(clean_sym, set()).add(clean_gid)

    if not df.empty and "gene_id" in df.columns and "gene_name" in df.columns:
        gids = _clean_id_series(df["gene_id"])
        gnames = _clean_id_series(df["gene_name"])
        valid = gids.str.match(r"^ENSG[0-9]", na=False) & gnames.ne("")
        if valid.any():
            pairs = (
                pd.DataFrame(
                    {
                        "gene_id": gids[valid].str.split(".", n=1).str[0],
                        "gene_name": gnames[valid],
                    }
                )
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            for gid_val, sym_val in pairs:
                candidates.setdefault(str(sym_val), set()).add(str(gid_val))

    if extra_symbol_to_gene_ids:
        for sym, gids_iter in extra_symbol_to_gene_ids.items():
            clean_sym = str(sym or "").strip()
            if not clean_sym:
                continue
            for raw_gid in gids_iter:
                clean_gid = str(raw_gid or "").split(".", 1)[0].strip()
                if len(clean_gid) > 4 and clean_gid.startswith("ENSG") and clean_gid[4].isdigit():
                    candidates.setdefault(clean_sym, set()).add(clean_gid)

    return {sym: next(iter(gids)) for sym, gids in candidates.items() if len(gids) == 1}


def backfill_line_expression_gene_ids(
    df: pd.DataFrame,
    *,
    extra_symbol_to_gene_ids: Mapping[str, Collection[str]] | None = None,
    symbol_to_ensg: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Backfill blank human ``gene_id`` entries (e.g. ``depmap_rna``) via strict 1:1 ENSG maps.

    Normalizes stringified null tokens (e.g. ``"nan"``) in ``gene_id`` to ``""``
    and fills blank human ``gene_id`` values only when ``gene_name`` maps
    unambiguously (1:1) to a single unversioned ``ENSG`` identifier (#1617).
    Ambiguous multi-ENSG symbols remain blank.
    """
    if df.empty or "gene_id" not in df.columns or "gene_name" not in df.columns:
        return df.copy()

    out = df.copy()
    gids = _clean_id_series(out["gene_id"])
    gnames = _clean_id_series(out["gene_name"])
    out["gene_id"] = gids
    out["gene_name"] = gnames

    if "species" in out.columns:
        sp = _clean_id_series(out["species"]).str.casefold()
        is_human = sp.isin({"", "homo sapiens", "human"})
    else:
        is_human = pd.Series(True, index=out.index, dtype=bool)

    need = is_human & gids.eq("") & gnames.ne("")
    if not need.any():
        return out

    sym2ensg = (
        dict(symbol_to_ensg)
        if symbol_to_ensg is not None
        else _unambiguous_symbol_to_ensg_map(out, extra_symbol_to_gene_ids=extra_symbol_to_gene_ids)
    )
    if not sym2ensg:
        return out

    filled = gnames.loc[need].map(sym2ensg).fillna("")
    out.loc[need, "gene_id"] = filled.astype("string")
    return out


def build_sample_expression_links(
    samples_df: pd.DataFrame,
    line_expression: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Build a compact 1-row-per-sample FK bridge from ``samples`` to ``line_expression`` (#1617).

    Avoids materializing a multi-hundred-million-row ``sample_id x gene_id``
    Cartesian table while exposing every expression-linked ``sample_id``, its
    resolved ``(line_key, expression_backend)`` profile, provenance tier, and
    per-profile gene/gene_id coverage counts.
    """
    empty = pd.DataFrame(
        {
            "sample_id": pd.Series([], dtype="string"),
            "line_key": pd.Series([], dtype="string"),
            "expression_backend": pd.Series([], dtype="string"),
            "expression_match_tier": pd.Series([], dtype="Int64"),
            "expression_parent_key": pd.Series([], dtype="string"),
            "n_genes_available": pd.Series([], dtype="int64"),
            "n_gene_ids_available": pd.Series([], dtype="int64"),
            "granularity_available": pd.Series([], dtype="string"),
        }
    )
    if (
        samples_df.empty
        or "sample_id" not in samples_df.columns
        or "line_key" not in samples_df.columns
        or "expression_backend" not in samples_df.columns
    ):
        return empty

    if isinstance(line_expression, (str, Path)):
        import pyarrow.parquet as pq

        le_path = Path(line_expression)
        if not le_path.exists():
            return empty
        avail = set(pq.read_schema(le_path).names)
        read_cols = [
            c for c in ("line_key", "backend", "granularity", "gene_id", "gene_name") if c in avail
        ]
        if "line_key" not in read_cols or "backend" not in read_cols:
            return empty
        le = pd.read_parquet(le_path, columns=read_cols)
    else:
        le = line_expression
        if le.empty or "line_key" not in le.columns or "backend" not in le.columns:
            return empty

    if le.empty:
        return empty

    le_work = pd.DataFrame(
        {
            "line_key": _clean_id_series(le["line_key"]),
            "expression_backend": _clean_id_series(le["backend"]),
            "granularity": (
                _clean_id_series(le["granularity"])
                if "granularity" in le.columns
                else pd.Series("gene", index=le.index, dtype="string")
            ),
            "gene_id": (
                _clean_id_series(le["gene_id"]).str.split(".", n=1).str[0]
                if "gene_id" in le.columns
                else pd.Series("", index=le.index, dtype="string")
            ),
            "gene_name": (
                _clean_id_series(le["gene_name"])
                if "gene_name" in le.columns
                else pd.Series("", index=le.index, dtype="string")
            ),
        }
    )
    le_work = le_work[le_work["line_key"].ne("") & le_work["expression_backend"].ne("")]
    if le_work.empty:
        return empty

    le_work["gene_token"] = le_work["gene_id"].where(
        le_work["gene_id"].ne(""), le_work["gene_name"]
    )
    gran_pairs = le_work[["line_key", "expression_backend", "granularity"]].drop_duplicates()
    grans_by_prof: dict[tuple[str, str], list[str]] = {}
    for lk, be, gr in gran_pairs.itertuples(index=False, name=None):
        gr_s = str(gr)
        if gr_s:
            grans_by_prof.setdefault((str(lk), str(be)), []).append(gr_s)

    has_gene_profs = {k for k, v in grans_by_prof.items() if "gene" in v}
    if has_gene_profs:
        is_gene_row = le_work["granularity"].eq("gene")
        # For profiles that carry gene-level rows, count gene-level entries;
        # for transcript-only profiles, keep all rows.
        prof_keys = pd.MultiIndex.from_arrays([le_work["line_key"], le_work["expression_backend"]])
        in_gene_profs = prof_keys.isin(has_gene_profs)
        count_df = le_work.loc[is_gene_row | ~in_gene_profs]
    else:
        count_df = le_work

    non_empty_tok = count_df[count_df["gene_token"].ne("")]
    n_genes_s = (
        non_empty_tok.groupby(["line_key", "expression_backend"], sort=False)["gene_token"]
        .nunique()
        .to_dict()
        if not non_empty_tok.empty
        else {}
    )
    non_empty_gid = count_df[count_df["gene_id"].ne("")]
    n_gids_s = (
        non_empty_gid.groupby(["line_key", "expression_backend"], sort=False)["gene_id"]
        .nunique()
        .to_dict()
        if not non_empty_gid.empty
        else {}
    )

    profile_stats_rows: list[dict[str, Any]] = []
    for prof_key in sorted(grans_by_prof):
        lk, be = prof_key
        grans = sorted(set(grans_by_prof[prof_key]))
        profile_stats_rows.append(
            {
                "line_key": lk,
                "expression_backend": be,
                "n_genes_available": int(n_genes_s.get(prof_key, 0)),
                "n_gene_ids_available": int(n_gids_s.get(prof_key, 0)),
                "granularity_available": ";".join(grans) if grans else "gene",
            }
        )
    if not profile_stats_rows:
        return empty
    prof_df = pd.DataFrame(profile_stats_rows)

    samp_work = pd.DataFrame(
        {
            "sample_id": _clean_id_series(samples_df["sample_id"]),
            "line_key": _clean_id_series(samples_df["line_key"]),
            "expression_backend": _clean_id_series(samples_df["expression_backend"]),
            "expression_match_tier": (
                pd.to_numeric(samples_df["expression_match_tier"], errors="coerce").astype("Int64")
                if "expression_match_tier" in samples_df.columns
                else pd.Series(pd.NA, index=samples_df.index, dtype="Int64")
            ),
            "expression_parent_key": (
                _clean_id_series(samples_df["expression_parent_key"])
                if "expression_parent_key" in samples_df.columns
                else pd.Series("", index=samples_df.index, dtype="string")
            ),
        }
    )
    samp_work = samp_work[
        samp_work["sample_id"].ne("")
        & samp_work["line_key"].ne("")
        & samp_work["expression_backend"].ne("")
        & samp_work["expression_backend"].ne("none")
    ].drop_duplicates(subset=["sample_id"])
    if samp_work.empty:
        return empty

    merged = samp_work.merge(prof_df, on=["line_key", "expression_backend"], how="inner")
    if merged.empty:
        return empty

    merged = merged.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
    for col in (
        "sample_id",
        "line_key",
        "expression_backend",
        "expression_parent_key",
        "granularity_available",
    ):
        merged[col] = merged[col].astype("string")
    merged["expression_match_tier"] = merged["expression_match_tier"].astype("Int64")
    merged["n_genes_available"] = merged["n_genes_available"].astype("int64")
    merged["n_gene_ids_available"] = merged["n_gene_ids_available"].astype("int64")
    return merged[list(SAMPLE_EXPRESSION_LINK_COLUMNS)]


def build_sample_gene_tpm_table(
    sample_links_df: pd.DataFrame,
    line_expression_df: pd.DataFrame,
    *,
    sample_ids: str | Iterable[str] | None = None,
    gene_ids: str | Iterable[str] | None = None,
    gene_names: str | Iterable[str] | None = None,
    granularity: str = "gene",
) -> pd.DataFrame:
    """Resolve ``(sample_id, gene_id) -> tpm`` rows from sample links and ``line_expression`` (#1617)."""
    empty = pd.DataFrame(
        {
            "sample_id": pd.Series([], dtype="string"),
            "gene_id": pd.Series([], dtype="string"),
            "gene_name": pd.Series([], dtype="string"),
            "tpm": pd.Series([], dtype="float64"),
            "log2_tpm": pd.Series([], dtype="float64"),
            "expression_backend": pd.Series([], dtype="string"),
            "expression_match_tier": pd.Series([], dtype="Int64"),
            "line_key": pd.Series([], dtype="string"),
            "source_id": pd.Series([], dtype="string"),
        }
    )
    if sample_links_df.empty or line_expression_df.empty:
        return empty

    links = pd.DataFrame(
        {
            "sample_id": _clean_id_series(sample_links_df["sample_id"]),
            "line_key": _clean_id_series(sample_links_df["line_key"]),
            "expression_backend": _clean_id_series(sample_links_df["expression_backend"]),
            "expression_match_tier": (
                pd.to_numeric(sample_links_df["expression_match_tier"], errors="coerce").astype(
                    "Int64"
                )
                if "expression_match_tier" in sample_links_df.columns
                else pd.Series(pd.NA, index=sample_links_df.index, dtype="Int64")
            ),
        }
    )
    links = links[
        links["sample_id"].ne("")
        & links["line_key"].ne("")
        & links["expression_backend"].ne("")
        & links["expression_backend"].ne("none")
    ].drop_duplicates(subset=["sample_id"])

    if sample_ids is not None:
        wanted_sids = (
            {str(sample_ids).strip()}
            if isinstance(sample_ids, str)
            else {str(s).strip() for s in sample_ids if str(s).strip()}
        )
        links = links[links["sample_id"].isin(wanted_sids)]
    if links.empty:
        return empty

    wanted_profiles = links[["line_key", "expression_backend"]].drop_duplicates()

    le = line_expression_df.copy()
    if granularity and "granularity" in le.columns:
        le = le[_clean_id_series(le["granularity"]).eq(granularity)]
    if le.empty:
        return empty

    le_norm = pd.DataFrame(
        {
            "line_key": _clean_id_series(le["line_key"]),
            "expression_backend": _clean_id_series(le["backend"]),
            "gene_id": (
                _clean_id_series(le["gene_id"]).str.split(".", n=1).str[0]
                if "gene_id" in le.columns
                else pd.Series("", index=le.index, dtype="string")
            ),
            "gene_name": (
                _clean_id_series(le["gene_name"])
                if "gene_name" in le.columns
                else pd.Series("", index=le.index, dtype="string")
            ),
            "tpm": pd.to_numeric(le["tpm"], errors="coerce").astype("float64"),
            "log2_tpm": (
                pd.to_numeric(le["log2_tpm"], errors="coerce").astype("float64")
                if "log2_tpm" in le.columns
                else pd.Series(float("nan"), index=le.index, dtype="float64")
            ),
            "source_id": (
                _clean_id_series(le["source_id"])
                if "source_id" in le.columns
                else pd.Series("", index=le.index, dtype="string")
            ),
        }
    )
    le_norm = le_norm.merge(wanted_profiles, on=["line_key", "expression_backend"], how="inner")
    if le_norm.empty:
        return empty

    if gene_ids is not None:
        wanted_gids = (
            {str(gene_ids).split(".", 1)[0].strip()}
            if isinstance(gene_ids, str)
            else {str(g).split(".", 1)[0].strip() for g in gene_ids if str(g).strip()}
        )
        le_norm = le_norm[le_norm["gene_id"].isin(wanted_gids)]
    if gene_names is not None:
        wanted_gnames = (
            {str(gene_names).strip()}
            if isinstance(gene_names, str)
            else {str(g).strip() for g in gene_names if str(g).strip()}
        )
        le_norm = le_norm[le_norm["gene_name"].isin(wanted_gnames)]
    if le_norm.empty:
        return empty

    # Deterministically collapse duplicate sources within one (line_key, backend, gene).
    le_norm["_gene_dedup_key"] = le_norm["gene_id"].where(
        le_norm["gene_id"].ne(""), le_norm["gene_name"]
    )
    le_norm = (
        le_norm.sort_values(
            ["line_key", "expression_backend", "_gene_dedup_key", "tpm", "source_id"],
            ascending=[True, True, True, False, True],
            kind="mergesort",
        )
        .drop_duplicates(subset=["line_key", "expression_backend", "_gene_dedup_key"])
        .drop(columns=["_gene_dedup_key"])
    )

    out = links.merge(le_norm, on=["line_key", "expression_backend"], how="inner")
    if out.empty:
        return empty

    out = out.sort_values(["sample_id", "gene_id", "gene_name"], kind="mergesort").reset_index(
        drop=True
    )
    for col in ("sample_id", "gene_id", "gene_name", "expression_backend", "line_key", "source_id"):
        out[col] = out[col].astype("string")
    out["expression_match_tier"] = out["expression_match_tier"].astype("Int64")
    out["tpm"] = out["tpm"].astype("float64")
    out["log2_tpm"] = out["log2_tpm"].astype("float64")
    return out[list(SAMPLE_GENE_TPM_COLUMNS)]


def query_sample_gene_tpm(
    corpus_dir: str | Path,
    *,
    sample_ids: str | Iterable[str] | None = None,
    gene_ids: str | Iterable[str] | None = None,
    gene_names: str | Iterable[str] | None = None,
    granularity: str = "gene",
) -> pd.DataFrame:
    """Query unified ``(sample_id, gene_id) -> tpm`` values from a training corpus directory (#1617).

    Uses ``sample_expression_links.parquet`` (falling back to ``samples.parquet``
    for pre-v200 corpora) and reads ``line_expression.parquet`` with PyArrow
    predicate pushdown on the resolved ``line_key`` set so queries stay fast
    even over 6M+ expression rows.
    """
    root = Path(corpus_dir)
    expr_path = root / "line_expression.parquet"
    links_path = root / "sample_expression_links.parquet"
    samples_path = root / "samples.parquet"
    if not expr_path.exists():
        raise FileNotFoundError(f"Missing line_expression.parquet in {root}")

    if links_path.exists():
        links_df = pd.read_parquet(links_path)
    elif samples_path.exists():
        links_df = pd.read_parquet(
            samples_path,
            columns=[
                "sample_id",
                "line_key",
                "expression_backend",
                "expression_match_tier",
            ],
        )
    else:
        raise FileNotFoundError(
            f"Missing sample_expression_links.parquet and samples.parquet in {root}"
        )

    wanted_sids: set[str] | None = None
    if sample_ids is not None:
        wanted_sids = (
            ({sample_ids.strip()} if sample_ids.strip() else set())
            if isinstance(sample_ids, str)
            else {
                str(s).strip()
                for s in sample_ids
                if s is not None and not pd.isna(s) and str(s).strip()
            }
        )
        links_df = links_df[_clean_id_series(links_df["sample_id"]).isin(wanted_sids)]

    wanted_keys = sorted({k for k in _clean_id_series(links_df["line_key"]).unique().tolist() if k})
    if not wanted_keys:
        return build_sample_gene_tpm_table(links_df.iloc[:0], pd.DataFrame())

    import pyarrow.parquet as pq

    avail = set(pq.read_schema(expr_path).names)
    read_cols = [
        c
        for c in (
            "line_key",
            "backend",
            "granularity",
            "gene_id",
            "gene_name",
            "tpm",
            "log2_tpm",
            "source_id",
        )
        if c in avail
    ]
    filters: list[tuple[str, str, Any]] = [("line_key", "in", wanted_keys)]
    if granularity and "granularity" in avail:
        filters.append(("granularity", "==", granularity))
    le_df = pd.read_parquet(expr_path, columns=read_cols, filters=filters)
    return build_sample_gene_tpm_table(
        links_df,
        le_df,
        sample_ids=wanted_sids,
        gene_ids=gene_ids,
        gene_names=gene_names,
        granularity=granularity,
    )


# Convenience re-exports for downstream callers.

__all__ = [
    "INDEX_STAMP_METADATA_KEY",
    "LINE_EXPRESSION_BUILD_VERSION",
    "LINE_EXPRESSION_COLUMNS",
    "SAMPLE_EXPRESSION_LINK_COLUMNS",
    "SAMPLE_GENE_TPM_COLUMNS",
    "SampleExpressionAnchor",
    "backfill_line_expression_gene_ids",
    "build_sample_expression_links",
    "build_sample_gene_tpm_table",
    "compute_peptide_origin",
    "enrich_line_expression_rows",
    "is_line_expression_built",
    "line_expression_index_is_current",
    "line_expression_index_stamp",
    "line_expression_path",
    "load_line_expression",
    "load_line_expression_anchors",
    "load_line_expression_sources",
    "packaged_line_expression_fingerprint",
    "query_sample_gene_tpm",
    "resolve_line_key",
    "resolve_sample_expression_anchor",
    "write_line_expression_index",
]
