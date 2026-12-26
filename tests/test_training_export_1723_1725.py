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

"""End-to-end tests for the unified 4-table lossless training_export contract (#1723-#1725)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq
import pytest

from hitlist import cli
from hitlist.schema_conventions import load_parquet_schema_dictionary
from hitlist.training_export import (
    CONTRASTS_SCHEMA,
    MHC_CATALOG_SCHEMA,
    MS_TEN_AXIS_COLUMNS,
    OBSERVATION_MODALITIES,
    OBSERVATIONS_SCHEMA,
    PROTEOMES_SCHEMA,
    MhcCatalogBuilder,
    expand_allele_set_tokens,
    export_training_export,
    normalize_ms_acquisition_scheme,
    verify_training_export,
)

pc: Any = _pa_compute


@dataclass
class _FakeEntry:
    gene: str


@dataclass
class _FakeEctodomain:
    allele: str
    mhc_class: str
    species: str
    species_category: str
    groove1: str
    groove2: str
    stalk1: str
    stalk2: str
    mutations: tuple[str, ...]
    alpha_entry: _FakeEntry
    beta_entry: _FakeEntry | None = None


class _MockMhcCatalog:
    """Deterministic offline mhcseqs catalog mock exercising Class I, II, nonclassical, & mutants."""

    _DATA: dict[str, tuple[_FakeEctodomain, str, str]] = {
        "HLA-A*02:01": (
            _FakeEctodomain(
                allele="HLA-A*02:01",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_A0201" * 10,
                groove2="G2_A0201" * 10,
                stalk1="S1_A0201" * 10,
                stalk2="B2M_HUMAN" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("A"),
            ),
            "A" * 87,
            "S" * 100,
        ),
        "HLA-B*40:01": (
            _FakeEctodomain(
                allele="HLA-B*40:01",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_B4001" * 10,
                groove2="G2_B4001" * 10,
                stalk1="S1_B4001" * 10,
                stalk2="B2M_HUMAN" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("B"),
            ),
            "B" * 87,
            "T" * 100,
        ),
        "HLA-E*01:03": (
            _FakeEctodomain(
                allele="HLA-E*01:03",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_E0103" * 10,
                groove2="G2_E0103" * 10,
                stalk1="S1_E0103" * 10,
                stalk2="B2M_HUMAN" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("E"),
            ),
            "E" * 87,
            "U" * 100,
        ),
        "HLA-DRB1*01:01": (
            _FakeEctodomain(
                allele="HLA-DRA*01:01/HLA-DRB1*01:01",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_DRA01" * 10,
                groove2="G2_DRB01" * 10,
                stalk1="S1_DRA01" * 10,
                stalk2="S2_DRB01" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("DRA"),
                beta_entry=_FakeEntry("DRB1"),
            ),
            "D" * 87,
            "V" * 100,
        ),
        "HLA-DPA1*01:03/HLA-DPB1*04:01": (
            _FakeEctodomain(
                allele="HLA-DPA1*01:03/HLA-DPB1*04:01",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_DPA01" * 10,
                groove2="G2_DPB04" * 10,
                stalk1="S1_DPA01" * 10,
                stalk2="S2_DPB04" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("DPA1"),
                beta_entry=_FakeEntry("DPB1"),
            ),
            "P" * 87,
            "W" * 100,
        ),
        "HLA-DPA1*01:03/DPB1*04:01": (
            _FakeEctodomain(
                allele="HLA-DPA1*01:03/HLA-DPB1*04:01",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="G1_DPA01" * 10,
                groove2="G2_DPB04" * 10,
                stalk1="S1_DPA01" * 10,
                stalk2="S2_DPB04" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("DPA1"),
                beta_entry=_FakeEntry("DPB1"),
            ),
            "P" * 87,
            "W" * 100,
        ),
        "SLA-1*04:01": (
            _FakeEctodomain(
                allele="SLA-1*04:01",
                mhc_class="I",
                species="Sus scrofa",
                species_category="ungulate",
                groove1="G1_SLAWT" * 10,
                groove2="G2_SLAWT_R156" * 6,
                stalk1="S1_SLAWT" * 10,
                stalk2="B2M_PIG" * 10,
                mutations=(),
                alpha_entry=_FakeEntry("1"),
            ),
            "R" * 87,
            "X" * 100,
        ),
        "SLA-1*04:01 R156A mutant": (
            _FakeEctodomain(
                allele="SLA-1*04:01",
                mhc_class="I",
                species="Sus scrofa",
                species_category="ungulate",
                groove1="G1_SLAWT" * 10,
                groove2="G2_SLAMT_A156" * 6,
                stalk1="S1_SLAWT" * 10,
                stalk2="B2M_PIG" * 10,
                mutations=("R156A",),
                alpha_entry=_FakeEntry("1"),
            ),
            "M" * 87,
            "Y" * 100,
        ),
    }

    def resolve_ectodomain(
        self, allele: str, *, stalk_fallback: bool = True, allow_default_dra: bool = True
    ) -> _FakeEctodomain:
        del stalk_fallback, allow_default_dra
        if allele in self._DATA:
            return self._DATA[allele][0]
        raise KeyError(allele)

    def pseudoseq(self, allele: str, name: str) -> str:
        if allele not in self._DATA:
            raise KeyError(allele)
        return self._DATA[allele][1] if name == "binding_groove" else self._DATA[allele][2]


def _build_synthetic_corpus(corpus_dir: Path) -> None:
    """Write a compact multi-modality training_corpus exercising all 12 modalities & contrasts."""
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # samples.parquet
    samples_df = pd.DataFrame(
        [
            {
                "sample_id": "S_C1_HAP1",
                "pmid": 40113210,
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "cell_line_name": "HAP1",
                "host_species": "Homo sapiens",
                "presenting_species": "Homo sapiens",
                "instrument": "Q Exactive HF-X",
                "instrument_family": "orbitrap",
                "acquisition_mode": "DDA",
                "ion_mobility_mode": "unknown",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "labeling": "label-free",
                "prep_protocol": "acid_elution_ip",
                "search_mode": "database_search",
                "search_engine": "FragPipe 22.0 (MSFragger + Percolator)",
                "search_engine_family": "comet_percolator",
                "line_key": "HAP1",
                "expression_parent_key": "KBM7",
                "condition_cytokines": "",
                "condition_knockout_genes": "",
                "condition_knockdown_genes": "",
                "condition_overexpression_genes": "",
                "condition_drugs": "",
                "apm_genes_perturbed": "",
                "is_control_arm": True,
                "active_machinery": "ERAP1;TAP1",
                "absent_machinery": "",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "train",
            },
            {
                "sample_id": "S_C2_DP",
                "pmid": 36000001,
                "mhc_species": "Homo sapiens",
                "mhc_class": "II",
                "mhc_allele_set": "HLA-DPA1*01:03;HLA-DPB1*04:01;HLA-DRB1*01:01",
                "cell_line_name": "RAJI",
                "host_species": "Homo sapiens",
                "presenting_species": "Homo sapiens",
                "instrument": "timsTOF Pro 2",
                "instrument_family": "timstof",
                "acquisition_mode": "DDA-PASEF",
                "ion_mobility_mode": "TIMS",
                "fragmentation": "CID",
                "alkylation_state": "open_cysteinylation",
                "labeling": "label-free",
                "prep_protocol": "acid_elution_ip",
                "search_mode": "hybrid",
                "search_engine": "PEAKS DB;MS2Rescore",
                "search_engine_family": "peaks",
                "line_key": "RAJI_SUB",
                "expression_parent_key": "RAJI",
                "condition_cytokines": "IFNg",
                "condition_knockout_genes": "",
                "condition_knockdown_genes": "",
                "condition_overexpression_genes": "",
                "condition_drugs": "",
                "apm_genes_perturbed": "",
                "is_control_arm": False,
                "active_machinery": "HLA-DM",
                "absent_machinery": "",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "val",
            },
        ]
    )
    samples_df.to_parquet(corpus_dir / "samples.parquet", index=False)

    # line_expression.parquet
    expr_df = pd.DataFrame(
        [
            {
                "line_key": "HAP1",
                "parent_line_key": "KBM7",
                "granularity": "gene",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "log2_tpm": 6.25,
            },
            {
                "line_key": "RAJI",
                "parent_line_key": "RAJI",
                "granularity": "gene",
                "gene_id": "ENSG00000100002",
                "gene_name": "HLA-DRA",
                "log2_tpm": 9.5,
            },
        ]
    )
    expr_df.to_parquet(corpus_dir / "line_expression.parquet", index=False)

    # host_protein_sequences.parquet + peptide_mappings.parquet
    pd.DataFrame(
        [
            {
                "proteome_id": "UP000005640",
                "protein_id": "P04637",
                "sequence": "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM",
                "subcellular_localization": "Nucleus;Cytosol",
                "primary_subcellular_localization": "nucleus",
            }
        ]
    ).to_parquet(corpus_dir / "host_protein_sequences.parquet", index=False)
    pd.DataFrame(
        [
            {
                "proteome_id": "UP000005640",
                "protein_id": "P04637",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "peptide": "SIINFEKL",
            }
        ]
    ).to_parquet(corpus_dir / "peptide_mappings.parquet", index=False)

    # ms_presentation.parquet (Class I + Class II unpaired DP/DQ + untyped MS)
    pd.DataFrame(
        [
            {
                "provenance_id": "prov_c1",
                "sample_id": "S_C1_HAP1",
                "pmid": 40113210,
                "reference_year": 2025,
                "source": "iedb",
                "assay_iri": "http://iedb/1",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "has_ptm": False,
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "ms_id_evidence": "msms",
                "proteome_id": "UP000005640",
                "protein_id": "P04637",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "n_flank": "MEEPQ",
                "c_flank": "PENNV",
                "processing_pathway": "endogenous_whole_cell",
                "active_machinery": "ERAP1",
                "absent_machinery": "",
                "study_id": "pmid:40113210",
                "split_partition": "train",
            },
            {
                "provenance_id": "prov_c2",
                "sample_id": "S_C2_DP",
                "pmid": 36000001,
                "reference_year": 2024,
                "source": "cedar",
                "assay_iri": "http://cedar/2",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "met_ox",
                "has_ptm": True,
                "mhc_allele_set": "HLA-DPA1*01:03;HLA-DPB1*04:01;HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "ms_id_evidence": "msms",
                "proteome_id": "UP000005640",
                "protein_id": "P04637",
                "gene_id": "ENSG00000100002",
                "gene_name": "HLA-DRA",
                "n_flank": "AAA",
                "c_flank": "GGG",
                "processing_pathway": "endogenous_whole_cell",
                "active_machinery": "HLA-DM",
                "absent_machinery": "",
                "study_id": "pmid:36000001",
                "split_partition": "val",
            },
            {
                "provenance_id": "prov_untyped",
                "sample_id": "S_C1_HAP1",
                "pmid": 40113210,
                "reference_year": 2025,
                "source": "iedb",
                "assay_iri": "http://iedb/3",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "has_ptm": False,
                "mhc_allele_set": "",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "ms_id_evidence": "msms",
                "proteome_id": "UP000005640",
                "protein_id": "P04637",
                "gene_id": "",
                "gene_name": "",
                "n_flank": "",
                "c_flank": "",
                "processing_pathway": "endogenous_whole_cell",
                "active_machinery": "",
                "absent_machinery": "",
                "study_id": "pmid:40113210",
                "split_partition": "test",
            },
        ]
    ).to_parquet(corpus_dir / "ms_presentation.parquet", index=False)

    # binding_affinity.parquet (including kim2014 + SLA mutant vs WT)
    pd.DataFrame(
        [
            {
                "evidence_row_id": "ba_1",
                "study_id": "pmid:25000001",
                "pmid": 25000001,
                "reference_year": 2014,
                "peptide": "SIINFEKL",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "measurement_value": 12.5,
                "measurement_unit": "nM",
                "measurement_inequality": "=",
                "measurement_kind": "ic50",
                "measurement_source": "kim2014",
                "benchmark_partition": "kim2014",
                "value_status": "observed",
                "reviewed_preparation": "purified",
                "reviewed_mechanism": "competitive",
                "reviewed_detector": "radioactivity",
                "unit_review_status": "verified",
                "is_mutant_mhc": False,
                "reported_mhc_construct": "",
                "processing_pathway": "purified_mhc_binding",
                "active_machinery": "",
                "absent_machinery": "",
                "split_partition": "train",
            },
            {
                "evidence_row_id": "ba_mut",
                "study_id": "pmid:34000002",
                "pmid": 34000002,
                "reference_year": 2021,
                "peptide": "NLVPMVATV",
                "mhc_allele_set": "SLA-1*04:01",
                "mhc_class": "I",
                "mhc_species": "Sus scrofa",
                "measurement_value": 500.0,
                "measurement_unit": "nM",
                "measurement_inequality": ">",
                "measurement_kind": "kd",
                "measurement_source": "iedb",
                "benchmark_partition": "",
                "value_status": "observed",
                "reviewed_preparation": "purified",
                "reviewed_mechanism": "direct",
                "reviewed_detector": "fluorescence",
                "unit_review_status": "verified",
                "is_mutant_mhc": True,
                "reported_mhc_construct": "SLA-1*04:01 R156A mutant",
                "processing_pathway": "purified_mhc_binding",
                "active_machinery": "",
                "absent_machinery": "",
                "split_partition": "train",
            },
        ]
    ).to_parquet(corpus_dir / "binding_affinity.parquet", index=False)

    # pmhc_stability.parquet (including netmhcstabpan + physical temperature/pH)
    pd.DataFrame(
        [
            {
                "evidence_row_id": "st_1",
                "study_id": "pmid:27000003",
                "pmid": 27000003,
                "reference_year": 2016,
                "peptide": "GILGFVFTL",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "measurement_value": 180.0,
                "measurement_unit": "min",
                "measurement_inequality": "=",
                "measurement_kind": "t_half",
                "measurement_source": "netmhcstabpan",
                "benchmark_partition": "netmhcstabpan_1.0",
                "value_status": "observed",
                "reviewed_preparation": "purified",
                "reviewed_mechanism": "direct",
                "reviewed_detector": "radioactivity",
                "assay_temperature_c": 37.0,
                "assay_ph": 7.4,
                "unit_review_status": "verified",
                "is_mutant_mhc": False,
                "reported_mhc_construct": "",
                "processing_pathway": "purified_mhc_stability",
                "active_machinery": "",
                "absent_machinery": "",
                "split_partition": "train",
            }
        ]
    ).to_parquet(corpus_dir / "pmhc_stability.parquet", index=False)

    # tcell_immunogenicity.parquet (#1711 / #1722 covariates)
    pd.DataFrame(
        [
            {
                "example_id": "tc_1",
                "target_value": True,
                "peptide": "YLQPRTFLL",
                "wt_peptide": "YLQPRTFAL",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "epitope_source_organism": "Homo sapiens",
                "assay_family": "pmhc_multimer",
                "immunogenicity_modality": "pmhc_multimer",
                "antigen_delivery": "preformed_pmhc_multimer",
                "in_vivo_exposure": "tumor_patient",
                "apc_context": "none_cell_free_multimer",
                "antigen_origin": "somatic_neoantigen",
                "coreceptor": "CD8",
                "receptor_gene": "CD8A;CD8B",
                "effector_tcr_name": "TRBV12-3",
                "host_mhc_genotype": "HLA-A*02:01;HLA-B*40:01",
                "source_assay_id": "improve:1",
                "source_dataset": "improve_2024_neoepitope_multimer",
                "pmid": 38633261,
                "study_id": "pmid:38633261",
                "study_group_id": "improve_2024",
                "processing_pathway": "purified_mhc_binding",
                "split_partition": "val",
            }
        ]
    ).to_parquet(corpus_dir / "tcell_immunogenicity.parquet", index=False)

    # processing_assays.parquet (yeast display +/- DM, NK/KIR/HLA-E, proteasome i20S/c20S, ERAP1)
    pd.DataFrame(
        [
            # Yeast display +DM vs -DM contrast
            {
                "assay_record_id": "pa_yd_plus",
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "pmid": 32948772,
                "study_label": "Rappazzo 2020",
                "study_id": "pmid:32948772",
                "processing_pathway": "purified_mhc_binding",
                "measurement_kind": "yeast_display_mhc_binding",
                "measurement_value": 2.4,
                "measurement_unit": "log2_enrichment",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "PKYVKQNTLKLAT",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "contrast_group_id": "dr1_dm_screen",
                "arm_id": "dr1_plus_dm",
                "control_arm_id": "dr1_minus_dm",
                "perturbation_target": "HLA-DM",
                "perturbation_mode": "addition",
                "active_machinery": "HLA-DM",
                "absent_machinery": "",
                "split_partition": "train",
            },
            {
                "assay_record_id": "pa_yd_minus",
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "pmid": 32948772,
                "study_label": "Rappazzo 2020",
                "study_id": "pmid:32948772",
                "processing_pathway": "purified_mhc_binding",
                "measurement_kind": "yeast_display_mhc_binding",
                "measurement_value": 1.1,
                "measurement_unit": "log2_enrichment",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "PKYVKQNTLKLAT",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "contrast_group_id": "dr1_dm_screen",
                "arm_id": "dr1_minus_dm",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "active_machinery": "",
                "absent_machinery": "HLA-DM",
                "split_partition": "train",
            },
            # NK receptor binding (HLA-E + NKG2A)
            {
                "assay_record_id": "pa_nk_1",
                "dataset_id": "huisman_2023_hlae_nkg2x",
                "pmid": 37000001,
                "study_label": "Huisman 2023",
                "study_id": "pmid:37000001",
                "processing_pathway": "innate_receptor_binding",
                "effector_receptor_family": "nkg2a_cd94",
                "coreceptor": "NKG2A",
                "receptor_gene": "KLRC1;KLRD1",
                "measurement_kind": "nkg2_cd94_binding",
                "measurement_value": 0.92,
                "measurement_unit": "score",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "VMAPRTLVL",
                "mhc_class": "non-classical",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-E*01:03",
                "contrast_group_id": "",
                "arm_id": "",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "split_partition": "train",
            },
            # Proteasome i20S vs c20S cleavage + substrate sequence
            {
                "assay_record_id": "pa_i20s",
                "dataset_id": "winter_2017_proteasome_mhc_cleavage",
                "pmid": 29182146,
                "study_label": "Winter 2017",
                "study_id": "pmid:29182146",
                "processing_pathway": "cell_free_proteasome_digest",
                "measurement_kind": "proteasome_cleavage",
                "measurement_value": 400.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "ELAGIGILTV",
                "precursor_sequence": "AAAELAGIGILTVGGG",
                "substrate_sequence": "AAAELAGIGILTVGGG",
                "substrate_id": "SUB_MART1",
                "is_substrate_n_term": False,
                "is_substrate_c_term": False,
                "temperature_c": 37.0,
                "ph": 7.5,
                "incubation_time_min": 120.0,
                "mhc_class": "",
                "mhc_allele_set": "",
                "contrast_group_id": "winter_20s",
                "arm_id": "i20S",
                "control_arm_id": "c20S",
                "perturbation_target": "i20S",
                "perturbation_mode": "isoform",
                "instrument": "Orbitrap Velos",
                "acquisition_mode": "DDA",
                "search_engine": "MaxQuant",
                "split_partition": "train",
            },
            {
                "assay_record_id": "pa_c20s",
                "dataset_id": "winter_2017_proteasome_mhc_cleavage",
                "pmid": 29182146,
                "study_label": "Winter 2017",
                "study_id": "pmid:29182146",
                "processing_pathway": "cell_free_proteasome_digest",
                "measurement_kind": "proteasome_cleavage",
                "measurement_value": 100.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "ELAGIGILTV",
                "precursor_sequence": "AAAELAGIGILTVGGG",
                "substrate_sequence": "AAAELAGIGILTVGGG",
                "substrate_id": "SUB_MART1",
                "is_substrate_n_term": False,
                "is_substrate_c_term": False,
                "temperature_c": 37.0,
                "ph": 7.5,
                "incubation_time_min": 120.0,
                "mhc_class": "",
                "mhc_allele_set": "",
                "contrast_group_id": "winter_20s",
                "arm_id": "c20S",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "instrument": "Orbitrap Velos",
                "acquisition_mode": "DDA",
                "search_engine": "MaxQuant",
                "split_partition": "train",
            },
            # DeepTAP row for external overlap flag testing (#1716)
            {
                "assay_record_id": "pa_tap_1",
                "dataset_id": "deeptap_2023_tap_classification",
                "pmid": 37100000,
                "study_label": "DeepTAP 2023",
                "study_id": "pmid:37100000",
                "processing_pathway": "purified_tap_transport",
                "measurement_kind": "tap_affinity",
                "measurement_value": 1.0,
                "measurement_unit": "binary",
                "measurement_inequality": "=",
                "value_status": "observed",
                "peptide": "NLVPMVATV",
                "mhc_class": "",
                "mhc_allele_set": "",
                "contrast_group_id": "",
                "arm_id": "",
                "control_arm_id": "",
                "split_partition": "train",
            },
        ]
    ).to_parquet(corpus_dir / "processing_assays.parquet", index=False)

    # bulk_proteomics.parquet (1 peptide + 1 protein)
    pd.DataFrame(
        [
            {
                "granularity": "peptide",
                "source": "Bekker-Jensen_2017",
                "pmid": 28604659,
                "study_label": "Bekker-Jensen 2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa_trypsin",
                "gene_name": "TP53",
                "uniprot_acc": "P04637",
                "peptide": "ELAGIGILTV",
                "log2_intensity": np.nan,
                "abundance_log2_normalized": np.nan,
                "abundance_percentile": np.nan,
                "instrument": "Q Exactive HF",
                "acquisition_mode": "DDA",
                "fragmentation": "HCD",
                "labeling": "label-free",
                "search_engine": "MaxQuant",
            },
            {
                "granularity": "protein",
                "source": "CCLE_Nusinow_2020",
                "pmid": 31978347,
                "study_label": "Nusinow 2020",
                "species": "Homo sapiens",
                "cell_line_name": "HAP1",
                "sample_label": "HAP1_ccle",
                "gene_name": "TP53",
                "uniprot_acc": "P04637",
                "peptide": "",
                "log2_intensity": np.nan,
                "abundance_log2_normalized": 1.45,
                "abundance_percentile": 0.72,
                "instrument": "Orbitrap Fusion Lumos",
                "acquisition_mode": "DDA",
                "fragmentation": "HCD",
                "labeling": "TMT",
                "search_engine": "SEQUEST",
            },
        ]
    ).to_parquet(corpus_dir / "bulk_proteomics.parquet", index=False)

    # quantitative_ms.parquet (APC KO vs WT with missing peptide + DIA vs DDA pair + RT + IM + synthetic no-RNA guard)
    pd.DataFrame(
        [
            # APC KO observed vs WT observed (with RT + IM)
            {
                "measurement_id": "q_wt_1",
                "dataset_id": "shapiro_2025_hap1",
                "pmid": 40113210,
                "study_label": "Shapiro 2025",
                "study_id": "pmid:40113210",
                "ms_sample_id": "S_C1_HAP1",
                "run_id": "WT_1",
                "sample_label": "WT_1",
                "biological_replicate": "1",
                "condition_id": "hap1_wildtype",
                "control_condition_id": "",
                "contrast_group_id": "hap1_apm",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "measured_pool": "hla_class_i_elution",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "has_ptm": False,
                "precursor_charge": 2,
                "measurement_kind": "intensity",
                "quant_metric": "dia_precursor_quantity",
                "measurement_value": 1000.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "quantity_scale": "linear",
                "value_status": "observed",
                "lod_value": 50.0,
                "retention_time_min": 42.5,
                "ion_mobility_inv_k0": 0.89,
                "instrument": "timsTOF Pro 2",
                "acquisition_mode": "DIA",
                "ion_mobility_mode": "TIMS",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "FragPipe 22.0 (MSFragger + DIA-NN)",
                "quant_evidence_type": "dia_library_match",
                "line_key": "HAP1",
                "expression_parent_key": "KBM7",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "train",
            },
            {
                "measurement_id": "q_erap1_1",
                "dataset_id": "shapiro_2025_hap1",
                "pmid": 40113210,
                "study_label": "Shapiro 2025",
                "study_id": "pmid:40113210",
                "ms_sample_id": "S_C1_HAP1",
                "run_id": "ERAP1_1",
                "sample_label": "ERAP1_1",
                "biological_replicate": "1",
                "condition_id": "hap1_erap1_ko",
                "control_condition_id": "hap1_wildtype",
                "contrast_group_id": "hap1_apm",
                "perturbation_target": "ERAP1",
                "perturbation_mode": "knockout",
                "measured_pool": "hla_class_i_elution",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "has_ptm": False,
                "precursor_charge": 2,
                "measurement_kind": "intensity",
                "quant_metric": "dia_precursor_quantity",
                "measurement_value": 250.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "quantity_scale": "linear",
                "value_status": "observed",
                "lod_value": 50.0,
                "retention_time_min": 42.6,
                "ion_mobility_inv_k0": np.nan,
                "instrument": "timsTOF Pro 2",
                "acquisition_mode": "DIA",
                "ion_mobility_mode": "TIMS",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "FragPipe 22.0 (MSFragger + DIA-NN)",
                "quant_evidence_type": "dia_library_match",
                "line_key": "HAP1",
                "expression_parent_key": "KBM7",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "train",
            },
            # Within-sample DIA vs DDA pair (same sample_label "D1 AV", zero string stripping!)
            {
                "measurement_id": "q_dia_1",
                "dataset_id": "pxd051490_slp_dia_dda",
                "pmid": 39500000,
                "study_label": "Kessler 2025",
                "study_id": "pmid:39500000",
                "ms_sample_id": "",
                "run_id": "D1_AV_DIA",
                "sample_label": "D1 AV",
                "biological_replicate": "1",
                "condition_id": "pxd051490_d1_av_dia",
                "control_condition_id": "",
                "contrast_group_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "measured_pool": "hla_class_i_elution",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "peptide": "FLPSDFFPSV",
                "peptide_modifications": "",
                "has_ptm": False,
                "precursor_charge": 2,
                "measurement_kind": "intensity",
                "quant_metric": "dia_precursor_quantity",
                "measurement_value": 800.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "quantity_scale": "linear",
                "value_status": "observed",
                "lod_value": np.nan,
                "retention_time_min": 55.1,
                "ion_mobility_inv_k0": np.nan,
                "instrument": "Orbitrap Exploris 480",
                "acquisition_mode": "DIA",
                "ion_mobility_mode": "FAIMS",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "Spectronaut",
                "quant_evidence_type": "dia_library_match",
                "line_key": "",
                "expression_parent_key": "",
                "gene_id": "",
                "gene_name": "",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "val",
            },
            {
                "measurement_id": "q_dda_1",
                "dataset_id": "pxd051490_slp_dia_dda",
                "pmid": 39500000,
                "study_label": "Kessler 2025",
                "study_id": "pmid:39500000",
                "ms_sample_id": "",
                "run_id": "D1_AV_DDA",
                "sample_label": "D1 AV",
                "biological_replicate": "1",
                "condition_id": "pxd051490_d1_av_dda",
                "control_condition_id": "",
                "contrast_group_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "measured_pool": "hla_class_i_elution",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "peptide": "FLPSDFFPSV",
                "peptide_modifications": "",
                "has_ptm": False,
                "precursor_charge": 2,
                "measurement_kind": "intensity",
                "quant_metric": "ms1_area",
                "measurement_value": 200.0,
                "measurement_unit": "arbitrary_intensity",
                "measurement_inequality": "=",
                "quantity_scale": "linear",
                "value_status": "observed",
                "lod_value": np.nan,
                "retention_time_min": 55.2,
                "ion_mobility_inv_k0": np.nan,
                "instrument": "Orbitrap Exploris 480",
                "acquisition_mode": "DDA",
                "ion_mobility_mode": "FAIMS",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "MaxQuant",
                "quant_evidence_type": "msms_direct",
                "line_key": "",
                "expression_parent_key": "",
                "gene_id": "",
                "gene_name": "",
                "processing_pathway": "endogenous_whole_cell",
                "split_partition": "val",
            },
            # Synthetic internal standard pool MUST keep source_log2_tpm == null (#1727, #1229)
            {
                "measurement_id": "q_synth_1",
                "dataset_id": "stopfer_2021_surequant_isomhc",
                "pmid": 34300000,
                "study_label": "Stopfer 2021",
                "study_id": "pmid:34300000",
                "ms_sample_id": "",
                "run_id": "SQ_1",
                "sample_label": "SQ_1",
                "biological_replicate": "1",
                "condition_id": "sq_std",
                "control_condition_id": "",
                "contrast_group_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "measured_pool": "surequant_internal_standard_transition",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "peptide": "SIINFEKL",
                "peptide_modifications": "silac_heavy",
                "has_ptm": True,
                "precursor_charge": 2,
                "measurement_kind": "intensity",
                "quant_metric": "targeted_transition_area",
                "measurement_value": 10.0,
                "measurement_unit": "fmol",
                "measurement_inequality": "<",
                "quantity_scale": "linear",
                "value_status": "below_lod",
                "lod_value": 10.0,
                "retention_time_min": np.nan,
                "ion_mobility_inv_k0": np.nan,
                "instrument": "Orbitrap Exploris 480",
                "acquisition_mode": "SureQuant",
                "ion_mobility_mode": "unknown",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "synthetic_library",
                "search_engine": "Skyline",
                "quant_evidence_type": "targeted_transition",
                "line_key": "HAP1",
                "expression_parent_key": "KBM7",
                "gene_id": "ENSG00000100001",
                "gene_name": "TP53",
                "processing_pathway": "synthetic_ms_library",
                "split_partition": "train",
            },
        ]
    ).to_parquet(corpus_dir / "quantitative_ms.parquet", index=False)


def test_expand_allele_set_pairs_cis_trans_class_ii_chains() -> None:
    expanded = expand_allele_set_tokens(
        "HLA-DPA1*01:03;HLA-DPA1*02:01;HLA-DPB1*04:01;HLA-DRB1*01:01"
    )
    assert "HLA-DRB1*01:01" in expanded
    assert "HLA-DPA1*01:03/HLA-DPB1*04:01" in expanded
    assert "HLA-DPA1*02:01/HLA-DPB1*04:01" in expanded
    assert "HLA-DPA1*01:03" not in expanded
    assert "HLA-DPB1*04:01" not in expanded


def test_normalize_ms_acquisition_scheme_prefers_row_acq_over_study_quant_method() -> None:
    # Regression for pxd051490_slp_dia_dda where study quant_method is PEAKS_DIA_DDA_MS1_area
    # while individual runs are explicitly DDA vs DIA.
    assert normalize_ms_acquisition_scheme("DDA", "PEAKS_DIA_DDA_MS1_area") == "dda"
    assert normalize_ms_acquisition_scheme("DIA", "PEAKS_DIA_DDA_MS1_area") == "dia"
    assert normalize_ms_acquisition_scheme("", "PEAKS_DIA_DDA_MS1_area") == "mixed"
    assert normalize_ms_acquisition_scheme("DDA-PASEF", "DDA_PASEF_PEAKS_MS1_area") == "dda_pasef"


def test_mhc_catalog_builder_separates_mutants_and_nonclassical() -> None:
    builder = MhcCatalogBuilder(catalog=_MockMhcCatalog())
    builder.register_allele_sets(
        [
            "HLA-A*02:01",
            "HLA-E*01:03",
            "SLA-1*04:01",
            "SLA-1*04:01 R156A mutant",
            "HLA-DPA1*01:03;HLA-DPB1*04:01",
        ]
    )
    tbl = builder.finalize_table()
    assert tbl.schema == MHC_CATALOG_SCHEMA
    by_canon = {row["canonical_allele"]: row for row in tbl.to_pylist()}
    assert by_canon["HLA-E*01:03"]["mhc_class"] == "nonclassical"
    assert "SLA-1*04:01" in by_canon
    assert "SLA-1*04:01 R156A mutant" in by_canon
    assert by_canon["SLA-1*04:01"]["is_mutant"] is False
    assert by_canon["SLA-1*04:01 R156A mutant"]["is_mutant"] is True
    assert by_canon["SLA-1*04:01"]["mhc_id"] != by_canon["SLA-1*04:01 R156A mutant"]["mhc_id"]
    assert by_canon["SLA-1*04:01"]["groove2"] != by_canon["SLA-1*04:01 R156A mutant"]["groove2"]
    assert "HLA-DPA1*01:03/HLA-DPB1*04:01" in by_canon


def test_training_export_4table_end_to_end_and_vectorized_pc_is_in_embargo(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    export_dir = tmp_path / "export"
    _build_synthetic_corpus(corpus_dir)

    manifest = export_training_export(
        export_dir,
        corpus_dir=corpus_dir,
        mhc_catalog=_MockMhcCatalog(),
    )
    receipt = verify_training_export(export_dir)
    assert receipt["verified"] is True
    assert manifest["zero_export_caps"] is True

    # 1. Exact 100% row conservation across every source table
    for src, stats in manifest["row_conservation"].items():
        assert stats["conserved"] is True, src
        assert stats["n_accepted_rows"] + stats["n_excluded_rows"] == stats["n_input_rows"]
    assert manifest["row_conservation"]["quantitative_ms.parquet"]["n_derived_rt_rows"] == 4
    assert manifest["row_conservation"]["quantitative_ms.parquet"]["n_derived_im_rows"] == 1

    # 2. All 12 plain-English modalities exist and read seamlessly as ONE flat PyArrow table
    obs_tbl = pq.read_table(export_dir / "observations")
    assert obs_tbl.schema == OBSERVATIONS_SCHEMA
    assert "row_json" not in obs_tbl.schema.names
    assert set(pc.unique(obs_tbl["modality"]).to_pylist()) == set(OBSERVATION_MODALITIES)

    # 3. Vectorized pyarrow.compute.is_in & temporal embargo filtering without row_json
    embargo_pmids = pa.array([25000001, 27000003], type=pa.int64())
    kept_mask = pc.invert(pc.fill_null(pc.is_in(obs_tbl["pmid"], value_set=embargo_pmids), False))
    filtered = obs_tbl.filter(kept_mask)
    assert filtered.num_rows == obs_tbl.num_rows - 2

    post_2024 = obs_tbl.filter(
        pc.fill_null(
            pc.greater_equal(obs_tbl["reference_year"], pa.scalar(2024, type=pa.int32())), False
        )
    )
    assert post_2024.num_rows > 0
    assert all(y >= 2024 for y in post_2024["reference_year"].to_pylist())

    # External overlap flags (#1716): SIINFEKL overlaps kim2014, GILGFVFTL overlaps netmhcstabpan_1.0,
    # NLVPMVATV overlaps deeptap_2023.
    obs_rows = obs_tbl.to_pylist()
    c1_row = next(r for r in obs_rows if r["modality"] == "class1_elution_ms")
    assert "overlap:kim2014" in c1_row["external_overlap_flags"]
    assert math.isclose(c1_row["source_log2_tpm"], 6.25, rel_tol=1e-5)
    assert c1_row["line_key"] == "HAP1"
    assert c1_row["gene_id"] == "ENSG00000100001"

    # Parent line key fallback (RAJI_SUB -> parent RAJI) attaches source_log2_tpm=9.5 (#1727)
    c2_row = next(r for r in obs_rows if r["modality"] == "class2_elution_ms")
    assert math.isclose(c2_row["source_log2_tpm"], 9.5, rel_tol=1e-5)
    assert len(c2_row["mhc_ids"]) == 2  # DPA1*01:03/DPB1*04:01 + DRA*01:01/DRB1*01:01
    assert c2_row["unseen_study_val"] is True
    assert c2_row["split"] == "validation"

    # Untyped MS preserved losslessly with empty mhc_ids
    untyped_row = next(r for r in obs_rows if r["modality"] == "untyped_elution_ms")
    assert untyped_row["mhc_ids"] == []
    assert untyped_row["mhc_resolution_status"] == "untyped_mhc"
    assert "overlap:netmhcstabpan_1.0" in untyped_row["external_overlap_flags"]

    # Synthetic spike-in pool keeps source_log2_tpm == None despite line_key + gene_id (#1229/#1727)
    synth_row = next(r for r in obs_rows if r["dataset_id"] == "stopfer_2021_surequant_isomhc")
    assert synth_row["source_log2_tpm"] is None
    assert synth_row["is_below_lod"] is True
    assert math.isclose(synth_row["lod_value"], 10.0)

    # T-cell #1722/#1711 covariates preserved
    tc_row = next(r for r in obs_rows if r["modality"] == "tcell_and_tcr")
    assert tc_row["coreceptor"] == "CD8"
    assert tc_row["receptor_gene"] == "CD8A;CD8B"
    assert tc_row["antigen_origin"] == "somatic_neoantigen"
    assert tc_row["wt_peptide"] == "YLQPRTFAL"
    assert tc_row["tcell_assay_family"] == "pmhc_multimer"
    assert tc_row["in_vivo_exposure"] == "tumor_patient"
    assert tc_row["apc_context"] == "none_cell_free_multimer"

    # Proteomes table contains both host protein & processing substrate
    prot_tbl = pq.read_table(export_dir / "proteomes.parquet")
    assert prot_tbl.schema == PROTEOMES_SCHEMA
    prot_ids = set(prot_tbl["protein_id"].to_pylist())
    assert {"P04637", "SUB_MART1"} <= prot_ids

    # 4. First-class contrasts.parquet covers APC KO, DIA-vs-DDA, ±HLA-DM, & i20S/c20S with 10-axis MS
    ctr_tbl = pq.read_table(export_dir / "contrasts.parquet")
    assert ctr_tbl.schema == CONTRASTS_SCHEMA
    ctr_rows = ctr_tbl.to_pylist()
    types_seen = {r["contrast_type"] for r in ctr_rows}
    assert {"apc_perturbation", "dia_vs_dda", "dm_editing", "proteasome_isoform"} <= types_seen

    erap_ctr = next(r for r in ctr_rows if r["perturbation_target"] == "ERAP1")
    assert math.isclose(erap_ctr["delta_value"], -2.0, rel_tol=1e-4)  # log2(250 / 1000)
    assert erap_ctr["delta_unit"] == "log2_fold_change"
    assert erap_ctr["ms_analyzer_family"] == "timstof"
    assert erap_ctr["ms_ion_mobility"] == "tims"
    assert erap_ctr["ms_fragmentation_mode"] == "hcd"
    for ax in MS_TEN_AXIS_COLUMNS:
        assert ax in erap_ctr

    dia_dda_ctr = next(r for r in ctr_rows if r["contrast_type"] == "dia_vs_dda")
    assert dia_dda_ctr["perturbation_target"] == "acquisition_dia_vs_dda"
    assert dia_dda_ctr["delta_unit"] == "median_centered_log2_delta"
    assert math.isclose(dia_dda_ctr["delta_value"], 0.0, abs_tol=1e-5)  # single peptide centered


def test_verify_training_export_catches_dangling_fk_and_tamper(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    export_dir = tmp_path / "export"
    _build_synthetic_corpus(corpus_dir)
    export_training_export(export_dir, corpus_dir=corpus_dir, mhc_catalog=_MockMhcCatalog())

    # Tamper contrasts.parquet with a dangling obs_id_a and update its SHA-256 to isolate FK check
    ctr_path = export_dir / "contrasts.parquet"
    ctr_tbl = pq.read_table(ctr_path)
    bad_ids = ["nonexistent_obs_id", *ctr_tbl["obs_id_a"].to_pylist()[1:]]
    idx = CONTRASTS_SCHEMA.get_field_index("obs_id_a")
    bad_tbl = ctr_tbl.set_column(
        idx, CONTRASTS_SCHEMA.field(idx), pa.array(bad_ids, type=pa.string())
    )
    pq.write_table(bad_tbl, ctr_path)
    with pytest.raises(ValueError, match="SHA-256 or byte size mismatch"):
        verify_training_export(export_dir)

    # Now update manifest hash so the FK check itself runs and catches the dangling obs_id_a
    from hitlist.training_export import _file_digest

    manifest_path = export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tables"]["contrasts"].update(_file_digest(ctr_path))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    with pytest.raises(ValueError, match="dangling obs_id_a"):
        verify_training_export(export_dir)


def test_cli_export_training_export_and_schema_dictionary_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dictionary = load_parquet_schema_dictionary()
    assert "exported_training_export" in dictionary["views"]
    for col in (
        "mhc_ids",
        "mhc_resolution_status",
        "reference_year",
        "external_overlap_flags",
        "source_log2_tpm",
        "peptide_proforma",
        "digestion_enzyme",
        "effector_tcr_name",
        "contrast_type",
        "obs_id_a",
        "obs_id_b",
    ):
        assert col in dictionary["fields"]

    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "cli_out"
    _build_synthetic_corpus(corpus_dir)

    # Patch MhcCatalogBuilder default catalog inside CLI invocation so test stays fast & offline
    import hitlist.training_export as te

    orig_init = te.MhcCatalogBuilder.__init__

    def _patched_init(self, catalog=None):
        orig_init(self, catalog=_MockMhcCatalog() if catalog is None else catalog)

    monkeypatch.setattr(te.MhcCatalogBuilder, "__init__", _patched_init)
    monkeypatch.setattr(
        "sys.argv",
        [
            "hitlist",
            "export",
            "training-export",
            "--corpus-dir",
            str(corpus_dir),
            "--out-dir",
            str(out_dir),
            "--verify",
        ],
    )
    cli.main()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "mhc_catalog.parquet").is_file()
    assert (out_dir / "proteomes.parquet").is_file()
    assert (out_dir / "contrasts.parquet").is_file()
    assert (out_dir / "observations" / "class1_elution_ms.parquet").is_file()


def test_mhc_catalog_builder_with_live_mhcseqs_if_installed() -> None:
    """Verify real mhcseqs catalog separates mutants, non-classical, and DP/DQ heterodimers."""
    mhcseqs = pytest.importorskip("mhcseqs")
    try:
        cat = mhcseqs.load_catalog()
    except Exception:
        pytest.skip("mhcseqs sequence catalog unavailable in environment")
    builder = MhcCatalogBuilder(catalog=cat)
    builder.register_allele_sets(
        [
            "HLA-A*02:01",
            "HLA-E*01:03",
            "HLA-DRB1*01:01",
            "HLA-DPA1*01:03;HLA-DPB1*04:01",
            "SLA-1*04:01",
            "SLA-1*04:01 R156A mutant",
        ]
    )
    tbl = builder.finalize_table()
    assert tbl.schema == MHC_CATALOG_SCHEMA
    by_canon = {r["canonical_allele"]: r for r in tbl.to_pylist()}
    assert "HLA-A*02:01" in by_canon
    assert by_canon["HLA-E*01:03"]["mhc_class"] == "nonclassical"
    assert "HLA-DRA*01:01/HLA-DRB1*01:01" in by_canon
    assert "HLA-DPA1*01:03/HLA-DPB1*04:01" in by_canon
    if "SLA-1*04:01 R156A mutant" in by_canon:
        assert by_canon["SLA-1*04:01 R156A mutant"]["is_mutant"] is True
        assert by_canon["SLA-1*04:01"]["is_mutant"] is False
        assert by_canon["SLA-1*04:01"]["mhc_id"] != by_canon["SLA-1*04:01 R156A mutant"]["mhc_id"]
        assert by_canon["SLA-1*04:01"]["groove2"] != by_canon["SLA-1*04:01 R156A mutant"]["groove2"]


def test_training_export_proforma_normalization_and_tcell_autodiscovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify canonical ProForma 2.0 across modalities and #1731 tcell cache auto-discovery."""
    from hitlist.tcell_immunogenicity import tcell_immunogenicity_path
    from hitlist.training_export import _resolve_tcell_source

    # 1. #1731 cache auto-discovery when data_dir() holds tcell_immunogenicity/training.parquet
    tcell_file = tcell_immunogenicity_path()
    tcell_file.parent.mkdir(parents=True, exist_ok=True)
    tcell_file.write_bytes(b"placeholder")
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    assert _resolve_tcell_source(empty_corpus, None, allow_cache_fallback=False) is None
    assert _resolve_tcell_source(empty_corpus, None, allow_cache_fallback=True) == tcell_file

    # 2. ProForma 2.0 normalization across MS elution, processing assays, and quantitative MS
    corpus_dir = tmp_path / "corpus_ptm"
    _build_synthetic_corpus(corpus_dir)

    # Inject an IEDB MOD:Rpos PTM into ms_presentation and a raw Met_ox into processing_assays
    ms_df = pd.read_parquet(corpus_dir / "ms_presentation.parquet")
    ms_df.loc[0, "peptide"] = "YLAGAATMV"
    ms_df.loc[0, "peptide_modifications"] = "OX:M8"
    ms_df.loc[0, "has_ptm"] = True
    ms_df.to_parquet(corpus_dir / "ms_presentation.parquet", index=False)

    pa_df = pd.read_parquet(corpus_dir / "processing_assays.parquet")
    pa_df["peptide_modifications_raw"] = ""
    pa_df.loc[0, "peptide"] = "AAMLDTVVFK"
    pa_df.loc[0, "peptide_modifications_raw"] = "Met_ox"
    pa_df.to_parquet(corpus_dir / "processing_assays.parquet", index=False)

    qms_df = pd.read_parquet(corpus_dir / "quantitative_ms.parquet")
    qms_df["peptide_modifications_raw"] = ""
    qms_df.loc[0, "peptide"] = "MALSTYYAL"
    qms_df.loc[0, "peptide_modifications_raw"] = "Nterm:acetyl;M1:oxidation_m"
    qms_df.to_parquet(corpus_dir / "quantitative_ms.parquet", index=False)

    bp_df = pd.read_parquet(corpus_dir / "bulk_proteomics.parquet")
    bp_df["digestion_enzyme"] = [
        "Trypsin/P (cleaves K/R except before P)" for _ in range(len(bp_df))
    ]
    bp_df.to_parquet(corpus_dir / "bulk_proteomics.parquet", index=False)

    export_dir = tmp_path / "export_ptm"
    export_training_export(export_dir, corpus_dir=corpus_dir, mhc_catalog=_MockMhcCatalog())
    receipt = verify_training_export(export_dir)
    assert receipt["verified"] is True

    obs = pq.read_table(export_dir / "observations")
    assert "peptide_proforma" in obs.schema.names
    rows = obs.to_pylist()
    ms_row = next(r for r in rows if r["peptide"] == "YLAGAATMV")
    assert ms_row["peptide_proforma"] == "YLAGAATM[Oxidation]V"
    assert ms_row["peptide_modifications"] == "met_ox"
    assert ms_row["has_ptm"] is True

    pa_row = next(r for r in rows if r["peptide"] == "AAMLDTVVFK")
    assert pa_row["peptide_proforma"] == "[Oxidation]?AAMLDTVVFK"
    assert pa_row["peptide_modifications"] == "met_ox"
    assert pa_row["has_ptm"] is True

    qms_row = next(
        r
        for r in rows
        if r["peptide"] == "MALSTYYAL" and r["modality"] == "quantitative_ms_abundance"
    )
    assert qms_row["peptide_proforma"] == "[Acetyl]-M[Oxidation]ALSTYYAL"
    assert qms_row["peptide_modifications"] == "met_ox;nterm_acetylation"
    assert qms_row["has_ptm"] is True

    # 3. #1733: effector_tcr_name stays distinct from AA tcr_beta; digestion_enzyme preserved on bulk
    tcell_rows = [r for r in rows if r["modality"] == "tcell_and_tcr"]
    assert tcell_rows
    assert any(r["effector_tcr_name"] == "TRBV12-3" and r["tcr_beta"] == "" for r in tcell_rows)
    bulk_rows = [r for r in rows if r["modality"] == "bulk_proteomics"]
    assert bulk_rows and any(r["digestion_enzyme"] for r in bulk_rows)

    # 4. #1733: Qualitative binding streamed into binding_and_stability without duplicating quant rows
    raw_dir = tmp_path / "raw_bundle"
    raw_dir.mkdir()
    ba_existing = pd.read_parquet(corpus_dir / "binding_affinity.parquet")
    if "provenance_id" not in ba_existing.columns:
        ba_existing["provenance_id"] = [f"ba_prov_{i}" for i in range(len(ba_existing))]
        ba_existing.to_parquet(corpus_dir / "binding_affinity.parquet", index=False)
    existing_pid = str(ba_existing.loc[0, "provenance_id"])
    pd.DataFrame(
        [
            # Duplicate of existing quantitative provenance_id -> must be skipped
            {
                "provenance_id": existing_pid,
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "has_ptm": False,
                "is_non_peptide_ligand": False,
                "qualitative_measurement": "Positive-High",
                "quantitative_value": float("nan"),
                "assay_method": "purified MHC/competitive/radioactivity",
                "assay_iri": "http://www.iedb.org/assay/dup",
                "reference_iri": "http://www.iedb.org/reference/1",
                "pmid": 12345678,
                "reference_year": 2020,
            },
            # Qualitative-only positive Class II binding -> must be streamed
            {
                "provenance_id": "iedb:qual_pos_1",
                "source": "iedb",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "",
                "has_ptm": False,
                "is_non_peptide_ligand": False,
                "qualitative_measurement": "Positive",
                "quantitative_value": float("nan"),
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_iri": "http://www.iedb.org/assay/q1",
                "reference_iri": "http://www.iedb.org/reference/2",
                "pmid": 31000001,
                "reference_year": 2022,
            },
            # Qualitative-only negative Class I binding -> value=0.0
            {
                "provenance_id": "iedb:qual_neg_1",
                "source": "iedb",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "peptide": "AAAAAAAAA",
                "peptide_modifications": "",
                "has_ptm": False,
                "is_non_peptide_ligand": False,
                "qualitative_measurement": "Negative",
                "quantitative_value": float("nan"),
                "assay_method": "cellular MHC/competitive/fluorescence",
                "assay_iri": "http://www.iedb.org/assay/q2",
                "reference_iri": "http://www.iedb.org/reference/3",
                "pmid": 31000002,
                "reference_year": 2023,
            },
        ]
    ).to_parquet(raw_dir / "binding.parquet", index=False)

    export_qual = tmp_path / "export_qual"
    export_training_export(
        export_qual,
        corpus_dir=corpus_dir,
        raw_dataset_dir=raw_dir,
        mhc_catalog=_MockMhcCatalog(),
    )
    assert verify_training_export(export_qual)["verified"] is True
    bs_rows = pq.read_table(
        export_qual / "observations" / "binding_and_stability.parquet"
    ).to_pylist()
    q_rows = [r for r in bs_rows if r["endpoint"] == "qualitative_binding"]
    assert len(q_rows) == 2
    by_pep = {r["peptide"]: r for r in q_rows}
    assert by_pep["PKYVKQNTLKLAT"]["value"] == 1.0
    assert by_pep["PKYVKQNTLKLAT"]["unit"] == "binary"
    assert by_pep["PKYVKQNTLKLAT"]["value_status"] == "positive"
    assert by_pep["PKYVKQNTLKLAT"]["assay_preparation"] == "purified"
    assert by_pep["PKYVKQNTLKLAT"]["assay_detector"] == "fluorescence"
    assert by_pep["AAAAAAAAA"]["value"] == 0.0
    assert by_pep["AAAAAAAAA"]["value_status"] == "negative"
    assert by_pep["AAAAAAAAA"]["assay_preparation"] == "cellular"
