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

"""End-to-end tests for Hitlist v2 Phase 2 collator & CLI (#1740)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

import hitlist
from hitlist.v2 import (
    DIMENSION_TABLES,
    FACT_TABLES,
    ProteomeSourceSpec,
    build_v2_release,
    verify_release_dir,
)
from hitlist.v2.proteome_mapper import ProteinRecord


@dataclass
class _FakeChainEntry:
    gene: str


@dataclass
class _FakeEctodomain:
    allele: str
    mhc_class: str
    species: str
    species_category: str
    groove1: str
    groove2: str
    stalk1: str = "STALK1"
    stalk2: str = "STALK2"
    alpha_entry: _FakeChainEntry | None = None
    beta_entry: _FakeChainEntry | None = None
    mutations: tuple[str, ...] = ()


class _FakeMhcCatalog:
    """Fast offline mhcseqs stub for deterministic unit tests."""

    def resolve_ectodomain(
        self, token: str, *, stalk_fallback: bool = True, allow_default_dra: bool = True
    ) -> _FakeEctodomain | None:
        tok = token.strip()
        if "A*02:01" in tok and "Y84A" in tok:
            return _FakeEctodomain(
                allele="HLA-A*02:01",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="G1MUT",
                groove2="G2MUT",
                alpha_entry=_FakeChainEntry(gene="A"),
                mutations=("Y84A",),
            )
        if tok in {"HLA-A*02:01", "A*02:01"}:
            return _FakeEctodomain(
                allele="HLA-A*02:01",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQF",
                groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDY",
                alpha_entry=_FakeChainEntry(gene="A"),
            )
        if tok in {"HLA-C*04:01", "C*04:01"}:
            return _FakeEctodomain(
                allele="HLA-C*04:01",
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="GSHSMRYFSTSVSWPGRGEPRFIAVGYVDDTQF",
                groove2="GSHTLQRMYGCDVGPDGRLLRGYNQFAYDGKDY",
                alpha_entry=_FakeChainEntry(gene="C"),
            )
        if tok in {"HLA-DRB1*01:01", "HLA-DRA*01:01/DRB1*01:01"}:
            return _FakeEctodomain(
                allele="HLA-DRA*01:01/DRB1*01:01",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFH",
                groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYN",
                alpha_entry=_FakeChainEntry(gene="DRA"),
                beta_entry=_FakeChainEntry(gene="DRB1"),
            )
        if tok in {"HLA-DRB1*07:01", "HLA-DRA*01:01/DRB1*07:01"}:
            return _FakeEctodomain(
                allele="HLA-DRA*01:01/DRB1*07:01",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFH",
                groove2="GDTQPRFLWQGKYKCHFFNGTERVQFLERLFYN",
                alpha_entry=_FakeChainEntry(gene="DRA"),
                beta_entry=_FakeChainEntry(gene="DRB1"),
            )
        if tok in {
            "HLA-DRB1*15:02",
            "HLA-DRA*01:01/DRB1*15:02",
            "HLA-DRB1*03:01",
            "HLA-DRA*01:01/DRB1*03:01",
            "HLA-DRA*01:01/DRB3*01:01",
            "HLA-DQA1*05:01/DQB1*02:01",
            "HLA-DPA1*02:01/DPB1*01:01",
        }:
            canon = tok if "/" in tok else f"HLA-DRA*01:01/{tok.removeprefix('HLA-')}"
            a_gene = canon.split("/")[0].removeprefix("HLA-").split("*")[0]
            b_gene = canon.split("/")[1].removeprefix("HLA-").split("*")[0]
            return _FakeEctodomain(
                allele=canon,
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1=f"G1_{a_gene}",
                groove2=f"G2_{b_gene}_{canon[-5:]}",
                alpha_entry=_FakeChainEntry(gene=a_gene),
                beta_entry=_FakeChainEntry(gene=b_gene),
            )
        if tok in {"HLA-DQA1*03:01/HLA-DQB1*03:02", "HLA-DQA1*03:01/DQB1*03:02"}:
            return _FakeEctodomain(
                allele="HLA-DQA1*03:01/DQB1*03:02",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="EDIVADHVASYGVNLYQSYGPSGQYSHEFDGDE",
                groove2="RDSPEDFVYQFKGMCYFTNGTERVRLVTRYIYN",
                alpha_entry=_FakeChainEntry(gene="DQA1"),
                beta_entry=_FakeChainEntry(gene="DQB1"),
            )
        # Faithful IPD-IMGT/HLA groove fixtures from mhcseqs for promoted SysteMHC/IEDB alleles (#1827)
        real_class1 = {
            "HLA-A*24:02": (
                "A",
                "GSHSMRYFSTSVSRPGRGEPRFIAVGYVDDTQF",
                "GSHTLQMMFGCDVGSDGRFLRGYHQYAYDGKDY",
            ),
            "HLA-B*15:11": (
                "B",
                "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQF",
                "GSHTLQRMYGCDVGPDGRLLRGHDQSAYDGKDY",
            ),
            "HLA-B*27:05": (
                "B",
                "GSHSMRYFHTSVSRPGRGEPRFITVGYVDDTLF",
                "GSHTLQNMYGCDVGPDGRLLRGYHQDAYDGKDY",
            ),
            "HLA-B*35:01": (
                "B",
                "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQF",
                "GSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDY",
            ),
            "HLA-C*03:03": (
                "C",
                "GSHSMRYFYTAVSRPGRGEPHFIAVGYVDDTQF",
                "RSHIIQRMYGCDVGPDGRLLRGYDQYAYDGKDY",
            ),
        }
        if tok in real_class1:
            gene, g1, g2 = real_class1[tok]
            return _FakeEctodomain(
                allele=tok,
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1=g1,
                groove2=g2,
                alpha_entry=_FakeChainEntry(gene=gene),
            )
        real_class2_dr = {
            "HLA-DRB1*10:01": ("DRB1", "GDTRPRFLEEVKFECHFFNGTERVRLLERRVHN"),
            "HLA-DRA*01:01/DRB1*10:01": ("DRB1", "GDTRPRFLEEVKFECHFFNGTERVRLLERRVHN"),
            "HLA-DRA*01:01/HLA-DRB1*10:01": ("DRB1", "GDTRPRFLEEVKFECHFFNGTERVRLLERRVHN"),
            "HLA-DRB1*11:01": ("DRB1", "GDTRPRFLEYSTSECHFFNGTERVRFLDRYFYN"),
            "HLA-DRA*01:01/DRB1*11:01": ("DRB1", "GDTRPRFLEYSTSECHFFNGTERVRFLDRYFYN"),
            "HLA-DRA*01:01/HLA-DRB1*11:01": ("DRB1", "GDTRPRFLEYSTSECHFFNGTERVRFLDRYFYN"),
            "HLA-DRB3*01:01": ("DRB3", "GDTRPRFLELRKSECHFFNGTERVRYLDRYFHN"),
            "HLA-DRA*01:01/DRB3*01:01": ("DRB3", "GDTRPRFLELRKSECHFFNGTERVRYLDRYFHN"),
            "HLA-DRA*01:01/HLA-DRB3*01:01": ("DRB3", "GDTRPRFLELRKSECHFFNGTERVRYLDRYFHN"),
        }
        if tok in real_class2_dr:
            b_gene, g2 = real_class2_dr[tok]
            b_tok = tok.split("/")[-1]
            if not b_tok.startswith("HLA-"):
                b_tok = f"HLA-{b_tok}"
            return _FakeEctodomain(
                allele=f"HLA-DRA*01:01/{b_tok}",
                mhc_class="II",
                species="Homo sapiens",
                species_category="human",
                groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFH",
                groove2=g2,
                alpha_entry=_FakeChainEntry(gene="DRA"),
                beta_entry=_FakeChainEntry(gene=b_gene),
            )
        if tok in {"HLA-E*01:01", "HLA-E*01:03"}:
            return _FakeEctodomain(
                allele=tok,
                mhc_class="I",
                species="Homo sapiens",
                species_category="human",
                groove1="G1E",
                groove2="G2E",
                alpha_entry=_FakeChainEntry(gene="E"),
            )
        return None

    def pseudoseq(self, token: str, kind: str) -> str:
        return "PSEUDO"


def _build_synthetic_sources(root: Path) -> dict[str, Path]:
    bundle = root / "bundle"
    bundle.mkdir(parents=True)

    # 1. samples.parquet (shared study PMID 990001 across bundle MS + qms + binding)
    pd.DataFrame(
        [
            {
                "sample_id": "s_hla_a02",
                "pmid": 990001,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "K562",
                "source_tissue": "bone marrow",
                "disease": "CML",
                "study_id": "study:990001",
                "line_key": "K562",
                "expression_parent_key": "K562",
                "instrument": "Orbitrap Exploris 480",
                "acquisition_mode": "DDA",
                "fragmentation": "HCD",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "MSFragger",
                "condition_knockout_genes": "",
                "condition_cytokines": "",
                "is_monoallelic": True,
                "has_predicted_restriction": False,
                "mhc_allele_set_completeness": "complete",
                "mhc_typing_resolution": "single_allele",
                "allele_pairing_status": "single_chain_class_i",
                "capture_locus": "HLA-I",
                "capture_clone": "W6/32",
                "fdr_tier": "strict_le_1pct",
                "fdr_level": "peptide",
                "src_cancer": True,
                "src_cell_line": True,
            },
            {
                "sample_id": "s_untyped",
                "pmid": 990002,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "cell_line_name": "PBMC",
                "source_tissue": "blood",
                "disease": "healthy",
                "study_id": "study:990002",
                "line_key": "",
                "expression_parent_key": "",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DDA-PASEF",
                "fragmentation": "CID",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "FragPipe",
                "condition_knockout_genes": "",
                "condition_cytokines": "IFNG",
                "is_monoallelic": False,
                "has_predicted_restriction": True,
                "mhc_allele_set_completeness": "untyped",
                "mhc_typing_resolution": "class_only",
                "allele_pairing_status": "untyped",
                "capture_locus": "",
                "capture_clone": "",
                "fdr_tier": "moderate_le_5pct",
                "fdr_level": "psm",
                "src_healthy_tissue": True,
                "src_ex_vivo": True,
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    # 2. mhc_ligand_ms_observations.parquet (includes "unidentified" source_organism bug test + PTM + untyped)
    pd.DataFrame(
        [
            {
                "sample_id": "s_hla_a02",
                "peptide": "SLYNTVATL",
                "peptide_modifications": "M:oxidation",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "unidentified",
                "pmid": 990001,
                "reference_year": 2022,
                "source": "iedb",
                "provenance_id": "prov_ms_1",
                "qualitative_measurement": "Positive",
                "ms_confidence_tier": "fdr_1pct",
                "ms_id_evidence": "msms",
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_psm_count": 12,
                "ms_qvalue": 0.002,
                "ms_pep": 0.001,
            },
            {
                "sample_id": "s_untyped",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "mhc_allele_set": "",
                "mhc_restriction": "HLA class I",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 990002,
                "reference_year": 2023,
                "source": "iedb",
                "provenance_id": "prov_ms_2",
                "qualitative_measurement": "Positive",
                "ms_confidence_tier": "fdr_1pct",
                "ms_id_evidence": "match_between_runs",
                "is_predicted_restriction": True,
                "is_potential_contaminant": True,
                "ms_psm_count": 5,
                "ms_qvalue": 0.005,
                "ms_pep": 0.004,
            },
        ]
    ).to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)

    # 3. bulk_proteomics.parquet (both peptide and protein granularity)
    pd.DataFrame(
        [
            {
                "granularity": "peptide",
                "source": "Bekker-Jensen_2017",
                "pmid": 28419853,
                "study_label": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa_trypsin",
                "perturbation": "",
                "peptide": "SLYNTVATL",
                "gene_symbol": "GAG1",
                "uniprot_acc": "P00001",
                "log2_intensity": 28.4,
                "n_replicates_detected": 3,
                "n_replicates_possible": 3,
                "instrument": "Q Exactive HF",
                "fragmentation": "HCD",
                "acquisition_mode": "DDA",
                "digestion_enzyme": "trypsin",
                "fractionation": "high_pH_RP",
                "n_fractions": 46,
            },
            {
                "granularity": "protein",
                "source": "CCLE_Nusinow_2020",
                "pmid": 31978347,
                "study_label": "CCLE_Nusinow_2020",
                "species": "Homo sapiens",
                "cell_line_name": "K562",
                "sample_label": "K562",
                "perturbation": "",
                "peptide": "",
                "gene_symbol": "GAG1",
                "uniprot_acc": "P00001",
                "log2_intensity": 14.2,
                "n_replicates_detected": None,
                "n_replicates_possible": None,
                "instrument": "Orbitrap Fusion",
                "fragmentation": "HCD",
                "acquisition_mode": "DDA",
                "digestion_enzyme": "trypsin",
                "fractionation": "",
                "n_fractions": None,
            },
        ]
    ).to_parquet(bundle / "bulk_proteomics.parquet", index=False)

    # 4. line_expression.parquet
    pd.DataFrame(
        [
            {
                "line_key": "K562",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "depmap_24q4",
                "gene_id": "ENSG00000000001",
                "gene_name": "GAG1",
                "transcript_id": "",
                "tpm": 15.0,
                "log2_tpm": 4.0,
            }
        ]
    ).to_parquet(bundle / "line_expression.parquet", index=False)

    # 5. binding.parquet (affinity + qualitative binding + stability + mutant construct + kim2014 overlap)
    pd.DataFrame(
        [
            {
                "peptide": "SLYNTVATL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "reported_mhc_construct": "",
                "is_mutant_mhc": False,
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 990001,
                "reference_year": 2014,
                "source": "kim2014",
                "provenance_id": "prov_b1",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 12.5,
                "qualitative_measurement": "Positive-High",
                "benchmark_partition": "kim2014_bd2013",
            },
            {
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "reported_mhc_construct": "",
                "is_mutant_mhc": False,
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 990003,
                "reference_year": 2018,
                "source": "iedb",
                "provenance_id": "prov_b2",
                "assay_method": "cellular MHC/direct/fluorescence",
                "response_measured": "qualitative binding",
                "measurement_units": "",
                "measurement_inequality": "",
                "quantitative_value": 20.0,
                "qualitative_measurement": "Positive",
                "benchmark_partition": "",
            },
            {
                "peptide": "NLVPMVATV",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "reported_mhc_construct": "HLA-A*02:01 Y84A mutant",
                "is_mutant_mhc": True,
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 990004,
                "reference_year": 2016,
                "source": "netmhcstabpan",
                "provenance_id": "prov_b3",
                "assay_method": "purified MHC/direct/scintillation",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 8.2,
                "qualitative_measurement": "Positive",
                "benchmark_partition": "",
            },
        ]
    ).to_parquet(bundle / "binding.parquet", index=False)

    # 6. quantitative_ms.parquet (multi-charge +2/+3 precursors, LoD, bulk pool, KO contrast, DIA-vs-DDA contrast)
    qms_path = root / "quantitative_ms.parquet"
    pd.DataFrame(
        [
            {
                "measurement_id": "q1",
                "dataset_id": "ds_qms_1",
                "pmid": 990001,
                "study_label": "Study_2024",
                "sample_id": "wt_r1",
                "sample_label": "K562_rep1",
                "condition_id": "WT",
                "control_condition_id": "",
                "biological_replicate": "1",
                "run_id": "run_dia_1",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "dia_lfq",
                "peptide": "SLYNTVATL",
                "peptide_proforma": "SLYNTVATL",
                "peptide_modifications_raw": "",
                "precursor_charge": "2",
                "quantitative_value": 1000.0,
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "linear",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "K562",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DIA-PASEF",
                "ion_mobility_mode": "TIMS",
                "n_supporting_psms": 15,
                "identification_qvalue": 0.001,
                "retention_time_min": 42.5,
                "ion_mobility_inv_k0": 0.91,
            },
            # Second charge state (+3) for same (sample_id, peptide_proforma) -> lower intensity => not primary
            {
                "measurement_id": "q2",
                "dataset_id": "ds_qms_1",
                "pmid": 990001,
                "study_label": "Study_2024",
                "sample_id": "wt_r1",
                "sample_label": "K562_rep1",
                "condition_id": "WT",
                "control_condition_id": "",
                "biological_replicate": "1",
                "run_id": "run_dia_1",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "dia_lfq",
                "peptide": "SLYNTVATL",
                "peptide_proforma": "SLYNTVATL",
                "peptide_modifications_raw": "",
                "precursor_charge": "3",
                "quantitative_value": 250.0,
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "linear",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "K562",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DIA-PASEF",
                "ion_mobility_mode": "TIMS",
                "n_supporting_psms": 4,
                "identification_qvalue": 0.004,
                "retention_time_min": 42.6,
                "ion_mobility_inv_k0": 0.74,
            },
            # Matched DDA run on same sample_label -> triggers dia_vs_dda contrast
            {
                "measurement_id": "q3",
                "dataset_id": "ds_qms_1",
                "pmid": 990001,
                "study_label": "Study_2024",
                "sample_id": "wt_r1_dda",
                "sample_label": "K562_rep1",
                "condition_id": "WT_DDA",
                "control_condition_id": "",
                "biological_replicate": "1",
                "run_id": "run_dda_1",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "dda_lfq",
                "peptide": "SLYNTVATL",
                "peptide_proforma": "SLYNTVATL",
                "peptide_modifications_raw": "",
                "precursor_charge": "2",
                "quantitative_value": 500.0,
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "linear",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "K562",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DDA-PASEF",
                "ion_mobility_mode": "TIMS",
                "n_supporting_psms": 8,
                "identification_qvalue": 0.002,
                "retention_time_min": 42.5,
                "ion_mobility_inv_k0": 0.91,
            },
            # ERAP1 KO arm -> triggers apc_perturbation contrast + missing below LoD check
            {
                "measurement_id": "q4",
                "dataset_id": "ds_qms_1",
                "pmid": 990001,
                "study_label": "Study_2024",
                "sample_id": "ko_r1",
                "sample_label": "K562_ERAP1KO_rep1",
                "condition_id": "ERAP1_KO",
                "control_condition_id": "WT",
                "biological_replicate": "1",
                "run_id": "run_dia_2",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "quantification_method": "dia_lfq",
                "peptide": "SLYNTVATL",
                "peptide_proforma": "SLYNTVATL",
                "peptide_modifications_raw": "",
                "precursor_charge": "2,3",  # multi-charge string -> None int8
                "quantitative_value": 250.0,
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "linear",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "K562",
                "perturbation_target": "ERAP1",
                "perturbation_mode": "knockout",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DIA-PASEF",
                "ion_mobility_mode": "TIMS",
                "n_supporting_psms": 3,
                "identification_qvalue": 0.01,
                "retention_time_min": 42.5,
                "ion_mobility_inv_k0": 0.91,
            },
            # Bulk matched proteomics pool -> routed to bulk_ms_peptides with mhc_ids=[]
            {
                "measurement_id": "q5",
                "dataset_id": "ds_qms_1",
                "pmid": 990001,
                "study_label": "Study_2024",
                "sample_id": "bulk_r1",
                "sample_label": "K562_bulk",
                "condition_id": "WT",
                "control_condition_id": "",
                "biological_replicate": "1",
                "run_id": "run_bulk_1",
                "organism_name": "Homo sapiens",
                "mhc_class": "",
                "mhc_allele_set": "HLA-A*02:01",  # must be stripped to [] on bulk_ms_peptides!
                "measured_pool": "matched_bulk_proteomics",
                "quantification_method": "dia_lfq",
                "peptide": "GILGFVFTL",
                "peptide_proforma": "GILGFVFTL",
                "peptide_modifications_raw": "",
                "precursor_charge": "2",
                "quantitative_value": None,
                "value_status": "missing",
                "measurement_unit": "peak_area",
                "quantity_scale": "linear",
                "lod_value": 5.0,
                "lod_basis": "empirical_run_min",
                "source_organism": "Homo sapiens",
                "mhc_species": "",
                "cell_line_name": "K562",
                "instrument": "timsTOF Pro",
                "acquisition_mode": "DIA-PASEF",
                "ion_mobility_mode": "TIMS",
                "n_supporting_psms": None,
                "identification_qvalue": None,
                "retention_time_min": None,
                "ion_mobility_inv_k0": None,
            },
        ]
    ).to_parquet(qms_path, index=False)

    # 7. processing_assays.parquet (yeast display + synthetic MS + proteasome + NK + DM contrast)
    pa_path = root / "processing_assays.parquet"
    pd.DataFrame(
        [
            {
                "assay_record_id": "pa_yd_neg",
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "pmid": 32100001,
                "study_label": "Rappazzo_2020",
                "processing_pathway": "purified_mhc_binding",
                "mhc_class": "II",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "contrast_group_id": "cg_dm_1",
                "arm_id": "minus_dm",
                "control_arm_id": "",
                "peptide": "PKYVKQNTLKLAT",
                "endpoint": "yeast_display_mhc_binding",
                "quant_value": 1.0,
                "quant_unit": "enrichment",
                "qualifier": "=",
                "value_status": "observed",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
            },
            {
                "assay_record_id": "pa_yd_pos",
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "pmid": 32100001,
                "study_label": "Rappazzo_2020",
                "processing_pathway": "purified_mhc_binding",
                "mhc_class": "II",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "contrast_group_id": "cg_dm_1",
                "arm_id": "plus_dm",
                "control_arm_id": "minus_dm",
                "perturbation_target": "HLA-DM",
                "peptide": "PKYVKQNTLKLAT",
                "endpoint": "yeast_display_mhc_binding",
                "quant_value": 4.0,
                "quant_unit": "enrichment",
                "qualifier": "=",
                "value_status": "observed",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
            },
            {
                "assay_record_id": "pa_prot_1",
                "dataset_id": "soh_2024_proteasome",
                "pmid": 38000001,
                "study_label": "Soh_2024",
                "processing_pathway": "cell_free_proteasome_digest",
                "mhc_class": "",
                "mhc_allele_set": "",
                "peptide": "SLYNTVATL",
                "precursor_sequence": "AAASLYNTVATLKKK",
                "substrate_sequence": "MMMMAAASLYNTVATLKKKWWWW",
                "substrate_id": "sub_gag",
                "start_pos": 7,
                "temperature_c": 37.0,
                "ph": 7.4,
                "incubation_time_min": 60.0,
                "endpoint": "proteasome_cleavage",
                "quant_value": 0.42,
                "quant_unit": "fraction",
                "qualifier": "=",
                "value_status": "observed",
                "source_organism": "Homo sapiens",
            },
            {
                "assay_record_id": "pa_synth_1",
                "dataset_id": "synth_lib_2024",
                "pmid": 38000002,
                "study_label": "Synth_2024",
                "processing_pathway": "synthetic_ms_library",
                "mhc_class": "",
                "mhc_allele_set": "",
                "peptide": "NLVPMVATV",
                "endpoint": "synthetic_ms1_response",
                "quant_value": 9999.0,
                "quant_unit": "arbitrary_intensity",
                "qualifier": "=",
                "value_status": "observed",
                "source_organism": "Homo sapiens",
            },
            {
                "assay_record_id": "pa_nk_1",
                "dataset_id": "hla_e_nkg2a_2023",
                "pmid": 37000001,
                "study_label": "NKG2A_2023",
                "processing_pathway": "innate_receptor_binding",
                "effector_receptor_family": "nkg2a_cd94",
                "effector_receptor_name": "NKG2A/CD94",
                "coreceptor": "NKG2A_CD94",
                "receptor_gene": "KLRC1",
                "mhc_class": "non-classical",
                "mhc_allele_set": "HLA-E*01:03",
                "peptide": "VMAPRTLVL",
                "endpoint": "nkg2_cd94_binding",
                "quant_value": 0.88,
                "quant_unit": "binding_score",
                "qualifier": "=",
                "value_status": "observed",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
            },
        ]
    ).to_parquet(pa_path, index=False)

    # 8. tcell_immunogenicity/training.parquet
    tcell_path = root / "training.parquet"
    pd.DataFrame(
        [
            {
                "example_id": "tc_1",
                "target_value": True,
                "peptide": "SLYNTVATL",
                "wt_peptide": "SLFNTVATL",
                "epitope_source_organism": "Homo sapiens",
                "assay_family": "elispot",
                "immunogenicity_modality": "ifng_elispot",
                "assay_method": "ELISPOT",
                "response_measured": "IFNg release",
                "antigen_delivery_mode": "synthetic_peptide",
                "antigen_origin": "neoantigen",
                "in_vivo_exposure": "vaccination",
                "apc_context": "pbmc",
                "effector_tcr_name": "TCR-SL9",
                "effector_receptor_family": "tcr",
                "coreceptor": "CD8",
                "receptor_gene": "TRAV12-2",
                "mhc_allele": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "reported_mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "host_mhc_genotype": "HLA-A*02:01;HLA-B*07:02",
                "n_subjects_tested": 10,
                "n_subjects_positive": 7,
                "source_assay_id": "iedb_tc_100",
                "source_dataset": "cedar",
                "reference_pmid": "990005",
                "study_group_id": "pmid:990005",
            }
        ]
    ).to_parquet(tcell_path, index=False)

    return {
        "bundle_dir": bundle,
        "qms_path": qms_path,
        "pa_path": pa_path,
        "tcell_path": tcell_path,
    }


def test_build_v2_release_end_to_end(tmp_path: Path) -> None:
    src = _build_synthetic_sources(tmp_path / "inputs")
    out_dir = tmp_path / "release_v15"

    prot_sources = [
        ProteomeSourceSpec(
            release_tag="ensembl_112",
            species="Homo sapiens",
            kind="records",
            records=(
                ProteinRecord(
                    accession="ENSP000001",
                    sequence="MKKKSLYNTVATLRRRGILGFVFTLGGG",
                    gene_id="ENSG00000000001",
                    gene_name="GAG1",
                    gene_biotype="protein_coding",
                    transcript_id="ENST000001",
                    is_canonical_transcript=True,
                ),
            ),
            is_default_background=True,
            priority=0,
        ),
        ProteomeSourceSpec(
            release_tag="processing_assay_substrate",
            species="Homo sapiens",
            kind="records",
            records=(
                ProteinRecord(
                    accession="sub_gag",
                    sequence="MMMMAAASLYNTVATLKKKWWWW",
                ),
            ),
            is_default_background=False,
            priority=20,
        ),
    ]

    manifest = build_v2_release(
        out_dir,
        bundle_dir=src["bundle_dir"],
        quantitative_ms_path=src["qms_path"],
        processing_assays_path=src["pa_path"],
        tcell_path=src["tcell_path"],
        proteome_sources=prot_sources,
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )

    for tbl_name in (*DIMENSION_TABLES, *FACT_TABLES):
        assert (out_dir / tbl_name).is_file()
        assert tbl_name in manifest["files"]

    # Strict SHA-256 + schema + FK verification
    ver = verify_release_dir(out_dir, check_hashes=True, check_foreign_keys=True)
    assert ver["verified_hashes"] is True
    assert ver["verified_foreign_keys"] is True

    rel = hitlist.open_release(out_dir, verify_hashes=True)

    # 1. mhc.parquet resolved Class I, Class II, nonclassical HLA-E, AND distinct Y84A mutant
    mhc_alleles = set(rel.mhc.column("canonical_allele").to_pylist())
    assert "HLA-A*02:01" in mhc_alleles
    assert "HLA-A*02:01 Y84A mutant" in mhc_alleles
    assert "HLA-DRA*01:01/DRB1*01:01" in mhc_alleles
    assert "HLA-E*01:03" in mhc_alleles

    # 2. "unidentified" source_organism fallback recovered SLYNTVATL -> ENSP000001!
    mapped_peps = set(rel.peptide_mappings.column("peptide").to_pylist())
    assert "SLYNTVATL" in mapped_peps
    assert "GILGFVFTL" in mapped_peps

    # 3. expression.parquet unified RNA TPM + protein-level bulk proteomics
    expr_mods = set(rel.expression.column("modality").to_pylist())
    assert expr_mods == {"rna_gene", "bulk_protein"}

    # 4. mhc_ms_peptides: 2 bundle rows (incl. untyped!) + 4 MHC qms rows = 6 rows
    mhc_ms = rel.mhc_ms_peptides()
    assert mhc_ms.num_rows == 6
    # Multi-charge +2/+3 on same (sample_id, peptide_proforma): primary_precursors_only drops +3!
    prim = rel.mhc_ms_peptides(primary_precursors_only=True)
    assert prim.num_rows == 5
    # Multi-charge string "2,3" parsed safely as null int8
    charges = mhc_ms.column("precursor_charge").to_pylist()
    assert 2 in charges and 3 in charges
    # ProForma 2.0 normalization ran on bundle MS PTM row
    assert any(pf for pf in mhc_ms.column("peptide_proforma").to_pylist() if pf != "")
    # Training-set overlap propagated from kim2014 in binding.parquet (fallback when raw file absent)
    flags_sl9 = [
        fl
        for pep, fl in zip(
            mhc_ms.column("peptide").to_pylist(),
            mhc_ms.column("training_set_overlap").to_pylist(),
            strict=True,
        )
        if pep == "SLYNTVATL"
    ]
    assert all("kim2014" in fl for fl in flags_sl9)

    # 5. bulk_ms_peptides: 1 bulk_proteomics peptide + 1 qms bulk + 1 synthetic MS = 3 rows, all mhc_ids=[]
    bulk_ms = rel.bulk_ms_peptides()
    assert bulk_ms.num_rows == 3
    assert all(m == [] for m in bulk_ms.column("mhc_ids").to_pylist())
    assert rel.all_ms_peptides().num_rows == 9

    # 6. pmhc_assays: 3 binding rows (affinity + qual + stability mutant) + 2 yeast display = 5 rows
    pmhc = rel.pmhc_assays()
    assert pmhc.num_rows == 5
    eps = set(pmhc.column("endpoint").to_pylist())
    assert {"ic50", "qualitative_binding", "t_half", "yeast_display_mhc_binding"} <= eps
    assert all(" " not in ep for ep in eps)

    # 7. processing_assays: 1 proteasome row with resolved non-null substrate_protein_id FK
    proc = rel.processing_assays()
    assert proc.num_rows == 1
    assert proc.column("processing_stage").to_pylist() == ["proteasome"]
    assert proc.column("substrate_protein_id").to_pylist()[0] is not None

    # 8. receptor_assays: 1 T-cell row + 1 NK/NKG2A row = 2 rows
    rec = rel.receptor_assays()
    assert rec.num_rows == 2
    assert set(rec.column("receptor_family").to_pylist()) == {"tcr", "nkg2a_cd94"}
    # Primary NK receptors must never leak into MHC coreceptor (CD8/CD4 only, #1786).
    rec_by_fam = {r["receptor_family"]: r for r in rec.to_pylist()}
    assert rec_by_fam["nkg2a_cd94"]["coreceptor"] == ""
    assert rec_by_fam["nkg2a_cd94"]["receptor_gene"] == "KLRC1"
    assert rec_by_fam["tcr"]["coreceptor"] == "CD8"

    # 9. paired_comparisons: ERAP1 KO (apc_perturbation) + DIA-vs-DDA + HLA-DM (dm_editing) = 3 pairs
    ctrs = rel.paired_comparisons()
    assert ctrs.num_rows == 3
    assert set(ctrs.column("comparison_type").to_pylist()) == {
        "apc_perturbation",
        "dia_vs_dda",
        "dm_editing",
    }

    # 10. Zero split leakage across modalities sharing PMID 990001
    s_df = rel.samples.to_pandas()
    p990001_splits = set(s_df.loc[s_df["pmid"] == 990001, "split"].tolist())
    assert len(p990001_splits) == 1

    # 11. Fast embargo filtering excludes PMID 990001 cleanly
    keep_sids = rel.filter_sample_ids(exclude_pmids=[990001])
    filtered_ms = rel.mhc_ms_peptides(sample_ids=keep_sids)
    assert filtered_ms.num_rows == 1  # only PMID 990002 untyped MS row remains!

    # 12. resolve_effective_mhc_ids resolves null overrides from samples.mhc_ids
    eff = rel.resolve_effective_mhc_ids(mhc_ms).to_pylist()
    assert len(eff) == 6
    assert len(eff[0]) == 1  # inherited HLA-A*02:01 from sample s_hla_a02!

    # 13. #1773 metadata columns propagated cleanly from bundle samples + MS observations
    mono_sids = rel.filter_sample_ids(monoallelic_only=True).to_pylist()
    assert len(mono_sids) == 1
    s0 = s_df[s_df["sample_id"] == mono_sids[0]].iloc[0]
    assert s0["mhc_allele_set_completeness"] == "complete"
    assert s0["capture_clone"] == "W6/32"
    assert s0["fdr_tier"] == "strict_le_1pct"
    assert set(s0["specimen_context"]) == {"cancer", "cell_line"}

    clean_ms = rel.mhc_ms_peptides(
        detected_only=True,
        exclude_predicted_restriction=True,
        exclude_contaminants=True,
    )
    assert clean_ms.num_rows == 5  # excluded the predicted + contaminant row from s_untyped
    assert "mbr_transfer" in set(mhc_ms.column("ms_id_evidence").to_pylist())


def test_build_v2_release_empty_inputs(tmp_path: Path) -> None:
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    out_dir = tmp_path / "empty_release"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=empty_bundle,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert manifest["files"]["mhc_ms_peptides.parquet"]["n_rows"] == 0
    assert pq.ParquetFile(out_dir / "samples.parquet").metadata.num_rows == 0


def test_cli_build_release_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hitlist import cli

    src = _build_synthetic_sources(tmp_path / "cli_in")
    out_dir = tmp_path / "cli_out"

    # Inject fake MHC catalog & empty proteome sources so CLI runs offline in <0.5s.
    import hitlist.release.collate as collate_mod

    orig_build = collate_mod.build_release
    called = False

    def _patched_build(*args, **kwargs):
        nonlocal called
        called = True
        kwargs["mhc_catalog"] = _FakeMhcCatalog()
        kwargs["proteome_sources"] = []
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(collate_mod, "build_release", _patched_build)
    monkeypatch.setattr(collate_mod, "build_v2_release", _patched_build)
    monkeypatch.setattr(
        "sys.argv",
        [
            "hitlist",
            "build",
            "release",
            "--output-dir",
            str(out_dir),
            "--bundle-dir",
            str(src["bundle_dir"]),
            "--quantitative-ms-path",
            str(src["qms_path"]),
            "--processing-assays-path",
            str(src["pa_path"]),
            "--tcell-path",
            str(src["tcell_path"]),
        ],
    )
    cli.main()
    assert called
    assert (out_dir / "manifest.json").is_file()
    verify_release_dir(out_dir, check_hashes=True, check_foreign_keys=True)


def test_paired_comparisons_projection_with_sample_ids_1749(tmp_path: Path) -> None:
    """#1749: projecting non-ID columns on paired_comparisons.parquet preserves sample_id_{a,b} filtering."""
    src = _build_synthetic_sources(tmp_path / "in_1749")
    out_dir = tmp_path / "rel_1749"
    build_v2_release(
        out_dir,
        bundle_dir=src["bundle_dir"],
        quantitative_ms_path=src["qms_path"],
        processing_assays_path=src["pa_path"],
        tcell_path=src["tcell_path"],
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir)
    all_c = rel.paired_comparisons()
    assert all_c.num_rows >= 2
    first_pair = [
        int(all_c.column("sample_id_a")[0].as_py()),
        int(all_c.column("sample_id_b")[0].as_py()),
    ]
    projected = rel.paired_comparisons(
        sample_ids=first_pair, columns=["comparison_type", "delta_value"]
    )
    assert projected.column_names == ["comparison_type", "delta_value"]
    assert projected.num_rows >= 1


def test_filter_sample_ids_max_reference_year_preserves_nulls_1750(tmp_path: Path) -> None:
    """#1750: max_reference_year keeps samples with null reference_year instead of dropping them."""
    src = _build_synthetic_sources(tmp_path / "in_1750")
    out_dir = tmp_path / "rel_1750"
    build_v2_release(
        out_dir,
        bundle_dir=src["bundle_dir"],
        quantitative_ms_path=src["qms_path"],
        processing_assays_path=src["pa_path"],
        tcell_path=src["tcell_path"],
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir)
    s_df = rel.samples.to_pandas()
    assert s_df["reference_year"].isna().any()
    expected_ids = set(
        s_df.loc[s_df["reference_year"].isna() | (s_df["reference_year"] <= 2022), "sample_id"]
        .astype(int)
        .tolist()
    )
    got_ids = set(rel.filter_sample_ids(max_reference_year=2022).to_pylist())
    assert got_ids == expected_ids


def test_write_release_rejects_bad_prewritten_path(tmp_path: Path) -> None:
    """Pre-written Parquet Path inputs must be regular files matching the canonical schema."""
    import pyarrow as pa

    from hitlist.v2 import write_release

    bad_file = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"wrong_col": [1]}), bad_file)
    with pytest.raises(ValueError, match="does not match canonical schema"):
        write_release(tmp_path / "rel_bad", {"mhc_ms_peptides.parquet": bad_file}, verify=False)

    link_path = tmp_path / "link.parquet"
    link_path.symlink_to(bad_file)
    with pytest.raises(ValueError, match="must be a regular file"):
        write_release(tmp_path / "rel_link", {"mhc_ms_peptides.parquet": link_path}, verify=False)


def test_v2_metadata_filters_and_invariants_1773(tmp_path: Path) -> None:
    """#1773: sample/row metadata convenience filters & SCHEMA_VERSION=3 verifier invariants."""
    import pyarrow as pa

    from hitlist.v2 import write_release
    from tests.test_v2_phase1 import _sample_v2_tables

    root = tmp_path / "release_1773"
    tables = _sample_v2_tables()

    s = tables["samples.parquet"]
    s = s.set_column(
        s.schema.get_field_index("is_monoallelic"),
        "is_monoallelic",
        pa.array([True, False, False, False], type=pa.bool_()),
    )
    s = s.set_column(
        s.schema.get_field_index("has_predicted_restriction"),
        "has_predicted_restriction",
        pa.array([False, True, False, False], type=pa.bool_()),
    )
    s = s.set_column(
        s.schema.get_field_index("mhc_allele_set_completeness"),
        "mhc_allele_set_completeness",
        pa.array(["complete", "partial_subset", "untyped", "complete"], type=pa.string()),
    )
    s = s.set_column(
        s.schema.get_field_index("fdr_tier"),
        "fdr_tier",
        pa.array(["strict_le_1pct", "loose_gt_5pct", "strict_le_1pct", ""], type=pa.string()),
    )
    tables["samples.parquet"] = s

    f = tables["mhc_ms_peptides.parquet"]
    f = f.set_column(
        f.schema.get_field_index("detected"),
        "detected",
        pa.array([True, True, False], type=pa.bool_()),
    )
    f = f.set_column(
        f.schema.get_field_index("is_predicted_restriction"),
        "is_predicted_restriction",
        pa.array([False, False, True], type=pa.bool_()),
    )
    f = f.set_column(
        f.schema.get_field_index("is_potential_contaminant"),
        "is_potential_contaminant",
        pa.array([False, True, False], type=pa.bool_()),
    )
    f = f.set_column(
        f.schema.get_field_index("ms_id_evidence"),
        "ms_id_evidence",
        pa.array(["msms_direct", "mbr_transfer", "unobserved"], type=pa.string()),
    )
    tables["mhc_ms_peptides.parquet"] = f

    write_release(root, tables)
    rel = hitlist.open_release(root, verify_hashes=True)

    assert rel.filter_sample_ids(monoallelic_only=True).to_pylist() == [0]
    assert rel.filter_sample_ids(exclude_predicted_restriction=True).to_pylist() == [0, 2, 3]
    assert rel.filter_sample_ids(allele_set_completeness=["complete"]).to_pylist() == [0, 3]
    assert rel.filter_sample_ids(fdr_tiers=["strict_le_1pct"]).to_pylist() == [0, 2]

    assert rel.mhc_ms_peptides(detected_only=True, columns=["obs_id"])["obs_id"].to_pylist() == [
        100,
        101,
    ]
    assert rel.mhc_ms_peptides(
        detected_only=True,
        exclude_predicted_restriction=True,
        exclude_contaminants=True,
        columns=["obs_id", "ms_id_evidence"],
    ).to_pylist() == [{"obs_id": 100, "ms_id_evidence": "msms_direct"}]

    bad_s = s.set_column(
        s.schema.get_field_index("mhc_allele_set_completeness"),
        "mhc_allele_set_completeness",
        pa.array(["bogus_value", "complete", "untyped", "complete"], type=pa.string()),
    )
    bad_tables = dict(tables)
    bad_tables["samples.parquet"] = bad_s
    with pytest.raises(ValueError, match="mhc_allele_set_completeness"):
        write_release(tmp_path / "bad_comp", bad_tables)

    bad_bulk = tables["bulk_ms_peptides.parquet"]
    bad_bulk = bad_bulk.set_column(
        bad_bulk.schema.get_field_index("is_predicted_restriction"),
        "is_predicted_restriction",
        pa.array([True], type=pa.bool_()),
    )
    bad_bulk_tables = dict(tables)
    bad_bulk_tables["bulk_ms_peptides.parquet"] = bad_bulk
    with pytest.raises(ValueError, match=r"bulk_ms_peptides\.parquet: is_predicted_restriction"):
        write_release(tmp_path / "bad_bulk_pred", bad_bulk_tables)


def test_qms_technical_replicate_separates_sample_ids_1773(tmp_path: Path) -> None:
    """#1773: distinct technical_replicate injections get distinct sample_ids when run_id is blank."""
    qms_path = tmp_path / "qms_tech.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "ds_tech_rep",
                "study_label": "TechRep2024",
                "pmid": 990099,
                "reference_year": 2024,
                "species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_alleles": "HLA-A*02:01",
                "measured_pool": "mhc_elution",
                "peptide": "SLYNTVATL",
                "condition_id": "wt",
                "biological_replicate": "rep1",
                "technical_replicate": "inj1",
                "run_id": "",
                "value": 1000.0,
                "unit": "arbitrary_intensity",
                "quantity_scale": "linear",
                "is_observed": True,
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "acquisition_mode": "DDA",
            },
            {
                "dataset_id": "ds_tech_rep",
                "study_label": "TechRep2024",
                "pmid": 990099,
                "reference_year": 2024,
                "species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_alleles": "HLA-A*02:01",
                "measured_pool": "mhc_elution",
                "peptide": "SLYNTVATL",
                "condition_id": "wt",
                "biological_replicate": "rep1",
                "technical_replicate": "inj2",
                "run_id": "",
                "value": None,
                "unit": "arbitrary_intensity",
                "quantity_scale": "linear",
                "is_observed": False,
                "lod_value": 25.0,
                "lod_basis": "empirical_run_min",
                "acquisition_mode": "DDA",
            },
        ]
    ).to_parquet(qms_path, index=False)

    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    out_dir = tmp_path / "rel_tech"
    build_v2_release(
        out_dir,
        bundle_dir=empty_bundle,
        quantitative_ms_path=qms_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    ms = rel.mhc_ms_peptides()
    assert ms.num_rows == 2
    assert len(set(ms.column("sample_id").to_pylist())) == 2
    assert set(ms.column("lod_value").to_pylist()) == {10.0, 25.0}


def test_v2_alkylation_tcell_pmid_and_contrast_censoring_1757_1771(tmp_path: Path) -> None:
    """#1757 & #1771 in Hitlist v2 (SCHEMA_VERSION=4): strict PMIDs, unalkylated, T-cell delivery/class, censored contrasts."""
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()

    # 1. Malformed PMID ("5.6") rejected in build_v2_release (#1757)
    bad_qms = tmp_path / "bad_pmid_qms.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "ds_bad",
                "pmid": "5.6",
                "peptide": "SLYNTVATL",
                "measured_pool": "mhc_elution",
            }
        ]
    ).to_parquet(bad_qms, index=False)
    with pytest.raises(ValueError, match="Invalid PMID"):
        build_v2_release(
            tmp_path / "rel_bad_pmid",
            bundle_dir=empty_bundle,
            quantitative_ms_path=bad_qms,
            proteome_sources=[],
            mhc_catalog=_FakeMhcCatalog(),
            verify=True,
            verbose=False,
        )

    # 2. Unalkylated qMS + left/right-censored KO contrasts + preformed_pmhc_multimer T-cell (#1771)
    qms_path = tmp_path / "qms_1771.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "ds_ko",
                "study_label": "KO2024",
                "pmid": 990177,
                "reference_year": 2024,
                "species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_alleles": "HLA-A*02:01",
                "measured_pool": "mhc_elution",
                "peptide": "SLYNTVATL",
                "condition_id": "wt",
                "control_condition_id": "",
                "biological_replicate": "rep1",
                "quantitative_value": 1000.0,
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
                "value_status": "observed",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "acquisition_mode": "DDA",
                "alkylation_state": "unalkylated",
            },
            {
                "dataset_id": "ds_ko",
                "study_label": "KO2024",
                "pmid": 990177,
                "reference_year": 2024,
                "species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_alleles": "HLA-A*02:01",
                "measured_pool": "mhc_elution",
                "peptide": "SLYNTVATL",
                "condition_id": "b2m_ko",
                "control_condition_id": "wt",
                "biological_replicate": "rep1",
                "quantitative_value": None,
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
                "value_status": "missing",
                "lod_value": 10.0,
                "lod_basis": "empirical_run_min",
                "acquisition_mode": "DDA",
                "alkylation_state": "unalkylated",
            },
        ]
    ).to_parquet(qms_path, index=False)

    tcell_path = tmp_path / "tcell_1771.parquet"
    pd.DataFrame(
        [
            {
                "example_id": "tc_multimer",
                "peptide": "SLYNTVATL",
                "target_value": True,
                "antigen_delivery": "preformed_pmhc_multimer",
                "antigen_delivery_mode": "exogenous_peptide",
                "reported_mhc_class": "",
                "coreceptor": "CD8",
                "reference_pmid": "990178",
                "reference_year": 2024,
                "is_predicted_restriction": False,
            },
            {
                "example_id": "tc_cd4_pred",
                "peptide": "GILGFVFTL",
                "target_value": False,
                "antigen_delivery": "exogenous_peptide",
                "antigen_delivery_mode": "exogenous_peptide",
                "reported_mhc_class": "",
                "coreceptor": "CD4",
                "reference_pmid": "990179",
                "source_dataset": "IMPROVE_2024",
                "is_predicted_restriction": True,
            },
        ]
    ).to_parquet(tcell_path, index=False)

    out_dir = tmp_path / "rel_1771"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=empty_bundle,
        quantitative_ms_path=qms_path,
        tcell_path=tcell_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert manifest["schema_version"] == 13
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    s_df = rel.samples.to_pandas()
    qms_s = s_df[s_df["dataset_id"] == "ds_ko"]
    assert set(qms_s["ms_alkylation_state"].tolist()) == {"unalkylated"}

    tc_s = s_df[s_df["dataset_id"].isin(["iedb_tcell", "IMPROVE_2024"])]
    assert set(tc_s["processing_pathway"].tolist()) == {
        "preformed_pmhc",
        "exogenous_peptide_loading",
    }
    assert "preformed_pmhc_multimer" in set(tc_s["delivery_mode"].tolist())
    assert set(tc_s["mhc_class"].tolist()) == {"I", "II"}
    assert set(tc_s["has_predicted_restriction"].tolist()) == {False, True}
    assert set(tc_s["fdr_tier"].tolist()) == {""}
    assert set(tc_s["fdr_level"].tolist()) == {""}
    # #1780: explicit reference_year and source_dataset fallback year both propagate to samples.
    assert set(tc_s["reference_year"].dropna().astype(int).tolist()) == {2024}
    assert tc_s["reference_year"].isna().sum() == 0

    (ctr,) = rel.paired_comparisons().to_pylist()
    assert ctr["fc_censor_status"] == "left_censored"
    assert ctr["delta_unit"] == "presence_delta"
    assert ctr["target_log2_fc"] == pytest.approx(-6.643856, rel=1e-4)


def test_v2_expression_coverage_provenance_and_bulk_normalization_1778(tmp_path: Path) -> None:
    """#1778 Phase 1: expression resolution, bulk normalization/filtering, IFNg demotion & safety guards."""
    bundle = tmp_path / "bundle_1778"
    bundle.mkdir()

    # 1. line_expression.parquet with DepMap RNA + packaged/study RNA priority + GTEx Whole Blood
    pd.DataFrame(
        [
            {
                "line_key": "JURKAT",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 20.0,
                "log2_tpm": 4.39,
            },
            {
                "line_key": "K562",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 15.0,
                "log2_tpm": 4.0,
            },
            {
                "line_key": "K562",
                "granularity": "gene",
                "backend": "study_rnaseq",
                "source_id": "study_k562",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 18.0,
                "log2_tpm": 4.25,
            },
            {
                "line_key": "GTEx:Whole Blood",
                "granularity": "gene",
                "backend": "gtex_rnaseq",
                "source_id": "GTEx_v8_tissue_median_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 12.0,
                "log2_tpm": 3.7,
            },
        ]
    ).to_parquet(bundle / "line_expression.parquet", index=False)

    # 2. bulk_proteomics.parquet: unnormalized names (Jurkat, MDA-MB-231, THP-1) + non-human & perturbed excluded
    pd.DataFrame(
        [
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "pmid": 28601559,
                "study_label": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "Jurkat",
                "sample_label": "Jurkat",
                "perturbation": "",
                "peptide": "",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 25.0,
            },
            {
                "granularity": "protein",
                "source": "CCLE_Nusinow_2020",
                "pmid": 31978347,
                "study_label": "CCLE_Nusinow_2020",
                "species": "Homo sapiens",
                "cell_line_name": "MDA-MB-231",
                "sample_label": "MDA-MB-231",
                "perturbation": "none",
                "peptide": "",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 22.0,
            },
            {
                "granularity": "protein",
                "source": "CCLE_Nusinow_2020",
                "pmid": 31978347,
                "study_label": "CCLE_Nusinow_2020",
                "species": "Homo sapiens",
                "cell_line_name": "THP-1",
                "sample_label": "THP-1",
                "perturbation": "untreated",
                "peptide": "",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 21.0,
            },
            {
                "granularity": "protein",
                "source": "NonHuman_2024",
                "pmid": 39000001,
                "study_label": "NonHuman_2024",
                "species": "Mus musculus",
                "cell_line_name": "EL4",
                "sample_label": "EL4",
                "perturbation": "",
                "peptide": "",
                "gene_symbol": "Trp53",
                "uniprot_acc": "P02340",
                "log2_intensity": 19.0,
            },
            {
                "granularity": "protein",
                "source": "Perturbed_2024",
                "pmid": 39000002,
                "study_label": "Perturbed_2024",
                "species": "Homo sapiens",
                "cell_line_name": "A375",
                "sample_label": "A375_IFNG",
                "perturbation": "IFNG",
                "peptide": "",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 24.0,
            },
            {
                "granularity": "peptide",
                "source": "Bekker-Jensen_2017",
                "pmid": 28601559,
                "study_label": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "MDA-MB-231",
                "sample_label": "MDA-MB-231",
                "perturbation": "untreated",
                "peptide": "SLYNTVATL",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 26.0,
            },
        ]
    ).to_parquet(bundle / "bulk_proteomics.parquet", index=False)

    # 3. Bundle MS samples: IFNg-stimulated K562 (demotes 1->2), unlinked blood (recovers GTEx Tier 5),
    #    THP-1 with source_tissue="blood" (exact bulk_protein Tier 1 beats GTEx Tier 5), and Tier-0 study RNA.
    pd.DataFrame(
        [
            {
                "sample_id": "s_k562_ifng",
                "pmid": 991001,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "K562",
                "source_tissue": "bone marrow",
                "line_key": "K562",
                "expression_match_tier": 1,
                "expression_backend": "depmap_rna",
                "condition_cytokines": "IFNG",
            },
            {
                "sample_id": "s_k562_tier0",
                "pmid": 991002,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "K562",
                "source_tissue": "bone marrow",
                "line_key": "K562",
                "expression_match_tier": 0,
                "expression_backend": "study_rnaseq",
                "condition_cytokines": "IFNG",
            },
            {
                "sample_id": "s_blood_unlinked",
                "pmid": 991003,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "",
                "source_tissue": "blood",
                "line_key": "",
                "expression_parent_key": "",
                "condition_cytokines": "",
            },
            {
                "sample_id": "s_thp1_bulk_beats_gtex",
                "pmid": 991004,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "THP-1",
                "source_tissue": "blood",
                "line_key": "",
                "expression_parent_key": "",
                "condition_cytokines": "",
            },
            {
                "sample_id": "s_mouse_blood",
                "pmid": 991005,
                "source": "iedb",
                "mhc_species": "Mus musculus",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "cell_line_name": "",
                "source_tissue": "blood",
                "line_key": "",
                "expression_parent_key": "",
                "condition_cytokines": "",
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    # 4. quantitative_ms.parquet: human Jurkat (Tier 1 RNA), Jurkat KO (Tier 2 RNA),
    #    synthetic_ms_library (Tier 6), and mouse sample (Tier 6).
    qms_path = tmp_path / "qms_1778.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "ds_jurkat",
                "pmid": 991010,
                "species": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "peptide": "SLYNTVATL",
                "cell_line_name": "Jurkat",
                "sample_label": "Jurkat_WT",
                "condition_id": "wt",
                "perturbation_mode": "baseline",
                "quantitative_value": 100.0,
                "value_status": "observed",
            },
            {
                "dataset_id": "ds_jurkat",
                "pmid": 991010,
                "species": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "peptide": "SLYNTVATL",
                "cell_line_name": "Jurkat",
                "sample_label": "Jurkat_KO",
                "condition_id": "erap1_ko",
                "perturbation_target": "ERAP1",
                "perturbation_mode": "knockout",
                "quantitative_value": 50.0,
                "value_status": "observed",
            },
            {
                "dataset_id": "ds_synth",
                "pmid": 991011,
                "species": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "",
                "mhc_allele_set": "",
                "measured_pool": "matched_bulk_proteomics",
                "processing_pathway": "synthetic_ms_library",
                "peptide": "SLYNTVATL",
                "cell_line_name": "Jurkat",
                "sample_label": "Jurkat_synth",
                "condition_id": "synth",
                "quantitative_value": 500.0,
                "value_status": "observed",
            },
            {
                "dataset_id": "ds_mouse",
                "pmid": 991012,
                "species": "Mus musculus",
                "mhc_species": "Mus musculus",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "measured_pool": "hla_class_i_elution",
                "peptide": "SLYNTVATL",
                "cell_line_name": "EL4",
                "source_tissue": "blood",
                "sample_label": "EL4_wt",
                "condition_id": "wt",
                "quantitative_value": 200.0,
                "value_status": "observed",
            },
        ]
    ).to_parquet(qms_path, index=False)

    out_dir = tmp_path / "rel_1778"
    build_v2_release(
        out_dir,
        bundle_dir=bundle,
        quantitative_ms_path=qms_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)

    # Normalized human baseline bulk_protein profiles only (EL4 mouse & A375 IFNG excluded!).
    bulk_expr_profiles = {
        row["expression_profile_id"]
        for row in rel.expression.to_pylist()
        if row["modality"] == "bulk_protein"
    }
    assert bulk_expr_profiles == {"JURKAT", "MDAMB231", "THP1"}

    by_key = {row["sample_key"]: row for row in rel.samples.to_pylist()}

    # IFNg-stimulated Tier 1 bundle sample demotes to Tier 2; Tier-0 paired RNA-seq stays Tier 0.
    assert (
        by_key["ms:s_k562_ifng"]["expression_profile_id"],
        by_key["ms:s_k562_ifng"]["expression_match_tier"],
        by_key["ms:s_k562_ifng"]["expression_backend"],
    ) == ("K562", 2, "depmap_rna")
    assert (
        by_key["ms:s_k562_tier0"]["expression_profile_id"],
        by_key["ms:s_k562_tier0"]["expression_match_tier"],
        by_key["ms:s_k562_tier0"]["expression_backend"],
    ) == ("K562", 0, "study_rnaseq")

    # Unlinked human blood bundle sample recovers GTEx:Whole Blood at Tier 5; mouse stays Tier 6.
    assert (
        by_key["ms:s_blood_unlinked"]["expression_profile_id"],
        by_key["ms:s_blood_unlinked"]["expression_match_tier"],
        by_key["ms:s_blood_unlinked"]["expression_backend"],
    ) == ("GTEx:Whole Blood", 5, "gtex_rnaseq")
    assert (
        by_key["ms:s_mouse_blood"]["expression_profile_id"],
        by_key["ms:s_mouse_blood"]["expression_match_tier"],
        by_key["ms:s_mouse_blood"]["expression_backend"],
    ) == ("", 6, "none")

    # Exact-line bulk_protein (THP1) beats Tier-5 GTEx tissue median.
    assert (
        by_key["ms:s_thp1_bulk_beats_gtex"]["expression_profile_id"],
        by_key["ms:s_thp1_bulk_beats_gtex"]["expression_match_tier"],
        by_key["ms:s_thp1_bulk_beats_gtex"]["expression_backend"],
    ) == ("THP1", 1, "bulk_protein")

    # Bulk proteomics peptide sample with perturbation="untreated" stays Tier 1 (not falsely demoted).
    bulk_mdamb = next(r for r in rel.samples.to_pylist() if r["dataset_id"] == "Bekker-Jensen_2017")
    assert (
        bulk_mdamb["expression_profile_id"],
        bulk_mdamb["expression_match_tier"],
        bulk_mdamb["expression_backend"],
    ) == ("MDAMB231", 1, "bulk_protein")

    # Quantitative MS samples: Jurkat WT -> Tier 1 RNA (beats bulk_protein) AND carries bulk_protein_profile_id="JURKAT",
    # Jurkat KO -> Tier 2 RNA + bulk_protein_profile_id="JURKAT", synthetic_ms_library -> Tier 6, mouse -> Tier 6.
    qms_rows = {r["dataset_id"] + ":" + r["perturbation_mode"]: r for r in rel.samples.to_pylist()}
    assert (
        qms_rows["ds_jurkat:none"]["expression_profile_id"],
        qms_rows["ds_jurkat:none"]["expression_match_tier"],
        qms_rows["ds_jurkat:none"]["expression_backend"],
        qms_rows["ds_jurkat:none"]["bulk_protein_profile_id"],
    ) == ("JURKAT", 1, "depmap_rna", "JURKAT")
    assert (
        qms_rows["ds_jurkat:knockout"]["expression_profile_id"],
        qms_rows["ds_jurkat:knockout"]["expression_match_tier"],
        qms_rows["ds_jurkat:knockout"]["expression_backend"],
        qms_rows["ds_jurkat:knockout"]["bulk_protein_profile_id"],
    ) == ("JURKAT", 2, "depmap_rna", "JURKAT")
    assert (
        qms_rows["ds_synth:"]["expression_profile_id"],
        qms_rows["ds_synth:"]["expression_match_tier"],
        qms_rows["ds_synth:"]["expression_backend"],
        qms_rows["ds_synth:"]["bulk_protein_profile_id"],
    ) == ("", 6, "none", "")
    assert (
        qms_rows["ds_mouse:"]["expression_profile_id"],
        qms_rows["ds_mouse:"]["expression_match_tier"],
        qms_rows["ds_mouse:"]["expression_backend"],
        qms_rows["ds_mouse:"]["bulk_protein_profile_id"],
    ) == ("", 6, "none", "")
    assert by_key["ms:s_thp1_bulk_beats_gtex"]["bulk_protein_profile_id"] == "THP1"
    assert bulk_mdamb["bulk_protein_profile_id"] == "MDAMB231"

    # filter_sample_ids(max_expression_match_tier=...) filters cleanly across tiers.
    tier0_ids = set(rel.filter_sample_ids(max_expression_match_tier=0).to_pylist())
    assert tier0_ids == {by_key["ms:s_k562_tier0"]["sample_id"]}
    tier2_ids = set(rel.filter_sample_ids(max_expression_match_tier=2).to_pylist())
    assert by_key["ms:s_blood_unlinked"]["sample_id"] not in tier2_ids
    assert by_key["ms:s_k562_ifng"]["sample_id"] in tier2_ids
    assert by_key["ms:s_thp1_bulk_beats_gtex"]["sample_id"] in tier2_ids


def test_v2_pmhc_resolution_status_and_source_paths_discovery_1782(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1782: pmhc samples separate resolved vs unresolved alleles, and _source_paths discovers cached binding archives."""
    from hitlist import builder, downloads

    # 1. Shared (pmid, method, class) binding rows with mixed resolved/unresolved alleles get separate samples.
    bundle = tmp_path / "bundle_1782"
    bundle.mkdir()
    pd.DataFrame(
        [
            {
                "peptide": "SLYNTVATL",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 992001,
                "reference_year": 2020,
                "source": "iedb",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "IC50",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 10.0,
                "qualitative_measurement": "Positive",
            },
            {
                "peptide": "GILGFVFTL",
                "mhc_allele_set": "HLA-A2",
                "mhc_restriction": "HLA-A2",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 992001,
                "reference_year": 2020,
                "source": "iedb",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "IC50",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 50.0,
                "qualitative_measurement": "Positive",
            },
        ]
    ).to_parquet(bundle / "binding.parquet", index=False)

    out_dir = tmp_path / "rel_1782"
    build_v2_release(
        out_dir,
        bundle_dir=bundle,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    pmhc_df = (
        rel.pmhc_assays()
        .to_pandas()
        .merge(
            rel.samples.to_pandas()[["sample_id", "mhc_resolution_status"]],
            on="sample_id",
        )
    )
    assert len(pmhc_df) == 2
    by_pep = {row["peptide"]: row for _, row in pmhc_df.iterrows()}
    assert len(by_pep["SLYNTVATL"]["mhc_ids"]) == 1
    assert by_pep["SLYNTVATL"]["mhc_resolution_status"] == "resolved"
    assert len(by_pep["GILGFVFTL"]["mhc_ids"]) == 0
    assert by_pep["GILGFVFTL"]["mhc_resolution_status"] == "unresolved_excluded"

    # 2. builder._source_paths() discovers unregistered Jappe/NetMHCIIpan archives in data_dir().
    fake_data = tmp_path / "data_dir"
    fake_data.mkdir()
    jappe = fake_data / "jappe-2020-pmc7726561-supplementary.zip"
    jappe.write_bytes(b"placeholder")
    monkeypatch.setattr(downloads, "data_dir", lambda: fake_data)
    monkeypatch.setattr(downloads, "get_path", lambda name: (_ for _ in ()).throw(KeyError(name)))
    found = builder._source_paths()
    assert found.get("jappe_2020_thermostability") == jappe


def test_vdjdb_paired_tcr_and_pmid_years_cache_1780_1781(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1781 VDJdb paired TCR alpha/beta ingestion & #1780 cached PMID-year resolution."""
    import gzip
    import io
    import json
    import urllib.request
    import zipfile

    import pyarrow as pa

    from hitlist import downloads
    from hitlist.errors import OfflineError
    from hitlist.v2 import open_release
    from hitlist.v2.collate import fetch_pmid_years_ncbi

    # 1. VDJdb registration in FETCHABLE_DATASETS is SHA-256 pinned and non-bundled.
    assert "vdjdb" in downloads.FETCHABLE_DATASETS
    vdj_spec = downloads.FETCHABLE_DATASETS["vdjdb"]
    assert vdj_spec["filename"] == "vdjdb-legacy-2026-11-06.zip"
    assert len(vdj_spec["expected_sha256"]) == 64
    assert vdj_spec["expected_size"] == 89_727_261

    # 2. Build a synthetic VDJdb .zip archive covering MHCI, MHCII heterodimer,
    #    monomorphic HLA-DRA*01 beta-chain fallback, 2-digit unresolved HLA,
    #    YAMTAD yeast-SCT, endogenous antigen-expressing targets, SARS-CoV-2 species,
    #    clonal frequency parsing (incl. "1//18" typo & "%"), PDB verification,
    #    cross-study replication, cross-entry confirmed match, cdr3fix QC flags,
    #    unpaired single-chain exclusion, short CDR3 exclusion, and non-PMID refs.
    header = [
        "cdr3.alpha",
        "v.alpha",
        "j.alpha",
        "cdr3.beta",
        "v.beta",
        "d.beta",
        "j.beta",
        "species",
        "mhc.a",
        "mhc.b",
        "mhc.class",
        "antigen.epitope",
        "antigen.gene",
        "antigen.species",
        "reference.id",
        "method.identification",
        "method.frequency",
        "method.singlecell",
        "method.sequencing",
        "method.verification",
        "meta.study.id",
        "meta.structure.id",
        "meta.cell.subset",
        "meta.subject.cohort",
        "meta.clone.id",
        "meta.tissue",
        "meta.donor.MHC",
        "cdr3fix.alpha",
        "cdr3fix.beta",
        "vdjdb.score",
        "TCR_hash",
    ]
    rows = [
        # 1. Paired MHCI -> tcr_cd8, PMID resolved via pmid_years.json, PDB + tetramer-stain score 3,
        #    frequency "1//18" typo, cross-study & cross-entry match anchor
        [
            "CAVDANNDMRF",
            "TRAV39*01",
            "TRAJ43*01",
            "CASSPSYNEQFF",
            "TRBV12-4*01",
            "",
            "TRBJ2-1*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "GILGFVFTL",
            "M1",
            "InfluenzaA",
            "PMID:39990001",
            "tetramer-sort",
            "1//18",
            "yes",
            "rna-seq",
            "tetramer-stain,antigen-loaded-targets",
            "study_a",
            "1OGA",
            "CD8+",
            "Influenza infected",
            "JM22",
            "PBMC",
            "HLA-A*02:01",
            "{'good': True, 'fixNeeded': False}",
            "{'good': True, 'fixNeeded': False}",
            "3",
            "hash_mhci_1",
        ],
        # 2. Same TCR+epitope in a second study with empty method.verification -> explains score 2
        #    via cross_study_replicated + cross_entry_confirmed_match, plus SARS-CoV-2 test on #3
        [
            "CAVDANNDMRF",
            "TRAV39*01",
            "TRAJ43*01",
            "CASSPSYNEQFF",
            "TRBV12-4*01",
            "",
            "TRBJ2-1*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "GILGFVFTL",
            "M1",
            "InfluenzaA",
            "PMID:39990002",
            "antigen-expressing-targets",
            "2.5%",
            "yes",
            "amplicon-seq",
            "",
            "study_b_endog",
            "",
            "CD8+",
            "Vaccination",
            "",
            "PBMC",
            "",
            "{'good': False, 'fixNeeded': True}",
            "{'good': True, 'fixNeeded': False}",
            "2",
            "hash_mhci_1",
        ],
        # 3. Paired MHCII heterodimer -> tcr_cd4, SARS-CoV-2 species unmangled + viral antigen_origin
        [
            "CAAQSNMEYGNKLVF",
            "TRAV22*01",
            "TRAJ47*01",
            "CASSSPDRGGTNEKLFF",
            "TRBV5-4*01",
            "",
            "TRBJ1-4*01",
            "HomoSapiens",
            "HLA-DQA1*03:01",
            "HLA-DQB1*03:02",
            "MHCII",
            "PKYVKQNTLKLAT",
            "Spike",
            "SARS-CoV-2",
            "PMID:39990002",
            "dextramer-sort",
            "",
            "yes",
            "amplicon-seq",
            "",
            "study_b",
            "",
            "CD4+",
            "COVID-19 convalescent",
            "",
            "PBMC",
            "",
            "",
            "",
            "2",
            "hash_mhcii_1",
        ],
        # 4. Paired MHCII with 2-digit monomorphic HLA-DRA*01 -> beta fallback + 10x barcoded multimer
        [
            "CAGQLSNFGNEKLTF",
            "TRAV25*01",
            "TRAJ48*01",
            "CASSIRSSYEQYF",
            "TRBV19*01",
            "",
            "TRBJ2-7*01",
            "HomoSapiens",
            "HLA-DRA*01",
            "HLA-DRB1*07:01",
            "MHCII",
            "QIKVRVDMV",
            "IE1",
            "CMV",
            "https://www.10xgenomics.com/resources/application-notes/a-new-way-of-exploring-immunity/#",
            "dextramer-sort,dextramer-umi",
            "",
            "yes",
            "rna-seq",
            "",
            "",
            "",
            "",
            "Healthy donor",
            "",
            "PBMC",
            "",
            "",
            "",
            "0",
            "hash_dra_fb",
        ],
        # 5. Paired MHCI with 2-digit unresolved HLA-A*02 -> separate unresolved_excluded sample
        [
            "CACPPGDYKLSF",
            "TRAV24*01",
            "TRAJ20*01",
            "CASSLDIPSYNEQFF",
            "TRBV7-8*01",
            "",
            "TRBJ2-1*01",
            "HomoSapiens",
            "HLA-A*02",
            "B2M",
            "MHCI",
            "NLVPMVATV",
            "pp65",
            "CMV",
            "PMID:39990001",
            "tetramer-sort",
            "",
            "",
            "",
            "",
            "study_a",
            "",
            "CD8+",
            "",
            "",
            "PBMC",
            "",
            "",
            "",
            "1",
            "hash_unres",
        ],
        # 6. Synthetic phage-display mutagenesis library -> phage_display_library + immobilized pMHC
        [
            "CAVRPTSGGSYIPTF",
            "TRAV21*01",
            "TRAJ6*01",
            "CASSNLGGGGELFF",
            "TRBV6-5*01",
            "",
            "TRBJ2-2*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "SLLMWITQV",
            "NY-ESO-1",
            "HomoSapiens",
            "PMID:39990003",
            "phage display, magnetic beads",
            "",
            "",
            "",
            "",
            "1G4-c50",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "0",
            "hash_phage_1",
        ],
        # 7. YAMTAD yeast-displayed SCT system -> covalent_sct_display + yeast_sct_pmhc
        [
            "CAVRPTSGGSYIPTF",
            "TRAV21*01",
            "TRAJ6*01",
            "CASSIRSSYEQYF",
            "TRBV19*01",
            "",
            "TRBJ2-7*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "GILGFVFTL",
            "M1",
            "InfluenzaA",
            "PMID:39990005",
            "YAMTAD system",
            "",
            "",
            "",
            "antigen-expressing-targets",
            "yamtad_study",
            "",
            "CD8+",
            "",
            "",
            "",
            "",
            "",
            "",
            "2",
            "hash_yamtad_1",
        ],
        # 8. Single-chain beta-only -> MUST be excluded by paired-only default
        [
            "",
            "",
            "",
            "CASSIRSSYEQYF",
            "TRBV19*01",
            "",
            "TRBJ2-7*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "GILGFVFTL",
            "M1",
            "InfluenzaA",
            "PMID:39990001",
            "tetramer-sort",
            "",
            "",
            "",
            "",
            "study_a",
            "",
            "CD8+",
            "",
            "",
            "PBMC",
            "",
            "",
            "",
            "2",
            "hash_beta_only",
        ],
        # 9. Too-short CDR3 alpha (<6 AA) -> MUST be excluded
        [
            "CAVF",
            "TRAV1*01",
            "TRAJ1*01",
            "CASSIRSSYEQYF",
            "TRBV19*01",
            "",
            "TRBJ2-7*01",
            "HomoSapiens",
            "HLA-A*02:01",
            "B2M",
            "MHCI",
            "GILGFVFTL",
            "M1",
            "InfluenzaA",
            "PMID:39990001",
            "tetramer-sort",
            "",
            "",
            "",
            "",
            "study_a",
            "",
            "CD8+",
            "",
            "",
            "PBMC",
            "",
            "",
            "",
            "1",
            "hash_short",
        ],
    ]
    # Add a 55-row fixed-chain retroviral library block (1 fixed alpha x 55 unique betas)
    aa_pad = "ACDEFGHIKLMNPQRSTVWY"
    for k in range(55):
        beta_var = f"CASS{aa_pad[k % 20]}{aa_pad[(k // 20) % 20]}YEQYF"
        rows.append(
            [
                "CAVNDDKIIF",
                "TRAV12-2*01",
                "TRAJ30*01",
                beta_var,
                "TRBV9*01",
                "",
                "TRBJ2-7*01",
                "HomoSapiens",
                "HLA-A*02:01",
                "B2M",
                "MHCI",
                "LLWNGPMAV",
                "NS4B",
                "YFV",
                "PMID:39990004",
                "tetramer-sort,cultured-T-cells",
                "",
                "",
                "amplicon-seq",
                "",
                "TCRa_LLW",
                "",
                "CD8+",
                "",
                "",
                "PBMC",
                "",
                "",
                "",
                "0",
                f"hash_fixed_{k}",
            ]
        )
    tsv_bytes = ("\n".join("\t".join(r) for r in [header, *rows]) + "\n").encode("utf-8")
    vdj_zip = tmp_path / "vdjdb-legacy-2026-11-06.zip"
    with zipfile.ZipFile(vdj_zip, "w") as zf:
        zf.writestr("vdjdb-2026-11-06/vdjdb_full.txt.gz", gzip.compress(tsv_bytes))

    # Synthetic T-cell parquet missing reference_year -> resolved via pmid_years.json,
    # using DNA-barcoded pMHC multimer + tcr_clone_or_transduced to verify SCHEMA_VERSION=6 mapping.
    tcell_pq = tmp_path / "tcell_training.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {
                "peptide": ["GILGFVFTL"],
                "mhc_allele_set": ["HLA-A*02:01"],
                "mhc_allele": ["HLA-A*02:01"],
                "reported_mhc_class": ["I"],
                "mhc_species": ["Homo sapiens"],
                "host_species": ["Homo sapiens"],
                "effector_receptor_family": ["tcr_cd8"],
                "effector_repertoire_type": ["tcr_clone_or_transduced"],
                "coreceptor": ["CD8"],
                "assay_family": ["pmhc_multimer"],
                "assay_method": ["DNA-barcoded pMHC multimer"],
                "immunogenicity_modality": ["pmhc_multimer"],
                "antigen_delivery": ["preformed_pmhc_multimer"],
                "pmhc_binding_confirmed": [True],
                "target_value": [1.0],
                "source_dataset": ["iedb_tcell"],
                "reference_pmid": ["39990009"],
            }
        ),
        tcell_pq,
    )

    pmid_cache = tmp_path / "pmid_years.json"
    pmid_cache.write_text(
        json.dumps(
            {
                "format": "hitlist-pmid-years-v1",
                "years": {
                    "39990001": 2023,
                    "39990002": 2024,
                    "39990003": 2025,
                    "39990004": 2026,
                    "39990005": 2022,
                    "39990009": 2018,
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "v2_vdjdb_rel"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=tmp_path / "no_bundle",
        tcell_path=tcell_pq,
        vdjdb_path=vdj_zip,
        pmid_years_path=pmid_cache,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    # 1 tcell + 7 distinct VDJdb rows + 55 fixed-chain library rows = 63
    assert manifest["schema_version"] == 13
    assert manifest["files"]["receptor_assays.parquet"]["n_rows"] == 63

    rel = open_release(out_dir)
    rec = rel.read_table("receptor_assays.parquet").to_pylist()
    samps = {r["sample_id"]: r for r in rel.read_table("samples.parquet").to_pylist()}

    # Strictly MS-only proteomics FDR fields are empty on every receptor-assay sample (#1786).
    assert all(s["fdr_tier"] == "" and s["fdr_level"] == "" for s in samps.values())

    vdj_rows = [r for r in rec if samps[r["sample_id"]]["dataset_id"] == "vdjdb"]
    assert len(vdj_rows) == 62
    by_src = {r["source_record_id"]: r for r in vdj_rows}

    # 1. Endogenous single-cell paired MHCI + PDB + tetramer-sort + "1//18" frequency
    r1 = by_src["vdjdb:1:score3:hash_mhci_1"]
    assert r1["tcr_alpha"] == "CAVDANNDMRF"
    assert r1["tcr_beta"] == "CASSPSYNEQFF"
    assert r1["tcr_cdr3_alpha"] == "CAVDANNDMRF"
    assert r1["tcr_cdr3_beta"] == "CASSPSYNEQFF"
    assert r1["tcr_sequence_provenance"] == "cdr3_vj_only"
    assert r1["receptor_family"] == "tcr_cd8"
    assert r1["coreceptor"] == "CD8"
    assert r1["antigen_origin"] == "viral"
    assert r1["in_vivo_exposure"] == "infection"
    assert r1["receptor_origin"] == "endogenous_single_cell_paired"
    assert r1["pmhc_presentation_format"] == "pmhc_tetramer"
    assert r1["verification_assay"] == "structural_pdb"
    assert r1["curation_confidence_tier"] == "vdjdb_score_3"
    assert r1["clonal_frequency"] == pytest.approx(1.0 / 18.0, rel=1e-4)
    assert {
        "primary:tetramer_sort",
        "pairing:single_cell",
        "seq:rna_seq",
        "confirmed:multimer_restain",
        "confirmed:functional_pulsed_targets",
        "clonal_frequency_reported",
        "cross_study_replicated",
        "pdb:1OGA",
    } <= set(r1["evidence_criteria"])
    assert r1["effector_tcr_name"] == "JM22"
    assert len(r1["mhc_ids"]) == 1
    s1 = samps[r1["sample_id"]]
    assert s1["reference_year"] == 2023
    assert s1["mhc_resolution_status"] == "resolved"
    assert s1["processing_pathway"] == "preformed_pmhc"
    assert s1["delivery_mode"] == "preformed_pmhc_multimer"
    assert s1["assay_preparation"] == "purified"
    assert s1["assay_mechanism"] == "multimer_sort"
    assert s1["assay_detector"] == "flow_cytometry"

    # 2. Endogenous antigen-expressing targets + unverified score 2 explained by cross_entry_confirmed_match
    r2_endog = by_src["vdjdb:2:score2:hash_mhci_1"]
    assert r2_endog["receptor_origin"] == "endogenous_single_cell_paired"
    assert r2_endog["pmhc_presentation_format"] == "endogenous_cellular_pmhc"
    assert r2_endog["verification_assay"] == "none"
    assert r2_endog["curation_confidence_tier"] == "vdjdb_score_2"
    assert r2_endog["clonal_frequency"] == pytest.approx(0.025, rel=1e-4)
    assert r2_endog["in_vivo_exposure"] == "vaccination"
    assert {
        "primary:functional_endogenous_targets",
        "cross_study_replicated",
        "cross_entry_confirmed_match",
        "qc:cdr3fix_alpha_failed",
        "qc:cdr3fix_modified",
    } <= set(r2_endog["evidence_criteria"])
    s2_endog = samps[r2_endog["sample_id"]]
    assert s2_endog["processing_pathway"] == "endogenous_mhc_presentation"
    assert s2_endog["delivery_mode"] == "endogenous"
    assert s2_endog["assay_preparation"] == "cellular"

    # 3. MHCII heterodimer + SARS-CoV-2 species unmangled + canonical viral antigen_origin
    r3_sars = by_src["vdjdb:3:score2:hash_mhcii_1"]
    assert r3_sars["receptor_family"] == "tcr_cd4"
    assert r3_sars["coreceptor"] == "CD4"
    assert r3_sars["antigen_origin"] == "viral"
    assert r3_sars["pmhc_presentation_format"] == "pmhc_dextramer"
    assert r3_sars["curation_confidence_tier"] == "vdjdb_score_2"
    assert len(r3_sars["mhc_ids"]) == 1
    s3_sars = samps[r3_sars["sample_id"]]
    assert s3_sars["reference_year"] == 2024
    assert s3_sars["species_antigen"] == "SARS-CoV-2"
    assert s3_sars["processing_pathway"] == "preformed_pmhc"

    # 4. Monomorphic HLA-DRA*01 fallback + 10x barcoded multimer pool separation
    r4_umi = by_src["vdjdb:4:score0:hash_dra_fb"]
    assert r4_umi["receptor_family"] == "tcr_cd4"
    assert r4_umi["pmhc_presentation_format"] == "pmhc_barcoded_multimer_pool"
    assert r4_umi["curation_confidence_tier"] == "vdjdb_score_0"
    assert r4_umi["in_vivo_exposure"] == "healthy_naive"
    assert len(r4_umi["mhc_ids"]) == 1
    s4_umi = samps[r4_umi["sample_id"]]
    assert s4_umi["reference_year"] == 2019
    assert s4_umi["mhc_resolution_status"] == "resolved"
    assert s4_umi["processing_pathway"] == "preformed_pmhc"
    assert s4_umi["assay_detector"] == "barcoded_multimer_sequencing"

    # 5. Unresolved 2-digit HLA-A*02 stays in its own unresolved_excluded sample
    r5_unres = by_src["vdjdb:5:score1:hash_unres"]
    assert r5_unres["mhc_ids"] == []
    assert samps[r5_unres["sample_id"]]["mhc_resolution_status"] == "unresolved_excluded"
    assert r5_unres["sample_id"] != r1["sample_id"]

    # 6. Phage-display mutagenesis library -> recombinant_pmhc + phage_display_library
    r6_phage = by_src["vdjdb:6:score0:hash_phage_1"]
    assert r6_phage["receptor_origin"] == "phage_display_library"
    assert r6_phage["pmhc_presentation_format"] == "immobilized_recombinant_pmhc"
    assert r6_phage["antigen_origin"] == "host_self"
    s6_phage = samps[r6_phage["sample_id"]]
    assert s6_phage["processing_pathway"] == "preformed_pmhc"
    assert s6_phage["delivery_mode"] == "recombinant_pmhc"
    assert s6_phage["assay_preparation"] == "phage_display"

    # 7. YAMTAD yeast-displayed SCT -> covalent_sct_display + single_chain_trimer + functional_endogenous_targets
    r7_yamtad = by_src["vdjdb:7:score2:hash_yamtad_1"]
    assert r7_yamtad["receptor_origin"] == "yeast_display_library"
    assert r7_yamtad["pmhc_presentation_format"] == "yeast_sct_pmhc"
    assert r7_yamtad["verification_assay"] == "functional_endogenous_targets"
    s7_yamtad = samps[r7_yamtad["sample_id"]]
    assert s7_yamtad["processing_pathway"] == "covalent_sct_display"
    assert s7_yamtad["delivery_mode"] == "single_chain_trimer"
    assert s7_yamtad["assay_preparation"] == "yeast_display"

    # 8. Fixed-chain retroviral partner library (1 alpha x 55 betas) flagged distinctly on receptor_origin
    r_fixed = by_src["vdjdb:10:score0:hash_fixed_0"]
    assert r_fixed["receptor_origin"] == "fixed_chain_library"
    assert r_fixed["pmhc_presentation_format"] == "pmhc_tetramer"
    assert r_fixed["antigen_origin"] == "viral"
    assert "primary:cultured_t_cells" in r_fixed["evidence_criteria"]
    s_fixed = samps[r_fixed["sample_id"]]
    assert s_fixed["processing_pathway"] == "preformed_pmhc"

    # T-cell sample: cached year, barcoded multimer format, cloned/transduced source, unified endpoint
    tcell_rows = [r for r in rec if samps[r["sample_id"]]["dataset_id"] == "iedb_tcell"]
    assert len(tcell_rows) == 1
    tc0 = tcell_rows[0]
    assert samps[tc0["sample_id"]]["reference_year"] == 2018
    assert samps[tc0["sample_id"]]["processing_pathway"] == "preformed_pmhc"
    assert tc0["receptor_origin"] == "tcr_clone_or_transduced"
    assert tc0["pmhc_presentation_format"] == "pmhc_barcoded_multimer_pool"
    assert tc0["endpoint"] == "tcr_binding"
    assert tc0["evidence_criteria"] == ["pmhc_binding_confirmed"]

    # 3. Cross-species IMGT germline V-domain reconstruction (#1781, #1786)
    assert "imgt_vquest_tcr_germline" in downloads.FETCHABLE_DATASETS
    imgt_zip = tmp_path / "IMGT_V-QUEST_reference_directory.zip"
    # Build synthetic IMGT gapped V-REGIONs (exact 103 pre-Cys104 gapped codons + TGT Cys104)
    # and J-REGIONs for Homo_sapiens (standard TRAJ42/TRBJ2-7 + Cys118 TRAJ35) and Mus_musculus.
    v_pref_codons = "GCT" * 10 + "..." * 93  # 103 gapped codons -> "AAAAAAAAAA" (10 aa) + C104
    v_pref_b_codons = "GGT" * 12 + "..." * 91  # 103 gapped codons -> "GGGGGGGGGGGG" (12 aa) + C104
    v_pref_m_codons = "GTT" * 11 + "..." * 92  # 103 gapped codons -> "VVVVVVVVVVV" (11 aa) + C104
    with zipfile.ZipFile(imgt_zip, "w") as zf:
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Homo_sapiens/TR/TRAV.fasta",
            f">acc|TRAV39*01|Homo sapiens|F|V-REGION|1..315|315 nt|1|||||||||\n{v_pref_codons}TGTGCA\n",
        )
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Homo_sapiens/TR/TRAJ.fasta",
            # TRAJ43*01 (standard FGxGT) and TRAJ35*01 (non-canonical Cys118 CGxGT)
            ">acc|TRAJ43*01|Homo sapiens|F|J-REGION|1..42|42 nt|1|||||||||\n"
            "TTCTTTGGAAGAGGTACCAAACTTTCAGTAAAA\n"
            ">acc|TRAJ35*01|Homo sapiens|F|J-REGION|1..45|45 nt|1|||||||||\n"
            "ATTGGTTTTGGTTGTGGAAGTGGTACCCAGGTTATCGTTCTT\n",
        )
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Homo_sapiens/TR/TRBV.fasta",
            f">acc|TRBV12-4*01|Homo sapiens|F|V-REGION|1..315|315 nt|1|||||||||\n{v_pref_b_codons}TGTGCA\n",
        )
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Homo_sapiens/TR/TRBJ.fasta",
            ">acc|TRBJ2-1*01|Homo sapiens|F|J-REGION|1..42|42 nt|1|||||||||\n"
            "TTCTTTGGACCAGGTACTCGGCTGACAGTGCTT\n",
        )
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Mus_musculus_C57BL6J/TR/TRAV.fasta",
            f">acc|TRAV1*01|Mus musculus_C57BL6J|F|V-REGION|1..315|315 nt|1|||||||||\n{v_pref_m_codons}TGTGCA\n",
        )
        zf.writestr(
            "IMGT_V-QUEST_reference_directory/Mus_musculus/TR/TRAJ.fasta",
            ">acc|TRAJ1*01|Mus musculus|F|J-REGION|1..42|42 nt|1|||||||||\n"
            "TTCTTTGGAAAAGGAACCCGTCTGACAGTGCTA\n",
        )

    from hitlist.v2 import ImgtTcrGermlineCatalog

    germ = ImgtTcrGermlineCatalog(imgt_zip)
    assert set(germ.species) == {"Homo sapiens", "Mus musculus"}
    # Exact human V + CDR3 + J stitching
    assert germ.reconstruct_chain("Homo sapiens", "TRAV39*01", "CAVDANNDMRF", "TRAJ43*01") == (
        "AAAAAAAAAACAVDANNDMRFGRGTKLSVK"
    )
    # Non-canonical Cys118 J-region (TRAJ35*01) stitches cleanly when CDR3 ends in C
    assert germ.reconstruct_chain("Homo sapiens", "TRAV39*01", "CAVDANNDMRC", "TRAJ35*01") == (
        "AAAAAAAAAACAVDANNDMRCGSGTQVIVL"
    )
    # Mouse strain fallback (Mus_musculus_C57BL6J -> Mus musculus) stitches cleanly
    assert germ.reconstruct_chain("Mus musculus", "TRAV1*01", "CAVSGNTGKLIW", "TRAJ1*01") == (
        "VVVVVVVVVVVCAVSGNTGKLIWGKGTRLTVL"
    )
    # Broken anchor (missing leading C) is rejected rather than emitting a garbled chimera
    assert germ.reconstruct_chain("Homo sapiens", "TRAV39*01", "AVDANNDMRF", "TRAJ43*01") is None

    # End-to-end build with tcr_germline_path upgrades r1/r2 to reconstructed_from_vj_cdr3
    # while leaving alleles absent from the tiny germline zip as cdr3_vj_only.
    out_dir_germ = tmp_path / "v2_vdjdb_germline_rel"
    m_germ = build_v2_release(
        out_dir_germ,
        bundle_dir=tmp_path / "no_bundle",
        vdjdb_path=vdj_zip,
        tcr_germline_path=imgt_zip,
        pmid_years_path=pmid_cache,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert m_germ["sources"]["vdjdb_reconstructed_v_domain_rows"] == 2
    assert m_germ["sources"]["tcr_germline_species_count"] == 2
    assert len(m_germ["sources"]["tcr_germline_sha256"]) == 64
    rec_g = {
        r["source_record_id"]: r
        for r in open_release(out_dir_germ).read_table("receptor_assays.parquet").to_pylist()
    }
    r1_g = rec_g["vdjdb:1:score3:hash_mhci_1"]
    assert r1_g["tcr_sequence_provenance"] == "reconstructed_from_vj_cdr3"
    assert r1_g["tcr_alpha"] == "AAAAAAAAAACAVDANNDMRFGRGTKLSVK"
    assert r1_g["tcr_beta"] == "GGGGGGGGGGGGCASSPSYNEQFFGPGTRLTVL"
    assert r1_g["tcr_cdr3_alpha"] == "CAVDANNDMRF"
    assert r1_g["tcr_cdr3_beta"] == "CASSPSYNEQFF"
    # Row with missing V/J allele in germline zip stays cleanly cdr3_vj_only on both chains
    r3_g = rec_g["vdjdb:3:score2:hash_mhcii_1"]
    assert r3_g["tcr_sequence_provenance"] == "cdr3_vj_only"
    assert r3_g["tcr_alpha"] == r3_g["tcr_cdr3_alpha"]
    assert r3_g["tcr_beta"] == r3_g["tcr_cdr3_beta"]

    # 3. fetch_pmid_years_ncbi() unit test (mocked HTTP + offline guard)
    fetched_cache = tmp_path / "fetched_pmid_years.json"
    fetched_cache.write_text(json.dumps({"years": {"111111": 2001}}), encoding="utf-8")

    with pytest.raises(OfflineError):
        fetch_pmid_years_ncbi([111111, 222222], cache_path=fetched_cache, offline=True)

    calls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        body = req.data.decode("utf-8") if isinstance(req.data, bytes) else ""
        calls.append(body)
        return _FakeResp(
            json.dumps(
                {
                    "result": {
                        "222222": {"pubdate": "2017 May 15", "sortpubdate": "2017/05/15 00:00"},
                        "333333": {"pubdate": "", "sortpubdate": "2022/01/01 00:00"},
                    }
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    merged = fetch_pmid_years_ncbi(
        [111111, 222222, 333333],
        cache_path=fetched_cache,
        request_delay_s=0.0,
        offline=False,
        verbose=False,
    )
    assert merged == {111111: 2001, 222222: 2017, 333333: 2022}
    assert len(calls) == 1 and "111111" not in calls[0] and "222222" in calls[0]
    saved = json.loads(fetched_cache.read_text(encoding="utf-8"))
    assert saved["years"] == {"111111": 2001, "222222": 2017, "333333": 2022}


def test_v2_expression_phase2_tier0_mouse_transcript_and_cross_species_guard(tmp_path):
    """#1778 Phase 2: Tier-0 GEO study_rnaseq, mouse_rnaseq, rna_transcript & species guard."""
    import pyarrow as pa

    from hitlist.v2.schema import SAMPLES_SCHEMA

    bundle = tmp_path / "bundle_1778_p2"
    bundle.mkdir()

    # 1. line_expression.parquet with human rna_gene + rna_transcript, Tier-0 study_rnaseq,
    #    and Mus musculus mouse_rnaseq (gene + transcript).
    pd.DataFrame(
        [
            {
                "line_key": "K562",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 15.0,
                "log2_tpm": 4.0,
            },
            {
                "line_key": "K562",
                "granularity": "transcript",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_transcript",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "ENST00000269305",
                "tpm": 12.0,
                "log2_tpm": 3.7,
            },
            {
                "line_key": "SKMEL5",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 10.0,
                "log2_tpm": 3.46,
            },
            {
                "line_key": "study:32488085:SKMEL5_DMSO",
                "granularity": "gene",
                "backend": "study_rnaseq",
                "source_id": "GEO_GSE144373_Stopfer2020_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 20.0,
                "log2_tpm": 4.39,
            },
            {
                "line_key": "study:32488085:SKMEL5_Palbociclib_100nM",
                "granularity": "gene",
                "backend": "study_rnaseq",
                "source_id": "GEO_GSE144373_Stopfer2020_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 40.0,
                "log2_tpm": 5.36,
            },
            {
                "line_key": "study:31844290:721_221_C0401",
                "granularity": "gene",
                "backend": "study_rnaseq",
                "source_id": "GEO_GSE131267_Sarkizova2020_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 25.0,
                "log2_tpm": 4.7,
            },
            {
                "line_key": "study:31844290:721_221",
                "granularity": "gene",
                "backend": "study_rnaseq",
                "source_id": "GEO_GSE131267_Sarkizova2020_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 22.0,
                "log2_tpm": 4.52,
            },
            {
                "line_key": "Mouse:spleen",
                "granularity": "gene",
                "backend": "mouse_rnaseq",
                "source_id": "EBI_Mouse_EGEOD74747_gene",
                "gene_id": "ENSMUSG00000059552",
                "gene_name": "Trp53",
                "transcript_id": "",
                "tpm": 30.0,
                "log2_tpm": 4.95,
            },
            {
                "line_key": "Mouse:spleen",
                "granularity": "transcript",
                "backend": "mouse_rnaseq",
                "source_id": "EBI_Mouse_EGEOD74747_transcript",
                "gene_id": "ENSMUSG00000059552",
                "gene_name": "Trp53",
                "transcript_id": "ENSMUST00000108658",
                "tpm": 28.0,
                "log2_tpm": 4.86,
            },
            {
                "line_key": "GTEx:Whole Blood",
                "granularity": "gene",
                "backend": "gtex_rnaseq",
                "source_id": "GTEx_v8_tissue_median_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 18.0,
                "log2_tpm": 4.25,
            },
            {
                "line_key": "HPA:lymph node",
                "granularity": "gene",
                "backend": "hpa_tissue",
                "source_id": "HPA_v24_tissue_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 21.0,
                "log2_tpm": 4.46,
            },
            {
                "line_key": "GTEx:Brain - Cortex",
                "granularity": "gene",
                "backend": "gtex_rnaseq",
                "source_id": "GTEx_v8_tissue_median_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 15.0,
                "log2_tpm": 4.0,
            },
            {
                "line_key": "C1R",
                "granularity": "gene",
                "backend": "packaged_rnaseq",
                "source_id": "SRP142649_C1R_parental_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 19.0,
                "log2_tpm": 4.32,
            },
            {
                "line_key": "C1R",
                "granularity": "gene",
                "backend": "packaged_rnaseq",
                "source_id": "SRP142649_C1R_parental_gene",
                "gene_id": "ENSG00000166710",
                "gene_name": "B2M",
                "transcript_id": "",
                "tpm": 500.0,
                "log2_tpm": 8.97,
            },
        ]
    ).to_parquet(bundle / "line_expression.parquet", index=False)

    # 2. bulk_proteomics.parquet: SK-MEL-5 baseline + Bekker-Jensen HeLa multi-enzyme & TiO2 runs
    #    (must exclude TiO2 phosphoproteomics, pick deepest Trypsin arm, and backfill ENSG).
    pd.DataFrame(
        [
            {
                "granularity": "protein",
                "source": "CCLE_Nusinow_2020",
                "species": "Homo sapiens",
                "cell_line_name": "SK-MEL-5",
                "sample_label": "SK-MEL-5",
                "perturbation": "",
                "enrichment": "none",
                "digestion_enzyme": "Trypsin/P",
                "n_fractions_in_run": "12",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 1.2,
            },
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "perturbation": "",
                "enrichment": "TiO2",
                "digestion_enzyme": "Trypsin/P",
                "n_fractions_in_run": "12",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 20.0,
            },
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "perturbation": "",
                "enrichment": "none",
                "digestion_enzyme": "LysC",
                "n_fractions_in_run": "39",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 25.0,
            },
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "perturbation": "",
                "enrichment": "none",
                "digestion_enzyme": "Trypsin/P",
                "n_fractions_in_run": "14",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 29.0,
            },
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "perturbation": "",
                "enrichment": "none",
                "digestion_enzyme": "Trypsin/P",
                "n_fractions_in_run": "46",
                "gene_symbol": "TP53",
                "uniprot_acc": "P04637",
                "log2_intensity": 33.0,
            },
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "perturbation": "",
                "enrichment": "none",
                "digestion_enzyme": "Trypsin/P",
                "n_fractions_in_run": "46",
                "gene_symbol": "B2M",
                "uniprot_acc": "P61769",
                "log2_intensity": 35.0,
            },
        ]
    ).to_parquet(bundle / "bulk_proteomics.parquet", index=False)

    # 3. Bundle MS samples testing all Phase-2 features + audit regression fixes:
    #    - Stopfer 2020 SK-MEL-5 10 uM Palbociclib -> Tier-2 study_rnaseq (100 nM RNA-seq) + SKMEL5 bulk_protein
    #    - Sarkizova 2020 721.221 C*04:01 -> Tier 0; sibling HLA-A*02:01 -> same-study Tier 2
    #    - Mouse sample with STALE leaked human K562 -> reject K562 and resolve to Mouse:spleen
    #    - B6.ERAAP null mouse sample -> Mus musculus + Mouse:spleen
    #    - Specific source_tissue="lymph node" + coarse canonical_organ="blood_immune" -> HPA:lymph node (NOT Whole Blood!)
    #    - apm_perturbed="false" -> perturbation_mode="" (NOT "perturbed"!)
    #    - source_tissue="other" + disease="brain cancer" -> GTEx:Brain - Cortex; Plasma + brain cancer -> Tier 6!
    #    - Monoallelic C1R (is_monoallelic=True) -> Tier 2 (NOT Tier 1!)
    #    - Canis lupus familiaris -> canonicalized to Canis lupus
    pd.DataFrame(
        [
            {
                "sample_id": "s_stopfer_palbo",
                "pmid": 32488085,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "SK-MEL-5",
                "source_tissue": "skin",
                "line_key": "SKMEL5",
                "expression_match_tier": 2,
                "expression_backend": "depmap_rna",
                "perturbation": "palbociclib (CDK4/6i), 10 uM, 72 h",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_sark_c04",
                "pmid": 31844290,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-C*04:01",
                "cell_line_name": "721.221",
                "source_tissue": "blood_immune",
                "line_key": "GTEx:Whole Blood",
                "expression_match_tier": 5,
                "expression_backend": "gtex_rnaseq",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_sark_sib",
                "pmid": 31844290,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "721.221",
                "source_tissue": "blood_immune",
                "line_key": "",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_mouse_leak",
                "pmid": 9064319,
                "source": "iedb",
                "mhc_species": "Mus musculus",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "cell_line_name": "B cell",
                "source_tissue": "blood_immune",
                "line_key": "K562",
                "expression_match_tier": 3,
                "expression_backend": "depmap_rna",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_eraap_null",
                "pmid": 27371725,
                "source": "iedb",
                "presenting_species": "B6.ERAAP null",
                "mhc_species": "Mus musculus",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "cell_line_name": "",
                "source_tissue": "blood_immune",
                "line_key": "",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_lymph_node_specific",
                "pmid": 30000001,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "",
                "source_tissue": "lymph node",
                "canonical_organ": "blood_immune",
                "line_key": "HPA:lymph node",
                "expression_match_tier": 5,
                "expression_backend": "hpa_tissue",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_disease_brain",
                "pmid": 31848261,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "",
                "source_tissue": "other",
                "canonical_organ": "other",
                "disease": "brain cancer",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_plasma_no_fake",
                "pmid": 38043703,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "",
                "source_tissue": "Plasma",
                "disease": "brain cancer",
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_c1r_mono",
                "pmid": 32357974,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "C1R",
                "is_monoallelic": True,
                "apm_perturbed": "false",
            },
            {
                "sample_id": "s_dog_norm",
                "pmid": 29475511,
                "source": "iedb",
                "mhc_species": "Canis lupus familiaris",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "cell_line_name": "",
                "source_tissue": "blood",
                "apm_perturbed": "true",
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    # 4. quantitative_ms.parquet: Stopfer 2020 SK-MEL-5 DMSO arm upgrades to Tier-0 SKMEL5_DMSO.
    qms_path = tmp_path / "qms_1778_p2.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "stopfer_2020",
                "pmid": 32488085,
                "species": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "measured_pool": "hla_class_i_elution",
                "peptide": "SLYNTVATL",
                "cell_line_name": "SK-MEL-5",
                "sample_label": "SKMEL5_DMSO",
                "condition_id": "dmso",
                "perturbation_target": "",
                "perturbation_mode": "baseline",
                "quantitative_value": 100.0,
                "value_status": "observed",
            }
        ]
    ).to_parquet(qms_path, index=False)

    out_dir = tmp_path / "rel_1778_p2"
    build_v2_release(
        out_dir,
        bundle_dir=bundle,
        quantitative_ms_path=qms_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)

    # Verify rna_transcript rows streamed cleanly alongside rna_gene & bulk_protein.
    expr_rows = rel.expression.to_pylist()
    tx_rows = [r for r in expr_rows if r["modality"] == "rna_transcript"]
    assert {(r["expression_profile_id"], r["transcript_id"]) for r in tx_rows} == {
        ("K562", "ENST00000269305"),
        ("Mouse:spleen", "ENSMUST00000108658"),
    }
    # Verify Bekker-Jensen HeLa kept ONLY deepest Trypsin/46f arm (2 proteins, no TiO2/LysC/14f dups)
    # and backfilled ENSG gene_id.
    hela_bp = [
        r
        for r in expr_rows
        if r["modality"] == "bulk_protein" and r["expression_profile_id"] == "HeLa"
    ]
    assert len(hela_bp) == 2
    assert {r["protein_accession"]: r["protein_log2_intensity"] for r in hela_bp} == {
        "P04637": pytest.approx(33.0),
        "P61769": pytest.approx(35.0),
    }
    assert all(r["gene_id"].startswith("ENSG") for r in hela_bp)

    by_key = {r["sample_key"]: r for r in rel.samples.to_pylist()}
    # Stopfer 10 uM Palbociclib matches 100 nM RNA-seq at Tier 2 while retaining SKMEL5 bulk_protein FK.
    assert (
        by_key["ms:s_stopfer_palbo"]["expression_profile_id"],
        by_key["ms:s_stopfer_palbo"]["expression_match_tier"],
        by_key["ms:s_stopfer_palbo"]["expression_backend"],
        by_key["ms:s_stopfer_palbo"]["bulk_protein_profile_id"],
        by_key["ms:s_stopfer_palbo"]["perturbation_mode"],
    ) == ("study:32488085:SKMEL5_Palbociclib_100nM", 2, "study_rnaseq", "SKMEL5", "")

    # Stopfer qMS DMSO arm upgraded to Tier 0 SKMEL5_DMSO.
    q_rows = [r for k, r in by_key.items() if k.startswith("qms:stopfer_2020:")]
    assert len(q_rows) == 1
    assert (
        q_rows[0]["expression_profile_id"],
        q_rows[0]["expression_match_tier"],
        q_rows[0]["expression_backend"],
        q_rows[0]["bulk_protein_profile_id"],
    ) == ("study:32488085:SKMEL5_DMSO", 0, "study_rnaseq", "SKMEL5")

    # Sarkizova exact C*04:01 -> Tier 0; sibling allele -> same-study Tier 2.
    assert (
        by_key["ms:s_sark_c04"]["expression_profile_id"],
        by_key["ms:s_sark_c04"]["expression_match_tier"],
        by_key["ms:s_sark_c04"]["expression_backend"],
    ) == ("study:31844290:721_221_C0401", 0, "study_rnaseq")
    assert (
        by_key["ms:s_sark_sib"]["expression_profile_id"],
        by_key["ms:s_sark_sib"]["expression_match_tier"],
        by_key["ms:s_sark_sib"]["expression_backend"],
    ) == ("study:31844290:721_221", 2, "study_rnaseq")

    # Specific source_tissue="lymph node" beats coarse canonical_organ="blood_immune"!
    assert (
        by_key["ms:s_lymph_node_specific"]["source_tissue"],
        by_key["ms:s_lymph_node_specific"]["expression_profile_id"],
        by_key["ms:s_lymph_node_specific"]["expression_match_tier"],
        by_key["ms:s_lymph_node_specific"]["expression_backend"],
        by_key["ms:s_lymph_node_specific"]["perturbation_mode"],
    ) == ("lymph_node", "HPA:lymph node", 5, "hpa_tissue", "")

    # Disease organ fallback works on generic source_tissue="other", NEVER on systemic Plasma.
    assert (
        by_key["ms:s_disease_brain"]["expression_profile_id"],
        by_key["ms:s_disease_brain"]["expression_match_tier"],
    ) == ("GTEx:Brain - Cortex", 5)
    assert (
        by_key["ms:s_plasma_no_fake"]["expression_profile_id"],
        by_key["ms:s_plasma_no_fake"]["expression_match_tier"],
    ) == ("", 6)

    # Monoallelic C1R is demoted to Tier 2 (HLA-transfected parental line).
    assert (
        by_key["ms:s_c1r_mono"]["expression_profile_id"],
        by_key["ms:s_c1r_mono"]["expression_match_tier"],
    ) == ("C1R", 2)

    # Canis lupus familiaris canonicalizes to Canis lupus; apm_perturbed="true" -> "other".
    assert (
        by_key["ms:s_dog_norm"]["species_apc"],
        by_key["ms:s_dog_norm"]["perturbation_mode"],
    ) == ("Canis lupus", "other")

    # Cross-species leak rejected + B6.ERAAP null normalized to Mus musculus + Mouse:spleen.
    assert (
        by_key["ms:s_mouse_leak"]["expression_profile_id"],
        by_key["ms:s_mouse_leak"]["expression_match_tier"],
        by_key["ms:s_mouse_leak"]["expression_backend"],
    ) == ("Mouse:spleen", 5, "mouse_rnaseq")
    assert (
        by_key["ms:s_eraap_null"]["species_apc"],
        by_key["ms:s_eraap_null"]["expression_profile_id"],
        by_key["ms:s_eraap_null"]["expression_match_tier"],
        by_key["ms:s_eraap_null"]["expression_backend"],
    ) == ("Mus musculus", "Mouse:spleen", 5, "mouse_rnaseq")

    # Negative verifier checks:
    # (a) Duplicate expression key must fail verify_release_dir().
    import json

    from hitlist.v2.schema import EXPRESSION_SCHEMA

    orig_samples_df = rel.samples.to_pandas()
    orig_expr = pq.read_table(out_dir / "expression.parquet")
    dup_expr = pa.concat_tables([orig_expr, orig_expr.slice(0, 1)])
    pq.write_table(dup_expr, out_dir / "expression.parquet", compression="zstd")
    mf_path = out_dir / "manifest.json"
    mf_doc = json.loads(mf_path.read_text(encoding="utf-8"))
    mf_doc["files"]["expression.parquet"]["size_bytes"] = (
        (out_dir / "expression.parquet").stat().st_size
    )
    mf_doc["files"]["expression.parquet"]["n_rows"] = dup_expr.num_rows
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)

    # (b) Out-of-range sum(tpm) on full-scale RNA profile (>= 5,000 rows, e.g. CAGE) must fail.
    n_fake = 5_000
    bad_cage = pa.Table.from_arrays(
        [
            pa.array(["Mouse:spleen"] * n_fake, type=pa.string()),
            pa.array(["rna_gene"] * n_fake, type=pa.string()),
            pa.array(["FAKE_CAGE"] * n_fake, type=pa.string()),
            pa.array(["tpm"] * n_fake, type=pa.string()),
            pa.array([f"ENSMUSG{i:011d}" for i in range(n_fake)], type=pa.string()),
            pa.array([f"G{i}" for i in range(n_fake)], type=pa.string()),
            pa.array([""] * n_fake, type=pa.string()),
            pa.array([""] * n_fake, type=pa.string()),
            pa.array([10.0] * n_fake, type=pa.float32()),
            pa.array([10.0] * n_fake, type=pa.float32()),  # sum = 50,000 << 500,000!
            pa.array([float(__import__("math").log2(11.0))] * n_fake, type=pa.float32()),
            pa.nulls(n_fake, type=pa.float32()),
            pa.nulls(n_fake, type=pa.float32()),
        ],
        schema=EXPRESSION_SCHEMA,
    )
    cage_expr = pa.concat_tables([orig_expr, bad_cage])
    pq.write_table(cage_expr, out_dir / "expression.parquet", compression="zstd")
    mf_doc["files"]["expression.parquet"]["size_bytes"] = (
        (out_dir / "expression.parquet").stat().st_size
    )
    mf_doc["files"]["expression.parquet"]["n_rows"] = cage_expr.num_rows
    mf_doc.setdefault("expression_sources", {})["FAKE_CAGE"] = {"quantity_type": "tpm"}
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="out-of-range sum\\(tpm\\)"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)

    # (b2) protein_coding_subset_of_full_tpm (#1834): 323k TPM across 5k+ protein-coding rows
    # (e.g. HPA v24 SK-LU-1) fails under full_transcriptome, passes under
    # protein_coding_subset_of_full_tpm, while 50k and 1.5M still fail even under subset scope.
    subset_323k = pa.Table.from_arrays(
        [
            pa.array(["Mouse:spleen"] * n_fake, type=pa.string()),
            pa.array(["rna_gene"] * n_fake, type=pa.string()),
            pa.array(["FAKE_SUBSET"] * n_fake, type=pa.string()),
            pa.array(["tpm"] * n_fake, type=pa.string()),
            pa.array([f"ENSMUSG{i:011d}" for i in range(n_fake)], type=pa.string()),
            pa.array([f"G{i}" for i in range(n_fake)], type=pa.string()),
            pa.array([""] * n_fake, type=pa.string()),
            pa.array([""] * n_fake, type=pa.string()),
            pa.array([64.6] * n_fake, type=pa.float32()),
            pa.array([64.6] * n_fake, type=pa.float32()),  # sum = 323,000
            pa.array([float(__import__("math").log2(65.6))] * n_fake, type=pa.float32()),
            pa.nulls(n_fake, type=pa.float32()),
            pa.nulls(n_fake, type=pa.float32()),
        ],
        schema=EXPRESSION_SCHEMA,
    )
    sub_expr = pa.concat_tables([orig_expr, subset_323k])
    pq.write_table(sub_expr, out_dir / "expression.parquet", compression="zstd")
    mf_doc["files"]["expression.parquet"]["size_bytes"] = (
        (out_dir / "expression.parquet").stat().st_size
    )
    mf_doc["files"]["expression.parquet"]["n_rows"] = sub_expr.num_rows
    mf_doc["expression_sources"].pop("FAKE_CAGE", None)
    mf_doc["expression_sources"]["FAKE_SUBSET"] = {
        "quantity_type": "tpm",
        "denominator_scope": "full_transcriptome",
    }
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 500,000\\.\\.1,150,000"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)

    mf_doc["expression_sources"]["FAKE_SUBSET"]["denominator_scope"] = (
        "protein_coding_subset_of_full_tpm"
    )
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)

    # 50k TPM still fails even under protein_coding_subset_of_full_tpm
    pq.write_table(cage_expr, out_dir / "expression.parquet", compression="zstd")
    mf_doc["files"]["expression.parquet"]["size_bytes"] = (
        (out_dir / "expression.parquet").stat().st_size
    )
    mf_doc["files"]["expression.parquet"]["n_rows"] = cage_expr.num_rows
    mf_doc["expression_sources"].pop("FAKE_SUBSET", None)
    mf_doc["expression_sources"]["FAKE_CAGE"] = {
        "quantity_type": "tpm",
        "denominator_scope": "protein_coding_subset_of_full_tpm",
    }
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 200,000\\.\\.1,150,000"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)
    mf_doc["expression_sources"].pop("FAKE_CAGE", None)

    # Restore clean expression.parquet before testing cross-species leak.
    pq.write_table(orig_expr, out_dir / "expression.parquet", compression="zstd")
    mf_doc["files"]["expression.parquet"]["size_bytes"] = (
        (out_dir / "expression.parquet").stat().st_size
    )
    mf_doc["files"]["expression.parquet"]["n_rows"] = orig_expr.num_rows

    # (c) Cross-species expression leak must fail verify_release_dir().
    tampered = orig_samples_df.copy()
    tampered.loc[tampered["sample_key"] == "ms:s_mouse_leak", "expression_profile_id"] = "K562"
    tampered.loc[tampered["sample_key"] == "ms:s_mouse_leak", "expression_backend"] = "depmap_rna"
    tampered.loc[tampered["sample_key"] == "ms:s_mouse_leak", "expression_match_tier"] = 3
    tampered_tbl = pa.Table.from_pandas(tampered, schema=SAMPLES_SCHEMA, preserve_index=False)
    pq.write_table(tampered_tbl, out_dir / "samples.parquet", compression="zstd")
    mf_doc["files"]["samples.parquet"]["size_bytes"] = (out_dir / "samples.parquet").stat().st_size
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Cross-species expression leak"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)

    # (d) Literal boolean string in samples.perturbation_mode must fail verify_release_dir().
    tampered_pm = orig_samples_df.copy()
    tampered_pm.loc[tampered_pm["sample_key"] == "ms:s_stopfer_palbo", "perturbation_mode"] = (
        "false"
    )
    pq.write_table(
        pa.Table.from_pandas(tampered_pm, schema=SAMPLES_SCHEMA, preserve_index=False),
        out_dir / "samples.parquet",
        compression="zstd",
    )
    mf_doc["files"]["samples.parquet"]["size_bytes"] = (out_dir / "samples.parquet").stat().st_size
    mf_path.write_text(json.dumps(mf_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="perturbation_mode"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)


def test_v2_schema_v7_vocab_multivertebrate_expression_and_insilico_filter(
    tmp_path: Path,
) -> None:
    """SCHEMA_VERSION=7: controlled vocab, 5-species reference_rnaseq, ptpm, manifest & in_silico filter."""
    from hitlist.v2.schema import SAMPLES_SCHEMA
    from hitlist.v2.vocab import (
        classify_disease_category,
        normalize_assay_detector,
        normalize_assay_mechanism,
        normalize_capture_clone_and_locus,
        normalize_dataset_id,
        normalize_digestion_enzyme,
        normalize_mhc_class_v2,
        normalize_perturbation_mode,
        normalize_source_tissue_and_organ,
    )

    # 1. Single-source-of-truth controlled vocabulary normalizers
    assert normalize_dataset_id("IEDB") == "iedb"
    assert normalize_dataset_id("VDJdb") == "vdjdb"
    assert normalize_mhc_class_v2("MHCI") == "I"
    assert normalize_mhc_class_v2("MHCII") == "II"
    assert normalize_source_tissue_and_organ("pancrease") == ("pancreas", "endocrine")
    assert normalize_source_tissue_and_organ("sinovial_fluid") == (
        "effusion_fluid",
        "systemic_fluid",
    )
    assert normalize_source_tissue_and_organ("Melanoma") == ("skin", "skin_integument")
    assert normalize_source_tissue_and_organ("EBV-LCL") == ("blood", "hematopoietic_immune")
    assert classify_disease_category("Aspergillosis") == "infectious_fungal"
    assert classify_disease_category("Plasmodium falciparum malaria") == "infectious_parasitic"
    assert classify_disease_category("Autoimmune hepatitis") == "autoimmune"
    assert classify_disease_category("Cutaneous melanoma") == "cancer"
    assert normalize_perturbation_mode("baseline") == "none"
    assert normalize_perturbation_mode("drug_or_inhibitor") == "inhibitor"
    assert normalize_perturbation_mode("false") == ""
    assert normalize_digestion_enzyme("Trypsin/P") == "trypsin"
    assert normalize_capture_clone_and_locus("HB-95; W6/32 (pan-HLA-I)", "") == ("W6/32", "HLA-I")
    assert normalize_capture_clone_and_locus("L243;HB-55;Tü39", "") == ("L243;Tu39", "HLA-II")
    assert normalize_capture_clone_and_locus("PT85A", "") == ("PT85A", "SLA-I")
    assert normalize_capture_clone_and_locus("IL-A88", "") == ("IL-A88", "BoLA-I")
    assert normalize_assay_mechanism("tetramer-sort") == "multimer_sort"
    assert normalize_assay_detector("dextramer_umi_sequencing") == "barcoded_multimer_sequencing"

    # 2. End-to-end v7 release: 5-species reference_rnaseq + ptpm + manifest["expression_sources"]
    #    + in_silico NetMHC predictions excluded from processing_assays.
    bundle = tmp_path / "bundle_v7"
    bundle.mkdir()
    pd.DataFrame(
        [
            {
                "line_key": "HeLa",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 31.0,
                "log2_tpm": 5.0,
            },
            {
                "line_key": "Bos taurus:spleen",
                "granularity": "gene",
                "backend": "reference_rnaseq",
                "source_id": "EBI_Cattle_EMTAB2798_gene",
                "gene_id": "ENSBTAG00000001069",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 15.0,
                "log2_tpm": 4.0,
            },
            {
                "line_key": "Gallus gallus:spleen",
                "granularity": "gene",
                "backend": "reference_rnaseq",
                "source_id": "EBI_Chicken_EMTAB2797_gene",
                "gene_id": "ENSGALG00000000001",
                "gene_name": "BF2",
                "transcript_id": "",
                "tpm": 63.0,
                "log2_tpm": 6.0,
            },
            {
                "line_key": "Rattus norvegicus:spleen",
                "granularity": "gene",
                "backend": "reference_rnaseq",
                "source_id": "EBI_Rat_EGEOD53960_gene",
                "gene_id": "ENSRNOG00000000001",
                "gene_name": "Tp53",
                "transcript_id": "",
                "tpm": 7.0,
                "log2_tpm": 3.0,
            },
            {
                "line_key": "Sus scrofa:spleen",
                "granularity": "gene",
                "backend": "reference_rnaseq",
                "source_id": "EBI_Pig_EMTAB5895_gene",
                "gene_id": "ENSSSCG00000000001",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 3.0,
                "log2_tpm": 2.0,
            },
        ]
    ).to_parquet(bundle / "line_expression.parquet", index=False)

    pd.DataFrame(
        [
            {
                "sample_id": "s_cow",
                "study_key": "cow_study",
                "source": "IEDB",
                "pmid": 30000001,
                "reference_year": 2022,
                "host_species": "Bos taurus",
                "mhc_species": "Bos taurus",
                "cell_line_name": "",
                "source_tissue": "Lymph node",
                "disease": "Theileria parva infection",
                "mhc_class": "MHCI",
                "mhc_allele_set": "HLA-A*02:01",
                "capture_clone": "IL-A88",
            },
            {
                "sample_id": "s_chicken",
                "study_key": "chicken_study",
                "source": "IEDB",
                "pmid": 30000002,
                "reference_year": 2023,
                "host_species": "Gallus gallus",
                "mhc_species": "Gallus gallus",
                "cell_line_name": "",
                "source_tissue": "Blood",
                "disease": "Healthy",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "capture_clone": "",
            },
            {
                "sample_id": "s_rat",
                "study_key": "rat_study",
                "source": "IEDB",
                "pmid": 30000003,
                "reference_year": 2021,
                "host_species": "Rattus norvegicus",
                "mhc_species": "Rattus norvegicus",
                "cell_line_name": "",
                "source_tissue": "Spleen",
                "disease": "Healthy",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "capture_clone": "",
            },
            {
                "sample_id": "s_pig",
                "study_key": "pig_study",
                "source": "IEDB",
                "pmid": 30000004,
                "reference_year": 2024,
                "host_species": "Sus scrofa",
                "mhc_species": "Sus scrofa",
                "cell_line_name": "",
                "source_tissue": "PBMC",
                "disease": "Influenza A",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "capture_clone": "PT85A",
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    pd.DataFrame(
        [
            {"sample_id": sid, "peptide": f"SLYNTVAT{c}"}
            for sid, c in [
                ("s_cow", "A"),
                ("s_chicken", "C"),
                ("s_rat", "D"),
                ("s_pig", "E"),
            ]
        ]
    ).to_parquet(bundle / "observations.parquet", index=False)

    pa_path = tmp_path / "processing_assays.parquet"
    pd.DataFrame(
        [
            {
                "source_dataset": "marijt_2018_teipp_panel",
                "pmid": 30327441,
                "reference_year": 2018,
                "species": "Homo sapiens",
                "peptide": "SLYNTVATL",
                "mhc_allele": "HLA-A*02:01",
                "mhc_class": "I",
                "assay_type": "in_silico_netmhc_predicted_hla_a2_ic50",
                "assay_mechanism": "in_silico_netmhc_prediction",
                "assay_detector": "netmhcpan",
                "value": 12.0,
                "unit": "nM",
            },
            {
                "source_dataset": "real_tap_panel",
                "pmid": 30327442,
                "reference_year": 2020,
                "species": "Homo sapiens",
                "peptide": "GILGFVFTL",
                "mhc_allele": "HLA-A*02:01",
                "mhc_class": "I",
                "assay_type": "tap_ic50",
                "assay_mechanism": "tap_transport",
                "assay_detector": "fluorescence",
                "value": 25.0,
                "unit": "nM",
            },
        ]
    ).to_parquet(pa_path, index=False)

    out_dir = tmp_path / "rel_v7"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=bundle,
        processing_assays_path=pa_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert manifest["schema_version"] == 13
    assert "fractionation" not in SAMPLES_SCHEMA.names
    assert "n_fractions" not in SAMPLES_SCHEMA.names
    assert {
        "DepMap_24Q4_gene",
        "EBI_Cattle_EMTAB2798_gene",
        "EBI_Chicken_EMTAB2797_gene",
        "EBI_Rat_EGEOD53960_gene",
        "EBI_Pig_EMTAB5895_gene",
    } <= set(manifest["expression_sources"])
    assert manifest["expression_sources"]["DepMap_24Q4_gene"]["quantity_type"] == "tpm"

    rel = hitlist.open_release(out_dir, verify_hashes=True)
    # in_silico NetMHC row was excluded; only real TAP row survives.
    proc_rows = rel.processing_assays().to_pylist()
    assert len(proc_rows) == 1
    assert proc_rows[0]["peptide"] == "GILGFVFTL"

    # Check DepMap gene rows got quantity_type="tpm" (full-transcriptome denominator, #1821)
    # and EBI non-human rows got "tpm".
    expr_df = rel.read_table("expression.parquet").to_pandas()
    assert set(expr_df.loc[expr_df["source_id"] == "DepMap_24Q4_gene", "quantity_type"]) == {"tpm"}
    assert set(
        expr_df.loc[expr_df["source_id"] == "EBI_Cattle_EMTAB2798_gene", "quantity_type"]
    ) == {"tpm"}

    # Check all 4 non-human vertebrate species linked cleanly to reference_rnaseq + vocab!
    by_key = {r["sample_key"]: r for r in rel.samples.to_pylist()}
    assert (
        by_key["ms:s_cow"]["dataset_id"],
        by_key["ms:s_cow"]["mhc_class"],
        by_key["ms:s_cow"]["source_tissue"],
        by_key["ms:s_cow"]["organ_system"],
        by_key["ms:s_cow"]["disease_category"],
        by_key["ms:s_cow"]["capture_clone"],
        by_key["ms:s_cow"]["mhc_capture_locus"],
        by_key["ms:s_cow"]["expression_profile_id"],
        by_key["ms:s_cow"]["expression_backend"],
    ) == (
        "iedb",
        "I",
        "lymph_node",
        "hematopoietic_immune",
        "infectious_parasitic",
        "IL-A88",
        "BoLA-I",
        "Bos taurus:spleen",
        "reference_rnaseq",
    )
    assert by_key["ms:s_chicken"]["expression_profile_id"] == "Gallus gallus:spleen"
    assert by_key["ms:s_rat"]["expression_profile_id"] == "Rattus norvegicus:spleen"
    assert (
        by_key["ms:s_pig"]["expression_profile_id"],
        by_key["ms:s_pig"]["mhc_capture_locus"],
        by_key["ms:s_pig"]["disease_category"],
    ) == ("Sus scrofa:spleen", "SLA-I", "infectious_viral")


def test_v2_schema_v8_chemistry_physics_splits_crystals_overlap_and_fbs(tmp_path: Path):
    """End-to-end SCHEMA_VERSION = 8 check (#1792, #1793, #1794, #1795, #1716, FBS fallback)."""
    bundle = tmp_path / "bundle_v8"
    bundle.mkdir()

    # 1. Curated cysteine chemistry studies in bundle/samples.parquet:
    #    - 33858848 (curated unalkylated/none/none overriding stale 'unknown')
    #    - 31844290 (Sarkizova 2020: mixed/none/lysis_only -> per-sample CAM vs Cysteinyl refinement!)
    pd.DataFrame(
        [
            {
                "sample_id": "s_33858848",
                "pmid": 33858848,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "alkylation_state": "unknown",
            },
            {
                "sample_id": "s_sark_cysmod",
                "pmid": 31844290,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "alkylation_state": "mixed",
            },
            {
                "sample_id": "s_sark_cam",
                "pmid": 31844290,
                "source": "iedb",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "alkylation_state": "mixed",
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    ms_obs_rows: list[dict[str, object]] = [
        {
            "sample_id": "s_33858848",
            "peptide": "SLYNTVATL",
            "peptide_modifications": "",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "pmid": 33858848,
            "source": "iedb",
        },
        # FBS bovine contaminant peptide present only in Bos taurus serum albumin (not human)
        {
            "sample_id": "s_33858848",
            "peptide": "LVNELTEFAK",
            "peptide_modifications": "",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "pmid": 33858848,
            "source": "iedb",
        },
    ]
    for k in range(12):
        ms_obs_rows.append(
            {
                "sample_id": "s_sark_cysmod",
                "peptide": f"CAAAAAAAA{chr(65 + k)}",
                "peptide_modifications": "CYSTL:C1",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 31844290,
                "source": "iedb",
            }
        )
        ms_obs_rows.append(
            {
                "sample_id": "s_sark_cam",
                "peptide": f"CBBBBBBBB{chr(65 + k)}",
                "peptide_modifications": "C:Carbamidomethyl",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 31844290,
                "source": "iedb",
            }
        )
    pd.DataFrame(ms_obs_rows).to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)

    # 2. Quantitative MS:
    #    - PMID 40113210 (Shapiro 2025): mhc_elution gets alkylated/none/lysis_only while its
    #      matched_bulk_proteomics arm stays unknown/unknown (no lysis-only bleed!).
    #    - 4 distinct RT+IM studies (1 large + 3 smaller) and 4 distinct RT-only studies to
    #      verify stratified unseen-study validation & test MS physics coverage (#1794).
    qms_rows: list[dict[str, object]] = [
        {
            "measurement_id": "shapiro_mhc",
            "dataset_id": "shapiro_2025_hap1",
            "pmid": 40113210,
            "sample_id": "hap1_mhc",
            "sample_label": "HAP1_WT",
            "condition_id": "WT",
            "measured_pool": "hla_class_i",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_class": "I",
            "organism_name": "Homo sapiens",
            "peptide": "SLYNTVATL",
            "alkylation_state": "alkylated",
            "value_status": "observed",
            "quantitative_value": 20.0,
        },
        {
            "measurement_id": "shapiro_bulk",
            "dataset_id": "shapiro_2025_hap1",
            "pmid": 40113210,
            "sample_id": "hap1_bulk",
            "sample_label": "HAP1_WCP",
            "condition_id": "WT",
            "measured_pool": "matched_bulk_proteomics",
            "mhc_allele_set": "",
            "mhc_class": "",
            "organism_name": "Homo sapiens",
            "peptide": "SLYNTVATL",
            "alkylation_state": "alkylated",
            "value_status": "observed",
            "quantitative_value": 25.0,
        },
    ]
    # 4 RT+IM cohorts: PMID 880001 has 25 rows (largest -> must stay in train!), 880002..880004 have 3 rows each
    for pmid_val, n_rows in ((880001, 25), (880002, 3), (880003, 3), (880004, 3)):
        for r_i in range(n_rows):
            qms_rows.append(
                {
                    "measurement_id": f"rtim_{pmid_val}_{r_i}",
                    "dataset_id": f"ds_rtim_{pmid_val}",
                    "pmid": pmid_val,
                    "sample_id": f"s_{pmid_val}",
                    "sample_label": f"lbl_{pmid_val}",
                    "condition_id": "WT",
                    "measured_pool": "hla_class_i",
                    "mhc_allele_set": "HLA-A*02:01",
                    "mhc_class": "I",
                    "organism_name": "Homo sapiens",
                    "peptide": f"GILGFVF{chr(65 + (r_i % 20))}{chr(65 + (pmid_val % 20))}",
                    "value_status": "observed",
                    "quantitative_value": 18.0 + r_i,
                    "retention_time_min": 30.0 + r_i,
                    "ion_mobility_inv_k0": 0.85 + 0.01 * r_i,
                }
            )
    # 4 RT-only cohorts: PMID 890001 has 25 rows (largest -> must stay in train!), 890002..890004 have 3 rows each
    for pmid_val, n_rows in ((890001, 25), (890002, 3), (890003, 3), (890004, 3)):
        for r_i in range(n_rows):
            qms_rows.append(
                {
                    "measurement_id": f"rt_{pmid_val}_{r_i}",
                    "dataset_id": f"ds_rt_{pmid_val}",
                    "pmid": pmid_val,
                    "sample_id": f"s_{pmid_val}",
                    "sample_label": f"lbl_{pmid_val}",
                    "condition_id": "WT",
                    "measured_pool": "hla_class_i",
                    "mhc_allele_set": "HLA-A*02:01",
                    "mhc_class": "I",
                    "organism_name": "Homo sapiens",
                    "peptide": f"NLVPMVA{chr(65 + (r_i % 20))}{chr(65 + (pmid_val % 20))}",
                    "value_status": "observed",
                    "quantitative_value": 19.0 + r_i,
                    "retention_time_min": 40.0 + r_i,
                    "ion_mobility_inv_k0": None,
                }
            )
    qms_path = tmp_path / "qms_v8.parquet"
    pd.DataFrame(qms_rows).to_parquet(qms_path, index=False)

    # 3. External benchmark overlap sets (#1716): HLApollo CSV + MHCPrime TSV.
    hlapollo_csv = tmp_path / "hlapollo.csv"
    hlapollo_csv.write_text("peptide,allele\nSLYNTVATL,HLA-A*02:01\n", encoding="utf-8")
    mhcprime_tsv = tmp_path / "mhcprime.tsv"
    mhcprime_tsv.write_text("sequence\tlabel\nSLYNTVATL\t1\nLVNELTEFAK\t1\n", encoding="utf-8")

    # 4. Proteomes: 1 human protein (with SLYNTVATL) + 1 Bos taurus protein (with LVNELTEFAK).
    prot_sources = [
        ProteomeSourceSpec(
            release_tag="ensembl_112",
            species="Homo sapiens",
            kind="records",
            is_default_background=True,
            priority=0,
            records=(
                ProteinRecord(
                    accession="ENSP000001",
                    sequence="AAAAASLYNTVATLGGGGG",
                    gene_id="ENSG000001",
                    gene_name="GAG1",
                    transcript_id="ENST000001",
                    is_canonical_transcript=True,
                ),
            ),
        ),
        ProteomeSourceSpec(
            release_tag="uniprot_bos_taurus",
            species="Bos taurus",
            kind="records",
            is_default_background=True,
            priority=5,
            records=(
                ProteinRecord(
                    accession="P02769",
                    sequence="MKWVTFISLLLLFSSAYSLVNELTEFAKTCVADESHAGCEK",
                    gene_id="ENSBTAG000001",
                    gene_name="ALB",
                    is_canonical_transcript=True,
                ),
            ),
        ),
    ]

    out_dir = tmp_path / "rel_v8"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=bundle,
        quantitative_ms_path=qms_path,
        hlapollo_path=hlapollo_csv,
        mhcprime_path=mhcprime_tsv,
        proteome_sources=prot_sources,
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert manifest["schema_version"] == 13

    rel = hitlist.open_release(out_dir, verify_hashes=True)
    s_df = rel.samples.to_pandas()
    by_key = {r["sample_key"]: r for r in rel.samples.to_pylist()}

    # A. Cysteine chemistry curation + per-sample refinement + bulk-arm isolation (#1792, #1793).
    assert (
        by_key["ms:s_33858848"]["ms_alkylation_state"],
        by_key["ms:s_33858848"]["ms_reduction_reagent"],
        by_key["ms:s_33858848"]["ms_alkylation_timing"],
    ) == ("unalkylated", "none", "none")
    assert (
        by_key["ms:s_sark_cysmod"]["ms_alkylation_state"],
        by_key["ms:s_sark_cysmod"]["ms_reduction_reagent"],
        by_key["ms:s_sark_cysmod"]["ms_alkylation_timing"],
    ) == ("open_cysteinylation", "none", "none")
    assert (
        by_key["ms:s_sark_cam"]["ms_alkylation_state"],
        by_key["ms:s_sark_cam"]["ms_reduction_reagent"],
        by_key["ms:s_sark_cam"]["ms_alkylation_timing"],
    ) == ("alkylated", "none", "lysis_only")

    shapiro_mhc = s_df[(s_df["pmid"] == 40113210) & (s_df["ms_scope"] == "mhc_elution")].iloc[0]
    shapiro_bulk = s_df[(s_df["pmid"] == 40113210) & (s_df["ms_scope"] == "bulk_shotgun")].iloc[0]
    assert (
        shapiro_mhc["ms_alkylation_state"],
        shapiro_mhc["ms_reduction_reagent"],
        shapiro_mhc["ms_alkylation_timing"],
    ) == ("alkylated", "none", "lysis_only")
    assert (
        shapiro_bulk["ms_reduction_reagent"],
        shapiro_bulk["ms_alkylation_timing"],
    ) == ("unknown", "unknown")

    # B. Stratified MS-physics splits (#1794): largest cohorts stay train, validation & test
    #    both receive unseen-study RT and TIMS 1/K0 rows with zero study leakage!
    rtim_splits = (
        s_df[s_df["pmid"].isin([880001, 880002, 880003, 880004])]
        .set_index("pmid")["split"]
        .to_dict()
    )
    assert rtim_splits[880001] == "train"
    assert set(rtim_splits.values()) == {"train", "validation", "test"}

    rt_splits = (
        s_df[s_df["pmid"].isin([890001, 890002, 890003, 890004])]
        .set_index("pmid")["split"]
        .to_dict()
    )
    assert rt_splits[890001] == "train"
    assert set(rt_splits.values()) == {"train", "validation", "test"}

    ms_df = (
        rel.mhc_ms_peptides()
        .to_pandas()
        .merge(s_df[["sample_id", "split"]], on="sample_id", how="left")
    )
    for sp in ("train", "validation", "test"):
        sub = ms_df[ms_df["split"] == sp]
        assert int(sub["retention_time_min"].notna().sum()) > 0
        assert int(sub["ion_mobility_inv_k0"].notna().sum()) > 0

    # C. First-class structural_registers.parquet auto-loaded from packaged CC0 PDB table (#1795).
    sr_all = rel.structural_registers()
    assert sr_all.num_rows >= 600
    sr_df = sr_all.to_pandas()
    assert "Gorilla gorilla" not in set(sr_df["species"].tolist())
    for mcls in ("I", "II"):
        assert set(sr_df.loc[sr_df["mhc_class"] == mcls, "split"]) == {
            "train",
            "validation",
            "test",
        }
    # HLA-A*02:01 in structural_registers links to mhc_id in mhc.parquet!
    a02_mids = sr_df.loc[sr_df["mhc_allele"] == "HLA-A*02:01", "mhc_id"].dropna().unique().tolist()
    assert len(a02_mids) == 1

    # D. Training-set overlap (#1716, SCHEMA_VERSION = 9): HLApollo & MHCPrime populate training_set_overlap.
    sl9_flags = ms_df.loc[ms_df["peptide"] == "SLYNTVATL", "training_set_overlap"].iloc[0]
    assert "hlapollo" in list(sl9_flags)
    assert "mhcprime" in list(sl9_flags)
    fbs_flags = ms_df.loc[ms_df["peptide"] == "LVNELTEFAK", "training_set_overlap"].iloc[0]
    assert "mhcprime" in list(fbs_flags)
    assert "hlapollo" not in list(fbs_flags)

    # E. FBS Bos taurus fallback maps LVNELTEFAK honestly to Bos taurus (never mislabeled human).
    pm_df = rel.peptide_mappings.to_pandas().merge(
        rel.proteins.to_pandas()[["protein_id", "species", "canonical_accession"]],
        on="protein_id",
        how="left",
    )
    assert set(pm_df.loc[pm_df["peptide"] == "SLYNTVATL", "species"]) == {"Homo sapiens"}
    assert set(pm_df.loc[pm_df["peptide"] == "LVNELTEFAK", "species"]) == {"Bos taurus"}
    assert set(pm_df.loc[pm_df["peptide"] == "LVNELTEFAK", "canonical_accession"]) == {"P02769"}


def test_v2_class2_stability_covariates_qc_and_biophysical_dm_pairs_1783(tmp_path: Path) -> None:
    """#1783: v2 target/unit QC routing, SDS endpoint, biophysical covariates & DM pairs."""
    bundle = tmp_path / "bundle_1783"
    bundle.mkdir()
    pd.DataFrame(
        [
            # 1. Yin 2012 intrinsic (-HLA-DM) + expanded (+1.0 uM HLA-DM) half-life pair
            {
                "evidence_row_id": "iedb:2008709",
                "source": "iedb",
                "peptide": "ARHYGVNLNTLPLPNVDL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Vaccinia virus",
                "pmid": 22966084,
                "reference_iri": "http://www.iedb.org/reference/1026928",
                "assay_iri": "http://www.iedb.org/assay/2008709",
                "source_record_id": "iedb:2008709",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": (
                    "The dissociation rate changed to 109 in the presence of HLA-DM."
                ),
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 256.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "iedb:2008709:hla_dm_arm",
                "source": "iedb_comparator_arm",
                "peptide": "ARHYGVNLNTLPLPNVDL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Vaccinia virus",
                "pmid": 22966084,
                "reference_iri": "http://www.iedb.org/reference/1026928",
                "assay_iri": "http://www.iedb.org/assay/2008709#hla_dm_arm",
                "source_record_id": "iedb:2008709:hla_dm_arm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": (
                    "Paired 1 uM HLA-DM catalyzed dissociation half-life measured "
                    "in the presence of 1 uM HLA-DM at pH 5.5, 37 °C, 50 mM NaCl."
                ),
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 109.0,
                "qualitative_measurement": "Positive",
            },
            # 2. Abualrous 2023 paired k_off (min^-1 -> 1/s) -DM vs +150 nM DM
            {
                "evidence_row_id": "PMC10522485:ST1:DRB1_0101:koff_no_dm",
                "source": "pmc_open_stability",
                "peptide": "KPVSKMRMATPLLMQALPM",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRA*01:01/DRB1*01:01",
                "mhc_restriction": "HLA-DRA*01:01/DRB1*01:01",
                "reported_mhc_construct": "HLA-DRA*01:01/DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 37142807,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/37142807/",
                "assay_iri": "",
                "source_record_id": "PMC10522485:ST1:DRB1_0101:koff_no_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": (
                    "Intrinsic peptide dissociation off-rate at pH 5.2, 37 °C, without HLA-DM."
                ),
                "response_measured": "off rate",
                "measurement_units": "min^-1",
                "measurement_inequality": "=",
                "quantitative_value": 0.000636,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "PMC10522485:ST1:DRB1_0101:koff_150nm_dm",
                "source": "pmc_open_stability",
                "peptide": "KPVSKMRMATPLLMQALPM",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRA*01:01/DRB1*01:01",
                "mhc_restriction": "HLA-DRA*01:01/DRB1*01:01",
                "reported_mhc_construct": "HLA-DRA*01:01/DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 37142807,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/37142807/",
                "assay_iri": "",
                "source_record_id": "PMC10522485:ST1:DRB1_0101:koff_150nm_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": (
                    "HLA-DM catalyzed dissociation off-rate at pH 5.2, 37 °C, "
                    "in the presence of 150 nM HLA-DM."
                ),
                "response_measured": "off rate",
                "measurement_units": "min^-1",
                "measurement_inequality": "=",
                "quantitative_value": 0.00512,
                "qualitative_measurement": "Positive",
            },
            # 3. PMID 22394599 ProImmune REVEAL inverted t1/2_on -> routed to t_half_association!
            {
                "evidence_row_id": "iedb:1957061",
                "source": "iedb",
                "peptide": "AWPKMHTVNGYVNRS",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 22394599,
                "reference_iri": "http://www.iedb.org/reference/1025139",
                "assay_iri": "http://www.iedb.org/assay/1957061",
                "source_record_id": "iedb:1957061",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "",
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 25.8,
                "qualitative_measurement": "Positive-High",
            },
            # 4. PMID 21257290 Table 4 k_off 3600x conflict -> unit_review_status propagated
            {
                "evidence_row_id": "iedb:1820994",
                "source": "iedb",
                "peptide": "NFFRMVISNPAATHQ",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 21257290,
                "reference_iri": "http://www.iedb.org/reference/1021697",
                "assay_iri": "http://www.iedb.org/assay/1820994",
                "source_record_id": "iedb:1820994",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "",
                "response_measured": "off rate",
                "measurement_units": "1/s",
                "measurement_inequality": "=",
                "quantitative_value": 10.8,
                "qualitative_measurement": "Positive",
            },
            # 5. Gentle SDS-PAGE dimer stability -> distinct sds_dimer_stability endpoint
            {
                "evidence_row_id": "sds:test:1",
                "source": "pmc_open_stability",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "pmid": 99999901,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999901/",
                "assay_iri": "",
                "source_record_id": "sds:test:1",
                "assay_method": "purified MHC/direct/gel",
                "assay_comments": "Gentle SDS-PAGE dimer stability at pH 7.4, without HLA-DM.",
                "response_measured": "SDS dimer stability",
                "measurement_units": "fraction_sds_stable",
                "measurement_inequality": "=",
                "quantitative_value": 0.92,
                "qualitative_measurement": "Positive",
            },
            # 6. Covalently tethered peptide-(G4S)3-beta construct -> covalent_sct_display (#1783 audit)
            {
                "evidence_row_id": "PMC8101999:F2:MDV_gH:tm",
                "source": "pmc_open_stability",
                "peptide": "GVLFYMPTSHVQQMTF",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "Gaga-BLB2*02:01 covalent peptide-(G4S)3-beta single-chain construct",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Marek's disease virus",
                "pmid": 33901176,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/33901176/",
                "assay_iri": "",
                "source_record_id": "PMC8101999:F2:MDV_gH:tm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Tm of covalently tethered (G4S)3 single-chain construct in pH 8.0 buffer without HLA-DM.",
                "response_measured": "50% dissociation temperature",
                "measurement_units": "°C",
                "measurement_inequality": "=",
                "quantitative_value": 69.0,
                "qualitative_measurement": "Positive",
            },
            # 7. Parra-Lopez 2014 paired +/- HLA-DM Kd -> dm_editing_kinetics log2_kd_ratio (#1783 audit)
            {
                "evidence_row_id": "PMC4077652:T2:QNT5:kd_no_dm",
                "source": "pmc_open_stability",
                "peptide": "QNSLSTEWSPCSVT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Plasmodium falciparum",
                "pmid": 24983460,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/24983460/",
                "assay_iri": "",
                "source_record_id": "PMC4077652:T2:QNT5:kd_no_dm",
                "assay_method": "purified MHC/direct/ELISA",
                "assay_comments": "Apparent Kd at 37 °C, pH 5.4, without HLA-DM (PMC4077652 Table 2).",
                "response_measured": "dissociation constant KD",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 504.23,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "PMC4077652:T2:QNT5:kd_dm",
                "source": "pmc_open_stability",
                "peptide": "QNSLSTEWSPCSVT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Plasmodium falciparum",
                "pmid": 24983460,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/24983460/",
                "assay_iri": "",
                "source_record_id": "PMC4077652:T2:QNT5:kd_dm",
                "assay_method": "purified MHC/direct/ELISA",
                "assay_comments": "Apparent Kd at 37 °C, pH 5.4, in the presence of HLA-DM (PMC4077652 Table 2).",
                "response_measured": "dissociation constant KD",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 714.1,
                "qualitative_measurement": "Positive",
            },
            # 8. Modified vs unmodified chemical form (#1783): MUST NOT cross-pair!
            {
                "evidence_row_id": "dm_chem:unmod:no_dm",
                "source": "pmc_open_stability",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "pmid": 99999902,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999902/",
                "assay_iri": "",
                "source_record_id": "dm_chem:unmod:no_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Intrinsic half-life at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 8.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_chem:unmod:plus_dm",
                "source": "pmc_open_stability",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "pmid": 99999902,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999902/",
                "assay_iri": "",
                "source_record_id": "dm_chem:unmod:plus_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Half-life at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 2.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_chem:mod:plus_dm",
                "source": "pmc_open_stability",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "Oxidation@M1",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "pmid": 99999902,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999902/",
                "assay_iri": "",
                "source_record_id": "dm_chem:mod:plus_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Half-life at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 4.0,
                "qualitative_measurement": "Positive",
            },
            # 9. Swapped exact values (A=8, B=2 -> +2.0) on IC50 +HLA-DM vs -HLA-DM
            {
                "evidence_row_id": "dm_ic50:no_dm",
                "source": "pmc_open_stability",
                "peptide": "GELIGILNAAKVPAD",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999903,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999903/",
                "assay_iri": "",
                "source_record_id": "dm_ic50:no_dm",
                "assay_method": "purified MHC/competitive/fluorescence",
                "assay_comments": "IC50 at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 2.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_ic50:plus_dm",
                "source": "pmc_open_stability",
                "peptide": "GELIGILNAAKVPAD",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999903,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999903/",
                "assay_iri": "",
                "source_record_id": "dm_ic50:plus_dm",
                "assay_method": "purified MHC/competitive/fluorescence",
                "assay_comments": "IC50 at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 8.0,
                "qualitative_measurement": "Positive",
            },
            # 10. One-sided censored ratios (left_censored + right_censored)
            {
                "evidence_row_id": "dm_censor_left:no_dm",
                "source": "pmc_open_stability",
                "peptide": "CENSORLEFTPEPTI",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999904,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999904/",
                "assay_iri": "",
                "source_record_id": "dm_censor_left:no_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Intrinsic half-life at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 8.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_censor_left:plus_dm",
                "source": "pmc_open_stability",
                "peptide": "CENSORLEFTPEPTI",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999904,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999904/",
                "assay_iri": "",
                "source_record_id": "dm_censor_left:plus_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Half-life at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "<",
                "quantitative_value": 2.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_censor_right:no_dm",
                "source": "pmc_open_stability",
                "peptide": "CENSORRIGHTPEPT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999904,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999904/",
                "assay_iri": "",
                "source_record_id": "dm_censor_right:no_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Intrinsic half-life at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 2.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "dm_censor_right:plus_dm",
                "source": "pmc_open_stability",
                "peptide": "CENSORRIGHTPEPT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999904,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999904/",
                "assay_iri": "",
                "source_record_id": "dm_censor_right:plus_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Half-life at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": ">",
                "quantitative_value": 8.0,
                "qualitative_measurement": "Positive",
            },
            # 11. Ambiguous incompatible intrinsic controls (two distinct -DM values, no explicit link) -> skipped & counted!
            {
                "evidence_row_id": "ambig_ctrl_1",
                "source": "pmc_open_stability",
                "peptide": "AMBIGUOUSDMCTRL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999905,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999905/",
                "assay_iri": "",
                "source_record_id": "ambig_ctrl_1",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Intrinsic half-life at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 10.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "ambig_ctrl_2",
                "source": "pmc_open_stability",
                "peptide": "AMBIGUOUSDMCTRL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999905,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999905/",
                "assay_iri": "",
                "source_record_id": "ambig_ctrl_2",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Intrinsic half-life at pH 5.5, 37 °C, without HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 40.0,
                "qualitative_measurement": "Positive",
            },
            {
                "evidence_row_id": "ambig_plus_dm",
                "source": "pmc_open_stability",
                "peptide": "AMBIGUOUSDMCTRL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_restriction": "HLA-DRB1*01:01",
                "reported_mhc_construct": "HLA-DRB1*01:01",
                "is_mutant_mhc": False,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 99999905,
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/99999905/",
                "assay_iri": "",
                "source_record_id": "ambig_plus_dm",
                "assay_method": "purified MHC/direct/fluorescence",
                "assay_comments": "Half-life at pH 5.5, 37 °C, in the presence of 1 uM HLA-DM.",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 5.0,
                "qualitative_measurement": "Positive",
            },
        ]
    ).to_parquet(bundle / "binding.parquet", index=False)

    out_dir = tmp_path / "rel_1783"
    build_v2_release(
        out_dir,
        bundle_dir=bundle,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    pmhc = rel.pmhc_assays().to_pandas().set_index("source_record_id")
    samps = rel.samples.to_pandas().set_index("sample_id")
    pairs = rel.paired_comparisons().to_pandas()

    # Target QC routing (#1718): PMID 22394599 routed out of dissociation t_half!
    assert pmhc.loc["iedb:1957061", "endpoint"] == "t_half_association"
    assert pmhc.loc["iedb:1957061", "value"] == pytest.approx(25.8 / 60.0)
    # Unit QC propagation (#1243): PMID 21257290 3600x conflict preserved as non-verified!
    assert pmhc.loc["iedb:1820994", "unit_review_status"] == "unit_suspect_rate_scale_conflict"
    # SDS-PAGE dimer stability stays distinct from t_half & tm (#1783)
    assert pmhc.loc["sds:test:1", "endpoint"] == "sds_dimer_stability"
    assert pmhc.loc["sds:test:1", "unit"] == "fraction_sds_stable"
    assert pmhc.loc["sds:test:1", "value"] == pytest.approx(0.92)
    # Covalently tethered peptide-beta construct routed to covalent_sct_display / single_chain_trimer
    sid_cov = int(pmhc.loc["PMC8101999:F2:MDV_gH:tm", "sample_id"])
    assert samps.loc[sid_cov, "processing_pathway"] == "covalent_sct_display"
    assert samps.loc[sid_cov, "delivery_mode"] == "single_chain_trimer"
    assert samps.loc[sid_cov, "assay_preparation"] == "purified"
    # k_off min^-1 standardized to 1/s
    assert pmhc.loc["PMC10522485:ST1:DRB1_0101:koff_no_dm", "unit"] == "1/s"
    assert pmhc.loc["PMC10522485:ST1:DRB1_0101:koff_no_dm", "value"] == pytest.approx(
        0.000636 / 60.0
    )

    # Biophysical covariates propagated onto distinct +HLA-DM vs -HLA-DM samples!
    sid_yin_no = int(pmhc.loc["iedb:2008709", "sample_id"])
    sid_yin_dm = int(pmhc.loc["iedb:2008709:hla_dm_arm", "sample_id"])
    assert sid_yin_no != sid_yin_dm
    assert samps.loc[sid_yin_no, "active_machinery"] == ""
    assert samps.loc[sid_yin_no, "absent_machinery"] == "HLA-DM"
    assert samps.loc[sid_yin_no, "ph"] == pytest.approx(5.5)
    assert samps.loc[sid_yin_no, "temperature_c"] == pytest.approx(37.0)
    assert samps.loc[sid_yin_dm, "active_machinery"] == "HLA-DM"
    assert samps.loc[sid_yin_dm, "absent_machinery"] == ""
    assert samps.loc[sid_yin_dm, "ph"] == pytest.approx(5.5)

    # Biophysical +HLA-DM / -HLA-DM pairs emitted cleanly under dm_editing_kinetics
    # with explicit physical ratio units (so k_off, kd, ic50 & t_half signs never mix with cellular MS)!
    assert len(pairs) == 7
    assert set(pairs["comparison_type"]) == {"dm_editing_kinetics"}
    assert set(pairs["perturbation_target"]) == {"HLA-DM"}
    # Ambiguous incompatible intrinsic controls skipped & counted cleanly (#1783)
    assert "AMBIGUOUSDMCTRL" not in set(pairs["peptide"])
    assert rel.manifest["paired_comparisons_summary"]["n_dm_skipped_ambiguous_controls"] == 1
    assert rel.manifest["paired_comparisons_summary"]["n_dm_editing_kinetics_pairs"] == 7

    by_pep = pairs.set_index("peptide")
    assert by_pep.loc["ARHYGVNLNTLPLPNVDL", "condition_a"] == "plus_hla_dm_1uM"
    assert by_pep.loc["ARHYGVNLNTLPLPNVDL", "condition_b"] == "intrinsic_no_dm"
    assert by_pep.loc["ARHYGVNLNTLPLPNVDL", "delta_unit"] == "log2_t_half_ratio"
    import math

    assert by_pep.loc["ARHYGVNLNTLPLPNVDL", "delta_value"] == pytest.approx(
        math.log2(109.0 / 256.0), rel=1e-4
    )
    assert by_pep.loc["KPVSKMRMATPLLMQALPM", "condition_a"] == "plus_hla_dm_0.15uM"
    assert by_pep.loc["KPVSKMRMATPLLMQALPM", "delta_unit"] == "log2_k_off_ratio"
    assert by_pep.loc["KPVSKMRMATPLLMQALPM", "delta_value"] == pytest.approx(
        math.log2(0.00512 / 0.000636), rel=1e-4
    )
    assert by_pep.loc["QNSLSTEWSPCSVT", "delta_unit"] == "log2_kd_ratio"
    assert by_pep.loc["QNSLSTEWSPCSVT", "delta_value"] == pytest.approx(
        math.log2(714.1 / 504.23), rel=1e-4
    )

    # Chemical identity respected: only unmodified PKYVKQNTLKLAT pairs (A=2, B=8 -> -2.0);
    # modified Oxidation@M1 +DM row never cross-pairs with unmodified intrinsic control!
    assert by_pep.loc["PKYVKQNTLKLAT", "peptide_proforma"] == "PKYVKQNTLKLAT"
    assert by_pep.loc["PKYVKQNTLKLAT", "delta_value"] == pytest.approx(-2.0)
    assert by_pep.loc["PKYVKQNTLKLAT", "fc_censor_status"] == "exact"

    # Swapped exact values on IC50 pair: A=8, B=2 -> +2.0 under log2_ic50_ratio
    assert by_pep.loc["GELIGILNAAKVPAD", "delta_unit"] == "log2_ic50_ratio"
    assert by_pep.loc["GELIGILNAAKVPAD", "delta_value"] == pytest.approx(2.0)
    assert by_pep.loc["GELIGILNAAKVPAD", "fc_censor_status"] == "exact"

    # Censored one-sided ratios preserve exact censor direction
    assert by_pep.loc["CENSORLEFTPEPTI", "fc_censor_status"] == "left_censored"
    assert pd.isna(by_pep.loc["CENSORLEFTPEPTI", "delta_value"])
    assert by_pep.loc["CENSORLEFTPEPTI", "target_log2_fc"] == pytest.approx(-2.0)
    assert by_pep.loc["CENSORRIGHTPEPT", "fc_censor_status"] == "right_censored"
    assert pd.isna(by_pep.loc["CENSORRIGHTPEPT", "delta_value"])
    assert by_pep.loc["CENSORRIGHTPEPT", "target_log2_fc"] == pytest.approx(2.0)

    # Both arm obs_ids resolve back to matching endpoints in pmhc_assays
    pmhc_by_oid = rel.pmhc_assays().to_pandas().set_index("obs_id")
    for _, prow in pairs.iterrows():
        ep_a = pmhc_by_oid.loc[int(prow["obs_id_a"]), "endpoint"]
        ep_b = pmhc_by_oid.loc[int(prow["obs_id_b"]), "endpoint"]
        assert ep_a == ep_b
        assert prow["delta_unit"] == f"log2_{ep_a}_ratio"

    # Split/sample filter excludes a pair whenever either arm is outside requested sample_ids
    only_a = rel.paired_comparisons(sample_ids=[int(by_pep.loc["PKYVKQNTLKLAT", "sample_id_a"])])
    assert only_a.num_rows == 0
    both_ab = rel.paired_comparisons(
        sample_ids=[
            int(by_pep.loc["PKYVKQNTLKLAT", "sample_id_a"]),
            int(by_pep.loc["PKYVKQNTLKLAT", "sample_id_b"]),
        ]
    )
    assert both_ab.num_rows == 1

    # Reversing input row order produces deterministic identical paired comparisons!
    bundle_rev = tmp_path / "bundle_1783_rev"
    bundle_rev.mkdir()
    orig_df = pd.read_parquet(bundle / "binding.parquet")
    orig_df.iloc[::-1].reset_index(drop=True).to_parquet(
        bundle_rev / "binding.parquet", index=False
    )
    out_rev = tmp_path / "rel_1783_rev"
    build_v2_release(
        out_rev,
        bundle_dir=bundle_rev,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel_rev = hitlist.open_release(out_rev, verify_hashes=True)
    pairs_rev = rel_rev.paired_comparisons().to_pandas()
    compare_cols = [
        "comparison_type",
        "peptide",
        "peptide_proforma",
        "condition_a",
        "condition_b",
        "value_a",
        "value_b",
        "delta_value",
        "delta_unit",
        "fc_censor_status",
        "target_log2_fc",
    ]
    pd.testing.assert_frame_equal(
        pairs[compare_cols].reset_index(drop=True),
        pairs_rev[compare_cols].reset_index(drop=True),
    )
    assert rel_rev.manifest["paired_comparisons_summary"]["n_dm_skipped_ambiguous_controls"] == 1


def test_v2_training_set_overlap_registry_parsers_and_decoy_exclusion(tmp_path: Path) -> None:
    """SCHEMA_VERSION = 9: training_set_overlap rename, flat versioned flags, and positive-only EL filtering."""
    import bz2
    import io
    import tarfile

    import hitlist
    from hitlist.v2.collate import (
        build_v2_release,
        load_training_set_overlap_registry,
    )

    reg = load_training_set_overlap_registry()
    expected_keys = {
        "mhcflurry_1",
        "mhcflurry_2_0",
        "mhcflurry_2_3",
        "netmhcpan_4_0",
        "netmhcpan_4_1",
        "netmhcpan_4_2",
        "netmhciipan_4_0",
        "netmhciipan_4_1",
        "netmhciipan_4_2",
        "netmhciipan_4_3",
        "netmhcstabpan_1_0",
        "hlapollo",
        "mhcprime",
        "kim2014",
    }
    assert expected_keys <= set(reg)
    # Flat per-version flags only (no sub-head splits).
    assert not any(k.endswith(("_affinity", "_processing", "_finetune")) for k in reg)

    # 1. Synthetic NetMHCpan-4.2 tarball (BA all rows, EL positive-only, IEDB/CEDAR fine-tune).
    nmp42 = tmp_path / "netmhcpan_4_2.tar.gz"
    with tarfile.open(nmp42, "w:gz") as tf:
        for name, body in (
            ("NetMHCpan_train/c000_ba", "NMPAPWSVL 0.85 HLA-A*02:01\nNMPANEWVL 0.00 HLA-A*02:01\n"),
            ("NetMHCpan_train/c000_el", "NMPELPWSV 1 sample_A02\nNMPELDECY 0 sample_A02\n"),
            ("NetMHCpan_train/c000_iedb", "NMPIEDPVL 1 HLA-A*02:01\n"),
            ("NetMHCpan_train/c000_cedar", "NMPCEDARV 1 HLA-A*02:01\n"),
        ):
            raw = body.encode("utf-8")
            ti = tarfile.TarInfo(name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    # 2. Synthetic MHCflurry 1.2 (data_curated) & 2.0 (data_curated with expression/ skipped).
    mf1 = tmp_path / "mhcflurry_1.tar.bz2"
    with tarfile.open(mf1, "w:bz2") as tf:
        raw = bz2.compress(b"allele,peptide,measurement_value\nHLA-A*02:01,MFWNEPEPV,120.0\n")
        ti = tarfile.TarInfo("curated_training_data.with_mass_spec.csv.bz2")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))

    mf20 = tmp_path / "mhcflurry_2_0.tar.bz2"
    with tarfile.open(mf20, "w:bz2") as tf:
        for name, csv_bytes in (
            (
                "curated_training_data.csv.bz2",
                (
                    b"allele,peptide,measurement_value\n"
                    b"HLA-A*02:01,MFTWAAAPV,50.0\n"
                    b"HLA-DRB1*01:01,MFTWADRBV,50.0\n"
                    b"HLA-A*02:01,MFTWALONGSIXTEEN,50.0\n"
                ),
            ),
            (
                "ms.by_pmid.csv.bz2",
                b"pmid,peptide,format,mhc_class\n31844290,MFTWAMSPV,MONOALLELIC,I\n31495665,MFTWACLSII,MONOALLELIC,II\n",
            ),
            ("expression/tpms.csv.bz2", b"peptide,tpm\nSHWFLDSKP,10.0\n"),
        ):
            raw = bz2.compress(csv_bytes)
            ti = tarfile.TarInfo(name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    # 3. Synthetic MHCPrime CSV with label=1 (hit) and label=0 (synthetic decoy).
    mhcprime_csv = tmp_path / "mhcprime.csv"
    mhcprime_csv.write_text(
        ",seq,allele,label\n0,PRIMEHITV,A0201,1\n1,PRIMEDECY,A0201,0\n", encoding="utf-8"
    )

    # 4. Synthetic NetMHCstabpan-1.0 Stability.txt
    stab_txt = tmp_path / "Stability.txt"
    stab_txt.write_text("HLA\tPep\tThalf\nHLA-A*02:01 STAPEPVLK 4.5\n", encoding="utf-8")

    # 5. Build a minimal hermetic bundle containing all test peptides.
    bundle = tmp_path / "bundle_v9"
    bundle.mkdir()
    test_peps = [
        "NMPAPWSVL",
        "NMPANEWVL",
        "NMPELPWSV",
        "NMPELDECY",
        "NMPIEDPVL",
        "NMPCEDARV",
        "MFWNEPEPV",
        "MFTWAAAPV",
        "MFTWADRBV",
        "MFTWALONGSIXTEEN",
        "MFTWAMSPV",
        "MFTWACLSII",
        "SHWFLDSKP",
        "PRIMEHITV",
        "PRIMEDECY",
        "STAPEPVLK",
    ]
    pd.DataFrame(
        [
            {
                "evidence_row_id": f"iedb:{i}",
                "source": "iedb",
                "peptide": p,
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 31844290,
                "reference_year": 2020,
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "is_monoallelic": True,
                "sample_id": "S_V9",
            }
            for i, p in enumerate(test_peps)
        ]
    ).to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "S_V9",
                "pmid": 31844290,
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "is_monoallelic": True,
            }
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    out_dir = tmp_path / "rel_v9"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=bundle,
        training_set_overlaps={
            "netmhcpan_4_2": nmp42,
            "mhcflurry_1": mf1,
            "mhcflurry_2_0": mf20,
            "mhcprime": mhcprime_csv,
            "netmhcstabpan_1_0": stab_txt,
        },
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert manifest["schema_version"] == 13
    tso_meta = manifest["training_set_overlap_sources"]
    assert tso_meta["netmhcpan_4_2"]["status"] == "loaded"
    assert tso_meta["netmhcpan_4_2"]["n_unique_peptides"] == 5
    assert tso_meta["mhcflurry_1"]["status"] == "loaded"
    assert tso_meta["mhcflurry_2_0"]["status"] == "loaded"
    assert tso_meta["mhcflurry_2_0"]["n_unique_peptides"] == 2
    assert tso_meta["mhcprime"]["status"] == "loaded"
    assert tso_meta["mhcprime"]["n_unique_peptides"] == 1
    assert tso_meta["netmhcstabpan_1_0"]["status"] == "loaded"
    assert tso_meta["netmhcpan_4_1"]["status"] == "not_fetched"

    rel = hitlist.open_release(out_dir, verify_hashes=True)
    ms_df = rel.mhc_ms_peptides().to_pandas().set_index("peptide")
    assert "training_set_overlap" in ms_df.columns
    assert "external_overlap_flags" not in ms_df.columns
    # NetMHCpan-4.2: BA pos & neg + EL pos + IEDB + CEDAR flagged; EL synthetic decoy NOT flagged!
    for p in ("NMPAPWSVL", "NMPANEWVL", "NMPELPWSV", "NMPIEDPVL", "NMPCEDARV"):
        assert "netmhcpan_4_2" in list(ms_df.loc[p, "training_set_overlap"])
    assert "netmhcpan_4_2" not in list(ms_df.loc["NMPELDECY", "training_set_overlap"])
    # MHCflurry 1.2 & 2.0: Class I 8-15mer BA+MS flagged; Class II alleles/rows, >15mers & expression/ skipped!
    assert "mhcflurry_1" in list(ms_df.loc["MFWNEPEPV", "training_set_overlap"])
    assert "mhcflurry_2_0" in list(ms_df.loc["MFTWAAAPV", "training_set_overlap"])
    assert "mhcflurry_2_0" in list(ms_df.loc["MFTWAMSPV", "training_set_overlap"])
    assert list(ms_df.loc["MFTWADRBV", "training_set_overlap"]) == []
    assert list(ms_df.loc["MFTWALONGSIXTEEN", "training_set_overlap"]) == []
    assert list(ms_df.loc["MFTWACLSII", "training_set_overlap"]) == []
    assert list(ms_df.loc["SHWFLDSKP", "training_set_overlap"]) == []
    # MHCPrime: positive hit flagged; label=0 decoy NOT flagged!
    assert "mhcprime" in list(ms_df.loc["PRIMEHITV", "training_set_overlap"])
    assert list(ms_df.loc["PRIMEDECY", "training_set_overlap"]) == []
    # NetMHCstabpan-1.0 flagged
    assert "netmhcstabpan_1_0" in list(ms_df.loc["STAPEPVLK", "training_set_overlap"])

    # Vectorized exclude_training_set_overlap filter excludes all 5 NetMHCpan-4.2 peptides cleanly.
    filtered = rel.mhc_ms_peptides(exclude_training_set_overlap=["netmhcpan_4_2"])
    assert filtered.num_rows == len(test_peps) - 5
    assert "NMPELDECY" in set(filtered.column("peptide").to_pylist())
    assert "NMPELPWSV" not in set(filtered.column("peptide").to_pylist())


def test_mhcseqs_catalog_metadata_recorded_in_v2_manifest_1738(tmp_path: Path) -> None:
    """#1738: record mhcseqs catalog version and mhc-full-seqs.csv SHA-256 in manifests."""
    import json

    from hitlist.training_export import installed_mhcseqs_catalog_metadata

    fake_cat_dir = tmp_path / "mhcseqs_cache"
    fake_cat_dir.mkdir()
    (fake_cat_dir / "mhc-catalog-manifest.json").write_text(
        json.dumps(
            {
                "version": "2.63.0",
                "files": {
                    "mhc-full-seqs.csv": {
                        "sha256": "5c173c027746b404089fcb1e3a4fdc7ab11f00d8fe2a60297a3849c693404c17"
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    meta = installed_mhcseqs_catalog_metadata(fake_cat_dir)
    assert meta["mhcseqs_catalog_version"] == "2.63.0"
    assert (
        meta["mhc_full_seqs_sha256"]
        == "5c173c027746b404089fcb1e3a4fdc7ab11f00d8fe2a60297a3849c693404c17"
    )

    empty_meta = installed_mhcseqs_catalog_metadata(tmp_path / "missing_cache")
    assert empty_meta == {"mhcseqs_catalog_version": None, "mhc_full_seqs_sha256": None}

    empty_bundle = tmp_path / "empty_bundle_1738"
    empty_bundle.mkdir()
    out_dir = tmp_path / "rel_1738"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=empty_bundle,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    sw = manifest["software"]
    assert sw["hitlist"] == hitlist.__version__
    assert "mhcseqs" in sw and "mhcgnomes" in sw and "pyarrow" in sw
    assert "mhcseqs_catalog_version" in sw and "mhc_full_seqs_sha256" in sw


def test_abundance_vocabulary_1802_transforms_and_guards() -> None:
    """#1802: explicit scale-prefixed TE transforms, MRL non-exponentiation & 'te' rejection."""
    import numpy as np

    from hitlist.schema_conventions import load_parquet_schema_dictionary
    from hitlist.v2 import (
        BIOPHYSICAL_QUANTITY_VALUES,
        EXPRESSION_MODALITY_VALUES,
        MRNA_ABUNDANCE_COLUMNS,
        PROTEIN_ABUNDANCE_COLUMNS,
        PROTEIN_SYNTHESIS_RATE_COLUMNS,
        TRANSLATION_EFFICIENCY_SPECS,
        translation_efficiency_to_multiplier,
        validate_translation_efficiency_quantity_type,
    )

    assert {
        "mrna_abundance",
        "translation_efficiency",
        "protein_synthesis_rate",
        "protein_abundance",
    } == BIOPHYSICAL_QUANTITY_VALUES
    assert {
        "rna_gene",
        "rna_transcript",
        "translation_efficiency",
        "protein_synthesis_rate",
        "bulk_protein",
    } == EXPRESSION_MODALITY_VALUES
    assert {"tpm", "gene_tpm", "transcript_tpm", "peptide_tpm", "alt_tpm"} == set(
        MRNA_ABUNDANCE_COLUMNS
    )
    assert {
        "protein_synthesis_rate",
        "alt_protein_synthesis_rate",
        "relative_protein_synthesis_rate",
    } == set(PROTEIN_SYNTHESIS_RATE_COLUMNS)
    assert "protein_abundance" in PROTEIN_ABUNDANCE_COLUMNS
    assert set(TRANSLATION_EFFICIENCY_SPECS) == {
        "ln_translation_efficiency_residual",
        "ln_translation_efficiency",
        "log2_translation_efficiency",
        "translation_rate",
        "linear_mean_ribosome_load",
    }

    # Abbreviated 'te' / unprefixed names must be rejected.
    for bad in ("te", "TE", "predicted_te", "mean_te", "mrl", "protein_abundance", ""):
        with pytest.raises(ValueError, match="abbreviated 'te'"):
            validate_translation_efficiency_quantity_type(bad)

    # 1. ln_translation_efficiency_residual -> exp(score), relative_protein_synthesis_rate
    mult, mcol, scol = translation_efficiency_to_multiplier(
        [0.0, np.log(2.0), float("nan")], "ln_translation_efficiency_residual"
    )
    assert (mcol, scol) == ("relative_translation_weight", "relative_protein_synthesis_rate")
    assert mult[0] == pytest.approx(1.0)
    assert mult[1] == pytest.approx(2.0)
    assert np.isnan(mult[2])
    with pytest.raises(ValueError, match="calibrated log-scale"):
        translation_efficiency_to_multiplier([0.5], "ln_translation_efficiency_residual", alpha=0.5)

    # 2. ln_translation_efficiency -> exp(alpha * score), protein_synthesis_rate
    mult, mcol, scol = translation_efficiency_to_multiplier(
        [0.0, 1.0, float("nan")], "ln_translation_efficiency", alpha=2.0
    )
    assert (mcol, scol) == ("translation_rate", "protein_synthesis_rate")
    assert mult[0] == pytest.approx(1.0)
    assert mult[1] == pytest.approx(np.exp(2.0))
    assert np.isnan(mult[2])

    # 3. log2_translation_efficiency -> 2^(alpha * score), protein_synthesis_rate
    mult, mcol, scol = translation_efficiency_to_multiplier(
        [0.0, 3.0, -1.0], "log2_translation_efficiency", alpha=0.5
    )
    assert (mcol, scol) == ("translation_rate", "protein_synthesis_rate")
    assert mult[0] == pytest.approx(1.0)
    assert mult[1] == pytest.approx(2.0**1.5)
    assert mult[2] == pytest.approx(2.0**-0.5)

    # 4. translation_rate -> linear (>= 0), protein_synthesis_rate
    mult, mcol, scol = translation_efficiency_to_multiplier(
        [0.0, 4.5, float("nan")], "translation_rate"
    )
    assert (mcol, scol) == ("translation_rate", "protein_synthesis_rate")
    assert mult[0] == pytest.approx(0.0)
    assert mult[1] == pytest.approx(4.5)
    assert np.isnan(mult[2])
    with pytest.raises(ValueError, match="negative linear"):
        translation_efficiency_to_multiplier([-0.1], "translation_rate")

    # 5. linear_mean_ribosome_load -> linear (NEVER exponentiated!), relative_protein_synthesis_rate
    mult, mcol, scol = translation_efficiency_to_multiplier(
        [1.0, 5.5, float("nan")], "linear_mean_ribosome_load"
    )
    assert (mcol, scol) == ("linear_mean_ribosome_load", "relative_protein_synthesis_rate")
    assert mult[0] == pytest.approx(1.0)
    assert mult[1] == pytest.approx(5.5)  # not exp(5.5) or 2**5.5!
    assert np.isnan(mult[2])
    with pytest.raises(ValueError, match="negative linear"):
        translation_efficiency_to_multiplier([-1.0], "linear_mean_ribosome_load")
    with pytest.raises(ValueError, match="calibrated log-scale"):
        translation_efficiency_to_multiplier([2.0], "linear_mean_ribosome_load", alpha=0.7)

    # Schema dictionary codifies #1802 boundary & distinct-role rule.
    d = load_parquet_schema_dictionary()
    assert "abundance_vocabulary_1802" in d["boundaries"]
    for col in (
        "gene_tpm",
        "transcript_tpm",
        "peptide_tpm",
        "ln_translation_efficiency_residual",
        "ln_translation_efficiency",
        "log2_translation_efficiency",
        "translation_rate",
        "linear_mean_ribosome_load",
        "protein_synthesis_rate",
        "relative_protein_synthesis_rate",
        "protein_abundance",
    ):
        assert col in d["fields"]


def _sample_row_1802(sid: int, prof: str, bk: str, bp: str) -> dict[str, object]:
    return {
        "sample_id": sid,
        "sample_key": f"s{sid}",
        "study_id": "pmid:1802",
        "dataset_id": "iedb",
        "pmid": 1802,
        "reference_year": 2025,
        "benchmark_partition": "open",
        "split": "train",
        "unseen_study_val": False,
        "species_apc": "Homo sapiens",
        "species_mhc": "Homo sapiens",
        "species_antigen": "Homo sapiens",
        "cell_line_name": prof,
        "source_tissue": "cervix",
        "organ_system": "reproductive_female",
        "disease": "cervical carcinoma",
        "disease_category": "cancer",
        "expression_profile_id": prof,
        "expression_match_tier": 1 if prof else 6,
        "expression_backend": bk,
        "bulk_protein_profile_id": bp,
        "mhc_ids": [],
        "mhc_class": "I",
        "mhc_resolution_status": "resolved",
        "is_monoallelic": False,
        "has_predicted_restriction": False,
        "mhc_allele_set_completeness": "complete",
        "mhc_typing_resolution": "multi_allele",
        "allele_pairing_status": "native_endogenous",
        "mhc_capture_locus": "HLA-I",
        "capture_clone": "W6/32",
        "fdr_tier": "strict_le_1pct",
        "fdr_level": "peptide",
        "specimen_context": [],
        "processing_pathway": "endogenous_mhc_presentation",
        "active_machinery": "",
        "absent_machinery": "",
        "cytokines": "",
        "perturbation_target": "",
        "perturbation_mode": "none",
        "ms_scope": "mhc_elution",
        "ms_acquisition_scheme": "dda",
        "ms_acquisition_paradigm": "dda",
        "ms_analyzer_family": "orbitrap",
        "ms_ion_mobility": "none",
        "ms_fragmentation_mode": "hcd",
        "ms_alkylation_state": "unalkylated",
        "ms_reduction_reagent": "none",
        "ms_alkylation_timing": "none",
        "ms_labeling_chemistry": "label_free",
        "ms_prep_protocol": "acid_elution_ip",
        "ms_search_mode": "database_search",
        "ms_rescoring_method": "none",
        "ms_id_evidence": "msms_direct",
        "ms_quant_ion_source": "ms1_precursor",
        "ms_dia_window_tier": "not_applicable",
        "ms_dia_window_width_th": None,
        "ms_library_provenance": "not_applicable",
        "ms_binding_post_filter": "none",
        "digestion_enzyme": "",
        "assay_preparation": "cellular",
        "assay_mechanism": "mass_spectrometry",
        "assay_detector": "lc_ms_ms",
        "delivery_mode": "endogenous",
        "temperature_c": None,
        "ph": None,
        "incubation_time_min": None,
    }


def test_v2_expression_verifier_enforces_1802_modality_segregation(tmp_path: Path) -> None:
    """#1802: verify_release_dir enforces strict modality <-> quantity_type <-> column rules."""
    import numpy as np
    import pyarrow as pa

    from hitlist.v2.release import write_release
    from hitlist.v2.schema import (
        EXPRESSION_SCHEMA,
        SAMPLES_SCHEMA,
        verify_release_dir,
    )

    def _make_expr_table(rows: list[dict[str, object]]) -> pa.Table:
        cols = {f.name: [r.get(f.name) for r in rows] for f in EXPRESSION_SCHEMA}
        return pa.Table.from_pydict(cols, schema=EXPRESSION_SCHEMA)

    row1 = _sample_row_1802(1, "HeLa", "depmap_rna", "HeLa")
    base_sample = pa.Table.from_pydict(
        {f.name: [row1[f.name]] for f in SAMPLES_SCHEMA},
        schema=SAMPLES_SCHEMA,
    )

    valid_rows: list[dict[str, object]] = [
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_transcript",
            "source_id": "DepMap_24Q4_transcript",
            "quantity_type": "tpm",
            "gene_id": "ENSG000001",
            "gene_name": "GENE1",
            "transcript_id": "ENST000001",
            "protein_accession": "",
            "value": 10.0,
            "tpm": 10.0,
            "log2_tpm": float(np.log2(11.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "translation_efficiency",
            "source_id": "RiboNN_v1",
            "quantity_type": "ln_translation_efficiency_residual",
            "gene_id": "ENSG000001",
            "gene_name": "GENE1",
            "transcript_id": "ENST000001",
            "protein_accession": "",
            "value": -0.25,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "translation_efficiency",
            "source_id": "RiboNN_v1",
            "quantity_type": "ln_translation_efficiency_residual",
            "gene_id": "ENSG000001",
            "gene_name": "GENE1",
            "transcript_id": "ENST000002",
            "protein_accession": "",
            "value": 0.4,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "protein_synthesis_rate",
            "source_id": "RiboSeq_HeLa",
            "quantity_type": "protein_synthesis_rate",
            "gene_id": "ENSG000001",
            "gene_name": "GENE1",
            "transcript_id": "ENST000001",
            "protein_accession": "",
            "value": 25.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "bulk_protein",
            "source_id": "Bekker-Jensen_2017",
            "quantity_type": "protein_log2_intensity",
            "gene_id": "ENSG000001",
            "gene_name": "GENE1",
            "transcript_id": "",
            "protein_accession": "P12345",
            "value": 28.5,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": 28.5,
            "protein_ppm": None,
        },
    ]

    ok_dir = tmp_path / "rel_1802_ok"
    write_release(
        ok_dir,
        {"samples.parquet": base_sample, "expression.parquet": _make_expr_table(valid_rows)},
        metadata={
            "expression_sources": {
                "DepMap_24Q4_transcript": {"biophysical_quantity": "mrna_abundance"},
                "RiboNN_v1": {"biophysical_quantity": "translation_efficiency"},
                "RiboSeq_HeLa": {"biophysical_quantity": "protein_synthesis_rate"},
                "Bekker-Jensen_2017": {"biophysical_quantity": "protein_abundance"},
            }
        },
        verify=True,
    )
    verify_release_dir(ok_dir, check_hashes=True, check_foreign_keys=True)

    # Illegal: RNA row using protein_abundance
    bad_rna = dict(valid_rows[0], quantity_type="protein_abundance", tpm=None, log2_tpm=None)
    with pytest.raises(ValueError, match="forbids quantity_type"):
        write_release(
            tmp_path / "rel_bad_rna",
            {
                "samples.parquet": base_sample,
                "expression.parquet": _make_expr_table([bad_rna, valid_rows[4]]),
            },
            verify=True,
        )

    # Illegal: bulk_protein row using protein_synthesis_rate
    bad_bp = dict(
        valid_rows[4], quantity_type="protein_synthesis_rate", protein_log2_intensity=None
    )
    with pytest.raises(ValueError, match="forbids quantity_type"):
        write_release(
            tmp_path / "rel_bad_bp",
            {
                "samples.parquet": base_sample,
                "expression.parquet": _make_expr_table([valid_rows[0], bad_bp]),
            },
            verify=True,
        )

    # Illegal: translation_efficiency row leaking into protein_log2_intensity
    bad_te_col = dict(valid_rows[1], protein_log2_intensity=12.0)
    with pytest.raises(ValueError, match="protein_log2_intensity/protein_ppm must be NULL"):
        write_release(
            tmp_path / "rel_bad_te_col",
            {
                "samples.parquet": base_sample,
                "expression.parquet": _make_expr_table([valid_rows[0], bad_te_col, valid_rows[4]]),
            },
            verify=True,
        )

    # Illegal: negative linear protein_synthesis_rate
    bad_neg = dict(valid_rows[3], value=-1.0)
    with pytest.raises(ValueError, match="negative value"):
        write_release(
            tmp_path / "rel_bad_neg",
            {
                "samples.parquet": base_sample,
                "expression.parquet": _make_expr_table([valid_rows[0], bad_neg, valid_rows[4]]),
            },
            verify=True,
        )


def test_v2_release_1802_tpm_synthesis_rate_and_protein_abundance_joins(tmp_path: Path) -> None:
    """#1802: HitlistRelease joins expose gene_tpm, transcript_tpm, peptide_tpm,
    calibrated vs relative protein_synthesis_rate, and strictly isolated bulk protein_abundance."""
    import numpy as np
    import pyarrow as pa

    from hitlist.v2.release import open_release, write_release
    from hitlist.v2.schema import (
        EXPRESSION_SCHEMA,
        PEPTIDE_MAPPINGS_SCHEMA,
        PROTEINS_SCHEMA,
        SAMPLES_SCHEMA,
    )

    s_rows = [
        _sample_row_1802(
            1, "HeLa", "depmap_rna", "HeLa"
        ),  # rna_transcript + rna_gene + bulk_protein
        _sample_row_1802(2, "C1R", "packaged_rnaseq", ""),  # gene-only RNA, NO bulk_protein!
    ]
    samples_tbl = pa.Table.from_pydict(
        {f.name: [r[f.name] for r in s_rows] for f in SAMPLES_SCHEMA},
        schema=SAMPLES_SCHEMA,
    )

    p_rows = [
        {
            "protein_id": 10,
            "species": "Homo sapiens",
            "sequence": "MASIINFEKLAAA",
            "sequence_sha256": "a" * 64,
            "sequence_length": 13,
            "canonical_accession": "P10001",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "gene_biotype": "protein_coding",
            "transcript_id": "ENST0000101",
            "transcript_ids": ["ENST0000101", "ENST0000102"],  # two synonymous-CDS isoforms!
            "is_canonical_transcript": True,
            "source_releases": ["ensembl_112"],
            "is_default_background": True,
            "subcellular_localization": "cytosol",
            "primary_subcellular_localization": "cytosol",
        },
        {
            "protein_id": 20,
            "species": "Homo sapiens",
            "sequence": "MASIINFEKLBBB",
            "sequence_sha256": "b" * 64,
            "sequence_length": 13,
            "canonical_accession": "P20002",
            "gene_id": "ENSG000020",
            "gene_name": "GENEB",
            "gene_biotype": "protein_coding",
            "transcript_id": "ENST0000201",
            "transcript_ids": ["ENST0000102", "ENST0000201"],  # overlaps ENST0000102 -> deduped!
            "is_canonical_transcript": True,
            "source_releases": ["ensembl_112"],
            "is_default_background": True,
            "subcellular_localization": "cytosol",
            "primary_subcellular_localization": "cytosol",
        },
    ]
    proteins_tbl = pa.Table.from_pydict(
        {f.name: [r[f.name] for r in p_rows] for f in PROTEINS_SCHEMA},
        schema=PROTEINS_SCHEMA,
    )

    pm_rows = [
        {
            "peptide": "SIINFEKL",
            "protein_id": 10,
            "start_pos": 2,
            "n_flank": "MA",
            "c_flank": "AAA",
            "n_terminus": False,
            "c_terminus": False,
            "is_primary": True,
        },
        {
            "peptide": "SIINFEKL",
            "protein_id": 20,
            "start_pos": 2,
            "n_flank": "MA",
            "c_flank": "BBB",
            "n_terminus": False,
            "c_terminus": False,
            "is_primary": False,
        },
        {
            "peptide": "UNMAPPEDP",
            "protein_id": 10,
            "start_pos": 0,
            "n_flank": "",
            "c_flank": "",
            "n_terminus": True,
            "c_terminus": False,
            "is_primary": True,
        },
    ]
    # Keep UNMAPPEDP truly unmapped (only SIINFEKL mapped)
    pm_rows = pm_rows[:2]
    pm_tbl = pa.Table.from_pydict(
        {f.name: [r[f.name] for r in pm_rows] for f in PEPTIDE_MAPPINGS_SCHEMA},
        schema=PEPTIDE_MAPPINGS_SCHEMA,
    )

    e_rows: list[dict[str, object]] = [
        # HeLa rna_transcript: 3 unique encoding transcripts (10 + 20 + 30 = 60 TPM)
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_transcript",
            "source_id": "DepMap_tx",
            "quantity_type": "tpm",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "ENST0000101",
            "protein_accession": "",
            "value": 10.0,
            "tpm": 10.0,
            "log2_tpm": float(np.log2(11.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_transcript",
            "source_id": "DepMap_tx",
            "quantity_type": "tpm",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "ENST0000102",
            "protein_accession": "",
            "value": 20.0,
            "tpm": 20.0,
            "log2_tpm": float(np.log2(21.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_transcript",
            "source_id": "DepMap_tx",
            "quantity_type": "tpm",
            "gene_id": "ENSG000020",
            "gene_name": "GENEB",
            "transcript_id": "ENST0000201",
            "protein_accession": "",
            "value": 30.0,
            "tpm": 30.0,
            "log2_tpm": float(np.log2(31.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        # HeLa rna_gene
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_gene",
            "source_id": "DepMap_g",
            "quantity_type": "ptpm",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "",
            "protein_accession": "",
            "value": 40.0,
            "tpm": 40.0,
            "log2_tpm": float(np.log2(41.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "rna_gene",
            "source_id": "DepMap_g",
            "quantity_type": "ptpm",
            "gene_id": "ENSG000020",
            "gene_name": "GENEB",
            "transcript_id": "",
            "protein_accession": "",
            "value": 50.0,
            "tpm": 50.0,
            "log2_tpm": float(np.log2(51.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        # C1R rna_gene ONLY (no rna_transcript, no bulk_protein!)
        {
            "expression_profile_id": "C1R",
            "modality": "rna_gene",
            "source_id": "SRP_C1R",
            "quantity_type": "tpm",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "",
            "protein_accession": "",
            "value": 15.0,
            "tpm": 15.0,
            "log2_tpm": float(np.log2(16.0)),
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        # HeLa steady-state bulk_protein (two distinct sources: linear protein_abundance + log2)
        {
            "expression_profile_id": "HeLa",
            "modality": "bulk_protein",
            "source_id": "Bekker-Jensen_2017",
            "quantity_type": "protein_log2_intensity",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "",
            "protein_accession": "P10001",
            "value": 24.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": 24.0,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "bulk_protein",
            "source_id": "Bekker-Jensen_2017",
            "quantity_type": "protein_log2_intensity",
            "gene_id": "ENSG000020",
            "gene_name": "GENEB",
            "transcript_id": "",
            "protein_accession": "P20002",
            "value": 27.5,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": 27.5,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "bulk_protein",
            "source_id": "PaxDb_Linear",
            "quantity_type": "protein_abundance",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "",
            "protein_accession": "P10001",
            "value": 1200.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        # In-table translation_efficiency for HeLa (calibrated log2_translation_efficiency)
        {
            "expression_profile_id": "HeLa",
            "modality": "translation_efficiency",
            "source_id": "RiboSeq_HeLa",
            "quantity_type": "log2_translation_efficiency",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "ENST0000101",
            "protein_accession": "",
            "value": 1.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "translation_efficiency",
            "source_id": "RiboSeq_HeLa",
            "quantity_type": "log2_translation_efficiency",
            "gene_id": "ENSG000010",
            "gene_name": "GENEA",
            "transcript_id": "ENST0000102",
            "protein_accession": "",
            "value": 0.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
        {
            "expression_profile_id": "HeLa",
            "modality": "translation_efficiency",
            "source_id": "RiboSeq_HeLa",
            "quantity_type": "log2_translation_efficiency",
            "gene_id": "ENSG000020",
            "gene_name": "GENEB",
            "transcript_id": "ENST0000201",
            "protein_accession": "",
            "value": -1.0,
            "tpm": None,
            "log2_tpm": None,
            "protein_log2_intensity": None,
            "protein_ppm": None,
        },
    ]
    expr_tbl = pa.Table.from_pydict(
        {f.name: [r[f.name] for r in e_rows] for f in EXPRESSION_SCHEMA},
        schema=EXPRESSION_SCHEMA,
    )

    rel_dir = tmp_path / "rel_1802_joins"
    write_release(
        rel_dir,
        {
            "samples.parquet": samples_tbl,
            "proteins.parquet": proteins_tbl,
            "peptide_mappings.parquet": pm_tbl,
            "expression.parquet": expr_tbl,
        },
        verify=True,
    )
    rel = open_release(rel_dir, verify_hashes=True)

    # 1. sample_gene_tpm & sample_transcript_tpm
    gt = rel.sample_gene_tpm(sample_ids=[1, 2], gene_ids=["ENSG000010.5"]).to_pandas()
    assert list(gt["gene_tpm"]) == [40.0, 15.0]
    assert "protein_abundance" not in gt.columns

    tt = rel.sample_transcript_tpm(
        sample_ids=[1, 2], transcript_ids=["ENST0000101.9", "ENST0000201"]
    ).to_pandas()
    assert set(tt["sample_id"]) == {1}  # C1R has no rna_transcript
    assert dict(zip(tt["transcript_id"], tt["transcript_tpm"])) == {
        "ENST0000101": 10.0,
        "ENST0000201": 30.0,
    }

    # 2. sample_protein_abundance strictly steady-state bulk_protein (C1R excluded!)
    pa_df = rel.sample_protein_abundance(sample_ids=[1, 2]).to_pandas()
    assert set(pa_df["sample_id"]) == {1}
    bj_rows = pa_df[pa_df["source_id"] == "Bekker-Jensen_2017"]
    assert (
        bj_rows["protein_abundance"].isna().all()
    )  # log2 intensity never mislabeled as linear protein_abundance
    assert set(bj_rows["protein_log2_intensity"]) == {24.0, 27.5}
    lin_rows = pa_df[pa_df["source_id"] == "PaxDb_Linear"]
    assert lin_rows["protein_abundance"].tolist() == [1200.0]

    # 3. peptide_expression_features using in-table calibrated log2_translation_efficiency
    # HeLa SIINFEKL: 10*2^1 + 20*2^0 + 30*2^-1 = 20 + 20 + 15 = 55.0 (ENST0000102 counted ONCE!)
    feat = rel.peptide_expression_features(
        sample_ids=[1, 2, 1],
        peptides=["SIINFEKL", "SIINFEKL", "UNMAPPEDP"],
    ).to_pandas()
    # Row 0: HeLa SIINFEKL
    assert feat.loc[0, "peptide_tpm"] == pytest.approx(60.0)
    assert feat.loc[0, "gene_tpm"] == pytest.approx(90.0)
    assert feat.loc[0, "peptide_tpm_resolution"] == "transcript_isoform_sum"
    assert feat.loc[0, "n_encoding_transcripts"] == 3
    assert feat.loc[0, "n_tpm_transcripts"] == 3
    assert feat.loc[0, "n_te_scored_transcripts"] == 3
    assert feat.loc[0, "translation_efficiency_quantity_type"] == "log2_translation_efficiency"
    assert feat.loc[0, "protein_synthesis_rate"] == pytest.approx(55.0)
    assert pd.isna(feat.loc[0, "relative_protein_synthesis_rate"])
    assert feat.loc[0, "protein_abundance_source_id"] == "Bekker-Jensen_2017"
    assert feat.loc[0, "protein_log2_intensity"] == pytest.approx(27.5)
    assert pd.isna(feat.loc[0, "protein_abundance"])

    # Row 1: C1R SIINFEKL (gene_sum fallback, NO synthesis rate, NO protein_abundance!)
    assert feat.loc[1, "peptide_tpm"] == pytest.approx(15.0)
    assert feat.loc[1, "peptide_tpm_resolution"] == "gene_sum"
    assert pd.isna(feat.loc[1, "protein_synthesis_rate"])
    assert pd.isna(feat.loc[1, "relative_protein_synthesis_rate"])
    assert pd.isna(feat.loc[1, "protein_abundance"])
    assert pd.isna(feat.loc[1, "protein_log2_intensity"])

    # Row 2: HeLa UNMAPPEDP -> NULL (never 0.0!)
    assert feat.loc[2, "peptide_tpm_resolution"] == "missing"
    assert pd.isna(feat.loc[2, "peptide_tpm"])
    assert pd.isna(feat.loc[2, "protein_synthesis_rate"])
    assert pd.isna(feat.loc[2, "protein_abundance"])

    # 4. Explicit uncalibrated residual + partial missingness (require_complete_te=True vs False)
    partial_res = {"ENST0000101": 0.0, "ENST0000102": float(np.log(2.0))}  # missing ENST0000201!
    feat_strict = rel.peptide_expression_features(
        sample_ids=[1],
        peptides=["SIINFEKL"],
        translation_efficiency=partial_res,
        translation_efficiency_quantity_type="ln_translation_efficiency_residual",
        require_complete_te=True,
        bulk_protein_source_id="PaxDb_Linear",
    ).to_pandas()
    assert pd.isna(feat_strict.loc[0, "protein_synthesis_rate"])
    assert pd.isna(
        feat_strict.loc[0, "relative_protein_synthesis_rate"]
    )  # missing positive isoform -> NaN!
    assert feat_strict.loc[0, "protein_abundance"] == pytest.approx(
        1200.0
    )  # strictly steady-state PaxDb!

    feat_partial = rel.peptide_expression_features(
        sample_ids=[1],
        peptides=["SIINFEKL"],
        translation_efficiency=partial_res,
        translation_efficiency_quantity_type="ln_translation_efficiency_residual",
        require_complete_te=False,
    ).to_pandas()
    assert pd.isna(
        feat_partial.loc[0, "protein_synthesis_rate"]
    )  # residual NEVER populates calibrated column
    assert feat_partial.loc[0, "relative_protein_synthesis_rate"] == pytest.approx(
        10.0 * 1.0 + 20.0 * 2.0
    )

    # 5. Linear polysome MRL (never exponentiated!) -> relative_protein_synthesis_rate
    feat_mrl = rel.peptide_expression_features(
        sample_ids=[1],
        peptides=["SIINFEKL"],
        translation_efficiency={"ENST0000101": 2.0, "ENST0000102": 3.0, "ENST0000201": 4.0},
        translation_efficiency_quantity_type="linear_mean_ribosome_load",
    ).to_pandas()
    assert pd.isna(feat_mrl.loc[0, "protein_synthesis_rate"])
    assert feat_mrl.loc[0, "relative_protein_synthesis_rate"] == pytest.approx(
        10.0 * 2.0 + 20.0 * 3.0 + 30.0 * 4.0
    )

    # 6. Chicken ENSGALG... gene IDs must NEVER collide with human ENSG0... during bulk_protein backfill!
    from hitlist.v2.collate import _build_expression_table

    chicken_bundle = tmp_path / "chicken_ensgalg_bundle"
    chicken_bundle.mkdir()
    pd.DataFrame(
        [
            {
                "line_key": "HeLa",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000075624",
                "gene_name": "ACTB",
                "transcript_id": "",
                "tpm": 100.0,
                "log2_tpm": float(np.log2(101.0)),
            },
            {
                "line_key": "Gallus gallus:liver",
                "granularity": "gene",
                "backend": "reference_rnaseq",
                "source_id": "EBI_Chicken_EMTAB2797_gene",
                "gene_id": "ENSGALG00000009621",
                "gene_name": "ACTB",
                "transcript_id": "",
                "tpm": 200.0,
                "log2_tpm": float(np.log2(201.0)),
            },
        ]
    ).to_parquet(chicken_bundle / "line_expression.parquet", index=False)
    pd.DataFrame(
        [
            {
                "granularity": "protein",
                "source": "Bekker-Jensen_2017",
                "species": "Homo sapiens",
                "perturbation": "",
                "enrichment": "",
                "digestion_enzyme": "Trypsin",
                "n_fractions_in_run": "46",
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "gene_symbol": "ACTB",
                "uniprot_acc": "P60709",
                "log2_intensity": 34.5,
            }
        ]
    ).to_parquet(chicken_bundle / "bulk_proteomics.parquet", index=False)
    built_expr, _, _ = _build_expression_table(chicken_bundle)
    bp_built = built_expr.to_pandas()
    bp_row = bp_built[bp_built["modality"] == "bulk_protein"].iloc[0]
    assert bp_row["gene_id"] == "ENSG00000075624"


def test_lannan_2025_monoallelic_hladr_parser_and_v2_integration(tmp_path: Path) -> None:
    """Lannan 2025 (MSV000094594) PEAKS HLA-DRB1 & matched moDC parser + v2 collation (#1717)."""
    import numpy as np

    from hitlist.line_expression import resolve_sample_expression_anchor
    from hitlist.quantitative_ms import parse_lannan_2025_monoallelic_hladr
    from hitlist.v2.collate import _TrainingSetOverlapIndex, build_v2_release

    src = tmp_path / "lannan_src"
    src.mkdir()

    # 1. Monoallelic Raji B-cell PEAKS export (with homolog duplication, open Cys/Trp PTMs,
    #    angiotensin I filter spike-in, and D1502-Q replicate).
    pd.DataFrame(
        [
            {
                "Protein Group": 1,
                "Accession": "Q5E965|C56D2_BOVIN",
                "Top": False,
                "Peptide": "Q.EPYFGYSGAFKC(+119.00)W(+3.99).L",
                "Unique": "Y",
                "-10LgP": 85.4,
                "Mass": 1620.7,
                "Length": 13,
                "ppm": 0.8,
                "m/z": 811.35,
                "z": 2,
                "RT": 31.25,
                "Area PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 1.25e6,
                "Area PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": np.nan,
                "#Spec PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 3,
                "#Spec PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 0,
                "Source File": "PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15.raw",
                "Scan": 1001,
                "PTM": "Cysteinylation; Tryptophan oxidation to kynurenin",
            },
            {
                "Protein Group": 1,
                "Accession": "O14569|C56D2_HUMAN",
                "Top": True,
                "Peptide": "Q.EPYFGYSGAFKC(+119.00)W(+3.99).L",
                "Unique": "Y",
                "-10LgP": 85.4,
                "Mass": 1620.7,
                "Length": 13,
                "ppm": 0.8,
                "m/z": 811.35,
                "z": 2,
                "RT": 31.25,
                "Area PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 1.25e6,
                "Area PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": np.nan,
                "#Spec PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 3,
                "#Spec PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 0,
                "Source File": "PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15.raw",
                "Scan": 1001,
                "PTM": "Cysteinylation; Tryptophan oxidation to kynurenin",
            },
            {
                "Protein Group": 2,
                "Accession": "PCSK9_Bococizumab_HC_INN",
                "Top": True,
                "Peptide": "A.Q(-17.03)VQLVQSGAEVKKC(+305.07)PG.A",
                "Unique": "Y",
                "-10LgP": 92.1,
                "Mass": 1950.2,
                "Length": 16,
                "ppm": 0.5,
                "m/z": 651.07,
                "z": 3,
                "RT": 42.10,
                "Area PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 5.5e5,
                "Area PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 8.1e5,
                "#Spec PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 0,
                "#Spec PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 2,
                "Source File": "PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10.raw",
                "Scan": 2002,
                "PTM": "Pyro-glu from Q; Glutathione disulfide",
            },
            {
                # Filter-passivation spike-in angiotensin I must be excluded!
                "Protein Group": 3,
                "Accession": "P01019|ANGT_HUMAN",
                "Top": True,
                "Peptide": "R.DRVYIHPFHL.V",
                "Unique": "Y",
                "-10LgP": 99.0,
                "Mass": 1295.6,
                "Length": 10,
                "ppm": 0.2,
                "m/z": 432.89,
                "z": 3,
                "RT": 18.0,
                "Area PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 9.9e7,
                "Area PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 9.9e7,
                "#Spec PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 50,
                "#Spec PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 50,
                "Source File": "PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15.raw",
                "Scan": 3003,
                "PTM": "",
            },
            {
                # Protein C-terminal peptide (single leading flank dot) + C(+31.99) Dioxidation vs C(+47.98) Trioxidation
                "Protein Group": 4,
                "Accession": "P61769|B2MG_HUMAN",
                "Top": True,
                "Peptide": "R.LGC(+31.99)IKIAAC(+47.98)LKGI",
                "Unique": "Y",
                "-10LgP": 88.0,
                "Mass": 1410.7,
                "Length": 13,
                "ppm": 0.4,
                "m/z": 706.35,
                "z": 2,
                "RT": 29.1,
                "Area PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 4.2e5,
                "Area PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": np.nan,
                "#Spec PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15": 2,
                "#Spec PCSK9_bococizumab_D1502-Q_20220321_IBA324_1_Lumos2-ES_20220401_10": 0,
                "Source File": "PCSK9_bococizumab-10_D0101-5_20220507_IBA324_1_Lumos1-ES_20220516_15.raw",
                "Scan": 4004,
                "PTM": "oxidation of C to sulfinic acid; oxidation of C to cysteic acid",
            },
        ]
    ).to_csv(src / "Boco-titration_peaks_ptm.protein-peptides.csv", index=False)

    # 2. Matched human donor moDC L243 (DR-only) & Tu39 (pan-HLA-II) exports.
    for fname, ab_tag in (
        ("ATR107-DC-DR_peaks_ptm.protein-peptides.csv", "IBA324"),
        ("ATR107-DC-pan_peaks_ptm.protein-peptides.csv", "IBA266"),
    ):
        run = f"IL21R_IBA422_64980_20210506_{ab_tag}_1_Lumos-ES_20220503_32"
        pd.DataFrame(
            [
                {
                    "Protein Group": 1,
                    "Accession": "P61769|B2MG_HUMAN",
                    "Top": True,
                    "Peptide": "K.VEHSDLSFSKDWSF.Y",
                    "Unique": "Y",
                    "-10LgP": 75.0,
                    "Mass": 1668.8,
                    "Length": 14,
                    "ppm": 0.4,
                    "m/z": 835.4,
                    "z": 2,
                    "RT": 28.5,
                    f"Area {run}": 3.2e5,
                    f"#Spec {run}": 4,
                    "Source File": f"{run}.raw",
                    "Scan": 500,
                    "PTM": "",
                }
            ]
        ).to_csv(src / fname, index=False)

    df = parse_lannan_2025_monoallelic_hladr(src)
    assert "DRVYIHPFHL" not in set(df["peptide"])
    # 4 monoallelic observations + 2 moDC rows = 6
    assert len(df) == 6
    cterm_row = df[df["peptide"] == "LGCIKIAACLKGI"].iloc[0]
    assert cterm_row["peptide_proforma"] == "LGC[Dioxidation]IKIAAC[Trioxidation]LKGI"

    # Check homolog deduplication & ProForma preservation
    cys_row = df[df["peptide"] == "EPYFGYSGAFKCW"].iloc[0]
    assert cys_row["peptide_proforma"] == "EPYFGYSGAFKC[Cysteinyl]W[Trp->Kynurenin]"
    assert cys_row["parent_protein_raw"] == "O14569|C56D2_HUMAN;Q5E965|C56D2_BOVIN"
    assert cys_row["mhc_allele_set"] == "HLA-DRA*01:01/DRB1*01:01"
    assert cys_row["condition_id"] == "raji_17g10_drb1_01_01_bococizumab_10ugml"
    assert cys_row["retention_time_min"] == pytest.approx(31.25)
    assert cys_row["precursor_charge"] == "2"

    # Check Source File anchoring (MBR row on D0101 does NOT copy D1502-Q's RT/charge!)
    boco_rows = df[df["peptide"] == "QVQLVQSGAEVKKCPG"].set_index("mhc_allele_set")
    assert (
        boco_rows.loc["HLA-DRA*01:01/DRB1*15:02", "peptide_proforma"]
        == "Q[Gln->pyro-Glu]VQLVQSGAEVKKC[Glutathione]PG"
    )
    assert boco_rows.loc["HLA-DRA*01:01/DRB1*15:02", "ms_id_evidence"] == "msms"
    assert boco_rows.loc["HLA-DRA*01:01/DRB1*15:02", "retention_time_min"] == pytest.approx(42.10)
    assert boco_rows.loc["HLA-DRA*01:01/DRB1*01:01", "ms_id_evidence"] == "match_between_runs"
    assert pd.isna(boco_rows.loc["HLA-DRA*01:01/DRB1*01:01", "retention_time_min"])

    # Check moDC L243 (DR-only) vs Tu39 (pan-HLA-II) donor 64980 genotypes
    dc_dr = df[df["measured_pool"] == "mddc_hla_dr_elution"].iloc[0]
    dc_pan = df[df["measured_pool"] == "mddc_pan_hla_ii_elution"].iloc[0]
    assert dc_dr["mhc_allele_set"] == "HLA-DRA*01:01/DRB1*03:01;HLA-DRA*01:01/DRB3*01:01"
    assert dc_dr["ip_antibody"] == "L243"
    assert "HLA-DQA1*05:01/DQB1*02:01" in dc_pan["mhc_allele_set"]
    assert "HLA-DPA1*02:01/DPB1*01:01" in dc_pan["mhc_allele_set"]
    assert dc_pan["ip_antibody"] == "Tu39"

    # Verify MOLT-4 resolves via same-patient sibling MOLT-3 at Tier 2.
    anchor = resolve_sample_expression_anchor(
        "MOLT-4 Control rep 1.1",
        cell_name="MOLT-4",
        available_profiles={("MOLT3", "depmap_rna")},
    )
    assert anchor.expression_key == "MOLT3"
    assert anchor.expression_match_tier == 2
    assert anchor.expression_backend == "depmap_rna"

    # Verify multi-file additional_sources union in _TrainingSetOverlapIndex (deeptap_2023 + tlstab_2024).
    ov_cla = tmp_path / "deeptap_cla.csv"
    ov_reg = tmp_path / "deeptap_reg.csv"
    ov_stab = tmp_path / "tlstab.csv"
    pd.DataFrame({"peptide": ["SIINFEKL", "GILGFVFTL"], "label": [1, 0]}).to_csv(
        ov_cla, index=False
    )
    pd.DataFrame({"peptide": ["GILGFVFTL", "NLVPMVATV"], "label": [0.5, 0.2]}).to_csv(
        ov_reg, index=False
    )
    pd.DataFrame(
        {"allele": ["HLA-A*02:01"], "peptide": ["NLVPMVATV"], "measurement_value": [0.8]}
    ).to_csv(ov_stab, index=False)
    ov = _TrainingSetOverlapIndex(
        None,
        source_paths={
            "deeptap_2023": (ov_cla, ov_reg),
            "tlstab_2024": ov_stab,
        },
    )
    assert ov.source_manifest["deeptap_2023"]["n_unique_peptides"] == 3
    assert ov.source_manifest["tlstab_2024"]["n_unique_peptides"] == 1
    assert ov.flags_for_list(["SIINFEKL", "NLVPMVATV", "EPYFGYSGAFKCW"]) == [
        ["deeptap_2023"],
        ["deeptap_2023", "tlstab_2024"],
        [],
    ]

    # End-to-end v2 collation & strict schema verification on Lannan 2025 output!
    qms_pq = tmp_path / "quantitative_ms.parquet"
    df.to_parquet(qms_pq, index=False)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame(
        [
            {
                "line_key": "RAJI",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000166710",
                "gene_name": "B2M",
                "transcript_id": "",
                "tpm": 500.0,
                "log2_tpm": float(np.log2(501.0)),
            }
        ]
    ).to_parquet(bundle / "line_expression.parquet", index=False)
    out_dir = tmp_path / "rel_lannan"
    build_v2_release(
        out_dir,
        bundle_dir=bundle,
        quantitative_ms_path=qms_pq,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    s_df = rel.samples.to_pandas()
    mono_s = s_df[s_df["cell_line_name"] == "Raji"]
    assert len(mono_s) == 2
    assert all(mono_s["is_monoallelic"])
    assert set(mono_s["ms_alkylation_state"]) == {"open_cysteinylation"}
    assert set(mono_s["ms_reduction_reagent"]) == {"none"}
    assert set(mono_s["ms_alkylation_timing"]) == {"none"}
    assert set(mono_s["expression_profile_id"]) == {"RAJI"}
    assert set(mono_s["expression_match_tier"]) == {2}
    dc_s = s_df[s_df["source_tissue"] == "pbmc"]
    assert len(dc_s) == 2
    assert set(dc_s["capture_clone"]) == {"L243", "Tu39"}
    assert set(dc_s["mhc_capture_locus"]) == {"HLA-DR", "HLA-II"}


def test_sample_gene_tpm_one_shot_iterators_and_empty_inputs_1809(tmp_path):
    """#1809: sample_gene_tpm (and sibling joins) normalize filter iterables once."""
    from hitlist.v2 import open_release

    test_v2_release_1802_tpm_synthesis_rate_and_protein_abundance_joins(tmp_path)
    rel = open_release(tmp_path / "rel_1802_joins")

    expected = rel.sample_gene_tpm(gene_names=["GENEA"]).to_pydict()
    assert expected["gene_name"] == ["GENEA", "GENEA"]
    assert expected["sample_id"] == [1, 2]

    for names in (("GENEA",), iter(["GENEA"])):
        got = rel.sample_gene_tpm(gene_names=names).to_pydict()
        assert got == expected

    # Empty / whitespace-only inputs (list, tuple, exhausted/empty iterator) return empty table.
    for empty_names in ([], (), iter([]), ["   "]):
        empty_tbl = rel.sample_gene_tpm(gene_names=empty_names)
        assert empty_tbl.num_rows == 0
        assert empty_tbl.column_names == list(expected.keys())

    # Bare string is rejected rather than iterated character-by-character.
    with pytest.raises(TypeError, match="gene_names"):
        rel.sample_gene_tpm(gene_names="GENEA")

    # One-shot iterators also work across gene_ids, source_ids, sample_ids & sibling joins.
    gt_iter = rel.sample_gene_tpm(
        sample_ids=iter([1, 2]),
        gene_ids=iter(["ENSG000010.5"]),
        source_ids=iter(["DepMap_g", "SRP_C1R"]),
    )
    assert gt_iter.column("gene_tpm").to_pylist() == [40.0, 15.0]

    tt_iter = rel.sample_transcript_tpm(
        sample_ids=iter([1, 2]),
        transcript_ids=iter(["ENST0000101.9", "ENST0000201"]),
        gene_names=iter(["GENEA", "GENEB"]),
    )
    assert tt_iter.column("transcript_id").to_pylist() == ["ENST0000101", "ENST0000201"]

    pa_iter = rel.sample_protein_abundance(
        sample_ids=iter([1, 2]),
        gene_names=iter(["GENEA"]),
        protein_accessions=iter(["P10001"]),
    )
    assert pa_iter.column("protein_accession").to_pylist() == ["P10001", "P10001"]


def test_fill_gene_names_via_ensembl_logs_row_denominator_1804(monkeypatch, capsys):
    """#1804: backfill log denominator counts blank rows, not distinct Ensembl IDs."""
    import sys
    import types

    from hitlist.builder import _fill_gene_names_via_ensembl

    class _FakeEnsemblRelease:
        def __init__(self, release: int):
            self.release = release

        def required_local_files_exist(self) -> bool:
            return True

        def gene_ids(self) -> list[str]:
            return ["ENSG00000000003"]

        def gene_name_of_gene_id(self, gene_id: str) -> str:
            return "TSPAN6" if gene_id == "ENSG00000000003" else ""

    fake_mod = types.SimpleNamespace(EnsemblRelease=_FakeEnsemblRelease)
    monkeypatch.setitem(sys.modules, "pyensembl", fake_mod)

    df = pd.DataFrame(
        {
            "gene_id": [
                "ENSG00000000003.14",
                "ENSG00000000003.14",
                "ENSG00000000003.15",
                "ENSG99999999999.1",
                "ENSG99999999999.2",
                "ENSG00000000005.1",
            ],
            "gene_name": ["", "", "", "", "", "TNMD"],
        }
    )
    out = _fill_gene_names_via_ensembl(df, releases=(112,), verbose=True)
    captured = capsys.readouterr().out
    assert out["gene_name"].tolist() == ["TSPAN6", "TSPAN6", "TSPAN6", "", "", "TNMD"]
    assert "Filled 3/5 blank gene_name rows (1/2 distinct Ensembl IDs; releases 112)" in captured


def test_ptm_monomer_chemistry_and_prospect_peptide_properties_1790(tmp_path: Path) -> None:
    """#1790: monomer_chemistry.parquet + PROSPECT peptide_properties.parquet with ±PTM ΔiRT."""
    import pyarrow as pa

    from hitlist import downloads
    from hitlist.v2 import (
        build_monomer_chemistry_table,
        build_v2_release,
        normalize_prospect_proforma,
        verify_release_dir,
    )

    # 1. Verify FETCHABLE_DATASETS pins all 4 CC-BY 4.0 PROSPECT PTMs iRT splits.
    for key in (
        "prospect_ptms_irt_train",
        "prospect_ptms_irt_val",
        "prospect_ptms_irt_test",
        "prospect_ptms_irt_holdout",
    ):
        assert key in downloads.FETCHABLE_DATASETS
        spec = downloads.FETCHABLE_DATASETS[key]
        assert spec["min_size_bytes"] > 0
        assert spec["expected_size"] > 0
        assert len(spec["expected_sha256"]) == 64

    # 2. Verify monomer_chemistry table has all 20 canonical AAs + 32 UniMod PTMs.
    chem = build_monomer_chemistry_table()
    assert chem.num_rows == 52
    chem_df = chem.to_pandas().set_index("monomer_id")
    assert sum(chem_df["kind"] == "amino_acid") == 20
    assert sum(chem_df["kind"] == "ptm") == 32
    assert bool(chem_df.loc["UNIMOD:737", "is_isotopic_label"]) is True
    assert int(chem_df.loc["UNIMOD:737", "delta_c13"]) == 4
    assert int(chem_df.loc["UNIMOD:737", "delta_n15"]) == 1
    assert chem_df.loc["UNIMOD:737", "monoisotopic_mass_delta_da"] == pytest.approx(229.162932)
    assert chem_df.loc["UNIMOD:21", "monoisotopic_mass_delta_da"] == pytest.approx(79.966331)
    assert chem_df.loc["UNIMOD:312", "proforma_tag"] == "Cysteinyl"

    # 3. Verify PROSPECT ProForma normalization (empty terminals, multi-mod sites, TMT vs bio PTM).
    base, pf, unimods, is_tmt, has_bio = normalize_prospect_proforma(
        "[UNIMOD:737]-GETASK[UNIMOD:737][UNIMOD:121]C[UNIMOD:4]R-[]"
    )
    assert base == "GETASKCR"
    assert pf == "[UNIMOD:737]-GETASK[UNIMOD:737][UNIMOD:121]C[UNIMOD:4]R"
    assert unimods == ["UNIMOD:121", "UNIMOD:4", "UNIMOD:737"]
    assert is_tmt is True
    assert has_bio is True

    base2, pf2, unimods2, is_tmt2, has_bio2 = normalize_prospect_proforma(
        "[]-GETASKC[UNIMOD:4]R-[]"
    )
    assert (base2, pf2, unimods2, is_tmt2, has_bio2) == (
        "GETASKCR",
        "GETASKC[UNIMOD:4]R",
        ["UNIMOD:4"],
        False,
        False,
    )

    # 4. Synthetic PROSPECT Parquet splits (train, val, test, holdout) with TMT + LFQ ±PTM pairs.
    pdir = tmp_path / "prospect_ptms"
    pdir.mkdir()
    pd.DataFrame(
        [
            # LFQ unmodified (two replicates: 40.0 and 42.0 -> median 41.0 -> deterministic first tie)
            {
                "raw_file": "r1.raw",
                "scan_number": 10,
                "modified_sequence": "[]-ALFPGKSR-[]",
                "retention_time": 25.0,
                "indexed_retention_time": 40.0,
                "package": "TUM_first_pool_1",
            },
            {
                "raw_file": "r2.raw",
                "scan_number": 11,
                "modified_sequence": "[]-ALFPGKSR-[]",
                "retention_time": 25.5,
                "indexed_retention_time": 42.0,
                "package": "TUM_first_pool_1",
            },
            # LFQ Phospho-S modified (must match LFQ unmodified, ΔiRT = 48.0 - 40.0 = +8.0)
            {
                "raw_file": "r3.raw",
                "scan_number": 12,
                "modified_sequence": "[]-ALFPGKS[UNIMOD:21]R-[]",
                "retention_time": 29.0,
                "indexed_retention_time": 48.0,
                "package": "TUM_mod_pS_1",
            },
            # TMT unmodified (iRT 65.0) & TMT Lys-acetylated (must match TMT, NOT LFQ!)
            {
                "raw_file": "r4.raw",
                "scan_number": 13,
                "modified_sequence": "[UNIMOD:737]-ALFPGK[UNIMOD:737]SR-[]",
                "retention_time": 35.0,
                "indexed_retention_time": 65.0,
                "package": "TMT_TUM_first_pool",
            },
            {
                "raw_file": "r5.raw",
                "scan_number": 14,
                "modified_sequence": "[UNIMOD:737]-ALFPGK[UNIMOD:1]SR-[]",
                "retention_time": 37.5,
                "indexed_retention_time": 70.5,
                "package": "TMT_TUM_mod_acetylated",
            },
            # Unpaired modified peptide (no unmodified backbone in train -> matched_unmodified_obs_id=None)
            {
                "raw_file": "r6.raw",
                "scan_number": 15,
                "modified_sequence": "[]-VVVVVTS[UNIMOD:43]K-[]",
                "retention_time": 20.0,
                "indexed_retention_time": 30.0,
                "package": "TUM_mod_OGlcNAc_1",
            },
        ]
    ).to_parquet(pdir / "train.parquet", index=False)

    pd.DataFrame(
        [
            {
                "raw_file": "v1.raw",
                "scan_number": 20,
                "modified_sequence": "[]-GGGGRVKL-[]",
                "retention_time": 18.0,
                "indexed_retention_time": 22.0,
                "package": "TUM_HLA_1",
            },
            {
                "raw_file": "v2.raw",
                "scan_number": 21,
                "modified_sequence": "[]-GGGGR[UNIMOD:7]VKL-[]",
                "retention_time": 22.0,
                "indexed_retention_time": 31.5,
                "package": "TUM_mod_citrullination_l",
            },
        ]
    ).to_parquet(pdir / "val.parquet", index=False)

    pd.DataFrame(
        [
            {
                "raw_file": "h1.raw",
                "scan_number": 30,
                "modified_sequence": "[]-ALFPGK[UNIMOD:747]SR-[]",
                "retention_time": 31.0,
                "indexed_retention_time": 52.0,
            },
        ]
    ).to_parquet(pdir / "holdout.parquet", index=False)

    # 5. End-to-end build_v2_release with prospect_ptms_dir & strict verify_release_dir.
    sources = _build_synthetic_sources(tmp_path)
    out_dir = tmp_path / "rel_1790"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=sources["bundle_dir"],
        quantitative_ms_path=sources["qms_path"],
        processing_assays_path=sources["pa_path"],
        tcell_path=sources["tcell_path"],
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        prospect_ptms_dir=pdir,
        verify=True,
        verbose=False,
    )
    assert manifest["monomer_chemistry"]["n_monomers"] == 52
    assert manifest["peptide_properties"]["n_rows"] == 9
    assert manifest["peptide_properties"]["n_paired_ptm_rows"] == 3

    rel = hitlist.open_release(out_dir, verify_hashes=True)
    assert rel.has_monomer_chemistry is True
    assert rel.has_peptide_properties is True
    assert rel.monomer_chemistry.num_rows == 52

    all_pp = rel.peptide_properties().to_pandas()
    assert len(all_pp) == 9

    # Check LFQ vs TMT ΔiRT isolation
    lfq_phos = all_pp[all_pp["peptide_proforma"] == "ALFPGKS[UNIMOD:21]R"].iloc[0]
    assert lfq_phos["delta_vs_unmodified"] == pytest.approx(8.0)
    assert bool(lfq_phos["is_tmt_labeled"]) is False

    tmt_ac = all_pp[all_pp["peptide_proforma"] == "[UNIMOD:737]-ALFPGK[UNIMOD:1]SR"].iloc[0]
    assert tmt_ac["delta_vs_unmodified"] == pytest.approx(5.5)
    assert bool(tmt_ac["is_tmt_labeled"]) is True

    # Holdout ALFPGK[UNIMOD:747]SR must NEVER link across splits to train ALFPGKSR!
    ho_row = rel.peptide_properties(eval_regime="zero_shot_ptm_holdout").to_pandas()
    assert len(ho_row) == 1
    assert ho_row.iloc[0]["split"] == "test"
    assert pd.isna(ho_row.iloc[0]["matched_unmodified_obs_id"])

    # Predicate pushdown filters work cleanly
    paired_no_tmt = rel.peptide_properties(paired_only=True, exclude_tmt=True).to_pandas()
    assert set(paired_no_tmt["peptide_proforma"]) == {
        "ALFPGKS[UNIMOD:21]R",
        "GGGGR[UNIMOD:7]VKL",
    }
    cit_only = rel.peptide_properties(
        unimod_id="UNIMOD:7", columns=["peptide", "delta_vs_unmodified"]
    )
    assert cit_only.num_rows == 1
    assert cit_only.column("delta_vs_unmodified").to_pylist() == [pytest.approx(9.5)]

    # 6. Negative verifier checks:
    import json

    orig_chem = rel.monomer_chemistry
    orig_pp_schema = rel.peptide_properties().schema

    def _sync_manifest_size(table_name: str) -> None:
        m_path = out_dir / "manifest.json"
        m = json.loads(m_path.read_text(encoding="utf-8"))
        m["files"][table_name]["size_bytes"] = (out_dir / table_name).stat().st_size
        m_path.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # (a) Formula-mass tamper in monomer_chemistry.parquet fails verify_release_dir().
    bad_chem = orig_chem.to_pandas()
    bad_chem.loc[bad_chem["monomer_id"] == "UNIMOD:21", "monoisotopic_mass_delta_da"] = 999.0
    pq.write_table(
        pa.Table.from_pandas(bad_chem, schema=orig_chem.schema, preserve_index=False),
        out_dir / "monomer_chemistry.parquet",
        compression="zstd",
    )
    _sync_manifest_size("monomer_chemistry.parquet")
    with pytest.raises(ValueError, match="disagrees with monoisotopic_mass_delta_da"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)
    # Restore monomer_chemistry.parquet
    pq.write_table(orig_chem, out_dir / "monomer_chemistry.parquet", compression="zstd")
    _sync_manifest_size("monomer_chemistry.parquet")

    # (b) Cross-split matched_unmodified_obs_id fails verify_release_dir().
    bad_pp = all_pp.copy()
    train_unmod_oid = int(all_pp[all_pp["peptide_proforma"] == "ALFPGKSR"].iloc[0]["obs_id"])
    bad_pp.loc[bad_pp["eval_regime"] == "zero_shot_ptm_holdout", "matched_unmodified_obs_id"] = (
        train_unmod_oid
    )
    bad_pp.loc[bad_pp["eval_regime"] == "zero_shot_ptm_holdout", "delta_vs_unmodified"] = 12.0
    pq.write_table(
        pa.Table.from_pandas(bad_pp, schema=orig_pp_schema, preserve_index=False),
        out_dir / "peptide_properties.parquet",
        compression="zstd",
    )
    _sync_manifest_size("peptide_properties.parquet")
    with pytest.raises(ValueError, match="crosses split boundaries"):
        verify_release_dir(out_dir, check_hashes=False, check_foreign_keys=True)


def test_training_set_overlap_handles_utf8_bom_csv_1813(tmp_path: Path) -> None:
    """#1813: UTF-8 BOM-prefixed predictor CSVs (e.g. DeepTAP classification_train.csv)
    must parse cleanly instead of silently yielding zero peptides."""
    from hitlist.v2.collate import _load_training_set_peptides, _TrainingSetOverlapIndex

    cla_csv = tmp_path / "deeptap-2023-classification_train.csv"
    cla_csv.write_bytes(
        "\ufeffpeptide,source,label,length,overlap\n"
        "AAAAAAAYY,DS613,1,9,Yes\n"
        "SIINFEKLA,DS868,0,9,No\n".encode("utf-8")
    )
    reg_csv = tmp_path / "deeptap-2023-regression_train.csv"
    reg_csv.write_text(
        "peptide,label\nSIINFEKLA,0.5\nGILGFVFTL,0.9\n",
        encoding="utf-8",
    )

    cla_peps = _load_training_set_peptides(cla_csv, parser="tabular_all")
    assert cla_peps == {"AAAAAAAYY", "SIINFEKLA"}

    idx = _TrainingSetOverlapIndex(
        None,
        source_paths={"deeptap_2023": (cla_csv, reg_csv)},
    )
    assert idx.source_manifest["deeptap_2023"]["status"] == "loaded"
    assert idx.source_manifest["deeptap_2023"]["n_unique_peptides"] == 3
    assert idx.flags_for_list(["AAAAAAAYY", "GILGFVFTL"]) == [
        ["deeptap_2023"],
        ["deeptap_2023"],
    ]


def test_v2_mixed_affinity_qualifier_provenance_and_ba_disposition_1814_1816(
    tmp_path: Path,
) -> None:
    """#1814 & #1816: affinity_mixed routing, qualifier_provenance, and aggregate BA disposition."""
    import io
    import json
    import math
    import tarfile

    from hitlist.binding_sources import (
        NETMHCIIPAN43_BA_DATASET,
        NETMHCIIPAN43_BA_PARTITION,
        scan_netmhciipan43_ba_binding,
    )

    # 1. Build a compact synthetic NetMHCIIpan-4.3 archive covering:
    #    - all 3 log50k regimes (0.0 >= 50000, 0.5 ~ 223.606798, 1.0 <= 1.0)
    #    - many-to-one redirected records (2 archive lines -> 1 primary IEDB row)
    #    - one-to-many redirected record (1 archive line -> 2 primary IEDB rows)
    #    - withheld test-only record
    #    - released + withheld dual-linked record (must report ONLY represented!)
    #    - excluded non-peptide record
    #    - unresolved allele record
    c000_ba = "\n".join(
        [
            "FLOORCLAMPEDPEP 0.0 DRB1_0101 XXXXXXXXXXXX",  # line 1: direct floor clamp
            "INTERIORVALUEPP 0.5 DRB1_0101 XXXXXXXXXXXX",  # line 2: direct interior
            "CEILINGCLAMPPEP 1.0 DRB1_0101 XXXXXXXXXXXX",  # line 3: direct ceiling clamp
            "MANYTOONEPEPPAA 0.4 DRB1_0101 XXXXXXXXXXXX",  # line 4: many-to-one primary
            "MANYTOONEPEPPAA 0.45 DRB1_0101 XXXXXXXXXXXX",  # line 5: many-to-one primary
            "ONETOMANYPEPPBB 0.6 DRB1_0101 XXXXXXXXXXXX",  # line 6: one-to-many primary
            "WITHHELDTESTPPP 0.5 DRB1_0101 XXXXXXXXXXXX",  # line 7: test-only withheld
            "DUALLINKEDPEPPP 0.5 DRB1_0101 XXXXXXXXXXXX",  # line 8: train + test dual link
            "EXCLNONPEPTIDEP 0.5 DRB1_0101 XXXXXXXXXXXX",  # line 9: excluded non-peptide
            "UNRESOLVEDMHCPE 0.5 BOGUS_UNRESOLVED_MHC XXXXXXXXXXXX",  # line 10: failed allele
        ]
    ).encode("utf-8")
    c001_ba = b"FOLDONEEXTRAROW 0.5 DRB1_0101 XXXXXXXXXXXX\n"  # fold 1 line 1

    tar_path = tmp_path / "n43_1814_1816.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, payload in (
            ("NetMHCIIpan_train/c000_ba", c000_ba),
            ("NetMHCIIpan_train/c001_ba", c001_ba),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    scanned = scan_netmhciipan43_ba_binding(tar_path, verify_pinned_digest=False)
    assert len(scanned) == 11

    # Direct rows retained for lines 1, 2, 3, 9 (marked non-peptide), 10 (unresolved), and fold1:1
    direct_keep = scanned[
        scanned["source_record_id"].isin(
            {
                "netmhciipan43_ba:c000_ba:line:1",
                "netmhciipan43_ba:c000_ba:line:2",
                "netmhciipan43_ba:c000_ba:line:3",
                "netmhciipan43_ba:c000_ba:line:9",
                "netmhciipan43_ba:c000_ba:line:10",
                "netmhciipan43_ba:c001_ba:line:1",
            }
        )
    ].copy()
    direct_keep.loc[
        direct_keep["source_record_id"] == "netmhciipan43_ba:c000_ba:line:9",
        "is_non_peptide_ligand",
    ] = True
    # Force legacy assay_method on one row to verify collate never fabricates purified prep
    direct_keep.loc[
        direct_keep["source_record_id"] == "netmhciipan43_ba:c000_ba:line:1",
        "assay_method",
    ] = "purified MHC/mixed/affinity benchmark"

    # Find deterministic PMIDs that land in train vs test under split_fractions=(0.5, 0.25, 0.25)
    import hashlib

    def _hash_split(ckey: str, seed_s: str, fracs: tuple[float, float, float]) -> str:
        tf, vf, test_f = fracs
        tot = tf + vf + test_f
        u = int.from_bytes(hashlib.sha256(f"{seed_s}:{ckey}".encode()).digest()[:8], "big") / float(
            1 << 64
        )
        return "train" if u < (tf / tot) else ("validation" if u < ((tf + vf) / tot) else "test")

    seed_use = "seed-1816"
    for cand_i in range(200):
        cand_s = f"seed-1816-{cand_i}"
        if _hash_split("pmid:37939175", cand_s, (0.5, 0.25, 0.25)) == "train":
            seed_use = cand_s
            break
    train_pmid = next(
        p
        for p in range(100001, 100500)
        if _hash_split(f"pmid:{p}", seed_use, (0.5, 0.25, 0.25)) == "train"
    )
    test_pmid = next(
        p
        for p in range(100001, 100500)
        if _hash_split(f"pmid:{p}", seed_use, (0.5, 0.25, 0.25)) == "test"
    )

    def _iedb_row(
        rec_id: str,
        pep: str,
        resp: str,
        val: float,
        ineq: str,
        pmid: int,
        n43_links: str = "",
    ) -> dict[str, object]:
        return {
            "evidence_row_id": rec_id,
            "source": "iedb",
            "source_sha256": "",
            "peptide": pep,
            "peptide_modifications": "",
            "mhc_allele_set": "HLA-DRB1*01:01",
            "mhc_restriction": "HLA-DRB1*01:01",
            "reported_mhc_construct": "HLA-DRB1*01:01",
            "is_mutant_mhc": False,
            "mhc_class": "II",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "pmid": pmid,
            "reference_iri": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "assay_iri": f"http://www.iedb.org/assay/{rec_id}",
            "source_record_id": rec_id,
            "assay_method": "purified MHC/competitive/radioactivity",
            "assay_comments": "",
            "response_measured": resp,
            "measurement_units": "nM",
            "measurement_inequality": ineq,
            "raw_qualifier": ineq,
            "qualifier_provenance": "",
            "censoring_evidence_status": "",
            "quantitative_value": val,
            "qualitative_measurement": "Positive",
            "benchmark_partition": "",
            "is_non_peptide_ligand": False,
            "netmhciipan_cv_fold": pd.NA,
            "netmhciipan43_source_records": n43_links,
            "netmhciipan43_overlap_status": "confirmed_iedb_exact_match" if n43_links else "",
        }

    # Named assay controls (all 5) + redirected primary rows (many-to-one, one-to-many,
    # duplicate link, withheld test-only, and dual train+test linked!)
    primary_rows = pd.DataFrame(
        [
            # 5 named assay controls (including an IEDB primary with a DTU link keeping ic50!)
            _iedb_row(
                "iedb:ctrl_ic50_linked",
                "MANYTOONEPEPPAA",
                "half maximal inhibitory concentration (IC50)",
                400.0,
                "=",
                train_pmid,
                # Many-to-one + duplicate link!
                "netmhciipan43_ba:c000_ba:line:4;netmhciipan43_ba:c000_ba:line:5;netmhciipan43_ba:c000_ba:line:4",
            ),
            _iedb_row(
                "iedb:ctrl_ec50",
                "NAMEDEC50PEPTID",
                "half maximal effective concentration (EC50)",
                150.0,
                "=",
                train_pmid,
            ),
            _iedb_row(
                "iedb:ctrl_kd",
                "NAMEDKDPEPTIDEA",
                "dissociation constant KD",
                80.0,
                "=",
                train_pmid,
            ),
            _iedb_row(
                "iedb:ctrl_kd_ic50",
                "NAMEDKDIC50PEPT",
                "dissociation constant KD (~IC50)",
                120.0,
                "=",
                train_pmid,
            ),
            _iedb_row(
                "iedb:ctrl_kd_ec50",
                "NAMEDKDEC50PEPT",
                "dissociation constant KD (~EC50)",
                200.0,
                ">",
                train_pmid,
            ),
            # One-to-many: line 6 redirected to TWO distinct primary IEDB rows
            _iedb_row(
                "iedb:one_to_many_1",
                "ONETOMANYPEPPBB",
                "half maximal inhibitory concentration (IC50)",
                65.0,
                "=",
                train_pmid,
                "netmhciipan43_ba:c000_ba:line:6",
            ),
            _iedb_row(
                "iedb:one_to_many_2",
                "ONETOMANYPEPPBB",
                "dissociation constant KD",
                70.0,
                "=",
                train_pmid,
                "netmhciipan43_ba:c000_ba:line:6",
            ),
            # Withheld test-only row (line 7)
            _iedb_row(
                "iedb:withheld_test_only",
                "WITHHELDTESTPPP",
                "half maximal inhibitory concentration (IC50)",
                223.6,
                "=",
                test_pmid,
                "netmhciipan43_ba:c000_ba:line:7",
            ),
            # Dual-linked (line 8 in BOTH train and test -> MUST report represented only!)
            _iedb_row(
                "iedb:dual_train",
                "DUALLINKEDPEPPP",
                "half maximal inhibitory concentration (IC50)",
                223.6,
                "=",
                train_pmid,
                "netmhciipan43_ba:c000_ba:line:8",
            ),
            _iedb_row(
                "iedb:dual_test",
                "DUALLINKEDPEPPP",
                "half maximal inhibitory concentration (IC50)",
                225.0,
                "=",
                test_pmid,
                "netmhciipan43_ba:c000_ba:line:8",
            ),
        ]
    )

    class _Cat1814(_FakeMhcCatalog):
        def lookup(self, allele: str):  # type: ignore[override]
            if "BOGUS" in allele:
                return None
            return super().lookup(allele)

    combined = pd.concat([direct_keep, primary_rows], ignore_index=True)
    bundle = tmp_path / "bundle_1814"
    bundle.mkdir()
    combined.to_parquet(bundle / "binding.parquet", index=False)

    out_dir = tmp_path / "rel_1814"
    manifest = build_v2_release(
        out_dir,
        bundle_dir=bundle,
        netmhciipan43_tar_path=tar_path,
        proteome_sources=[],
        mhc_catalog=_Cat1814(),
        split_fractions=(0.5, 0.25, 0.25),
        seed=seed_use,
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    pmhc = rel.pmhc_assays().to_pandas().set_index("source_record_id")
    samps = rel.samples.to_pandas().set_index("sample_id")

    # #1814: All 3 NetMHCIIpan-4.3 BA regimes -> affinity_mixed + honest qualifier_provenance + unknown prep
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:1", "endpoint"] == "affinity_mixed"
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:1", "value"] == pytest.approx(50000.0)
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:1", "qualifier"] == ">="
    assert (
        pmhc.loc["netmhciipan43_ba:c000_ba:line:1", "qualifier_provenance"]
        == "log50k_floor_clamped_ge_50000nm"
    )
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:2", "endpoint"] == "affinity_mixed"
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:2", "value"] == pytest.approx(
        math.sqrt(50000.0), rel=1e-5
    )
    assert (
        pmhc.loc["netmhciipan43_ba:c000_ba:line:2", "qualifier_provenance"]
        == "source_transform_omits_operator"
    )
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:3", "endpoint"] == "affinity_mixed"
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:3", "value"] == pytest.approx(1.0)
    assert pmhc.loc["netmhciipan43_ba:c000_ba:line:3", "qualifier"] == "<="
    assert (
        pmhc.loc["netmhciipan43_ba:c000_ba:line:3", "qualifier_provenance"]
        == "log50k_ceiling_clamped_le_1nm"
    )

    for rid in ("netmhciipan43_ba:c000_ba:line:1", "netmhciipan43_ba:c000_ba:line:2"):
        sid = int(pmhc.loc[rid, "sample_id"])
        assert samps.loc[sid, "assay_preparation"] == "unknown"
        assert samps.loc[sid, "assay_mechanism"] == "unknown"
        assert samps.loc[sid, "assay_detector"] == "unknown"
        assert samps.loc[sid, "processing_pathway"] == "unknown"
        assert samps.loc[sid, "benchmark_partition"] == NETMHCIIPAN43_BA_PARTITION

    # All 5 named assay controls + DTU-linked primary IEDB row keep exact named endpoints!
    assert pmhc.loc["iedb:ctrl_ic50_linked", "endpoint"] == "ic50"
    assert pmhc.loc["iedb:ctrl_ic50_linked", "qualifier_provenance"] == "reported_exact"
    assert pmhc.loc["iedb:ctrl_ec50", "endpoint"] == "ec50"
    assert pmhc.loc["iedb:ctrl_kd", "endpoint"] == "kd"
    assert pmhc.loc["iedb:ctrl_kd_ic50", "endpoint"] == "kd_ic50"
    assert pmhc.loc["iedb:ctrl_kd_ec50", "endpoint"] == "kd_ec50"
    assert pmhc.loc["iedb:ctrl_kd_ec50", "qualifier_provenance"] == "reported_inequality"

    # #1816: Aggregate disposition accounts for all 11 input source records & 11 unique pairs!
    disp_all = rel.binding_source_disposition()
    assert disp_all["status"] == "available"
    disp = rel.binding_source_disposition(NETMHCIIPAN43_BA_DATASET)
    assert disp["status"] == "available"
    assert disp["n_input_source_records"] == 11
    assert disp["n_unique_input_pairs"] == 10  # lines 4 & 5 share (MANYTOONEPEPPAA, DRB1_0101)
    assert disp["outcomes"] == {
        "represented": 8,  # direct: 1,2,3,fold1:1 (4) + redirected: 4,5,6,8 (4)
        "withheld": 1,  # line 7 only! (line 8 counted strictly as represented!)
        "excluded": 1,  # line 9 (non_peptide_ligand)
        "unresolved": 1,  # line 10 (failed_allele_resolution)
    }
    assert sum(disp["outcomes"].values()) == 11
    assert disp["representation_breakdown"]["direct"] == 4
    assert disp["representation_breakdown"]["redirected_primary"] == 4
    assert disp["representation_breakdown"]["n_many_to_one_primary_rows"] == 1
    assert disp["representation_breakdown"]["n_one_to_many_source_records"] == 2  # lines 6 & 8
    assert disp["excluded_by_reason"] == {"non_peptide_ligand": 1}
    assert disp["unresolved_by_reason"] == {"failed_allele_resolution": 1}
    assert disp["reconciled"] is False

    # Privacy guarantee: zero protected IDs, sequences, alleles, or values in public report!
    disp_json = json.dumps(manifest["binding_source_disposition"])
    for secret in ("WITHHELDTESTPPP", "iedb:withheld_test_only", "c000_ba:line:7", str(test_pmid)):
        assert secret not in disp_json

    # Reordering input rows preserves identical aggregate counts & primary measurements!
    bundle_rev = tmp_path / "bundle_1814_rev"
    bundle_rev.mkdir()
    combined.iloc[::-1].reset_index(drop=True).to_parquet(
        bundle_rev / "binding.parquet", index=False
    )
    out_rev = tmp_path / "rel_1814_rev"
    build_v2_release(
        out_rev,
        bundle_dir=bundle_rev,
        netmhciipan43_tar_path=tar_path,
        proteome_sources=[],
        mhc_catalog=_Cat1814(),
        split_fractions=(0.5, 0.25, 0.25),
        seed=seed_use,
        verify=True,
        verbose=False,
    )
    assert (
        hitlist.open_release(out_rev).binding_source_disposition(NETMHCIIPAN43_BA_DATASET) == disp
    )

    # Deliberately dropping a source ID from binding.parquet MUST be caught as missing_from_export!
    bundle_drop = tmp_path / "bundle_1814_drop"
    bundle_drop.mkdir()
    dropped = combined[combined["source_record_id"] != "netmhciipan43_ba:c001_ba:line:1"]
    dropped.to_parquet(bundle_drop / "binding.parquet", index=False)
    out_drop = tmp_path / "rel_1814_drop"
    build_v2_release(
        out_drop,
        bundle_dir=bundle_drop,
        netmhciipan43_tar_path=tar_path,
        proteome_sources=[],
        mhc_catalog=_Cat1814(),
        split_fractions=(0.5, 0.25, 0.25),
        seed=seed_use,
        verify=True,
        verbose=False,
    )
    disp_drop = hitlist.open_release(out_drop).binding_source_disposition(NETMHCIIPAN43_BA_DATASET)
    assert disp_drop["reconciled"] is False
    assert disp_drop["unresolved_by_reason"]["missing_from_export"] == 1
    assert disp_drop["outcomes"]["unresolved"] == 2  # line 10 failed allele + fold1:1 dropped!


def test_v2_el_reconciliation_multiallelic_and_split_protection_1815(tmp_path: Path) -> None:
    """#1815: v2 release EL reconciliation honors open-split boundary, multi-allelic bags & zero exclusion."""
    import hashlib
    import io
    import tarfile

    from hitlist.binding_sources import reconcile_netmhciipan43_el_with_corpus

    def _hash_split(ckey: str, seed_s: str, fracs: tuple[float, float, float]) -> str:
        tf, vf, test_f = fracs
        tot = tf + vf + test_f
        u = int.from_bytes(hashlib.sha256(f"{seed_s}:{ckey}".encode()).digest()[:8], "big") / float(
            1 << 64
        )
        return "train" if u < (tf / tot) else ("validation" if u < ((tf + vf) / tot) else "test")

    train_pmid = 31611696  # Racle 2019
    seed_use = "seed-1815"
    for cand_i in range(200):
        cand_s = f"seed-1815-{cand_i}"
        if (
            _hash_split(f"pmid:{train_pmid}", cand_s, (0.5, 0.25, 0.25)) == "train"
            and _hash_split("pmid:35154160", cand_s, (0.5, 0.25, 0.25)) == "validation"
            and _hash_split("pmid:28467828", cand_s, (0.5, 0.25, 0.25)) == "test"
        ):
            seed_use = cand_s
            break

    bundle = tmp_path / "bundle_el_v2"
    bundle.mkdir()
    pd.DataFrame(
        [
            # Already present in train (Racle primary)
            {
                "sample_key": "racle_train_s1",
                "pmid": train_pmid,
                "mhc_allele_set": "HLA-DRB1*01:01;HLA-DRB1*15:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "species": "Homo sapiens",
            },
            # Legitimate new observation in validation (Saghar primary)
            {
                "sample_key": "saghar_val_s1",
                "pmid": 35154160,
                "mhc_allele_set": "HLA-DQA1*01:02/DQB1*06:02",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "species": "Homo sapiens",
            },
            # Sealed TEST observation (Ooi) — MUST NEVER match in EL reconciliation!
            {
                "sample_key": "ooi_test_s1",
                "pmid": 28467828,
                "mhc_allele_set": "HLA-DRB1*15:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "species": "Homo sapiens",
            },
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {"sample_key": "racle_train_s1", "peptide": "TRAINRACLEPEPTI", "pmid": train_pmid},
            {"sample_key": "saghar_val_s1", "peptide": "VALSAGHARPEPTID", "pmid": 35154160},
            {"sample_key": "ooi_test_s1", "peptide": "TESTSEALEDPEPTI", "pmid": 28467828},
        ]
    ).to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)

    rel_dir = tmp_path / "rel_el_v2"
    build_v2_release(
        rel_dir,
        bundle_dir=bundle,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        split_fractions=(0.5, 0.25, 0.25),
        seed=seed_use,
        verify=True,
        verbose=False,
    )

    tar_path = tmp_path / "el_v2.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, payload in (
            (
                "NetMHCIIpan_train/allelelist",
                (
                    b"Racle_S1 DRB1_0101,DRB1_1501\n"
                    b"Saghar_9090_DQ HLA-DQA10102-DQB10602\n"
                    b"Ooi__DR15_mouse DRB1_1501,DRB5_0101\n"
                ),
            ),
            (
                "NetMHCIIpan_train/c000_el",
                (
                    b"TRAINRACLEPEPTI 1 Racle_S1\n"
                    b"VALSAGHARPEPTID 1 Saghar_9090_DQ\n"
                    b"TESTSEALEDPEPTI 1 Ooi__DR15_mouse\n"
                    b"UNMAPPEDTOKPEPP 1 UnmappedCohort_1\n"
                    b"ARCHIVEZERONEGG 0 Racle_S1\n"
                ),
            ),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    rep1 = reconcile_netmhciipan43_el_with_corpus(
        tar_path, release_dir=rel_dir, verify_pinned_digest=False
    )
    rep2 = reconcile_netmhciipan43_el_with_corpus(
        tar_path, release_dir=rel_dir, verify_pinned_digest=False
    )
    assert rep1 == rep2  # idempotent & deterministic
    assert rep1["n_positive_rows"] == 4
    assert rep1["n_zero_rows_excluded"] == 1
    assert rep1["protected_splits_excluded"] == ["test"]
    assert rep1["by_status"]["confirmed_primary_measurement"]["n_positive_rows"] == 2
    # Sealed test peptide MUST remain unresolved_source_gap (NEVER matched from split=='test'!)
    assert rep1["by_status"]["unresolved_source_gap"]["n_positive_rows"] == 1
    assert rep1["by_status"]["ambiguous_sample_token"]["n_positive_rows"] == 1
    assert rep1["by_sample_token"]["Racle_S1"]["alleles"] == ["DRB1_0101", "DRB1_1501"]
    assert rep1["by_sample_token"]["Racle_S1"]["is_multiallelic"] is True
    # Zero archive negatives ever entered the release
    rel = hitlist.open_release(rel_dir)
    assert "ARCHIVEZERONEGG" not in set(rel.mhc_ms_peptides().column("peptide").to_pylist())


def test_tcell_immunogenicity_overlap_registry_parsers_1831(tmp_path: Path) -> None:
    """#1831: BigMHC_IM, PRIME 2.0, DeepImmuno, SPEARMINT & TLimmuno2 overlap parsing."""
    import zipfile

    from hitlist.downloads import FETCHABLE_DATASETS
    from hitlist.v2.collate import _TrainingSetOverlapIndex, load_training_set_overlap_registry

    reg = load_training_set_overlap_registry()
    for key in ("deepimmuno", "spearmint", "tlimmuno2", "bigmhc_im", "prime_2_0"):
        download = FETCHABLE_DATASETS[reg[key]["dataset_key"]]
        for field in ("url", "filename", "expected_size", "expected_sha256"):
            assert reg[key][field] == download[field]
    assert reg["bigmhc_im"]["pmid"] == 37829001

    # 1. DeepImmuno UTF-8 BOM CSV
    di_csv = tmp_path / "deepimmuno.csv"
    di_csv.write_bytes(
        "\ufeffpeptide,HLA,immunogenicity,test,respond,potential\n"
        "AACIVGCENV,HLA-A*0201,Negative,6,0,0.26\n"
        "GILGFVFTL,HLA-A*0201,Positive,10,9,0.90\n".encode("utf-8")
    )

    # 2. SPEARMINT peptide_sequence column (mhc_sequence must NEVER be extracted!)
    sp_csv = tmp_path / "spearmint_train.csv"
    sp_csv.write_text(
        "peptide_sequence,mhc_sequence,label,allele\n"
        "RMPEAAPPV,MAVMAPRTLVLLLSGALALTQTWAGSHSMRYFFS,6.0,HLA-A*02:01\n",
        encoding="utf-8",
    )

    # 3. TLimmuno2 Description / peptide columns (34-mer MHC pseudosequence 'sequence' MUST be ignored!)
    tl_im = tmp_path / "tlimmuno2_immuno.csv"
    tl_im.write_text(
        "Description,Allele Name,sequence\n"
        "PKYVKQNTLKLAT,HLA-DRB1*01:01,QEFFIASGAAVDAIMESGFDYYSIDRLTYHVGFT\n",
        encoding="utf-8",
    )
    tl_ba = tmp_path / "tlimmuno2_ba.csv"
    tl_ba.write_text(
        "peptide,IC50,MHC,sequence,label\n"
        "APTGMFVAGAKYMVI,0.86,HLA-DPA10103-DPB10201,YAFFMFSGGAILNTLFGQFEYFDIEEVRMHLGMT,1\n",
        encoding="utf-8",
    )

    # 4. BigMHC datasets.zip: members=['im_train.csv'] MUST exclude im_test.csv!
    big_zip = tmp_path / "bigmhc-datasets.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("datasets/im_train.csv", "mhc,pep,tgt\nHLA-A*02:01,AIGMHCTRAINP,1\n")
        zf.writestr("datasets/im_val.csv", "mhc,pep,tgt\nHLA-A*02:01,AIGMHCVALPP,1\n")
        zf.writestr("datasets/im_test.csv", "mhc,pep,tgt\nHLA-A*02:01,AIGMHCTESTPP,1\n")

    # 5. PRIME 2.0 SuppTables.zip with XLSX sheet
    prime_zip = tmp_path / "prime-2.0-SuppTables.zip"
    xlsx_path = tmp_path / "mmc6.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame({"Mutant": ["PRIMETRAINPP", "PRIMENEGPP"], "Random": [0, 1]}).to_excel(
            writer, index=False, startrow=1, sheet_name="TableS4"
        )
        writer.sheets["TableS4"]["A1"] = "Table S4: training data"
    with zipfile.ZipFile(prime_zip, "w") as zf:
        zf.write(xlsx_path, arcname="SuppTables/TableS4.xlsx")
        zf.writestr("SuppTables/TableS3.xlsx", b"must never open benchmark workbook")
        zf.writestr("SuppTables/TableS2.txt", "Peptide\nMHCPEPTIDE\n")

    idx = _TrainingSetOverlapIndex(
        None,
        source_paths={
            "deepimmuno": di_csv,
            "spearmint": sp_csv,
            "tlimmuno2": (tl_im, tl_ba),
            "bigmhc_im": big_zip,
            "prime_2_0": prime_zip,
        },
        registry=reg,
    )
    assert idx.source_manifest["deepimmuno"]["status"] == "loaded"
    assert idx.source_manifest["deepimmuno"]["n_unique_peptides"] == 2
    assert idx.source_manifest["spearmint"]["n_unique_peptides"] == 1
    assert idx.source_manifest["tlimmuno2"]["n_unique_peptides"] == 2
    assert idx.source_manifest["bigmhc_im"]["n_unique_peptides"] == 1
    assert idx.source_manifest["prime_2_0"]["n_unique_peptides"] == 2
    standalone = _TrainingSetOverlapIndex(None, source_paths={"prime_2_0": xlsx_path}, registry=reg)
    assert standalone.flags_for_list(["PRIMETRAINPP", "PRIMENEGPP"]) == [["prime_2_0"]] * 2
    assert idx.flags_for_list(["MHCPEPTIDE", "AIGMHCVALPP"]) == [[], []]

    # Verify exact flagging and zero leakage of MHC pseudosequences or im_test.csv
    flags = idx.flags_for_list(
        [
            "GILGFVFTL",
            "RMPEAAPPV",
            "PKYVKQNTLKLAT",
            "APTGMFVAGAKYMVI",
            "AIGMHCTRAINP",
            "AIGMHCTESTPP",
            "PRIMETRAINPP",
            "QEFFIASGAAVDAIMESGFDYYSIDRLTYHVGFT",
            "YAFFMFSGGAILNTLFGQFEYFDIEEVRMHLGMT",
            "MAVMAPRTLVLLLSGALALTQTWAGSHSMRYFFS",
        ]
    )
    assert flags == [
        ["deepimmuno"],
        ["spearmint"],
        ["tlimmuno2"],
        ["tlimmuno2"],
        ["bigmhc_im"],
        [],
        ["prime_2_0"],
        [],
        [],
        [],
    ]


def test_other_assays_migration_and_systemhc_promotion_1827(tmp_path: Path) -> None:
    """Verify #1827: non-SysteMHC other_assays migrate cleanly and promoted SysteMHC cohorts use verified haplotypes."""
    from hitlist.systemhc_atlas import load_systemhc_promoted_cohorts
    from hitlist.v2 import open_release, verify_release_dir
    from hitlist.v2.collate import build_v2_release

    # 1. Verify promoted cohorts YAML contract
    cfg = load_systemhc_promoted_cohorts()
    assert len(cfg["samples"]) == 17
    assert (
        "SYSMHC00001_carone_161024_aebersold_switzerland_Mtb_"
        in cfg["excluded_synthetic_sample_prefixes"]
    )
    fib_alleles = cfg["samples"]["SYSMHC00004_bassanim_160817_Mann_Germany_Fib"]["verified_alleles"]
    assert "HLA-B*15:18" in fib_alleles
    assert "HLA-B*15:186" not in fib_alleles

    # 2. Build minimal synthetic bundle with other_assays.parquet covering all 4 IEDB routes + skipped systemhc row
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame(
        [
            {
                "sample_id": "iedb:s1",
                "study_id": "pmid:11111111",
                "source": "iedb",
                "pmid": 11111111,
                "reference_year": 2020,
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "JY",
                "source_tissue": "blood",
                "disease": "",
            }
        ]
    ).to_parquet(bundle_dir / "samples.parquet")
    pd.DataFrame(
        [
            {
                "sample_id": "iedb:s1",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 11111111,
                "reference_year": 2020,
                "source": "iedb",
                "provenance_id": "prov_ms_pos_1",
                "assay_iri": "http://iedb.org/assay/1",
                "qualitative_measurement": "Positive",
                "ms_confidence_tier": "strict_le_1pct",
                "ms_id_evidence": "msms_direct",
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
            }
        ]
    ).to_parquet(bundle_dir / "mhc_ligand_ms_observations.parquet")
    pd.DataFrame(
        [
            # (a) Measured negative MS -> mhc_ms_peptides (detected=False)
            {
                "peptide": "NEGMSPEPT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-B*27:05",
                "mhc_restriction": "HLA-B*27:05",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 28188227,
                "reference_year": 2017,
                "source": "iedb",
                "provenance_id": "prov_neg_ms",
                "assay_iri": "http://iedb.org/assay/neg1",
                "assay_modality": "ms",
                "assay_method": "cellular MHC/mass spectrometry",
                "qualitative_measurement": "Negative",
                "ms_outcome_status": "negative",
                "is_predicted_restriction": False,
                "pdb_id": "",
                "cell_line_name": "",
                "source_tissue": "spleen",
                "disease": "",
            },
            # (b) 3D pMHC crystal structure -> pmhc_assays (endpoint=pmhc_structure)
            {
                "peptide": "STRACTPEP",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 12345678,
                "reference_year": 2015,
                "source": "iedb",
                "provenance_id": "prov_struct",
                "assay_iri": "http://iedb.org/assay/struct1",
                "assay_modality": "structural",
                "assay_method": "x-ray crystallography",
                "qualitative_measurement": "Positive",
                "ms_outcome_status": "positive_result",
                "is_predicted_restriction": False,
                "pdb_id": "1AKJ",
                "cell_line_name": "",
                "source_tissue": "",
                "disease": "",
            },
            # (c) Edman degradation -> pmhc_assays (endpoint=non_ms_ligand_elution, detector=edman_degradation)
            {
                "peptide": "EDMANPEPT",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 10358176,
                "reference_year": 1999,
                "source": "iedb",
                "provenance_id": "prov_edman",
                "assay_iri": "http://iedb.org/assay/edman1",
                "assay_modality": "non_ms_ligand",
                "assay_method": "Edman degradation",
                "qualitative_measurement": "Positive",
                "ms_outcome_status": "positive_result",
                "is_predicted_restriction": False,
                "pdb_id": "",
                "cell_line_name": "JY",
                "source_tissue": "blood",
                "disease": "",
            },
            # (d) Coelution -> pmhc_assays (endpoint=non_ms_ligand_elution, detector=coelution)
            {
                "peptide": "CAELATPEP",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 10358177,
                "reference_year": 2000,
                "source": "iedb",
                "provenance_id": "prov_coel",
                "assay_iri": "http://iedb.org/assay/coel1",
                "assay_modality": "non_ms_ligand",
                "assay_method": "coelution",
                "qualitative_measurement": "Negative",
                "ms_outcome_status": "negative",
                "is_predicted_restriction": False,
                "pdb_id": "",
                "cell_line_name": "",
                "source_tissue": "",
                "disease": "",
            },
            # (e) Non-MS T-cell recognition -> receptor_assays (endpoint=other_cellular_tcell)
            {
                "peptide": "TCELLRECP",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 10358178,
                "reference_year": 2001,
                "source": "iedb",
                "provenance_id": "prov_tcell",
                "assay_iri": "http://iedb.org/assay/tcell1",
                "assay_modality": "non_ms_ligand",
                "assay_method": "T cell recognition",
                "qualitative_measurement": "Positive",
                "ms_outcome_status": "positive_result",
                "is_predicted_restriction": False,
                "pdb_id": "",
                "cell_line_name": "",
                "source_tissue": "blood",
                "disease": "",
            },
            # (f) Legacy systemhc_atlas row in other_assays.parquet MUST be skipped!
            {
                "peptide": "LEGACYDRP",
                "peptide_modifications": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 27869121,
                "reference_year": 2016,
                "source": "systemhc_atlas",
                "provenance_id": "prov_sys_legacy",
                "assay_iri": "systemhc_atlas:180409:line:99",
                "assay_modality": "ms",
                "assay_method": "mass spectrometry",
                "qualitative_measurement": None,
                "ms_outcome_status": "unestablished",
                "is_predicted_restriction": True,
                "pdb_id": "",
                "cell_line_name": "",
                "source_tissue": "",
                "disease": "",
            },
        ]
    ).to_parquet(bundle_dir / "other_assays.parquet")

    # 3. Synthetic SysteMHC CSV covering promoted samples, duplicate isoform aggregation,
    #    bogus top_allele discard, synthetic Mtb exclusion, short Class II exclusion, and prob<0.99 exclusion.
    sys_csv = tmp_path / "systemhc_mini.csv"
    pd.DataFrame(
        [
            # Promoted Class II Mommen 2016 (2 isoform rows -> aggregated n_psms=5, pep=0.002)
            {
                "dir0": "d1",
                "SysteMHC_ID": "SYSMHC00015",
                "SampleID": '<a href="/x">SYSMHC00015_Mommeng_161005_Heck_Netherlands_HCD_SCX_combined</a>',
                "protein_id": "sp|P1|A_HUMAN",
                "search_hit": "MAMMENCLASSIIPEP",
                "prob": 0.995,
                "annotation_score": 12.0,
                "numNeighbors": 1,
                "spectral_counts": 2,
                "top_allele": "HLA-A*99:99",  # Bogus computational top_allele MUST be discarded!
                "MHCClass": "II",
                "Organism": "Human",
            },
            {
                "dir0": "d1",
                "SysteMHC_ID": "SYSMHC00015",
                "SampleID": "SYSMHC00015_Mommeng_161005_Heck_Netherlands_HCD_SCX_combined",
                "protein_id": "sp|P2|B_HUMAN",
                "search_hit": "MAMMENCLASSIIPEP",
                "prob": 0.998,
                "annotation_score": 99.0,
                "numNeighbors": 1,
                "spectral_counts": 3,
                "top_allele": "unclassified",
                "MHCClass": "II",
                "Organism": "Human",
            },
            # Short Class II (<12 aa) MUST be excluded
            {
                "dir0": "d1",
                "SysteMHC_ID": "SYSMHC00015",
                "SampleID": "SYSMHC00015_Mommeng_161005_Heck_Netherlands_HCD_SCX_combined",
                "protein_id": "sp|P3|C_HUMAN",
                "search_hit": "SHARTCIIP",
                "prob": 0.999,
                "annotation_score": 5.0,
                "numNeighbors": 1,
                "spectral_counts": 1,
                "top_allele": "",
                "MHCClass": "II",
                "Organism": "Human",
            },
            # Promoted Class I THP-1 BCG (verified 5-allele haplotype, perturbation_mode=infection_or_antigen_pulse)
            {
                "dir0": "d2",
                "SysteMHC_ID": "SYSMHC00002",
                "SampleID": "SYSMHC00002_bassanim_160330_Mann_Germany_THP1_BCG_001",
                "protein_id": "sp|P4|D_HUMAN",
                "search_hit": "THPANEMSP",
                "prob": 0.994,
                "annotation_score": 25.0,
                "numNeighbors": 1,
                "spectral_counts": 4,
                "top_allele": "HLA-C*01:02",  # Wrong top_allele MUST be discarded!
                "MHCClass": "I",
                "Organism": "Human",
            },
            # Low prob (<0.99) MUST be excluded
            {
                "dir0": "d2",
                "SysteMHC_ID": "SYSMHC00002",
                "SampleID": "SYSMHC00002_bassanim_160330_Mann_Germany_THP1_BCG_001",
                "protein_id": "sp|P5|E_HUMAN",
                "search_hit": "LAWPRABPP",
                "prob": 0.95,
                "annotation_score": 5.0,
                "numNeighbors": 1,
                "spectral_counts": 1,
                "top_allele": "HLA-A*02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            # Synthetic 15-mer Mtb library MUST be excluded!
            {
                "dir0": "d3",
                "SysteMHC_ID": "SYSMHC00001",
                "SampleID": "SYSMHC00001_carone_161024_aebersold_switzerland_Mtb_1",
                "protein_id": "Rv0950c",
                "search_hit": "SYNTHETICMTALIK",
                "prob": 0.999,
                "annotation_score": None,
                "numNeighbors": 1,
                "spectral_counts": 10,
                "top_allele": "",
                "MHCClass": "II",
                "Organism": "Mycobacterium tuberculosis",
            },
            # Redundant re-searched IEDB cohort (SYSMHC00023) MUST be excluded!
            {
                "dir0": "d4",
                "SysteMHC_ID": "SYSMHC00023",
                "SampleID": "SYSMHC00023_Bassani_Mel15",
                "protein_id": "sp|P6|F_HUMAN",
                "search_hit": "REDANDANT",
                "prob": 0.999,
                "annotation_score": 5.0,
                "numNeighbors": 1,
                "spectral_counts": 2,
                "top_allele": "HLA-A*02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
        ]
    ).to_csv(sys_csv, index=False)

    out_dir = tmp_path / "rel_1827"
    mf = build_v2_release(
        out_dir,
        bundle_dir=bundle_dir,
        systemhc_atlas_path=sys_csv,
        structural_registers_path="",
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    verify_release_dir(out_dir, check_hashes=True, check_foreign_keys=True)
    assert mf["sources"]["other_assays_migrated"] == {
        "ms_negative": 1,
        "structural": 1,
        "non_ms_ligand": 2,
        "receptor": 1,
    }
    assert mf["sources"]["systemhc_promoted_rows"] == 2

    rel = open_release(out_dir)
    samples = rel.samples.to_pandas().set_index("sample_id")
    mhc_map = rel.mhc.to_pandas().set_index("mhc_id")["canonical_allele"].to_dict()

    ms = rel.read_table("mhc_ms_peptides.parquet").to_pandas()
    assert set(ms["peptide"]) == {"GILGFVFTL", "NEGMSPEPT", "MAMMENCLASSIIPEP", "THPANEMSP"}
    assert "LEGACYDRP" not in set(ms["peptide"])
    assert "SYNTHETICMTALIK" not in set(ms["peptide"])
    assert "REDANDANT" not in set(ms["peptide"])
    assert "SHARTCIIP" not in set(ms["peptide"])
    assert "LAWPRABPP" not in set(ms["peptide"])

    # Verify negative MS row
    neg_row = ms[ms["peptide"] == "NEGMSPEPT"].iloc[0]
    assert bool(neg_row["detected"]) is False
    assert neg_row["ms_id_evidence"] == "unobserved"

    # Verify promoted Mommen 2016 Class II row: verified 3-allele DR haplotype, n_psms=5, pep~0.002
    mom_row = ms[ms["peptide"] == "MAMMENCLASSIIPEP"].iloc[0]
    assert bool(mom_row["detected"]) is True
    assert bool(mom_row["is_predicted_restriction"]) is False
    assert int(mom_row["n_psms"]) == 5
    assert abs(float(mom_row["pep"]) - 0.002) < 1e-5
    mom_s = samples.loc[int(mom_row["sample_id"])]
    assert mom_s["cell_line_name"] == "MUTZ-3"
    assert mom_s["capture_clone"] == "L243"
    assert mom_s["mhc_capture_locus"] == "HLA-DR"
    assert mom_s["ms_fragmentation_mode"] == "hcd"
    assert mom_s["ms_rescoring_method"] == "iprophet"
    mom_alleles = {mhc_map[int(mid)] for mid in mom_s["mhc_ids"]}
    assert any("DRB1*10:01" in a for a in mom_alleles)
    assert any("DRB1*11:01" in a for a in mom_alleles)
    assert any("DRB3*01:01" in a for a in mom_alleles)

    # Verify promoted THP-1 BCG row: verified 5-allele haplotype (NOT bogus HLA-C*01:02!)
    thp_row = ms[ms["peptide"] == "THPANEMSP"].iloc[0]
    assert int(thp_row["n_psms"]) == 4
    thp_s = samples.loc[int(thp_row["sample_id"])]
    assert thp_s["perturbation_mode"] == "infection_or_antigen_pulse"
    assert thp_s["capture_clone"] == "W6/32"
    thp_alleles = {mhc_map[int(mid)] for mid in thp_s["mhc_ids"]}
    assert thp_alleles == {
        "HLA-A*02:01",
        "HLA-A*24:02",
        "HLA-B*15:11",
        "HLA-B*35:01",
        "HLA-C*03:03",
    }

    # Verify migrated pmhc_assays (structural + Edman + coelution) and receptor_assays (T cell)
    pmhc = rel.read_table("pmhc_assays.parquet").to_pandas()
    assert set(pmhc["peptide"]) == {"STRACTPEP", "EDMANPEPT", "CAELATPEP"}
    st_row = pmhc[pmhc["peptide"] == "STRACTPEP"].iloc[0]
    assert st_row["endpoint"] == "pmhc_structure"
    assert st_row["source_record_id"] == "pdb:1AKJ"
    assert samples.loc[int(st_row["sample_id"]), "assay_detector"] == "x_ray_or_cryoem"
    ed_row = pmhc[pmhc["peptide"] == "EDMANPEPT"].iloc[0]
    assert ed_row["endpoint"] == "non_ms_ligand_elution"
    assert float(ed_row["value"]) == 1.0
    assert samples.loc[int(ed_row["sample_id"]), "assay_detector"] == "edman_degradation"
    co_row = pmhc[pmhc["peptide"] == "CAELATPEP"].iloc[0]
    assert float(co_row["value"]) == 0.0
    assert samples.loc[int(co_row["sample_id"]), "assay_detector"] == "coelution"

    rec = rel.read_table("receptor_assays.parquet").to_pandas()
    assert list(rec["peptide"]) == ["TCELLRECP"]
    assert rec.iloc[0]["endpoint"] == "other_cellular_tcell"
    assert rec.iloc[0]["coreceptor"] == "CD8"


def test_release_namespace_and_expression_naming_cleanup_1828_1829(tmp_path: Path) -> None:
    """Verify #1829 (hitlist.release + v2 shim identity) and #1828 (expression.parquet direct input)."""
    import hitlist
    import hitlist.release
    import hitlist.release.bronze as rel_bronze
    import hitlist.release.collate as rel_collate
    import hitlist.release.peptide_properties as rel_pep_props
    import hitlist.release.proteome_mapper as rel_prot
    import hitlist.release.release as rel_reader
    import hitlist.release.schema as rel_schema
    import hitlist.release.vocab as rel_vocab
    import hitlist.v2
    import hitlist.v2.bronze as v2_bronze
    import hitlist.v2.collate as v2_collate
    import hitlist.v2.peptide_properties as v2_pep_props
    import hitlist.v2.proteome_mapper as v2_prot
    import hitlist.v2.release as v2_reader
    import hitlist.v2.schema as v2_schema
    import hitlist.v2.vocab as v2_vocab

    # #1829: top-level public API & exact module-object shim identity
    assert hitlist.open_release is hitlist.release.open_release
    assert hitlist.build_release is rel_collate.build_release
    assert hitlist.release.verify_release_dir is rel_schema.verify_release_dir
    assert hitlist.release.HitlistRelease is rel_reader.HitlistRelease
    assert hitlist.release.SCHEMA_VERSION == rel_schema.SCHEMA_VERSION
    assert v2_bronze is rel_bronze
    assert v2_collate is rel_collate
    assert v2_pep_props is rel_pep_props
    assert v2_prot is rel_prot
    assert v2_reader is rel_reader
    assert v2_schema is rel_schema
    assert v2_vocab is rel_vocab
    assert hitlist.v2.build_v2_release is hitlist.build_release
    assert callable(hitlist.build_expression)

    # #1828: build_release accepts explicit expression_path (expression.parquet naming)
    expr_in = tmp_path / "expression.parquet"
    pd.DataFrame(
        [
            {
                "line_key": "K562",
                "granularity": "gene",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 120.0,
                "log2_tpm": float(__import__("math").log2(121.0)),
            }
        ]
    ).to_parquet(expr_in)

    out_dir = tmp_path / "rel_1828"
    mf = hitlist.build_release(
        out_dir,
        bundle_dir=tmp_path / "empty_bundle",
        expression_path=expr_in,
        structural_registers_path="",
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    assert mf["files"]["expression.parquet"]["n_rows"] == 1
    rel = hitlist.open_release(out_dir)
    expr = rel.read_table("expression.parquet").to_pandas()
    assert list(expr["expression_profile_id"]) == ["K562"]
    assert list(expr["gene_name"]) == ["TP53"]

    # #1829: verify_release_dir accepts simplified format="hitlist-release" too
    import json

    mf_path = out_dir / "manifest.json"
    doc = json.loads(mf_path.read_text(encoding="utf-8"))
    doc["format"] = "hitlist-release"
    mf_path.write_text(json.dumps(doc), encoding="utf-8")
    hitlist.release.verify_release_dir(out_dir, check_hashes=True, check_foreign_keys=True)


@pytest.mark.parametrize("reverse_order", [False, True])
def test_processing_assays_row_level_preparation_priority_1840(
    tmp_path: Path, reverse_order: bool
) -> None:
    """Row-level construct/endpoint/method metadata overrides dataset-name heuristics (#1840)."""
    import hitlist

    rows = [
        # 1. Rappazzo 2020 soluble FP IC50 validation arm (NOT yeast display!)
        {
            "assay_record_id": "rapp_ic50_1",
            "dataset_id": "rappazzo_2020_scmhc2_yeast",
            "pmid": 32887877,
            "study_label": "Rappazzo_2020",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "soluble_recombinant",
            "peptide_covalently_tethered": False,
            "extraction_method": "purified_in_vitro",
            "cell_line_name": "cell_free_recombinant",
            "mhc_class": "II",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "arm_id": "dr401_soluble_ic50_round5",
            "peptide": "PKYVKQNTLKLAT",
            "endpoint": "mhc_binding_ic50",
            "assay_method": "fluorescence_polarization_competition_ic50",
            "prep_protocol": "soluble_mhc2_fp_competition",
            "quant_value": 125.0,
            "quant_unit": "nM",
            "qualifier": "<=",
            "value_status": "observed",
            "source_organism": "synthetic_library",
            "mhc_species": "Homo sapiens",
        },
        # 2. Rappazzo 2020 genuine single-chain MHC-II yeast display arm
        {
            "assay_record_id": "rapp_yeast_1",
            "dataset_id": "rappazzo_2020_scmhc2_yeast",
            "pmid": 32887877,
            "study_label": "Rappazzo_2020",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "yeast_display_single_chain",
            "peptide_covalently_tethered": True,
            "extraction_method": "purified_in_vitro",
            "cell_line_name": "Saccharomyces_cerevisiae_EBY100",
            "mhc_class": "II",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "arm_id": "dr401_9mer_minus_dm",
            "peptide": "AAYVKQNTLKLAT",
            "endpoint": "yeast_display_mhc_binding",
            "assay_method": "yeast_display_scmhc2_3c_cleavage_selection",
            "prep_protocol": "yeast_display_scmhc2_3c_cleavage_hla_dm_exchange",
            "quant_value": 3.5,
            "quant_unit": "enrichment",
            "qualifier": "=",
            "value_status": "observed",
            "source_organism": "synthetic_library",
            "mhc_species": "Homo sapiens",
        },
        # 3. Huisman 2023 decoupled linear peptide yeast display (NOT covalent SCT!)
        {
            "assay_record_id": "huis_decoupled_1",
            "dataset_id": "huisman_2023_peptide_display_mhc2",
            "pmid": 36649909,
            "study_label": "Huisman_2023",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "yeast_display_decoupled_peptide",
            "peptide_covalently_tethered": False,
            "extraction_method": "purified_in_vitro",
            "cell_line_name": "Saccharomyces_cerevisiae_EBY100",
            "mhc_class": "II",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "arm_id": "dr401_decoupled",
            "peptide": "GGYVKQNTLKLAT",
            "endpoint": "yeast_display_mhc_binding",
            "assay_method": "yeast_display_decoupled_linear_peptide_mhc2_binding",
            "prep_protocol": "yeast_display_linear_peptide_soluble_mhc2_tetramer",
            "quant_value": 2.2,
            "quant_unit": "enrichment",
            "qualifier": "=",
            "value_status": "observed",
            "source_organism": "synthetic_library",
            "mhc_species": "Homo sapiens",
        },
        # 4. Morales 2025 RMA-S cell-surface stabilization (cellular, NOT purified!)
        {
            "assay_record_id": "morales_rmas_1",
            "dataset_id": "morales_2025_hlag_hcmv",
            "pmid": 40100001,
            "study_label": "Morales_2025",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "cell_surface_pulsed",
            "peptide_covalently_tethered": False,
            "extraction_method": "unknown",
            "cell_line_name": "RMA-S/HLA-G1m",
            "mhc_class": "I",
            "mhc_allele_set": "HLA-A*02:01",
            "arm_id": "rmas_stab",
            "peptide": "GILGFVFTL",
            "endpoint": "mhc_surface_stabilization",
            "assay_method": "rma_s_surface_stabilization_flow_cytometry",
            "prep_protocol": "",
            "quant_value": 4.8,
            "quant_unit": "mfi_ratio",
            "qualifier": "=",
            "value_status": "observed",
            "source_organism": "Homo sapiens",
            "mhc_species": "Homo sapiens",
        },
        # 5. Uninformative control under a yeast-named dataset -> explicit unknown!
        {
            "assay_record_id": "uninf_ctrl_1",
            "dataset_id": "rappazzo_2020_scmhc2_yeast",
            "pmid": 32887877,
            "study_label": "Rappazzo_2020",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "unknown",
            "peptide_covalently_tethered": None,
            "extraction_method": "unknown",
            "cell_line_name": "",
            "mhc_class": "II",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "arm_id": "uninformative_arm",
            "peptide": "TTYVKQNTLKLAT",
            "endpoint": "other",
            "assay_method": "",
            "prep_protocol": "",
            "quant_value": 1.0,
            "quant_unit": "au",
            "qualifier": "=",
            "value_status": "observed",
            "source_organism": "synthetic_library",
            "mhc_species": "Homo sapiens",
        },
        # 6. Contradictory construct + assay_method -> explicit unknown!
        {
            "assay_record_id": "conflict_ctrl_1",
            "dataset_id": "rappazzo_2020_scmhc2_yeast",
            "pmid": 32887877,
            "study_label": "Rappazzo_2020",
            "processing_pathway": "purified_mhc_binding",
            "mhc_construct": "soluble_recombinant",
            "peptide_covalently_tethered": False,
            "extraction_method": "purified_in_vitro",
            "cell_line_name": "",
            "mhc_class": "II",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "arm_id": "conflict_arm",
            "peptide": "VVYVKQNTLKLAT",
            "endpoint": "yeast_display_mhc_binding",
            "assay_method": "yeast_display_scmhc2_3c_cleavage_selection",
            "prep_protocol": "",
            "quant_value": 1.0,
            "quant_unit": "au",
            "qualifier": "=",
            "value_status": "observed",
            "source_organism": "synthetic_library",
            "mhc_species": "Homo sapiens",
        },
    ]
    if reverse_order:
        rows = list(reversed(rows))

    pa_path = tmp_path / "processing_assays.parquet"
    pd.DataFrame(rows).to_parquet(pa_path, index=False)

    out_dir = tmp_path / ("rel_1840_rev" if reverse_order else "rel_1840_fwd")
    hitlist.build_release(
        out_dir,
        bundle_dir=tmp_path / "empty_bundle",
        processing_assays_path=pa_path,
        structural_registers_path="",
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir)
    pmhc = rel.read_table("pmhc_assays.parquet").to_pandas().set_index("source_record_id")
    samps = rel.read_table("samples.parquet").to_pandas().set_index("sample_id")

    # 1. Soluble Rappazzo IC50 arm
    r_sol = pmhc.loc["rapp_ic50_1"]
    s_sol = samps.loc[int(r_sol["sample_id"])]
    assert r_sol["endpoint"] == "ic50"
    assert float(r_sol["value"]) == 125.0
    assert r_sol["qualifier"] == "<="
    assert r_sol["unit"] == "nM"
    assert s_sol["assay_preparation"] == "purified"
    assert s_sol["processing_pathway"] == "cell_free_pmhc_loading"
    assert s_sol["delivery_mode"] == "recombinant_pmhc"
    assert s_sol["assay_mechanism"] == "competitive_binding"
    assert s_sol["assay_detector"] == "fluorescence_or_luminescence"
    assert s_sol["cell_line_name"] == "cell_free_recombinant"

    # 2. Genuine Rappazzo single-chain yeast display arm (distinct sample_id!)
    r_yd = pmhc.loc["rapp_yeast_1"]
    s_yd = samps.loc[int(r_yd["sample_id"])]
    assert int(r_yd["sample_id"]) != int(r_sol["sample_id"])
    assert r_yd["endpoint"] == "yeast_display_mhc_binding"
    assert s_yd["assay_preparation"] == "yeast_display"
    assert s_yd["processing_pathway"] == "covalent_sct_display"
    assert s_yd["delivery_mode"] == "single_chain_trimer"
    assert s_yd["cell_line_name"] == "Saccharomyces_cerevisiae_EBY100"

    # 3. Decoupled peptide yeast display (NOT covalent SCT!)
    r_dec = pmhc.loc["huis_decoupled_1"]
    s_dec = samps.loc[int(r_dec["sample_id"])]
    assert s_dec["assay_preparation"] == "yeast_display"
    assert s_dec["processing_pathway"] == "cell_free_pmhc_loading"
    assert s_dec["delivery_mode"] == "preformed_pmhc_multimer"

    # 4. Morales RMA-S cell-surface stabilization
    r_cell = pmhc.loc["morales_rmas_1"]
    s_cell = samps.loc[int(r_cell["sample_id"])]
    assert s_cell["assay_preparation"] == "cellular"
    assert s_cell["processing_pathway"] == "exogenous_peptide_loading"
    assert s_cell["delivery_mode"] == "exogenous_peptide"

    # 5 & 6. Uninformative & contradictory controls fail closed to explicit unknown
    for rid in ("uninf_ctrl_1", "conflict_ctrl_1"):
        r_unk = pmhc.loc[rid]
        s_unk = samps.loc[int(r_unk["sample_id"])]
        assert s_unk["assay_preparation"] == "unknown"
        assert s_unk["processing_pathway"] == "unknown"
        assert s_unk["delivery_mode"] == "unknown"


@pytest.mark.parametrize("reverse_rows", [False, True])
def test_pmhc_bounds_intervals_and_reference_provenance_1837_1838_1839(
    tmp_path: Path, reverse_rows: bool
) -> None:
    """#1837, #1838, #1839, #1392, #1352: reviewed bounds, two-sided intervals, unit conversion,
    panel curation, and reference-level provenance round-trip cleanly and fail closed on drift."""
    import pyarrow as pa

    import hitlist
    from hitlist.release.release import write_release
    from hitlist.release.schema import PMHC_ASSAYS_SCHEMA, verify_release_dir

    bundle_dir = tmp_path / ("bundle_rev" if reverse_rows else "bundle_fwd")
    bundle_dir.mkdir(parents=True)

    def _brow(**kw):
        base = {
            "peptide": "PKYVKQNTLKLAT",
            "peptide_modifications": "",
            "mhc_allele_set": "HLA-DRB1*01:01",
            "mhc_restriction": "HLA-DRB1*01:01",
            "reported_mhc_construct": "",
            "is_mutant_mhc": False,
            "mhc_class": "II",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "pmid": 30828331,
            "reference_iri": "http://www.iedb.org/reference/1034868",
            "submission_id": "",
            "reference_year": 2019,
            "source": "iedb",
            "source_sha256": "",
            "provenance_id": "",
            "assay_iri": "",
            "source_record_id": "",
            "assay_method": "purified MHC/competitive/fluorescence",
            "assay_comments": "",
            "assay_location_in_reference": "",
            "response_measured": "half maximal inhibitory concentration (IC50)",
            "measurement_units": "nM",
            "measurement_inequality": "",
            "raw_qualifier": "",
            "qualifier_provenance": "",
            "censoring_evidence_status": "",
            "quantitative_value": float("nan"),
            "raw_stability_hours": float("nan"),
            "qualitative_measurement": "Positive",
            "benchmark_partition": "",
            "is_non_peptide_ligand": False,
            "netmhciipan_cv_fold": None,
            "netmhciipan43_source_records": "",
            "netmhciipan43_overlap_status": "",
        }
        base.update(kw)
        return base

    binding_rows = [
        # --- #1837: Reviewed strict upper bounds (1969153, 1969154 from #1595) ---
        _brow(
            source_record_id="rev_1969153",
            assay_iri="http://www.iedb.org/assay/1969153",
            reference_iri="http://www.iedb.org/reference/1025434",
            pmid=22944299,
            quantitative_value=1000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-High",
        ),
        _brow(
            source_record_id="rev_1969154",
            assay_iri="http://www.iedb.org/assay/1969154",
            reference_iri="http://www.iedb.org/reference/1025434",
            pmid=22944299,
            quantitative_value=1000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-High",
        ),
        # --- #1837: Drifted value on 1969153 -> comparison_mismatch / conflict ---
        _brow(
            source_record_id="mismatch_1969153",
            assay_iri="http://www.iedb.org/assay/1969153",
            reference_iri="http://www.iedb.org/reference/1025434",
            pmid=22944299,
            quantitative_value=999.0,
            measurement_inequality="",
        ),
        # --- #1837: Provider-only candidate (1410520 <=) stays distinct ---
        _brow(
            source_record_id="prov_1410520",
            assay_iri="http://www.iedb.org/assay/1410520",
            reference_iri="http://www.iedb.org/reference/1005138",
            pmid=11433380,
            mhc_class="II",
            mhc_allele_set="HLA-DRB1*01:01",
            mhc_restriction="HLA-DRB1*01:01",
            peptide="PKYVKQNTLKLAT",
            response_measured="half maximal inhibitory concentration (IC50)",
            quantitative_value=1000.0,
            measurement_inequality="",
        ),
        # --- #1837: Conflict row (1621117, #1524) ---
        _brow(
            source_record_id="conflict_1621117",
            assay_iri="http://www.iedb.org/assay/1621117",
            reference_iri="http://www.iedb.org/reference/1007540",
            pmid=11009082,
            response_measured="half life",
            measurement_units="min",
            quantitative_value=4320.0,
            measurement_inequality="",
        ),
        # --- #1837: Unit conversion on reviewed upper bound (1953301: <120 min -> <2.0 hours) ---
        _brow(
            source_record_id="unit_rev_1953301",
            assay_iri="http://www.iedb.org/assay/1953301",
            reference_iri="http://www.iedb.org/reference/1024956",
            pmid=22537173,
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            mhc_restriction="HLA-A*02:01",
            peptide="GILGFVFTL",
            response_measured="half life",
            measurement_units="min",
            quantitative_value=120.0,
            measurement_inequality="",
        ),
        # --- #1837: Unit conversion on two-sided interval (1360415: 2-4 h = 120-240 min -> 2.0-4.0 hours) ---
        _brow(
            source_record_id="unit_iv_1360415",
            assay_iri="http://www.iedb.org/assay/1360415",
            reference_iri="http://www.iedb.org/reference/315559",
            pmid=10540322,
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            mhc_restriction="HLA-A*02:01",
            peptide="GILGFVFTL",
            assay_location_in_reference="Table 2",
            response_measured="half life",
            measurement_units="min",
            quantitative_value=240.0,
            measurement_inequality="",
        ),
        # --- #1837: Molar uM -> nM unit conversion on inclusive upper bound ---
        _brow(
            source_record_id="molar_conv_lte",
            assay_iri="http://www.iedb.org/assay/9999001",
            reference_iri="http://www.iedb.org/reference/9999001",
            pmid=39990001,
            measurement_units="µM",
            quantitative_value=0.5,
            measurement_inequality="<=",
        ),
        # --- #1837: Explicit exact equality, strict lower bound, and unreviewed blank ---
        _brow(
            source_record_id="explicit_eq",
            assay_iri="http://www.iedb.org/assay/9999002",
            reference_iri="http://www.iedb.org/reference/9999001",
            pmid=39990001,
            quantitative_value=42.5,
            measurement_inequality="=",
        ),
        _brow(
            source_record_id="strict_gt",
            assay_iri="http://www.iedb.org/assay/9999003",
            reference_iri="http://www.iedb.org/reference/9999001",
            pmid=39990001,
            quantitative_value=50000.0,
            measurement_inequality=">",
        ),
        _brow(
            source_record_id="unreviewed_blank",
            assay_iri="http://www.iedb.org/assay/9999004",
            reference_iri="http://www.iedb.org/reference/9999001",
            pmid=39990001,
            quantitative_value=500.0,
            measurement_inequality="",
        ),
        # --- #1838: PMID 30828331 Fig 1 (Class II outer, intermediate, composite non-binder) ---
        _brow(
            source_record_id="p30828331_f1_lt100",
            assay_iri="http://www.iedb.org/assay/95347400",
            assay_location_in_reference="Figure 1",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=100.0,
            measurement_inequality="",
            qualitative_measurement="Positive-High",
        ),
        _brow(
            source_record_id="p30828331_f1_100_1k",
            assay_iri="http://www.iedb.org/assay/5347498",
            assay_location_in_reference="Figure 1",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=1000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-High",
        ),
        _brow(
            source_record_id="p30828331_f1_1k_10k",
            assay_iri="http://www.iedb.org/assay/95347401",
            assay_location_in_reference="Figure 1",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=10000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-Intermediate",
        ),
        _brow(
            source_record_id="p30828331_f1_nonbinder",
            assay_iri="http://www.iedb.org/assay/95347402",
            assay_location_in_reference="Figure 1",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=100000.0,
            measurement_inequality=">",
            qualitative_measurement="Negative",
        ),
        # --- #1838: PMID 30828331 Fig 2 (Class I) ---
        _brow(
            source_record_id="p30828331_f2_5k_50k",
            assay_iri="http://www.iedb.org/assay/95347900",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            mhc_restriction="HLA-A*02:01",
            peptide="GILGFVFTL",
            assay_location_in_reference="Figure 2",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=50000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-Intermediate",
        ),
        # --- #1838: PMID 26090577 Fig S1 (all 4 bands unified to endpoint='ic50'!) ---
        _brow(
            source_record_id="p26090577_lt1k",
            assay_iri="http://www.iedb.org/assay/2580318",
            reference_iri="http://www.iedb.org/reference/1029281",
            pmid=26090577,
            assay_location_in_reference="Figure S1",
            response_measured="half maximal inhibitory concentration (IC50)",
            quantitative_value=1000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-High",
        ),
        _brow(
            source_record_id="p26090577_1k_10k",
            assay_iri="http://www.iedb.org/assay/92580319",
            reference_iri="http://www.iedb.org/reference/1029281",
            pmid=26090577,
            assay_location_in_reference="Figure S1",
            response_measured="half maximal inhibitory concentration (IC50)",
            quantitative_value=10000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-Intermediate",
        ),
        _brow(
            source_record_id="p26090577_gt100k_neg",
            assay_iri="http://www.iedb.org/assay/92580320",
            reference_iri="http://www.iedb.org/reference/1029281",
            pmid=26090577,
            assay_location_in_reference="Figure S1",
            response_measured="dissociation constant KD (~IC50)",
            quantitative_value=100000.0,
            measurement_inequality=">",
            qualitative_measurement="Negative",
        ),
        # --- #1352: PMID 24721533 Table 4 regression check ---
        _brow(
            source_record_id="p24721533_t4_10k_100k",
            assay_iri="http://www.iedb.org/assay/92440001",
            reference_iri="http://www.iedb.org/reference/1027629",
            pmid=24721533,
            assay_location_in_reference="Table 4",
            quantitative_value=100000.0,
            measurement_inequality="",
            qualitative_measurement="Positive-Intermediate",
        ),
        # --- #1838: PMID 9746595 Fig 3 vs Fig 4A point control ---
        _brow(
            source_record_id="p9746595_f3_10k_100k",
            assay_iri="http://www.iedb.org/assay/9746001",
            reference_iri="http://www.iedb.org/reference/1000430",
            pmid=9746595,
            assay_location_in_reference="Figure 3",
            quantitative_value=100000.0,
            measurement_inequality="",
        ),
        _brow(
            source_record_id="p9746595_f4a_point_ctrl",
            assay_iri="http://www.iedb.org/assay/9746002",
            reference_iri="http://www.iedb.org/reference/1000430",
            pmid=9746595,
            assay_location_in_reference="Figure 4A",
            quantitative_value=10000.0,
            measurement_inequality="",
        ),
        # --- #1839: Two PMID-less IEDB references with identical sample metadata + multi-obs + unresolved ---
        _brow(
            source_record_id="nopmid_refA_1",
            assay_iri="http://www.iedb.org/assay/8800001",
            reference_iri="http://www.iedb.org/reference/1006442",
            pmid=None,
            reference_year=None,
            quantitative_value=120.0,
            measurement_inequality="=",
        ),
        _brow(
            source_record_id="nopmid_refA_2",
            assay_iri="http://www.iedb.org/assay/8800002",
            reference_iri="http://www.iedb.org/reference/1006442",
            pmid=None,
            reference_year=None,
            peptide="AAYVKQNTLKLAT",
            quantitative_value=240.0,
            measurement_inequality="=",
        ),
        _brow(
            source_record_id="nopmid_refB_1",
            assay_iri="http://www.iedb.org/assay/8800003",
            reference_iri="http://www.iedb.org/reference/1019527",
            pmid=None,
            reference_year=None,
            peptide="GGYVKQNTLKLAT",
            quantitative_value=360.0,
            measurement_inequality="=",
        ),
        _brow(
            source_record_id="nopmid_unresolved",
            assay_iri="http://www.iedb.org/assay/8800004",
            reference_iri="",
            pmid=None,
            reference_year=None,
            peptide="TTYVKQNTLKLAT",
            quantitative_value=480.0,
            measurement_inequality="=",
        ),
        # --- #1814 preserved: NetMHCIIpan-4.3 log50k clamp & interior ---
        _brow(
            source_record_id="n43_floor",
            source="netmhciipan43_ba",
            pmid=37874247,
            reference_iri="",
            assay_method="",
            response_measured="molar binding affinity (mixed IC50/EC50/KD)",
            quantitative_value=50000.0,
            measurement_inequality="",
            raw_qualifier=">=",
            qualifier_provenance="log50k_floor_clamped_ge_50000nm",
        ),
        _brow(
            source_record_id="n43_interior",
            source="netmhciipan43_ba",
            pmid=37874247,
            reference_iri="",
            assay_method="",
            response_measured="molar binding affinity (mixed IC50/EC50/KD)",
            quantitative_value=250.0,
            measurement_inequality="",
            raw_qualifier="",
            qualifier_provenance="source_transform_omits_operator",
        ),
        # --- Regression: non-canonical censoring_evidence_status (Jappe / PMC stability) ---
        _brow(
            source_record_id="jappe_tm_explicit",
            source="jappe_2020_thermostability",
            pmid=32433949,
            reference_iri="",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            mhc_restriction="HLA-A*02:01",
            peptide="GILGFVFTL",
            assay_method="purified MHC/direct/fluorescence",
            response_measured="melting temperature (Tm)",
            measurement_units="C",
            quantitative_value=62.5,
            measurement_inequality="=",
            qualifier_provenance="",
            censoring_evidence_status="explicit_source_operator",
        ),
        # --- Regression: NetMHCIIpan-4.3 record redirected to a reviewed interval stays represented ---
        _brow(
            source_record_id="p30828331_f1_1k_10k_n43redir",
            assay_iri="http://www.iedb.org/assay/9990001",
            reference_iri="http://www.iedb.org/reference/1034868",
            pmid=30828331,
            assay_location_in_reference="Figure 1",
            quantitative_value=10000.0,
            measurement_inequality="",
            netmhciipan43_source_records="netmhciipan43_ba:c000_ba:line:42",
        ),
    ]
    if reverse_rows:
        binding_rows = list(reversed(binding_rows))

    pd.DataFrame(binding_rows).to_parquet(bundle_dir / "binding.parquet", index=False)

    out_dir = tmp_path / ("rel_1837_rev" if reverse_rows else "rel_1837_fwd")
    mf = hitlist.build_release(
        out_dir,
        bundle_dir=bundle_dir,
        structural_registers_path="",
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir)
    pmhc = rel.pmhc_assays().to_pandas().set_index("source_record_id")
    assert len(pmhc) == len(binding_rows)  # No row inflation / double counting

    # 1. Reviewed strict upper bounds (1969153, 1969154)
    for rid in ("rev_1969153", "rev_1969154"):
        r = pmhc.loc[rid]
        assert r["measurement_relation"] == "upper_bound"
        assert r["qualifier"] == "<"
        assert float(r["value"]) == 1000.0
        assert pd.isna(r["value_lower"]) and float(r["value_upper"]) == 1000.0
        assert pd.isna(r["lower_inclusive"]) and r["upper_inclusive"] is False
        assert float(r["raw_value"]) == 1000.0 and r["raw_qualifier"] == ""
        assert r["operator_review_status"] == "reviewed"
        assert r["qualifier_provenance"] == "source_reviewed_operator"

    # 2. Drift / mismatch & conflict fail closed (never point-scored)
    for rid, exp_st in (
        ("mismatch_1969153", "comparison_mismatch"),
        ("conflict_1621117", "conflict"),
    ):
        r = pmhc.loc[rid]
        assert r["operator_review_status"] == exp_st
        assert r["measurement_relation"] == "conflict"
        assert r["qualifier"] == ""
        assert pd.isna(r["value"])
        assert r["qualifier_provenance"] == "conflict_unresolved"

    # 3. Provider-only stays distinct (neither '=' nor '<=')
    r_prov = pmhc.loc["prov_1410520"]
    assert r_prov["operator_review_status"] == "provider_only"
    assert r_prov["provider_qualifier"] == "<="
    assert r_prov["qualifier"] == ""
    assert r_prov["measurement_relation"] == "unreported"
    assert float(r_prov["raw_value"]) == 1000.0

    # 4. Unit conversion: both bounds convert together!
    r_urev = pmhc.loc["unit_rev_1953301"]
    assert r_urev["unit"] == "hours"
    assert r_urev["measurement_relation"] == "upper_bound"
    assert float(r_urev["value"]) == pytest.approx(2.0)
    assert float(r_urev["value_upper"]) == pytest.approx(2.0)
    assert float(r_urev["raw_value"]) == pytest.approx(2.0)

    r_uiv = pmhc.loc["unit_iv_1360415"]
    assert r_uiv["unit"] == "hours"
    assert r_uiv["measurement_relation"] == "interval"
    assert r_uiv["qualifier"] == "interval"
    assert pd.isna(r_uiv["value"])
    assert float(r_uiv["value_lower"]) == pytest.approx(2.0)
    assert float(r_uiv["value_upper"]) == pytest.approx(4.0)
    assert pd.isna(r_uiv["lower_inclusive"]) and pd.isna(r_uiv["upper_inclusive"])
    assert float(r_uiv["raw_value"]) == pytest.approx(4.0)

    r_mol = pmhc.loc["molar_conv_lte"]
    assert r_mol["unit"] == "nM"
    assert float(r_mol["value"]) == pytest.approx(500.0)
    assert float(r_mol["value_upper"]) == pytest.approx(500.0)
    assert r_mol["upper_inclusive"] is True

    # 5. Explicit exact, strict >, and unreviewed blank
    assert pmhc.loc["explicit_eq", "measurement_relation"] == "exact"
    assert pmhc.loc["strict_gt", "measurement_relation"] == "lower_bound"
    assert float(pmhc.loc["strict_gt", "value_lower"]) == 50000.0
    assert pmhc.loc["strict_gt", "lower_inclusive"] is False
    assert pmhc.loc["unreviewed_blank", "measurement_relation"] == "unreported"
    assert pmhc.loc["unreviewed_blank", "raw_qualifier"] == ""

    # 6. #1838 panels: 30828331 Fig 1 & Fig 2 + protocol_id, 26090577 Fig S1 unified endpoint,
    #    24721533 Table 4 (#1352), 9746595 Fig 3 vs Fig 4A point control
    r_308_lt = pmhc.loc["p30828331_f1_lt100"]
    assert r_308_lt["measurement_relation"] == "upper_bound"
    assert r_308_lt["qualifier"] == "<"
    assert float(r_308_lt["value_upper"]) == 100.0
    assert r_308_lt["protocol_id"] == "iedb:pmid:30828331:binding_protocol:class_ii_delfia_trf:v1"
    assert r_308_lt["source_reference_id"] == "http://www.iedb.org/reference/1034868"

    r_308_5347498 = pmhc.loc["p30828331_f1_100_1k"]
    assert r_308_5347498["measurement_relation"] == "interval"
    assert float(r_308_5347498["value_lower"]) == 100.0
    assert float(r_308_5347498["value_upper"]) == 1000.0
    assert r_308_5347498["provider_qualifier"] == "<"
    assert r_308_5347498["operator_review_status"] == "reviewed"

    r_308_iv = pmhc.loc["p30828331_f1_1k_10k"]
    assert r_308_iv["measurement_relation"] == "interval"
    assert r_308_iv["qualifier"] == "interval"
    assert pd.isna(r_308_iv["value"])
    assert float(r_308_iv["value_lower"]) == 1000.0
    assert float(r_308_iv["value_upper"]) == 10000.0
    assert float(r_308_iv["raw_value"]) == 10000.0
    assert pd.isna(r_308_iv["lower_inclusive"]) and pd.isna(r_308_iv["upper_inclusive"])

    r_308_nb = pmhc.loc["p30828331_f1_nonbinder"]
    assert r_308_nb["measurement_relation"] == "ordinal"
    assert r_308_nb["qualifier"] == "ordinal"
    assert pd.isna(r_308_nb["value"])
    assert float(r_308_nb["value_lower"]) == 100000.0
    assert "no dose-dependent response" in r_308_nb["source_category"]

    r_308_f2 = pmhc.loc["p30828331_f2_5k_50k"]
    assert r_308_f2["measurement_relation"] == "interval"
    assert float(r_308_f2["value_lower"]) == 5000.0 and float(r_308_f2["value_upper"]) == 50000.0
    assert r_308_f2["protocol_id"] == "iedb:pmid:30828331:binding_protocol:class_i_fp:v1"

    # 26090577 Fig S1: compatible endpoint='ic50' across both positives AND >100k negative!
    assert pmhc.loc["p26090577_lt1k", "endpoint"] == "ic50"
    assert pmhc.loc["p26090577_1k_10k", "endpoint"] == "ic50"
    assert pmhc.loc["p26090577_gt100k_neg", "endpoint"] == "ic50"
    assert pmhc.loc["p26090577_1k_10k", "measurement_relation"] == "interval"
    assert pmhc.loc["p26090577_1k_10k", "lower_inclusive"] is False
    assert pmhc.loc["p26090577_1k_10k", "upper_inclusive"] is False
    assert pmhc.loc["p26090577_gt100k_neg", "measurement_relation"] == "lower_bound"
    assert float(pmhc.loc["p26090577_gt100k_neg", "value_lower"]) == 100000.0

    # 24721533 Table 4 (#1352) & 9746595 Fig 3 vs Fig 4A point control
    assert pmhc.loc["p24721533_t4_10k_100k", "measurement_relation"] == "interval"
    assert float(pmhc.loc["p24721533_t4_10k_100k", "value_lower"]) == 10000.0
    assert float(pmhc.loc["p24721533_t4_10k_100k", "value_upper"]) == 100000.0
    assert pmhc.loc["p9746595_f3_10k_100k", "measurement_relation"] == "interval"
    assert pmhc.loc["p9746595_f4a_point_ctrl", "measurement_relation"] == "unreported"
    assert float(pmhc.loc["p9746595_f4a_point_ctrl", "value"]) == 10000.0

    # 7. #1839 reference provenance without inflating samples or rows
    assert pmhc.loc["nopmid_refA_1", "sample_id"] == pmhc.loc["nopmid_refB_1", "sample_id"]
    assert (
        pmhc.loc["nopmid_refA_1", "source_reference_id"] == "http://www.iedb.org/reference/1006442"
    )
    assert (
        pmhc.loc["nopmid_refA_2", "source_reference_id"] == "http://www.iedb.org/reference/1006442"
    )
    assert (
        pmhc.loc["nopmid_refB_1", "source_reference_id"] == "http://www.iedb.org/reference/1019527"
    )
    assert pmhc.loc["nopmid_unresolved", "source_reference_id"] == ""

    # 8. #1814 preserved + non-canonical censoring_evidence_status & interval redirection regressions
    assert pmhc.loc["n43_floor", "measurement_relation"] == "lower_bound"
    assert pmhc.loc["n43_floor", "qualifier_provenance"] == "log50k_floor_clamped_ge_50000nm"
    assert pmhc.loc["n43_interior", "measurement_relation"] == "unreported"
    assert pmhc.loc["n43_interior", "qualifier_provenance"] == "source_transform_omits_operator"
    assert pmhc.loc["jappe_tm_explicit", "qualifier_provenance"] == "reported_exact"
    assert pmhc.loc["jappe_tm_explicit", "measurement_relation"] == "exact"
    assert pmhc.loc["p30828331_f1_1k_10k_n43redir", "measurement_relation"] == "interval"
    disp = mf["binding_source_disposition"]["sources"]["netmhciipan43_ba"]
    assert disp["outcomes"]["excluded"] == 0
    assert disp["representation_breakdown"]["redirected_primary"] == 1

    # 9. Manifest aggregate summaries
    assert "pmhc_measurement_resolution_summary" in mf
    assert mf["pmhc_measurement_resolution_summary"]["n_binding_rows"] == len(binding_rows)
    ref_meta = mf["pmhc_reference_provenance"]
    assert ref_meta["n_missing_pmid_with_reference_iri"] == 3
    assert ref_meta["n_distinct_missing_pmid_reference_iris"] == 2
    assert ref_meta["n_with_protocol_id"] == 6

    # 10. Negative verifier check: inverted interval MUST be rejected!
    if not reverse_rows:
        bad_dir = tmp_path / "bad_inverted_interval"
        bad_pmhc = rel.pmhc_assays().to_pylist()
        for row in bad_pmhc:
            if row["source_record_id"] == "p30828331_f1_1k_10k":
                row["value_lower"] = 20000.0
                row["value_upper"] = 10000.0
        bad_tables = {
            t: rel.read_table(t)
            for t in (
                "mhc.parquet",
                "proteins.parquet",
                "peptide_mappings.parquet",
                "expression.parquet",
                "samples.parquet",
                "structural_registers.parquet",
                "mhc_ms_peptides.parquet",
                "bulk_ms_peptides.parquet",
                "processing_assays.parquet",
                "receptor_assays.parquet",
                "paired_comparisons.parquet",
            )
        }
        bad_tables["pmhc_assays.parquet"] = pa.Table.from_pylist(
            bad_pmhc, schema=PMHC_ASSAYS_SCHEMA
        )
        write_release(bad_dir, bad_tables, verify=False)
        with pytest.raises(ValueError, match="inverted interval"):
            verify_release_dir(bad_dir, check_hashes=True, check_foreign_keys=True)
