"""Unit tests for Hitlist v2 Phase 1: star schema, bronze cache, ahocorasick-rs mapper, open_release (#1740)."""

from __future__ import annotations

import zipfile

import pyarrow as pa
import pytest

import hitlist
from hitlist.v2 import (
    DIMENSION_TABLES,
    FACT_TABLES,
    FORMAT_NAME,
    SCHEMA_VERSION,
    ProteomeSourceSpec,
    build_deduplicated_proteins,
    empty_table,
    ensure_bronze_table,
    ingest_iedb_cedar_bronze,
    map_peptides_fast,
    open_release,
    verify_release_dir,
    write_release,
)
from hitlist.v2.proteome_mapper import ProteinRecord
from hitlist.v2.schema import (
    EXPRESSION_SCHEMA,
    MHC_SCHEMA,
    MS_PEPTIDES_SCHEMA,
    PAIRED_COMPARISONS_SCHEMA,
    PMHC_ASSAYS_SCHEMA,
    PROCESSING_ASSAYS_SCHEMA,
    RECEPTOR_ASSAYS_SCHEMA,
    SAMPLES_SCHEMA,
    STRUCTURAL_REGISTERS_SCHEMA,
)
from tests.test_provenance import _row
from tests.test_scanner import _write_tiny_iedb_csv


def _sample_v2_tables() -> dict[str, pa.Table]:
    mhc = pa.Table.from_pylist(
        [
            {
                "mhc_id": 0,
                "canonical_allele": "HLA-A*02:01",
                "mhc_class": "I",
                "gene": "A",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "GSHSMRYF",
                "groove2": "GSHTVQRMY",
                "stalk1": "",
                "stalk2": "",
                "binding_groove": "GSHSMRYFGSHTVQRMY",
                "groove_surface": "YFM",
                "aliases": "A2;HLA-A2",
            },
            {
                "mhc_id": 1,
                "canonical_allele": "HLA-B*07:02",
                "mhc_class": "I",
                "gene": "B",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "GSHSMRYF",
                "groove2": "GSHTLQRMY",
                "stalk1": "",
                "stalk2": "",
                "binding_groove": "GSHSMRYFGSHTLQRMY",
                "groove_surface": "YFL",
                "aliases": "B7",
            },
        ],
        schema=MHC_SCHEMA,
    )

    proteins = build_deduplicated_proteins(
        [
            ProteomeSourceSpec(
                release_tag="ensembl:112",
                species="Homo sapiens",
                kind="records",
                is_default_background=True,
                priority=0,
                records=(
                    ProteinRecord(
                        accession="ENSP00000269305",
                        sequence="MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM",
                        gene_id="ENSG00000141510",
                        gene_name="TP53",
                        gene_biotype="protein_coding",
                        transcript_id="ENST00000269305",
                        is_canonical_transcript=True,
                    ),
                ),
            )
        ]
    )

    peptide_mappings = map_peptides_fast(
        {"Homo sapiens": ["EPPLSQETF", "LLPENNVLS"]},
        proteins,
        flank=5,
        min_length=7,
    )

    expression = pa.Table.from_pylist(
        [
            {
                "expression_profile_id": "HeLa",
                "modality": "rna_gene",
                "source_id": "DepMap_24Q4_gene",
                "quantity_type": "ptpm",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "protein_accession": "",
                "value": 31.0,
                "tpm": 31.0,
                "log2_tpm": 5.0,
                "protein_log2_intensity": None,
                "protein_ppm": None,
            }
        ],
        schema=EXPRESSION_SCHEMA,
    )

    def _sample_row(**overrides):
        base = {
            "sample_id": 0,
            "sample_key": "s0",
            "study_id": "study_a",
            "dataset_id": "iedb",
            "pmid": 12345678,
            "reference_year": 2022,
            "benchmark_partition": "",
            "split": "train",
            "unseen_study_val": False,
            "species_apc": "Homo sapiens",
            "species_mhc": "Homo sapiens",
            "species_antigen": "Homo sapiens",
            "cell_line_name": "HeLa",
            "source_tissue": "cervix",
            "organ_system": "reproductive_female",
            "disease": "healthy",
            "disease_category": "healthy",
            "expression_profile_id": "HeLa",
            "expression_match_tier": 1,
            "expression_backend": "depmap_rna",
            "bulk_protein_profile_id": "",
            "mhc_ids": [0, 1],
            "mhc_class": "I",
            "mhc_resolution_status": "resolved",
            "is_monoallelic": False,
            "has_predicted_restriction": False,
            "mhc_allele_set_completeness": "complete",
            "mhc_typing_resolution": "multi_allele",
            "allele_pairing_status": "single_chain_class_i",
            "mhc_capture_locus": "HLA-I",
            "capture_clone": "W6/32",
            "fdr_tier": "strict_le_1pct",
            "fdr_level": "peptide",
            "specimen_context": ["cell_line"],
            "processing_pathway": "endogenous_mhc_presentation",
            "active_machinery": "constitutive_proteasome;TAP;ERAP1",
            "absent_machinery": "",
            "cytokines": "",
            "perturbation_target": "",
            "perturbation_mode": "none",
            "ms_scope": "mhc_elution",
            "ms_acquisition_scheme": "dia_pasef",
            "ms_acquisition_paradigm": "dia",
            "ms_analyzer_family": "timstof",
            "ms_ion_mobility": "tims",
            "ms_fragmentation_mode": "cid",
            "ms_alkylation_state": "alkylated",
            "ms_reduction_reagent": "tcep",
            "ms_alkylation_timing": "post_elution",
            "ms_labeling_chemistry": "label_free",
            "ms_prep_protocol": "acid_elution_ip",
            "ms_search_mode": "direct_dia",
            "ms_rescoring_method": "ms2rescore",
            "ms_id_evidence": "dia_direct_fragment",
            "ms_quant_ion_source": "ms2_fragment",
            "ms_dia_window_tier": "variable",
            "ms_dia_window_width_th": None,
            "ms_library_provenance": "in_silico_predicted",
            "ms_binding_post_filter": "none",
            "digestion_enzyme": "none",
            "assay_preparation": "",
            "assay_mechanism": "",
            "assay_detector": "",
            "delivery_mode": "",
            "temperature_c": None,
            "ph": None,
            "incubation_time_min": None,
        }
        base.update(overrides)
        return base

    samples = pa.Table.from_pylist(
        [
            _sample_row(sample_id=0, sample_key="elution_wt"),
            _sample_row(
                sample_id=1,
                sample_key="elution_ko",
                pmid=23456789,
                reference_year=2025,
                split="validation",
                unseen_study_val=True,
                expression_match_tier=2,
                perturbation_target="ERAP1",
                perturbation_mode="knockout",
                absent_machinery="ERAP1",
            ),
            _sample_row(
                sample_id=2,
                sample_key="bulk_hela",
                study_id="bekker_jensen_2017",
                dataset_id="bulk_proteomics",
                pmid=28604659,
                reference_year=2017,
                mhc_ids=[],
                mhc_class="",
                mhc_resolution_status="untyped_mhc",
                processing_pathway="none_non_mhc",
                ms_scope="bulk_shotgun",
                digestion_enzyme="trypsin",
            ),
            _sample_row(
                sample_id=3,
                sample_key="binding_panel",
                study_id="kim2014",
                dataset_id="kim2014",
                pmid=24755309,
                reference_year=2014,
                benchmark_partition="kim2014_bd2013",
                expression_profile_id="",
                expression_match_tier=6,
                expression_backend="none",
                mhc_ids=[],
                fdr_tier="",
                fdr_level="",
                processing_pathway="cell_free_pmhc_loading",
                ms_scope="",
                ms_acquisition_scheme="",
                ms_acquisition_paradigm="",
                ms_analyzer_family="",
                ms_ion_mobility="",
                ms_fragmentation_mode="",
                ms_alkylation_state="",
                ms_reduction_reagent="",
                ms_alkylation_timing="",
                ms_labeling_chemistry="",
                ms_prep_protocol="",
                ms_search_mode="",
                ms_rescoring_method="",
                ms_id_evidence="",
                ms_quant_ion_source="",
                ms_dia_window_tier="",
                ms_dia_window_width_th=None,
                ms_library_provenance="",
                ms_binding_post_filter="",
                assay_preparation="purified",
                assay_mechanism="competitive_binding",
                assay_detector="fluorescence_or_luminescence",
                delivery_mode="recombinant_pmhc",
                temperature_c=23.0,
                ph=7.0,
            ),
        ],
        schema=SAMPLES_SCHEMA,
    )

    mhc_ms = pa.Table.from_pylist(
        [
            {
                "obs_id": 100,
                "sample_id": 0,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": None,  # inherits samples[0].mhc_ids == [0, 1]
                "source_record_id": "record:iedb:row:1",
                "training_set_overlap": [],
                "is_primary_precursor": True,
                "detected": True,
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_id_evidence": "msms_direct",
                "ms_confidence_tier": "fdr_1pct",
                "n_psms": 14,
                "qvalue": 0.001,
                "pep": 0.0005,
                "n_replicates_detected": 3,
                "n_replicates_total": 3,
                "intensity": 24.5,
                "intensity_unit": "log2_ms1",
                "is_below_lod": False,
                "lod_value": 15.0,
                "lod_basis": "sample_min_intensity",
                "precursor_charge": 2,
                "retention_time_min": 42.3,
                "irt": 55.1,
                "irt_predicted": 54.8,
                "ion_mobility_inv_k0": 0.94,
                "ccs_a2": 325.0,
                "source_measurement_id": "m:100",
                "measured_pool": "hla_class_i_elution",
                "eligibility_status": "admitted",
                "quant_evidence_type": "msms_direct",
                "quantity_kind": "intensity",
                "protein_group_id": "",
            },
            {
                "obs_id": 101,
                "sample_id": 0,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": [0],  # explicit monoallelic override
                "source_record_id": "record:iedb:row:1:z3",
                "training_set_overlap": [],
                "is_primary_precursor": False,
                "detected": True,
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_id_evidence": "msms_direct",
                "ms_confidence_tier": "fdr_1pct",
                "n_psms": 3,
                "qvalue": 0.004,
                "pep": 0.002,
                "n_replicates_detected": 2,
                "n_replicates_total": 3,
                "intensity": 21.0,
                "intensity_unit": "log2_ms1",
                "is_below_lod": False,
                "lod_value": 15.0,
                "lod_basis": "sample_min_intensity",
                "precursor_charge": 3,
                "retention_time_min": 42.3,
                "irt": 55.1,
                "irt_predicted": 54.8,
                "ion_mobility_inv_k0": 0.81,
                "ccs_a2": 360.0,
                "source_measurement_id": "m:101",
                "measured_pool": "hla_class_i_elution",
                "eligibility_status": "admitted",
                "quant_evidence_type": "msms_direct",
                "quantity_kind": "intensity",
                "protein_group_id": "",
            },
            {
                "obs_id": 102,
                "sample_id": 1,
                "peptide": "LLPENNVLS",
                "peptide_proforma": "LLPENNVLS",
                "wt_peptide": "",
                "mhc_ids": None,
                "source_record_id": "record:iedb:row:2",
                "training_set_overlap": ["netmhcpan_4_1"],
                "is_primary_precursor": True,
                "detected": True,
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_id_evidence": "msms_direct",
                "ms_confidence_tier": "fdr_1pct",
                "n_psms": 5,
                "qvalue": 0.002,
                "pep": 0.001,
                "n_replicates_detected": 3,
                "n_replicates_total": 3,
                "intensity": 22.0,
                "intensity_unit": "log2_ms1",
                "is_below_lod": False,
                "lod_value": None,
                "lod_basis": "",
                "precursor_charge": 2,
                "retention_time_min": 38.0,
                "irt": None,
                "irt_predicted": None,
                "ion_mobility_inv_k0": None,
                "ccs_a2": None,
                "source_measurement_id": "m:102",
                "measured_pool": "hla_class_i_elution",
                "eligibility_status": "admitted",
                "quant_evidence_type": "msms_direct",
                "quantity_kind": "intensity",
                "protein_group_id": "",
            },
        ],
        schema=MS_PEPTIDES_SCHEMA,
    )

    bulk_ms = pa.Table.from_pylist(
        [
            {
                "obs_id": 200,
                "sample_id": 2,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": [],
                "source_record_id": "record:bj:row:1",
                "training_set_overlap": [],
                "is_primary_precursor": True,
                "detected": True,
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_id_evidence": "msms_direct",
                "ms_confidence_tier": "fdr_1pct",
                "n_psms": 8,
                "qvalue": 0.001,
                "pep": None,
                "n_replicates_detected": 3,
                "n_replicates_total": 3,
                "intensity": 26.1,
                "intensity_unit": "log2_ms1",
                "is_below_lod": False,
                "lod_value": None,
                "lod_basis": "",
                "precursor_charge": 2,
                "retention_time_min": 42.1,
                "irt": 55.0,
                "irt_predicted": None,
                "ion_mobility_inv_k0": None,
                "ccs_a2": None,
                "source_measurement_id": "m:200",
                "measured_pool": "bulk_proteomics",
                "eligibility_status": "admitted",
                "quant_evidence_type": "msms_direct",
                "quantity_kind": "intensity",
                "protein_group_id": "",
            }
        ],
        schema=MS_PEPTIDES_SCHEMA,
    )

    pmhc = pa.Table.from_pylist(
        [
            {
                "obs_id": 300,
                "sample_id": 3,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": [0],
                "source_record_id": "record:kim2014:row:1",
                "training_set_overlap": [],
                "endpoint": "ic50",
                "value": 45.2,
                "qualifier": "=",
                "unit": "nM",
                "is_below_lod": False,
                "lod_value": None,
                "unit_review_status": "verified",
                "qualifier_provenance": "reported_exact",
                "measurement_relation": "exact",
                "value_lower": None,
                "value_upper": None,
                "lower_inclusive": None,
                "upper_inclusive": None,
                "raw_value": 45.2,
                "raw_qualifier": "=",
                "provider_qualifier": "",
                "operator_review_status": "unreviewed",
                "operator_review_revision": "",
                "operator_evidence": "",
                "source_category": "",
                "source_reference_id": "pmid:24700001",
                "protocol_id": "",
            }
        ],
        schema=PMHC_ASSAYS_SCHEMA,
    )

    processing = pa.Table.from_pylist(
        [
            {
                "obs_id": 400,
                "sample_id": 0,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": [],
                "source_record_id": "record:proc:row:1",
                "training_set_overlap": [],
                "processing_stage": "proteasome",
                "substrate_protein_id": 0,
                "precursor_peptide": "SVEPPLSQETFSDL",
                "cleavage_site": 11,
                "endpoint": "cleavage_intensity",
                "value": 1200.0,
                "qualifier": "=",
                "unit": "intensity",
                "is_below_lod": False,
                "lod_value": None,
            }
        ],
        schema=PROCESSING_ASSAYS_SCHEMA,
    )

    receptors = pa.Table.from_pylist(
        [
            {
                "obs_id": 500,
                "sample_id": 0,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "wt_peptide": "",
                "mhc_ids": [0],
                "source_record_id": "record:tcell:row:1",
                "training_set_overlap": [],
                "receptor_family": "tcr",
                "coreceptor": "CD8",
                "receptor_gene": "",
                "assay_family": "multimer",
                "in_vivo_exposure": "infection",
                "apc_context": "pbmc",
                "antigen_origin": "viral",
                "effector_tcr_name": "DMF5",
                "tcr_alpha": "CAVNFGGGKLIF",
                "tcr_beta": "CASSLSFGTEAFF",
                "tcr_cdr3_alpha": "CAVNFGGGKLIF",
                "tcr_cdr3_beta": "CASSLSFGTEAFF",
                "tcr_sequence_provenance": "cdr3_vj_only",
                "receptor_origin": "endogenous_single_cell_paired",
                "pmhc_presentation_format": "pmhc_tetramer",
                "verification_assay": "functional_pulsed_targets",
                "curation_confidence_tier": "vdjdb_score_2",
                "evidence_criteria": [
                    "confirmed:functional_pulsed_targets",
                    "primary:tetramer_sort",
                ],
                "clonal_frequency": 0.12,
                "host_mhc_genotype": "HLA-A*02:01",
                "endpoint": "tcr_binding",
                "value": 1.0,
                "qualifier": "=",
                "unit": "binary",
                "n_subjects_tested": 10,
                "n_subjects_responded": 7,
            }
        ],
        schema=RECEPTOR_ASSAYS_SCHEMA,
    )

    paired_comparisons = pa.Table.from_pylist(
        [
            {
                "comparison_id": 1,
                "comparison_type": "apc_perturbation",
                "sample_id_a": 0,
                "sample_id_b": 1,
                "obs_id_a": 100,
                "obs_id_b": 102,
                "peptide": "EPPLSQETF",
                "peptide_proforma": "EPPLSQETF",
                "protein_group_id": "",
                "quantity_kind": "intensity",
                "mhc_ids": [0, 1],
                "perturbation_target": "ERAP1",
                "condition_a": "WT",
                "condition_b": "ERAP1_KO",
                "value_a": 24.5,
                "value_b": 22.0,
                "delta_value": -2.5,
                "delta_unit": "log2_fc",
                "fc_censor_status": "exact",
                "target_log2_fc": -2.5,
                "p_value": 0.001,
                "q_value": 0.01,
            }
        ],
        schema=PAIRED_COMPARISONS_SCHEMA,
    )

    structural_registers = pa.Table.from_pylist(
        [
            {
                "register_id": 0,
                "pdb_id": "1DUZ",
                "mhc_id": 0,
                "mhc_class": "I",
                "species": "Homo sapiens",
                "mhc_allele": "HLA-A*02:01",
                "groove1": "GSHSMRYF",
                "groove2": "GSHTVQRMY",
                "alpha_chain": "A",
                "beta_chain": "",
                "peptide_chain": "C",
                "peptide": "EPPLSQETF",
                "core_start": 0,
                "core_9mer": "EPPLSQETF",
                "binding_span": "EPPLSQETF",
                "p2_pos": 1,
                "p_omega_pos": 8,
                "bulge_len": 0,
                "n_pfr_len": 0,
                "c_pfr_len": 0,
                "d_p1_a": None,
                "d_p4_a": None,
                "d_p6_a": None,
                "d_p9_a": None,
                "d_p2_a": 5.2,
                "d_p_omega_a": 5.4,
                "margin_a": 4.1,
                "is_tethered": False,
                "resolution_a": 1.8,
                "release_date": "2000-01-01",
                "split": "train",
            },
            {
                "register_id": 1,
                "pdb_id": "1DLH",
                "mhc_id": None,
                "mhc_class": "II",
                "species": "Homo sapiens",
                "mhc_allele": "HLA-DRA*01:01/HLA-DRB1*01:01",
                "groove1": "IKEEHVIIQ",
                "groove2": "GDTRPRFLW",
                "alpha_chain": "A",
                "beta_chain": "B",
                "peptide_chain": "C",
                "peptide": "PKYVKQNTLKLAT",
                "core_start": 2,
                "core_9mer": "YVKQNTLKL",
                "binding_span": "YVKQNTLKL",
                "p2_pos": None,
                "p_omega_pos": None,
                "bulge_len": None,
                "n_pfr_len": 2,
                "c_pfr_len": 2,
                "d_p1_a": 6.1,
                "d_p4_a": 6.2,
                "d_p6_a": 5.8,
                "d_p9_a": 6.3,
                "d_p2_a": None,
                "d_p_omega_a": None,
                "margin_a": 6.4,
                "is_tethered": False,
                "resolution_a": 2.8,
                "release_date": "1994-01-01",
                "split": "validation",
            },
            {
                "register_id": 2,
                "pdb_id": "1BX2",
                "mhc_id": None,
                "mhc_class": "II",
                "species": "Homo sapiens",
                "mhc_allele": "HLA-DRA*01:01/HLA-DRB1*15:01",
                "groove1": "IKEEHVIIQ",
                "groove2": "GDTRPRFLQ",
                "alpha_chain": "A",
                "beta_chain": "B",
                "peptide_chain": "C",
                "peptide": "ENPVVHFFKNIVTPR",
                "core_start": 4,
                "core_9mer": "VHFFKNIVT",
                "binding_span": "VHFFKNIVT",
                "p2_pos": None,
                "p_omega_pos": None,
                "bulge_len": None,
                "n_pfr_len": 4,
                "c_pfr_len": 2,
                "d_p1_a": 6.0,
                "d_p4_a": 6.1,
                "d_p6_a": 5.9,
                "d_p9_a": 6.2,
                "d_p2_a": None,
                "d_p_omega_a": None,
                "margin_a": 5.8,
                "is_tethered": False,
                "resolution_a": 2.6,
                "release_date": "1998-01-01",
                "split": "test",
            },
        ],
        schema=STRUCTURAL_REGISTERS_SCHEMA,
    )

    return {
        "mhc.parquet": mhc,
        "proteins.parquet": proteins,
        "peptide_mappings.parquet": peptide_mappings,
        "expression.parquet": expression,
        "samples.parquet": samples,
        "structural_registers.parquet": structural_registers,
        "mhc_ms_peptides.parquet": mhc_ms,
        "bulk_ms_peptides.parquet": bulk_ms,
        "pmhc_assays.parquet": pmhc,
        "processing_assays.parquet": processing,
        "receptor_assays.parquet": receptors,
        "paired_comparisons.parquet": paired_comparisons,
    }


def test_write_verify_and_open_release_roundtrip_and_embargo_filtering(tmp_path):
    rel_dir = tmp_path / "releases" / "v15"
    tables = _sample_v2_tables()
    manifest = write_release(rel_dir, tables, metadata={"release_name": "v15"})
    assert manifest["format"] == FORMAT_NAME
    assert manifest["schema_version"] == SCHEMA_VERSION
    for name in (*DIMENSION_TABLES, *FACT_TABLES):
        assert (rel_dir / name).is_file()
        assert name in manifest["files"]

    report = verify_release_dir(rel_dir, check_hashes=True, check_foreign_keys=True)
    assert report["row_counts"]["mhc_ms_peptides.parquet"] == 3
    assert report["row_counts"]["bulk_ms_peptides.parquet"] == 1

    # Top-level lazy export hitlist.open_release works cleanly.
    rel = hitlist.open_release(rel_dir, verify_hashes=True)
    assert isinstance(rel, type(open_release(rel_dir)))
    assert not rel.has_provenance
    assert rel.mhc.num_rows == 2
    assert rel.samples.num_rows == 4

    # Embargo + split filtering on tiny samples.parquet -> vectorized int32 fact filters.
    train_pre_2023 = rel.filter_sample_ids(
        splits=["train"],
        max_reference_year=2023,
        exclude_benchmark_partitions=["kim2014_bd2013"],
    )
    assert train_pre_2023.to_pylist() == [0, 2]

    # Elution-only presentation vs joint all_ms_peptides() zero-copy union.
    elution_primary = rel.mhc_ms_peptides(sample_ids=train_pre_2023, primary_precursors_only=True)
    assert elution_primary.num_rows == 1
    assert elution_primary.column("obs_id").to_pylist() == [100]

    all_ms = rel.all_ms_peptides(sample_ids=train_pre_2023)
    assert all_ms.num_rows == 3  # 2 MHC precursors + 1 bulk shotgun precursor

    # Row-level training_set_overlap exclusion (plus backward-compat exclude_overlap_flags alias).
    no_eval = rel.mhc_ms_peptides(exclude_training_set_overlap=["netmhcpan_4_1"])
    assert no_eval.column("obs_id").to_pylist() == [100, 101]
    no_eval_alias = rel.mhc_ms_peptides(exclude_overlap_flags=["netmhcpan_4_1"])
    assert no_eval_alias.column("obs_id").to_pylist() == [100, 101]

    # Effective MHC resolution: null inherits samples.mhc_ids, explicit list overrides.
    eff = rel.resolve_effective_mhc_ids(rel.mhc_ms_peptides())
    assert eff.to_pylist() == [[0, 1], [0], [0, 1]]

    # Paired comparisons filtered by allowed sample_ids requires BOTH arms in allowed set.
    assert rel.paired_comparisons(sample_ids=[0]).num_rows == 0
    assert rel.paired_comparisons(sample_ids=[0, 1]).num_rows == 1

    # Expression tier filtering (#1778): tier 1 = [0, 2], <=2 = [0, 1, 2], invalid raises.
    assert rel.filter_sample_ids(max_expression_match_tier=1).to_pylist() == [0, 2]
    assert rel.filter_sample_ids(max_expression_match_tier=2).to_pylist() == [0, 1, 2]
    for bad_tier in (-1, 7, True):
        with pytest.raises(ValueError, match="max_expression_match_tier"):
            rel.filter_sample_ids(max_expression_match_tier=bad_tier)

    # First-class structural pMHC binding registers (#1795).
    assert rel.structural_registers().num_rows == 3
    assert rel.structural_registers(split="validation").column("pdb_id").to_pylist() == ["1DLH"]
    assert rel.structural_registers(mhc_class="II").num_rows == 2


def test_verify_release_rejects_fk_bulk_mhc_dup_obs_and_hash_tampering(tmp_path):
    base = _sample_v2_tables()

    # 1. Non-empty mhc_ids on bulk_ms_peptides is rejected.
    bad_bulk = dict(base)
    bad_bulk["bulk_ms_peptides.parquet"] = base["bulk_ms_peptides.parquet"].set_column(
        base["bulk_ms_peptides.parquet"].schema.get_field_index("mhc_ids"),
        "mhc_ids",
        pa.array([[0]], type=pa.list_(pa.int32())),
    )
    with pytest.raises(ValueError, match="bulk_ms_peptides"):
        write_release(tmp_path / "bad_bulk", bad_bulk)

    # 2. Dangling sample_id FK is rejected.
    bad_fk = dict(base)
    bad_fk["pmhc_assays.parquet"] = base["pmhc_assays.parquet"].set_column(
        base["pmhc_assays.parquet"].schema.get_field_index("sample_id"),
        "sample_id",
        pa.array([999], type=pa.int32()),
    )
    with pytest.raises(ValueError, match="dangling foreign key"):
        write_release(tmp_path / "bad_fk", bad_fk)

    # 3. Duplicate obs_id across two fact tables is rejected.
    bad_dup = dict(base)
    bad_dup["pmhc_assays.parquet"] = base["pmhc_assays.parquet"].set_column(
        base["pmhc_assays.parquet"].schema.get_field_index("obs_id"),
        "obs_id",
        pa.array([100], type=pa.int64()),
    )
    with pytest.raises(ValueError, match="Duplicate obs_id"):
        write_release(tmp_path / "bad_dup", bad_dup)

    # 4. SHA-256 mismatch is caught on verify.
    good_dir = tmp_path / "good"
    write_release(good_dir, base)
    (good_dir / "mhc.parquet").write_bytes((good_dir / "mhc.parquet").read_bytes() + b"x")
    with pytest.raises(ValueError, match=r"size mismatch|SHA-256"):
        verify_release_dir(good_dir, check_hashes=True)

    # 5. Expression provenance & modality FK checks (#1778).
    def _with_sample_col(col: str, vals: list, typ: pa.DataType) -> dict[str, pa.Table]:
        out = dict(base)
        s = base["samples.parquet"]
        out["samples.parquet"] = s.set_column(
            s.schema.get_field_index(col), col, pa.array(vals, type=typ)
        )
        return out

    with pytest.raises(ValueError, match="expression_match_tier"):
        write_release(
            tmp_path / "bad_tier",
            _with_sample_col("expression_match_tier", [9, 2, 1, 6], pa.int8()),
        )
    with pytest.raises(ValueError, match="expression_backend"):
        write_release(
            tmp_path / "bad_backend",
            _with_sample_col(
                "expression_backend", ["bogus", "depmap_rna", "depmap_rna", "none"], pa.string()
            ),
        )
    with pytest.raises(ValueError, match=r"requires tier in 0\.\.5"):
        write_release(
            tmp_path / "bad_linked_tier6",
            _with_sample_col("expression_match_tier", [6, 2, 1, 6], pa.int8()),
        )
    # Sample claims bulk_protein backend, but expression.parquet only has rna_gene for HeLa.
    with pytest.raises(ValueError, match="dangling bulk_protein foreign keys"):
        write_release(
            tmp_path / "bad_modality_mismatch",
            _with_sample_col(
                "expression_backend",
                ["bulk_protein", "depmap_rna", "depmap_rna", "none"],
                pa.string(),
            ),
        )
    # Dangling bulk_protein_profile_id FK is also caught even when expression_profile_id is RNA.
    with pytest.raises(ValueError, match="dangling bulk_protein foreign keys"):
        write_release(
            tmp_path / "bad_bulk_prof_fk",
            _with_sample_col(
                "bulk_protein_profile_id",
                ["HeLa", "", "", ""],
                pa.string(),
            ),
        )

    # 6. SCHEMA_VERSION = 6 immunological terminology & enum invariants (#1786).
    from hitlist.tcell_immunogenicity import ANTIGEN_ORIGIN_VALUES as TCELL_ANTIGEN_ORIGINS
    from hitlist.v2.schema import ANTIGEN_ORIGIN_VALUES as V2_ANTIGEN_ORIGINS

    assert set(TCELL_ANTIGEN_ORIGINS) | {""} == V2_ANTIGEN_ORIGINS

    # Non-MS sample (sample_id=3, ms_scope="") must not carry proteomics MS fdr_tier or fdr_level.
    with pytest.raises(ValueError, match="strictly proteomics MS FDR"):
        write_release(
            tmp_path / "bad_nonms_fdr",
            _with_sample_col(
                "fdr_tier",
                ["strict_le_1pct", "strict_le_1pct", "strict_le_1pct", "strict_le_1pct"],
                pa.string(),
            ),
        )
    # Non-pathway modality names are rejected in samples.processing_pathway.
    with pytest.raises(ValueError, match=r"samples\.processing_pathway"):
        write_release(
            tmp_path / "bad_pathway",
            _with_sample_col(
                "processing_pathway",
                [
                    "tcr_phage_display_library",
                    "endogenous_mhc_presentation",
                    "none_non_mhc",
                    "cell_free_pmhc_loading",
                ],
                pa.string(),
            ),
        )

    def _with_rec_col(col: str, vals: list, typ: pa.DataType) -> dict[str, pa.Table]:
        out = dict(base)
        r = base["receptor_assays.parquet"]
        out["receptor_assays.parquet"] = r.set_column(
            r.schema.get_field_index(col), col, pa.array(vals, type=typ)
        )
        return out

    # Primary NK receptors must never appear in coreceptor (CD8/CD4 only).
    with pytest.raises(ValueError, match=r"receptor_assays\.coreceptor"):
        write_release(
            tmp_path / "bad_coreceptor",
            _with_rec_col("coreceptor", ["NKG2A_CD94"], pa.string()),
        )
    # Raw species strings must never appear in canonical antigen_origin.
    with pytest.raises(ValueError, match=r"receptor_assays\.antigen_origin"):
        write_release(
            tmp_path / "bad_ant_origin",
            _with_rec_col("antigen_origin", ["InfluenzaA"], pa.string()),
        )
    # clonal_frequency must lie in [0.0, 1.0].
    with pytest.raises(ValueError, match=r"receptor_assays\.clonal_frequency"):
        write_release(
            tmp_path / "bad_clonal_freq",
            _with_rec_col("clonal_frequency", [1.5], pa.float32()),
        )

    # 7. SCHEMA_VERSION = 7 controlled vocabulary & expression unit invariants (#1778).
    with pytest.raises(ValueError, match=r"samples\.mhc_class"):
        write_release(
            tmp_path / "bad_mhc_class",
            _with_sample_col("mhc_class", ["MHCI", "I", "", "I"], pa.string()),
        )
    with pytest.raises(ValueError, match=r"samples\.source_tissue"):
        write_release(
            tmp_path / "bad_source_tissue",
            _with_sample_col(
                "source_tissue", ["pancrease", "cervix", "cervix", "cervix"], pa.string()
            ),
        )
    with pytest.raises(ValueError, match=r"samples\.perturbation_mode"):
        write_release(
            tmp_path / "bad_pert_mode",
            _with_sample_col(
                "perturbation_mode", ["baseline", "knockout", "none", "none"], pa.string()
            ),
        )
    with pytest.raises(ValueError, match=r"samples\.assay_detector"):
        write_release(
            tmp_path / "bad_detector",
            _with_sample_col(
                "assay_detector",
                ["", "", "", "bogus_custom_detector"],
                pa.string(),
            ),
        )
    # Non-TPM quantity_type (e.g. ntpm) must NEVER populate tpm / log2_tpm.
    bad_ntpm = dict(base)
    e = base["expression.parquet"]
    bad_ntpm["expression.parquet"] = e.set_column(
        e.schema.get_field_index("quantity_type"),
        "quantity_type",
        pa.array(["ntpm"], type=pa.string()),
    )
    with pytest.raises(ValueError, match="tpm/log2_tpm must be NULL"):
        write_release(tmp_path / "bad_ntpm_tpm", bad_ntpm)
    # Manifest expression_sources must document every source_id present in expression.parquet.
    with pytest.raises(ValueError, match=r"manifest\.expression_sources missing"):
        write_release(
            tmp_path / "bad_expr_meta",
            base,
            metadata={"expression_sources": {}},
        )
    # Generalized reference_rnaseq cross-species guard (Bos taurus profile on Gallus gallus fails).
    bad_ref_sp = dict(base)
    bad_ref_sp["expression.parquet"] = pa.Table.from_pylist(
        [
            {
                "expression_profile_id": "Bos taurus:spleen",
                "modality": "rna_gene",
                "source_id": "EBI_Cattle_EMTAB2798_gene",
                "quantity_type": "tpm",
                "gene_id": "ENSBTAG00000000001",
                "gene_name": "TP53",
                "transcript_id": "",
                "protein_accession": "",
                "value": 31.0,
                "tpm": 31.0,
                "log2_tpm": 5.0,
                "protein_log2_intensity": None,
                "protein_ppm": None,
            }
        ],
        schema=EXPRESSION_SCHEMA,
    )
    s_ref = base["samples.parquet"]
    for col, vals in [
        ("species_apc", ["Gallus gallus", "Homo sapiens", "Homo sapiens", "Homo sapiens"]),
        ("expression_profile_id", ["Bos taurus:spleen", "", "", ""]),
        ("expression_match_tier", [5, 6, 6, 6]),
        ("expression_backend", ["reference_rnaseq", "none", "none", "none"]),
    ]:
        idx = s_ref.schema.get_field_index(col)
        s_ref = s_ref.set_column(idx, col, pa.array(vals, type=s_ref.schema.field(idx).type))
    bad_ref_sp["samples.parquet"] = s_ref
    with pytest.raises(ValueError, match="Cross-species expression leak: reference_rnaseq"):
        write_release(tmp_path / "bad_ref_species", bad_ref_sp)

    # 8. SCHEMA_VERSION = 8 MS cysteine chemistry & structural register invariants (#1792, #1795).
    with pytest.raises(ValueError, match=r"samples\.ms_reduction_reagent"):
        write_release(
            tmp_path / "bad_red_reagent",
            _with_sample_col(
                "ms_reduction_reagent", ["bme_invalid", "tcep", "tcep", ""], pa.string()
            ),
        )
    with pytest.raises(ValueError, match=r"samples\.ms_alkylation_timing"):
        write_release(
            tmp_path / "bad_alk_timing",
            _with_sample_col(
                "ms_alkylation_timing",
                ["pre_culture", "post_elution", "post_elution", ""],
                pa.string(),
            ),
        )
    with pytest.raises(ValueError, match="MS protocol field"):
        write_release(
            tmp_path / "bad_nonms_red",
            _with_sample_col("ms_reduction_reagent", ["tcep", "tcep", "tcep", "dtt"], pa.string()),
        )

    sr = base["structural_registers.parquet"]
    bad_sr_core = dict(base)
    bad_sr_core["structural_registers.parquet"] = sr.set_column(
        sr.schema.get_field_index("core_9mer"),
        "core_9mer",
        pa.array(["AAAAAAAAA", "YVKQNTLKL", "VHFFKNIVT"], type=pa.string()),
    )
    with pytest.raises(ValueError, match="does not match peptide"):
        write_release(tmp_path / "bad_sr_core", bad_sr_core)

    bad_sr_leak = dict(base)
    # Swap I->L on validation peptide so I/L-collapsed core_9mer collides with train!
    bad_sr_leak["structural_registers.parquet"] = sr.set_column(
        sr.schema.get_field_index("peptide"),
        "peptide",
        pa.array(["EPPLSQETF", "PKYVKQNTLKLAT", "ENPVVHFFKNLVTPR"], type=pa.string()),
    )
    # Now put an I/L-equivalent copy of train's core_9mer into validation
    bad_sr_leak["structural_registers.parquet"] = sr.set_column(
        sr.schema.get_field_index("peptide"),
        "peptide",
        pa.array(["EPPLSQETF", "AAEPPISQETFAA", "ENPVVHFFKNIVTPR"], type=pa.string()),
    )
    bad_sr_leak["structural_registers.parquet"] = bad_sr_leak[
        "structural_registers.parquet"
    ].set_column(
        sr.schema.get_field_index("core_9mer"),
        "core_9mer",
        pa.array(["EPPLSQETF", "EPPISQETF", "VHFFKNIVT"], type=pa.string()),
    )
    with pytest.raises(ValueError, match="I/L-collapsed"):
        write_release(tmp_path / "bad_sr_leak", bad_sr_leak)

    bad_sr_mhc = dict(base)
    bad_sr_mhc["structural_registers.parquet"] = sr.set_column(
        sr.schema.get_field_index("mhc_id"),
        "mhc_id",
        pa.array([999, None, None], type=pa.int32()),
    )
    with pytest.raises(ValueError, match=r"structural_registers\.mhc_id"):
        write_release(tmp_path / "bad_sr_mhc", bad_sr_mhc)


def test_bronze_iedb_csv_chunked_matches_serial_with_caching_and_zip(tmp_path):
    csv_path = tmp_path / "iedb.csv"
    rows = [
        _row("http://www.iedb.org/assay/1", 'multiline\ncomment with "quotes"'),
        _row("http://www.iedb.org/assay/2", "plain row"),
        _row("http://www.iedb.org/assay/3", 'escaped ""quotes"" here'),
        _row("http://www.iedb.org/assay/4", "row four"),
        _row("http://www.iedb.org/assay/5", "row five"),
        _row("http://www.iedb.org/assay/6", "row six"),
    ]
    _write_tiny_iedb_csv(csv_path, rows)

    serial_art = ingest_iedb_cedar_bronze(
        "iedb_serial", csv_path, cache_dir=tmp_path / "bronze", max_workers=1
    )
    assert not serial_art.cache_hit
    assert serial_art.n_rows == 6
    assert serial_art.n_parts == 1

    # Warm cache hit returns immediately without rebuilding.
    warm_art = ingest_iedb_cedar_bronze(
        "iedb_serial", csv_path, cache_dir=tmp_path / "bronze", max_workers=1
    )
    assert warm_art.cache_hit
    assert warm_art.source_sha256 == serial_art.source_sha256

    # Multi-chunk C++ pyarrow.csv matches serial rows and exact 1-based source_row!
    chunked_art = ingest_iedb_cedar_bronze(
        "iedb_chunked",
        csv_path,
        cache_dir=tmp_path / "bronze",
        max_workers=3,
        min_chunk_bytes=0,
    )
    assert not chunked_art.cache_hit
    assert chunked_art.n_parts >= 2
    assert chunked_art.n_rows == 6
    assert serial_art.read_table().equals(chunked_art.read_table())
    assert chunked_art.read_table(columns=["source_row"]).column("source_row").to_pylist() == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]

    # ZIP input works identically.
    zip_path = tmp_path / "iedb.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(csv_path, arcname="mhc_ligand_full.csv")
    zip_art = ingest_iedb_cedar_bronze("iedb_zip", zip_path, cache_dir=tmp_path / "bronze")
    assert serial_art.read_table().equals(zip_art.read_table())

    # Generic ensure_bronze_table caches and invalidates on content change.
    calls = 0

    def _build():
        nonlocal calls
        calls += 1
        return empty_table("mhc.parquet")

    src_txt = tmp_path / "kim.txt"
    src_txt.write_text("v1\n", encoding="utf-8")
    a1 = ensure_bronze_table("kim", [src_txt], _build, cache_dir=tmp_path / "bronze")
    a2 = ensure_bronze_table("kim", [src_txt], _build, cache_dir=tmp_path / "bronze")
    assert not a1.cache_hit and a2.cache_hit and calls == 1
    src_txt.write_text("v2-changed\n", encoding="utf-8")
    a3 = ensure_bronze_table("kim", [src_txt], _build, cache_dir=tmp_path / "bronze")
    assert not a3.cache_hit and calls == 2


def test_deduplicated_multi_release_proteins_and_ahocorasick_rs_mapping(tmp_path):
    # Write a UniProt-style FASTA with 1 identical sequence to Ensembl 112 + 1 legacy isoform.
    fa_path = tmp_path / "uniprot.fasta"
    fa_path.write_text(
        ">sp|P04637|P53_HUMAN Cellular tumor antigen p53 GN=TP53\n"
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM\n"
        ">sp|P04637-2|P53_HUMAN Isoform 2 GN=TP53\n"
        "MAAAAACCCCCCEEPQSDPSVEPPLSQETFXYZ\n",
        encoding="utf-8",
    )

    proteins = build_deduplicated_proteins(
        [
            ProteomeSourceSpec(
                release_tag="ensembl:112",
                species="Homo sapiens",
                kind="records",
                is_default_background=True,
                priority=0,
                records=(
                    ProteinRecord(
                        accession="ENSP00000269305",
                        sequence="MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM",
                        gene_id="ENSG00000141510",
                        gene_name="TP53",
                        gene_biotype="protein_coding",
                        transcript_id="ENST00000269305",
                        is_canonical_transcript=True,
                    ),
                ),
            ),
            ProteomeSourceSpec(
                release_tag="ensembl:75",
                species="Homo sapiens",
                kind="records",
                is_default_background=False,
                priority=2,
                records=(
                    ProteinRecord(
                        accession="ENSP00000269305_OLD",
                        sequence="MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM",
                        gene_id="ENSG00000141510",
                        gene_name="TP53",
                        transcript_id="ENST00000445888",
                    ),
                ),
            ),
            ProteomeSourceSpec(
                release_tag="uniprot:swissprot",
                species="Homo sapiens",
                kind="fasta",
                path=fa_path,
                is_default_background=False,
                priority=1,
            ),
        ]
    )

    # Identical sequence across Ensembl 112 + Ensembl 75 + UniProt collapsed to ONE protein_id!
    assert proteins.num_rows == 2
    by_acc = {row["canonical_accession"]: row for row in proteins.to_pylist()}
    assert set(by_acc) == {"ENSP00000269305", "P04637-2"}
    assert by_acc["ENSP00000269305"]["source_releases"] == [
        "ensembl:112",
        "ensembl:75",
        "uniprot:swissprot",
    ]
    assert by_acc["ENSP00000269305"]["transcript_id"] == "ENST00000269305"
    assert by_acc["ENSP00000269305"]["transcript_ids"] == [
        "ENST00000269305",
        "ENST00000445888",
    ]
    assert by_acc["ENSP00000269305"]["is_default_background"] is True
    assert by_acc["P04637-2"]["source_releases"] == ["uniprot:swissprot"]
    assert by_acc["P04637-2"]["transcript_ids"] == []
    assert by_acc["P04637-2"]["is_default_background"] is False

    # Default staged mapping (supplementary_fallback_only=True): Stage 1 maps canonical
    # background peptides without scanning supplementary isoforms; Stage 2 rescues unmapped
    # isoform-only peptides (QETFXYZ).
    mappings_staged = map_peptides_fast(
        {
            "Homo sapiens": [
                "MEEPQSDPS",  # N-terminal in canonical
                "EPPLSQETF",  # present in BOTH canonical (default bg) and isoform 2
                "QETFXYZ",  # C-terminal in isoform 2 ONLY (rescued in Stage 2)
                "SDPSVE",  # 6-mer (verify min_length=6 works!)
            ]
        },
        proteins,
        flank=4,
        min_length=6,
    )
    rows_staged = mappings_staged.to_pylist()
    shared_staged = [r for r in rows_staged if r["peptide"] == "EPPLSQETF"]
    assert len(shared_staged) == 1
    assert shared_staged[0]["protein_id"] == by_acc["ENSP00000269305"]["protein_id"]
    assert shared_staged[0]["is_primary"] is True
    assert shared_staged[0]["n_flank"] == "DPSV"
    assert shared_staged[0]["c_flank"] == "SDLW"

    nterm = next(r for r in rows_staged if r["peptide"] == "MEEPQSDPS")
    assert nterm["n_terminus"] is True and nterm["c_terminus"] is False and nterm["n_flank"] == ""

    cterm = next(r for r in rows_staged if r["peptide"] == "QETFXYZ")
    assert cterm["c_terminus"] is True and cterm["c_flank"] == ""
    assert cterm["protein_id"] == by_acc["P04637-2"]["protein_id"]
    assert cterm["is_primary"] is True

    # Opt-out supplementary_fallback_only=False still returns both canonical & supplementary hits.
    mappings_all = map_peptides_fast(
        {"Homo sapiens": ["EPPLSQETF", "SDPSVE"]},
        proteins,
        flank=4,
        min_length=6,
        supplementary_fallback_only=False,
    )
    rows_all = mappings_all.to_pylist()
    shared_all = [r for r in rows_all if r["peptide"] == "EPPLSQETF"]
    assert len(shared_all) == 2
    primary_shared = [r for r in shared_all if r["is_primary"]]
    assert len(primary_shared) == 1
    assert primary_shared[0]["protein_id"] == by_acc["ENSP00000269305"]["protein_id"]
    assert len([r for r in rows_all if r["peptide"] == "SDPSVE"]) == 2


def test_iter_ensembl_records_include_all_translated_captures_nmd_and_ig(monkeypatch):
    """include_all_translated=True keeps NMD / IG_V translated proteins while default skips them."""
    import sys
    from types import SimpleNamespace

    from hitlist.v2.proteome_mapper import ProteomeSourceSpec, _iter_spec_records

    fake_transcripts = [
        SimpleNamespace(
            is_protein_coding=True,
            protein_id="ENSP0001",
            transcript_id="ENST0001",
            protein_sequence="MEEPQSDPSV*",
            gene=SimpleNamespace(gene_id="ENSG0001", gene_name="TP53", biotype="protein_coding"),
        ),
        SimpleNamespace(
            is_protein_coding=False,
            protein_id="ENSP0002",
            transcript_id="ENST0002",
            protein_sequence="MNMDSPECIFICSEQ",
            gene=SimpleNamespace(
                gene_id="ENSG0002", gene_name="NMD1", biotype="nonsense_mediated_decay"
            ),
        ),
        SimpleNamespace(
            is_protein_coding=False,
            protein_id=None,
            transcript_id="ENST0003",
            protein_sequence=None,
            gene=SimpleNamespace(gene_id="ENSG0003", gene_name="LINC1", biotype="lncRNA"),
        ),
    ]

    class _FakeRelease:
        def __init__(self, release: int, species: str) -> None:
            self.release = release
            self.species = species

        def required_local_files_exist(self) -> bool:
            return True

        def transcripts(self):
            return fake_transcripts

    monkeypatch.setitem(sys.modules, "pyensembl", SimpleNamespace(EnsemblRelease=_FakeRelease))

    coding_only = list(
        _iter_spec_records(
            ProteomeSourceSpec(
                release_tag="ensembl:112",
                species="Homo sapiens",
                kind="ensembl",
                ensembl_release=112,
                ensembl_species="human",
                include_all_translated=False,
            )
        )
    )
    assert [r.accession for r in coding_only] == ["ENSP0001"]

    all_translated = list(
        _iter_spec_records(
            ProteomeSourceSpec(
                release_tag="ensembl:112_all_translated",
                species="Homo sapiens",
                kind="ensembl",
                ensembl_release=112,
                ensembl_species="human",
                is_default_background=False,
                include_all_translated=True,
            )
        )
    )
    assert [r.accession for r in all_translated] == ["ENSP0001", "ENSP0002"]


def test_rescue_unmapped_peptides_from_supplementary_keeps_only_matching_proteins():
    """Supplementary rescue retains ONLY matching proteins and offsets protein_id cleanly."""
    from hitlist.v2.proteome_mapper import rescue_unmapped_peptides_from_supplementary

    core = build_deduplicated_proteins(
        [
            ProteomeSourceSpec(
                release_tag="ensembl_112",
                species="Homo sapiens",
                kind="records",
                is_default_background=True,
                priority=0,
                records=(
                    ProteinRecord(
                        accession="ENSP0001",
                        sequence="MEEPQSDPSVEPPLSQETF",
                        is_canonical_transcript=True,
                    ),
                ),
            )
        ]
    )
    supp_specs = [
        ProteomeSourceSpec(
            release_tag="uniprot_2026",
            species="Homo sapiens",
            kind="records",
            is_default_background=False,
            priority=11,
            records=(
                ProteinRecord(accession="TR_UNMATCHED_1", sequence="MMMMMMMMMKKKKKKKKK"),
                ProteinRecord(accession="TR_RESCUE_1", sequence="GGGGQRSLYNTVATLPPPP"),
                ProteinRecord(accession="TR_UNMATCHED_2", sequence="WWWWWWWWWDDDDDDDDD"),
            ),
        )
    ]
    existing = set(
        zip(
            core.column("species").to_pylist(),
            core.column("sequence_sha256").to_pylist(),
            strict=True,
        )
    )
    supp_prots, supp_maps = rescue_unmapped_peptides_from_supplementary(
        {"Homo sapiens": ["SLYNTVATL"]},
        supp_specs,
        existing_species_sha256=existing,
        id_offset=core.num_rows,
        flank=4,
    )
    assert supp_prots.num_rows == 1
    assert supp_prots.column("protein_id").to_pylist() == [1]
    assert supp_prots.column("canonical_accession").to_pylist() == ["TR_RESCUE_1"]
    assert supp_prots.column("is_default_background").to_pylist() == [False]
    # Exact schema (including non-null protein_id) must concatenate cleanly onto core proteins!
    combined = pa.concat_tables([core, supp_prots])
    assert combined.num_rows == 2
    assert combined.column("protein_id").to_pylist() == [0, 1]
    assert supp_maps.num_rows == 1
    row = supp_maps.to_pylist()[0]
    assert (
        row["peptide"],
        row["protein_id"],
        row["n_flank"],
        row["c_flank"],
        row["is_primary"],
    ) == (
        "SLYNTVATL",
        1,
        "GGQR",
        "PPPP",
        True,
    )


def test_overlap_exclusions_on_schema_8_and_missing_column_1808(tmp_path):
    """#1808: overlap exclusions detect stored schema-8 column and never silently no-op."""
    import json
    import shutil

    import pyarrow.parquet as pq

    from hitlist.v2 import open_release, write_release
    from hitlist.v2.schema import file_sha256

    v9_dir = tmp_path / "release_v9"
    write_release(v9_dir, _sample_v2_tables(), verify=True)

    # Synthesize a real schema-8 release on disk with `external_overlap_flags`.
    v8_dir = tmp_path / "release_v8"
    shutil.copytree(v9_dir, v8_dir)
    manifest_v8 = json.loads((v8_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_v8["schema_version"] = 8
    for fname in (
        "mhc_ms_peptides.parquet",
        "bulk_ms_peptides.parquet",
        "pmhc_assays.parquet",
        "processing_assays.parquet",
        "receptor_assays.parquet",
    ):
        p = v8_dir / fname
        tbl = pq.read_table(p)
        new_names = [
            "external_overlap_flags" if col == "training_set_overlap" else col
            for col in tbl.column_names
        ]
        pq.write_table(tbl.rename_columns(new_names), p)
        manifest_v8["files"][fname]["size_bytes"] = p.stat().st_size
        manifest_v8["files"][fname]["sha256"] = file_sha256(p)
    (v8_dir / "manifest.json").write_text(json.dumps(manifest_v8, indent=2), encoding="utf-8")

    rel_v8 = open_release(v8_dir)
    assert rel_v8.manifest["schema_version"] == 8
    for cols_factory in (
        lambda: None,
        lambda: ["obs_id"],
        lambda: iter(["obs_id"]),
        lambda: ["obs_id", "external_overlap_flags"],
    ):
        for kw in (
            {"exclude_overlap_flags": ["netmhcpan_4_1"]},
            {"exclude_training_set_overlap": ["netmhcpan_4_1"]},
            {"exclude_overlap_flags": iter(["netmhcpan_4_1"])},
            {"exclude_training_set_overlap": iter(["netmhcpan_4_1"])},
        ):
            out = rel_v8.mhc_ms_peptides(columns=cols_factory(), **kw)
            assert out.column("obs_id").to_pylist() == [100, 101]

    # Joint all_ms_peptides consumes one-shot iterators once across both tables.
    joint_v8 = rel_v8.all_ms_peptides(
        columns=iter(["obs_id"]),
        exclude_overlap_flags=iter(["netmhcpan_4_1"]),
    )
    assert joint_v8.column("obs_id").to_pylist() == [100, 101, 200]

    # Empty exclusion iterables remain no-ops cleanly.
    assert rel_v8.mhc_ms_peptides(columns=["obs_id"], exclude_overlap_flags=iter([])).column(
        "obs_id"
    ).to_pylist() == [100, 101, 102]

    # Schema 9 also supports both projections, both spellings, and one-shot iterators.
    rel_v9 = open_release(v9_dir)
    for cols in (None, ["obs_id"], iter(["obs_id"])):
        out = rel_v9.mhc_ms_peptides(
            columns=cols, exclude_training_set_overlap=iter(["netmhcpan_4_1"])
        )
        assert out.column("obs_id").to_pylist() == [100, 101]

    # Bare string must not iterate characters silently.
    with pytest.raises(TypeError, match="exclude_overlap_flags"):
        rel_v9.mhc_ms_peptides(exclude_overlap_flags="netmhcpan_4_1")

    # Table without any overlap column raises loudly instead of silently skipping.
    with pytest.raises(ValueError, match="external_overlap_flags"):
        rel_v9.read_table("paired_comparisons.parquet", exclude_overlap_flags=["netmhcpan_4_1"])

    v7_dir = tmp_path / "release_v7"
    shutil.copytree(v9_dir, v7_dir)
    manifest_v7 = json.loads((v7_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_v7["schema_version"] = 7
    p_mhc = v7_dir / "mhc_ms_peptides.parquet"
    tbl_no_ov = pq.read_table(p_mhc).drop(["training_set_overlap"])
    pq.write_table(tbl_no_ov, p_mhc)
    manifest_v7["files"]["mhc_ms_peptides.parquet"]["size_bytes"] = p_mhc.stat().st_size
    manifest_v7["files"]["mhc_ms_peptides.parquet"]["sha256"] = file_sha256(p_mhc)
    (v7_dir / "manifest.json").write_text(json.dumps(manifest_v7, indent=2), encoding="utf-8")

    rel_v7 = open_release(v7_dir)
    for cols in (None, ["obs_id"]):
        with pytest.raises(ValueError, match="training_set_overlap"):
            rel_v7.mhc_ms_peptides(columns=cols, exclude_overlap_flags=["netmhcpan_4_1"])
        with pytest.raises(ValueError, match="training_set_overlap"):
            rel_v7.mhc_ms_peptides(columns=cols, exclude_training_set_overlap=["netmhcpan_4_1"])


def test_legacy_schema_9_qualifier_provenance_and_disposition_unavailable_1814_1816(
    tmp_path,
):
    """#1814 & #1816: legacy schema <= 9 releases synthesize unknown provenance & unavailable disposition."""
    import json
    import shutil

    import pyarrow.parquet as pq

    from hitlist.v2 import open_release, write_release
    from hitlist.v2.schema import file_sha256

    v10_dir = tmp_path / "release_v10"
    write_release(v10_dir, _sample_v2_tables(), verify=True)

    # Synthesize a real schema-9 release on disk without qualifier_provenance or disposition metadata.
    v9_dir = tmp_path / "release_v9"
    shutil.copytree(v10_dir, v9_dir)
    manifest_v9 = json.loads((v9_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_v9["schema_version"] = 9
    manifest_v9.pop("binding_source_disposition", None)
    p_pmhc = v9_dir / "pmhc_assays.parquet"
    drop_v9_cols = [
        "qualifier_provenance",
        "measurement_relation",
        "value_lower",
        "value_upper",
        "lower_inclusive",
        "upper_inclusive",
        "raw_value",
        "raw_qualifier",
        "provider_qualifier",
        "operator_review_status",
        "operator_review_revision",
        "operator_evidence",
        "source_category",
        "source_reference_id",
        "protocol_id",
    ]
    tbl_v9 = pq.read_table(p_pmhc).drop(drop_v9_cols)
    pq.write_table(tbl_v9, p_pmhc)
    manifest_v9["files"]["pmhc_assays.parquet"]["size_bytes"] = p_pmhc.stat().st_size
    manifest_v9["files"]["pmhc_assays.parquet"]["sha256"] = file_sha256(p_pmhc)
    (v9_dir / "manifest.json").write_text(json.dumps(manifest_v9, indent=2), encoding="utf-8")

    rel_v9 = open_release(v9_dir)
    pmhc_all = rel_v9.pmhc_assays()
    assert "qualifier_provenance" in pmhc_all.column_names
    assert pmhc_all.column("qualifier_provenance").to_pylist() == ["unknown"]
    assert pmhc_all.column("measurement_relation").to_pylist() == ["unreported"]
    assert pmhc_all.column("operator_review_status").to_pylist() == ["unreviewed"]
    assert pmhc_all.column("value_lower").to_pylist() == [None]
    assert pmhc_all.column("source_reference_id").to_pylist() == [""]
    pmhc_proj = rel_v9.pmhc_assays(
        columns=["obs_id", "qualifier_provenance", "measurement_relation", "source_reference_id"]
    )
    assert pmhc_proj.column_names == [
        "obs_id",
        "qualifier_provenance",
        "measurement_relation",
        "source_reference_id",
    ]
    assert pmhc_proj.column("qualifier_provenance").to_pylist() == ["unknown"]
    assert pmhc_proj.column("measurement_relation").to_pylist() == ["unreported"]

    disp = rel_v9.binding_source_disposition()
    assert disp["status"] == "unavailable"
    assert disp["reason"] == "missing_from_manifest"
    disp_n43 = rel_v9.binding_source_disposition("netmhciipan43_ba")
    assert disp_n43["status"] == "unavailable"


def test_internal_class2_affinity_overlap_audit_and_filter_1817(tmp_path):
    """#1817: deterministic internal Class II train/val overlap separate from external exclusions."""
    import pandas as pd

    from hitlist.v2 import open_release, write_release

    tables = _sample_v2_tables()
    sample_base = tables["samples.parquet"].to_pylist()[3]
    # Build 3 distinct Class II heterodimers (including two sharing beta chain with different alpha).
    mhc = pa.Table.from_pylist(
        [
            {
                "mhc_id": 0,
                "canonical_allele": "HLA-DQA1*01:02/DQB1*06:02",
                "mhc_class": "II",
                "gene": "HLA-DQ",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "EDIVADHVASCGVNLYQFYGPSGQYTHEFDGDEQFYVDLERKETAWRWPEFSKFGGFDPQGALRNMAVAKHNLNIMIKRYNSTAATN",
                "groove2": "RDSPEDFVFQFKGMCYFTNGTERVRLVTRYIYNREEYARFDSDVGVYRAVTPQGRPDAEYWNSQKEVLEGTRAELDTVCRHNYEVAFRGILQRRV",
                "stalk1": "",
                "stalk2": "",
                "binding_groove": "G1|G2",
                "groove_surface": "S1",
                "aliases": "DQ0602_A0102",
            },
            {
                "mhc_id": 1,
                "canonical_allele": "HLA-DQA1*05:01/DQB1*06:02",
                "mhc_class": "II",
                "gene": "HLA-DQ",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "EDIVADHVASYGVNLYQSYGPSGQYTHEFDGDEQFYVDLGRKETVWCLPVLRQFRFDPQFALTNIAVLKHNLNSLIKRSNSTAATN",
                "groove2": "RDSPEDFVFQFKGMCYFTNGTERVRLVTRYIYNREEYARFDSDVGVYRAVTPQGRPDAEYWNSQKEVLEGTRAELDTVCRHNYEVAFRGILQRRV",
                "stalk1": "",
                "stalk2": "",
                "binding_groove": "G1B|G2",
                "groove_surface": "S2",
                "aliases": "DQ0602_A0501",
            },
            {
                "mhc_id": 2,
                "canonical_allele": "HLA-DRA*01:01/DRB1*01:01",
                "mhc_class": "II",
                "gene": "HLA-DR",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
                "groove2": "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
                "stalk1": "",
                "stalk2": "",
                "binding_groove": "DR1",
                "groove_surface": "S3",
                "aliases": "DRB1*01:01",
            },
        ],
        schema=MHC_SCHEMA,
    )

    def _srow(sid: int, study: str, split: str, mids: list[int]) -> dict:
        row = dict(sample_base)
        row.update(
            {
                "sample_id": sid,
                "sample_key": f"s_{sid}_{study}",
                "study_id": study,
                "dataset_id": "iedb",
                "mhc_ids": mids,
                "mhc_class": "II",
                "split": split,
                "unseen_study_val": split == "validation",
                "processing_pathway": "cell_free_pmhc_loading",
                "assay_preparation": "purified",
                "delivery_mode": "recombinant_pmhc",
            }
        )
        return row

    samples = pa.Table.from_pylist(
        [
            _srow(0, "study_train_1", "train", [0]),
            _srow(1, "study_val_1", "validation", [0]),
            _srow(2, "study_val_untyped", "validation", []),
            _srow(3, "study_test_sealed", "test", [2]),
        ],
        schema=SAMPLES_SCHEMA,
    )

    def _prow(
        oid: int,
        sid: int,
        pep: str,
        pf: str,
        mids: list[int],
        *,
        ep: str = "ic50",
        qual: str = "=",
        ov: list[str] | None = None,
    ) -> dict:
        return {
            "obs_id": oid,
            "sample_id": sid,
            "peptide": pep,
            "peptide_proforma": pf,
            "wt_peptide": "",
            "mhc_ids": mids,
            "source_record_id": f"rec:{oid}",
            "training_set_overlap": ov or [],
            "endpoint": ep,
            "value": 100.0,
            "qualifier": qual,
            "unit": "nM",
            "is_below_lod": qual in {">", ">=", "<", "<="},
            "lod_value": 100.0 if qual in {">", ">=", "<", "<="} else None,
            "unit_review_status": "verified",
            "qualifier_provenance": "reported_exact" if qual == "=" else "reported_inequality",
            "measurement_relation": (
                "exact"
                if qual == "="
                else ("upper_bound" if qual in {"<", "<="} else "lower_bound")
            ),
            "value_lower": 100.0 if qual in {">", ">="} else None,
            "value_upper": 100.0 if qual in {"<", "<="} else None,
            "lower_inclusive": (qual == ">=") if qual in {">", ">="} else None,
            "upper_inclusive": (qual == "<=") if qual in {"<", "<="} else None,
            "raw_value": 100.0,
            "raw_qualifier": qual,
            "provider_qualifier": "",
            "operator_review_status": "unreviewed",
            "operator_review_revision": "",
            "operator_evidence": "",
            "source_category": "",
            "source_reference_id": f"http://www.iedb.org/reference/{1000 + sid}",
            "protocol_id": "",
        }

    pmhc = pa.Table.from_pylist(
        [
            # Train rows:
            # 1) Exact match row (also carries external flag -> external filter MUST NOT shrink train index!)
            _prow(
                1,
                0,
                "AAKFTVFEAAFNKAI",
                "AAKFTVFEAAFNKAI",
                [0],
                ep="affinity_mixed",
                ov=["netmhciipan_4_3"],
            ),
            # 2) Train row inherited via sample_id=0 (fact mhc_ids=[])
            _prow(2, 0, "PKYVKQNTLKLATAA", "PKYVKQNTLKLATAA", [], ep="ic50"),
            # Sealed TEST row (must NEVER enter train index or leak into validation masks!)
            _prow(99, 3, "TESTONLYSECRETPP", "TESTONLYSECRETPP", [2], ep="ic50"),
            # Validation rows (ordered intentionally to verify order preservation):
            # 101: internal-only match via explicit fact override [0] (same peptide + both chains)
            _prow(101, 1, "AAKFTVFEAAFNKAI", "AAKFTVFEAAFNKAI", [0], ep="ic50", qual=">"),
            # 102: substituted alpha chain [1] (same peptide + same beta DQB1*06:02, different alpha!)
            _prow(102, 1, "AAKFTVFEAAFNKAI", "AAKFTVFEAAFNKAI", [1], ep="ic50"),
            # 103: modified chemical form on same restriction [0]
            _prow(103, 1, "AAKFTVFEAAFNKAI", "AAKFT[Phospho]VFEAAFNKAI", [0], ep="ic50"),
            # 104: inherited restriction from sample 1 ([0]) matching train row 2 (double match: internal + external!)
            _prow(
                104,
                1,
                "PKYVKQNTLKLATAA",
                "PKYVKQNTLKLATAA",
                [],
                ep="kd_ic50",
                ov=["netmhciipan_4_3"],
            ),
            # 105: external-only match (clean internally, flagged externally)
            _prow(
                105,
                1,
                "CLEANINTEXTONLY",
                "CLEANINTEXTONLY",
                [2],
                ep="ic50",
                ov=["netmhciipan_4_3"],
            ),
            # 106: clean observation (also matches TESTONLYSECRETPP to prove test split is NEVER read!)
            _prow(106, 1, "TESTONLYSECRETPP", "TESTONLYSECRETPP", [2], ep="ic50", qual=">="),
            # 107: repeated clean measurement (censored, same peptide as 106 -> preserved intact!)
            _prow(107, 1, "TESTONLYSECRETPP", "TESTONLYSECRETPP", [2], ep="kd", qual="="),
            # 108: ambiguous multi-allele restriction [0, 1] -> excluded from joint disjointness!
            _prow(108, 1, "AMBIGUOUSPEPTID", "AMBIGUOUSPEPTID", [0, 1], ep="ic50"),
            # 109: unresolved restriction (sample 2 has [] and fact has []) -> excluded!
            _prow(109, 2, "UNRESOLVEDPEPTI", "UNRESOLVEDPEPTI", [], ep="ic50"),
            # 110: I/L-equivalent & unknown modification status
            _prow(110, 1, "AAKFTVFEAAFNKAL", "", [0], ep="ic50"),
        ],
        schema=PMHC_ASSAYS_SCHEMA,
    )

    tables["mhc.parquet"] = mhc
    tables["samples.parquet"] = samples
    tables["mhc_ms_peptides.parquet"] = empty_table("mhc_ms_peptides.parquet")
    tables["bulk_ms_peptides.parquet"] = empty_table("bulk_ms_peptides.parquet")
    tables["pmhc_assays.parquet"] = pmhc
    tables["processing_assays.parquet"] = empty_table("processing_assays.parquet")
    tables["receptor_assays.parquet"] = empty_table("receptor_assays.parquet")
    tables["paired_comparisons.parquet"] = empty_table("paired_comparisons.parquet")
    tables["structural_registers.parquet"] = empty_table("structural_registers.parquet")
    tables["expression.parquet"] = empty_table("expression.parquet")
    tables["peptide_mappings.parquet"] = empty_table("peptide_mappings.parquet")

    rel_dir = tmp_path / "rel_1817"
    write_release(
        rel_dir,
        tables,
        metadata={
            "training_set_overlap_sources": {
                "netmhciipan_4_3": {"status": "loaded", "n_unique_peptides": 100}
            }
        },
        verify=True,
    )
    rel = open_release(rel_dir)

    audit = rel.audit_internal_affinity_overlap(
        mhc_class="II",
        external_predictors=["netmhciipan_4_3"],
        overlap_level="peptide_restriction",
        include_il_equivalent=True,
        include_shared_substring_length=9,
    )
    assert audit["normalization_version"] == "internal_affinity_overlap_v1"
    assert audit["reference_population"]["split"] == "train"
    assert audit["reference_population"]["protected_splits_queried"] == []
    assert audit["reference_population"]["external_filter_applied"] is False
    assert audit["reference_population"]["n_rows"] == 2
    assert audit["target_population"]["n_rows"] == 10
    assert audit["target_population"]["n_resolved_restriction_rows"] == 8
    assert audit["target_population"]["n_ambiguous_restriction_rows"] == 1
    assert audit["target_population"]["n_unresolved_restriction_rows"] == 1
    assert audit["target_population"]["n_unknown_modification_rows"] == 1
    assert audit["external_comparison"]["status"] == "available"

    masks = audit["masks"].to_pandas().set_index("obs_id")
    # Row order preserved exactly
    assert list(masks.index) == [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]

    # 101: internal-only match (same peptide + both chains, even though train row had external flag!)
    assert bool(masks.loc[101, "in_train_peptide"]) is True
    assert bool(masks.loc[101, "in_train_peptide_restriction"]) is True
    assert bool(masks.loc[101, "in_train_proforma_restriction"]) is True
    assert bool(masks.loc[101, "in_external_overlap"]) is False
    assert bool(masks.loc[101, "is_internal_disjoint"]) is False

    # 102: substituted alpha chain -> peptide matches, restriction does NOT!
    assert bool(masks.loc[102, "in_train_peptide"]) is True
    assert bool(masks.loc[102, "in_train_peptide_restriction"]) is False
    assert bool(masks.loc[102, "in_train_proforma_restriction"]) is False
    assert bool(masks.loc[102, "is_jointly_disjoint"]) is True

    # 103: modified form on same restriction -> peptide+restriction True, proforma+restriction False!
    assert bool(masks.loc[103, "in_train_peptide"]) is True
    assert bool(masks.loc[103, "in_train_peptide_restriction"]) is True
    assert bool(masks.loc[103, "in_train_proforma_restriction"]) is False

    # 104: inherited restriction double match (internal + external)
    assert bool(masks.loc[104, "in_train_peptide_restriction"]) is True
    assert bool(masks.loc[104, "in_external_overlap"]) is True
    assert bool(masks.loc[104, "is_jointly_disjoint"]) is False

    # 105: external-only match
    assert bool(masks.loc[105, "in_train_peptide"]) is False
    assert bool(masks.loc[105, "in_train_peptide_restriction"]) is False
    assert bool(masks.loc[105, "in_external_overlap"]) is True
    assert bool(masks.loc[105, "is_internal_disjoint"]) is True
    assert bool(masks.loc[105, "is_jointly_disjoint"]) is False

    # 106 & 107: clean observations (sealed test row 99 NEVER leaked into train index!)
    for oid in (106, 107):
        assert bool(masks.loc[oid, "in_train_peptide"]) is False
        assert bool(masks.loc[oid, "in_train_peptide_restriction"]) is False
        assert bool(masks.loc[oid, "is_jointly_disjoint"]) is True

    # 108 & 109: ambiguous and unresolved restrictions strictly excluded from disjointness!
    assert masks.loc[108, "restriction_status"] == "ambiguous"
    assert pd.isna(masks.loc[108, "in_train_peptide_restriction"])
    assert bool(masks.loc[108, "is_internal_disjoint"]) is False
    assert bool(masks.loc[108, "is_jointly_disjoint"]) is False
    assert masks.loc[109, "restriction_status"] == "unresolved"
    assert pd.isna(masks.loc[109, "in_train_peptide_restriction"])
    assert bool(masks.loc[109, "is_jointly_disjoint"]) is False

    # 110: I/L equivalent + unknown modification status
    assert masks.loc[110, "modification_status"] == "unknown"
    assert pd.isna(masks.loc[110, "in_train_proforma_restriction"])
    assert bool(masks.loc[110, "in_train_peptide"]) is False
    assert bool(masks.loc[110, "in_train_peptide_il"]) is True
    assert bool(masks.loc[110, "in_train_peptide_il_restriction"]) is True
    assert bool(masks.loc[110, "in_train_shared_substring_9mer"]) is True

    # Filtering BEFORE column projection returns identical obs_ids in exact order (preserving censored + repeats)
    joint_full = rel.filter_validation_pmhc_assays(
        mhc_class="II",
        exclude_internal_overlap="peptide_restriction",
        exclude_training_set_overlap=["netmhciipan_4_3"],
    )
    joint_obs_only = rel.filter_validation_pmhc_assays(
        mhc_class="II",
        exclude_internal_overlap="peptide_restriction",
        exclude_training_set_overlap=["netmhciipan_4_3"],
        columns=["obs_id"],
    )
    assert joint_full.column("obs_id").to_pylist() == [102, 106, 107, 110]
    assert joint_obs_only.column("obs_id").to_pylist() == [102, 106, 107, 110]
    assert joint_full.column("qualifier").to_pylist() == ["=", ">=", "=", "="]
    assert audit["subsets"]["jointly_disjoint"]["n_rows"] == 4
    assert audit["subsets"]["jointly_disjoint"]["by_endpoint_qualifier"] == {
        "ic50": {"=": 2, ">=": 1},
        "kd": {"=": 1},
    }
    # Original validation sample IDs untouched
    assert rel.filter_sample_ids(splits=["validation"]).to_pylist() == [1, 2]

    # Requesting an unavailable external predictor marks comparison unavailable (never certifies clean!)
    audit_unavail = rel.audit_internal_affinity_overlap(
        mhc_class="II",
        external_predictors=["unloaded_predictor_x"],
    )
    assert audit_unavail["external_comparison"]["status"] == "unavailable"
    assert audit_unavail["subsets"]["external_only_excluded"]["status"] == "unavailable"
    assert audit_unavail["subsets"]["jointly_disjoint"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="unavailable predictor"):
        rel.filter_validation_pmhc_assays(
            mhc_class="II",
            exclude_training_set_overlap=["unloaded_predictor_x"],
        )

    # Direct read_table / pmhc_assays exclusion MUST also fail closed on unfetched/unknown/empty sources (#1830)
    rel.manifest["training_set_overlap_sources"]["mhcprime"] = {
        "status": "not_fetched",
        "n_unique_peptides": 0,
    }
    rel.manifest["training_set_overlap_sources"]["empty_loaded_tool"] = {
        "status": "loaded",
        "n_unique_peptides": 0,
    }
    rel.manifest["training_set_overlap_sources"]["weird_status_tool"] = {
        "status": "unknown",
        "n_unique_peptides": 50,
    }
    rel.manifest["training_set_overlap_sources"]["missing_count_tool"] = {
        "status": "loaded",
    }
    rel.manifest["training_set_overlap_sources"]["bundle_fallback_tool"] = {
        "status": "bundle_fallback",
        "n_unique_peptides": 25,
    }
    for bad_tool in (
        "mhcprime",
        "unloaded_predictor_x",
        "empty_loaded_tool",
        "weird_status_tool",
        "missing_count_tool",
    ):
        with pytest.raises(ValueError, match="unavailable/unfetched"):
            rel.pmhc_assays(exclude_training_set_overlap=[bad_tool])
        with pytest.raises(ValueError, match="unavailable/unfetched"):
            rel.mhc_ms_peptides(exclude_training_set_overlap=[bad_tool])
        bad_audit = rel.audit_internal_affinity_overlap(
            mhc_class="II", external_predictors=[bad_tool]
        )
        assert bad_audit["external_comparison"]["status"] == "unavailable"
    # Verified loaded and bundle_fallback sources with n_unique_peptides > 0 succeed cleanly
    ok_tbl = rel.pmhc_assays(exclude_training_set_overlap=["netmhciipan_4_3"])
    assert ok_tbl.num_rows > 0
    ok_fb = rel.pmhc_assays(exclude_training_set_overlap=["bundle_fallback_tool"])
    assert ok_fb.num_rows > 0
