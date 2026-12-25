"""Regression tests for #1272 (MS covariate propagation & ion mobility) and #1183 (run LoD quantiles)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hitlist.curation import (
    ION_MOBILITY_MODE_VALUES,
    classify_ion_mobility_mode,
    load_pmid_overrides,
)
from hitlist.processing_assays import lookup_pmid_ms_acquisition
from hitlist.quantitative_ms import (
    _MOMMEN_2014_SHEET_FRAGMENTATION,
    QUANT_EVIDENCE_TYPE_VALUES,
    QUANT_METRIC_VALUES,
    QUANTITATIVE_MS_COLUMNS,
    QUANTITATIVE_MS_RUN_COLUMNS,
    SCHEMA_VERSION,
    QuantitativeMsRunStatsAccumulator,
    backfill_quantitative_ms_sample_covariates,
    derive_quant_evidence_type,
    derive_quant_metric,
    load_quantitative_ms,
    load_quantitative_ms_registry,
    normalize_quantitative_table,
    summarize_quantitative_ms_runs,
    validate_quantitative_ms_frame,
    write_quantitative_ms_parquet,
)
from hitlist.training_corpus import (
    _harmonize_quantitative_ms_frame,
    export_training_corpus,
    verify_training_corpus,
)


def test_classify_ion_mobility_mode_and_pmid_override_curations():
    assert classify_ion_mobility_mode("timsTOF fleX HT", "DDA-PASEF") == "TIMS"
    assert (
        classify_ion_mobility_mode("Orbitrap Exploris 480", "DDA", faims_cv_voltages="-50;-70")
        == "FAIMS"
    )
    assert classify_ion_mobility_mode("Orbitrap Exploris 480 FAIMS Pro", "DDA") == "FAIMS"
    assert classify_ion_mobility_mode("SYNAPT G2-Si", "DDA") == "TWIMS"
    assert classify_ion_mobility_mode("Agilent 6560 DTIMS", "DDA") == "DTIMS"
    assert classify_ion_mobility_mode("Q Exactive HF-X", "DDA", explicit_mode="none") == "none"
    assert classify_ion_mobility_mode("Q Exactive HF-X", "DDA") == "unknown"
    with pytest.raises(ValueError, match="Invalid ion_mobility_mode"):
        classify_ion_mobility_mode("Q Exactive HF", "DDA", explicit_mode="bogus_im")
    assert set(ION_MOBILITY_MODE_VALUES) == {"none", "TIMS", "FAIMS", "TWIMS", "DTIMS", "unknown"}

    overrides = load_pmid_overrides()
    assert overrides[37301199]["ion_mobility_mode"] == "FAIMS"
    assert overrides[37301199]["faims_cv_voltages"] == "-50;-70"
    assert overrides[42653321]["ion_mobility_mode"] == "TIMS"
    assert overrides[42653321]["fragmentation"] == "CID"
    assert overrides[42653321]["labeling"] == "label-free"
    assert overrides[38480730]["ion_mobility_mode"] == "TIMS"
    assert overrides[33858848]["fragmentation"] == "CID;HCD"
    assert overrides[33858848]["labeling"] == "label-free"
    assert overrides[39827205]["labeling"] == "label-free"
    assert "OX:M" in overrides[39827205]["search_modifications"]


def test_lookup_pmid_ms_acquisition_merges_overrides_and_derives_covariates():
    strazar = lookup_pmid_ms_acquisition(37301199)
    assert strazar["fragmentation"] == "HCD"
    assert strazar["alkylation_state"] == "mixed"
    assert strazar["fdr_tier"] == "strict_le_1pct"
    assert strazar["ion_mobility_mode"] == "FAIMS"
    assert strazar["faims_cv_voltages"] == "-50;-70"

    shapiro = lookup_pmid_ms_acquisition(40113210)
    assert shapiro["fragmentation"] == "HCD"
    assert shapiro["alkylation_state"] == "alkylated"
    assert shapiro["fdr_tier"] == "strict_le_1pct"

    psa = lookup_pmid_ms_acquisition(42653321)
    assert psa["fragmentation"] == "CID"
    assert psa["alkylation_state"] == "open_cysteinylation"
    assert psa["ion_mobility_mode"] == "TIMS"
    assert "MSBooster" in psa["search_engine"]
    assert "Percolator" in psa["search_engine"]

    marcu = lookup_pmid_ms_acquisition(33858848)
    assert marcu["fragmentation"] == "CID;HCD"
    assert marcu["fdr_tier"] == "strict_le_1pct"
    assert marcu["labeling"] == "label-free"


def test_quantitative_ms_yaml_reconciles_per_study_discrepancies_and_wave3_audits():
    reg = load_quantitative_ms_registry()

    # Shapiro 2025: HLA-I elution is DIA (DIA-NN), bulk proteomics pools are DDA (IonQuant).
    shapiro = reg["shapiro_2025_hap1"]
    assert shapiro["acquisition_mode"] == "DIA"
    assert shapiro["fragmentation"] == "HCD"
    assert shapiro["alkylation_state"] == "alkylated"
    assert shapiro["fdr_tier"] == "strict_le_1pct"
    assert "DIA-NN" in shapiro["search_engine"]
    for bulk_pool in ("matched_bulk_proteomics", "whole_cell_digest_protein_inference"):
        pov = shapiro["pool_overrides"][bulk_pool]
        assert pov["acquisition_mode"] == "DDA"
        assert "IonQuant" in pov["search_engine"]

    # Pollock 2021: targeted TOMAHAQ MS3 vs untargeted DDA TMT-MS2 (PEAKS Studio 8.5).
    pollock = reg["pollock_2021_tomahaq"]
    assert pollock["acquisition_mode"] == "TOMAHAQ"
    assert pollock["fragmentation"] == "HCD"
    assert pollock["search_engine"] == "Proteome Discoverer"
    untargeted = pollock["pool_overrides"]["hla_class_i_elution_untargeted_tmt"]
    assert untargeted["acquisition_mode"] == "DDA"
    assert untargeted["search_engine"] == "PEAKS Studio 8.5"
    assert untargeted["fragmentation"] == "HCD"

    # Nanaware 2024, PsA 2026, Meurer 2021, Stopfer 2020, Strazar 2023.
    assert reg["nanaware_2024_lymph_dc"]["search_engine"] == "PEAKS XPRO;PEAKS Online"
    assert reg["nanaware_2024_lymph_dc"]["fragmentation"] == "HCD"
    assert "MSBooster" in reg["psoriatic_arthritis_2026_pasef"]["search_engine"]
    assert "Percolator" in reg["psoriatic_arthritis_2026_pasef"]["search_engine"]
    assert reg["psoriatic_arthritis_2026_pasef"]["ion_mobility_mode"] == "TIMS"
    assert reg["psoriatic_arthritis_2026_pasef"]["alkylation_state"] == "open_cysteinylation"
    assert "Mascot" in reg["meurer_2021_dp_dm"]["search_engine"]
    assert reg["stopfer_2020_hipmhc_tmt"]["instrument"] == "Q Exactive HF-X"
    assert "Mascot" in reg["stopfer_2020_hipmhc_tmt"]["search_engine"]
    assert reg["strazar_2023_monoallelic_hla2"]["ion_mobility_mode"] == "FAIMS"
    assert reg["strazar_2023_monoallelic_hla2"]["faims_cv_voltages"] == "-50;-70"

    # #1272 Section 4 landmark MS-paradigm Wave 3 entries (NCBI-verified PMIDs;
    # phulphagar_2023_timstof_pasef and wahle_2023_imbas_diapasef promoted to ingestible in #1712).
    expected_wave3 = {
        "wilhelm_2021_prosit_proteometools": (34099720, "wave3_landmark_ms_paradigm_audit"),
        "phulphagar_2023_timstof_pasef": (37142057, "ingestible"),
        "klaeger_2021_faims_hla": (34391888, "wave3_landmark_ms_paradigm_audit"),
        "ouspenskaia_2022_nuorf_faims": (34663921, "wave3_landmark_ms_paradigm_audit"),
        "wahle_2023_imbas_diapasef": (38043703, "ingestible"),
    }
    for ds_id, (pmid, exp_status) in expected_wave3.items():
        assert ds_id in reg
        assert reg[ds_id]["pmid"] == pmid
        assert reg[ds_id]["ingestion_status"] == exp_status

    # Mommen 2014 per-sheet fragmentation map covers all 7 acquisition sheets accurately.
    assert _MOMMEN_2014_SHEET_FRAGMENTATION["CID-FT"] == "CID"
    assert _MOMMEN_2014_SHEET_FRAGMENTATION["HCD"] == "HCD"
    assert _MOMMEN_2014_SHEET_FRAGMENTATION["ETD-FT"] == "ETD"
    assert _MOMMEN_2014_SHEET_FRAGMENTATION["Sequential CIDHCD"] == "CID;HCD"
    assert _MOMMEN_2014_SHEET_FRAGMENTATION["EThcD"] == "EThcD"


def test_qms_v5_columns_propagation_deconvolution_enums_and_legacy_load(tmp_path: Path):
    assert SCHEMA_VERSION >= 5
    v5_cols = {
        "fragmentation",
        "alkylation_state",
        "fdr_tier",
        "ion_mobility_mode",
        "faims_cv_voltages",
        "quant_metric",
        "quant_evidence_type",
    }
    assert v5_cols <= set(QUANTITATIVE_MS_COLUMNS)

    # Shapiro elution vs bulk proteomics via normalize_quantitative_table
    elution = normalize_quantitative_table(
        pd.DataFrame(
            [
                {
                    "sample_id": "s1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "SIINFEKL",
                    "val": 12000.0,
                }
            ]
        ),
        dataset_id="shapiro_2025_hap1",
        measured_pool="hla_class_i_elution",
        quantification_method="DIA_LFQ",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="raw",
        value_col="val",
        condition_id_col="condition_id",
    )
    assert elution["acquisition_mode"].iloc[0] == "DIA"
    assert elution["fragmentation"].iloc[0] == "HCD"
    assert elution["alkylation_state"].iloc[0] == "alkylated"
    assert elution["fdr_tier"].iloc[0] == "strict_le_1pct"
    assert elution["quant_metric"].iloc[0] == "dia_precursor_quantity"
    assert elution["quant_evidence_type"].iloc[0] == "dia_library_match"

    bulk = normalize_quantitative_table(
        pd.DataFrame(
            [
                {
                    "sample_id": "b1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "SIINFEKL",
                    "val": 50000.0,
                }
            ]
        ),
        dataset_id="shapiro_2025_hap1",
        measured_pool="matched_bulk_proteomics",
        quantification_method="DDA_MS1_LFQ",
        quantity_kind="lfq_intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="normalized",
        value_col="val",
        condition_id_col="condition_id",
    )
    assert bulk["acquisition_mode"].iloc[0] == "DDA"
    assert "IonQuant" in bulk["search_engine"].iloc[0]
    assert bulk["quant_metric"].iloc[0] == "lfq"

    # Pollock untargeted TMT pool gets DDA + PEAKS Studio 8.5 + tmt_reporter
    pollock_u = normalize_quantitative_table(
        pd.DataFrame([{"sample_id": "p1", "peptide": "ASMTNMELM", "val": 8840.0}]),
        dataset_id="pollock_2021_tomahaq",
        measured_pool="hla_class_i_elution_untargeted_tmt",
        quantification_method="TMT6plex_MS2",
        quantity_kind="tmt_intensity",
        measurement_unit="tmt_reporter_intensity",
        quantity_scale="raw",
        value_col="val",
    )
    assert pollock_u["acquisition_mode"].iloc[0] == "DDA"
    assert pollock_u["search_engine"].iloc[0] == "PEAKS Studio 8.5"
    assert pollock_u["fragmentation"].iloc[0] == "HCD"
    assert pollock_u["quant_metric"].iloc[0] == "tmt_reporter"

    # Legacy pre-v5 Parquet loads cleanly with safe defaults
    v4_pq = tmp_path / "legacy_v4.parquet"
    elution.drop(columns=sorted(v5_cols)).to_parquet(v4_pq, index=False)
    loaded = load_quantitative_ms(v4_pq, verify_sha256=False)
    assert v5_cols <= set(loaded.columns)
    assert loaded["alkylation_state"].iloc[0] == "unknown"
    assert loaded["fdr_tier"].iloc[0] == "unknown"
    assert loaded["ion_mobility_mode"].iloc[0] == "unknown"
    assert loaded["quant_metric"].iloc[0] == "unknown"
    assert loaded["quant_evidence_type"].iloc[0] == "unknown"

    # Validator rejects invalid v5 enum values
    bad = elution.copy()
    bad["quant_metric"] = "not_a_metric"
    with pytest.raises(ValueError, match="Invalid quant_metric"):
        validate_quantitative_ms_frame(bad)


def test_derive_quant_metric_and_evidence_type_exhaustive():
    assert (
        derive_quant_metric(quantity_kind="psm_count", measurement_unit="psm_count") == "psm_count"
    )
    assert (
        derive_quant_metric(quantity_kind="copies_per_cell", measurement_unit="copies_per_cell")
        == "copies_per_cell"
    )
    assert (
        derive_quant_metric(quantity_kind="abundance", measurement_unit="fmol") == "absolute_fmol"
    )
    assert (
        derive_quant_metric(
            quantity_kind="tmt_intensity", measurement_unit="tmt_reporter_intensity"
        )
        == "tmt_reporter"
    )
    assert (
        derive_quant_metric(
            quantity_kind="area", measurement_unit="peak_area", acquisition_mode="DDA"
        )
        == "ms1_area"
    )
    assert (
        derive_quant_metric(
            quantity_kind="lfq_intensity", quantification_method="DDA_PASEF_FragPipe_IonQuant"
        )
        == "maxlfq"
    )
    assert (
        derive_quant_metric(
            quantity_kind="intensity", acquisition_mode="DIA", quantification_method="DIA_LFQ"
        )
        == "dia_precursor_quantity"
    )
    assert (
        derive_quant_metric(
            quantity_kind="area", acquisition_mode="PRM", quantification_method="SureQuant"
        )
        == "targeted_transition_area"
    )

    assert derive_quant_evidence_type(value_status="missing", ms_id_evidence="msms") == "unobserved"
    assert (
        derive_quant_evidence_type(value_status="below_lod", ms_id_evidence="msms") == "unobserved"
    )
    assert (
        derive_quant_evidence_type(value_status="observed", is_imputed=True, ms_id_evidence="msms")
        == "imputed"
    )
    assert (
        derive_quant_evidence_type(
            value_status="observed", is_match_between_runs=True, ms_id_evidence="msms"
        )
        == "mbr_transfer"
    )
    assert (
        derive_quant_evidence_type(value_status="observed", acquisition_mode="DIA")
        == "dia_library_match"
    )
    assert (
        derive_quant_evidence_type(value_status="observed", acquisition_mode="TOMAHAQ")
        == "targeted_transition"
    )
    assert (
        derive_quant_evidence_type(
            value_status="observed", ms_id_evidence="msms", acquisition_mode="DDA"
        )
        == "msms_direct"
    )
    assert "msms_direct" in QUANT_EVIDENCE_TYPE_VALUES
    assert "dia_precursor_quantity" in QUANT_METRIC_VALUES


def test_backfill_quantitative_ms_sample_covariates_exact_and_unambiguous_pmid():
    qms = pd.DataFrame(
        [
            {
                "dataset_id": "ds_a",
                "pmid": 11111111,
                "ms_sample_id": "s_exact",
                "fragmentation": "",
                "alkylation_state": "unknown",
                "fdr_tier": "unknown",
                "ion_mobility_mode": "unknown",
                "faims_cv_voltages": "",
            },
            {
                "dataset_id": "ds_b",
                "pmid": 22222222,
                "ms_sample_id": "",
                "fragmentation": "",
                "alkylation_state": "unknown",
                "fdr_tier": "unknown",
                "ion_mobility_mode": "unknown",
                "faims_cv_voltages": "",
            },
            {
                "dataset_id": "ds_c",
                "pmid": 33333333,
                "ms_sample_id": "",
                "fragmentation": "",
                "alkylation_state": "unknown",
                "fdr_tier": "unknown",
                "ion_mobility_mode": "unknown",
                "faims_cv_voltages": "",
            },
        ]
    )
    samples = pd.DataFrame(
        [
            {
                "sample_id": "s_exact",
                "pmid": 11111111,
                "fragmentation": "HCD",
                "alkylation_state": "mixed",
                "fdr_tier": "strict_le_1pct",
                "ion_mobility_mode": "FAIMS",
                "faims_cv_voltages": "-50;-70",
            },
            {
                "sample_id": "s_p2_a",
                "pmid": 22222222,
                "fragmentation": "EThcD",
                "alkylation_state": "alkylated",
                "fdr_tier": "strict_le_1pct",
                "ion_mobility_mode": "TIMS",
                "faims_cv_voltages": "",
            },
            # Conflicting fragmentation/alkylation on PMID 33333333 -> must stay blank/unknown!
            {
                "sample_id": "s_p3_a",
                "pmid": 33333333,
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "fdr_tier": "strict_le_1pct",
                "ion_mobility_mode": "none",
                "faims_cv_voltages": "",
            },
            {
                "sample_id": "s_p3_b",
                "pmid": 33333333,
                "fragmentation": "CID",
                "alkylation_state": "open_cysteinylation",
                "fdr_tier": "moderate_le_5pct",
                "ion_mobility_mode": "TIMS",
                "faims_cv_voltages": "",
            },
        ]
    )
    out = backfill_quantitative_ms_sample_covariates(qms.copy(), samples)
    # Row 0: exact ms_sample_id match
    assert out.loc[0, "fragmentation"] == "HCD"
    assert out.loc[0, "alkylation_state"] == "mixed"
    assert out.loc[0, "fdr_tier"] == "strict_le_1pct"
    assert out.loc[0, "ion_mobility_mode"] == "FAIMS"
    assert out.loc[0, "faims_cv_voltages"] == "-50;-70"
    # Row 1: unambiguous PMID fallback
    assert out.loc[1, "fragmentation"] == "EThcD"
    assert out.loc[1, "alkylation_state"] == "alkylated"
    assert out.loc[1, "ion_mobility_mode"] == "TIMS"
    # Row 2: conflicting PMID values -> never fabricates an arbitrary pick
    assert out.loc[2, "fragmentation"] == ""
    assert out.loc[2, "alkylation_state"] == "unknown"
    assert out.loc[2, "fdr_tier"] == "unknown"
    assert out.loc[2, "ion_mobility_mode"] == "unknown"


def test_summarize_quantitative_ms_runs_streaming_quantiles_and_lod():
    vals = [100.0, 200.0, 500.0, 1000.0, 5000.0, 10000.0, 100000.0]
    raw = pd.DataFrame(
        [
            {
                "sample_id": "run1",
                "run_id": "run1_raw",
                "peptide": f"PEPTIDE{chr(65 + i)}",
                "val": v,
            }
            for i, v in enumerate(vals)
        ]
        + [
            {"sample_id": "run1", "run_id": "run1_raw", "peptide": "PEPTIDEX", "val": None},
            {"sample_id": "run1", "run_id": "run1_raw", "peptide": "PEPTIDEY", "val": 0.0},
        ]
    )
    df = normalize_quantitative_table(
        raw,
        dataset_id="synthetic_dia_run",
        pmid=40113210,
        mhc_class="I",
        quantification_method="DIA_LFQ",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="raw",
        value_col="val",
        run_id_col="run_id",
    )
    # Also add a log2 run to test log2 dynamic range formula and scale separation
    log2_df = normalize_quantitative_table(
        pd.DataFrame(
            [
                {"sample_id": "run1", "run_id": "run1_raw", "peptide": "PEPTIDEA", "val": 18.0},
                {"sample_id": "run1", "run_id": "run1_raw", "peptide": "PEPTIDEB", "val": 28.0},
            ]
        ),
        dataset_id="synthetic_dia_run",
        pmid=40113210,
        mhc_class="I",
        quantification_method="DIA_LFQ",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="log2",
        value_col="val",
        run_id_col="run_id",
    )
    combined = pd.concat([df, log2_df], ignore_index=True)

    single = summarize_quantitative_ms_runs(combined)
    assert tuple(single.columns) == QUANTITATIVE_MS_RUN_COLUMNS
    assert len(single) == 2  # raw and log2 never mixed into one run group

    # Streaming over two chunks produces identical result
    acc = QuantitativeMsRunStatsAccumulator()
    acc.update(combined.iloc[:5])
    acc.update(combined.iloc[5:])
    streamed = acc.to_frame()
    pd.testing.assert_frame_equal(single, streamed)

    raw_row = single.loc[single["quantity_scale"] == "raw"].iloc[0]
    assert int(raw_row["n_rows"]) == 9
    assert int(raw_row["n_detected"]) == 7
    assert int(raw_row["n_peptides_detected"]) == 7
    assert int(raw_row["n_missing"]) == 1
    assert int(raw_row["n_zero_reported"]) == 1
    assert math.isclose(float(raw_row["empirical_run_min"]), 100.0)
    assert math.isclose(float(raw_row["p50"]), 1000.0)
    assert math.isclose(float(raw_row["max_observed"]), 100000.0)
    assert raw_row["effective_lod_basis"] == "empirical_run_min"
    assert math.isclose(float(raw_row["effective_lod"]), 100.0)
    assert float(raw_row["dynamic_range_log10"]) > 2.5

    log2_row = single.loc[single["quantity_scale"] == "log2"].iloc[0]
    expected_p01 = float(np.quantile([18.0, 28.0], 0.01))
    assert math.isclose(
        float(log2_row["dynamic_range_log10"]),
        (28.0 - expected_p01) * math.log10(2.0),
        rel_tol=1e-9,
    )


def test_training_corpus_exports_and_verifies_quantitative_ms_runs(tmp_path: Path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    obs = pd.DataFrame(
        [
            {
                "provenance_id": "ms:1",
                "sample_id": "pmid40113210:hap1_wt",
                "pmid": 40113210,
                "source": "IEDB",
                "assay_iri": "http://iedb.org/assay/1",
                "reference_iri": "http://iedb.org/reference/1",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "unmodified",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "sample_typing",
                "mhc_allele_set_size": 1,
                "mhc_typing_resolution": "4digit",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "single_chain",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": True,
                "is_predicted_restriction": False,
                "restriction_evidence": "experimental",
                "ms_confidence_tier": "standard",
                "ms_id_evidence": "msms",
                "is_potential_contaminant": False,
                "contaminant_basis": "",
                "is_non_peptide_ligand": False,
            }
        ]
    )
    samples = pd.DataFrame(
        [
            {
                "sample_id": "pmid40113210:hap1_wt",
                "pmid": 40113210,
                "study_label": "Shapiro 2025",
                "sample_label": "hap1_wildtype_1",
                "condition_id": "hap1_wildtype",
                "sample_attribution": "attributed",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "is_chimeric_mhc_host": False,
                "mhc_allele_set": "HLA-A*02:01",
                "proteome_id": "Homo sapiens",
                "cell_line_name": "HAP1",
                "source_tissue": "Myeloid leukemia",
                "n_rows": 1,
                "n_unique_peptides": 1,
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "fdr_tier": "strict_le_1pct",
                "ion_mobility_mode": "none",
                "faims_cv_voltages": "",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "endogenous_transcription_translation",
                "excluded_processing_stages": "",
                "active_machinery": "",
                "absent_machinery": "",
            }
        ]
    )
    binding = pd.DataFrame(
        [
            {
                "assay_iri": "http://iedb.org/assay/2",
                "reference_iri": "http://iedb.org/reference/2",
                "pmid": 25000001,
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_group": "dissociation constant KD (~IC50)",
                "assay_method": "purified MHC/competitive/radioactivity",
                "measurement_inequality": "=",
                "measurement_value": 15.0,
                "measurement_raw": "15.0",
                "qualitative_measure": "Positive-High",
                "source": "IEDB",
            }
        ]
    )
    obs.to_parquet(bundle_dir / "mhc_ligand_ms_observations.parquet", index=False)
    samples.to_parquet(bundle_dir / "samples.parquet", index=False)
    binding.to_parquet(bundle_dir / "binding.parquet", index=False)
    (bundle_dir / "manifest.json").write_text(
        json.dumps({"generation": "test-gen", "files": {}}), encoding="utf-8"
    )

    # Pre-v5 quantitative_ms input (missing v5 columns) should be upgraded automatically
    qms_raw = normalize_quantitative_table(
        pd.DataFrame(
            [
                {
                    "sample_id": "s1",
                    "run_id": "r1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "SIINFEKL",
                    "val": 100.0,
                },
                {
                    "sample_id": "s1",
                    "run_id": "r1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "GILGFVFTL",
                    "val": 1000.0,
                },
                {
                    "sample_id": "s1",
                    "run_id": "r1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "NLVPMVATV",
                    "val": 10000.0,
                },
                {
                    "sample_id": "s1",
                    "run_id": "r1",
                    "condition_id": "hap1_wildtype",
                    "peptide": "YMLDLQPETT",
                    "val": None,
                },
            ]
        ),
        dataset_id="shapiro_2025_hap1",
        measured_pool="hla_class_i_elution",
        quantification_method="DIA_LFQ",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="raw",
        value_col="val",
        run_id_col="run_id",
        condition_id_col="condition_id",
    )
    qms_file = tmp_path / "qms_in.parquet"
    write_quantitative_ms_parquet(qms_raw, qms_file)

    # Also test _harmonize_quantitative_ms_frame on a pre-v5 stripped frame
    v4_stripped = qms_raw.drop(
        columns=[
            "fragmentation",
            "alkylation_state",
            "fdr_tier",
            "ion_mobility_mode",
            "faims_cv_voltages",
            "quant_metric",
            "quant_evidence_type",
        ]
    )
    harm = _harmonize_quantitative_ms_frame(v4_stripped, samples_df=samples)
    assert harm["fragmentation"].iloc[0] == "HCD"
    assert harm["alkylation_state"].iloc[0] == "alkylated"
    assert harm["fdr_tier"].iloc[0] == "strict_le_1pct"
    assert harm["quant_metric"].iloc[0] == "dia_precursor_quantity"
    assert harm["quant_evidence_type"].iloc[0] == "dia_library_match"

    out_dir = tmp_path / "corpus"
    export_training_corpus(
        out_dir,
        bundle_dir=bundle_dir,
        quantitative_ms_file=qms_file,
        include_processing_assays=False,
        include_quantitative_ms=True,
        include_mappings=False,
        include_expression=False,
        include_bulk_proteomics=False,
    )
    ver = verify_training_corpus(out_dir)
    assert ver["verified"] is True
    assert ver["n_quantitative_ms_rows"] == 4
    assert ver["n_quantitative_ms_runs"] == 1

    runs = pd.read_parquet(out_dir / "quantitative_ms_runs.parquet")
    assert len(runs) == 1
    assert int(runs["n_rows"].iloc[0]) == 4
    assert int(runs["n_detected"].iloc[0]) == 3
    assert int(runs["n_missing"].iloc[0]) == 1
    assert math.isclose(float(runs["p50"].iloc[0]), 1000.0)
    assert runs["fragmentation"].iloc[0] == "HCD"
    assert runs["quant_metric"].iloc[0] == "dia_precursor_quantity"

    # Corrupt quantile monotonicity and confirm verify_training_corpus catches it
    bad_runs = runs.copy()
    bad_runs.loc[0, "p90"] = 1.0  # violates p50 (1000) <= p90 (1.0)
    bad_runs.to_parquet(out_dir / "quantitative_ms_runs.parquet", index=False)
    mf = json.loads((out_dir / "manifest.json").read_text())
    raw_b = (out_dir / "quantitative_ms_runs.parquet").read_bytes()
    mf["files"]["quantitative_ms_runs.parquet"]["sha256"] = hashlib.sha256(raw_b).hexdigest()
    mf["files"]["quantitative_ms_runs.parquet"]["size_bytes"] = len(raw_b)
    (out_dir / "manifest.json").write_text(json.dumps(mf, indent=2))
    with pytest.raises(ValueError, match="violates quantile monotonicity"):
        verify_training_corpus(out_dir)
