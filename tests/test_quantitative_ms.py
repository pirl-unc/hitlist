"""Unit tests for the unified shared-modality quantitative MS schema & loaders (#24, #726, #817)."""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.quantitative_ms import (
    QUANTIFICATION_LEVEL_VALUES,
    QUANTITATIVE_MS_COLUMNS,
    SCHEMA_VERSION,
    build_quantitative_ms,
    empty_quantitative_ms_frame,
    ingest_quantitative_ms_dataset,
    ingestible_quantitative_ms_datasets,
    load_quantitative_ms,
    load_quantitative_ms_registry,
    normalize_hap1_quantitative_package,
    normalize_nanaware_lymph_package,
    normalize_perturbation_quantities_package,
    normalize_quantitative_table,
    parse_a375_2025_erap1_workbook,
    parse_aflalo_2025_b44_tapbpr_workbook,
    parse_altenburg_2026_mouse_tapbpr_workbook,
    parse_alvaro_benito_2018_hla_dm_tables,
    parse_bergseng_2015_dq_workbook,
    parse_chen_2020_b51_erap1_workbook,
    parse_goldberg_2025_mapp_zip,
    parse_gomez_zepeda_2024_pasef_zips,
    parse_hap1_supplement_tables,
    parse_meurer_2021_dp_dm_supplements,
    parse_motz_2022_pig_sla_supplement,
    parse_nielsen_2018_bola_supplement,
    parse_olsson_2022_dodm_ratio_workbook,
    parse_pollock_2021_tomahaq_tables,
    parse_quantitative_cell,
    parse_stopfer_2020_absolute_table,
    parse_stopfer_2021_quantitative_tables,
    parse_tsao_2024_erap_hlae_tables,
    parse_wolf_levy_2018_controlled_mapp_table,
    parse_wolf_levy_2018_mapp_workbook,
    parse_wu_2019_lc_mrm_table,
    quantitative_ms_meta_path,
    quantitative_ms_path,
    resolve_quantitative_ms_sample_links,
    summarize_quantitative_ms,
    validate_quantitative_ms_frame,
    write_quantitative_ms_parquet,
)


def test_quantitative_ms_registry_loads_all_expected_studies():
    registry = load_quantitative_ms_registry()
    expected = {
        "shapiro_2025_hap1",
        "nanaware_2024_lymph_dc",
        "stopfer_2020_hipmhc_tmt",
        "stopfer_2021_surequant_isomhc",
        "pollock_2021_tomahaq",
        "wu_2019_lc_mrm",
        "salek_2024_optiprm",
        "temponeras_2022_erap2i",
        "a375_2025_erap1_ko_inh",
        "tsao_2024_erap_hlae",
        "chen_2020_b51_erap1_kd",
        "sanz_bravo_2018b_erap2_oe",
        "barnea_2017_b27_rat_erap1_ko",
        "kaur_2023_b44_tapasin",
        "pxd054743_b44_tapasin_focusing",
        "aflalo_2025_b44_tapbpr",
        "altenburg_2026_mouse_tapbpr",
        "hermann_2015_tapbpr_editing",
        "altenburg_2024_tapbpr_reanalysis",
        "alvaro_benito_2018_hla_dm",
        "bararia_2020_ctss_fl",
        "nanaware_2019_hla_do_ko",
    }
    assert expected <= set(registry.keys())
    assert registry["bararia_2020_ctss_fl"]["ingestion_status"] == "non_mhc_proteomics_only"
    assert registry["bararia_2020_ctss_fl"]["pmid"] == 32330423
    assert registry["nanaware_2019_hla_do_ko"]["ingestion_status"] == "massive_ftp_staging_required"
    assert registry["hermann_2015_tapbpr_editing"]["ingestion_status"] == "dryad_api_auth_required"
    assert (
        registry["altenburg_2024_tapbpr_reanalysis"]["ingestion_status"]
        == "dryad_api_auth_required"
    )
    assert registry["barnea_2017_b27_rat_erap1_ko"]["ingestion_status"] == "large_archive_only_26gb"
    assert registry["barnea_2017_b27_rat_erap1_ko"]["source_organism"] == "Rattus norvegicus"
    assert registry["barnea_2017_b27_rat_erap1_ko"]["mhc_species"] == "Homo sapiens"
    assert registry["shapiro_2025_hap1"]["pmid"] == 40113210
    assert registry["nanaware_2024_lymph_dc"]["pmid"] == 38848214
    assert registry["stopfer_2020_hipmhc_tmt"]["pmid"] == 32488085


@pytest.mark.parametrize(
    ("raw", "expected_status", "expected_val_is_nan", "expected_lod", "expected_lloq"),
    [
        (42.5, "observed", False, math.nan, math.nan),
        ("1,250.0", "observed", False, math.nan, math.nan),
        (0, "zero_reported", False, math.nan, math.nan),
        ("0.0", "zero_reported", False, math.nan, math.nan),
        (None, "missing", True, math.nan, math.nan),
        ("", "missing", True, math.nan, math.nan),
        ("NA", "missing", True, math.nan, math.nan),
        ("<0.5", "below_lod", True, 0.5, math.nan),
        ("<LOD", "below_lod", True, math.nan, math.nan),
        ("below LLOQ: 1.25", "below_lloq", True, math.nan, 1.25),
        ("failed_manual", "non_numeric", True, math.nan, math.nan),
    ],
)
def test_parse_quantitative_cell_distinguishes_missing_zero_and_censored(
    raw, expected_status, expected_val_is_nan, expected_lod, expected_lloq
):
    val, _raw_text, status, lod, lloq = parse_quantitative_cell(raw)
    assert status == expected_status
    assert math.isnan(val) is expected_val_is_nan
    if math.isnan(expected_lod):
        assert math.isnan(lod)
    else:
        assert lod == pytest.approx(expected_lod)
    if math.isnan(expected_lloq):
        assert math.isnan(lloq)
    else:
        assert lloq == pytest.approx(expected_lloq)


def test_normalize_targeted_pride_table_and_sha256_roundtrip(tmp_path: Path):
    raw_df = pd.DataFrame(
        {
            "peptide": ["slyntvatl", "GILGFVFTL", "NLVPMVATV", "KLVVVGAVGV"],
            "sample_id": [
                "MDA_MB_231_rep1",
                "MDA_MB_231_rep1",
                "MDA_MB_231_rep2",
                "MDA_MB_231_rep2",
            ],
            "copies_per_cell": [125.4, "<0.5", None, 0.0],
            "condition_id": ["untreated", "untreated", "ifng", "ifng"],
            "control_condition_id": ["", "", "untreated", "untreated"],
            "bio_rep": ["1", "1", "2", "2"],
            "mhc_allele_set": ["HLA-A*02:01"] * 4,
        }
    )
    norm = normalize_quantitative_table(
        raw_df,
        dataset_id="stopfer_2020_hipmhc_tmt",
        source_file="PXD017407_targeted.csv",
        condition_id_col="condition_id",
        control_condition_id_col="control_condition_id",
        biological_replicate_col="bio_rep",
        mhc_allele_set_col="mhc_allele_set",
    )
    assert tuple(norm.columns) == QUANTITATIVE_MS_COLUMNS
    assert len(norm) == 4
    assert norm.loc[0, "peptide"] == "SLYNTVATL"
    assert norm.loc[0, "value_status"] == "observed"
    assert norm.loc[1, "value_status"] == "below_lod"
    assert norm.loc[1, "lod_value"] == pytest.approx(0.5)
    assert norm.loc[2, "value_status"] == "missing"
    assert pd.isna(norm.loc[2, "quantitative_value"])
    assert norm.loc[3, "value_status"] == "zero_reported"
    assert norm.loc[3, "quantitative_value"] == pytest.approx(0.0)

    out_pq = tmp_path / "quantitative_ms.parquet"
    meta = write_quantitative_ms_parquet(norm, out_pq)
    assert meta["n_rows"] == 4
    assert meta["n_observed_rows" if "n_observed_rows" in meta else "n_datasets"] >= 1
    assert meta["counts_by_value_status"] == {
        "observed": 1,
        "below_lod": 1,
        "missing": 1,
        "zero_reported": 1,
    }

    reloaded = load_quantitative_ms(out_pq, observed_only=True)
    assert len(reloaded) == 2
    assert set(reloaded["value_status"]) == {"observed", "zero_reported"}

    # Tampering with parquet bytes must fail SHA-256 verification.
    out_pq.write_bytes(out_pq.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_quantitative_ms(out_pq, verify_sha256=True)


def test_validator_rejects_conflated_units_and_zero_coerced_missing():
    df = empty_quantitative_ms_frame()
    bad_unit = pd.DataFrame(
        [
            {
                **dict.fromkeys(QUANTITATIVE_MS_COLUMNS, ""),
                "pmid": 32488085,
                "quantity_kind": "copies_per_cell",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
                "value_status": "observed",
                "quantitative_value": 10.0,
                "lod_value": math.nan,
                "lloq_value": math.nan,
            }
        ]
    )
    with pytest.raises(ValueError, match="conflate"):
        validate_quantitative_ms_frame(bad_unit)

    bad_missing = bad_unit.copy()
    bad_missing["measurement_unit"] = "copies_per_cell"
    bad_missing["value_status"] = "missing"
    bad_missing["quantitative_value"] = 0.0
    with pytest.raises(ValueError, match="must never be coerced to zero"):
        validate_quantitative_ms_frame(bad_missing)
    assert summarize_quantitative_ms(df)["n_rows"] == 0


def test_hap1_and_nanaware_package_adapters_preserve_lineage_and_conflicts(tmp_path: Path):
    # Minimal synthetic HAP1 package (#726)
    hap1_dir = tmp_path / "hap1"
    hap1_dir.mkdir()
    pd.DataFrame(
        [
            {
                "context_id": "ctx_erap1_ko",
                "condition_id": "hap1_erap1_ko",
                "control_condition_id": "hap1_wt",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_genotype": "HLA-A*02:01;HLA-B*40:01;HLA-C*03:04",
                "measured_pool": "hla_class_i_elution",
                "normalization_policy": "median_log2",
            }
        ]
    ).to_parquet(hap1_dir / "contexts.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "hap1_erap1_rep1",
                "context_id": "ctx_erap1_ko",
                "condition_id": "hap1_erap1_ko",
                "sample_label_raw": "HAP1 ERAP1 KO rep1",
                "modality": "hla_class_i_elution",
                "biological_replicate_raw": "rep1",
            }
        ]
    ).to_parquet(hap1_dir / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "hap1_m1",
                "source_record_id": "sr1",
                "sample_id": "hap1_erap1_rep1",
                "context_id": "ctx_erap1_ko",
                "source_field": "ERAP1_KO_1",
                "peptide_sequence": "SLYNTVATL",
                "parent_label_raw": "P12345",
                "quantity_kind": "lfq_intensity",
                "quantitative_raw": "18.4",
                "quantitative_value": 18.4,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log2",
                "eligibility_status": "admitted",
            },
            {
                "measurement_id": "hap1_m2",
                "source_record_id": "sr2",
                "sample_id": "hap1_erap1_rep1",
                "context_id": "ctx_erap1_ko",
                "source_field": "ERAP1_KO_1",
                "peptide_sequence": "GILGFVFTL",
                "parent_label_raw": "P67890",
                "quantity_kind": "lfq_intensity",
                "quantitative_raw": "",
                "quantitative_value": math.nan,
                "value_status": "missing",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log2",
                "eligibility_status": "admitted",
            },
        ]
    ).to_parquet(hap1_dir / "quantities.parquet", index=False)

    hap1_norm = normalize_hap1_quantitative_package(hap1_dir)
    assert len(hap1_norm) == 2
    assert hap1_norm.loc[0, "control_condition_id"] == "hap1_wt"
    assert hap1_norm.loc[0, "measured_pool"] == "hla_class_i_elution"
    assert hap1_norm.loc[1, "value_status"] == "missing"
    assert pd.isna(hap1_norm.loc[1, "quantitative_value"])

    # Minimal synthetic Nanaware 2024 package (#817)
    nana_dir = tmp_path / "nanaware"
    nana_dir.mkdir()
    pd.DataFrame(
        [
            {
                "context_id": "ctx_lymph_human",
                "organism_name": "Homo sapiens",
                "mhc_class": "II",
                "mhc_genotype": "",
                "measured_pool": "extracellular_lymph_native_peptidome",
                "normalization_policy": "unnormalized_area",
            }
        ]
    ).to_parquet(nana_dir / "contexts.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "lymph_s1",
                "context_id": "ctx_lymph_human",
                "sample_label_raw": "Sample1_IBD_lymph",
                "biological_replicate_raw": "unresolved_pool",
            }
        ]
    ).to_parquet(nana_dir / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "observation_id": "obs_1",
                "peptide_modifications_raw": "Oxidation(M)",
                "charge_raw": "2",
            }
        ]
    ).to_parquet(nana_dir / "observations.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "nana_m1",
                "observation_id": "obs_1",
                "source_record_id": "sr_n1",
                "sample_id": "lymph_s1",
                "context_id": "ctx_lymph_human",
                "peptide_sequence": "PKYVKQNTLKLAT",
                "parent_label_raw": "P02768",
                "source_cell": "S6a!E12",
                "quantity_kind": "area",
                "quantitative_raw": "4.2e6",
                "quantitative_value": 4.2e6,
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "eligibility_status": "source_only",
            }
        ]
    ).to_parquet(nana_dir / "quantities.parquet", index=False)

    nana_norm = normalize_nanaware_lymph_package(nana_dir)
    assert len(nana_norm) == 1
    assert nana_norm.loc[0, "pmid"] == 38848214
    assert nana_norm.loc[0, "measured_pool"] == "extracellular_lymph_native_peptidome"
    assert nana_norm.loc[0, "peptide_modifications_raw"] == "Oxidation(M)"
    assert "Q-Exactive HF" in nana_norm.loc[0, "source_conflict_note"]

    # Combined multi-study write preserves strict pool & unit separation.
    combined_pq = tmp_path / "combined_qms.parquet"
    meta = write_quantitative_ms_parquet([hap1_norm, nana_norm], combined_pq)
    assert meta["n_datasets"] == 2
    assert meta["n_rows"] == 3
    assert set(meta["counts_by_unit"]) == {"arbitrary_intensity", "peak_area"}


def test_ingestible_registry_lists_public_studies():
    ds_ids = ingestible_quantitative_ms_datasets()
    assert set(ds_ids) == {
        "shapiro_2025_hap1",
        "nanaware_2024_lymph_dc",
        "stopfer_2020_hipmhc_tmt",
        "stopfer_2021_surequant_isomhc",
        "pollock_2021_tomahaq",
        "wu_2019_lc_mrm",
        "temponeras_2022_erap2i",
        "a375_2025_erap1_ko_inh",
        "tsao_2024_erap_hlae",
        "chen_2020_b51_erap1_kd",
        "sanz_bravo_2018b_erap2_oe",
        "kaur_2023_b44_tapasin",
        "pxd054743_b44_tapasin_focusing",
        "aflalo_2025_b44_tapbpr",
        "altenburg_2026_mouse_tapbpr",
        "alvaro_benito_2018_hla_dm",
        "olsson_2022_dodm_ratio",
        "bergseng_2015_dq",
        "wolf_levy_2018_mapp",
        "goldberg_2025_mapp",
        "wolf_levy_2018_mapp_epoxomicin",
        "wolf_levy_2018_mapp_cytokine_timecourse",
        "welsh_2020_h2o_ko",
        "meurer_2021_dp_dm",
        "nielsen_2018_bola_class1",
        "motz_2022_pig_sla_class1",
        "gomez_zepeda_2024_pasef",
        "psoriatic_arthritis_2026_pasef",
        "pxd051490_slp_dia_dda",
        "chong_2018_ht_immunopeptidomics",
        "de_beijer_2022_hbv_hepatocytes",
        "sarkizova_2020_monoallelic_hla1",
        "strazar_2023_monoallelic_hla2",
        "bassani_sternberg_2016_melanoma",
        "pearson_2016_bs2017_s2",
        "bassani_sternberg_2017_s1",
        "mommen_2014_gr_ethcd",
        "wahle_2023_imbas_diapasef",
        "phulphagar_2023_timstof_pasef",
        "hofer_2023_tofims_pasef",
        "lannan_2025_monoallelic_hladr",
        "mhc1_tip_2026_astral_mae",
        "melanoma_2026_astral_shla",
        "uorf_2025_faims_dia",
        "torres_fernandez_2026_h1048_faims_dia",
        "willems_2025_diapasef_hela",
        "jappe_2020_thermostability_dia",
        "dc24_2026_zenoswath_thermostability",
        "dc24_2026_mrmhr_thermostability",
        "hla_ligand_atlas_2025_dia",
        "c1r_2023_dia_purcell",
        "santambrogio_2021_mouse_iab_dia",
        "excedion_2025_ethcd_hla",
        "panc1_2025_zenoswath_brp",
        "zenotof_2026_excid_phospho",
        "impens_2026_micro_ip_timstof",
        "dmso_2026_hla_supercharging",
        "venafra_2026_bv173_diapasef",
        "saprim_2023_mdamb231_dia",
        "forster_2026_caski_directdia",
        "temponeras_2023_a375_erap1_dia",
        "croce_2025_jurkat_dia",
        "stratikos_2025_a375_erap1_allotypes_dia",
        "modc_2026_hladr_dia",
    }
    reg = load_quantitative_ms_registry()
    assert reg["wu_2019_lc_mrm"]["organism_name"] == "Mus musculus"
    assert reg["salek_2024_optiprm"]["ingestion_status"] == "no_public_quantitative_table"
    assert reg["barnea_2017_b27_rat_erap1_ko"]["ingestion_status"] == "large_archive_only_26gb"


def test_stopfer_2020_perturbation_and_absolute_fmol_adapters(tmp_path: Path):
    # 1. Synthetic perturbation_quantities typed directory nested under perturbation_quantities/typed
    typed = tmp_path / "stopfer2020_pkg" / "perturbation_quantities" / "typed"
    typed.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "form_id": "f1",
                "peptide_sequence": "KLDVGNAEV",
                "modified_sequence_raw": "KLDVGNAEV",
                "protein_label_raw": "BCAP31",
                "gene_symbol_raw": "BCAP31",
            },
            {
                "form_id": "f2",
                "peptide_sequence": "RLSSVDSLV",
                "modified_sequence_raw": "RL[S]SVDSLV",
                "protein_label_raw": "P12345",
                "gene_symbol_raw": "GENE1",
            },
        ]
    ).to_parquet(typed / "forms.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "s_ctrl",
                "plex_id": "plex1",
                "condition_id": "sk_mel_5_dmso",
                "reporter_channel": "DMSO 1",
                "arm_role": "control",
                "source_slot_ordinal": 1,
            },
            {
                "sample_id": "s_trt",
                "plex_id": "plex1",
                "condition_id": "sk_mel_5_palbociclib_1um",
                "reporter_channel": "1uM 1",
                "arm_role": "treated",
                "source_slot_ordinal": 1,
            },
        ]
    ).to_parquet(typed / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "plex_id": "plex1",
                "cell_line_name": "SK-MEL-5",
                "control_condition_id": "sk_mel_5_dmso",
                "treated_condition_id": "sk_mel_5_palbociclib_1um",
                "dose_qualification": "source_title_and_header_agree",
            }
        ]
    ).to_parquet(typed / "plexes.parquet", index=False)
    pd.DataFrame(
        [
            {
                "condition_id": "sk_mel_5_dmso",
                "cellular_mhc_genotype": "HLA-A*02:01",
                "candidate_mhc_set": "HLA-A*02:01",
                "reported_mhc": "HLA class I",
            },
            {
                "condition_id": "sk_mel_5_palbociclib_1um",
                "cellular_mhc_genotype": "HLA-A*02:01",
                "candidate_mhc_set": "HLA-A*02:01",
                "reported_mhc": "HLA class I",
            },
        ]
    ).to_parquet(typed / "conditions.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "m_raw",
                "form_id": "f1",
                "sample_id": "s_ctrl",
                "plex_id": "plex1",
                "source_record_id": "sr1",
                "quantity_kind": "raw_reporter",
                "quantitative_value": 1000.0,
                "quantitative_raw": "1000.0",
                "value_status": "reported_finite",
                "source_locator": "MOESM5.xlsx#3.1!E8",
            },
            {
                "measurement_id": "m_norm",
                "form_id": "f2",
                "sample_id": "s_trt",
                "plex_id": "plex1",
                "source_record_id": "sr2",
                "quantity_kind": "hipmhc_normalized_reporter",
                "quantitative_value": math.nan,
                "quantitative_raw": "",
                "value_status": "not_reported",
                "source_locator": "MOESM5.xlsx#3.1!T9",
            },
        ]
    ).to_parquet(typed / "measurements.parquet", index=False)

    pert_df = normalize_perturbation_quantities_package(tmp_path / "stopfer2020_pkg")
    assert len(pert_df) == 2
    assert pert_df.loc[0, "quantity_scale"] == "raw"
    assert pert_df.loc[0, "control_condition_id"] == ""
    assert pert_df.loc[1, "quantity_scale"] == "normalized"
    assert pert_df.loc[1, "normalization_method"] == "hipMHC_internal_standard"
    assert pert_df.loc[1, "control_condition_id"] == "sk_mel_5_dmso"
    assert pert_df.loc[1, "value_status"] == "missing"
    assert pd.isna(pert_df.loc[1, "quantitative_value"])
    assert pert_df.loc[1, "peptide_modifications_raw"] == "RL[S]SVDSLV"

    # 2. Synthetic MOESM4 Table 2.1 interpolated fmol
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Table 2.1"
    ws.append(["Table 2.1 interpolated concentration"])
    ws.append(["BCAP31: KLDVGNAEV"])
    ws.append(
        ["TMT channel", "TMT-129", "TMT-130", "TMT-131", None, "TMT-129", "TMT-130", "TMT-131"]
    )
    ws.append([None, None, None, None, "fmol, interpolated", 29.17, 25.76, 31.78])
    ws.append(["DDX5: KQVSDLISV"])
    ws.append([None, 0.3, 1, 3, None, "TMT-126", "TMT-127N", "TMT-128C"])
    ws.append([None, None, None, None, "fmol, interpolated", 1.5, 1.23, 1.24])
    moesm4 = tmp_path / "41467_2020_16588_MOESM4_ESM.xlsx"
    wb.save(moesm4)

    abs_df = parse_stopfer_2020_absolute_table(moesm4)
    assert len(abs_df) == 6
    assert set(abs_df["peptide"]) == {"KLDVGNAEV", "KQVSDLISV"}
    assert set(abs_df["measurement_unit"]) == {"fmol"}
    assert set(abs_df["quantity_scale"]) == {"absolute"}
    assert abs_df[abs_df["peptide"] == "KLDVGNAEV"]["quantitative_value"].tolist() == pytest.approx(
        [29.17, 25.76, 31.78]
    )


def test_stopfer_2021_pollock_2021_wu_2019_and_end_to_end_build(tmp_path: Path):
    src_root = tmp_path / "sources"

    # --- Stopfer 2021 minimal synthetic sd02 + sd04 + Tumors_TransitionResults ---
    s21_dir = src_root / "stopfer_2021_surequant_isomhc"
    s21_dir.mkdir(parents=True)
    wb2 = openpyxl.Workbook()
    ws2a = wb2.active
    assert ws2a is not None
    ws2a.title = "DatasetS2A"
    ws2a.append(
        ["TMT", None, None, None, "TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    )
    ws2a.append(
        [
            "Annotated Sequence",
            "Length",
            "Gene",
            "Master Protein Descriptions",
            "DMSO1",
            "DMSO2",
            "DMSO3",
            "100nM 1",
            "100nM 2",
            "100nM 3",
        ]
    )
    ws2a.append(["AAEEGLREL", 9, "DAPK3", "DAPK3 desc", 100.0, 200.0, None, 300.0, 400.0, 500.0])
    ws2b = wb2.create_sheet("DatasetS2B")
    ws2b.append(["LFQ"])
    ws2b.append([None, None, None, None, "Replicate"])
    ws2b.append(["Sequence", "Modifications", "Master Protein Descriptions", "Gene", 1, 2, 3, 4, 5])
    ws2b.append(
        ["RLLGTEFQV", "1xTMT6plex", "SLC45A2 desc", "'SLC45A2'", 10.0, 20.0, 30.0, 40.0, 50.0]
    )
    wb2.save(s21_dir / "pnas.2111173118.sd02.xlsx")

    wb4 = openpyxl.Workbook()
    ws4 = wb4.active
    assert ws4 is not None
    ws4.title = "T1"
    ws4.append(["Peptide IDs", None, None, None, None, "Peptide abundances"])
    ws4.append(
        [
            "Sequence",
            "Desc",
            "Total",
            None,
            None,
            "Sequence",
            "Desc",
            "Abundances Grouped Sample",
            "Length",
            "Gene",
        ]
    )
    ws4.append(
        ["AAAAGRKTL", "ID_only", 9, None, None, "VSDRVTVLY", "COQ6 desc", 542520640, 9, "'COQ6'"]
    )
    wb4.save(s21_dir / "pnas.2111173118.sd04.xlsx")

    wbt = openpyxl.Workbook()
    wst = wbt.active
    assert wst is not None
    wst.title = "Sheet2"
    wst.append(
        [
            "Peptide",
            "Modified Sequence",
            "Replicate",
            "Precursor Mz",
            "Precursor Charge",
            "Product Mz",
            "Product Charge",
            "Fragment Ion",
            "Retention Time",
            "Area",
            "Peak Rank",
        ]
    )
    wst.append(["ALDGGNKHFL", "ALDGGNKHFL", "T1", 500.0, 2, 600.0, 1, "y5", 40.0, 1000, 1])
    wst.append(["ALDGGNKHFL", "ALDGGNKHFL", "T1", 500.0, 2, 700.0, 1, "y6", 40.0, 2500, 2])
    wst.append(["ALDGGNKHFL", "ALDGGNKHFL[+7]", "T1", 503.5, 2, 607.0, 1, "y5", 40.0, 9999, 1])
    wbt.save(s21_dir / "Tumors_TransitionResults.xlsx")

    s21_df = parse_stopfer_2021_quantitative_tables(s21_dir)
    # 6 S2A + 5 S2B + 1 T1 MS1 + 2 Skyline grouped (1 endogenous + 1 heavy standard) = 14 rows
    assert len(s21_df) == 14
    # Side-by-side ID-only peptide AAAAGRKTL must NOT be ingested from sd04 T1!
    assert "AAAAGRKTL" not in set(s21_df["peptide"])
    assert "VSDRVTVLY" in set(s21_df["peptide"])
    # Endogenous tumor Skyline summed area (1000 + 2500 = 3500) kept distinct from heavy [+7] standard
    endog = s21_df[
        (s21_df["peptide"] == "ALDGGNKHFL")
        & (s21_df["measured_pool"] == "primary_tumor_hla_class_i_elution")
    ]
    heavy = s21_df[
        (s21_df["peptide"] == "ALDGGNKHFL")
        & (s21_df["measured_pool"] == "surequant_internal_standard_transition")
    ]
    assert len(endog) == 1 and endog["quantitative_value"].iloc[0] == pytest.approx(3500.0)
    assert len(heavy) == 1 and heavy["quantitative_value"].iloc[0] == pytest.approx(9999.0)

    # --- Pollock 2021 minimal synthetic toma1 + 4_targets_1 + untargeted_MS2 ---
    p21_dir = src_root / "pollock_2021_tomahaq"
    p21_dir.mkdir(parents=True)
    (p21_dir / "4_targets_1.csv").write_text(
        "Adpgk,ASMTNMELM\nAdpgk_OX1,ASM*TNMELM\n", encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "Protein": "Adpgk_OX1",
                "z": 2,
                "MS2ScanNumber": 100,
                "MS3SPSIons": 3,
                "MS3Quant2": 50.0,
                "MS3Quant6": 250.0,
                "MS3Quant9": 120.0,
                "MS3Quant10": math.nan,
            }
        ]
    ).to_csv(p21_dir / "toma1.csv", index=False)
    pd.DataFrame(
        [
            {
                "Protein Accession": "sp|Q01320|TOP2A_MOUSE",
                "Peptide": "C.N(+229.16)SMVLFDHV.G",
                "Scan": 11718,
                "Source File": "untargeted.raw",
                "PTM": "TMT6plex",
                "Intensity TMT6-127": 1000.0,
                "Intensity TMT6-129": 2000.0,
                "Intensity TMT6-130": 3000.0,
                "Intensity TMT6-131": 0.0,
            }
        ]
    ).to_csv(p21_dir / "untargeted_MS2.csv", index=False)

    p21_df = parse_pollock_2021_tomahaq_tables(p21_dir)
    assert len(p21_df) == 8
    toma_rows = p21_df[p21_df["measured_pool"] == "hla_class_i_elution_tomahaq_ms3"]
    assert set(toma_rows["peptide"]) == {"ASMTNMELM"}
    assert "Oxidation(M)" in toma_rows["peptide_modifications_raw"].iloc[0]
    assert (
        toma_rows[toma_rows["condition_id"] == "idadpgkg_mc38_ifn_gamma_dtag_13"][
            "value_status"
        ].iloc[0]
        == "missing"
    )
    ms2_rows = p21_df[p21_df["measured_pool"] == "hla_class_i_elution_untargeted_tmt"]
    assert set(ms2_rows["peptide"]) == {"NSMVLFDHV"}
    assert (
        ms2_rows[ms2_rows["condition_id"] == "idadpgkg_mc38_ifn_gamma_dtag_13"][
            "value_status"
        ].iloc[0]
        == "zero_reported"
    )

    # --- Wu 2019 minimal synthetic MOESM5 ---
    w19_dir = src_root / "wu_2019_lc_mrm"
    w19_dir.mkdir(parents=True)
    wbw = openpyxl.Workbook()
    wsw = wbw.active
    assert wsw is not None
    wsw.title = "Direct&Cross-presentation"
    wsw.append(["Supplementary Data 2"])
    wsw.append(["DC2.4 | direct infection", "NP366-374 Db", "NS2114-121 Kb"])
    wsw.append(["Replicate 1", 5289.16, "N.T."])
    wsw.append(["A549>Mutu | Cross-presentation", "NP366-374 Db", "NS2114-121 Kb"])
    wsw.append(["Replicate 1", 0, 3.68])
    wbw.save(w19_dir / "41467_2019_10661_MOESM5_ESM.xlsx")

    w19_df = parse_wu_2019_lc_mrm_table(w19_dir / "41467_2019_10661_MOESM5_ESM.xlsx")
    assert len(w19_df) == 4
    assert set(w19_df["peptide"]) == {"ASNENMETM", "RTFSFQLI"}
    assert set(w19_df["measurement_unit"]) == {"copies_per_cell"}
    assert set(w19_df["mhc_allele_set"]) == {"H2-D*b", "H2-K*b"}
    assert w19_df.loc[w19_df["quantitative_raw"] == "N.T.", "value_status"].iloc[0] == "unsearched"
    assert (
        w19_df.loc[w19_df["quantitative_value"] == 0.0, "value_status"].iloc[0] == "zero_reported"
    )

    # --- End-to-end build_quantitative_ms(fetch=False) across all 3 synthetic dirs ---
    out_pq = tmp_path / "quantitative_ms.parquet"
    meta = build_quantitative_ms(
        datasets=["stopfer_2021_surequant_isomhc", "pollock_2021_tomahaq", "wu_2019_lc_mrm"],
        source_root=src_root,
        out_path=out_pq,
        fetch=False,
        verbose=False,
    )
    assert meta["n_datasets"] == 3
    assert meta["n_rows"] == 26
    loaded = load_quantitative_ms(out_pq, verify_sha256=True)
    assert len(loaded) == 26
    assert set(loaded["measurement_unit"]) == {
        "copies_per_cell",
        "peak_area",
        "tmt_reporter_intensity",
        "arbitrary_intensity",
    }


def test_quantitative_ms_default_paths_live_outside_immutable_bundles():
    from hitlist.downloads import data_dir

    root = data_dir()
    pq_path = quantitative_ms_path()
    meta_path = quantitative_ms_meta_path()
    assert pq_path == root / "quantitative_ms" / "quantitative_ms.parquet"
    assert meta_path == root / "quantitative_ms" / "quantitative_ms_meta.json"
    assert "bundles" not in pq_path.parts


def test_parse_hap1_supplement_tables_separates_pools_and_preserves_missing(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "DIA"
    ws.append(["knockout_condition", "biological_replicate", "acquisition_mode"])
    ws.append(["wt", 1, "DIA"])
    ws.append(["ERAP1", 1, "DIA"])
    ws_p = wb.create_sheet("proteomics")
    ws_p.append(["knockout_condition", "biological_replicate", "acquisition_mode"])
    ws_p.append(["wt", 1, "proteomics"])
    ws_p.append(["ERAP1", 1, "proteomics"])
    wb.save(tmp_path / "mmc5.xlsx")

    (tmp_path / "mmc6.csv").write_text(
        "peptide,mapped_proteins,wt_1_.intensity,ERAP1_1_.intensity\nSLYNTVATL,P12345,1500.5,\n",
        encoding="utf-8",
    )
    (tmp_path / "mmc7.csv").write_text(
        "peptide,mapped_proteins,wt_1_.intensity,ERAP1_1_.intensity\nGILGFVFTL,NONCANON1,0,42.0\n",
        encoding="utf-8",
    )
    (tmp_path / "mmc8.csv").write_text(
        "protein_id,wt_1_.intensity,ERAP1_1_.intensity\nP12345,9000.0,8500.0\n",
        encoding="utf-8",
    )

    df = parse_hap1_supplement_tables(tmp_path)
    assert len(df) == 6
    assert set(df["measured_pool"]) == {
        "hla_class_i_elution",
        "hla_class_i_elution_noncanonical",
        "matched_bulk_proteomics",
    }
    elut = df[df["measured_pool"] == "hla_class_i_elution"]
    erap1_row = elut[elut["condition_id"] == "hap1_erap1_ko"].iloc[0]
    assert erap1_row["control_condition_id"] == "hap1_wildtype"
    assert erap1_row["value_status"] == "missing"
    assert pd.isna(erap1_row["quantitative_value"])
    wt_noncanon = df[
        (df["measured_pool"] == "hla_class_i_elution_noncanonical")
        & (df["condition_id"] == "hap1_wildtype")
    ].iloc[0]
    assert wt_noncanon["value_status"] == "zero_reported"
    assert wt_noncanon["control_condition_id"] == ""
    prot_rows = df[df["measured_pool"] == "matched_bulk_proteomics"]
    assert set(prot_rows["quantity_kind"]) == {"lfq_intensity"}
    assert set(prot_rows["parent_protein_raw"]) == {"P12345"}

    # #1091 partial-pathway, provenance, species, cell & MS metadata populated from quantitative_ms.yaml
    assert erap1_row["processing_pathway"] == "endogenous_whole_cell"
    assert erap1_row["mhc_construct"] == "native_endogenous"
    assert erap1_row["extraction_method"] == "whole_cell_ip"
    assert erap1_row["cell_line_name"] == "HAP1"
    assert erap1_row["source_tissue"] == "Myeloid leukemia"
    assert erap1_row["source_organism"] == "Homo sapiens"
    assert erap1_row["mhc_species"] == "Homo sapiens"
    assert erap1_row["instrument"] == "Q Exactive HF-X"
    assert erap1_row["acquisition_mode"] == "DIA"
    assert erap1_row["ms1_resolution_tier"] == "high_res"
    assert erap1_row["ip_antibody"] == "W6/32"
    assert erap1_row["search_engine"] == "FragPipe 22.0 (MSFragger + DIA-NN)"
    assert erap1_row["source_sha256"].startswith("e017c1acc7d5fd94")
    assert "PMC12090245.1/mmc6.csv" in erap1_row["source_url"]
    assert erap1_row["contrast_group_id"] == "shapiro_2025_hap1_apm_ko"
    assert erap1_row["arm_id"] == "hap1_erap1_ko"
    assert erap1_row["control_arm_id"] == "hap1_wildtype"
    assert erap1_row["perturbation_target"] == "ERAP1"
    assert erap1_row["perturbation_mode"] == "knockout"
    assert erap1_row["absent_machinery"] == "ERAP1"
    assert "tap_transport" in erap1_row["included_processing_stages"]

    wt_elut = elut[elut["condition_id"] == "hap1_wildtype"].iloc[0]
    assert wt_elut["perturbation_mode"] == "none"
    assert wt_elut["control_arm_id"] == ""
    assert "TAP1" in wt_elut["active_machinery"]

    assert set(prot_rows["processing_pathway"]) == {"bulk_proteome"}
    assert set(prot_rows["mhc_construct"]) == {"none"}
    assert set(prot_rows["mhc_species"]) == {""}
    assert set(prot_rows["extraction_method"]) == {"whole_cell_lysate"}
    assert set(prot_rows["ip_antibody"]) == {"none"}
    assert set(prot_rows["acquisition_mode"]) == {"DDA"}
    assert set(prot_rows["quantification_method"]) == {"DDA_MS1_LFQ"}
    assert set(prot_rows["search_engine"]) == {"FragPipe 22.0 (MSFragger + IonQuant)"}
    assert set(prot_rows["contrast_group_id"]) == {"shapiro_2025_hap1_apm_ko_bulk"}
    assert all("mhc_binding" in s for s in prot_rows["excluded_processing_stages"])


def test_quantitative_ms_partial_pathway_filters_and_validation(tmp_path: Path):
    raw_df = pd.DataFrame(
        {
            "peptide": ["SLYNTVATL", "GILGFVFTL"],
            "sample_id": ["skmel5_dmso_1", "skmel5_bini_1"],
            "copies_per_cell": [100.0, 250.0],
            "condition_id": ["skmel5_dmso_control", "skmel5_binimetinib_100nm"],
            "control_condition_id": ["", "skmel5_dmso_control"],
        }
    )
    norm = normalize_quantitative_table(
        raw_df,
        dataset_id="stopfer_2021_surequant_isomhc",
        source_file="test.csv",
        condition_id_col="condition_id",
        control_condition_id_col="control_condition_id",
    )
    assert norm.loc[1, "perturbation_mode"] == "inhibitor"
    assert norm.loc[1, "inhibitor_compound"] == "binimetinib"
    assert norm.loc[1, "inhibitor_concentration_um"] == pytest.approx(0.1)
    assert norm.loc[1, "contrast_group_id"] == "stopfer_2021_skmel5_binimetinib_tmt"
    assert norm.loc[1, "cell_line_name"] == "SK-MEL-5"
    assert norm.loc[1, "instrument"] == "Orbitrap Exploris 480"
    assert norm.loc[1, "ms1_resolution_tier"] == "high_res"

    # Cross-species viral source vs mouse MHC + low-res QTRAP tier derivation (Wu 2019)
    wu_norm = normalize_quantitative_table(
        pd.DataFrame({"peptide": ["ASNENMETM"], "sample_id": ["dc1"], "copies_per_cell": [50.0]}),
        dataset_id="wu_2019_lc_mrm",
        source_file="41467_2019_10661_MOESM5_ESM.xlsx",
    )
    assert wu_norm.loc[0, "source_organism"] == "Influenza A virus"
    assert wu_norm.loc[0, "mhc_species"] == "Mus musculus"
    assert wu_norm.loc[0, "instrument"] == "QTRAP 5500"
    assert wu_norm.loc[0, "ms1_resolution_tier"] == "low_res"
    assert wu_norm.loc[0, "source_sha256"].startswith("e1b78782143ece28")

    # TAP1 KO automatically shifts tap_transport into excluded_processing_stages
    tap_ko = normalize_quantitative_table(
        pd.DataFrame(
            {
                "peptide": ["FLGPWPAAS"],
                "sample_id": ["hap1_tap1_1"],
                "copies_per_cell": [10.0],
                "condition_id": ["hap1_tap1_ko"],
                "control_condition_id": ["hap1_wildtype"],
            }
        ),
        dataset_id="shapiro_2025_hap1",
        condition_id_col="condition_id",
        control_condition_id_col="control_condition_id",
    )
    assert "tap_transport" in tap_ko.loc[0, "excluded_processing_stages"]
    assert "tap_transport" not in tap_ko.loc[0, "included_processing_stages"]

    out_pq = tmp_path / "qms_v2.parquet"
    meta = write_quantitative_ms_parquet(norm, out_path=out_pq)
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["n_contrast_groups"] == 1
    assert meta["counts_by_pathway"] == {"endogenous_whole_cell": 2}

    filtered = load_quantitative_ms(
        out_pq,
        processing_pathway="endogenous_whole_cell",
        perturbation_mode="inhibitor",
    )
    assert len(filtered) == 1
    assert filtered.loc[0, "peptide"] == "GILGFVFTL"

    bad = norm.copy()
    bad["active_machinery"] = "TAP1"
    bad["absent_machinery"] = "TAP1"
    with pytest.raises(ValueError, match="both active_machinery and absent_machinery"):
        validate_quantitative_ms_frame(bad)

    bad_ctrl = norm.copy()
    bad_ctrl["arm_id"] = "same_arm"
    bad_ctrl["control_arm_id"] = "same_arm"
    with pytest.raises(ValueError, match="control_arm_id equal to arm_id"):
        validate_quantitative_ms_frame(bad_ctrl)

    bad_padj = norm.copy()
    bad_padj["adj_pvalue"] = 2.0
    with pytest.raises(ValueError, match="out-of-range adj_pvalue"):
        validate_quantitative_ms_frame(bad_padj)


def test_parse_temponeras_2022_and_sanz_bravo_2018b_maxquant_erap(tmp_path: Path):
    # 1. Temponeras 2022 MOLT-4 ERAP2i (PXD029895)
    t_dir = tmp_path / "temponeras"
    t_dir.mkdir()
    t_path = t_dir / "peptides.txt"
    pd.DataFrame(
        {
            "Sequence": ["KTFKQYQFY", "REVPEPTIDE", "CONTAMPEP"],
            "Leading razor protein": ["P12345", "REV__P99", "CON__KRT"],
            "Charges": ["2", "2", "2"],
            "Reverse": ["", "+", ""],
            "Potential contaminant": ["", "", "+"],
            "Intensity Control_1_1": [1.5e6, 100.0, 200.0],
            "Identification type Control_1_1": ["By MS/MS", "By MS/MS", "By MS/MS"],
            "Intensity DG001_1_1": [4.2e6, 0.0, 0.0],
            "Identification type DG001_1_1": ["By matching", "", ""],
        }
    ).to_csv(t_path, sep="\t", index=False)

    df_t = ingest_quantitative_ms_dataset("temponeras_2022_erap2i", t_dir)
    assert len(df_t) == 2  # Reverse & contaminant filtered out
    assert set(df_t["peptide"]) == {"KTFKQYQFY"}
    assert set(df_t["cell_line_name"]) == {"MOLT-4"}
    assert set(df_t["ms_id_evidence"]) == {"msms", "match_between_runs"}
    inh_row = df_t[df_t["condition_id"] == "molt4_dg011a_1um"].iloc[0]
    assert inh_row["control_arm_id"] == "molt4_control"
    assert inh_row["inhibitor_compound"] == "DG011A"
    assert inh_row["inhibitor_concentration_um"] == pytest.approx(1.0)
    assert inh_row["source_sha256"].startswith("f022a942482d34a8")

    # 2. Sanz-Bravo 2018b HLA-A*29:02 ERAP2 OE (PXD007679)
    s_dir = tmp_path / "sanz"
    s_dir.mkdir()
    s_path = s_dir / "peptides.txt"
    pd.DataFrame(
        {
            "Sequence": ["RRYQKSTEL", "REVSEQ"],
            "Leading razor protein": ["Q99999", "REV__1"],
            "Charges": ["2;3", "2"],
            "Reverse": ["", "+"],
            "Potential contaminant": ["", ""],
            "Intensity A29(-)-1": [0.0, 10.0],
            "Identification type A29(-)-1": ["", ""],
            "Intensity A29(+)-1": [9.8e5, 10.0],
            "Identification type A29(+)-1": ["By MS/MS", "By MS/MS"],
        }
    ).to_csv(s_path, sep="\t", index=False)

    df_s = ingest_quantitative_ms_dataset("sanz_bravo_2018b_erap2_oe", s_dir)
    assert len(df_s) == 2
    assert set(df_s["mhc_allele_set"]) == {"HLA-A*29:02"}
    assert set(df_s["cell_line_name"]) == {"PF97387"}
    ctrl_row = df_s[df_s["condition_id"] == "pf97387_gfp_lentiviral_control"].iloc[0]
    oe_row = df_s[df_s["condition_id"] == "pf97387_erap2_lentiviral_oe"].iloc[0]
    assert ctrl_row["value_status"] == "zero_reported"
    assert ctrl_row["ms_id_evidence"] == "unreported"
    assert ctrl_row["absent_machinery"] == "ERAP2"
    assert oe_row["perturbation_mode"] == "overexpression"
    assert oe_row["ms_id_evidence"] == "msms"
    assert oe_row["source_sha256"].startswith("c47c5f02a1996b8c")


def test_parse_a375_2025_tsao_2024_and_chen_2020_erap_cohorts(tmp_path: Path):
    # 1. A-375 2025 ERAP1 KO + inhibitor (Report 1 + candidates merged ko_wt)
    wb_a = openpyxl.Workbook()
    ws_r1 = wb_a.active
    assert ws_r1 is not None
    ws_r1.title = "Report 1 blanks removed"
    ws_r1.append(
        [
            "E.LFQMethod",
            "R.Condition",
            "R.FileName",
            "R.Replicate",
            "PG.ProteinGroups",
            "PEP.StrippedSequence",
            "EG.IntModifiedPeptide",
            "EG.IsDecoy",
            "EG.IsImputed",
            "FG.Charge",
            "FG.Quantity",
        ]
    )
    ws_r1.append(
        [
            "MaxLFQ",
            "WT",
            "15467_1",
            1,
            "GN=ABCB4",
            "FSDKELAAY",
            "_FSDKELAAY_",
            False,
            False,
            2,
            12.5,
        ]
    )
    ws_r1.append(
        [
            "MaxLFQ",
            "ERAP1_KO",
            "15470_1",
            1,
            "GN=ABCB4",
            "FSDKELAAY",
            "_FSDKELAAY_",
            False,
            True,
            2,
            45.0,
        ]
    )
    ws_r1.append(
        ["MaxLFQ", "WT", "15467_1", 1, "DECOY", "DECOYPEP", "_DECOYPEP_", True, False, 2, 1.0]
    )
    ws_ko = wb_a.create_sheet("candidates merged ko_wt")
    ws_ko.append(
        [
            "Run",
            "Comparison (group1/group2)",
            "Peptide Sequence",
            "length",
            "ProteinGroups",
            "AVG Log2 Ratio",
            "Absolute AVG Log2 Ratio",
            "Pvalue",
            "Qvalue",
            "UniProtIds",
        ]
    )
    ws_ko.append(
        [1, "ERAP1_KO / WT", "FSDKELAAY", 9, "GN=ABCB4", 2.35, 2.35, 0.001, 0.005, "P21439"]
    )
    p_a375 = tmp_path / "mmc2.xlsx"
    wb_a.save(p_a375)

    df_a = parse_a375_2025_erap1_workbook(p_a375)
    assert len(df_a) == 3  # 2 non-decoy Report 1 rows + 1 contrast row
    imp_rows = df_a[df_a["eligibility_status"] == "imputed_value"]
    assert len(imp_rows) == 1
    assert imp_rows.iloc[0]["absent_machinery"] == "ERAP1"
    c_row = df_a[df_a["measured_pool"] == "hla_class_i_elution_differential_contrast"].iloc[0]
    assert c_row["log2_fc_vs_control"] == pytest.approx(2.35)
    assert c_row["adj_pvalue"] == pytest.approx(0.005)
    assert c_row["instrument"] == "Q Exactive HF-X"

    # 2. Tsao 2024 HLA-E AQUA fmol (PXD052031)
    tsao_dir = tmp_path / "tsao"
    tsao_dir.mkdir()
    pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "Protein": ["PEPT12", "PEPT12", "PEPT12"],
            "Peptide Modified Sequence": ["VM[+16]APRTLLL", "VMAPRTLLL", "VMAPRTLVL"],
            "Peptide_ID": ["PEPT12", "PEPT12", "PEPT17"],
            "Peptide_mod_Sequence": ["VM(ox)APRTLLL", "VMAPRTLLL", "VMAPRTLVL"],
            "fmol_light": [26.85, 8.12, 0.01],
            "Peptide_comment": ["ok", "ok", "noise_exclude"],
            "Rep": [1, 1, 1],
            "Group": ["NTC", "ERAP1_ERAP2", "ERAP1"],
            "light Precursor": ["515.31++", "507.31++", "500.30++"],
            "Raw_file": ["r1.raw", "r2.raw", "r3.raw"],
        }
    ).to_csv(tsao_dir / "HCT_AQUA.csv", index=False)

    df_tsao = parse_tsao_2024_erap_hlae_tables(tsao_dir)
    assert len(df_tsao) == 3
    assert set(df_tsao["measurement_unit"]) == {"fmol"}
    assert set(df_tsao["mhc_allele_set"]) == {"HLA-E"}
    assert set(df_tsao["cell_line_name"]) == {"HCT 116"}
    assert df_tsao.loc[0, "peptide"] == "VMAPRTLLL"
    assert df_tsao.loc[0, "peptide_modifications_raw"] == "VM[+16]APRTLLL"
    assert df_tsao.loc[0, "precursor_charge"] == "2"
    dko_row = df_tsao[df_tsao["condition_id"] == "hct116_erap1_erap2_dko"].iloc[0]
    assert dko_row["excluded_processing_stages"] == "erap_trimming"
    assert dko_row["control_arm_id"] == "hct116_ntc"
    qc_row = df_tsao[df_tsao["condition_id"] == "hct116_erap1_ko"].iloc[0]
    assert qc_row["value_status"] == "failed_qc"
    assert qc_row["eligibility_status"] == "failed_qc"

    # 3. Chen 2020 HeLa HLA-B*51:01 ERAP1 KD (PMC7196583)
    wb_c = openpyxl.Workbook()
    ws_c = wb_c.active
    assert ws_c is not None
    ws_c.title = "Sheet"
    ws_c.append(
        [
            "Peptide",
            "P1 amino acid",
            "P2 amino acid",
            "PΩ amino acid",
            "Exp-1 ctr-siRNA",
            "Exp-2 ctr-siRNA",
            "Exp-1 ERAP1-siRNA",
            "Exp-2 ERAP1-siRNA",
            "Accession",
        ]
    )
    ws_c.append(["MPLKHYLLL", "M", "P", "L", 7.42e7, 0, 1.39e8, 3.57e7, "Q8TF66|LRC15_HUMAN"])
    p_chen = tmp_path / "153410_2_supp_490789_q6zj38.xlsx"
    wb_c.save(p_chen)

    df_chen = parse_chen_2020_b51_erap1_workbook(p_chen)
    assert len(df_chen) == 4
    assert set(df_chen["mhc_allele_set"]) == {"HLA-B*51:01"}
    assert set(df_chen["cell_line_name"]) == {"HeLa.ABC-KO.B51"}
    assert set(df_chen["mhc_construct"]) == {"mhc_transfectant"}
    assert (df_chen["value_status"] == "zero_reported").sum() == 1
    assert df_chen.loc[0, "source_sha256"].startswith("db99fad6069de2a4")


def test_parse_stage4_tapasin_mzid_and_tapbpr_workbooks(tmp_path: Path):
    # 1. Kaur 2023 (PXD046825) mzid.gz + legend
    k_dir = tmp_path / "kaur"
    k_dir.mkdir()
    mzid_xml = """<MzIdentML xmlns="http://psidev.info/psi/pi/mzIdentML/1.1">
      <SequenceCollection>
        <DBSequence id="DB1" accession="P04439"/>
        <Peptide id="P1"><PeptideSequence>EEFGRAFSF</PeptideSequence></Peptide>
        <Peptide id="P2"><PeptideSequence>DECOYPEP</PeptideSequence></Peptide>
        <PeptideEvidence id="PE1" dBSequence_ref="DB1" isDecoy="false"/>
        <PeptideEvidence id="PE2" dBSequence_ref="DB1" isDecoy="true"/>
      </SequenceCollection>
      <DataCollection>
        <Inputs>
          <SpectraData id="SD1" location="file:/X/RUN_WT.mgf"/>
          <SpectraData id="SD2" location="file:/X/RUN_KO.mgf"/>
          <SpectraData id="SD3" location="file:/X/RUN_EXTRA.mgf"/>
        </Inputs>
        <AnalysisData>
          <SpectrumIdentificationList id="SIL1">
            <SpectrumIdentificationResult id="SIR1" spectraData_ref="SD1">
              <SpectrumIdentificationItem id="SII1" rank="1" passThreshold="true" chargeState="2" peptide_ref="P1">
                <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
                <cvParam name="PEAKS:peptideScore" value="40.0"/>
              </SpectrumIdentificationItem>
              <SpectrumIdentificationItem id="SII2" rank="1" passThreshold="true" chargeState="2" peptide_ref="P2">
                <PeptideEvidenceRef peptideEvidence_ref="PE2"/>
              </SpectrumIdentificationItem>
            </SpectrumIdentificationResult>
            <SpectrumIdentificationResult id="SIR2" spectraData_ref="SD2">
              <SpectrumIdentificationItem id="SII3" rank="1" passThreshold="true" chargeState="2" peptide_ref="P1">
                <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
              </SpectrumIdentificationItem>
            </SpectrumIdentificationResult>
            <SpectrumIdentificationResult id="SIR3" spectraData_ref="SD3">
              <SpectrumIdentificationItem id="SII4" rank="1" passThreshold="true" chargeState="2" peptide_ref="P1">
                <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
              </SpectrumIdentificationItem>
            </SpectrumIdentificationResult>
          </SpectrumIdentificationList>
        </AnalysisData>
      </DataCollection>
    </MzIdentML>"""
    with gzip.open(k_dir / "peptides_1_1_0.mzid.gz", "wb") as fh:
        fh.write(mzid_xml.encode("utf-8"))
    wb_leg = openpyxl.Workbook()
    ws1 = wb_leg.active
    assert ws1 is not None
    ws1.title = "B4405-WT vs. B4405-TPN-KO"
    ws1.append(["Title"])
    ws1.append(["B*44:05-WT (six runs)", "B*44:05-TPN-KO (six runs)"])
    ws1.append(["RUN_WT", "RUN_KO"])
    ws2 = wb_leg.create_sheet("Additional runs")
    ws2.append(["Excluded"])
    ws2.append(["B*44:05-WT", "B*44:05-TPN-KO"])
    ws2.append(["RUN_EXTRA", None])
    wb_leg.save(k_dir / "Legend_for_Identifiers_of_Mass_spectrometry_files.xlsx")

    df_k = ingest_quantitative_ms_dataset("kaur_2023_b44_tapasin", k_dir)
    assert len(df_k) == 3  # Decoy filtered out; WT, KO, EXTRA retained
    ko_k = df_k[df_k["condition_id"] == "lcl721_221_b4405_tpn_ko"].iloc[0]
    assert ko_k["excluded_processing_stages"] == "plc_tapasin_editing"
    assert ko_k["control_arm_id"] == "lcl721_221_b4405_wt"
    extra_k = df_k[df_k["run_id"] == "RUN_EXTRA"].iloc[0]
    assert extra_k["eligibility_status"] == "excluded_batch_per_author_legend"

    # 2. PXD054743 721.220 B44 tapasin focusing
    p_dir = tmp_path / "pxd054743"
    p_dir.mkdir()
    mzid2 = mzid_xml.replace("RUN_WT.mgf", "20150621_Pat_220B4405tsn_pool_1.mgf").replace(
        "RUN_KO.mgf", "20150629_Pat_220B4405W147A_pool_1.mgf"
    )
    with gzip.open(p_dir / "B44_peptides_1_1_0.mzid.gz", "wb") as fh:
        fh.write(mzid2.encode("utf-8"))
    df_p = ingest_quantitative_ms_dataset("pxd054743_b44_tapasin_focusing", p_dir)
    assert len(df_p) == 2
    assert set(df_p["instrument"]) == {"TripleTOF 5600+"}
    assert set(df_p["ms1_resolution_tier"]) == {"medium_res"}
    w147a = df_p[df_p["condition_id"] == "lcl721_220_b4405_w147a_tpn_null"].iloc[0]
    assert w147a["excluded_processing_stages"] == "plc_tapasin_editing"

    # 3. Aflalo 2025 HeLaM B44 TAPBPR WT vs KD
    wb_af = openpyxl.Workbook()
    ws_af = wb_af.active
    assert ws_af is not None
    ws_af.title = "Sheet1"
    ws_af.append(
        [
            " ",
            "# PSMs",
            "Protein Group Accessions",
            "Modifications",
            "Area",
            "q-Value",
            "XCorr",
            "Cell line/Condition",
        ]
    )
    ws_af.append(["KENVKDYYQKW", 20, "P09234", None, 3.4e7, 0.0, 5.4, "B4402 wt"])
    ws_af.append(["KENVKDYYQKW", 8, "P09234", None, 1.1e7, 0.001, 4.9, "B4402 KD"])
    p_af = tmp_path / "Table1.xlsx"
    wb_af.save(p_af)
    df_af = parse_aflalo_2025_b44_tapbpr_workbook(p_af)
    assert len(df_af) == 2
    assert set(df_af["mhc_allele_set"]) == {"HLA-B*44:02"}
    assert df_af.loc[1, "perturbation_mode"] == "knockdown"
    assert df_af.loc[1, "control_arm_id"] == "helam_b4402_tapbpr_wt"

    # 4. Altenburg 2026 Mouse B16 & MC-38 TAPBPR KD/KO
    wb_al = openpyxl.Workbook()
    ws_b16 = wb_al.active
    assert ws_b16 is not None
    ws_b16.title = "B16"
    ws_b16.append(
        [
            "A6",
            "Sequence",
            "Sequence (m to M)",
            "# PSMs",
            "Protein Group Accessions",
            "Modifications",
            "Area",
            "q-Value",
            "Charge",
            "Cell line/Condition",
            "Replicate",
        ]
    )
    ws_b16.append(
        ["High", "RNYEYLIRL", "RNYEYLIRL", 12, "Q9BQ70", None, 1.0e9, 0.0, 2, "B16_WT_DBKO", "Rep1"]
    )
    ws_mc = wb_al.create_sheet("MC-38")
    ws_mc.append(
        [
            "sequence",
            "# PSMs",
            "Protein Group Accessions",
            "Modifications",
            "Area",
            "q-Value",
            "Cell line/Condition",
        ]
    )
    ws_mc.append(["RNYEYLIRL", 5, "Q8R3L2", None, 4.1e7, 0.0, "MC38_CL3_KB"])
    p_al = tmp_path / "Table1_mouse.xlsx"
    wb_al.save(p_al)
    df_al = parse_altenburg_2026_mouse_tapbpr_workbook(p_al)
    assert len(df_al) == 2
    assert set(df_al["mhc_allele_set"]) == {"H2-K*b"}
    mc_row = df_al[df_al["cell_line_name"] == "MC38"].iloc[0]
    assert mc_row["excluded_processing_stages"] == "tapbpr_editing"
    assert mc_row["control_arm_id"] == "mc38_kb_tapbpr_wt"


def test_parse_alvaro_benito_2018_hla_dm_tables(tmp_path: Path):
    wb3 = openpyxl.Workbook()
    ws3 = wb3.active
    assert ws3 is not None
    ws3.append(["Table S3"])
    ws3.append(["Core Epitope", "Proteins", "DMhigh_A_01", "DMlow_A_01", "DRonly_A_01"])
    ws3.append(["*LMQALPMGALPQ", "P04233", 0.0, 2.5, 12.3])
    ws3.append(["LPLVVEDKVEGYKKT", "P36578", 0.14, 0.03, 0.0])
    ws3.append(["Relative abundances footnote text", None, None, None, None])
    wb3.save(tmp_path / "table_3.xlsx")

    wb4 = openpyxl.Workbook()
    ws4 = wb4.active
    assert ws4 is not None
    ws4.append(["Table S4"])
    ws4.append(
        [
            "Condition",
            "Peptide Sequence",
            "- Log (P)",
            "Log2 Fold difference",
            "Proteins",
            "Leading razor protein",
        ]
    )
    ws4.append(["DML", "KPVSKMRMATPLLMQALP", 6.3, -9.68, "P04233", "P04233"])
    ws4.append(["DMH", "SIQVDGKTIKAQ", 4.0, 5.07, "Q12345", "Q12345"])
    wb4.save(tmp_path / "table_4.xlsx")

    df = parse_alvaro_benito_2018_hla_dm_tables(tmp_path)
    assert len(df) == 8  # 2x3 Table S3 + 2 Table S4
    assert set(df["mhc_class"]) == {"II"}
    assert set(df["mhc_allele_set"]) == {"HLA-DRB1*03:01"}
    assert set(df["instrument"]) == {"Orbitrap Velos"}
    assert set(df["ip_antibody"]) == {"L243"}
    null_rows = df[df["condition_id"] == "t2_dr3_dm_null"]
    assert all("hla_dm_do_editing" in s for s in null_rows["excluded_processing_stages"])
    clip = df[df["peptide"] == "KPVSKMRMATPLLMQALP"].iloc[0]
    assert clip["log2_fc_vs_control"] == pytest.approx(-9.68)
    assert clip["adj_pvalue"] == pytest.approx(10.0 ** (-6.3))
    assert clip["source_sha256"].startswith("757508e2641eaf72")


def test_parse_olsson_2022_dodm_ratio_workbook(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws_id = wb.active
    assert ws_id is not None
    ws_id.title = "Supp_data_MHC_peptides"
    ws_id.append(
        [
            "Sample ID",
            "Peptide",
            "Proteins",
            "SpecID",
            "Scanf",
            "Xcorr",
            "10lgP",
            "ALC",
            "Q_value",
            "PEP_sore",
            "Peptide",
        ]
    )
    ws_id.append(
        [
            "T2DR4_1",
            "LPKPPKPVSKM[+15.99]RMATPLLMQA",
            "P04233",
            "S1",
            "100",
            3.2,
            45.0,
            95.0,
            0.001,
            0.002,
            "R.LPKPPKPVSKM[+15.99]RMATPLLMQA.L",
        ]
    )

    ws_q = wb.create_sheet("Supp_data_MHC_quant")
    ws_q.append(
        [
            "Accession",
            "Proteins",
            "Peptide",
            "DR4_rep1_1",
            "DR4DM_rep1_1",
            "DR4DMDO+_rep1_1",
            "DR4DMDO+++_rep1_1",
            "DOKO_rep1_1",
        ]
    )
    ws_q.append(
        [
            "P04233",
            "CD74_HUMAN",
            "LPKPPKPVSKM[+15.99]RMATPLLMQA",
            1.5e7,
            2.0e5,
            8.0e5,
            5.0e6,
            None,
        ]
    )
    ws_q.append(["P12345", "TEST_HUMAN", "APQEVTYTQLIG", None, 4.2e6, 3.1e6, 1.0e6, 3.8e6])
    p = tmp_path / "PMC10329146_mmc4.xlsx"
    wb.save(p)

    df = parse_olsson_2022_dodm_ratio_workbook(p)
    assert len(df) == 10
    validate_quantitative_ms_frame(df)
    assert set(df["mhc_class"]) == {"II"}
    assert set(df["mhc_allele_set"]) == {"HLA-DRA*01:01/DRB1*04:01"}
    assert set(df["instrument"]) == {"LTQ Orbitrap Elite"}
    assert set(df["ip_antibody"]) == {"L243"}
    assert set(df["ms_id_evidence"]) == {"unreported"}
    assert all(s.startswith("1b0b735fe1d54006") for s in df["source_sha256"])

    dr4 = df[df["condition_id"] == "t2_dr4_no_dm_do"]
    assert all("hla_dm_do_editing" in s for s in dr4["excluded_processing_stages"])

    doko = df[df["condition_id"] == "t2_dr4_dm_doko_from_2d7"]
    assert set(doko["contrast_group_id"]) == {"olsson_2022_t2dr4_2d7_doko"}
    assert set(doko["control_arm_id"]) == {"t2_dr4_dm_do_high"}
    assert set(doko["perturbation_mode"]) == {"knockout"}

    clip_doko = doko[doko["peptide"] == "LPKPPKPVSKMRMATPLLMQA"].iloc[0]
    assert clip_doko["value_status"] == "missing"
    assert pd.isna(clip_doko["quantitative_value"])
    assert clip_doko["peptide_modifications_raw"] == "LPKPPKPVSKM[+15.99]RMATPLLMQA"


def test_parse_bergseng_2015_dq_workbook(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Bergseng 2015 Table S3"])
    ws.append(
        [
            "Peptide number",
            "Sequence",
            "Length",
            "Mass",
            "Proteins",
            "Leading razor protein",
            "Unique (Groups)",
            "Unique (Proteins)",
            "Charges",
            "PEP",
            "Score",
            "Reverse",
            "Contaminant",
            "Ion peak volume P9088_1a",
            "Ion peak volume RN_1a",
        ]
    )
    ws.append(
        [
            1,
            "DLPKPPKPVSKMRMA",
            15,
            1695.9,
            "P04233",
            "P04233",
            "yes",
            "yes",
            "2;3",
            0.001,
            120.0,
            None,
            None,
            2.5e8,
            0.0,
        ]
    )
    ws.append(
        [
            2,
            "APQEVTYTQLIG",
            12,
            1304.7,
            "P12345",
            "P12345",
            "yes",
            "yes",
            "2",
            0.25,
            40.0,
            None,
            None,
            None,
            1.2e7,
        ]
    )
    p = tmp_path / "251_2014_819_MOESM3_ESM.xlsx"
    wb.save(p)

    df = parse_bergseng_2015_dq_workbook(p)
    assert len(df) == 4
    validate_quantitative_ms_frame(df)
    assert set(df["mhc_class"]) == {"II"}
    assert set(df["instrument"]) == {"Q Exactive"}
    assert set(df["ip_antibody"]) == {"SPV-L3"}
    assert set(df["ms_id_evidence"]) == {"unreported"}
    assert all(s.startswith("30d6206813788ffd") for s in df["source_sha256"])

    p9088_obs = df[(df["run_id"] == "P9088_1a") & (df["peptide"] == "DLPKPPKPVSKMRMA")].iloc[0]
    assert p9088_obs["mhc_allele_set"] == "HLA-DQA1*05:01/DQB1*02:01"
    assert p9088_obs["cell_line_name"] == "9088 PF04015"
    assert p9088_obs["value_status"] == "observed"
    assert p9088_obs["eligibility_status"] == "admitted"

    rn_zero = df[(df["run_id"] == "RN_1a") & (df["peptide"] == "DLPKPPKPVSKMRMA")].iloc[0]
    assert rn_zero["mhc_allele_set"] == ""
    assert rn_zero["value_status"] == "zero_reported"
    assert rn_zero["eligibility_status"] == "unresolved_header_alias"

    high_pep = df[(df["run_id"] == "P9088_1a") & (df["peptide"] == "APQEVTYTQLIG")].iloc[0]
    assert high_pep["value_status"] == "missing"
    assert high_pep["eligibility_status"] == "exceeds_methods_pep_0_1"


def test_parse_wolf_levy_2018_and_goldberg_2025_mapp(tmp_path: Path):
    import io
    import zipfile

    # 1. Wolf-Levy 2018 MAPP: unimputed Log10 cols C/D only (imputed cols E/F excluded)
    wb_wl = openpyxl.Workbook()
    ws_wl = wb_wl.active
    assert ws_wl is not None
    ws_wl.append(["Supplementary Data 2"])
    ws_wl.append([None, None, "Log10 Transformed", None, "Imputed", None])
    ws_wl.append(
        [
            "Sequence",
            "Gene names",
            "Median IntensityUT",
            "Median IntensityTNF+IFN",
            "Median IntensityUT",
            "Median IntensityTNF+IFN",
        ]
    )
    ws_wl.append([None, None, "(n = 1)", "(n = 2)", None, None])
    ws_wl.append(["AAAAAAGSGTPRE", "POLE4", 6.8, 7.2, 6.8, 7.2])
    ws_wl.append(["SIINFEKLAA", "TEST1", None, 6.5, 5.1, 6.5])
    p_wl = tmp_path / "41587_2018_BFnbt4279_MOESM10_ESM.xlsx"
    wb_wl.save(p_wl)

    df_wl = parse_wolf_levy_2018_mapp_workbook(p_wl)
    assert len(df_wl) == 4
    validate_quantitative_ms_frame(df_wl)
    assert set(df_wl["processing_pathway"]) == {"intracellular_proteasome_mapp"}
    assert set(df_wl["extraction_method"]) == {"proteasome_mapp_ip"}
    assert set(df_wl["measured_pool"]) == {"proteasome_associated_peptides"}
    assert set(df_wl["included_processing_stages"]) == {"ms_detection;proteasome"}
    assert all(
        "tap_transport" in s and "mhc_binding" in s for s in df_wl["excluded_processing_stages"]
    )
    ut_miss = df_wl[
        (df_wl["peptide"] == "SIINFEKLAA") & (df_wl["condition_id"] == "hek293_mapp_ut")
    ].iloc[0]
    assert ut_miss["value_status"] == "missing"
    assert pd.isna(ut_miss["quantitative_value"])  # must NOT use imputed 5.1 from col E!
    assert ut_miss["source_sha256"].startswith("22ca91a68f772042")

    # 2. Goldberg 2025 MAPP zip: Table 5 MAPP_peptidomics with per-run By MS/MS vs By matching
    wb_gb = openpyxl.Workbook()
    ws_gb = wb_gb.active
    assert ws_gb is not None
    ws_gb.title = "MAPP_peptidomics"
    ws_gb.append(
        [
            "Sequence",
            "Leading razor protein",
            "Gene names",
            "Start position",
            "End position",
            "Charges",
            "Identification type 5424_A549AMP30_Ctrl_1",
            "Identification type 5426_A549AMP30_Infect_1",
            "Intensity 5424_A549AMP30_Ctrl_1",
            "Intensity 5426_A549AMP30_Infect_1",
        ]
    )
    ws_gb.append(
        [
            "AAAAAAGSGTPRE",
            "Q9NR33",
            "POLE4",
            2,
            14,
            "2",
            "By MS/MS",
            "By matching",
            5126000,
            6833700,
        ]
    )
    ws_gb.append(["AAAAAGTATSQR", "Q9Y2Z0", "SUGT1", 2, 13, "2", None, "By MS/MS", 0, 1950000])
    buf = io.BytesIO()
    wb_gb.save(buf)
    p_zip = tmp_path / "41586_2025_8615_MOESM5_ESM.zip"
    with zipfile.ZipFile(p_zip, "w") as zf:
        zf.writestr("2024-04-08499C-s5/Supplementary Table 5 - proteomics.xlsx", buf.getvalue())

    df_gb = parse_goldberg_2025_mapp_zip(p_zip)
    assert len(df_gb) == 4
    validate_quantitative_ms_frame(df_gb)
    assert set(df_gb["processing_pathway"]) == {"intracellular_proteasome_mapp"}
    assert set(df_gb["instrument"]) == {"Orbitrap Exploris 480"}
    assert set(df_gb["cell_line_name"]) == {"A549"}
    inf1 = df_gb[
        (df_gb["peptide"] == "AAAAAAGSGTPRE") & (df_gb["condition_id"] == "a549_mapp_infect_1h")
    ].iloc[0]
    assert inf1["ms_id_evidence"] == "match_between_runs"
    assert inf1["control_arm_id"] == "a549_mapp_ctrl_1h"
    assert "pos=2-14" in inf1["source_locator"]
    assert inf1["source_sha256"].startswith("4de056f094c34e1c")
    ctrl_z = df_gb[
        (df_gb["peptide"] == "AAAAAGTATSQR") & (df_gb["condition_id"] == "a549_mapp_ctrl_1h")
    ].iloc[0]
    assert ctrl_z["value_status"] == "zero_reported"


def test_parse_wolf_levy_2018_controlled_mapp_tables(tmp_path: Path):
    # 1. PXD009508 epoxomicin proteasome inhibition (alpha6 vs iso/gap controls)
    ep_dir = tmp_path / "epoxo"
    ep_dir.mkdir()
    p_ep = ep_dir / "peptides.txt"
    p_ep.write_text(
        "\t".join(
            [
                "Sequence",
                "Leading razor protein",
                "Start position",
                "End position",
                "Charges",
                "Reverse",
                "Potential contaminant",
                "Identification type 1511_7181-300a_alpha6-ut_1",
                "Identification type 1514_7181-300a_alpha6-epoxo_1",
                "Identification type 1517_7181-300a_iso-ut_1",
                "Intensity 1511_7181-300a_alpha6-ut_1",
                "Intensity 1514_7181-300a_alpha6-epoxo_1",
                "Intensity 1517_7181-300a_iso-ut_1",
            ]
        )
        + "\n"
        + "\t".join(
            [
                "AAAAAAGSGTPRE",
                "Q9NR33",
                "2",
                "14",
                "2",
                "",
                "",
                "By MS/MS",
                "By matching",
                "",
                "5000000",
                "1200000",
                "0",
            ]
        )
        + "\n"
        + "\t".join(
            [
                "REVDECOYSEQ",
                "REV__P00001",
                "1",
                "11",
                "2",
                "+",
                "",
                "By MS/MS",
                "",
                "",
                "90000",
                "0",
                "0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    df_ep = parse_wolf_levy_2018_controlled_mapp_table(
        p_ep, dataset_id="wolf_levy_2018_mapp_epoxomicin"
    )
    assert len(df_ep) == 6
    validate_quantitative_ms_frame(df_ep)
    assert set(df_ep["processing_pathway"]) == {"intracellular_proteasome_mapp"}
    ep_row = df_ep[
        (df_ep["peptide"] == "AAAAAAGSGTPRE")
        & (df_ep["condition_id"] == "hek293_mapp_alpha6_epoxo")
    ].iloc[0]
    assert ep_row["inhibitor_compound"] == "epoxomicin"
    assert ep_row["inhibitor_concentration_um"] == pytest.approx(1.0)
    assert ep_row["control_arm_id"] == "hek293_mapp_alpha6_ut"
    assert ep_row["ms_id_evidence"] == "match_between_runs"
    assert ep_row["measured_pool"] == "proteasome_associated_peptides"
    assert ep_row["source_sha256"].startswith("fd2511e14c037e9f")

    iso_row = df_ep[
        (df_ep["peptide"] == "AAAAAAGSGTPRE") & (df_ep["condition_id"] == "hek293_mapp_iso_ut")
    ].iloc[0]
    assert iso_row["measured_pool"] == "mapp_capture_control"
    assert iso_row["eligibility_status"] == "capture_control_iso"

    rev_row = df_ep[df_ep["peptide"] == "REVDECOYSEQ"].iloc[0]
    assert rev_row["eligibility_status"] == "reverse_decoy_flagged"

    # 2. PXD007263 cytokine stimulation time course (0h, 1h, 2h, 6h)
    tc_dir = tmp_path / "tc"
    tc_dir.mkdir()
    p_tc = tc_dir / "peptides.txt"
    p_tc.write_text(
        "\t".join(
            [
                "Sequence",
                "Leading razor protein",
                "Charges",
                "Reverse",
                "Potential contaminant",
                "Identification type 667_TNF-TP-0-6_0_1",
                "Identification type 670_TNF-TP-0-6_6_1",
                "Intensity 667_TNF-TP-0-6_0_1",
                "Intensity 670_TNF-TP-0-6_6_1",
            ]
        )
        + "\n"
        + "\t".join(
            ["SIINFEKLAA", "P12345", "2", "", "", "By MS/MS", "By MS/MS", "100000", "900000"]
        )
        + "\n",
        encoding="utf-8",
    )
    df_tc = parse_wolf_levy_2018_controlled_mapp_table(
        p_tc, dataset_id="wolf_levy_2018_mapp_cytokine_timecourse"
    )
    assert len(df_tc) == 2
    validate_quantitative_ms_frame(df_tc)
    t6 = df_tc[df_tc["condition_id"] == "hek293_mapp_tnf_6h"].iloc[0]
    assert t6["control_arm_id"] == "hek293_mapp_tnf_0h"
    assert t6["perturbation_mode"] == "cytokine"
    assert t6["ms_id_evidence"] == "msms"
    assert t6["source_sha256"].startswith("86b71a2d90f91ce1")


def test_contract_ref_assets_populate_source_url_and_sha256():
    """Studies pinned via package_contract_ref (Nanaware 2024, Stopfer 2020/2021) must populate 100% URL & SHA-256."""
    cases = (
        (
            "nanaware_2024_lymph_dc",
            38848214,
            "NIHMS2005243-supplement-7.xlsx",
            "APQEVTYTQLIG",
            "area",
            "peak_area",
        ),
        (
            "stopfer_2020_hipmhc_tmt",
            32488085,
            "41467_2020_16588_MOESM5_ESM.xlsx",
            "SIINFEKL",
            "tmt_intensity",
            "tmt_reporter_intensity",
        ),
        (
            "stopfer_2021_surequant_isomhc",
            34497125,
            "SKMEL5_Transitions_DMSO_MEKi.xlsx",
            "ALDGGNKHFL",
            "area",
            "peak_area",
        ),
    )
    for ds_id, pmid, src_file, pep, q_kind, unit in cases:
        df = normalize_quantitative_table(
            pd.DataFrame(
                [
                    {
                        "measurement_id": f"{ds_id}:1",
                        "pmid": pmid,
                        "source_file": src_file,
                        "peptide": pep,
                        "quantitative_value": 1000.0,
                        "value_status": "observed",
                        "measurement_unit": unit,
                        "quantity_kind": q_kind,
                        "quantity_scale": "raw",
                        "organism_name": "Homo sapiens",
                    }
                ]
            ),
            dataset_id=ds_id,
            source_file=src_file,
            value_col="quantitative_value",
        )
        assert df["source_url"].iloc[0] != "", ds_id
        assert df["source_sha256"].iloc[0] != "", ds_id


def test_nanaware_and_hap1_pool_and_b2m_control_semantics_817_726(tmp_path: Path):
    """#817 & #726: Nanaware human native lymph = biofluid_native (no MHC-I IP);
    mouse DC = canonical H2-IAb; HAP1 non-B2M = semicolon alleles, B2M-KO = empty background."""
    # 1. Nanaware 2024: extracellular native lymph vs mouse DC MHC-II
    nana_dir = tmp_path / "nanaware_lymph"
    nana_dir.mkdir()
    pd.DataFrame(
        [
            {
                "context_id": "nanaware2024:human_native",
                "organism_name": "Homo sapiens",
                "mhc_class": "",
                "mhc_genotype": "",
                "measured_pool": "native_extracellular_lymph_peptides",
                "normalization_policy": "unqualified_area",
            },
            {
                "context_id": "nanaware2024:dc_cervical",
                "organism_name": "Mus musculus",
                "mhc_class": "II",
                "mhc_genotype": "H-2-IAb_capture_context_not_peptide_specific_restriction",
                "measured_pool": "MHC_II_immunoaffinity_eluted_peptides",
                "normalization_policy": "unqualified_area",
            },
        ]
    ).to_parquet(nana_dir / "contexts.parquet", index=False)
    pd.DataFrame(
        [
            {"sample_id": "s_hum", "sample_label_raw": "Lymph_1", "biological_replicate_raw": "1"},
            {"sample_id": "s_dc", "sample_label_raw": "CervDC_1", "biological_replicate_raw": "1"},
        ]
    ).to_parquet(nana_dir / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "source_record_id": "r_hum",
                "source_file": "NIHMS2005243-supplement-9.xlsx",
                "source_locator": "S6a:2",
            },
            {
                "source_record_id": "r_dc",
                "source_file": "NIHMS2005243-supplement-7.xlsx",
                "source_locator": "S4e:2",
            },
        ]
    ).to_parquet(nana_dir / "source_records.parquet", index=False)
    pd.DataFrame(
        [
            {"observation_id": "o_hum", "peptide_modifications_raw": "", "charge_raw": "2"},
            {"observation_id": "o_dc", "peptide_modifications_raw": "", "charge_raw": "2"},
        ]
    ).to_parquet(nana_dir / "observations.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "m_hum",
                "sample_id": "s_hum",
                "context_id": "nanaware2024:human_native",
                "observation_id": "o_hum",
                "source_record_id": "r_hum",
                "peptide_sequence": "SIINFEKL",
                "parent_label_raw": "P02768",
                "quantity_kind": "area",
                "quantitative_value": 5000.0,
                "quantitative_raw": "5000",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
            },
            {
                "measurement_id": "m_dc",
                "sample_id": "s_dc",
                "context_id": "nanaware2024:dc_cervical",
                "observation_id": "o_dc",
                "source_record_id": "r_dc",
                "peptide_sequence": "ASFEAQGALANIAVDKA",
                "parent_label_raw": "P01901",
                "quantity_kind": "area",
                "quantitative_value": 12000.0,
                "quantitative_raw": "12000",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
            },
        ]
    ).to_parquet(nana_dir / "quantities.parquet", index=False)

    nana_df = normalize_nanaware_lymph_package(nana_dir).set_index("condition_id")
    hum = nana_df.loc["nanaware2024:human_native"]
    assert hum["extraction_method"] == "biofluid_native"
    assert hum["processing_pathway"] == "bulk_proteome"
    assert hum["mhc_construct"] == "none"
    assert hum["included_processing_stages"] == "ms_detection"
    assert hum["mhc_allele_set"] == ""
    assert hum["source_organism"] == "Homo sapiens"

    dc = nana_df.loc["nanaware2024:dc_cervical"]
    assert dc["extraction_method"] == "whole_cell_ip"
    assert dc["mhc_class"] == "II"
    assert dc["mhc_allele_set"] == "H2-AA*b/AB*b"
    assert dc["source_organism"] == "Mus musculus"
    assert dc["perturbation_target"] == "FLT3LG"

    # 2. HAP1: semicolon-delimited alleles on WT/KO, empty mhc_allele_set on B2M-KO & bulk
    hap1_dir = tmp_path / "hap1"
    hap1_dir.mkdir()
    pd.DataFrame(
        [
            {
                "context_id": "wt_elut",
                "condition_id": "hap1_wildtype",
                "control_condition_id": "",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_genotype": "HLA-A*02:01 HLA-B*40:01 HLA-C*03:04",
                "measured_pool": "hla_class_i_elution",
                "normalization_policy": "median_normalized",
            },
            {
                "context_id": "b2m_elut",
                "condition_id": "hap1_b2m_ko",
                "control_condition_id": "hap1_wildtype",
                "organism_name": "Homo sapiens",
                "mhc_class": "I",
                "mhc_genotype": "HLA-A*02:01 HLA-B*40:01 HLA-C*03:04",
                "measured_pool": "hla_class_i_elution",
                "normalization_policy": "median_normalized",
            },
        ]
    ).to_parquet(hap1_dir / "contexts.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "s_wt",
                "condition_id": "hap1_wildtype",
                "sample_label_raw": "WT_1",
                "biological_replicate_raw": "1",
            },
            {
                "sample_id": "s_b2m",
                "condition_id": "hap1_b2m_ko",
                "sample_label_raw": "B2M_1",
                "biological_replicate_raw": "1",
            },
        ]
    ).to_parquet(hap1_dir / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "m_wt",
                "sample_id": "s_wt",
                "context_id": "wt_elut",
                "source_record_id": "r1",
                "peptide_sequence": "GILGFVFTL",
                "parent_label_raw": "P03485",
                "quantity_kind": "intensity",
                "quantitative_value": 100.0,
                "quantitative_raw": "100",
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "normalized",
            },
            {
                "measurement_id": "m_b2m",
                "sample_id": "s_b2m",
                "context_id": "b2m_elut",
                "source_record_id": "r2",
                "peptide_sequence": "GILGFVFTL",
                "parent_label_raw": "P03485",
                "quantity_kind": "intensity",
                "quantitative_value": 5.0,
                "quantitative_raw": "5",
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "normalized",
            },
        ]
    ).to_parquet(hap1_dir / "quantities.parquet", index=False)

    hap1_df = normalize_hap1_quantitative_package(hap1_dir).set_index("condition_id")
    assert hap1_df.loc["hap1_wildtype", "mhc_allele_set"] == "HLA-A*02:01;HLA-B*40:01;HLA-C*03:04"
    assert hap1_df.loc["hap1_b2m_ko", "mhc_allele_set"] == ""
    assert hap1_df.loc["hap1_b2m_ko", "mhc_construct"] == "none"


def test_shotgun_ms_schema_v4_columns_roundtrip_and_validators(tmp_path: Path):
    assert SCHEMA_VERSION == 7
    shotgun_cols = {
        "ms_sample_id",
        "quantification_level",
        "is_imputed",
        "is_match_between_runs",
        "n_supporting_psms",
        "identification_qvalue",
        "retention_time_min",
        "ion_mobility_inv_k0",
    }
    assert shotgun_cols <= set(QUANTITATIVE_MS_COLUMNS)

    empty = empty_quantitative_ms_frame()
    assert str(empty["is_imputed"].dtype) == "boolean"
    assert str(empty["is_match_between_runs"].dtype) == "boolean"
    assert str(empty["n_supporting_psms"].dtype) == "Int64"
    assert str(empty["identification_qvalue"].dtype) == "float64"

    raw = pd.DataFrame(
        [
            {
                "sample_id": "jy_rep1",
                "sample_label": "JY_WT_1",
                "condition_id": "jy_wt",
                "peptide": "GILGFVFTL",
                "value": 125000.0,
                "quantification_level": "precursor",
                "is_imputed": False,
                "is_match_between_runs": True,
                "n_supporting_psms": 7,
                "identification_qvalue": 0.004,
                "retention_time_min": 42.3,
                "ion_mobility_inv_k0": 0.89,
            },
            {
                "sample_id": "jy_rep1",
                "sample_label": "JY_WT_1",
                "condition_id": "jy_wt",
                "peptide": "NLVPMVATV",
                "value": 12.5,
                "quantification_level": "peptide",
                "is_imputed": True,
                "is_match_between_runs": pd.NA,
                "n_supporting_psms": pd.NA,
                "identification_qvalue": float("nan"),
                "retention_time_min": float("nan"),
                "ion_mobility_inv_k0": float("nan"),
            },
        ]
    )
    frame = normalize_quantitative_table(
        raw,
        dataset_id="synthetic_pasef",
        pmid=38480730,
        mhc_class="I",
        quantification_method="DDA_PASEF_MS1",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
        quantity_scale="raw",
        value_col="value",
        sample_id_col="sample_id",
        sample_label_col="sample_label",
        condition_id_col="condition_id",
    )
    # Assign explicit #1154 columns and verify Parquet roundtrip + filtering.
    frame["quantification_level"] = pd.Series(["precursor", "peptide"], dtype="string")
    frame["is_imputed"] = pd.Series([False, True], dtype="boolean")
    frame["is_match_between_runs"] = pd.Series([True, pd.NA], dtype="boolean")
    frame["n_supporting_psms"] = pd.Series([7, pd.NA], dtype="Int64")
    frame["identification_qvalue"] = pd.Series([0.004, float("nan")], dtype="float64")
    frame["retention_time_min"] = pd.Series([42.3, float("nan")], dtype="float64")
    frame["ion_mobility_inv_k0"] = pd.Series([0.89, float("nan")], dtype="float64")
    frame["ms_sample_id"] = pd.Series(
        ["pmid38480730:abc123", "pmid38480730:abc123"], dtype="string"
    )
    validate_quantitative_ms_frame(frame)

    out_pq = tmp_path / "qms_v4.parquet"
    meta = write_quantitative_ms_parquet(frame, out_pq)
    assert meta["schema_version"] == 7
    assert meta["n_imputed_rows"] == 1
    assert meta["n_mbr_rows"] == 1
    assert meta["n_linked_ms_sample_rows"] == 2
    assert meta["counts_by_quantification_level"] == {"peptide": 1, "precursor": 1}

    loaded = load_quantitative_ms(out_pq)
    assert len(loaded) == 2
    assert bool(loaded.loc[loaded["peptide"] == "GILGFVFTL", "is_imputed"].iloc[0]) is False
    assert bool(loaded.loc[loaded["peptide"] == "NLVPMVATV", "is_imputed"].iloc[0]) is True
    assert pd.isna(loaded.loc[loaded["peptide"] == "NLVPMVATV", "is_match_between_runs"].iloc[0])
    assert int(loaded.loc[loaded["peptide"] == "GILGFVFTL", "n_supporting_psms"].iloc[0]) == 7

    no_imp = load_quantitative_ms(out_pq, exclude_imputed=True)
    assert list(no_imp["peptide"]) == ["GILGFVFTL"]
    prec_only = load_quantitative_ms(out_pq, quantification_level="precursor")
    assert list(prec_only["peptide"]) == ["GILGFVFTL"]

    # Legacy v3 Parquet without #1154 columns loads cleanly with safe nullable defaults.
    v3_pq = tmp_path / "qms_v3_legacy.parquet"
    loaded.drop(columns=sorted(shotgun_cols)).to_parquet(v3_pq, index=False)
    from_v3 = load_quantitative_ms(v3_pq, verify_sha256=False)
    assert shotgun_cols <= set(from_v3.columns)
    assert (from_v3["quantification_level"] == "unknown").all()
    assert from_v3["is_imputed"].isna().all()
    assert from_v3["is_match_between_runs"].isna().all()

    # Validator rejections
    bad_ql = loaded.copy()
    bad_ql.loc[0, "quantification_level"] = "invalid_level"
    with pytest.raises(ValueError, match="quantification_level"):
        validate_quantitative_ms_frame(bad_ql)

    bad_psm = loaded.copy()
    bad_psm.loc[0, "n_supporting_psms"] = -1
    with pytest.raises(ValueError, match="n_supporting_psms"):
        validate_quantitative_ms_frame(bad_psm)

    bad_qval = loaded.copy()
    bad_qval.loc[0, "identification_qvalue"] = 1.2
    with pytest.raises(ValueError, match="identification_qvalue"):
        validate_quantitative_ms_frame(bad_qval)

    bad_rt = loaded.copy()
    bad_rt.loc[0, "retention_time_min"] = -0.5
    with pytest.raises(ValueError, match="retention_time_min"):
        validate_quantitative_ms_frame(bad_rt)

    bad_im = loaded.copy()
    bad_im.loc[0, "ion_mobility_inv_k0"] = 0.0
    with pytest.raises(ValueError, match="ion_mobility_inv_k0"):
        validate_quantitative_ms_frame(bad_im)

    bad_imp = loaded.copy()
    bad_imp.loc[1, "value_status"] = "missing"
    bad_imp.loc[1, "quantitative_value"] = float("nan")
    bad_imp.loc[1, "is_imputed"] = True
    with pytest.raises(ValueError, match="is_imputed=True"):
        validate_quantitative_ms_frame(bad_imp)

    assert "protein_group" in QUANTIFICATION_LEVEL_VALUES


def test_resolve_quantitative_ms_sample_links_unique_only_and_skips_bulk():
    samples = pd.DataFrame(
        [
            {
                "sample_id": "pmid40113210:wt",
                "pmid": 40113210,
                "mhc_class": "I",
                "condition_id": "hap1_wildtype",
                "attributed_sample_label": "",
                "sample_label": "HAP1 wildtype",
            },
            {
                "sample_id": "pmid33025005:dp10a",
                "pmid": 33025005,
                "mhc_class": "II",
                "condition_id": "dp10_a",
                "attributed_sample_label": "DP10_A",
                "sample_label": "DP10_A",
            },
            # Ambiguous condition (two samples share same pmid+class+condition_id)
            {
                "sample_id": "pmid25502872:s1",
                "pmid": 25502872,
                "mhc_class": "II",
                "condition_id": "ebv_pool",
                "attributed_sample_label": "",
                "sample_label": "EBV pool",
            },
            {
                "sample_id": "pmid25502872:s2",
                "pmid": 25502872,
                "mhc_class": "II",
                "condition_id": "ebv_pool",
                "attributed_sample_label": "",
                "sample_label": "EBV pool",
            },
        ]
    )
    qms = pd.DataFrame(
        [
            # 1. Exact condition_id match -> linked
            {
                "pmid": 40113210,
                "mhc_class": "I",
                "measured_pool": "hla_class_i_elution",
                "condition_id": "hap1_wildtype",
                "sample_label": "WT_1",
            },
            # 2. Bulk proteomics -> never linked
            {
                "pmid": 40113210,
                "mhc_class": "",
                "measured_pool": "matched_bulk_proteomics",
                "condition_id": "hap1_wildtype",
                "sample_label": "WT_bulk",
            },
            # 3. Exact attributed_sample_label match (case-insensitive) -> linked
            {
                "pmid": 33025005,
                "mhc_class": "II",
                "measured_pool": "hla_class_ii_elution",
                "condition_id": "",
                "sample_label": "dp10_a",
            },
            # 4. Ambiguous condition_id -> stays unlinked ("")
            {
                "pmid": 25502872,
                "mhc_class": "II",
                "measured_pool": "hla_class_ii_elution",
                "condition_id": "ebv_pool",
                "sample_label": "EBV pool",
            },
        ]
    )
    links = resolve_quantitative_ms_sample_links(qms, samples).tolist()
    assert links == ["pmid40113210:wt", "", "pmid33025005:dp10a", ""]


def test_wave1_shotgun_ms_supplements_and_wave2_audit_registry(tmp_path: Path):
    import zipfile

    registry = load_quantitative_ms_registry()
    for ds_id in (
        "meurer_2021_dp_dm",
        "nielsen_2018_bola_class1",
        "motz_2022_pig_sla_class1",
        "gomez_zepeda_2024_pasef",
        "psoriatic_arthritis_2026_pasef",
        "pxd051490_slp_dia_dda",
        "chong_2018_ht_immunopeptidomics",
        "de_beijer_2022_hbv_hepatocytes",
        "sarkizova_2020_monoallelic_hla1",
        "strazar_2023_monoallelic_hla2",
    ):
        assert ds_id in registry
        assert registry[ds_id]["ingestion_status"] == "ingestible"
    for ds_id, expected_status in (
        ("marcu_2021_hla_ligand_atlas", "wave2_pride_mzid_psm_only"),
        ("chong_2022_uorf_cancer_atlas", "wave2_pride_msf_only"),
    ):
        assert registry[ds_id]["ingestion_status"] == expected_status

    # Synthetic hermetic Wave 1 supplement fixtures (full reference data lives in integration).
    sup_dir = tmp_path / "sup"
    sup_dir.mkdir()
    pd.DataFrame(
        [
            {
                "peptide": "AAAKASSPPGTLPKGA",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DPA1*02:01/HLA-DPB1*10:01",
                "peptide_modifications": "",
                "attributed_sample_label": "DP10_A",
                "native_target_fpr_high": 0.01,
                "n_supporting_psms": 2,
                "source_acquisitions": '["OEI21959"]',
                "native_protein_annotations": '[{"ProteinID":1}]',
            }
        ]
    ).to_csv(sup_dir / "meurer_2021_dp_dm_dp10_a.csv.gz", index=False, compression="gzip")
    pd.DataFrame(
        [
            {
                "peptide": "AAEKNSTIVFPLPI",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DPA1*02:01/HLA-DPB1*10:01",
                "peptide_modifications": "",
                "attributed_sample_label": "DP10_DM_A",
                "native_target_fpr_high": 0.01,
                "n_supporting_psms": 5,
                "source_acquisitions": '["OEI21920"]',
                "native_protein_annotations": '[{"ProteinID":2}]',
            }
        ]
    ).to_csv(sup_dir / "meurer_2021_dp_dm_dp10_dm_a.csv.gz", index=False, compression="gzip")

    meurer = parse_meurer_2021_dp_dm_supplements(sup_dir)
    assert len(meurer) == 2
    assert (meurer["quantity_kind"] == "psm_count").all()
    assert (meurer["quantification_level"] == "peptide").all()
    assert meurer["n_supporting_psms"].tolist() == [2, 5]
    # #1196: native_target_fpr_high is a fixed study threshold (0.01), NOT a per-row q-value.
    assert meurer["identification_qvalue"].isna().all()
    assert set(meurer["condition_id"]) == {"dp10_a", "dp10_dm_a"}
    assert (meurer.loc[meurer["condition_id"] == "dp10_a", "absent_machinery"] == "HLA-DM").all()
    assert (
        meurer.loc[meurer["condition_id"] == "dp10_dm_a", "control_condition_id"] == "dp10_a"
    ).all()

    pd.DataFrame(
        [
            {
                "peptide": "AAFKRWHFETL",
                "mhc_class": "I",
                "mhc_restriction": "BoLA-6*013:01",
                "host_mhc_types": "BoLA-6*013:01",
                "attributed_sample_label": "641_A18_Tpm (BoLA-I A18)",
                "source_accession": "PXD008151",
                "source_file": "641_A18_Tpm.mzid",
                "max_peaks_score": 42.5,
                "n_supporting_psms": 3,
                "is_potential_contaminant": False,
            }
        ]
    ).to_csv(sup_dir / "nielsen_2018_bola_class1.csv.gz", index=False, compression="gzip")
    nielsen = parse_nielsen_2018_bola_supplement(sup_dir)
    assert len(nielsen) == 1
    assert nielsen.loc[0, "mhc_species"] == "Bos taurus"
    assert nielsen.loc[0, "condition_id"] == "bola_641_a18_tpm"
    assert int(nielsen.loc[0, "n_supporting_psms"]) == 3

    pd.DataFrame(
        [
            {
                "peptide": "ALPFTLPNYR",
                "mhc_class": "I",
                "mhc_restriction": "SLA class I",
                "attributed_sample_label": "PAM PRRSV-1 AUT15-33-infected (SLA-I Lr-Hp 35.0/24.0 mod)",
                "source_organism": "Betaarterivirus suid 1",
                "peptide_modifications": "",
                "source_file": "2022_MSresults_AUT1533.mzid.gz",
                "replicate_runs": "B06;B08",
                "max_peptideshaker_score": 11.06,
                "n_supporting_psms": 2,
                "protein_accessions": "QNH67644.1",
            },
            {
                "peptide": "GLLHILIFL",
                "mhc_class": "I",
                "mhc_restriction": "SLA class I",
                "attributed_sample_label": "PAM mock-infected (SLA-I Lr-Hp 35.0/24.0 mod)",
                "source_organism": "Sus scrofa",
                "peptide_modifications": "Oxidation",
                "source_file": "2022_MSresults_mock.mzid.gz",
                "replicate_runs": "B01",
                "max_peptideshaker_score": 14.56,
                "n_supporting_psms": 4,
                "protein_accessions": "P12345",
            },
        ]
    ).to_csv(sup_dir / "motz_2022_pig_sla_class1.csv.gz", index=False, compression="gzip")
    motz = parse_motz_2022_pig_sla_supplement(sup_dir)
    assert len(motz) == 2
    assert (motz["mhc_species"] == "Sus scrofa").all()
    assert (motz["quantification_level"] == "peptidoform").all()
    assert set(motz["source_organism"]) == {"Sus scrofa", "Betaarterivirus suid 1"}
    assert (
        motz.loc[motz["condition_id"] == "motz_2022_pam_prrsv_aut1533", "control_condition_id"]
        == "motz_2022_pam_mock"
    ).all()

    # Synthetic Gomez-Zepeda 2024 S4 + S6 DDA-PASEF zips exercise RT, 1/K0, q-value & Area==0.
    s4_csv = (
        "Condition,TIMS_ramp,Cell.Line,Polygon,BioReplicate,Sample,Accession,OrganismFirst,"
        "TechReplicate,Precursor_Id,Sequence,PTM,Charge,RT,invk0,Source_File_ID,Area\n"
        "300ms_JY_Thunder,300ms,JY,Thunder,JY,300ms_JY_Thunder_1,P01624,HUMAN,1,101,GILGFVFTL,,2,42.5,0.88,run1.d,12500.0\n"
        "300ms_Plasma_None,300ms,Plasma,,Plasma,300ms_Plasma_None_1,P01624,HUMAN,1,102,NLVPMVATV,,2,55.1,0.91,run2.d,0\n"
    )
    s6_csv = (
        "Condition,ConditionGenotype,Cell.Line,Genotype,BioReplicate,Sample,Accession,OrganismFirst,"
        "TechReplicate,Precursor_Id,Sequence,PTM,Charge,RT,invk0,Source_File_ID,mokapot_q_value,Area\n"
        "JY_S,JY_S1,JY,S1,JY_S1_1,JY_S1_1_1,P0DTC2,SARS2,1,201,YLQPRTFLL,,2,61.2,0.95,run3.d,0.002,84200.5\n"
    )
    with zipfile.ZipFile(tmp_path / "41467_2024_46380_MOESM7_ESM.zip", "w") as zf:
        zf.writestr("S4_pep_all_06154.csv", s4_csv)
    with zipfile.ZipFile(tmp_path / "41467_2024_46380_MOESM9_ESM.zip", "w") as zf:
        zf.writestr("S6_pep_all_06133b.csv", s6_csv)

    gomez = parse_gomez_zepeda_2024_pasef_zips(tmp_path)
    assert len(gomez) == 3
    assert (gomez["quantification_level"] == "precursor").all()
    assert (gomez["is_imputed"] == False).all()  # noqa: E712
    assert (gomez["is_match_between_runs"] == False).all()  # noqa: E712
    assert gomez["retention_time_min"].notna().all()
    assert gomez["ion_mobility_inv_k0"].notna().all()
    zero_row = gomez[gomez["peptide"] == "NLVPMVATV"].iloc[0]
    assert zero_row["value_status"] == "zero_reported"
    assert zero_row["mhc_allele_set"] == ""
    sars_row = gomez[gomez["peptide"] == "YLQPRTFLL"].iloc[0]
    assert sars_row["source_organism"] == "Severe acute respiratory syndrome coronavirus 2"
    assert sars_row["identification_qvalue"] == pytest.approx(0.002)
    assert sars_row["control_condition_id"] == "gomez_2024_jy_wt"
    assert sars_row["mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"


def test_wave2a_pride_shotgun_ms_adapters(tmp_path: Path):
    import zipfile

    # 1. PXD062985 FragPipe/IonQuant combined_peptides.tsv + SDRF
    psa_dir = tmp_path / "psa"
    psa_dir.mkdir()
    pd.DataFrame(
        [
            {
                "Peptide Sequence": "GILGFVFTL",
                "Protein ID": "P12345",
                "Gene": "M1",
                "Charges": "2",
                "4330_PsA Spectral Count": 4,
                "4330_PsA Intensity": 120000.0,
                "4330_PsA MaxLFQ Intensity": 115000.0,
                "4330_PsA Match Type": "MS/MS",
                "5320_HC Spectral Count": 0,
                "5320_HC Intensity": 0.0,
                "5320_HC MaxLFQ Intensity": 0.0,
                "5320_HC Match Type": "unmatched",
            },
            {
                "Peptide Sequence": "NLVPMVATV",
                "Protein ID": "P54321",
                "Gene": "PP65",
                "Charges": "2",
                "4330_PsA Spectral Count": 0,
                "4330_PsA Intensity": 54000.0,
                "4330_PsA MaxLFQ Intensity": 0.0,
                "4330_PsA Match Type": "MBR",
                "5320_HC Spectral Count": 2,
                "5320_HC Intensity": 98000.0,
                "5320_HC MaxLFQ Intensity": 95000.0,
                "5320_HC Match Type": "MS/MS",
            },
        ]
    ).to_csv(psa_dir / "combined_peptides.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {
                "source name": "PsA_4330",
                "characteristics[individual]": "4330",
                "characteristics[disease]": "psoriatic arthritis",
                "comment[data file]": "run_4330.d",
                "comment[sample preparation batch]": "2024-17",
            },
            {
                "source name": "HC_5320",
                "characteristics[individual]": "5320",
                "characteristics[disease]": "normal",
                "comment[data file]": "run_5320.d",
                "comment[sample preparation batch]": "2024-17",
            },
        ]
    ).to_csv(psa_dir / "PXD062985_community_annotated.sdrf.tsv", sep="\t", index=False)

    psa = ingest_quantitative_ms_dataset("psoriatic_arthritis_2026_pasef", psa_dir)
    # 3 matched (peptide, donor) pairs x 2 metrics (Intensity + MaxLFQ) = 6 rows (unmatched omitted)
    assert len(psa) == 6
    assert set(psa["quantity_kind"]) == {"intensity", "lfq_intensity"}
    assert set(psa["quantity_scale"]) == {"raw", "normalized"}
    mbr_rows = psa[psa["is_match_between_runs"] == True]  # noqa: E712
    assert len(mbr_rows) == 2
    assert (mbr_rows["ms_id_evidence"] == "match_between_runs").all()
    assert (mbr_rows["value_status"] == "zero_reported").sum() == 1
    assert set(psa["run_id"]) == {"run_4330.d", "run_5320.d"}

    # 2. PXD051490 Kessler 2025 DIA + DDA PEAKS PSM areas + donor key + SDRF
    k_dir = tmp_path / "pxd051490"
    k_dir.mkdir()
    pd.DataFrame(
        [
            {
                "Peptide": "NLVPM(+15.99)VATV",
                "-10LgP": 35.2,
                "z": 2,
                "RT": 44.1,
                "Scan": 1001,
                "Area": 71000.0,
                "Source File": "2296_E_AmyKessler_17april23_DIA_Amplivant_KK03_DC1.raw",
                "Accession": "P06725",
                "PTM": "Oxidation (M)",
            },
            {
                "Peptide": "GILGFVFTL",
                "-10LgP": 22.0,
                "z": 2,
                "RT": 51.0,
                "Scan": 1002,
                "Area": float("nan"),
                "Source File": "2296_E_AmyKessler_17april23_DIA_polyLC_KK03_DC1.raw",
                "Accession": "P03485",
                "PTM": "",
            },
        ]
    ).to_csv(k_dir / "Combined_2296_2368_dia_db.psms.csv", index=False)
    pd.DataFrame(
        [
            {
                "Peptide": "YLQPRTFLL",
                "-10LgP": 40.5,
                "z": 2,
                "RT": 58.3,
                "Scan": 2001,
                "Area": 125000.0,
                "Source File": "2296_E_RachidBouzid_7april21_4.raw",
                "Accession": "P0DTC2",
                "PTM": "",
            }
        ]
    ).to_csv(k_dir / "Recombined_2296_2322_2368_incl_MetOx_db.psms.csv", index=False)
    pd.DataFrame(
        [
            {
                "Source file 1": "2296_E_AmyKessler_17april23_DIA_Amplivant_KK03_DC1.raw",
                "Source file  2": None,
                "Cell type": "moDC",
                "Adjuvant": "moDC",
                "Manuscript donor nr.": 1,
                "Manuscript name": "D1 AV",
                "Acquisition type": "DIA",
            },
            {
                "Source file 1": "2296_E_AmyKessler_17april23_DIA_polyLC_KK03_DC1.raw",
                "Source file  2": None,
                "Cell type": "moDC",
                "Adjuvant": "moDC",
                "Manuscript donor nr.": 1,
                "Manuscript name": "D1 PIC",
                "Acquisition type": "DIA",
            },
            {
                "Source file 1": "2296_E_RachidBouzid_7april21_4.raw",
                "Source file  2": None,
                "Cell type": "moDC",
                "Adjuvant": "AV",
                "Manuscript donor nr.": 1,
                "Manuscript name": "D1 AV",
                "Acquisition type": "DDA",
            },
        ]
    ).to_excel(k_dir / "Donor_Translation_Key_Updated_June26_for_upload_PRIDE.xlsx", index=False)
    pd.DataFrame(
        [
            {
                "characteristics[individual]": "D1",
                "characteristics[mhc typing]": "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*55:01;HLA-C*03:03;HLA-C*07:02",
            }
        ]
    ).to_csv(k_dir / "PXD051490_community_annotated.sdrf.tsv", sep="\t", index=False)

    k51 = ingest_quantitative_ms_dataset("pxd051490_slp_dia_dda", k_dir)
    assert len(k51) == 3
    assert set(k51["acquisition_mode"]) == {"DIA", "DDA"}
    assert (k51["mhc_allele_set"].str.contains("HLA-A\\*02:01")).all()
    mod_row = k51[k51["peptide"] == "NLVPMVATV"].iloc[0]
    assert "NLVPM(+15.99)VATV" in mod_row["peptide_modifications_raw"]
    assert mod_row["control_condition_id"] == "pxd051490_d1_pic_dia"
    miss_row = k51[k51["peptide"] == "GILGFVFTL"].iloc[0]
    assert miss_row["value_status"] == "missing"

    # 3. PXD006939 Chong 2018 Alloutputtables.zip (log2 intensities + CM647->CM467 + UWB1.289 IFNg + bulk PG)
    ch_dir = tmp_path / "chong"
    ch_dir.mkdir()
    plate1_tsv = (
        "Sequence\tLeading razor protein\tGene names\tIntensity HLApI_CM647_1\tIntensity HLApII_JY_1\tIntensity\n"
        "GILGFVFTL\tP03485\tM1\t25.5\t\t25.5\n"
        "PKYVKQNTLKLAT\tP03452\tHA\t\t24.1\t24.1\n"
    )
    ifng_pep_tsv = (
        "Sequence\tLeading razor protein\tGene names\tIntensity UWB1289_ctrl_1\tIntensity UWB1289_IFNg_1\n"
        "KLIETYFSK\tP04439\tHLA-A\t23.2\t26.8\n"
        "SLLQHLIGL\tP43355\tMAGEA1\t\t22.4\n"
    )
    ifng_pg_tsv = (
        "Majority protein IDs\tGene names\tQ-value\tLFQ intensity Ctrl_1\tLFQ intensity IFNg_1\n"
        "P28062\tPSMB8\t0.001\t24.0\t28.5\n"
    )
    with zipfile.ZipFile(ch_dir / "Alloutputtables.zip", "w") as zf:
        zf.writestr("All output tables/Peptide output table Experiment Plate Nr 1.txt", plate1_tsv)
        zf.writestr("All output tables/Peptide output table IFN\u03b3 Experiment.txt", ifng_pep_tsv)
        zf.writestr(
            "All output tables/Proteingroups output table IFN\u03b3 Experiment.txt", ifng_pg_tsv
        )

    chong = ingest_quantitative_ms_dataset("chong_2018_ht_immunopeptidomics", ch_dir)
    # Plate 1: 2 observed; IFNg pep: 2x2=4 (preserving 1 missing); IFNg PG: 1x2=2 -> 8 rows
    assert len(chong) == 8
    assert (chong["quantity_scale"] == "log2").all()
    cm_row = chong[chong["peptide"] == "GILGFVFTL"].iloc[0]
    assert cm_row["cell_line_name"] == "CM467"
    assert "HLA-B*13:02" in cm_row["mhc_allele_set"]
    jy2_row = chong[chong["peptide"] == "PKYVKQNTLKLAT"].iloc[0]
    assert jy2_row["mhc_class"] == "II"
    assert jy2_row["measured_pool"] == "hla_class_ii_elution"
    uwb_miss = chong[
        (chong["peptide"] == "SLLQHLIGL") & (chong["condition_id"] == "chong_2018_uwb1289_ctrl")
    ].iloc[0]
    assert uwb_miss["value_status"] == "missing"
    assert (
        uwb_miss["mhc_allele_set"] == "HLA-A*03:01;HLA-A*68:01;HLA-B*07:02;HLA-C*03:32;HLA-C*07:02"
    )
    pg_rows = chong[chong["measured_pool"] == "matched_bulk_proteomics"]
    assert len(pg_rows) == 2
    assert (pg_rows["quantification_level"] == "protein_group").all()
    assert (pg_rows["processing_pathway"] == "bulk_proteome").all()

    # 4. PXD023143 de Beijer 2022 hepatocyte HBV/HCC PEAKS workbook
    db_dir = tmp_path / "debeijer"
    db_dir.mkdir()
    wb_db = openpyxl.Workbook()
    ws_inc = wb_db.active
    assert ws_inc is not None
    ws_inc.title = "All DB search included pep"
    ws_inc.append(
        [
            "Donor",
            "Tissue",
            "Combined",
            "Peptide",
            "-10lgP",
            "Mass",
            "Length",
            "ppm",
            "m/z",
            "Z",
            "RT",
            "Area",
            "Fraction",
            "Id",
            "Scan",
            "from Chimera",
            "Source File",
            "Accession",
            "Organism",
            "PTM",
            "AScore",
            "Found By",
        ]
    )
    ws_inc.append(
        [
            "MdB024",
            "No tumor present",
            "MdB024No tumor present",
            "FLPSDFFPSV",
            32.5,
            1182.5,
            10,
            0.1,
            592.3,
            2,
            72.4,
            850000.0,
            1,
            1,
            "F1:100",
            "No",
            "2047_MdB024.raw",
            "P03146|HBV",
            "HBV",
            None,
            None,
            "PEAKS DB",
        ]
    )
    ws_inc.append(
        [
            "MdB033 - 100",
            "HCC",
            "MdB033 - 100HCC",
            "LPSDVPLHM(+15.99)",
            25.1,
            1020.5,
            9,
            0.0,
            511.2,
            2,
            61.0,
            None,
            1,
            2,
            "F1:101",
            "No",
            "2047_MdB033.raw",
            "P12345|HUMAN",
            "Human",
            "Oxidation (M)",
            None,
            "PEAKS DB",
        ]
    )
    ws_exc = wb_db.create_sheet("Excluded peptides")
    ws_exc.append(["Reason of exclusion:"])
    ws_exc.append(["S. Aureus derived"])
    ws_dk = wb_db.create_sheet("Donor key")
    ws_dk.append(["Donor", "Raw data code"])
    ws_dk.append([2, "MdB024"])
    ws_dk.append([19, "MdB033"])
    wb_db.save(db_dir / "Peptide_overview_and_donor_key.xlsx")

    db_df = ingest_quantitative_ms_dataset("de_beijer_2022_hbv_hepatocytes", db_dir)
    assert len(db_df) == 2
    hbv_row = db_df[db_df["peptide"] == "FLPSDFFPSV"].iloc[0]
    assert hbv_row["source_organism"] == "Hepatitis B virus"
    assert hbv_row["mhc_species"] == "Homo sapiens"
    assert "Donor 2" in hbv_row["sample_label"]
    hum_row = db_df[db_df["peptide"] == "LPSDVPLHM"].iloc[0]
    assert hum_row["value_status"] == "missing"
    assert "LPSDVPLHM(+15.99)" in hum_row["peptide_modifications_raw"]
    assert hum_row["biological_replicate"] == "MdB033"


def test_wave2b_massive_monoallelic_spectrum_mill_adapters(tmp_path: Path):
    from hitlist.quantitative_ms import _resolve_dataset_assets

    # Verify SHA-256-pinned MassIVE asset manifests resolve cleanly.
    sark_assets = _resolve_dataset_assets("sarkizova_2020_monoallelic_hla1")
    strz_assets = _resolve_dataset_assets("strazar_2023_monoallelic_hla2")
    assert len(sark_assets) == 84
    assert len(strz_assets) == 132
    assert all(
        a["sha256"] and a["url"].startswith("ftps://massive-ftp.ucsd.edu/") for a in sark_assets
    )
    assert all(
        a["sha256"] and a["url"].startswith("ftps://massive-ftp.ucsd.edu/") for a in strz_assets
    )

    # 1. Sarkizova 2020 synthetic Spectrum Mill .ssv (A*23:01, G*01:01 non-classical, BlankIP)
    s_dir = tmp_path / "sark"
    (s_dir / "Alleles_ABCG_IAA").mkdir(parents=True)
    (s_dir / "Blanks_IAA").mkdir(parents=True)
    hdr = (
        "filename;parent_charge;deltaForwardReverseScore;totalIntensity;"
        "sequence;modifications;retentionTimeMin;species;accession_number;geneSymbol\n"
    )
    # Same (run, pep, charge=2) triggered twice (same elution peak -> max=1000, NOT 2000!)
    # plus charge=3 (+500 -> summed peptide MS1 area = 1500, n_supporting_psms = 3),
    # plus decoy (deltaForwardReverseScore <= 0 -> filtered),
    # plus Protein G contaminant (STRSG -> filtered).
    (s_dir / "Alleles_ABCG_IAA" / "A2301_20170504.PSMexport.1.ssv").write_text(
        hdr
        + "RUN1.100.100.2;2;12.5;1000.0;RYLKDQQLL;;41.0;UNREADABLE;P04439;HLA-A\n"
        + "RUN1.105.105.2;2;11.0;1000.0;RYLKDQQLL;;41.2;UNREADABLE;P04439;HLA-A\n"
        + "RUN1.108.108.3;3;9.5;500.0;RYLKDQQLL;;41.4;UNREADABLE;P04439;HLA-A\n"
        + "RUN1.120.120.2;2;-0.5;9999.0;DECOYPEPT;;20.0;UNREADABLE;P00001;DEC\n"
        + "RUN1.130.130.2;2;10.0;8888.0;TFTVTEKPEVID;;36.1;STRSG;P19909;spg\n",
        encoding="utf-8",
    )
    (s_dir / "Alleles_ABCG_IAA" / "G0101_20170722.PSMexport.1.ssv").write_text(
        hdr + "RUNG.200.200.2;2;14.0;2500.0;RIIPRHLQL;;45.0;UNREADABLE;P12345;HIST1\n",
        encoding="utf-8",
    )
    (s_dir / "Blanks_IAA" / "BlankIP_B721221_20170307.PSMexport.1.ssv").write_text(
        hdr + "RUNB.300.300.2;2;8.0;750.0;KLLQLLQKL;;30.0;UNREADABLE;P99999;BG\n",
        encoding="utf-8",
    )

    sark = ingest_quantitative_ms_dataset("sarkizova_2020_monoallelic_hla1", s_dir)
    assert len(sark) == 3
    a23 = sark[sark["mhc_allele_set"] == "HLA-A*23:01"].iloc[0]
    assert a23["quantitative_value"] == pytest.approx(1500.0)
    assert int(a23["n_supporting_psms"]) == 3
    assert a23["retention_time_min"] == pytest.approx(41.25)
    assert a23["sample_label"] == "721.221-HLA-A*23:01"
    assert a23["condition_id"] == "721_221_hla_a_23_01"
    assert a23["source_sha256"] != ""
    g01 = sark[sark["mhc_allele_set"] == "HLA-G*01:01"].iloc[0]
    assert g01["mhc_class"] == "non-classical"
    blk = sark[sark["eligibility_status"] == "background_control"].iloc[0]
    assert blk["mhc_construct"] == "none"
    assert blk["mhc_allele_set"] == ""

    # 2. Strazar 2023 synthetic Spectrum Mill .ssv (DQ heterodimer, DR autophagy contrast, DQA-KO ctrl)
    t_dir = tmp_path / "strz"
    (t_dir / "Expi293_monoallelic_HLA2_psmReports").mkdir(parents=True)
    (
        t_dir / "Expi293_monoallelic_HLA2_psmReports" / "DQB0501_DQA0101_1hr.PSMexport.1.ssv"
    ).write_text(
        hdr
        + "RUNQ.10.10.2;2;10.2;4200.0;AAmKLLVSVLLK;M:Oxidation;50.5;Human;P11111;ACTB\n"
        + "RUNQ.15.15.2;2;9.1;1000.0;LGGNEQVTR;;22.0;Biognosys-iRT;IRT1;IRT\n",
        encoding="utf-8",
    )
    (
        t_dir
        / "Expi293_monoallelic_HLA2_psmReports"
        / "DRB1101_DRA0101_1hr_TorinTreated.PSMexport.1.ssv"
    ).write_text(
        hdr + "RUNR.20.20.3;3;15.0;6300.0;PKYVKQNTLKLAT;;52.0;Human|nuORFdb_human;P22222;LAMP1\n",
        encoding="utf-8",
    )
    (
        t_dir / "Expi293_monoallelic_HLA2_psmReports" / "DQB0302_DQAKO_3hr.PSMexport.1.ssv"
    ).write_text(
        hdr + "RUNC.30.30.2;2;7.5;900.0;VLTGKTITLEV;;35.0;Human;P62987;UBA52\n",
        encoding="utf-8",
    )

    strz = ingest_quantitative_ms_dataset("strazar_2023_monoallelic_hla2", t_dir)
    assert len(strz) == 3  # iRT spike-in filtered out
    dq = strz[strz["mhc_allele_set"] == "HLA-DQA1*01:01/DQB1*05:01"].iloc[0]
    assert dq["peptide"] == "AAMKLLVSVLLK"
    assert "AAmKLLVSVLLK" in dq["peptide_modifications_raw"]
    assert dq["sample_label"] == "StrepII-HLA-DQA1*01:01/DQB1*05:01"
    torin = strz[strz["mhc_allele_set"] == "HLA-DRA*01:01/DRB1*11:01"].iloc[0]
    assert torin["perturbation_mode"] == "inhibitor"
    assert torin["control_condition_id"] == "strepii_hla_drb1_11_01_1hr"
    assert torin["contrast_group_id"] == "strazar_2023_strepii_hla_drb1_11_01_autophagy"
    ctrl = strz[strz["eligibility_status"] == "background_control"].iloc[0]
    assert ctrl["mhc_construct"] == "none"

    # Verify deterministic 1:1 ms_sample_id linkage on both Sarkizova and Strazar
    samples_fixture = pd.DataFrame(
        [
            {
                "sample_id": "pmid31844290:a2301",
                "pmid": 31844290,
                "mhc_class": "I",
                "condition_id": "721_221_hla_a_23_01",
                "attributed_sample_label": "",
                "sample_label": "721.221-HLA-A*23:01",
            },
            {
                "sample_id": "pmid37301199:dq0501",
                "pmid": 37301199,
                "mhc_class": "II",
                "condition_id": "strepii_hla_dqa1_01_01_dqb1_05_01",
                "attributed_sample_label": "",
                "sample_label": "StrepII-HLA-DQA1*01:01/DQB1*05:01",
            },
        ]
    )
    assert resolve_quantitative_ms_sample_links(sark, samples_fixture).tolist() == [
        "pmid31844290:a2301",
        "",
        "",
    ]
    assert resolve_quantitative_ms_sample_links(strz, samples_fixture).tolist() == [
        "",
        "pmid37301199:dq0501",
        "",
    ]


def test_build_quantitative_ms_no_fetch_resolves_packaged_supplementary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """build_quantitative_ms(fetch=False) resolves packaged_supplementary_dir datasets (#1155)."""
    import hitlist.quantitative_ms as qms_mod

    seen: dict[str, Path] = {}

    def _capture(ds_id: str, src_dir: Path) -> pd.DataFrame:
        seen[ds_id] = Path(src_dir)
        return pd.DataFrame()

    monkeypatch.setattr(qms_mod, "ingest_quantitative_ms_dataset", _capture)
    out_pq = tmp_path / "qms.parquet"
    build_quantitative_ms(
        datasets=["motz_2022_pig_sla_class1", "wu_2019_lc_mrm"],
        source_root=tmp_path / "empty_sources",
        out_path=out_pq,
        fetch=False,
        verbose=False,
    )
    assert (
        seen["motz_2022_pig_sla_class1"] == Path(qms_mod.__file__).parent / "data" / "supplementary"
    )
    assert seen["wu_2019_lc_mrm"] == tmp_path / "empty_sources" / "wu_2019_lc_mrm"


def test_allele_canonicalization_and_stopfer_nan_recovery(tmp_path: Path):
    """Ensure mhc_allele_set canonicalizes via mhcgnomes and rejects literal 'nan'."""
    from hitlist.curation import canonicalize_mhc_allele_set, canonicalize_mhc_allele_set_series
    from hitlist.quantitative_ms import (
        normalize_perturbation_quantities_package,
        validate_quantitative_ms_frame,
    )

    assert canonicalize_mhc_allele_set("H2-IAb") == "H2-AA*b/AB*b"
    assert (
        canonicalize_mhc_allele_set("HLA-DPA1*01:03/HLA-DPB1*04:01") == "HLA-DPA1*01:03/DPB1*04:01"
    )
    assert (
        canonicalize_mhc_allele_set("Cagi-DDA;Cagi-DFA")
        == "CarassiusGibelio-DDA;CarassiusGibelio-DFA"
    )
    assert canonicalize_mhc_allele_set("nan") == ""
    assert canonicalize_mhc_allele_set("HLA-A*02:01;nan;None") == "HLA-A*02:01"

    ser = canonicalize_mhc_allele_set_series(
        pd.Series(["H2-IAb", "nan", "HLA-DPA1*01:03/HLA-DPB1*04:01", None])
    )
    assert ser.tolist() == ["H2-AA*b/AB*b", "", "HLA-DPA1*01:03/DPB1*04:01", ""]

    # Stopfer 2020 regression: cellular_mhc_genotype=NaN must fall back to candidate_mhc_set
    pkg_dir = tmp_path / "stopfer_pkg"
    pkg_dir.mkdir()
    pd.DataFrame(
        [{"form_id": "f1", "peptide_sequence": "GILGFVFTL", "modified_sequence_raw": ""}]
    ).to_parquet(pkg_dir / "forms.parquet", index=False)
    pd.DataFrame(
        [{"sample_id": "s1", "condition_id": "stopfer2020:ctrl", "replicate_id": "rep1"}]
    ).to_parquet(pkg_dir / "samples.parquet", index=False)
    pd.DataFrame([{"plex_id": "p1", "plex_label": "TMT6plex"}]).to_parquet(
        pkg_dir / "plexes.parquet", index=False
    )
    pd.DataFrame(
        [
            {
                "condition_id": "stopfer2020:ctrl",
                "cell_line_name": "MDA-MB-231",
                "mhc_class": "I",
                "organism_name": "Homo sapiens",
                "cellular_mhc_genotype": float("nan"),
                "candidate_mhc_set": "HLA-A*02:01;HLA-B*40:02;HLA-C*02:02",
                "control_condition_id": "",
                "perturbation_target": "none",
            }
        ]
    ).to_parquet(pkg_dir / "conditions.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "m1",
                "form_id": "f1",
                "sample_id": "s1",
                "plex_id": "p1",
                "quantity_kind": "raw_reporter",
                "numeric_value": 100.0,
                "raw_value": "100.0",
                "value_status": "reported_finite",
            }
        ]
    ).to_parquet(pkg_dir / "measurements.parquet", index=False)

    norm_df = normalize_perturbation_quantities_package(pkg_dir)
    assert norm_df.iloc[0]["mhc_allele_set"] == "HLA-A*02:01;HLA-B*40:02;HLA-C*02:02"
    validate_quantitative_ms_frame(norm_df)

    # Validation must fail loudly if a stringified-null leaks into mhc_allele_set
    bad_df = norm_df.copy()
    bad_df.loc[0, "mhc_allele_set"] = "nan"
    with pytest.raises(ValueError, match="Stringified null"):
        validate_quantitative_ms_frame(bad_df)


def test_resolve_dataset_assets_skips_archival_hap1_manifest():
    """#1187: shapiro_2025_hap1 uses pinned S3 source_assets, not archival hap1_assets.json."""
    from hitlist.quantitative_ms import _resolve_dataset_assets

    hap1_assets = _resolve_dataset_assets("shapiro_2025_hap1")
    assert [a["filename"] for a in hap1_assets] == [
        "mmc5.xlsx",
        "mmc6.csv",
        "mmc7.csv",
        "mmc8.csv",
    ]
    assert all("pmc-oa-opendata.s3.amazonaws.com" in a["url"] for a in hap1_assets)

    # Wave 2B MassIVE datasets still resolve via assets_manifest_ref
    sark_assets = _resolve_dataset_assets("sarkizova_2020_monoallelic_hla1")
    assert len(sark_assets) == 84
    strazar_assets = _resolve_dataset_assets("strazar_2023_monoallelic_hla2")
    assert len(strazar_assets) == 132


def test_quantitative_ms_sample_link_materialization_and_validation(tmp_path):
    """#1240: materialize and validate ms_sample_id links across empty/missing/nonunique/orphan/mixed cases."""
    from hitlist.quantitative_ms import (
        empty_quantitative_ms_frame,
        validate_quantitative_ms_sample_links,
        write_quantitative_ms_parquet,
    )

    def _qms_row(mid, pep, pool, pmid, cond_id, ms_sid=""):
        row = dict.fromkeys(empty_quantitative_ms_frame().columns, "")
        row.update(
            {
                "measurement_id": mid,
                "dataset_id": "shapiro_2025_hap1",
                "pmid": pmid,
                "sample_id": f"s_{mid}",
                "condition_id": cond_id,
                "peptide": pep,
                "measured_pool": pool,
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "quantitative_value": 100.0,
                "quantitative_raw": "100.0",
                "measurement_unit": "arbitrary_intensity",
                "quantity_kind": "intensity",
                "quantity_scale": "raw",
                "value_status": "observed",
                "source_url": "https://example.org/data.csv",
                "source_sha256": "a" * 64,
                "ms_sample_id": ms_sid,
            }
        )
        return row

    samples_ok = pd.DataFrame(
        [
            {
                "sample_id": "pmid40113210:wt_arm",
                "pmid": 40113210,
                "mhc_class": "I",
                "condition_id": "hap1_wt",
                "sample_label": "HAP1 WT",
            }
        ]
    )

    # 1. Mixed linked + unlinked + non-linkable bulk row materialized into Parquet & meta
    mixed = pd.DataFrame(
        [
            _qms_row("m1", "SIINFEKL", "hla_class_i_elution", 40113210, "hap1_wt"),
            _qms_row("m2", "GILGFVFTL", "hla_class_i_elution", 40113210, "hap1_unmatched"),
            _qms_row("m3", "NLVPMVATV", "matched_bulk_proteomics", 40113210, "hap1_wt"),
        ]
    )
    out_pq = tmp_path / "quantitative_ms.parquet"
    meta = write_quantitative_ms_parquet(mixed, out_path=out_pq, samples_df=samples_ok)
    assert meta["ms_sample_link_status"] == "resolved_against_samples_parquet"
    assert meta["n_linkable_ms_rows"] == 2
    assert meta["n_linked_ms_sample_rows"] == 1
    assert meta["n_linked_ms_samples"] == 1
    assert meta["by_dataset"][0]["n_linkable_ms_rows"] == 2
    assert meta["by_dataset"][0]["n_linked_ms_sample_rows"] == 1
    written = pd.read_parquet(out_pq)
    assert written.loc[written["measurement_id"] == "m1", "ms_sample_id"].tolist() == [
        "pmid40113210:wt_arm"
    ]
    assert written.loc[written["measurement_id"] == "m2", "ms_sample_id"].tolist() == [""]
    assert written.loc[written["measurement_id"] == "m3", "ms_sample_id"].tolist() == [""]

    # 2. All-empty ms_sample_id when no samples_df supplied reports explicit unlinked status
    out_unlinked = tmp_path / "unlinked.parquet"
    meta_unlinked = write_quantitative_ms_parquet(mixed, out_path=out_unlinked)
    assert meta_unlinked["ms_sample_link_status"] == "unlinked_no_samples_table"
    assert meta_unlinked["n_linkable_ms_rows"] == 2
    assert meta_unlinked["n_linked_ms_sample_rows"] == 0
    assert meta_unlinked["n_linked_ms_samples"] == 0

    # 3. Missing sample_id column in samples_df
    with pytest.raises(ValueError, match="missing required 'sample_id'"):
        validate_quantitative_ms_sample_links(written, pd.DataFrame([{"pmid": 40113210}]))

    # 4. Non-unique sample_id in samples_df
    dup_samples = pd.concat([samples_ok, samples_ok], ignore_index=True)
    with pytest.raises(ValueError, match="non-unique sample_id"):
        validate_quantitative_ms_sample_links(written, dup_samples)

    # 5. Orphan ms_sample_id not present in samples.sample_id
    orphan_df = written.copy()
    orphan_df.loc[orphan_df["measurement_id"] == "m2", "ms_sample_id"] = "pmid99999999:ghost"
    with pytest.raises(ValueError, match="orphan ms_sample_id"):
        validate_quantitative_ms_sample_links(orphan_df, samples_ok)


def test_streaming_write_quantitative_ms_matches_in_memory_1865(tmp_path: Path):
    """Streaming write_quantitative_ms_parquet_stream matches write_quantitative_ms_parquet (#1865)."""
    from hitlist.quantitative_ms import (
        _finalize_quantitative_frame,
        write_quantitative_ms_parquet_stream,
    )

    df_a = _finalize_quantitative_frame(
        pd.DataFrame(
            [
                {
                    "measurement_id": "m_a1",
                    "dataset_id": "a_study",
                    "pmid": 40113210,
                    "study_label": "Study A",
                    "sample_id": "s_a1",
                    "sample_label": "WT_1",
                    "condition_id": "wt_arm",
                    "measured_pool": "hla_class_i_elution",
                    "mhc_class": "I",
                    "peptide": "GILGFVFTL",
                    "peptide_modifications_raw": "M(UniMod:35)",
                    "quantity_kind": "intensity",
                    "quantitative_value": 1200.0,
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "eligibility_status": "admitted",
                    "temperature_c": 37.0,
                    "incubation_time_min": 10.0,
                }
            ]
        )
    )
    df_b = _finalize_quantitative_frame(
        pd.DataFrame(
            [
                {
                    "measurement_id": "m_b1",
                    "dataset_id": "b_study",
                    "pmid": 40113210,
                    "study_label": "Study B",
                    "sample_id": "s_b1",
                    "sample_label": "KO_1",
                    "condition_id": "ko_arm",
                    "measured_pool": "hla_class_i_elution",
                    "mhc_class": "I",
                    "peptide": "GILGFVFTL",
                    "quantity_kind": "intensity",
                    "quantitative_value": float("nan"),
                    "value_status": "missing",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "eligibility_status": "admitted",
                    "temperature_c": 53.0,
                    "incubation_time_min": 10.0,
                }
            ]
        )
    )
    samples_ok = pd.DataFrame(
        [
            {
                "sample_id": "pmid40113210:wt_arm",
                "pmid": 40113210,
                "mhc_class": "I",
                "condition_id": "wt_arm",
                "attributed_sample_label": "WT_1",
                "sample_label": "WT_1",
            }
        ]
    )

    mem_pq = tmp_path / "mem.parquet"
    str_pq = tmp_path / "stream.parquet"
    meta_mem = write_quantitative_ms_parquet([df_a, df_b], out_path=mem_pq, samples_df=samples_ok)
    meta_str = write_quantitative_ms_parquet_stream(
        iter([df_a, df_b]),
        out_path=str_pq,
        samples_df=samples_ok,
        already_finalized=True,
        row_group_size=1,
    )

    for key in meta_mem:
        if key in {"parquet_file", "sha256", "size_bytes"}:
            continue
        assert meta_str[key] == meta_mem[key], f"Mismatch on metadata key {key!r}"

    df_mem_out = pd.read_parquet(mem_pq)
    df_str_out = pd.read_parquet(str_pq)
    pd.testing.assert_frame_equal(df_str_out, df_mem_out, check_dtype=False)

    # Empty stream writes valid empty Parquet + metadata
    empty_pq = tmp_path / "empty.parquet"
    meta_empty = write_quantitative_ms_parquet_stream(iter([]), out_path=empty_pq)
    assert meta_empty["n_rows"] == 0
    assert len(pd.read_parquet(empty_pq)) == 0
