"""Unit tests for the unified shared-modality quantitative MS schema & loaders (#24, #726, #817)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hitlist.quantitative_ms import (
    QUANTITATIVE_MS_COLUMNS,
    empty_quantitative_ms_frame,
    load_quantitative_ms,
    load_quantitative_ms_registry,
    normalize_hap1_quantitative_package,
    normalize_nanaware_lymph_package,
    normalize_quantitative_table,
    parse_quantitative_cell,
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
    }
    assert expected <= set(registry.keys())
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
