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

"""Tests for explicit LoD / LLOQ bounds and ``lod_basis`` metadata (#1120)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hitlist.processing_assays import (
    LOD_BASIS_VALUES,
    PROCESSING_ASSAY_COLUMNS,
    _finalize_processing_assays_frame,
    load_processing_assays_registry,
    summarize_processing_assays,
    validate_processing_assays_frame,
)
from hitlist.quantitative_ms import (
    QUANTITATIVE_MS_COLUMNS,
    _finalize_quantitative_frame,
    load_quantitative_ms_registry,
    summarize_quantitative_ms,
    validate_quantitative_ms_frame,
)
from hitlist.training_corpus import derive_lod_basis


def test_targeted_registries_declare_verified_lod_metadata() -> None:
    qms_reg = load_quantitative_ms_registry()
    pa_reg = load_processing_assays_registry()

    # Pollock 2021 TOMAHAQ MS3 per-channel S/N >= 15 (PMC8255936 Methods)
    pollock_bounds = qms_reg["pollock_2021_tomahaq"]["lod_bounds"]
    assert len(pollock_bounds) == 1
    assert pollock_bounds[0]["measured_pool"] == "hla_class_i_elution_tomahaq_ms3"
    assert pollock_bounds[0]["measurement_unit"] == "tmt_reporter_intensity"
    assert pollock_bounds[0]["lloq_value"] == pytest.approx(15.0)
    assert pollock_bounds[0]["lod_basis"] == "reported_lloq"

    # Stopfer 2020 absolute fmol calibration bounds (PMC7265461 Table 2.1)
    stopfer_bounds = {b["peptide"]: b for b in qms_reg["stopfer_2020_hipmhc_tmt"]["lod_bounds"]}
    assert stopfer_bounds["KQVSDLISV"]["lod_value"] == pytest.approx(0.1)
    assert stopfer_bounds["KQVSDLISV"]["lloq_value"] == pytest.approx(0.3)
    assert stopfer_bounds["KQVSDLISV"]["measurement_unit"] == "fmol"
    assert stopfer_bounds["KLDVGNAEV"]["lloq_value"] == pytest.approx(5.0)
    assert stopfer_bounds["KLDVGNAEV"]["measurement_unit"] == "fmol"

    # Audited lod_notes present for all targeted MS & key biochemical processing datasets
    for ds_id in (
        "stopfer_2020_hipmhc_tmt",
        "stopfer_2021_surequant_isomhc",
        "pollock_2021_tomahaq",
        "wu_2019_lc_mrm",
        "tsao_2024_erap_hlae",
    ):
        assert str(qms_reg[ds_id].get("lod_notes") or "").strip(), ds_id
    for ds_id in (
        "peters_2003_tap_affinity",
        "maben_2021_erap1_kinetics",
        "mcshan_morozov_2021_tapbpr",
        "zittlau_2025_intact_degradomics",
    ):
        assert str(pa_reg[ds_id].get("lod_notes") or "").strip(), ds_id


def test_yaml_lod_bounds_validator_rejects_unit_mismatch_and_invalid_bounds(
    tmp_path: Path,
) -> None:
    bad_unit_yaml = tmp_path / "bad_unit.yaml"
    bad_unit_yaml.write_text(
        """
schema_version: 3
studies:
  - dataset_id: fake_study
    measurement_units: ["peak_area"]
    quantity_kinds: ["area"]
    quantity_scales: ["raw"]
    processing_pathway: "endogenous_whole_cell"
    mhc_construct: "native_endogenous"
    extraction_method: "whole_cell_ip"
    lod_bounds:
      - measurement_unit: "fmol"
        lloq_value: 0.1
        lod_basis: "reported_lloq"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in declared measurement_units"):
        load_quantitative_ms_registry(bad_unit_yaml)

    bad_order_yaml = tmp_path / "bad_order.yaml"
    bad_order_yaml.write_text(
        """
schema_version: 3
studies:
  - dataset_id: fake_study
    measurement_units: ["fmol"]
    quantity_kinds: ["abundance"]
    quantity_scales: ["absolute"]
    processing_pathway: "endogenous_whole_cell"
    mhc_construct: "native_endogenous"
    extraction_method: "whole_cell_ip"
    lod_bounds:
      - measurement_unit: "fmol"
        lod_value: 5.0
        lloq_value: 1.0
        lod_basis: "reported_lloq"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"lod_value .* > lloq_value"):
        load_quantitative_ms_registry(bad_order_yaml)


def test_quantitative_ms_applies_reported_lloq_and_empirical_run_min() -> None:
    rows = [
        # 1. Pollock 2021 TOMAHAQ MS3 -> reported_lloq = 15.0 (tmt_reporter_intensity)
        {
            "measurement_id": "m1",
            "dataset_id": "pollock_2021_tomahaq",
            "pmid": 34129938,
            "run_id": "toma1",
            "sample_id": "s1",
            "measured_pool": "hla_class_i_elution_tomahaq_ms3",
            "peptide": "ASMTNMELM",
            "quantity_kind": "tmt_intensity",
            "quantitative_value": 42.0,
            "quantitative_raw": "42.0",
            "value_status": "observed",
            "measurement_unit": "tmt_reporter_intensity",
            "quantity_scale": "raw",
        },
        {
            "measurement_id": "m2",
            "dataset_id": "pollock_2021_tomahaq",
            "pmid": 34129938,
            "run_id": "toma1",
            "sample_id": "s1",
            "measured_pool": "hla_class_i_elution_tomahaq_ms3",
            "peptide": "ASMTNMELM",
            "quantity_kind": "tmt_intensity",
            "quantitative_value": math.nan,
            "quantitative_raw": "",
            "value_status": "missing",
            "measurement_unit": "tmt_reporter_intensity",
            "quantity_scale": "raw",
        },
        # 2. Pollock 2021 untargeted TMT-MS2 -> empirical_run_min (1580.0), NOT 15.0
        {
            "measurement_id": "m3",
            "dataset_id": "pollock_2021_tomahaq",
            "pmid": 34129938,
            "run_id": "untargeted_ms2_run1",
            "sample_id": "s2",
            "measured_pool": "hla_class_i_elution_untargeted_tmt",
            "peptide": "ASMTNMELM",
            "quantity_kind": "tmt_intensity",
            "quantitative_value": 1580.0,
            "quantitative_raw": "1580.0",
            "value_status": "observed",
            "measurement_unit": "tmt_reporter_intensity",
            "quantity_scale": "raw",
        },
        {
            "measurement_id": "m4",
            "dataset_id": "pollock_2021_tomahaq",
            "pmid": 34129938,
            "run_id": "untargeted_ms2_run1",
            "sample_id": "s2",
            "measured_pool": "hla_class_i_elution_untargeted_tmt",
            "peptide": "SLYNTVATL",
            "quantity_kind": "tmt_intensity",
            "quantitative_value": 0.0,
            "quantitative_raw": "0",
            "value_status": "zero_reported",
            "measurement_unit": "tmt_reporter_intensity",
            "quantity_scale": "raw",
        },
        # 3. Stopfer 2020 absolute fmol -> peptide-specific reported_lloq
        {
            "measurement_id": "m5",
            "dataset_id": "stopfer_2020_hipmhc_tmt",
            "pmid": 32488085,
            "run_id": "mda_mb_231_tmt6_DDX5",
            "sample_id": "s3",
            "measured_pool": "hla_class_i_elution",
            "peptide": "KQVSDLISV",
            "quantity_kind": "abundance",
            "quantitative_value": 1.5,
            "quantitative_raw": "1.5",
            "value_status": "observed",
            "measurement_unit": "fmol",
            "quantity_scale": "absolute",
        },
        {
            "measurement_id": "m6",
            "dataset_id": "stopfer_2020_hipmhc_tmt",
            "pmid": 32488085,
            "run_id": "mda_mb_231_tmt6_BCAP31",
            "sample_id": "s4",
            "measured_pool": "hla_class_i_elution",
            "peptide": "KLDVGNAEV",
            "quantity_kind": "abundance",
            "quantitative_value": 29.17,
            "quantitative_raw": "29.17",
            "value_status": "observed",
            "measurement_unit": "fmol",
            "quantity_scale": "absolute",
        },
        # 4. Differential log2_fold_change -> not_applicable (no bogus floor)
        {
            "measurement_id": "m7",
            "dataset_id": "a375_2025_erap1_ko_inh",
            "pmid": 40189142,
            "run_id": "contrast1",
            "sample_id": "s5",
            "measured_pool": "hla_class_i_elution_differential_contrast",
            "peptide": "SLYNTVATL",
            "quantity_kind": "log2_fold_change",
            "quantitative_value": -2.5,
            "quantitative_raw": "-2.5",
            "value_status": "observed",
            "measurement_unit": "log2_fold_change",
            "quantity_scale": "log2",
        },
        # 5. Discrete PSM count -> observed=not_applicable, missing=unreported_not_detected
        {
            "measurement_id": "m8",
            "dataset_id": "welsh_2020_h2o_ko",
            "pmid": 32069316,
            "run_id": "r1",
            "sample_id": "s6",
            "measured_pool": "hla_class_ii_elution",
            "peptide": "AAAAAAAAAAAAAAA",
            "quantity_kind": "psm_count",
            "quantitative_value": 4.0,
            "quantitative_raw": "4",
            "value_status": "observed",
            "measurement_unit": "psm_count",
            "quantity_scale": "raw",
        },
        {
            "measurement_id": "m9",
            "dataset_id": "welsh_2020_h2o_ko",
            "pmid": 32069316,
            "run_id": "r1",
            "sample_id": "s6",
            "measured_pool": "hla_class_ii_elution",
            "peptide": "BBBBBBBBBBBBBBB",
            "quantity_kind": "psm_count",
            "quantitative_value": math.nan,
            "quantitative_raw": "",
            "value_status": "missing",
            "measurement_unit": "psm_count",
            "quantity_scale": "raw",
        },
        # 6. Unsearched & failed_qc -> not_applicable with NaN bounds
        {
            "measurement_id": "m10",
            "dataset_id": "wu_2019_lc_mrm",
            "pmid": 31253788,
            "run_id": "wu1",
            "sample_id": "s7",
            "measured_pool": "hla_class_i_elution",
            "peptide": "ASNENMETM",
            "quantity_kind": "copies_per_cell",
            "quantitative_value": math.nan,
            "quantitative_raw": "N.T.",
            "value_status": "unsearched",
            "measurement_unit": "copies_per_cell",
            "quantity_scale": "absolute",
        },
        {
            "measurement_id": "m11",
            "dataset_id": "tsao_2024_erap_hlae",
            "pmid": 39561763,
            "run_id": "tsao1",
            "sample_id": "s8",
            "measured_pool": "hla_e_elution",
            "peptide": "VMAPRTLVL",
            "quantity_kind": "abundance",
            "quantitative_value": 0.001,
            "quantitative_raw": "0.001",
            "value_status": "failed_qc",
            "measurement_unit": "fmol",
            "quantity_scale": "absolute",
        },
    ]

    df = _finalize_quantitative_frame(pd.DataFrame(rows))
    assert tuple(df.columns) == QUANTITATIVE_MS_COLUMNS
    by_id = df.set_index("measurement_id")

    assert by_id.loc["m1", "lod_basis"] == "reported_lloq"
    assert by_id.loc["m1", "lloq_value"] == pytest.approx(15.0)
    assert by_id.loc["m2", "lod_basis"] == "reported_lloq"
    assert by_id.loc["m2", "lloq_value"] == pytest.approx(15.0)
    assert pd.isna(by_id.loc["m2", "quantitative_value"])

    assert by_id.loc["m3", "lod_basis"] == "empirical_run_min"
    assert by_id.loc["m3", "lod_value"] == pytest.approx(1580.0)
    assert by_id.loc["m4", "lod_basis"] == "empirical_run_min"
    assert by_id.loc["m4", "lod_value"] == pytest.approx(1580.0)
    assert pd.isna(by_id.loc["m4", "lloq_value"])

    assert by_id.loc["m5", "lod_basis"] == "reported_lloq"
    assert by_id.loc["m5", "lod_value"] == pytest.approx(0.1)
    assert by_id.loc["m5", "lloq_value"] == pytest.approx(0.3)
    assert by_id.loc["m6", "lod_basis"] == "reported_lloq"
    assert pd.isna(by_id.loc["m6", "lod_value"])
    assert by_id.loc["m6", "lloq_value"] == pytest.approx(5.0)

    assert by_id.loc["m7", "lod_basis"] == "not_applicable"
    assert pd.isna(by_id.loc["m7", "lod_value"])
    assert by_id.loc["m8", "lod_basis"] == "not_applicable"
    assert by_id.loc["m9", "lod_basis"] == "unreported_not_detected"
    assert by_id.loc["m10", "lod_basis"] == "not_applicable"
    assert by_id.loc["m11", "lod_basis"] == "not_applicable"

    summary = summarize_quantitative_ms(df)
    assert summary["n_rows_with_lloq_value"] == 4
    assert summary["n_rows_with_lod_value"] == 3
    assert set(summary["counts_by_lod_basis"]) <= LOD_BASIS_VALUES

    # training_corpus.derive_lod_basis preserves authoritative lod_basis verbatim
    assert derive_lod_basis(df).tolist() == df["lod_basis"].tolist()


def test_processing_assays_censoring_and_empirical_run_min() -> None:
    rows = [
        # Continuous MS intensity -> empirical_run_min per (dataset, arm, replicate, unit)
        {
            "assay_record_id": "pa1",
            "dataset_id": "zittlau_2025_intact_degradomics",
            "pmid": 39964708,
            "processing_pathway": "cell_free_proteasome_digest",
            "mhc_construct": "none",
            "extraction_method": "purified_in_vitro",
            "arm_id": "brain_60m",
            "replicate_id": "rep1",
            "endpoint": "proteasome_cleavage",
            "quant_value": 12.5,
            "quant_raw": "12.5",
            "quant_unit": "peak_intensity",
            "qualifier": "=",
            "value_status": "observed",
        },
        {
            "assay_record_id": "pa2",
            "dataset_id": "zittlau_2025_intact_degradomics",
            "pmid": 39964708,
            "processing_pathway": "cell_free_proteasome_digest",
            "mhc_construct": "none",
            "extraction_method": "purified_in_vitro",
            "arm_id": "brain_60m",
            "replicate_id": "rep1",
            "endpoint": "proteasome_cleavage",
            "quant_value": 120.0,
            "quant_raw": "120.0",
            "quant_unit": "peak_intensity",
            "qualifier": "=",
            "value_status": "observed",
        },
        # Right-censored upper ceiling (IC50 > 50000 nM)
        {
            "assay_record_id": "pa3",
            "dataset_id": "peters_2003_tap_affinity",
            "pmid": 12902473,
            "processing_pathway": "purified_tap_transport",
            "mhc_construct": "none",
            "extraction_method": "microsomal_membrane",
            "endpoint": "tap_ic50",
            "quant_value": 50000.0,
            "quant_raw": ">50000",
            "quant_unit": "nM",
            "qualifier": ">",
            "value_status": "observed",
        },
        # Left-censored lower floor (< 0.5)
        {
            "assay_record_id": "pa4",
            "dataset_id": "peters_2003_tap_affinity",
            "pmid": 12902473,
            "processing_pathway": "purified_tap_transport",
            "mhc_construct": "none",
            "extraction_method": "microsomal_membrane",
            "endpoint": "tap_ic50",
            "quant_value": 0.5,
            "quant_raw": "<0.5",
            "quant_unit": "nM",
            "qualifier": "<",
            "value_status": "below_lod",
        },
        # Missing biochemical cell -> unreported_not_detected
        {
            "assay_record_id": "pa5",
            "dataset_id": "maben_2021_erap1_kinetics",
            "pmid": 34489420,
            "processing_pathway": "cell_free_erap_digest",
            "mhc_construct": "none",
            "extraction_method": "purified_in_vitro",
            "endpoint": "erap_trimming_rate",
            "quant_value": math.nan,
            "quant_raw": "",
            "quant_unit": "hydrolysis_rate",
            "qualifier": "",
            "value_status": "missing",
        },
    ]

    df = _finalize_processing_assays_frame(pd.DataFrame(rows))
    assert tuple(df.columns) == PROCESSING_ASSAY_COLUMNS
    by_id = df.set_index("assay_record_id")

    assert by_id.loc["pa1", "lod_basis"] == "empirical_run_min"
    assert by_id.loc["pa1", "lod_value"] == pytest.approx(12.5)
    assert by_id.loc["pa2", "lod_value"] == pytest.approx(12.5)

    assert by_id.loc["pa3", "upper_bound_value"] == pytest.approx(50000.0)
    assert by_id.loc["pa3", "lod_basis"] == "not_applicable"
    assert pd.isna(by_id.loc["pa3", "lod_value"])

    assert by_id.loc["pa4", "lod_value"] == pytest.approx(0.5)
    assert by_id.loc["pa4", "lod_basis"] == "reported_lod"

    assert by_id.loc["pa5", "lod_basis"] == "unreported_not_detected"
    assert pd.isna(by_id.loc["pa5", "lod_value"])

    summary = summarize_processing_assays(df)
    assert summary["n_rows_with_lod_value"] == 3
    assert summary["n_rows_with_upper_bound_value"] == 1
    assert derive_lod_basis(df).tolist() == df["lod_basis"].tolist()


def test_lod_validators_reject_contradictory_bounds() -> None:
    base_qms = _finalize_quantitative_frame(
        pd.DataFrame(
            [
                {
                    "measurement_id": "v1",
                    "dataset_id": "wu_2019_lc_mrm",
                    "pmid": 31253788,
                    "run_id": "r1",
                    "sample_id": "s1",
                    "measured_pool": "hla_class_i_elution",
                    "peptide": "ASNENMETM",
                    "quantity_kind": "copies_per_cell",
                    "quantitative_value": 10.0,
                    "quantitative_raw": "10.0",
                    "value_status": "observed",
                    "measurement_unit": "copies_per_cell",
                    "quantity_scale": "absolute",
                }
            ]
        )
    )

    bad_lloq = base_qms.copy()
    bad_lloq["lod_basis"] = "reported_lloq"
    bad_lloq["lloq_value"] = math.nan
    with pytest.raises(ValueError, match="missing lloq_value"):
        validate_quantitative_ms_frame(bad_lloq)

    bad_order = base_qms.copy()
    bad_order["lod_basis"] = "reported_lloq"
    bad_order["lod_value"] = 20.0
    bad_order["lloq_value"] = 5.0
    with pytest.raises(ValueError, match="lod_value > lloq_value"):
        validate_quantitative_ms_frame(bad_order)

    bad_stale = base_qms.copy()
    bad_stale["lod_basis"] = "not_applicable"
    bad_stale["lod_value"] = 1.0
    with pytest.raises(ValueError, match="non-NaN lod_value/lloq_value"):
        validate_quantitative_ms_frame(bad_stale)

    base_pa = _finalize_processing_assays_frame(
        pd.DataFrame(
            [
                {
                    "assay_record_id": "p1",
                    "dataset_id": "peters_2003_tap_affinity",
                    "pmid": 12902473,
                    "processing_pathway": "purified_tap_transport",
                    "mhc_construct": "none",
                    "extraction_method": "microsomal_membrane",
                    "endpoint": "tap_ic50",
                    "quant_value": 100.0,
                    "quant_raw": "100",
                    "quant_unit": "nM",
                    "qualifier": "=",
                    "value_status": "observed",
                }
            ]
        )
    )
    bad_pa_up = base_pa.copy()
    bad_pa_up["lod_basis"] = "reported_lod"
    bad_pa_up["lod_value"] = 100.0
    bad_pa_up["upper_bound_value"] = 10.0
    with pytest.raises(ValueError, match="lod_value > upper_bound_value"):
        validate_processing_assays_frame(bad_pa_up)
