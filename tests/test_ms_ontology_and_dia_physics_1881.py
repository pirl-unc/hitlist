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

"""Tests for #1881: centralized MS protocol ontology, frozen enums, DIA physics & contrasts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

import hitlist.curation as curation
import hitlist.release as release_pkg
import hitlist.release.ms_ontology as ms_ont
import hitlist.release.schema as rel_schema
import hitlist.training_export as te
from hitlist.quantitative_ms import load_quantitative_ms_registry
from hitlist.release.collate import (
    _build_v2_paired_comparisons,
    _QmsContrastRow,
)
from hitlist.release.release import open_release, write_release
from hitlist.release.schema import (
    COMPARISON_TYPE_VALUES,
    MS_ACQUISITION_PARADIGM_VALUES,
    MS_ACQUISITION_SCHEME_TO_PARADIGM,
    MS_ACQUISITION_SCHEME_VALUES,
    MS_ANALYZER_FAMILY_VALUES,
    MS_BINDING_POST_FILTER_VALUES,
    MS_DIA_WINDOW_TIER_VALUES,
    MS_FRAGMENTATION_MODE_VALUES,
    MS_ID_EVIDENCE_VALUES,
    MS_ION_MOBILITY_VALUES,
    MS_LABELING_CHEMISTRY_VALUES,
    MS_LIBRARY_PROVENANCE_VALUES,
    MS_PREP_PROTOCOL_VALUES,
    MS_QUANT_ION_SOURCE_VALUES,
    MS_RESCORING_METHOD_VALUES,
    MS_SAMPLE_FIELD_SPECS,
    MS_SEARCH_MODE_VALUES,
    SCHEMA_VERSION,
    acquisition_scheme_to_paradigm,
    derive_ms_dia_window_tier,
)
from hitlist.schema_conventions import load_parquet_schema_dictionary
from tests.test_v2_phase1 import _sample_v2_tables


def _with_sample_col(
    base_tables: dict[str, pa.Table],
    col: str,
    values: list[object],
    dtype: pa.DataType,
) -> dict[str, pa.Table]:
    s = base_tables["samples.parquet"]
    idx = s.schema.get_field_index(col)
    updated = dict(base_tables)
    updated["samples.parquet"] = s.set_column(idx, col, pa.array(values, type=dtype))
    return updated


def test_single_source_of_truth_reexports_and_paradigm_partition_1881() -> None:
    """Ontology objects are identical across ms_ontology, schema, release, curation, and training_export."""
    assert SCHEMA_VERSION == 13
    assert release_pkg.SCHEMA_VERSION == 13
    assert "dia_search_mode" in COMPARISON_TYPE_VALUES

    # Re-export identity (no duplicate copies)
    assert rel_schema.MS_ACQUISITION_SCHEME_VALUES is ms_ont.MS_ACQUISITION_SCHEME_VALUES
    assert release_pkg.MS_ACQUISITION_SCHEME_VALUES is ms_ont.MS_ACQUISITION_SCHEME_VALUES
    assert release_pkg.MS_QUANT_ION_SOURCE_VALUES is ms_ont.MS_QUANT_ION_SOURCE_VALUES
    assert release_pkg.MS_DIA_WINDOW_TIER_VALUES is ms_ont.MS_DIA_WINDOW_TIER_VALUES
    assert release_pkg.MS_LIBRARY_PROVENANCE_VALUES is ms_ont.MS_LIBRARY_PROVENANCE_VALUES
    assert release_pkg.MS_BINDING_POST_FILTER_VALUES is ms_ont.MS_BINDING_POST_FILTER_VALUES
    assert te.normalize_ms_acquisition_scheme is ms_ont.normalize_ms_acquisition_scheme
    assert te._DIA_ACQ_SCHEMES is ms_ont.DIA_ACQUISITION_SCHEMES
    assert curation.classify_instrument_family is ms_ont.classify_instrument_family
    assert curation.classify_ion_mobility_mode is ms_ont.classify_ion_mobility_mode
    assert curation.classify_alkylation_state is ms_ont.classify_alkylation_state
    assert curation.classify_search_engine_family is ms_ont.classify_search_engine_family

    # Every acquisition scheme maps cleanly to a valid paradigm.
    assert set(MS_ACQUISITION_SCHEME_TO_PARADIGM) == set(MS_ACQUISITION_SCHEME_VALUES)
    assert set(MS_ACQUISITION_SCHEME_TO_PARADIGM.values()) == set(MS_ACQUISITION_PARADIGM_VALUES)
    assert acquisition_scheme_to_paradigm("narrow_window_dia") == "dia"
    assert acquisition_scheme_to_paradigm("dia_pasef") == "dia"
    assert acquisition_scheme_to_paradigm("synchro_pasef") == "dia"
    assert acquisition_scheme_to_paradigm("dda_pasef") == "dda"
    assert acquisition_scheme_to_paradigm("boxcar") == "dda"
    assert acquisition_scheme_to_paradigm("surequant") == "targeted"
    assert acquisition_scheme_to_paradigm("mrm") == "targeted"
    assert acquisition_scheme_to_paradigm("mixed") == "mixed"
    assert acquisition_scheme_to_paradigm("unknown") == "unknown"
    assert acquisition_scheme_to_paradigm("") == ""


def test_normalizers_always_emit_frozen_enum_values_and_distinguish_mapp_1881() -> None:
    """Every MS normalizer output stays strictly inside its frozen enum; cell-free proteasome != mapp."""
    for raw in (
        "DDA",
        "DDA-PASEF",
        "DIA",
        "DIA-PASEF",
        "nDIA",
        "ZenoSWATH",
        "MRMhr",
        "DDA;DIA",
        "",
        "weird",
    ):
        sch = ms_ont.normalize_ms_acquisition_scheme(raw)
        assert sch in MS_ACQUISITION_SCHEME_VALUES
        assert acquisition_scheme_to_paradigm(sch) in MS_ACQUISITION_PARADIGM_VALUES

    for inst in (
        "Orbitrap Astral",
        "ZenoTOF 7600",
        "timsTOF SCP",
        "Q Exactive HF-X",
        "MALDI-TOF/TOF",
        "",
        "CustomSpec",
    ):
        assert ms_ont.normalize_ms_analyzer_family(inst) in MS_ANALYZER_FAMILY_VALUES

    for im, inst, acq in (
        ("FAIMS", "", ""),
        ("none", "", ""),
        ("", "timsTOF Ultra", "DIA-PASEF"),
        ("", "", ""),
    ):
        assert ms_ont.normalize_ms_ion_mobility(im, inst, acq) in MS_ION_MOBILITY_VALUES

    for frag in ("HCD", "CID", "EThcD", "ExCID", "ETciD", "UVPD", "HCD;ETD", "", "mystery"):
        assert ms_ont.normalize_ms_fragmentation_mode(frag) in MS_FRAGMENTATION_MODE_VALUES

    for lbl, qm in (
        ("TMTpro 18-plex", ""),
        ("SILAC", ""),
        ("", "PEAKS_DIA_DDA_MS1_area"),
        ("", ""),
    ):
        assert ms_ont.normalize_ms_labeling_chemistry(lbl, qm) in MS_LABELING_CHEMISTRY_VALUES

    # Cell-free in-vitro proteasome digests must normalize to enzymatic_digest, never intracellular mapp!
    assert (
        ms_ont.normalize_ms_prep_protocol("", "cell_free_proteasome_digest") == "enzymatic_digest"
    )
    assert ms_ont.normalize_ms_prep_protocol("", "cell_free_erap_digest") == "enzymatic_digest"
    assert ms_ont.normalize_ms_prep_protocol("", "proteasome_associated_peptides") == "mapp"
    assert ms_ont.normalize_ms_prep_protocol("mapp_capture", "") == "mapp"
    for prep, pool in (
        ("acid_elution_ip", ""),
        ("high_ph_rp_fractionation", ""),
        ("mild_acid_surface", ""),
        ("secreted_mhc_ip", ""),
        ("low_input_micro_ip", ""),
        ("", "synthetic_ms_library"),
        ("", "cell_free_proteasome_digest"),
        ("", ""),
    ):
        assert ms_ont.normalize_ms_prep_protocol(prep, pool) in MS_PREP_PROTOCOL_VALUES

    for sm, se, sch in (
        ("direct_dia", "Spectronaut 19", "dia"),
        ("hybrid", "DIA-NN", "dia"),
        ("", "FragPipe", "dda"),
        ("", "Skyline", "prm"),
        ("", "", "unknown"),
    ):
        assert ms_ont.normalize_ms_search_mode(sm, se, sch) in MS_SEARCH_MODE_VALUES

    for se, rr in (
        ("FragPipe + TIMS2Rescore", ""),
        ("MSFragger", "msbooster"),
        ("MaxQuant", "none"),
        ("", ""),
    ):
        assert ms_ont.normalize_ms_rescoring_method(se, "", rr) in MS_RESCORING_METHOD_VALUES

    for ev in (
        "msms",
        "match_between_runs",
        "dia_library_match",
        "dia_direct_fragment",
        "targeted_transition",
        "",
    ):
        assert ms_ont.normalize_ms_id_evidence(ev) in MS_ID_EVIDENCE_VALUES

    # Quantification ion source, DIA window width/tier, library provenance, and binding post-filter
    assert (
        ms_ont.normalize_ms_quant_ion_source("", quant_method="nDIA_PEAKS_MS1_area")
        == "ms1_precursor"
    )
    assert (
        ms_ont.normalize_ms_quant_ion_source("", quant_method="nDIA_DIANN_precursor_quantity")
        == "ms2_fragment"
    )
    assert (
        ms_ont.normalize_ms_quant_ion_source(
            "", quant_method="DIA_multi_engine_binary_detection_benchmark"
        )
        == "unknown"
    )
    assert ms_ont.normalize_ms_quant_ion_source("ms1_ms2_combined") in MS_QUANT_ION_SOURCE_VALUES

    assert derive_ms_dia_window_tier("", 2.0, scheme="narrow_window_dia") == ("narrow_le_4th", 2.0)
    assert "narrow_le_4th" in MS_DIA_WINDOW_TIER_VALUES
    assert derive_ms_dia_window_tier("", 8.0, scheme="dia") == ("medium_5_15th", 8.0)
    assert derive_ms_dia_window_tier("", 24.0, scheme="dia") == ("wide_gt_15th", 24.0)
    assert derive_ms_dia_window_tier("", None, scheme="dia_pasef") == ("variable", None)
    assert derive_ms_dia_window_tier("", 2.0, scheme="dda") == ("not_applicable", None)
    assert derive_ms_dia_window_tier("", 4.0, scheme="prm") == ("not_applicable", None)

    assert (
        ms_ont.normalize_ms_library_provenance(
            "same_study_ip_dda", search_mode="database_search", paradigm="dda"
        )
        == "not_applicable"
    )
    assert (
        ms_ont.normalize_ms_library_provenance("", search_mode="direct_dia", paradigm="dia")
        == "in_silico_predicted"
    )
    assert (
        ms_ont.normalize_ms_library_provenance("pan_allele_public_dda")
        in MS_LIBRARY_PROVENANCE_VALUES
    )
    assert ms_ont.normalize_ms_binding_post_filter("none") == "none"
    assert ms_ont.normalize_ms_binding_post_filter("netmhcpan") in MS_BINDING_POST_FILTER_VALUES


def test_finalize_and_verify_release_enforce_ms_protocol_invariants_1881(tmp_path: Path) -> None:
    """verify_release_dir catches invalid enums, stray blanks on MS, paradigm/width mismatches, and non-MS leaks."""
    base = _sample_v2_tables()
    good_dir = tmp_path / "good_v13"
    manifest = write_release(good_dir, base)
    assert manifest["schema_version"] == 13
    rel = open_release(good_dir, verify_hashes=True)
    # Vectorized filter_sample_ids supports ms_acquisition_paradigms on v13!
    assert rel.filter_sample_ids(ms_acquisition_paradigms=["dia"]).to_pylist() == [0, 1, 2]
    assert rel.filter_sample_ids(ms_acquisition_paradigms=["dda"]).to_pylist() == []
    with pytest.raises(ValueError, match="Unknown ms_acquisition_paradigms"):
        rel.filter_sample_ids(ms_acquisition_paradigms=["bogus_paradigm"])

    # 1. Invalid MS scheme rejected
    with pytest.raises(ValueError, match=r"samples\.ms_acquisition_scheme"):
        write_release(
            tmp_path / "bad_scheme",
            _with_sample_col(
                base,
                "ms_acquisition_scheme",
                ["super_dia", "dia_pasef", "dia_pasef", ""],
                pa.string(),
            ),
        )

    # 2. Stray blank "" on primary MS row (ms_scope != "") rejected (regression for systemhc/proteometools)
    with pytest.raises(ValueError, match=r"samples\.ms_ion_mobility must be non-empty"):
        write_release(
            tmp_path / "bad_blank_im",
            _with_sample_col(base, "ms_ion_mobility", ["", "tims", "tims", ""], pa.string()),
        )

    # 3. Non-MS row (sample_id=3, ms_scope="") carrying non-empty MS column rejected
    with pytest.raises(ValueError, match=r"samples\.ms_quant_ion_source is an MS protocol field"):
        write_release(
            tmp_path / "bad_nonms_qion",
            _with_sample_col(
                base,
                "ms_quant_ion_source",
                ["ms2_fragment", "ms2_fragment", "ms2_fragment", "ms1_precursor"],
                pa.string(),
            ),
        )

    # 4. Paradigm mismatch vs scheme rejected
    with pytest.raises(ValueError, match=r"ms_acquisition_paradigm.*disagrees"):
        write_release(
            tmp_path / "bad_paradigm",
            _with_sample_col(
                base, "ms_acquisition_paradigm", ["dda", "dia", "dia", ""], pa.string()
            ),
        )

    # 5. Numeric DIA window width disagreeing with categorical tier rejected
    with pytest.raises(ValueError, match=r"ms_dia_window_tier.*disagrees"):
        write_release(
            tmp_path / "bad_width_tier",
            _with_sample_col(base, "ms_dia_window_width_th", [2.0, None, None, None], pa.float32()),
        )

    # 6. Positive finite 2.0 Th with matching narrow_le_4th passes cleanly
    valid_narrow = _with_sample_col(
        _with_sample_col(
            base, "ms_dia_window_tier", ["narrow_le_4th", "variable", "variable", ""], pa.string()
        ),
        "ms_dia_window_width_th",
        [2.0, None, None, None],
        pa.float32(),
    )
    write_release(tmp_path / "good_narrow", valid_narrow)

    # 7. DDA MS sample with non-not_applicable DIA window tier rejected
    dda_bad = _with_sample_col(
        _with_sample_col(
            base, "ms_acquisition_scheme", ["dda", "dia_pasef", "dia_pasef", ""], pa.string()
        ),
        "ms_acquisition_paradigm",
        ["dda", "dia", "dia", ""],
        pa.string(),
    )
    with pytest.raises(ValueError, match="must be 'not_applicable' for dda and targeted"):
        write_release(tmp_path / "bad_dda_tier", dda_bad)

    # 8. finalize_sample_ms_protocol repairs stray blanks on MS rows and preserves MS-detector processing rows
    ms_row = {
        "ms_scope": "mhc_elution",
        "assay_detector": "lc_ms_ms",
        "ms_acquisition_scheme": "dda",
    }
    ms_ont.finalize_sample_ms_protocol(ms_row)
    assert ms_row["ms_acquisition_paradigm"] == "dda"
    assert ms_row["ms_dia_window_tier"] == "not_applicable"
    assert ms_row["ms_dia_window_width_th"] is None
    for spec in MS_SAMPLE_FIELD_SPECS:
        assert ms_row[spec.column] in spec.allowed_ms_values

    proc_ms_row = {
        "ms_scope": "",
        "assay_detector": "lc_ms_ms",
        "ms_acquisition_scheme": "dda",
        "ms_analyzer_family": "orbitrap",
        "ms_reduction_reagent": "tcep",
    }
    ms_ont.finalize_sample_ms_protocol(proc_ms_row)
    assert proc_ms_row["ms_acquisition_paradigm"] == "dda"
    assert proc_ms_row["ms_analyzer_family"] == "orbitrap"
    assert proc_ms_row["ms_reduction_reagent"] == ""


def test_paired_diapasef_vs_ddapasef_and_dia_search_mode_contrasts_1881() -> None:
    """_build_v2_paired_comparisons pairs dia_pasef vs dda_pasef via contrast_group_id and emits dia_search_mode."""
    contrast_rows = [
        # 1. Paired dia_pasef vs dda_pasef with different run filenames linked by contrast_group_id (Wahle pattern)
        _QmsContrastRow(
            dataset_id="wahle_test",
            obs_id=1,
            sample_id=10,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DIA-PASEF",
            ms_acquisition_scheme="dia_pasef",
            sample_label="run_dia_1",
            biological_replicate="donor_3",
            condition_id="donor3_dia",
            control_condition_id="",
            contrast_group_id="wahle_fig3_4_dia_vs_dda",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="raw",
            unit="arbitrary_intensity",
            peptide="GILGFVFTL",
            peptide_proforma="GILGFVFTL",
            mhc_ids=[0],
            value=800.0,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="spectral_library",
            search_engine="DIA-NN",
        ),
        _QmsContrastRow(
            dataset_id="wahle_test",
            obs_id=2,
            sample_id=11,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DDA-PASEF",
            ms_acquisition_scheme="dda_pasef",
            sample_label="run_dda_1",
            biological_replicate="donor_3",
            condition_id="donor3_dda",
            control_condition_id="",
            contrast_group_id="wahle_fig3_4_dia_vs_dda",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="raw",
            unit="arbitrary_intensity",
            peptide="GILGFVFTL",
            peptide_proforma="GILGFVFTL",
            mhc_ids=[0],
            value=200.0,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="database_search",
            search_engine="FragPipe",
        ),
        # 2. Quantitative direct_dia vs spectral_library re-search of same DIA raw files
        _QmsContrastRow(
            dataset_id="dia_mode_quant",
            obs_id=3,
            sample_id=20,
            measured_pool="hla_class_i_elution",
            acquisition_mode="narrow-window DIA",
            ms_acquisition_scheme="narrow_window_dia",
            sample_label="A375_rep1",
            biological_replicate="r1",
            condition_id="a375_direct_dia",
            control_condition_id="",
            contrast_group_id="a375_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="raw",
            unit="arbitrary_intensity",
            peptide="NLVPMVATV",
            peptide_proforma="NLVPMVATV",
            mhc_ids=[0],
            value=400.0,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="direct_dia",
            search_engine="DIA-NN",
        ),
        _QmsContrastRow(
            dataset_id="dia_mode_quant",
            obs_id=4,
            sample_id=21,
            measured_pool="hla_class_i_elution",
            acquisition_mode="narrow-window DIA",
            ms_acquisition_scheme="narrow_window_dia",
            sample_label="A375_rep1",
            biological_replicate="r1",
            condition_id="a375_speclib",
            control_condition_id="",
            contrast_group_id="a375_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="raw",
            unit="arbitrary_intensity",
            peptide="NLVPMVATV",
            peptide_proforma="NLVPMVATV",
            mhc_ids=[0],
            value=100.0,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="spectral_library",
            search_engine="DIA-NN",
        ),
        # 3. Presence-only hybrid vs spectral_library (C1R 2023 pattern) with co-detected & asymmetric hits
        _QmsContrastRow(
            dataset_id="c1r_presence",
            obs_id=5,
            sample_id=30,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DIA",
            ms_acquisition_scheme="dia",
            sample_label="C1R_hybrid_r1",
            biological_replicate="r1",
            condition_id="c1r_a0201_hybrid_diann",
            control_condition_id="",
            contrast_group_id="c1r2023_a0201_dia_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="unknown",
            unit="unknown",
            peptide="SHAREDPEP",
            peptide_proforma="SHAREDPEP",
            mhc_ids=[0],
            value=None,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="hybrid",
            search_engine="DIA-NN",
        ),
        _QmsContrastRow(
            dataset_id="c1r_presence",
            obs_id=6,
            sample_id=30,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DIA",
            ms_acquisition_scheme="dia",
            sample_label="C1R_hybrid_r1",
            biological_replicate="r1",
            condition_id="c1r_a0201_hybrid_diann",
            control_condition_id="",
            contrast_group_id="c1r2023_a0201_dia_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="unknown",
            unit="unknown",
            peptide="HYBRIDONLY",
            peptide_proforma="HYBRIDONLY",
            mhc_ids=[0],
            value=None,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="hybrid",
            search_engine="DIA-NN",
        ),
        _QmsContrastRow(
            dataset_id="c1r_presence",
            obs_id=7,
            sample_id=31,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DIA",
            ms_acquisition_scheme="dia",
            sample_label="C1R_speclib_r1",
            biological_replicate="r1",
            condition_id="c1r_a0201_speclib_diann",
            control_condition_id="",
            contrast_group_id="c1r2023_a0201_dia_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="unknown",
            unit="unknown",
            peptide="SHAREDPEP",
            peptide_proforma="SHAREDPEP",
            mhc_ids=[0],
            value=None,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="spectral_library",
            search_engine="DIA-NN",
        ),
        _QmsContrastRow(
            dataset_id="c1r_presence",
            obs_id=8,
            sample_id=31,
            measured_pool="hla_class_i_elution",
            acquisition_mode="DIA",
            ms_acquisition_scheme="dia",
            sample_label="C1R_speclib_r1",
            biological_replicate="r1",
            condition_id="c1r_a0201_speclib_diann",
            control_condition_id="",
            contrast_group_id="c1r2023_a0201_dia_search_mode",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="unknown",
            unit="unknown",
            peptide="SPECLIBONLY",
            peptide_proforma="SPECLIBONLY",
            mhc_ids=[0],
            value=None,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            ms_search_mode="spectral_library",
            search_engine="DIA-NN",
        ),
    ]

    tbl = _build_v2_paired_comparisons(contrast_rows)
    df = tbl.to_pandas()

    # 1. dia_pasef vs dda_pasef matched via contrast_group_id
    d_vs_d = df[df["comparison_type"] == "dia_vs_dda"]
    assert len(d_vs_d) == 1
    assert d_vs_d.iloc[0]["peptide"] == "GILGFVFTL"
    assert int(d_vs_d.iloc[0]["sample_id_a"]) == 10
    assert int(d_vs_d.iloc[0]["sample_id_b"]) == 11

    # 2. Quantitative direct_dia vs spectral_library
    q_mode = df[(df["comparison_type"] == "dia_search_mode") & (df["peptide"] == "NLVPMVATV")]
    assert len(q_mode) == 1
    assert q_mode.iloc[0]["perturbation_target"] == "dia_search_mode:direct_dia_vs_spectral_library"
    assert q_mode.iloc[0]["delta_unit"] == "median_centered_log2_delta"
    assert q_mode.iloc[0]["fc_censor_status"] == "exact"

    # 3. Presence-only hybrid vs spectral_library (co-detected + both asymmetric directions)
    p_mode = df[
        (df["comparison_type"] == "dia_search_mode") & (df["peptide"] != "NLVPMVATV")
    ].set_index("peptide")
    assert set(p_mode.index) == {"SHAREDPEP", "HYBRIDONLY", "SPECLIBONLY"}
    assert p_mode.loc["SHAREDPEP", "delta_value"] == pytest.approx(0.0)
    assert p_mode.loc["SHAREDPEP", "fc_censor_status"] == "exact"
    assert p_mode.loc["HYBRIDONLY", "delta_value"] == pytest.approx(1.0)
    assert p_mode.loc["HYBRIDONLY", "fc_censor_status"] == "right_censored"
    assert pd.isna(p_mode.loc["HYBRIDONLY", "obs_id_b"])
    assert p_mode.loc["SPECLIBONLY", "delta_value"] == pytest.approx(-1.0)
    assert p_mode.loc["SPECLIBONLY", "fc_censor_status"] == "left_censored"
    assert pd.isna(p_mode.loc["SPECLIBONLY", "obs_id_a"])


def test_curated_dia_registry_and_schema_dictionary_parity_1881() -> None:
    """Curated quantitative_ms.yaml DIA entries and parquet_schema_dictionary.yaml stay consistent."""
    reg = load_quantitative_ms_registry()
    assert reg["mhc1_tip_2026_astral_mae"]["dia_window_width_th"] == 2.0
    assert reg["melanoma_2026_astral_shla"]["dia_window_width_th"] == 3.0
    assert reg["melanoma_2026_astral_shla"]["quant_ion_source"] == "ms1_precursor"
    assert reg["dc24_2026_zenoswath_thermostability"]["dia_window_width_th"] == 8.0
    assert reg["jappe_2020_thermostability_dia"]["dia_window_width_th"] == 24.0
    assert (
        reg["c1r_2023_dia_purcell"]["arm_metadata"]["c1r2023_a0201_hybrid_diann"]["search_mode"]
        == "hybrid"
    )

    d = load_parquet_schema_dictionary()
    assert "ms_protocol_ontology_1881" in d["boundaries"]
    for col in (
        "ms_acquisition_paradigm",
        "ms_quant_ion_source",
        "ms_dia_window_tier",
        "ms_dia_window_width_th",
        "ms_library_provenance",
        "ms_binding_post_filter",
    ):
        assert col in d["fields"]

    doc_path = Path(__file__).resolve().parent.parent / "docs" / "ms-protocol-ontology.md"
    assert doc_path.is_file()
    doc_text = doc_path.read_text(encoding="utf-8")
    for spec in MS_SAMPLE_FIELD_SPECS:
        assert spec.column in doc_text
