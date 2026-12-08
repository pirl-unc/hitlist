"""Unit tests for the unified #1091 partial-pathway antigen processing assay schema & loaders."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hitlist.processing_assays import (
    ENDPOINT_FAMILY_VALUES,
    EXTRACTION_METHOD_VALUES,
    MHC_CONSTRUCT_VALUES,
    PERTURBATION_MODE_VALUES,
    PROCESSING_ASSAY_COLUMNS,
    PROCESSING_PATHWAY_VALUES,
    SPLICE_TYPE_VALUES,
    build_processing_assays,
    empty_processing_assays_frame,
    ingestible_processing_assay_datasets,
    load_processing_assays,
    load_processing_assays_registry,
    normalize_machinery_tokens,
    normalize_processing_assay_table,
    summarize_processing_assays,
    validate_processing_assays_frame,
    write_processing_assays_parquet,
)


def test_processing_assays_registry_loads_and_validates():
    registry = load_processing_assays_registry()
    expected = {
        "maben_2021_erap1_kinetics",
        "evnouchidou_2008_erap1_internal",
        "invitrospi_2023_proteasome",
        "peters_2003_tap_affinity",
        "bashirova_2020_tapasin_dependence",
        "hartman_2010_cell_free_class2",
        "morozov_tapbpr_capture_tracking",
    }
    assert expected <= set(registry.keys())
    assert registry["maben_2021_erap1_kinetics"]["processing_pathway"] == "cell_free_erap_digest"
    assert registry["peters_2003_tap_affinity"]["processing_pathway"] == "purified_tap_transport"
    assert registry["invitrospi_2023_proteasome"]["pmid"] == 36627305
    assert isinstance(ingestible_processing_assay_datasets(), list)


def test_normalize_machinery_tokens_sorts_and_deduplicates():
    assert normalize_machinery_tokens(["TAP2", "TAP1", "TAP1", "  "]) == "TAP1;TAP2"
    assert normalize_machinery_tokens("ERAP2; ERAP1; ERAP1") == "ERAP1;ERAP2"
    assert normalize_machinery_tokens(None) == ""
    assert normalize_machinery_tokens(math.nan) == ""


def test_normalize_and_sha256_roundtrip_across_partial_pathways(tmp_path: Path):
    tap_raw = pd.DataFrame(
        {
            "peptide": ["rrynastel", "GILGFVFTL", "SIINFEKL"],
            "quant_value": [1.0, "<0.5", None],
            "mhc_allele_set": ["", "", ""],
            "arm_id": ["tap_ref", "tap_test_1", "tap_test_2"],
        }
    )
    tap_df = normalize_processing_assay_table(
        tap_raw,
        dataset_id="peters_2003_tap_affinity",
        endpoint="tap_ic50",
        assay_method="microsomal_tap_binding",
        quant_unit="relative_ic50",
        source_file="peters_2003.csv",
        contrast_group_id="peters_2003_human_tap",
    )
    assert tuple(tap_df.columns) == PROCESSING_ASSAY_COLUMNS
    assert (tap_df["processing_pathway"] == "purified_tap_transport").all()
    assert (tap_df["active_machinery"] == "TAP1;TAP2").all()
    assert "MHC" in tap_df.loc[0, "absent_machinery"]
    assert tap_df.loc[0, "included_processing_stages"] == "tap_transport"
    assert "mhc_binding" in tap_df.loc[0, "excluded_processing_stages"]
    assert "erap_trimming" in tap_df.loc[0, "excluded_processing_stages"]
    assert tap_df.loc[0, "ms1_resolution_tier"] == "non_ms"
    assert tap_df.loc[0, "source_organism"] == "Homo sapiens"
    assert tap_df.loc[0, "mhc_species"] == ""
    assert tap_df.loc[0, "peptide"] == "RRYNASTEL"
    assert tap_df.loc[0, "qualifier"] == "="
    assert tap_df.loc[1, "value_status"] == "below_lod"
    assert tap_df.loc[1, "qualifier"] == "<"
    assert tap_df.loc[2, "value_status"] == "missing"
    assert pd.isna(tap_df.loc[2, "quant_value"])

    prot_raw = pd.DataFrame(
        {
            "peptide": ["KLVALGINAV", "KLVGINAV"],
            "quant_value": [12500.0, 420.0],
            "enzyme_isoform": ["c20S", "i20S"],
            "substrate_sequence": ["AAAKLVALGINAVGGG", "AAAKLVALGINAVGGG"],
            "start_pos": [4, pd.NA],
            "end_pos": [13, pd.NA],
            "n_flank_15": ["AAA", ""],
            "c_flank_15": ["GGG", ""],
            "is_spliced": [False, True],
            "splice_type": ["none", "cis"],
            "arm_id": ["c20s_sub1", "i20s_sub1"],
            "control_arm_id": ["", "c20s_sub1"],
            "temperature_c": [37.0, 37.0],
            "ph": [7.5, 7.5],
            "incubation_time_min": [120.0, 120.0],
        }
    )
    prot_df = normalize_processing_assay_table(
        prot_raw,
        dataset_id="invitrospi_2023_proteasome",
        endpoint="proteasome_cleavage",
        assay_method="lc_ms_ms",
        quant_unit="arbitrary_intensity",
        source_file="ProteasomeDB.csv",
        contrast_group_id="invitrospi_sub1",
    )

    out_pq = tmp_path / "processing_assays.parquet"
    meta = write_processing_assays_parquet([tap_df, prot_df], out_path=out_pq)
    assert meta["n_rows"] == 5
    assert meta["n_datasets"] == 2
    assert meta["counts_by_pathway"] == {
        "cell_free_proteasome_digest": 2,
        "purified_tap_transport": 3,
    }

    loaded = load_processing_assays(out_pq)
    assert len(loaded) == 5

    linear_only = load_processing_assays(out_pq, is_spliced=False)
    assert len(linear_only) == 1
    assert linear_only.loc[0, "peptide"] == "KLVALGINAV"

    spliced_only = load_processing_assays(out_pq, is_spliced=True)
    assert len(spliced_only) == 1
    assert spliced_only.loc[0, "splice_type"] == "cis"

    tap_obs = load_processing_assays(
        out_pq, processing_pathway="purified_tap_transport", observed_only=True
    )
    assert len(tap_obs) == 1
    assert tap_obs.loc[0, "peptide"] == "RRYNASTEL"

    tap_stage = load_processing_assays(
        out_pq, included_stage="tap_transport", excluded_stage="mhc_binding"
    )
    assert len(tap_stage) == 3

    prot_stage = load_processing_assays(
        out_pq, included_stage="proteasome", excluded_stage="tap_transport"
    )
    assert len(prot_stage) == 2

    # Corrupting parquet triggers SHA-256 mismatch error
    out_pq.write_bytes(out_pq.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_processing_assays(out_pq)


def test_validation_rejects_broken_invariants():
    base = normalize_processing_assay_table(
        pd.DataFrame({"peptide": ["RRYNASTEL"], "quant_value": [1.0]}),
        dataset_id="peters_2003_tap_affinity",
        endpoint="tap_ic50",
    )

    # Overlapping active and absent machinery
    bad = base.copy()
    bad["active_machinery"] = "TAP1;TAP2"
    bad["absent_machinery"] = "TAP1;MHC"
    with pytest.raises(ValueError, match="both active_machinery and absent_machinery"):
        validate_processing_assays_frame(bad)

    # Missing value coerced to 0.0
    bad = base.copy()
    bad["value_status"] = "missing"
    bad["quant_value"] = 0.0
    with pytest.raises(ValueError, match="value_status='missing'"):
        validate_processing_assays_frame(bad)

    # Contradictory splice flags
    bad = base.copy()
    bad["is_spliced"] = pd.Series([True], dtype="boolean")
    bad["splice_type"] = "none"
    with pytest.raises(ValueError, match="is_spliced=True"):
        validate_processing_assays_frame(bad)

    bad = base.copy()
    bad["is_spliced"] = pd.Series([False], dtype="boolean")
    bad["splice_type"] = "cis"
    with pytest.raises(ValueError, match="is_spliced=False"):
        validate_processing_assays_frame(bad)

    # Self-control arm
    bad = base.copy()
    bad["arm_id"] = "arm_a"
    bad["control_arm_id"] = "arm_a"
    with pytest.raises(ValueError, match="control_arm_id equal to arm_id"):
        validate_processing_assays_frame(bad)

    # Out-of-range physical/statistical bounds
    bad = base.copy()
    bad["ph"] = 15.0
    with pytest.raises(ValueError, match="out-of-range ph"):
        validate_processing_assays_frame(bad)

    bad = base.copy()
    bad["adj_pvalue"] = 1.5
    with pytest.raises(ValueError, match="out-of-range adj_pvalue"):
        validate_processing_assays_frame(bad)

    bad = base.copy()
    bad["inhibitor_concentration_um"] = -1.0
    with pytest.raises(ValueError, match="negative inhibitor_concentration_um"):
        validate_processing_assays_frame(bad)

    # Invalid enum value
    bad = base.copy()
    bad["processing_pathway"] = "made_up_pathway"
    with pytest.raises(ValueError, match="Invalid processing_pathway"):
        validate_processing_assays_frame(bad)

    # Overlapping processing stages
    bad = base.copy()
    bad["included_processing_stages"] = "tap_transport;erap_trimming"
    bad["excluded_processing_stages"] = "erap_trimming;mhc_binding"
    with pytest.raises(
        ValueError, match="included_processing_stages and excluded_processing_stages"
    ):
        validate_processing_assays_frame(bad)

    # Unknown processing stage token
    bad = base.copy()
    bad["included_processing_stages"] = "unknown_stage_xyz"
    with pytest.raises(ValueError, match="invalid included_processing_stages"):
        validate_processing_assays_frame(bad)

    # Invalid ms1_resolution_tier
    bad = base.copy()
    bad["ms1_resolution_tier"] = "ultra_res"
    with pytest.raises(ValueError, match="Invalid ms1_resolution_tier"):
        validate_processing_assays_frame(bad)


def test_empty_build_and_summary_and_vocabularies(tmp_path: Path):
    empty = empty_processing_assays_frame()
    assert tuple(empty.columns) == PROCESSING_ASSAY_COLUMNS
    validate_processing_assays_frame(empty)
    summary = summarize_processing_assays(empty)
    assert summary["n_rows"] == 0
    assert summary["n_contrast_groups"] == 0

    out_pq = tmp_path / "empty_pa.parquet"
    meta = build_processing_assays(datasets=[], out_path=out_pq, fetch=False, verbose=False)
    assert meta["n_rows"] == 0
    assert out_pq.is_file()

    assert "cytosolic_extract_rec_mhc_capture" in PROCESSING_PATHWAY_VALUES
    assert "cytosolic_extract_rec_erap_mhc_capture" in PROCESSING_PATHWAY_VALUES
    assert "disulfide_empty_recombinant" in MHC_CONSTRUCT_VALUES
    assert "tapbpr_assisted_recombinant" in MHC_CONSTRUCT_VALUES
    assert "digitonin_cytosol" in EXTRACTION_METHOD_VALUES
    assert "viral_inhibitor" in PERTURBATION_MODE_VALUES
    assert {"none", "cis", "trans"} <= SPLICE_TYPE_VALUES
    assert "tap_ic50" in ENDPOINT_FAMILY_VALUES
