"""Unit tests for the unified #1091 partial-pathway antigen processing assay schema & loaders."""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.curation import load_pmid_overrides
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
    parse_bashirova_2020_tapasin_dependence,
    parse_deeptap_ds868_table,
    parse_hartman_2010_cell_free_class2,
    parse_invitrospi_proteasomedb,
    parse_maben_2021_erap1_zip,
    parse_marijt_2018_teipp_xml,
    parse_mcshan_morozov_2021_tapbpr_workbook,
    parse_merops_endolysosomal_proteases,
    parse_peters_ds613_tap_table,
    parse_zittlau_2025_intact_degradomics,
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
        "deeptap_2023_tap_classification",
        "marijt_2018_teipp_panel",
        "bashirova_2020_tapasin_dependence",
        "hartman_2010_cell_free_class2",
        "mcshan_morozov_2021_tapbpr",
        "morozov_2016_tapbpr_editing",
        "anjanappa_2020_disulfide_mhc",
        "cytosolic_extract_rec_mhc_capture_tracking",
    }
    assert expected <= set(registry.keys())
    assert registry["maben_2021_erap1_kinetics"]["processing_pathway"] == "cell_free_erap_digest"
    assert registry["peters_2003_tap_affinity"]["processing_pathway"] == "purified_tap_transport"
    assert registry["invitrospi_2023_proteasome"]["pmid"] == 36627305
    assert registry["morozov_2016_tapbpr_editing"]["pmid"] == 26869717
    assert set(ingestible_processing_assay_datasets()) >= {
        "bashirova_2020_tapasin_dependence",
        "hartman_2010_cell_free_class2",
        "invitrospi_2023_proteasome",
        "maben_2021_erap1_kinetics",
        "peters_2003_tap_affinity",
        "deeptap_2023_tap_classification",
        "marijt_2018_teipp_panel",
        "mcshan_morozov_2021_tapbpr",
    }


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


def test_parse_ds613_and_ds868_tap_tables(tmp_path: Path):
    wb613 = openpyxl.Workbook()
    ws613 = wb613.active
    assert ws613 is not None
    ws613.title = "regression_DS613"
    ws613.append(["peptide", "log(IC50_relative)", "IC50(nM)", "label", "binary_label"])
    ws613.append(["NKADVILKY", -4.605, 4.00068, 0.91, 1])
    ws613.append(["RRYNASTEL", 0.0, 400.0, 0.5, 1])
    p613 = tmp_path / "regression_DS613.xlsx"
    wb613.save(p613)

    df613 = parse_peters_ds613_tap_table(p613)
    assert len(df613) == 2
    assert set(df613["endpoint"]) == {"tap_ic50"}
    assert set(df613["quant_unit"]) == {"nM"}
    assert set(df613["included_processing_stages"]) == {"tap_transport"}
    assert all("mhc_binding" in s for s in df613["excluded_processing_stages"])
    assert df613.loc[0, "source_sha256"].startswith("ffcebdf10880b42a")

    wb868 = openpyxl.Workbook()
    ws868 = wb868.active
    assert ws868 is not None
    ws868.title = "DS868"
    ws868.append(["peptide", "source", "label", "length", "overlap"])
    ws868.append(["AAAAAAAAY", "MHCBN; DS613", 1, 9, "Yes"])
    ws868.append(["SLLQHLIGLAAA", "literature", 0, 12, "No"])
    p868 = tmp_path / "classification_DS868.xlsx"
    wb868.save(p868)

    df868 = parse_deeptap_ds868_table(p868)
    assert len(df868) == 2
    assert set(df868["endpoint"]) == {"tap_affinity"}
    assert set(df868["quant_unit"]) == {"binary_binder"}
    assert df868.loc[1, "value_status"] == "zero_reported"
    assert "ds613_overlap=No" in df868.loc[1, "source_locator"]
    assert df868.loc[0, "source_sha256"].startswith("d8abb6de0ab8df63")


def test_parse_marijt_2018_teipp_xml_and_pmid_override(tmp_path: Path):
    xml = """<article><table-wrap><table>
    <tr><th>#</th><th>Gene</th><th>Peptide</th><th>Accession</th><th>HLA-A2 affinity (IC50)c</th><th>Tissue</th><th>N</th><th>C</th><th>Rep</th></tr>
    <tr><td>Ubiquitous TEIPP</td></tr>
    <tr><td>p14</td><td>LRPAP1</td><td>FLGPWPAAS</td><td>D6REW6</td><td>353</td><td>All</td><td>++</td><td>++</td><td>14/14</td></tr>
    <tr><td>Tissue-specific TEIPP</td></tr>
    <tr><td>p30</td><td>IFI30</td><td>LLLDVPTAAV</td><td>M0QZG3</td><td>10</td><td>Mixed</td><td>++</td><td>++</td><td>5/8</td></tr>
    </table><table-wrap-foot><fn><p>cPredicted peptide affinity binding in HLA-A2:01.</p></fn></table-wrap-foot></table-wrap></article>"""
    p_xml = tmp_path / "PMC6122969.1.xml"
    p_xml.write_text(xml, encoding="utf-8")

    df = parse_marijt_2018_teipp_xml(p_xml)
    validate_processing_assays_frame(df)
    assert len(df) == 2
    assert list(df["peptide"]) == ["FLGPWPAAS", "LLLDVPTAAV"]
    assert list(df["substrate_id"]) == ["LRPAP1", "IFI30"]
    assert list(df["substrate_uniprot"]) == ["D6REW6", "M0QZG3"]
    assert set(df["mhc_allele_set"]) == {"HLA-A*02:01"}
    # #1210: Table 1 footnote c affinity values are NetMHC predictions, NOT measured capture
    assert set(df["endpoint"]) == {"other"}
    assert set(df["value_status"]) == {"predicted_not_measured"}
    assert set(df["eligibility_status"]) == {"excluded_in_silico_prediction"}
    assert df["quant_value"].isna().all()
    assert list(df["quant_raw"]) == ["353", "10"]
    assert set(df["cell_line_name"]) == {""}
    assert set(df["processing_pathway"]) == {"unknown"}
    assert df.loc[0, "arm_id"] == "table1_candidate_ubiquitous_teipp"
    assert df.loc[1, "arm_id"] == "table1_candidate_tissue_specific_teipp"
    assert "footnote_c=predicted_hla_a2_affinity_confirmed" in df.loc[0, "source_locator"]
    assert (
        "experimental_support=tcell_tetramer_and_t2_binding_and_518a2_tap1_ko"
        in df.loc[0, "source_locator"]
    )
    assert "experimental_support=tcell_tetramer_screen_only" in df.loc[1, "source_locator"]
    assert df.loc[0, "source_sha256"].startswith("94bbbfcc3c745cba")

    # Validator rejects predicted rows with numeric quant_value or admitted eligibility (#1210)
    bad_val = df.copy()
    bad_val.loc[0, "quant_value"] = 353.0
    with pytest.raises(ValueError, match="predicted_not_measured"):
        validate_processing_assays_frame(bad_val)
    bad_elig = df.copy()
    bad_elig.loc[0, "eligibility_status"] = "admitted"
    with pytest.raises(ValueError, match="predicted_not_measured"):
        validate_processing_assays_frame(bad_elig)

    overrides = load_pmid_overrides()
    assert 30115740 in overrides
    sample_ids = {s["condition_id"] for s in overrides[30115740]["ms_samples"]}
    assert {
        "marijt_2018_518a2_wt",
        "marijt_2018_518a2_tap1_ko",
        "marijt_2018_t2_tap_deficient",
    } <= sample_ids


def test_parse_mcshan_morozov_2021_tapbpr_workbook(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Figure 5"
    ws.append(["Figure 5d left (same data to Supplementary Fig 7b)"])
    ws.append(
        ["IC50 measurements by FP; values are mP", "Replicate 1", "Replicate 2", "Replicate 3"]
    )
    ws.append(["log [peptide] nM", "TAX9 - TAPBPR WT", None, None, None, "KLL15 - TAPBPR WT"])
    ws.append([0, 100.1, 93.0, 96.5, None, 98.6, 96.3, 97.4])
    ws.append([2, 15.9, 19.2, 17.5, None, 42.6, 40.8, 41.7])
    ws.append([])
    ws.append(
        ["log [peptide] nM", "TAX9 - TAPBPR ΔALAS", None, None, None, "KLL15 - TAPBPR ΔG24-R36"]
    )
    ws.append([0, 105.2, 94.8, 100.0, None, 99.0, 95.0, 97.0])
    p_xlsx = tmp_path / "41467_2021_23225_MOESM4_ESM.xlsx"
    wb.save(p_xlsx)

    df = parse_mcshan_morozov_2021_tapbpr_workbook(p_xlsx)
    assert len(df) == 18
    assert set(df["peptide"]) == {"LLFGYPVYV", "KLLEIPDPDKNWATL"}
    assert set(df["enzyme_isoform"]) == {"TAPBPR_WT", "TAPBPR_dALAS", "TAPBPR_dG24-R36"}
    assert set(df["processing_pathway"]) == {"tapbpr_bound_intermediate"}
    assert set(df["included_processing_stages"]) == {"mhc_binding;tapbpr_editing"}
    assert all(
        "tap_transport" in s and "ms_detection" in s for s in df["excluded_processing_stages"]
    )
    assert df["tapbpr_present"].all()
    mut_rows = df[df["enzyme_isoform"] != "TAPBPR_WT"]
    assert set(mut_rows["perturbation_mode"]) == {"loss_of_function"}
    assert all(s.endswith("_tapbpr_wt") for s in mut_rows["control_arm_id"])
    assert df.loc[0, "source_sha256"].startswith("558f2109f9a919db")


def test_parse_maben_2021_erap1_zip(tmp_path: Path):
    wb_main = openpyxl.Workbook()
    ws_main = wb_main.active
    assert ws_main is not None
    ws_main.title = "Fig 2h"
    for _ in range(4):
        ws_main.append(["header"])
    # Rows 5-6: [None, None, conc_M, WT1, WT2, C404S_1, C404S_2, C443S_1, C443S_2]
    ws_main.append([None, None, 1e-5, 0.42, 0.45, 0.12, 0.14, 0.08, 0.09])
    ws_main.append([None, None, 2e-5, 0.81, 0.85, 0.21, 0.23, None, None])
    buf_main = io.BytesIO()
    wb_main.save(buf_main)

    wb_supp = openpyxl.Workbook()
    ws_supp = wb_supp.active
    assert ws_supp is not None
    ws_supp.title = "Fig S8d"
    for _ in range(4):
        ws_supp.append(["header"])
    # Row 5: missing D5 (col idx 3) on LF9, observed on BPA probe with unclipped >100%
    ws_supp.append([None, None, 0.0, None, 0.0, None, None, 0.0, 101.78, 99.5])
    buf_supp = io.BytesIO()
    wb_supp.save(buf_supp)

    zpath = tmp_path / "41467_2021_25564_MOESM3_ESM.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("Source Data_Main Figures.xlsx", buf_main.getvalue())
        zf.writestr("Source Data_Supplementary Figures.xlsx", buf_supp.getvalue())

    df = parse_maben_2021_erap1_zip(zpath)
    assert len(df) == 16  # 12 Fig 2h + 4 Fig S8d
    assert set(df["processing_pathway"]) == {"cell_free_erap_digest"}
    assert set(df["included_processing_stages"]) == {"erap_trimming"}
    assert all(
        "tap_transport" in s and "mhc_binding" in s for s in df["excluded_processing_stages"]
    )
    assert df["inhibitor_concentration_um"].isna().all()
    missing = df[df["value_status"] == "missing"]
    assert len(missing) == 3  # 2 C443S missing + 1 D5 missing
    assert missing["quant_value"].isna().all()
    assert df.loc[df["endpoint"] == "erap_time_course", "quant_value"].max() == pytest.approx(
        101.78
    )
    assert df.loc[0, "source_sha256"].startswith("a9d7bcbae52b25e5")


def test_parse_invitrospi_proteasomedb(tmp_path: Path):
    p_csv = tmp_path / "ProteasomeDB.csv"
    sub_seq = "VSRQLRTKAWNRQIYPEWTEAQR"
    pd.DataFrame(
        [
            {
                "sampleID": "S1",
                "runID": 1,
                "protIsotype": "20S standard",
                "digestTime": 20,
                "proteasomeSpecies": "human",
                "instrument": "QE_FT",
                "fragmentation": "HCD",
                "substrateSeq": sub_seq,
                "substrateOrigin": "P40967-2|PMEL[35-57]",
                "substrateSpecies": "human",
                "substrateID": "TSN2",
                "pepSeq": "KAWNRQLYP",
                "ionScore": 35.2,
                "qValue": 0.004,
                "productType": "PCP",
                "spliceType": "",
                "positions": "8_16",
                "synErrSR2": "",
                "PTM": "",
            },
            {
                "sampleID": "S2",
                "runID": 2,
                "protIsotype": "20S standard",
                "digestTime": 20,
                "proteasomeSpecies": "human",
                "instrument": "QE_FT",
                "fragmentation": "HCD",
                "substrateSeq": sub_seq,
                "substrateOrigin": "P40967-2|PMEL[35-57]",
                "substrateSpecies": "human",
                "substrateID": "TSN2",
                "pepSeq": "KAWNRQLYP",
                "ionScore": 42.1,
                "qValue": 0.001,
                "productType": "PCP",
                "spliceType": "",
                "positions": "8_16",
                "synErrSR2": "",
                "PTM": "",
            },
            {
                "sampleID": "S3",
                "runID": 3,
                "protIsotype": "20S immuno",
                "digestTime": 20,
                "proteasomeSpecies": "human",
                "instrument": "Fusion",
                "fragmentation": "HCD",
                "substrateSeq": sub_seq,
                "substrateOrigin": "P40967-2|PMEL[35-57]",
                "substrateSpecies": "human",
                "substrateID": "TSN2",
                "pepSeq": "VSRQLQLY",
                "ionScore": 25.0,
                "qValue": 0.008,
                "productType": "PSP",
                "spliceType": "cis",
                "positions": "1_5_13_15",
                "synErrSR2": "yes",
                "PTM": "",
            },
        ]
    ).to_csv(p_csv, index=False)

    df = parse_invitrospi_proteasomedb(p_csv)
    assert len(df) == 2
    pcp = df[~df["is_spliced"]].iloc[0]
    psp = df[df["is_spliced"]].iloc[0]

    assert pcp["peptide"] == "KAWNRQIYP"
    assert pcp["start_pos"] == 8
    assert pcp["end_pos"] == 16
    assert pcp["n_flank_15"] == "VSRQLRT"
    assert pcp["c_flank_15"] == "EWTEAQR"
    assert not bool(pcp["is_substrate_n_term"])
    assert not bool(pcp["is_substrate_c_term"])
    assert pcp["splice_type"] == "none"
    assert pcp["quant_value"] == pytest.approx(2.0)
    assert pcp["adj_pvalue"] == pytest.approx(0.001)
    assert pcp["substrate_uniprot"] == "P40967-2"
    assert pcp["enzyme_isoform"] == "c20S"
    assert pcp["incubation_time_min"] == pytest.approx(1200.0)
    assert pcp["included_processing_stages"] == "ms_detection;proteasome"
    assert "tap_transport" in pcp["excluded_processing_stages"]
    assert pcp["source_sha256"].startswith("ad90af151615b1d4")

    assert psp["splice_type"] == "cis"
    assert psp["enzyme_isoform"] == "i20S"
    assert psp["contrast_group_id"] == "invitrospi_tsn2_isoform"
    assert psp["control_arm_id"] == "tsn2_c20s_20h"
    assert psp["eligibility_status"] == "synthesis_error_flagged"


def test_parse_bashirova_2020_tapasin_dependence():
    df = parse_bashirova_2020_tapasin_dependence()
    assert len(df) == 97
    assert set(df["processing_pathway"]) == {"allele_chaperone_dependence"}
    assert set(df["endpoint"]) == {"tapasin_independence_score"}
    assert set(df["included_processing_stages"]) == {"mhc_binding;plc_tapasin_editing"}
    assert set(df["excluded_processing_stages"]) == {"ms_detection"}
    assert all(s.startswith("7ebaaa0a60a73cb2") for s in df["source_sha256"])
    b4402 = df[df["mhc_allele_set"] == "HLA-B*44:02"].iloc[0]
    b4405 = df[df["mhc_allele_set"] == "HLA-B*44:05"].iloc[0]
    assert b4402["quant_value"] == pytest.approx(190.40)
    assert b4405["quant_value"] == pytest.approx(1.82)
    assert b4402["log2_fc_vs_control"] > b4405["log2_fc_vs_control"]


def test_parse_hartman_2010_cell_free_class2():
    df = parse_hartman_2010_cell_free_class2()
    assert len(df) == 12
    assert set(df["processing_pathway"]) == {"cell_free_reconstituted_class2"}
    assert set(df["included_processing_stages"]) == {
        "endolysosomal_proteolysis;hla_dm_do_editing;mhc_binding;ms_detection"
    }
    assert set(df["excluded_processing_stages"]) == {"cd74_clip"}
    assert set(df["mhc_allele_set"]) == {"HLA-DRA*01:01/DRB1*01:01"}
    assert set(df["mhc_construct"]) == {"soluble_recombinant"}
    assert (df["ph"] == 5.0).all()
    assert all(s.startswith("e7ddea03b2875d8c") for s in df["source_sha256"])
    lsa = df[df["peptide"] == "YDNFQDEENIGIYK"].iloc[0]
    assert lsa["start_pos"] == 325
    assert lsa["end_pos"] == 338
    assert lsa["source_organism"] == "Plasmodium falciparum"
    assert 21037588 in load_pmid_overrides()


def test_maben_2021_uses_direct_springer_cdn_url():
    reg = load_processing_assays_registry()["maben_2021_erap1_kinetics"]
    urls = [a["url"] for a in reg["source_assets"]]
    assert urls == [
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-25564-w/MediaObjects/41467_2021_25564_MOESM3_ESM.zip"
    ]


def test_parse_zittlau_2025_intact_degradomics(tmp_path: Path):
    wb1 = openpyxl.Workbook()
    ws_ctrl = wb1.active
    assert ws_ctrl is not None
    ws_ctrl.title = "AlphaSyn_120min_R1"
    hdr = [
        "Mass ID",
        "Input Monoisotopic Mass y-ions",
        "Input Monoisotopic Mass b-/by-ions -H2O",
        "Sum Intensity",
        None,
        None,
        "Mass ID",
        "Frag_number_ClipsMS",
        "Frag Type",
        "Localized Mod",
        "Unlocalized Mod",
        "Term Mod",
        "Observed Mass",
        "Theoretical Mass",
        "Start AA",
        "End AA",
        "Error",
        "Sequence",
        "Intensity",
        "Formula",
        "MultiMass Assignment",
    ]
    ws_ctrl.append(hdr)
    ws_ctrl.append(
        [
            1,
            100.0,
            82.0,
            10.0,
            None,
            None,
            1,
            1,
            "Y Fragment",
            0,
            None,
            0,
            723.28,
            723.28,
            135,
            140,
            1.0,
            "DYEPEA",
            55.0,
            "C31",
            1,
        ]
    )
    wb1.save(tmp_path / "F1_SF2_SF3_SF4_SF5_SearchResults.xlsx")

    wb3 = openpyxl.Workbook()
    ws_br = wb3.active
    assert ws_br is not None
    ws_br.title = "Brain_20S_aSyn_60min_1"
    ws_br.append(hdr)
    ws_br.append(
        [
            1,
            100.0,
            82.0,
            100.0,
            None,
            None,
            1,
            1,
            "Y Fragment",
            0,
            None,
            0,
            723.28,
            723.28,
            135,
            140,
            1.9,
            "DYEPEA",
            266.24,
            "C31",
            1,
        ]
    )
    ws_sp = wb3.create_sheet("Spleen_20S_aSyn_60min_1")
    ws_sp.append(hdr)
    ws_sp.append(
        [
            1,
            200.0,
            182.0,
            200.0,
            None,
            None,
            2,
            2,
            "Internal",
            0,
            None,
            0,
            1329.5,
            1329.5,
            130,
            140,
            -2.5,
            "EEGYQDYEPEA",
            727.54,
            "C57",
            2,
        ]
    )
    wb3.save(tmp_path / "F3_SF7_SearchResults.xlsx")

    df = parse_zittlau_2025_intact_degradomics(tmp_path)
    assert len(df) == 3
    validate_processing_assays_frame(df)
    assert set(df["organism_name"]) == {"Mus musculus"}
    assert set(df["source_organism"]) == {"Homo sapiens"}
    assert set(df["substrate_uniprot"]) == {"P37840"}
    assert set(df["instrument"]) == {"Q Exactive UHMR"}
    assert (df["temperature_c"] == 37.0).all()
    assert (df["ph"] == 7.4).all()

    ctrl = df[df["arm_id"] == "f1_asyn_only_120min"].iloc[0]
    assert ctrl["eligibility_status"] == "negative_control_no_enzyme"
    assert "proteasome" in ctrl["absent_machinery"]

    br = df[df["enzyme_isoform"] == "mouse_brain_c20S"].iloc[0]
    assert br["eligibility_status"] == "admitted"
    assert bool(br["is_substrate_c_term"])
    assert br["n_flank_15"] == "PDNEAYEMPSEEGYQ"
    assert br["source_sha256"].startswith("71f6ef6327387a0b")

    sp = df[df["enzyme_isoform"] == "mouse_spleen_i20S"].iloc[0]
    assert sp["eligibility_status"] == "ambiguous_multimass"
    assert sp["control_arm_id"] == "f3_brain_20s_60min"
    assert sp["contrast_group_id"] == "zittlau_2025_f3_organ_20s_60min"


def test_parse_merops_endolysosomal_proteases(tmp_path: Path):
    p = tmp_path / "Substrate_search.txt"
    p.write_text(
        "\n".join(
            [
                "\t".join(
                    [
                        "'CLE0194658'",
                        "'C01.034'",
                        "'10 kDa heat shock protein'",
                        "'Peptide-Gly50+Ser-Peptide'",
                        "'Val'",
                        "'Ala'",
                        "'Val'",
                        "'Gly'",
                        "'Ser'",
                        "'Gly'",
                        "'Ser'",
                        "'Lys'",
                        "'<%Biniossek %etal, 2011%>'",
                        "'P61604'",
                        "50",
                        "'Homo sapiens'",
                        "'cathepsin S'",
                        "NULL",
                        "NULL",
                        "'41-66'",
                        "'MS'",
                        "'IN'",
                        "'non-physiological'",
                    ]
                ),
                "\t".join(
                    [
                        "'CLE0999001'",
                        "'C13.004'",
                        "'invariant chain'",
                        "'Peptide-Asn100+Ala-Peptide'",
                        "'Leu'",
                        "'Pro'",
                        "'Lys'",
                        "'Asn'",
                        "'Ala'",
                        "'Thr'",
                        "'Pro'",
                        "'Leu'",
                        "'<%Manoury 1998%>'",
                        "'P04233'",
                        "100",
                        "'Mus musculus (Mouse)'",
                        "'legumain'",
                        "NULL",
                        "NULL",
                        "'1-200'",
                        "'NT'",
                        "'IN'",
                        "'theoretical'",
                    ]
                ),
                "\t".join(
                    [
                        "'CLE0999002'",
                        "'C01.060'",
                        "'Z-FR-AMC'",
                        "'Z-Phe-Arg+AMC'",
                        "'-'",
                        "'Z'",
                        "'Phe'",
                        "'Arg'",
                        "'AMC'",
                        "'-'",
                        "'-'",
                        "'-'",
                        "'<%Test%>'",
                        "NULL",
                        "NULL",
                        "NULL",
                        "'cathepsin B'",
                        "NULL",
                        "NULL",
                        "NULL",
                        "NULL",
                        "NULL",
                        "'synthetic'",
                    ]
                ),
                "\t".join(
                    [
                        "'CLE0166975'",
                        "'A01.001'",
                        "'pepsin substrate'",
                        "'Ala+Val'",
                        "'Arg'",
                        "'Thr'",
                        "'Ile'",
                        "'Ala'",
                        "'Val'",
                        "'Asn'",
                        "'Tyr'",
                        "'Thr'",
                        "'<%Other%>'",
                        "'P00334'",
                        "107",
                        "'Drosophila melanogaster'",
                        "'pepsin A'",
                        "NULL",
                        "NULL",
                        "'1-256'",
                        "'NT'",
                        "'VT'",
                        "'non-physiological'",
                    ]
                ),
            ]
        )
        + "\n",
        encoding="latin-1",
    )

    df = parse_merops_endolysosomal_proteases(p)
    assert len(df) == 3  # pepsin A (A01.001) excluded
    validate_processing_assays_frame(df)
    assert set(df["processing_pathway"]) == {"cell_free_endolysosomal_proteolysis"}
    assert set(df["included_processing_stages"]) == {"endolysosomal_proteolysis"}
    assert all(
        "hla_dm_do_editing" in s and "mhc_binding" in s for s in df["excluded_processing_stages"]
    )

    ctss = df[df["enzyme_isoform"] == "CTSS"].iloc[0]
    assert ctss["peptide"] == "VAVGSGSK"
    assert ctss["n_flank_15"] == "VAVG"
    assert ctss["c_flank_15"] == "SGSK"
    assert ctss["substrate_uniprot"] == "P61604"
    assert ctss["start_pos"] == 50
    assert ctss["eligibility_status"] == "admitted"
    assert ctss["ms_id_evidence"] == "msms"
    assert ctss["source_sha256"].startswith("a42b67a58666b5a6")

    lgmn = df[df["enzyme_isoform"] == "LGMN"].iloc[0]
    assert lgmn["source_organism"] == "Mus musculus"
    assert lgmn["eligibility_status"] == "theoretical_prediction_excluded"

    ctsb = df[df["enzyme_isoform"] == "CTSB"].iloc[0]
    assert ctsb["eligibility_status"] == "non_canonical_p1_p1prime"
    assert "P1'=AMC" in ctsb["peptide_modifications_raw"]


def test_registry_homogeneity_for_presto_and_mhcflurry():
    """Every ingestible dataset across both unified registries must declare complete provenance & stage scope."""
    from hitlist.quantitative_ms import (
        ingestible_quantitative_ms_datasets,
        load_quantitative_ms_registry,
    )

    pa_reg = load_processing_assays_registry()
    for ds_id in ingestible_processing_assay_datasets():
        entry = pa_reg[ds_id]
        assert entry.get("processing_pathway") in PROCESSING_PATHWAY_VALUES, ds_id
        assert entry.get("extraction_method") in EXTRACTION_METHOD_VALUES, ds_id
        assert entry.get("source_organism") or entry.get("organism_name"), ds_id
        assert (
            entry.get("source_assets") or entry.get("table_s1_alleles") or entry.get("epitopes")
        ), ds_id
        for asset in entry.get("source_assets") or ():
            assert "media.springernature.com" not in str(asset.get("url") or ""), ds_id
            if asset.get("remote_zip_members"):
                for member in asset["remote_zip_members"]:
                    assert member.get("sha256"), (ds_id, member.get("filename"))
            else:
                assert asset.get("sha256"), ds_id

    qms_reg = load_quantitative_ms_registry()
    for ds_id in ingestible_quantitative_ms_datasets():
        entry = qms_reg[ds_id]
        assert entry.get("processing_pathway") in PROCESSING_PATHWAY_VALUES, ds_id
        assert entry.get("extraction_method") in EXTRACTION_METHOD_VALUES, ds_id
        assert entry.get("organism_name"), ds_id
        assert entry.get("instrument"), ds_id
        for asset in entry.get("source_assets") or ():
            assert "media.springernature.com" not in str(asset.get("url") or ""), ds_id
            if asset.get("remote_zip_members"):
                for member in asset["remote_zip_members"]:
                    assert member.get("sha256"), (ds_id, member.get("filename"))
            else:
                assert asset.get("sha256"), ds_id


def test_wang_2024_bat_and_wei_2021_swine_rpld_parsers(tmp_path: Path):
    from hitlist.processing_assays import (
        parse_wang_2024_bat_mhci_rpld,
        parse_wei_2021_swine_sla1_rpld,
    )

    bat_dir = tmp_path / "bat"
    bat_dir.mkdir()
    pd.DataFrame(
        [
            {
                "Fraction": 8,
                "Source File": "0101b.raw",
                "Peptide": "YVDDTQFVRF",
                "Scan": 18969,
                "Denovo Score": 99,
                "ALC (%)": 99,
                "z": 2,
                "RT": 42.78,
                "Area": 1.06e9,
                "PTM": "",
            },
            {
                "Fraction": 8,
                "Source File": "0101b.raw",
                "Peptide": "LOWSCOREAA",
                "Scan": 19000,
                "Denovo Score": 35,
                "ALC (%)": 35,
                "z": 2,
                "RT": 12.0,
                "Area": 100.0,
                "PTM": "",
            },
        ]
    ).to_csv(bat_dir / "Ptal-N-0101.csv", index=False)
    pd.DataFrame(
        [
            {
                "Fraction": 1,
                "Source File": "mylu_wt.raw",
                "Peptide": "M(+15.99)VDDTQFVRF",
                "Scan": 100,
                "Denovo Score": 92,
                "ALC (%)": 92,
                "z": 2,
                "RT": 30.1,
                "Area": 5.5e7,
                "PTM": "Oxidation (M)",
            }
        ]
    ).to_csv(bat_dir / "Mylu-B-67.csv", index=False)
    pd.DataFrame(
        [
            {
                "Fraction": 1,
                "Source File": "mylu_del.raw",
                "Peptide": "ALSDTQFVRF",
                "Scan": 200,
                "Denovo Score": 85,
                "ALC (%)": 85,
                "z": 2,
                "RT": 31.2,
                "Area": 0.0,
                "PTM": "",
            }
        ]
    ).to_csv(bat_dir / "Mylu-B-67-MQQPW.csv", index=False)

    bat = parse_wang_2024_bat_mhci_rpld(bat_dir)
    assert len(bat) == 3  # ALC < 50 row filtered out
    assert set(bat["mhc_species"]) == {"Pteropus alecto", "Myotis lucifugus"}
    assert set(bat["mhc_allele_set"]) == {"Ptal-N*01:01", "MyotisLucifugus-B*67:01"}
    assert (bat["processing_pathway"] == "purified_mhc_binding").all()
    assert (bat["mhc_construct"] == "soluble_recombinant").all()
    assert (bat["mhc_construct_architecture"] == "native_class1_heavy_b2m").all()
    # #1603: Wang 2024 refolded all three arms with shared Pteropus alecto B2M (XP_006920478.1 / 8HSM chain B)
    assert (bat["b2m_species"] == "Pteropus alecto").all()
    ptal_row = bat[bat["arm_id"] == "ptal_n0101_wt"].iloc[0]
    assert ptal_row["mhc_species"] == "Pteropus alecto"
    assert ptal_row["mhc_groove_species"] == "Pteropus alecto"
    assert ptal_row["mhc_stalk_species"] == "Pteropus alecto"
    assert ptal_row["b2m_species"] == "Pteropus alecto"
    del_row = bat[bat["arm_id"] == "mylu_b67_01_dmqqpw"].iloc[0]
    assert del_row["organism_name"] == "Myotis lucifugus"
    assert del_row["mhc_species"] == "Myotis lucifugus"
    assert del_row["mhc_groove_species"] == "Myotis lucifugus"
    assert del_row["mhc_stalk_species"] == "Myotis lucifugus"
    assert del_row["b2m_species"] == "Pteropus alecto"
    assert del_row["mhc_allele_set"] == "MyotisLucifugus-B*67:01"
    assert del_row["control_arm_id"] == "mylu_b67_01_wt"
    assert del_row["perturbation_mode"] == "loss_of_function"
    assert del_row["value_status"] == "zero_reported"
    wt_row = bat[bat["arm_id"] == "mylu_b67_01_wt"].iloc[0]
    assert wt_row["organism_name"] == "Myotis lucifugus"
    assert wt_row["mhc_species"] == "Myotis lucifugus"
    assert wt_row["mhc_groove_species"] == "Myotis lucifugus"
    assert wt_row["mhc_stalk_species"] == "Myotis lucifugus"
    assert wt_row["b2m_species"] == "Pteropus alecto"
    assert wt_row["mhc_allele_set"] == "MyotisLucifugus-B*67:01"
    assert wt_row["perturbation_mode"] == "none"
    assert wt_row["peptide"] == "MVDDTQFVRF"

    swine_dir = tmp_path / "swine"
    swine_dir.mkdir()
    for fname, pep, score in (
        ("SLA-1-0401.xlsx", "LTDLRHYGY", 99),
        ("SLA-1-0401R156A.xlsx", "LTVVALGHF", 98),
        ("SLA-1-1301.xlsx", "TPPAAVLLK", 97),
        ("SLA-1-1301F99Y.xlsx", "VN(+.98)N(+.98)TQFVRF", 99),
    ):
        pd.DataFrame(
            [
                {
                    "Scan": 1000,
                    "Source File": fname,
                    "Peptide": pep,
                    "Denovo Score": score,
                    "Tag Length": 9,
                    "m/z": 500.0,
                    "z": 2,
                    "RT": 35.0,
                    "Mass": 998.0,
                    "ppm": 0.5,
                    "PTM": "Deamidation (NQ)" if "+" in pep else "",
                    "local confidence (%)": "99 99 99 99 99 99 99 99 99",
                    "mode": "HCD",
                }
            ]
        ).to_excel(swine_dir / fname, index=False)

    swine = parse_wei_2021_swine_sla1_rpld(swine_dir)
    assert len(swine) == 4
    assert (swine["mhc_species"] == "Sus scrofa").all()
    assert set(swine["mhc_allele_set"]) == {
        "SLA-1*04:01",
        "SLA-1*04:01 R156A mutant",
        "SLA-1*13:01",
        "SLA-1*13:01 F99Y mutant",
    }
    f99y = swine[swine["arm_id"] == "sla_1_13_01_f99y"].iloc[0]
    assert f99y["peptide"] == "VNNTQFVRF"
    assert f99y["control_arm_id"] == "sla_1_13_01_wt"
    assert f99y["perturbation_mode"] == "allotype_variant"
