"""Tests for #1126: Birnbaum Lab yeast-display scMHC-II/I, decoupled peptide display & construct architecture."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.processing_assays import (
    MHC_CONSTRUCT_ARCHITECTURE_VALUES,
    MHC_CONSTRUCT_VALUES,
    PROCESSING_ASSAY_COLUMNS,
    SCHEMA_VERSION,
    derive_grooves_on_same_chain,
    derive_mhc_construct_architecture,
    derive_peptide_covalently_tethered,
    ingestible_processing_assay_datasets,
    load_processing_assays_registry,
    parse_holec_2025_sct_class1_yeast,
    parse_huisman_2022_pathogen_scmhc2,
    parse_huisman_2023_peptide_display_mhc2,
    parse_rappazzo_2020_scmhc2_yeast,
    validate_processing_assays_frame,
)


def test_schema_v4_construct_architecture_columns_and_helpers():
    assert SCHEMA_VERSION >= 4
    assert "yeast_display_decoupled_peptide" in MHC_CONSTRUCT_VALUES
    assert {
        "native_class1_heavy_b2m",
        "native_class2_heterodimer",
        "engineered_single_chain_class2",
        "engineered_single_chain_trimer_class1",
        "engineered_disulfide_empty_class1",
        "chimeric_groove_swap",
        "unknown",
    } <= MHC_CONSTRUCT_ARCHITECTURE_VALUES
    for col in (
        "mhc_construct_architecture",
        "grooves_on_same_chain",
        "peptide_covalently_tethered",
        "display_enrichment_score",
        "enrichment_round",
    ):
        assert col in PROCESSING_ASSAY_COLUMNS

    assert (
        derive_mhc_construct_architecture("yeast_display_single_chain", "II")
        == "engineered_single_chain_class2"
    )
    assert (
        derive_mhc_construct_architecture("yeast_display_single_chain", "I")
        == "engineered_single_chain_trimer_class1"
    )
    assert (
        derive_mhc_construct_architecture("yeast_display_decoupled_peptide", "II")
        == "native_class2_heterodimer"
    )
    assert (
        derive_mhc_construct_architecture("disulfide_empty_recombinant", "I")
        == "engineered_disulfide_empty_class1"
    )
    assert derive_grooves_on_same_chain("engineered_single_chain_class2") is True
    assert derive_grooves_on_same_chain("engineered_single_chain_trimer_class1") is True
    assert derive_grooves_on_same_chain("native_class2_heterodimer") is False
    assert derive_grooves_on_same_chain("unknown") is None
    assert derive_peptide_covalently_tethered("yeast_display_single_chain") is True
    assert derive_peptide_covalently_tethered("yeast_display_decoupled_peptide") is False
    assert derive_peptide_covalently_tethered("soluble_recombinant") is False
    assert derive_peptide_covalently_tethered("unknown") is None


def test_registry_contains_1126_verified_ingestible_and_audit_entries():
    reg = load_processing_assays_registry()
    ingestible = set(ingestible_processing_assay_datasets())

    expected_ingestible = {
        "rappazzo_2020_scmhc2_yeast": 32887877,
        "huisman_2022_pathogen_scmhc2": 35781135,
        "huisman_2023_peptide_display_mhc2": 36649909,
        "holec_2025_sct_class1_yeast": 41264236,
    }
    for ds_id, pmid in expected_ingestible.items():
        assert ds_id in reg
        assert ds_id in ingestible
        entry = reg[ds_id]
        assert int(entry["pmid"]) == pmid
        assert entry["mhc_construct_architecture"] in MHC_CONSTRUCT_ARCHITECTURE_VALUES
        assets = entry.get("source_assets") or []
        assert assets
        for asset in assets:
            assert asset["url"].startswith("https://")
            assert len(asset["sha256"]) == 64

    expected_audits = {
        "birnbaum_2014_scmhc2_tcr": 24855945,
        "starwalt_2003_scmhc2_yeast": 12676983,
        "wen_2008_2011_scmhc2_yeast": 18448115,
        "chimeric_groove_and_pocket_mutants_survey": 28636952,
    }
    for ds_id, pmid in expected_audits.items():
        assert ds_id in reg
        assert ds_id not in ingestible
        assert int(reg[ds_id]["pmid"]) == pmid


def test_parse_rappazzo_2020_scmhc2_yeast_fixture(tmp_path: Path):
    wb4 = openpyxl.Workbook()
    ws = wb4.active
    assert ws is not None
    ws.title = "Sheet1"
    row1 = [None] * 24
    row1[0] = "HLA-DR401 randomized 9mer library (selected with HLA-DM addition)"
    row1[6] = "HLA-DR401 randomized 9mer library (selected without HLA-DM addition)"
    row1[12] = "HLA-DR401 randomized 13mer library"
    row1[18] = "HLA-DR402 randomized 9mer library"
    ws.append(row1)
    ws.append([f"Round {r}" for _ in range(4) for r in range(6)])
    # Row 3: peptides across rounds (AAYRTGLSNLCWEEG reaches R4, AALVLQHTDLCWEEG reaches R5, R2-only skipped)
    r3 = [None] * 24
    r3[2] = "AADSLQLERSEWEEG"  # max_round=2 -> excluded at min_round=4
    r3[4] = "AAYRTGLSNLCWEEG"  # DR401 +DM R4
    r3[5] = "AALVLQHTDLCWEEG"  # DR401 +DM R5
    r3[11] = "AAWAGMPNCGTWEEG"  # DR401 -DM R5
    r3[17] = "ASSYMRLQNSLISRG"  # DR401 13mer R5
    r3[23] = "AAGGLWRSRQAWEEG"  # DR402 R5
    ws.append(r3)
    # Row 4: same peptide in R4 and R5 -> deduplicated to max_round=5
    r4 = [None] * 24
    r4[4] = "AALVLQHTDLCWEEG"
    ws.append(r4)
    wb4.save(tmp_path / "41467_2020_18204_MOESM4_ESM.xlsx")

    wb6 = openpyxl.Workbook()
    ws6 = wb6.active
    assert ws6 is not None
    ws6.title = "Fig3B"
    ws6.append(["Peptide", "IEDB Consensus Rank (%)", "Measured IC50 (nM)"])
    ws6.append(["APKYVKQNTLKLATG (HA peptide)", 1.4, 75.95])
    ws5f = wb6.create_sheet("Fig5F")
    ws5f.append(["Peptide", "Estimated IC50 (nM)"])
    ws5f.append(["AALDAHRDHMAWEEG", "< 10"])
    wb6.save(tmp_path / "41467_2020_18204_MOESM6_ESM.xlsx")

    df = parse_rappazzo_2020_scmhc2_yeast(tmp_path)
    validate_processing_assays_frame(df)
    assert len(df) == 7  # 5 scMHC-II yeast rows + 2 soluble IC50 rows

    yeast = df[df["endpoint"].eq("yeast_display_mhc_binding")]
    assert len(yeast) == 5
    assert set(yeast["mhc_construct_architecture"]) == {"engineered_single_chain_class2"}
    assert set(yeast["cell_line_name"]) == {"Saccharomyces_cerevisiae_RJY100"}
    assert set(yeast["grooves_on_same_chain"]) == {True}
    assert set(yeast["peptide_covalently_tethered"]) == {True}
    assert "AADSLQLERSEWEEG" not in set(yeast["peptide"])
    dr401_plus = yeast[yeast["arm_id"].eq("dr401_9mer_plus_dm")].set_index("peptide")
    assert int(dr401_plus.loc["AALVLQHTDLCWEEG", "enrichment_round"]) == 5
    assert int(dr401_plus.loc["AAYRTGLSNLCWEEG", "enrichment_round"]) == 4
    assert dr401_plus.loc["AALVLQHTDLCWEEG", "control_arm_id"] == "dr401_9mer_minus_dm"
    dr401_minus = yeast[yeast["arm_id"].eq("dr401_9mer_minus_dm")]
    assert list(dr401_minus["absent_machinery"]) == ["HLA-DM"]

    ic50 = df[df["endpoint"].eq("mhc_binding_ic50")].set_index("peptide")
    assert set(ic50["mhc_construct_architecture"]) == {"native_class2_heterodimer"}
    assert set(ic50["cell_line_name"]) == {"cell_free_recombinant"}
    assert set(ic50["grooves_on_same_chain"]) == {False}
    assert set(ic50["peptide_covalently_tethered"]) == {False}
    assert ic50.loc["APKYVKQNTLKLATG", "quant_value"] == pytest.approx(75.95)
    assert ic50.loc["AALDAHRDHMAWEEG", "qualifier"] == "<"
    assert ic50.loc["AALDAHRDHMAWEEG", "lod_basis"] == "reported_lod"


def test_parse_huisman_2022_pathogen_scmhc2_fixture(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "1A-SARS-CoV-2+SARS-CoV"
    ws1.append(
        [
            "name",
            "dna",
            "doped_match",
            "aa",
            *[f"c{i}" for i in range(4, 40)],
        ]
    )
    # Viral binder for DR401 (uR3pos=31, uR3neg=1 -> log2(32/2)=4.0), non-binder for DR402 (uR3pos=0, uR3neg=15 -> log2(1/16)=-4.0), R0-only below_lod for DR404
    r_viral = [0] * 40
    r_viral[0] = "MESLVPGFNEKTHVQ"
    r_viral[1] = "ATG" * 15
    r_viral[2] = 0
    r_viral[3] = "MESLVPGFNEKTHVQ"
    r_viral[19] = 10  # uR0 401
    r_viral[20] = 10  # uR0 402
    r_viral[21] = 10  # uR0 404 (no R3/R4 reads -> below_lod)
    r_viral[34] = 31  # uR3pos 401
    r_viral[37] = 1  # uR3neg 401
    r_viral[35] = 0  # uR3pos 402
    r_viral[38] = 15  # uR3neg 402
    ws1.append(r_viral)
    # Random doped background (must be excluded)
    r_bg = [0] * 40
    r_bg[0] = "bg"
    r_bg[2] = "match"
    r_bg[3] = "AAAAAAAAAAAAAAA"
    r_bg[34] = 99
    ws1.append(r_bg)

    ws2 = wb.create_sheet("1C-Dengue")
    ws2.append(["dna", "name", "aa", *[f"c{i}" for i in range(3, 27)]])
    r_den = [0] * 27
    r_den[0] = "ATG" * 15
    r_den[1] = "zika_15mer"
    r_den[2] = "MNQRKKVVRPPFNML"
    r_den[13] = 5  # uR0 401
    r_den[23] = 7  # uR3pos 401
    r_den[25] = 1  # uR3neg 401
    ws2.append(r_den)
    r_den_bg = [0] * 27
    r_den_bg[1] = 0
    r_den_bg[2] = "GGGGGGGGGGGGGGG"
    r_den_bg[23] = 50
    ws2.append(r_den_bg)

    xlsx_path = tmp_path / "elife-78589-supp1-v2.xlsx"
    wb.save(xlsx_path)

    df = parse_huisman_2022_pathogen_scmhc2(xlsx_path)
    validate_processing_assays_frame(df)
    assert len(df) == 4  # 3 SARS-CoV alleles + 1 Zika 401 (402 had 0 reads across all cols)
    assert "AAAAAAAAAAAAAAA" not in set(df["peptide"])
    assert "GGGGGGGGGGGGGGG" not in set(df["peptide"])
    assert set(df["mhc_construct_architecture"]) == {"engineered_single_chain_class2"}
    assert set(df["cell_line_name"]) == {"Saccharomyces_cerevisiae_RJY100"}
    assert set(df["grooves_on_same_chain"]) == {True}
    assert set(df["peptide_covalently_tethered"]) == {True}

    idx = df.set_index(["arm_id", "peptide"])
    assert idx.loc[
        ("sars_cov_drb10401", "MESLVPGFNEKTHVQ"), "display_enrichment_score"
    ] == pytest.approx(4.0)
    assert idx.loc[
        ("sars_cov_drb10402", "MESLVPGFNEKTHVQ"), "display_enrichment_score"
    ] == pytest.approx(-4.0)
    assert idx.loc[("sars_cov_drb10404", "MESLVPGFNEKTHVQ"), "value_status"] == "below_lod"
    assert idx.loc[("dengue_zika_drb10401", "MNQRKKVVRPPFNML"), "source_organism"] == "Zika virus"
    assert idx.loc[
        ("dengue_zika_drb10401", "MNQRKKVVRPPFNML"), "display_enrichment_score"
    ] == pytest.approx(2.0)


def test_parse_huisman_2023_peptide_display_mhc2_fixture(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws_enr = wb.active
    assert ws_enr is not None
    ws_enr.title = "Enriched"
    ws_enr.append([f"h{i}" for i in range(23)])
    row = [None] * 23
    row[0], row[1], row[2] = "AAASSAPSESSRT", 10, 4
    row[4], row[5], row[6] = "AAADTATNDPQTS", 20, 5
    row[8], row[9], row[10] = "AAAFLVWTKWKAS", 15, 4
    row[12], row[13], row[14] = "AAAPGNGRPARAW", 8, 6
    row[16], row[17], row[18] = "AAASSAPSESSRT", 12, 3
    row[20], row[21], row[22] = "AAAPLWKLFWLLS", 5, 7
    ws_enr.append(row)

    ws_unsel = wb.create_sheet("Unselected")
    ws_unsel.append(["Unselected Round 0", "Read counts"])
    ws_unsel.append(["****PVKAPSTWQ", 5])
    ws_unsel.append(["AAASSAPSESSRT", 2])
    ws_unsel.append(["AAADTATNDPQTS", 4])

    inner_xlsx = tmp_path / "mmc1.xlsx"
    wb.save(inner_xlsx)
    zip_path = tmp_path / "PMC9971316_supplementaryFiles.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(inner_xlsx, arcname="mmc1.xlsx")

    df = parse_huisman_2023_peptide_display_mhc2(zip_path)
    validate_processing_assays_frame(df)
    assert len(df) == 6
    assert set(df["mhc_construct"]) == {"yeast_display_decoupled_peptide"}
    assert set(df["mhc_construct_architecture"]) == {"native_class2_heterodimer"}
    assert set(df["cell_line_name"]) == {"Saccharomyces_cerevisiae_RJY100"}
    assert set(df["grooves_on_same_chain"]) == {False}
    assert set(df["peptide_covalently_tethered"]) == {False}
    assert {
        "HLA-DRB1*04:01",
        "HLA-DRB1*15:01",
        "HLA-DPA1*01:03/DPB1*04:01",
        "HLA-DQA1*01:02/DQB1*06:02",
        "HLA-DQA1*01:02/DQB1*06:03",
    } == set(df["mhc_allele_set"])
    assert df["display_enrichment_score"].notna().all()
    assert set(df["enrichment_round"]) == {3}


def test_parse_holec_2025_sct_class1_yeast_fixture(tmp_path: Path):
    csv_path = tmp_path / "twist_ladder_complete.csv"
    pd.DataFrame(
        [
            {
                "Unnamed: 0": "*****",
                "pset": "Neg",
                "49": 1e-4,
                "51": 1e-4,
                "52": 0.0,
                "93": 1e-4,
                "95": 1e-4,
                "96": 0.0,
            },
            {
                "Unnamed: 0": "GILGFVFTL",
                "pset": "IEDB",
                "49": 8e-4,
                "51": 1e-4,
                "52": 1e-4,
                "93": 0.0,
                "95": 1e-4,
                "96": 1e-4,
            },
            {
                "Unnamed: 0": "AAAAAAAAA",
                "pset": "Neg",
                "49": 0.0,
                "51": 1e-4,
                "52": 1e-4,
                "93": 2e-4,
                "95": 1e-4,
                "96": 1e-4,
            },
        ]
    ).to_csv(csv_path, index=False)

    df = parse_holec_2025_sct_class1_yeast(csv_path)
    validate_processing_assays_frame(df)
    assert len(df) == 4  # 2 canonical peptides x 2 present alleles (A*02:01 & C*12:02)
    assert set(df["mhc_construct_architecture"]) == {"engineered_single_chain_trimer_class1"}
    # Holec 2025 (PMC12663924) does not specify RJY100 vs EBY100 -> left unresolved (#1245)
    assert set(df["cell_line_name"]) == {""}
    assert set(df["grooves_on_same_chain"]) == {True}
    assert set(df["peptide_covalently_tethered"]) == {True}
    assert set(df["b2m_species"]) == {"Homo sapiens"}

    idx = df.set_index(["mhc_allele_set", "peptide"])
    assert idx.loc[("HLA-A*02:01", "GILGFVFTL"), "display_enrichment_score"] == pytest.approx(2.0)
    assert idx.loc[("HLA-A*02:01", "AAAAAAAAA"), "value_status"] == "below_lod"
    assert math.isnan(float(idx.loc[("HLA-A*02:01", "AAAAAAAAA"), "display_enrichment_score"]))
    assert idx.loc[("HLA-C*12:02", "AAAAAAAAA"), "display_enrichment_score"] == pytest.approx(0.0)


def test_validate_rejects_inconsistent_single_chain_topology(tmp_path: Path):
    csv_path = tmp_path / "twist_ladder_complete.csv"
    pd.DataFrame(
        [{"Unnamed: 0": "GILGFVFTL", "pset": "IEDB", "49": 4e-4, "51": 1e-4, "52": 1e-4}]
    ).to_csv(csv_path, index=False)
    df = parse_holec_2025_sct_class1_yeast(csv_path)

    bad_sc = df.copy()
    bad_sc["grooves_on_same_chain"] = False
    with pytest.raises(ValueError, match="grooves_on_same_chain=False"):
        validate_processing_assays_frame(bad_sc)

    bad_rnd = df.copy()
    bad_rnd["enrichment_round"] = -1
    with pytest.raises(ValueError, match="negative enrichment_round"):
        validate_processing_assays_frame(bad_rnd)
