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

"""Tests for #1848 Phase 2c: expanded DIA immunopeptidomics cohorts with HLA + RNA-seq."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from hitlist.curation import load_ms_acquisition
from hitlist.quantitative_ms import (
    ingest_quantitative_ms_dataset,
    load_quantitative_ms_registry,
    validate_quantitative_ms_frame,
)
from hitlist.training_export import normalize_ms_acquisition_scheme


def test_phase2c_registry_and_ms_acquisition_entries() -> None:
    reg = load_quantitative_ms_registry()
    acq = load_ms_acquisition()
    acq_pmids = acq["pmids"] if isinstance(acq, dict) and "pmids" in acq else acq[0]

    expected: dict[str, int | None] = {
        "venafra_2026_bv173_diapasef": 42181250,
        "saprim_2023_mdamb231_dia": 37334365,
        "forster_2026_caski_directdia": 42551630,
        "temponeras_2023_a375_erap1_dia": 37134263,
        "croce_2025_jurkat_dia": 40498839,
        "stratikos_2025_a375_erap1_allotypes_dia": 41130749,
        "modc_2026_hladr_dia": None,
    }
    for ds_id, pmid in expected.items():
        assert ds_id in reg
        assert reg[ds_id]["ingestion_status"] == "ingestible"
        if pmid is not None:
            assert int(reg[ds_id]["pmid"]) == pmid
            assert pmid in acq_pmids
        else:
            assert reg[ds_id]["pmid"] is None
        for asset in reg[ds_id]["source_assets"]:
            assert len(str(asset["sha256"])) == 64
            assert int(asset["size_bytes"]) > 0


def test_parse_phase2c_dia_cohorts_fixtures(tmp_path: Path) -> None:
    # 1. Venafra 2026 BV-173 timsTOF SCP dia-PASEF
    d_bv = tmp_path / "bv173"
    d_bv.mkdir()
    pd.DataFrame(
        {
            "Run": [
                "20250213_TIMS01scp_MW_SA_CTRL_1_S4-C1_1_10552",
                "20250213_TIMS01scp_MW_SA_IMA_1_S4-C5_1_10561",
                "20250213_TIMS01scp_MW_SA_CTRL_1_S4-C1_1_10552",
                "20250213_TIMS01scp_MW_SA_CTRL_1_S4-C1_1_10552",
            ],
            "Stripped.Sequence": ["GILGFVFTL", "GILGFVFTL", "DECOYPEPT", "LGGNEQVTR"],
            "Modified.Sequence": ["GILGFVFTL", "(UniMod:1)GILGFVFTL", "DECOYPEPT", "LGGNEQVTR"],
            "Precursor.Charge": [2, 2, 2, 2],
            "Decoy": [0, 0, 1, 0],
            "Protein.Ids": ["P12345", "P12345", "REV_1", "Biognosys_iRT"],
            "Genes": ["GENE1", "GENE1", "", ""],
            "RT": [19.2, 19.3, 10.0, 12.1],
            "iRT": [42.0, 42.1, 10.0, -24.9],
            "Predicted.iRT": [41.9, 42.0, 10.0, -25.0],
            "IM": [0.95, 0.96, 0.90, 0.88],
            "Precursor.Quantity": [15000.0, 28000.0, 100.0, 99000.0],
            "Q.Value": [0.001, 0.002, 0.5, 0.0005],
            "PEP": [0.002, 0.003, 0.9, 0.001],
        }
    ).to_parquet(d_bv / "report.parquet", index=False)
    df_bv = ingest_quantitative_ms_dataset("venafra_2026_bv173_diapasef", d_bv)
    validate_quantitative_ms_frame(df_bv)
    assert len(df_bv) == 3  # Decoy dropped
    ima = df_bv.loc[df_bv["condition_id"] == "venafra2026_bv173_imatinib"].iloc[0]
    assert ima["cell_line_name"] == "BV-173"
    assert ima["control_condition_id"] == "venafra2026_bv173_ctrl"
    assert normalize_ms_acquisition_scheme(str(ima["acquisition_mode"])) == "dia_pasef"
    assert ima["ion_mobility_inv_k0"] == pytest.approx(0.96)
    assert (
        df_bv.loc[df_bv["peptide"] == "LGGNEQVTR"].iloc[0]["eligibility_status"]
        == "technical_standard_irt"
    )

    # 2. SAPrIm 2023 MDA-MB-231 Spectronaut DIA
    d_sap = tmp_path / "saprim"
    d_sap.mkdir()
    pd.DataFrame(
        {
            "EG.PrecursorId": ["_GLPLLPPPLL_.2", "_AM[Oxidation (M)]VLLPPPL_.1"],
            "[1] 1e7_Rep1.EG.TotalQuantity (Settings)": [120000.0, float("nan")],
            "[4] 5e5_Rep1.EG.TotalQuantity (Settings)": [0.0, 45000.0],
        }
    ).to_csv(
        d_sap / "Method_paper_final_2_Report_Peptide_Quant_Pivot.xls",
        sep="\t",
        index=False,
    )
    df_sap = ingest_quantitative_ms_dataset("saprim_2023_mdamb231_dia", d_sap)
    validate_quantitative_ms_frame(df_sap)
    assert len(df_sap) == 2
    assert set(df_sap["cell_line_name"]) == {"MDA-MB-231"}
    ox = df_sap.loc[df_sap["peptide"] == "AMVLLPPPL"].iloc[0]
    assert ox["precursor_charge"] == "1"
    assert ox["peptide_modifications"] == "met_ox"

    # 3. Förster 2026 CaSki / W12-20861 / Goerke Exploris 480 directDIA
    d_for = tmp_path / "forster"
    d_for.mkdir()
    pd.DataFrame(
        {
            "R.FileName": ["OE2-20230414_008_DIA", "OE2-20230414_008_DIA"],
            "PG.ProteinGroups": ["P11111", "REV_1"],
            "PG.Genes": ["G1", ""],
            "PG.Organisms": ["Homo sapiens", "Homo sapiens"],
            "PEP.MS1Quantity": [10000.0, 100.0],
            "PEP.MS2Quantity": [22000.0, 100.0],
            "EG.IsDecoy": [False, True],
            "EG.PrecursorId": ["_RTYDREGFKK_.2", "_DECOYPEP_.2"],
            "EG.Qvalue": [1e-5, 0.5],
            "EG.MeanApexRT": [34.2, 10.0],
        }
    ).to_csv(d_for / "immunopeptidome_context_abcd_spectronaut.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "R.FileName": ["OE2-20230203_017_DIA"],
            "PG.ProteinGroups": ["P03126"],
            "PG.Genes": ["E6"],
            "PG.Organisms": ["Human papillomavirus type 16"],
            "PEP.MS1Quantity": [5000.0],
            "PEP.MS2Quantity": [8000.0],
            "EG.IsDecoy": [False],
            "EG.PrecursorId": ["_DAIKVLQC[Carbamidomethyl (C)]_.2"],
            "EG.Qvalue": [2e-6],
            "EG.MeanApexRT": [41.5],
        }
    ).to_csv(d_for / "immunopeptidome_context_e_spectronaut.tsv", sep="\t", index=False)
    df_for = ingest_quantitative_ms_dataset("forster_2026_caski_directdia", d_for)
    validate_quantitative_ms_frame(df_for)
    assert len(df_for) == 2
    caski = df_for.loc[df_for["cell_line_name"] == "CaSki"].iloc[0]
    assert "HLA-A*03:01" in caski["mhc_allele_set"]
    w12 = df_for.loc[df_for["cell_line_name"] == "W12-20861"].iloc[0]
    assert w12["source_organism"] == "Human papillomavirus 16"
    assert w12["mhc_allele_set"] == ""

    # 4. Temponeras 2023 A-375 ERAP1 directDIA
    d_tmp = tmp_path / "temponeras"
    d_tmp.mkdir()
    (d_tmp / "Search_Results.txt").write_text(
        "\tWT\tKO\tInhibitor\n"
        '"PEP,StrippedSequence"\t"[1] 15316_1,raw,PEP,MS2Quantity"\t"[2] 15318_1,raw,PEP,MS2Quantity"\t"[3] 15315_1,raw,PEP,MS2Quantity"\n'
        "AEVEPGVHL\t100000\t250000\t0\n",
        encoding="utf-8",
    )
    df_tmp = ingest_quantitative_ms_dataset("temponeras_2023_a375_erap1_dia", d_tmp)
    validate_quantitative_ms_frame(df_tmp)
    assert len(df_tmp) == 2
    ko = df_tmp.loc[df_tmp["condition_id"] == "temponeras2023_a375_erap1_ko"].iloc[0]
    assert ko["absent_machinery"] == "ERAP1"
    # Locale-corrupted intensities are quarantined to presence-only (#1875).
    assert pd.isna(ko["quantitative_value"])
    assert ko["control_condition_id"] == ""
    assert ko["measurement_unit"] == "unknown"

    # 5. Croce 2025 Jurkat ± HLA-A*02:01 DIA
    d_cr = tmp_path / "croce"
    d_cr.mkdir()
    with zipfile.ZipFile(d_cr / "Search_.zip", "w") as zf:
        zf.writestr(
            "Search_/List of samples.txt",
            "Raw file\tSample name\tMS\tIon sampling method\tiRT\tComment\n"
            "20241111_DIA_COL059-00001-HLAIp_R03\tJurkat_A02_Neg1\tMS Eclipse\tDIA\tY\t\n"
            "20241111_DIA_COL059-00004-HLAIp_R03\tJurkat_A02_Pos1\tMS Eclipse\tDIA\tY\t\n",
        )
        zf.writestr(
            "Search_/Report_Analysis/20241121_103924_Pfeller_DIA_PanLib_Report.tsv",
            "PEP.StrippedSequence\tfilter\tPEP.AllOccurringProteinAccessions\t"
            "[1] 20241111_DIA_COL059-00001-HLAIp_R03.raw.EG.ApexRT\t"
            "[2] 20241111_DIA_COL059-00004-HLAIp_R03.raw.EG.ApexRT\t"
            "[1] 20241111_DIA_COL059-00001-HLAIp_R03.raw.EG.Qvalue\t"
            "[2] 20241111_DIA_COL059-00004-HLAIp_R03.raw.EG.Qvalue\t"
            "[1] 20241111_DIA_COL059-00001-HLAIp_R03.raw.EG.TotalQuantity (Settings)\t"
            "[2] 20241111_DIA_COL059-00004-HLAIp_R03.raw.EG.TotalQuantity (Settings)\n"
            "GILGFVFTL\t1\tP03485\tFiltered\t25.5\tFiltered\t0.0001\tFiltered\t9000.0\n"
            "SLYNTVATL\t0\tP00000\t10.0\t10.0\t0.01\t0.01\t500.0\t500.0\n",
        )
    df_cr = ingest_quantitative_ms_dataset("croce_2025_jurkat_dia", d_cr)
    validate_quantitative_ms_frame(df_cr)
    assert len(df_cr) == 1
    pos = df_cr.iloc[0]
    assert pos["cell_line_name"] == "Jurkat"
    assert pos["mhc_allele_set"].startswith("HLA-A*02:01;")
    assert pos["control_condition_id"] == "croce2025_jurkat_a02_neg"
    assert pos["retention_time_min"] == pytest.approx(25.5)

    # 6. Nikopaschou/Stratikos 2025 A-375 ERAP1 Allotypes 2 vs 10
    d_st = tmp_path / "stratikos"
    d_st.mkdir()
    pd.DataFrame(
        {
            "Sample": ["20991_1.raw", "20992_1.raw"],
            "Condition": ["Allotype 2", "Allotype 10"],
            "Biological Replicate": [1, 1],
            "Technical Replicate": [1, 1],
        }
    ).to_excel(d_st / "key_ERAP1_allotypes.xlsx", index=False)
    pd.DataFrame(
        {
            "Protein.Ids": ["P08670"],
            "Genes": ["VIM"],
            "Stripped.Sequence": ["EEIAFLKKL"],
            "Modified.Sequence": ["EEIAFLKKL"],
            "Precursor.Charge": [2],
            r"Y:\HF_X_2024\DIA\20991_1.raw": [81000.0],
            r"Y:\HF_X_2024\DIA\20992_1.raw": [42000.0],
        }
    ).to_csv(d_st / "report.pr_matrix.tsv", sep="\t", index=False)
    df_st = ingest_quantitative_ms_dataset("stratikos_2025_a375_erap1_allotypes_dia", d_st)
    validate_quantitative_ms_frame(df_st)
    assert len(df_st) == 2
    a10 = df_st.loc[df_st["condition_id"] == "stratikos2025_a375_erap1_allotype10"].iloc[0]
    assert a10["control_condition_id"] == "stratikos2025_a375_erap1_allotype2"
    assert a10["cell_line_name"] == "A-375"

    # 7. MoDC 2026 HLA-DR Class II DIA (Excel locale-corrupted RT/Q.Value/quantity guard, #1875)
    d_dc = tmp_path / "modc"
    d_dc.mkdir()
    pd.DataFrame(
        {
            "Run": ["DC2303C_R03", "DC2303P_R03", "DC2303P_R03", "DC2303P_R03"],
            "Protein.Ids": ["P28482", "P28482", "P28482", "P28482"],
            "Genes": ["MAPK1", "MAPK1", "MAPK1", "MAPK1"],
            "Modified.Sequence": [
                "AAAAAAGAGPEMVRGQVF",
                "(UniMod:1)AAAAAAGAGPEMVRGQVF",
                "CORRUPTEDQVALPEP",
                "HIGHQVALPEPTIDE",
            ],
            "Stripped.Sequence": [
                "AAAAAAGAGPEMVRGQVF",
                "AAAAAAGAGPEMVRGQVF",
                "CORRUPTEDQVALPEP",
                "HIGHQVALPEPTIDE",
            ],
            "Precursor.Charge": [2, 2, 2, 2],
            "Precursor.Quantity": [615000.0, 912000.0, 880000000.0, 5000.0],
            "Q.Value": [0.004, 0.005, 4572193.0, 0.05],
            "PEP": [0.01, 0.02, 0.005, 0.2],
            "RT": [5972093964.0, 42.5, 45.0, 30.0],
        }
    ).to_excel(d_dc / "report_original_all.xlsx", index=False)
    df_dc = ingest_quantitative_ms_dataset("modc_2026_hladr_dia", d_dc)
    validate_quantitative_ms_frame(df_dc)
    assert (
        len(df_dc) == 3
    )  # Valid Q.Value=0.05 dropped; Excel-corrupted Q.Value>1.0 recovered (#1875)
    ctrl_dc = df_dc.loc[df_dc["condition_id"] == "modc2026_dc2303_control"].iloc[0]
    puls_dc = df_dc.loc[
        (df_dc["condition_id"] == "modc2026_dc2303_pulsed")
        & (df_dc["peptide"] == "AAAAAAGAGPEMVRGQVF")
    ].iloc[0]
    corrupt_q = df_dc.loc[df_dc["peptide"] == "CORRUPTEDQVALPEP"].iloc[0]
    assert pd.isna(ctrl_dc["retention_time_min"])  # Corrupted 5.97e9 RT masked to NaN
    assert puls_dc["retention_time_min"] == pytest.approx(42.5)
    assert pd.isna(corrupt_q["identification_qvalue"])  # Corrupted Q.Value > 1.0 masked to NaN
    assert puls_dc["mhc_class"] == "II"
    assert puls_dc["ip_antibody"] == "L243"
    assert pd.isna(
        puls_dc["quantitative_value"]
    )  # Corrupted Precursor.Quantity quarantined (#1875)
    assert puls_dc["control_condition_id"] == ""
