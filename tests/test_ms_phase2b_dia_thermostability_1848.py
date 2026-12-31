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

"""Tests for #1848 Phase 2b: DIA, high-yield MS modalities, and immunopeptidome thermostability."""

from __future__ import annotations

import gzip
import itertools
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from hitlist.curation import load_ms_acquisition
from hitlist.quantitative_ms import (
    ingest_quantitative_ms_dataset,
    load_quantitative_ms_registry,
    validate_quantitative_ms_frame,
)
from hitlist.release.collate import (
    MhcCatalogBuilder,
    SampleRegistry,
    _FactParquetWriter,
    _stream_quantitative_ms,
    _TrainingSetOverlapIndex,
)
from hitlist.training_export import (
    normalize_ms_acquisition_scheme,
    normalize_ms_fragmentation_mode,
    normalize_ms_prep_protocol,
)


def test_phase2b_registry_and_ms_acquisition_entries() -> None:
    reg = load_quantitative_ms_registry()
    acq = load_ms_acquisition()
    acq_pmids = acq["pmids"] if isinstance(acq, dict) and "pmids" in acq else acq[0]

    expected: dict[str, int | None] = {
        "jappe_2020_thermostability_dia": 33298915,
        "dc24_2026_zenoswath_thermostability": 43223375,
        "dc24_2026_mrmhr_thermostability": 43223375,
        "hla_ligand_atlas_2025_dia": 40887106,
        "c1r_2023_dia_purcell": 36796644,
        "santambrogio_2021_mouse_iab_dia": 33725478,
        "excedion_2025_ethcd_hla": 40812732,
        "panc1_2025_zenoswath_brp": 40639727,
        "zenotof_2026_excid_phospho": None,
        "impens_2026_micro_ip_timstof": 42155729,
        "dmso_2026_hla_supercharging": 41893728,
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


def test_parse_jappe_2020_thermostability_dia_fixture(tmp_path: Path) -> None:
    (tmp_path / "Skyline_report_thermal_stability_A0201.csv").write_text(
        "Peptide;37_r1 Library Dot Product;37_r1 Peptide Retention Time;37_r1 Total Area;"
        "53_r1 Library Dot Product;53_r1 Peptide Retention Time;53_r1 Total Area\n"
        "LGGNEQVTR;0.95;21.5;100000;0.92;21.4;98000\n"
        "GILGFVFTL;0.96;45.2;500000;0.65;45.1;12000\n",
        encoding="utf-8",
    )
    (tmp_path / "Report_incubationtime_test_C1R-A2data_A2B7blib_20191212.csv").write_text(
        "Peptide Sequence;37C_5min_DIA-r1 Library Dot Product;37C_5min_DIA-r1 Peptide Retention Time;"
        "37C_5min_DIA-r1 Total Area;60C_5min_DIA-r1 Library Dot Product;"
        "60C_5min_DIA-r1 Peptide Retention Time;60C_5min_DIA-r1 Total Area\n"
        "SIINFEKL;0,98;33,5;250000;0,88;33,4;120000\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "Peptide": ["AM(+15.99)GILGFVL"],
            "RT": [28.5],
            "Area C1R-A2_BB7.2_20160713": [850000.0],
            "Accession": ["sp|P12345|G1_HUMAN"],
            "PTM": ["Oxidation (M)"],
        }
    ).to_csv(tmp_path / "PEAKS_C1R-A0201_BB7.2_FDR1.csv", index=False)

    df = ingest_quantitative_ms_dataset("jappe_2020_thermostability_dia", tmp_path)
    validate_quantitative_ms_frame(df)
    assert df["measurement_id"].is_unique

    # Biognosys iRT tagged technical_standard_irt
    irt = df.loc[df["peptide"] == "LGGNEQVTR"]
    assert set(irt["eligibility_status"]) == {"technical_standard_irt"}
    # dotP < 0.8 at 53C must become missing + NaN quantitative_value
    low_dotp = df.loc[(df["peptide"] == "GILGFVFTL") & (df["temperature_c"] == 53.0)].iloc[0]
    assert low_dotp["value_status"] == "missing"
    assert pd.isna(low_dotp["quantitative_value"])
    assert low_dotp["control_condition_id"] == "jappe2020_a0201_37c_10min"
    # Comma-decimal pilot parsed cleanly with incubation_time_min=5.0
    pilot = df.loc[(df["peptide"] == "SIINFEKL") & (df["temperature_c"] == 60.0)].iloc[0]
    assert pilot["incubation_time_min"] == 5.0
    assert pilot["retention_time_min"] == pytest.approx(33.4)
    # PEAKS DDA library parsed with BB7.2 and PTM normalization
    dda = df.loc[df["acquisition_mode"] == "DDA"].iloc[0]
    assert dda["ip_antibody"] == "BB7.2"
    assert dda["peptide"] == "AMGILGFVL"
    assert dda["peptide_modifications"] == "met_ox"


def test_parse_dc24_2026_zenoswath_and_mrmhr_fixtures(tmp_path: Path) -> None:
    d_sw = tmp_path / "swath"
    d_sw.mkdir()
    pd.DataFrame(
        {
            "Run": [
                "20221010_MS_zenoSWATH_DC24_VACV_37C_r1-MS_DC24_VACV_zenoSWATH_37C_r1",
                "20221010_MS_zenoSWATH_DC24_VACV_53C_r1-MS_DC24_VACV_zenoSWATH_53C_r1",
                "20221010_MS_zenoSWATH_DC24_VACV_37C_r1-MS_DC24_VACV_zenoSWATH_37C_r1",
            ],
            "Protein.Ids": ["Q99MA9", "P20505", "Biognosys_iRT"],
            "Protein.Names": ["NKX61_MOUSE", "B8R_VACCW", "iRT"],
            "Stripped.Sequence": ["SIINFEKL", "TSYKFESV", "LGGNEQVTR"],
            "Modified.Sequence": ["SIINFEKL", "TSYKFESV", "LGGNEQVTR"],
            "Precursor.Charge": [2, 2, 2],
            "Q.Value": [0.002, 0.015, 0.001],
            "PEP": [0.01, 0.04, 0.005],
            "Precursor.Quantity": [10000.0, 4500.0, 50000.0],
            "RT": [25.0, 31.2, 12.1],
            "iRT": [42.0, 55.0, -24.9],
            "Predicted.iRT": [41.8, 54.7, -25.0],
        }
    ).to_excel(d_sw / "S3_DIA-NN_ZenoSWATH_SL-MSFrgg_DC24_VACV_rawoutput.xlsx", index=False)

    df_sw = ingest_quantitative_ms_dataset("dc24_2026_zenoswath_thermostability", d_sw)
    validate_quantitative_ms_frame(df_sw)
    assert len(df_sw) == 3
    mouse_row = df_sw.loc[df_sw["peptide"] == "SIINFEKL"].iloc[0]
    vacv_row = df_sw.loc[df_sw["peptide"] == "TSYKFESV"].iloc[0]
    irt_row = df_sw.loc[df_sw["peptide"] == "LGGNEQVTR"].iloc[0]
    assert mouse_row["processing_pathway"] == "endogenous_whole_cell"
    assert mouse_row["measured_pool"] == "hla_class_i_elution"
    assert vacv_row["source_organism"] == "Vaccinia virus"
    assert vacv_row["processing_pathway"] == "exogenous_peptide_loading"
    assert vacv_row["measured_pool"] == "hla_class_i_pulsed_viral_peptides"
    assert vacv_row["temperature_c"] == 53.0
    assert vacv_row["control_condition_id"] == "dc24_zenoswath_37c"
    assert irt_row["eligibility_status"] == "technical_standard_irt"

    # Stream DC2.4 into SampleRegistry to verify temperature_c, incubation_time_min, and delivery_mode
    qms_pq = tmp_path / "dc24_qms.parquet"
    df_sw.to_parquet(qms_pq, index=False)
    sreg = SampleRegistry()
    mb = MhcCatalogBuilder(catalog=object())
    mb.finalize_table()
    pw_mhc = _FactParquetWriter(tmp_path / "mhc_ms.parquet", "mhc_ms_peptides.parquet")
    pw_bulk = _FactParquetWriter(tmp_path / "bulk_ms.parquet", "bulk_ms_peptides.parquet")
    try:
        _stream_quantitative_ms(
            qms_path=qms_pq,
            mhc_writer=pw_mhc,
            bulk_writer=pw_bulk,
            samples=sreg,
            mhc_builder=mb,
            pmid_to_year={43223375: 2026},
            overlap_index=_TrainingSetOverlapIndex(None, registry={}),
            obs_counter=itertools.count(1),
            peptides_by_species=defaultdict(set),
            ptm_cache={},
            contrast_records=[],
        )
    finally:
        pw_mhc.close()
        pw_bulk.close()
    sdf = sreg.finalize_table().to_pandas()
    vacv_s = sdf.loc[sdf["processing_pathway"] == "exogenous_peptide_loading"].iloc[0]
    assert vacv_s["delivery_mode"] == "exogenous_peptide"
    assert vacv_s["temperature_c"] == 53.0
    assert vacv_s["incubation_time_min"] == 10.0

    # Companion MRMHR workbook
    d_mrm = tmp_path / "mrmhr"
    d_mrm.mkdir()
    pd.DataFrame(
        {
            "File Name": ["run_37C.wiff", "run_53C.wiff", "run_decoy.wiff", "swath_r1.wiff"],
            "Replicate Name": ["37C_r1", "53C_r1", "53C_r1", "SWATH_r1"],
            "Peptide Sequence": ["TSYKFESV", "TSYKFESV", "DECOYPEP", "LGGNEQVTR"],
            "Peptide Modified Sequence Unimod Ids": [
                "TSYKFESV",
                "TSYKFESV",
                "DECOYPEP",
                "LGGNEQVTR",
            ],
            "Best Retention Time": ["14.25+/-0.04", "14.30+/-0.02", "10.0", "8.24+/-0.03"],
            "Detection Q Value": [0.001, 0.002, 0.5, float("nan")],
            "Precursor Charge": [2, 2, 2, 2],
            "Total Area": [250000.0, 90000.0, 100.0, 1516620.0],
            "Protein Name": ["VACV", "VACV", "VACV", "Biognosys standards"],
            "Is Decoy": [False, False, True, False],
        }
    ).to_excel(d_mrm / "Skyline_MRMHR_SearchResults_VACV_rawreport.xlsx", index=False)

    df_mrm = ingest_quantitative_ms_dataset("dc24_2026_mrmhr_thermostability", d_mrm)
    validate_quantitative_ms_frame(df_mrm)
    assert len(df_mrm) == 3  # Decoy excluded
    m53 = df_mrm.loc[df_mrm["temperature_c"] == 53.0].iloc[0]
    assert m53["retention_time_min"] == pytest.approx(14.30)
    assert normalize_ms_acquisition_scheme(str(m53["acquisition_mode"])) == "prm"
    sw_irt = df_mrm.loc[df_mrm["peptide"] == "LGGNEQVTR"].iloc[0]
    assert sw_irt["eligibility_status"] == "technical_standard_irt"
    assert sw_irt["temperature_c"] == 37.0


def test_parse_hla_ligand_atlas_2025_dia_fixture(tmp_path: Path) -> None:
    dn12_run = "170407_AM_AUT01-DN12_Lung_W6-32_10%_DIA_#1_400-650mz_msms48_standard"
    dn04_run = "160806_AM_AUT01-DN04_BoneMarrow_W6-32_10%_DIA_#2_400-650mz_msms49_standard"
    jy_run = "201207_AM_Demobox_V3_JY19#1_No1_Dilution1_02fmol-ul_DIA#1_400-650mz_msms35"
    pd.DataFrame(
        {
            "run": [dn12_run, dn12_run],
            "RT": [1800.0, 1200.0],
            "intensity": [500000.0, 999.0],
            "peak_group_rank": [1.0, float("nan")],
            "m_score": [0.001, float("nan")],
            "sequence": ["AAM(UniMod:35)LDTVVFK", "MISSINGPEP"],
            "charge": [2, 2],
        }
    ).to_csv(tmp_path / "AUT01-DN12_peptide_quantities.csv", sep="\t", index=False)
    pd.DataFrame(
        {
            "run": [dn12_run, dn04_run],
            "RT": [1800.0, 2400.0],
            "intensity": [490000.0, 120000.0],
            "peak_group_rank": [1.0, 1.0],
            "m_score": [0.002, 0.003],
            "sequence": ["AAM(UniMod:35)LDTVVFK", "GILGFVFTL"],
            "charge": [2, 2],
        }
    ).to_csv(tmp_path / "A02_peptide_quantities.csv", sep="\t", index=False)
    pd.DataFrame(
        {
            "run": [jy_run],
            "RT": [1500.0],
            "intensity": [80000.0],
            "peak_group_rank": [1.0],
            "m_score": [0.0005],
            "sequence": ["YLLPAIVHI"],
            "charge": [2],
        }
    ).to_csv(tmp_path / "Dilute_peptide_quantities.csv", sep="\t", index=False)

    df = ingest_quantitative_ms_dataset("hla_ligand_atlas_2025_dia", tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 3  # Overlapping DN12 deduplicated & NaN m_score dropped
    dn12 = df.loc[df["peptide"] == "AAMLDTVVFK"].iloc[0]
    assert dn12["quantitative_value"] == 500000.0  # Kept DN12 export over A02
    assert dn12["retention_time_min"] == pytest.approx(30.0)  # 1800s -> 30min
    assert dn12["peptide_modifications"] == "met_ox"
    assert "HLA-B*15:01" in dn12["mhc_allele_set"]
    dn04 = df.loc[df["peptide"] == "GILGFVFTL"].iloc[0]
    assert dn04["source_tissue"] == "bone_marrow"
    jy = df.loc[df["peptide"] == "YLLPAIVHI"].iloc[0]
    assert jy["cell_line_name"] == "JY"
    assert "HLA-A*02:01" in jy["mhc_allele_set"]


def test_parse_c1r_2023_dia_and_santambrogio_2021_fixtures(tmp_path: Path) -> None:
    d_c1r = tmp_path / "c1r"
    d_c1r.mkdir()
    pd.DataFrame(
        {
            "Spectral Library": ["GILGFVFTL", "ABSENTPEP"],
            "r1-DIA-NN": [1, 0],
            "r1-Skyline": [0, 0],
        }
    ).to_csv(d_c1r / "ResultsSummary_C1R-A0201_DIA_analysis.csv", index=False)
    with pd.ExcelWriter(d_c1r / "ResultsSummary_TitrationData_C1R-B5701_DIA_analysis.xlsx") as xw:
        pd.DataFrame({"Spectral Library": ["KAFSPEVIPMF"], "DF0_r1": [1]}).to_excel(
            xw, sheet_name="PEKAS", index=False
        )
    df_c1r = ingest_quantitative_ms_dataset("c1r_2023_dia_purcell", d_c1r)
    validate_quantitative_ms_frame(df_c1r)
    assert len(df_c1r) == 2
    assert set(df_c1r["search_engine"]) == {"DIA-NN", "PEAKS"}
    assert set(df_c1r["cell_line_name"]) == {"C1R-A*02:01", "C1R-B*57:01"}

    # Santambrogio 2021 mouse H2-IAb DIA mzid.gz
    d_san = tmp_path / "santambrogio"
    d_san.mkdir()
    mzid_xml = """<?xml version="1.0" encoding="UTF-8"?>
<MzIdentML xmlns="http://psidev.info/psi/pi/mzIdentML/1.1">
  <SequenceCollection>
    <Peptide id="P1"><PeptideSequence>EKDDLYKDSSGNTSAES</PeptideSequence></Peptide>
    <Peptide id="P2"><PeptideSequence>DECOYSEQUENCE</PeptideSequence></Peptide>
    <PeptideEvidence id="EV1" dBSequence_ref="DBSEQUENCE_P10853|H2B1F_MOUSE" isDecoy="false"/>
    <PeptideEvidence id="EV2" dBSequence_ref="DBSEQUENCE_REV_001" isDecoy="true"/>
  </SequenceCollection>
  <DataCollection><AnalysisData><SpectrumIdentificationList id="SIL1">
    <SpectrumIdentificationResult id="SIR1">
      <SpectrumIdentificationItem id="SII1" peptide_ref="P1" chargeState="3" passThreshold="true">
        <PeptideEvidenceRef peptideEvidence_ref="EV1"/>
      </SpectrumIdentificationItem>
      <SpectrumIdentificationItem id="SII2" peptide_ref="P1" chargeState="3" passThreshold="true">
        <PeptideEvidenceRef peptideEvidence_ref="EV1"/>
      </SpectrumIdentificationItem>
      <SpectrumIdentificationItem id="SII3" peptide_ref="P2" chargeState="2" passThreshold="true">
        <PeptideEvidenceRef peptideEvidence_ref="EV2"/>
      </SpectrumIdentificationItem>
    </SpectrumIdentificationResult>
  </SpectrumIdentificationList></AnalysisData></DataCollection>
</MzIdentML>"""
    with gzip.open(d_san / "peptides_OB_OB_DIA_Rep1.mzid.gz", "wb") as fh:
        fh.write(mzid_xml.encode("utf-8"))
    df_san = ingest_quantitative_ms_dataset("santambrogio_2021_mouse_iab_dia", d_san)
    validate_quantitative_ms_frame(df_san)
    assert len(df_san) == 1
    row = df_san.iloc[0]
    assert row["peptide"] == "EKDDLYKDSSGNTSAES"
    assert int(row["n_supporting_psms"]) == 2
    assert row["mhc_allele_set"] == "H2-AA*b/AB*b"
    assert row["instrument"] == "Q Exactive HF"
    assert row["control_condition_id"] == "santambrogio_2021_bl6_control"


def test_parse_excedion_panc1_zenotof_impens_dmso_fixtures(tmp_path: Path) -> None:
    # 1. Excedion 2025 EThcD vs HCD
    d_ex = tmp_path / "excedion"
    d_ex.mkdir()
    pd.DataFrame(
        {
            "Spectrum File": [
                r"D:\x\interact-20250114_ETD-SA30_new02_GR-sample_01.pep.xml",
                r"D:\x\interact-20250114_HCD_new02_GR-sample_01.pep.xml",
            ],
            "Peptide": ["YLDPAQQNL", "YLDPAQQNL"],
            "Charge": [2, 2],
            "Retention": [1800.0, 1812.0],
            "Assigned Modifications": ["", ""],
            "Protein": ["sp|P12345|G1_HUMAN", "sp|P12345|G1_HUMAN"],
        }
    ).to_excel(d_ex / "Immunopeptidomics_data.xlsx", index=False)
    pd.DataFrame(
        {
            "Spectrum File": [r"D:\x\interact-20250113_ETD-SA30_new02_JYsample_01.mod.pep.xml"],
            "Peptide": ["SPRGGTPGSGAA"],
            "Charge": [2],
            "Retention": [18000000],  # 30.0 min in 1e4 * seconds
            "Assigned Modifications": ["3R(14.0160)"],
            "Protein": ["sp|O14497|ARI1A_HUMAN"],
        }
    ).to_excel(d_ex / "Immunopeptidomics_PTMs_data.xlsx", index=False)
    df_ex = ingest_quantitative_ms_dataset("excedion_2025_ethcd_hla", d_ex)
    validate_quantitative_ms_frame(df_ex)
    assert len(df_ex) == 3
    eth_gr = df_ex.loc[
        (df_ex["cell_line_name"] == "GR") & (df_ex["fragmentation"] == "EThcD")
    ].iloc[0]
    assert eth_gr["retention_time_min"] == pytest.approx(30.0)
    assert eth_gr["control_condition_id"].endswith("_hcd")
    ptm_jy = df_ex.loc[df_ex["cell_line_name"] == "JY"].iloc[0]
    assert ptm_jy["retention_time_min"] == pytest.approx(30.0)
    assert ptm_jy["peptide_modifications"] == "methylation"

    # 2. PANC-1 ZenoSWATH + DDA + bRP
    d_p1 = tmp_path / "panc1"
    d_p1.mkdir()
    pd.DataFrame(
        {
            "Run": [
                "20230421_RD_Panc1_IFNg_HLA_Small_7600_Nano_ZSW_72h_1e6_r1.wiff",
                "20230421_RD_Panc1_IFNg_HLA_Small_7600_Nano_ZSW_72h_1e6_r1.wiff",
            ],
            "Protein.Ids": ["P12345", "Biognosys_iRT"],
            "Genes": ["GENE1", ""],
            "Modified.Sequence": ["(UniMod:1)AAAAEGVL", "LGGNEQVTR"],
            "Stripped.Sequence": ["AAAAEGVL", "LGGNEQVTR"],
            "Precursor.Charge": [2, 2],
            "Q.Value": [0.001, 0.0005],
            "PEP": [0.002, 0.001],
            "Precursor.Quantity": [5000.0, 20000.0],
            "RT": [42.0, 15.0],
            "iRT": [50.0, -24.0],
            "Predicted.iRT": [49.5, -24.1],
        }
    ).to_csv(d_p1 / "Panc1_HLAp_Small_DIA_DIANN_main_Report.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "Peptide Sequence": ["AAAAEGVL"],
            "Charges": ["2"],
            "Protein ID": ["P12345"],
            "Gene": ["GENE1"],
            "72h_1e6_1 Spectral Count": [3],
            "72h_1e6_1 Intensity": [4200.0],
            "72h_1e6_1 Match Type": ["MS/MS"],
        }
    ).to_csv(
        d_p1 / "Panc1_HLAp_Small_input_DDA_FragPipe_combined_peptide_output.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(
        {
            "Peptide": ["GILGFVFTL"],
            "Charges": ["2"],
            "Spectral Count": [10],
            "Intensity": [99000.0],
            "Assigned Modifications": [""],
            "Protein ID": ["P99999"],
            "Gene": ["G2"],
        }
    ).to_csv(d_p1 / "Panc1_HLAp_HPH_RP_Library_FragPipe_peptide_output.tsv", sep="\t", index=False)
    df_p1 = ingest_quantitative_ms_dataset("panc1_2025_zenoswath_brp", d_p1)
    validate_quantitative_ms_frame(df_p1)
    dia_r = df_p1.loc[
        (df_p1["acquisition_mode"] == "ZenoSWATH") & (df_p1["peptide"] == "AAAAEGVL")
    ].iloc[0]
    dda_r = df_p1.loc[(df_p1["acquisition_mode"] == "DDA") & (df_p1["peptide"] == "AAAAEGVL")].iloc[
        0
    ]
    assert dia_r["sample_label"] == dda_r["sample_label"] == "PANC-1 72h 1e6"
    assert dia_r["biological_replicate"] == dda_r["biological_replicate"] == "r1"
    assert (
        df_p1.loc[df_p1["peptide"] == "LGGNEQVTR"].iloc[0]["eligibility_status"]
        == "technical_standard_irt"
    )
    brp_r = df_p1.loc[df_p1["peptide"] == "GILGFVFTL"].iloc[0]
    assert (
        normalize_ms_prep_protocol(str(brp_r["prep_protocol"]))
        == "acid_elution_ip_brp_fractionated"
    )

    # 3. ZenoTOF 2026 ExCID Phospho
    d_zt = tmp_path / "zenotof"
    d_zt.mkdir()
    pd.DataFrame(
        {
            "Peptide Sequence": ["SLYSLYSLY"],
            "Charges": ["2"],
            "Protein ID": ["P11111"],
            "Gene": ["G1"],
            "CIIMix_pSTY_EADCID_1 Spectral Count": [2],
            "CIIMix_pSTY_EADCID_1 Intensity": [12000.0],
            "CIIMix_pSTY_EADCID_1 Match Type": ["MS/MS"],
        }
    ).to_csv(
        d_zt / "240731_C1RA2_I-II_ZrIMAC_CID-ExCID_Acq_231225_FP22_peptides.tsv",
        sep="\t",
        index=False,
    )
    df_zt = ingest_quantitative_ms_dataset("zenotof_2026_excid_phospho", d_zt)
    validate_quantitative_ms_frame(df_zt)
    zt_r = df_zt.iloc[0]
    assert zt_r["measured_pool"] == "hla_class_ii_phospho_zrimac"
    assert normalize_ms_fragmentation_mode(str(zt_r["fragmentation"])) == "excid"
    assert zt_r["control_condition_id"].endswith("_cid")

    # 4. Impens 2026 micro-IP timsTOF SCP
    d_imp = tmp_path / "impens"
    d_imp.mkdir()
    pd.DataFrame(
        {
            "Filename": ["T05836_AurEl4_PM3_CMB-1497_1_GC1_1_6502.d.zip"],
            "Experiment": ["JY - Dilution series MHC class II"],
            "Sample": ["JY, 0.5 MY, rep 1"],
        }
    ).to_excel(d_imp / "File_Overview.xlsx", index=False)
    pd.DataFrame(
        {
            "run": ["T05836_AurEl4_PM3_CMB-1497_1_GC1_1_6502"],
            "peptide": ["SASYKADTVAKVQ"],
            "peptidoform": ["['SASYKADTVAKVQ/2', 'SASYKADTVAKVQ/2']"],
            "protein_list": ["sp|P04114|APOB_HUMAN"],
            "species": ["HUMAN"],
            "peptide_qval": ["[0.0005, 0.0002]"],
            "peptide_PEP": ["[0.001, 0.0004]"],
            "retention_time": [16.4],
            "ion_mobility": [1.006],
        }
    ).to_csv(d_imp / "JY_class_II_all_dilutions_psms.txt", sep="\t", index=False)
    pd.DataFrame(
        {
            "run": ["BCG-1"],
            "peptide": ["KLVANNTRL"],
            "peptidoform": ["['KLVANNTRL/2']"],
            "protein_list": ["sp|P9WQP3|MYCBP"],
            "species": ["MYCBP"],
            "peptide_qval": ["[0.001]"],
            "peptide_PEP": ["[0.002]"],
            "retention_time": [22.1],
            "ion_mobility": [0.91],
        }
    ).to_csv(d_imp / "U937_BCG_infection_psms.txt", sep="\t", index=False)
    df_imp = ingest_quantitative_ms_dataset("impens_2026_micro_ip_timstof", d_imp)
    validate_quantitative_ms_frame(df_imp)
    assert len(df_imp) == 2
    jy2 = df_imp.loc[df_imp["cell_line_name"] == "JY"].iloc[0]
    assert jy2["mhc_class"] == "II"
    assert jy2["ip_antibody"] == "PdV5.2"
    assert jy2["identification_qvalue"] == pytest.approx(0.0002)
    assert jy2["ion_mobility_inv_k0"] == pytest.approx(1.006)
    bcg = df_imp.loc[df_imp["cell_line_name"] == "U-937"].iloc[0]
    assert bcg["source_organism"] == "Mycobacterium bovis"
    assert bcg["control_condition_id"] == "impens2026_u937_bcg_uninfected"

    # 5. DMSO 2026 ESI Supercharging
    d_dm = tmp_path / "dmso"
    d_dm.mkdir()
    pd.DataFrame(
        {
            "Peptide": ["EPRAPWIEQEGPEYWDQE"],
            "z": [2],
            "RT": [67.9],
            "Area ClassI_CTRL_Rep1": [1200000.0],
            "Area ClassI_DMSO_Rep1": [2400000.0],
            "PTM": [""],
            "Accession": ["P04439|HLAA_HUMAN"],
        }
    ).to_csv(d_dm / "ClassI_peptides.csv", index=False)
    df_dm = ingest_quantitative_ms_dataset("dmso_2026_hla_supercharging", d_dm)
    validate_quantitative_ms_frame(df_dm)
    assert len(df_dm) == 2
    dmso_r = df_dm.loc[df_dm["condition_id"] == "dmso2026_class1_dmso"].iloc[0]
    assert dmso_r["control_condition_id"] == "dmso2026_class1_ctrl"
    assert dmso_r["mhc_allele_set"] == "HLA-A*01:01;HLA-B*08:01;HLA-C*07:01"
    assert dmso_r["cell_line_name"] == "B-LCL"
    assert dmso_r["source_tissue"] == "blood"


def test_phase2b_expression_linkage_and_c1r_class2_pairing_1867() -> None:
    """#1867: underscore human tissue aliases, DC2.4/B-LCL RNA anchors, and C1R Class II pairing."""
    from hitlist.line_expression import (
        resolve_gtex_tissue_key,
        resolve_hpa_tissue_key,
        resolve_sample_expression_anchor,
        resolve_species_tissue_key,
    )
    from hitlist.quantitative_ms import _C1R_HLA2

    # 1. Underscore canonical organ keys resolve cleanly to HPA/GTEx Tier-5 profiles.
    assert resolve_hpa_tissue_key("bone_marrow") == "HPA:bone marrow"
    assert resolve_hpa_tissue_key("lymph_node") == "HPA:lymph node"
    assert resolve_gtex_tissue_key("small_intestine") == "GTEx:Small Intestine - Terminal Ileum"
    assert resolve_gtex_tissue_key("skeletal_muscle") == "GTEx:Muscle - Skeletal"

    avail = frozenset(
        {
            ("HPA:bone marrow", "hpa_tissue"),
            ("HPA:lymph node", "hpa_tissue"),
            ("GTEx:Small Intestine - Terminal Ileum", "gtex_rnaseq"),
            ("Mus musculus:spleen", "reference_rnaseq"),
            ("GM12878", "encode_rnaseq"),
            ("C1R", "packaged_rnaseq"),
            ("JY", "packaged_rnaseq"),
        }
    )
    sreg = SampleRegistry(available_rna_profiles=avail)

    assert sreg.resolve_expression(
        species_apc="Homo sapiens",
        sample_label="AUT01-DN04 bone_marrow W6/32 DIA tech1",
        source_tissue="bone_marrow",
    ) == ("HPA:bone marrow", 5, "hpa_tissue")
    assert sreg.resolve_expression(
        species_apc="Homo sapiens",
        sample_label="AUT01-DN12 lymph_node W6/32 DIA tech1",
        source_tissue="lymph_node",
    ) == ("HPA:lymph node", 5, "hpa_tissue")
    assert sreg.resolve_expression(
        species_apc="Homo sapiens",
        sample_label="AUT01-DN12 small_intestine W6/32 DIA tech1",
        source_tissue="small_intestine",
    ) == ("GTEx:Small Intestine - Terminal Ileum", 5, "gtex_rnaseq")

    # 2a. Mouse DC2.4 and hematopoietic bone_marrow resolve to Mus musculus:spleen at Tier 5,
    # while mesenchymal bone_connective (fibrosarcoma) does NOT falsely map to spleen.
    assert resolve_species_tissue_key("Mus musculus", "DC2.4") == "Mus musculus:spleen"
    assert sreg.resolve_expression(
        species_apc="Mus musculus",
        sample_label="DC2.4 thermal 53C 10min r1",
        cell_line_name="DC2.4",
        source_tissue="bone marrow",
    ) == ("Mus musculus:spleen", 5, "reference_rnaseq")
    assert sreg.resolve_expression(
        species_apc="Mus musculus",
        sample_label="DC2.4 thermal 53C 10min r1",
        cell_line_name="DC2.4",
        source_tissue="other",
    ) == ("Mus musculus:spleen", 5, "reference_rnaseq")
    assert sreg.resolve_expression(
        species_apc="Mus musculus",
        sample_label="MC57G fibrosarcoma",
        cell_line_name="MC57G",
        source_tissue="bone_connective",
    ) == ("", 6, "none")

    # 2b. Unnamed B-LCL (dmso_2026) and unanchored registered EBV-LCLs (GD149) resolve to
    # Tier-3 GM12878, without hijacking exact-line anchors or multi-line labels.
    assert sreg.resolve_expression(
        species_apc="Homo sapiens",
        sample_label="B-LCL HLA-I 5% DMSO Rep1",
        cell_line_name="B-LCL",
        source_tissue="blood",
    ) == ("GM12878", 3, "encode_rnaseq")
    assert sreg.resolve_expression(
        species_apc="Homo sapiens",
        sample_label="GD149 HLA-II",
        cell_line_name="GD149",
        source_tissue="blood",
    ) == ("GM12878", 3, "encode_rnaseq")
    jy_a = resolve_sample_expression_anchor(
        "JY B-LCL", cell_name="JY", available_profiles=avail, species="Homo sapiens"
    )
    assert (jy_a.expression_key, jy_a.expression_match_tier) == ("JY", 1)
    c1r_a2 = resolve_sample_expression_anchor(
        "C1R-A*02:01 HLA-II total CID r1",
        cell_name="C1R-A*02:01",
        engineered=False,
        available_profiles=avail,
        species="Homo sapiens",
    )
    assert (c1r_a2.expression_key, c1r_a2.expression_match_tier) == ("C1R", 2)
    multi = resolve_sample_expression_anchor(
        "JY / C1R B-LCL mix", available_profiles=avail, species="Homo sapiens"
    )
    assert multi.expression_match_tier == 6

    # 3. C1R Class II carries verified IPD-IMGT/HLA IHW09208 paired heterodimers (DR + DQ + DP).
    from dataclasses import dataclass

    from hitlist.training_export import expand_allele_set_tokens

    assert set(_C1R_HLA2.split(";")) == {
        "HLA-DRB1*12:01",
        "HLA-DRB3*02:02",
        "HLA-DQA1*05:05/DQB1*03:01",
        "HLA-DPA1*02:01/DPB1*04:01",
        "HLA-DPA1*02:01/DPB1*04:02",
    }
    expanded = expand_allele_set_tokens(_C1R_HLA2)
    assert len(expanded) == 5

    @dataclass
    class _Chain:
        gene: str

    @dataclass
    class _Ecto:
        allele: str
        mhc_class: str = "II"
        species: str = "Homo sapiens"
        species_category: str = "human"
        groove1: str = "G1"
        groove2: str = "G2"
        stalk1: str = "S1"
        stalk2: str = "S2"
        alpha_entry: _Chain | None = None
        beta_entry: _Chain | None = None
        mutations: tuple[str, ...] = ()

    class _PairedClass2Catalog:
        def resolve_ectodomain(
            self, token: str, *, stalk_fallback: bool = True, allow_default_dra: bool = True
        ) -> _Ecto | None:
            tok = token.strip()
            # Reject unpaired beta-only DP/DQ alleles (reproduces #1867 failure mode).
            if ("DPB1" in tok and "DPA1" not in tok) or ("DQB1" in tok and "DQA1" not in tok):
                return None
            if tok in set(expanded):
                gene = "DRB1" if "DRB1" in tok else ("DRB3" if "DRB3" in tok else tok[:8])
                return _Ecto(allele=tok, alpha_entry=_Chain("A"), beta_entry=_Chain(gene))
            return None

    mb = MhcCatalogBuilder(catalog=_PairedClass2Catalog())
    mb.register_allele_sets([_C1R_HLA2, "HLA-DPB1*04:01;HLA-DPB1*04:02"])
    mb.finalize_table()
    mids, status, mhc_cls = mb.resolve_allele_set(_C1R_HLA2, is_untyped_modality=False)
    assert status == "resolved"
    assert mhc_cls == "II"
    assert len(mids) == 5
    bad_mids, bad_status, _ = mb.resolve_allele_set(
        "HLA-DPB1*04:01;HLA-DPB1*04:02", is_untyped_modality=False
    )
    assert bad_mids == []
    assert bad_status == "unresolved_excluded"
