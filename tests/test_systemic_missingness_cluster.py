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

"""Regression tests for the systemic data-missingness cluster (#1295, #1402, #1202, #1227, #1229, #1516, #1517, #1406, #1515)."""

from __future__ import annotations

import gzip
from pathlib import Path

import openpyxl
import pandas as pd

from hitlist.curation import (
    INSTRUMENT_FAMILY_VALUES,
    classify_instrument_family,
    load_ms_acquisition,
    parse_fdr_metadata,
)
from hitlist.export import _classify_instrument
from hitlist.host_flanks import build_primary_flanks_table
from hitlist.model_training import prepare_affinity_training_data, prepare_stability_training_data
from hitlist.processing_assays import (
    parse_lin_2023_hlae_sp_nkg2,
    parse_mcshan_morozov_2021_tapbpr_workbook,
    parse_murakoshi_2025_kir2dl2_hlac12,
)
from hitlist.quantitative_ms import (
    _finalize_quantitative_frame,
    derive_quant_evidence_type,
    load_quantitative_ms_registry,
    parse_kaur_2023_b44_tapasin,
    parse_pxd051490_slp_dia_dda,
    project_match_between_runs_flag,
    summarize_quantitative_ms,
)
from hitlist.training_corpus import (
    _harmonize_quantitative_ms_frame,
    _primary_flank_summary,
)


def test_1295_project_match_between_runs_flag_and_evidence_type() -> None:
    df = pd.DataFrame(
        [
            {
                "measurement_id": "m1",
                "dataset_id": "temponeras_2022_erap2i",
                "peptide": "SIINFEKL",
                "ms_id_evidence": "match_between_runs",
                "is_match_between_runs": pd.NA,
                "is_imputed": False,
                "value_status": "observed",
                "quantitative_value": 100.0,
                "measurement_unit": "arbitrary_intensity",
                "quantity_kind": "intensity",
                "quantity_scale": "raw",
            },
            {
                "measurement_id": "m2",
                "dataset_id": "temponeras_2022_erap2i",
                "peptide": "GILGFVFTL",
                "ms_id_evidence": "msms",
                "is_match_between_runs": pd.NA,
                "is_imputed": False,
                "value_status": "observed",
                "quantitative_value": 200.0,
                "measurement_unit": "arbitrary_intensity",
                "quantity_kind": "intensity",
                "quantity_scale": "raw",
            },
            {
                "measurement_id": "m3",
                "dataset_id": "temponeras_2022_erap2i",
                "peptide": "NLVPMVATV",
                "ms_id_evidence": "unreported",
                "is_match_between_runs": pd.NA,
                "is_imputed": True,
                "value_status": "observed",
                "quantitative_value": 50.0,
                "measurement_unit": "arbitrary_intensity",
                "quantity_kind": "intensity",
                "quantity_scale": "raw",
            },
        ]
    )
    out = _finalize_quantitative_frame(df)
    assert bool(out.loc[0, "is_match_between_runs"]) is True
    assert out.loc[0, "quant_evidence_type"] == "mbr_transfer"
    assert bool(out.loc[1, "is_match_between_runs"]) is False
    assert out.loc[1, "quant_evidence_type"] == "msms_direct"
    assert pd.isna(out.loc[2, "is_match_between_runs"])
    assert out.loc[2, "quant_evidence_type"] == "imputed"
    summary = summarize_quantitative_ms(out)
    assert summary["n_mbr_rows"] == 1
    assert (
        derive_quant_evidence_type(value_status="observed", ms_id_evidence="match_between_runs")
        == "mbr_transfer"
    )

    # Also reconciles pre-v6 cached frames through training_corpus harmonization
    stale = pd.DataFrame(
        [
            {
                "measurement_id": "m1",
                "dataset_id": "goldberg_2025_mapp",
                "peptide": "SIINFEKL",
                "ms_id_evidence": "match_between_runs",
                "is_match_between_runs": pd.NA,
                "value_status": "observed",
                "quantitative_value": 123.0,
                "measurement_unit": "arbitrary_intensity",
                "quantity_kind": "intensity",
                "quantity_scale": "raw",
            }
        ]
    )
    harm = _harmonize_quantitative_ms_frame(stale)
    assert bool(harm.loc[0, "is_match_between_runs"]) is True
    # Direct helper preserves explicit values and keeps mixed/unknown NA
    mixed = pd.DataFrame(
        {
            "ms_id_evidence": ["msms_and_mbr", "match_between_runs"],
            "is_match_between_runs": [pd.NA, False],
        }
    )
    project_match_between_runs_flag(mixed)
    assert pd.isna(mixed.loc[0, "is_match_between_runs"])
    assert bool(mixed.loc[1, "is_match_between_runs"]) is False


def test_1402_binding_and_stability_preserve_modification_identity() -> None:
    binding_df = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "evidence_row_id": "b:1",
                "evidence_source_id": "iedb",
                "provenance_id": "p:1",
                "provenance_status": "verified",
                "study_id": "pmid:41267163",
                "pmid": 41267163,
                "assay_iri": "https://www.iedb.org/assay/25187929",
                "reference_iri": "https://www.iedb.org/reference/1",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "peptide": "SIINFEKL",
                "quantitative_value": 25.0,
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "assay_method": "purified MHC/competitive/fluorescence",
                "has_ptm": True,
                "peptide_modifications": "S1:Phosphorylation",
                "iedb_modifications": "Phosphorylation",
                "iedb_modified_residues": "S1",
                "peptide_chemistry_status": pd.NA,
            },
            {
                "evidence_kind": "binding",
                "evidence_row_id": "b:2",
                "evidence_source_id": "iedb",
                "provenance_id": "p:2",
                "provenance_status": "verified",
                "study_id": "pmid:41267163",
                "pmid": 41267163,
                "assay_iri": "https://www.iedb.org/assay/25187930",
                "reference_iri": "https://www.iedb.org/reference/1",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "peptide": "SIINFEKL",
                "quantitative_value": 12.5,
                "measurement_units": "hours",
                "measurement_inequality": "=",
                "response_measured": "half life",
                "assay_method": "purified MHC/direct/radioactivity",
                "has_ptm": True,
                "peptide_modifications": "K7:Acetylation",
                "iedb_modifications": "Acetylation",
                "iedb_modified_residues": "K7",
                "peptide_chemistry_status": pd.NA,
            },
        ]
    )
    aff = prepare_affinity_training_data(binding_df, allow_modified_peptides=True)
    assert len(aff.accepted) == 1
    row_a = aff.accepted.iloc[0]
    assert bool(row_a["has_ptm"]) is True
    assert row_a["peptide_modifications"] == "S1:Phosphorylation"
    assert row_a["iedb_modifications"] == "Phosphorylation"
    assert row_a["iedb_modified_residues"] == "S1"
    assert row_a["peptide_chemistry_status"] == "reported_modified_peptide"

    stab = prepare_stability_training_data(binding_df, allow_modified_peptides=True)
    assert len(stab.accepted) == 1
    row_s = stab.accepted.iloc[0]
    assert bool(row_s["has_ptm"]) is True
    assert row_s["peptide_modifications"] == "K7:Acetylation"
    assert row_s["peptide_chemistry_status"] == "reported_modified_peptide"


def test_1202_kessler_pxd051490_d7_control_replicates_and_unresolved_runs(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet2"
    ws.append(
        [
            "Source file 1",
            "Source file  2",
            "Experiment #",
            "Cell type",
            "Adjuvant",
            "Manuscript donor nr.",
            "Manuscript name",
            "Acquisition type",
        ]
    )
    # D7 AV only (no D7 PIC!), repeated identically in both source file columns
    ws.append(
        [
            "2322_E_R_1juli21_5.raw; 2322_E_R_28juli21_run2_5.raw",
            "2322_E_R_1juli21_5.raw; 2322_E_R_28juli21_run2_5.raw",
            "KK07",
            "Prim. DC",
            "AV",
            7,
            "D7 AV (Prim. DC)",
            "DDA",
        ]
    )
    # D8 has both AV and PIC
    ws.append(
        [
            "2322_E_R_1juli21_1.raw; 2322_E_R_28juli21_run2_1.raw",
            "2322_E_R_1juli21_1.raw; 2322_E_R_28juli21_run2_1.raw",
            "KK07",
            "Prim. DC",
            "AV",
            8,
            "D8 AV (Prim. DC)",
            "DDA",
        ]
    )
    ws.append(
        [
            "2322_E_R_1juli21_2.raw; 2322_E_R_28juli21_run2_2.raw",
            "2322_E_R_1juli21_2.raw; 2322_E_R_28juli21_run2_2.raw",
            "KK07",
            "Prim. DC",
            "PIC",
            8,
            "D8 PIC (Prim. DC)",
            "DDA",
        ]
    )
    wb.save(tmp_path / "Donor_Translation_Key_Updated_June26_for_upload_PRIDE.xlsx")

    pd.DataFrame(
        [
            {
                "Peptide": "SIINFEKL",
                "Area": 1000.0,
                "Source File": "2322_E_R_1juli21_5.raw",
                "z": 2,
                "RT": 20.0,
                "-10LgP": 40.0,
                "Scan": 1,
                "Accession": "P1",
            },
            {
                "Peptide": "SIINFEKL",
                "Area": 1100.0,
                "Source File": "2322_E_R_28juli21_run2_5.raw",
                "z": 2,
                "RT": 20.1,
                "-10LgP": 41.0,
                "Scan": 2,
                "Accession": "P1",
            },
            {
                "Peptide": "GILGFVFTL",
                "Area": 2000.0,
                "Source File": "2322_E_R_1juli21_1.raw",
                "z": 2,
                "RT": 25.0,
                "-10LgP": 42.0,
                "Scan": 3,
                "Accession": "P2",
            },
            {
                "Peptide": "GILGFVFTL",
                "Area": 1800.0,
                "Source File": "2322_E_R_1juli21_2.raw",
                "z": 2,
                "RT": 25.1,
                "-10LgP": 43.0,
                "Scan": 4,
                "Accession": "P2",
            },
            {
                "Peptide": "NLVPMVATV",
                "Area": 500.0,
                "Source File": "2322_E_unmapped_A.raw",
                "z": 2,
                "RT": 30.0,
                "-10LgP": 35.0,
                "Scan": 5,
                "Accession": "P3",
            },
            {
                "Peptide": "NLVPMVATV",
                "Area": 600.0,
                "Source File": "2322_E_unmapped_B.raw",
                "z": 2,
                "RT": 30.2,
                "-10LgP": 36.0,
                "Scan": 6,
                "Accession": "P3",
            },
        ]
    ).to_csv(tmp_path / "Recombined_2296_2322_2368_incl_MetOx_db.psms.csv", index=False)

    df = parse_pxd051490_slp_dia_dda(tmp_path)
    # 1. D7 AV omits missing D7 PIC control; D8 AV keeps valid D8 PIC control
    d7 = df[df["condition_id"] == "pxd051490_d7_av_dda"]
    assert (d7["control_condition_id"] == "").all()
    d8 = df[df["condition_id"] == "pxd051490_d8_av_dda"]
    assert (d8["control_condition_id"] == "pxd051490_d8_pic_dda").all()
    # 2. First replicate retains technical_replicate == "1" (not overwritten to "2")
    by_run = df.set_index("run_id")
    assert by_run.loc["2322_E_R_1juli21_5.raw", "technical_replicate"] == "1"
    assert by_run.loc["2322_E_R_28juli21_run2_5.raw", "technical_replicate"] == "2"
    # 3. Unresolved runs retain individual acquisition identities in sample_id
    assert (
        by_run.loc["2322_E_unmapped_A.raw", "sample_id"]
        != by_run.loc["2322_E_unmapped_B.raw", "sample_id"]
    )
    assert "2322_E_unmapped_A" in by_run.loc["2322_E_unmapped_A.raw", "sample_id"]


def test_1227_processing_control_links_mcshan_lin_murakoshi(tmp_path: Path) -> None:
    # 1. McShan Supplementary Fig 8c -> 8b cross-panel WT reference
    wb_mc = openpyxl.Workbook()
    ws_mc = wb_mc.active
    assert ws_mc is not None
    ws_mc.title = "Supplementary Fig 8"
    ws_mc.append(["Supplementary Fig 8b left"])
    ws_mc.append(["log [peptide] nM", "TAX8 - TAPBPRWT", None, None])
    ws_mc.append([1.0, 10.0, 11.0, 12.0])
    ws_mc.append([None])
    ws_mc.append(["Supplementary Fig 8c left"])
    ws_mc.append(["log [peptide] nM", "TAX8 - TAPBPRΔALAS", None, None])
    ws_mc.append([1.0, 20.0, 21.0, 22.0])
    p_mc = tmp_path / "mcshan.xlsx"
    wb_mc.save(p_mc)
    df_mc = parse_mcshan_morozov_2021_tapbpr_workbook(p_mc)
    assert {c for c in df_mc["control_arm_id"] if c} <= set(df_mc["arm_id"])

    # 2. Lin 2023 DMSO & Vector Ctrl rows restored
    wb_lin = openpyxl.Workbook()
    ws_b = wb_lin.active
    assert ws_b is not None
    ws_b.title = "b"
    ws_b.append(["SP", "A1", "A2", "A3", "pA", "C1", "C2", "C3", "pC"])
    ws_b.append(["G", 80.0, 81.0, 82.0, 1e-6, 70.0, 71.0, 72.0, 1e-5])
    ws_b.append(["DMSO", 1.5, 1.4, 1.3, None, 0.9, 0.8, 0.7, None])
    ws_c = wb_lin.create_sheet("c")
    ws_c.append(["SP"] + [f"c{i}" for i in range(19)])
    ws_c.append(
        [
            "G",
            80.0,
            81.0,
            82.0,
            1e-6,
            None,
            83.0,
            84.0,
            85.0,
            1e-6,
            None,
            60.0,
            61.0,
            62.0,
            1e-5,
            None,
            63.0,
            64.0,
            65.0,
            1e-5,
        ]
    )
    ws_c.append(
        [
            "Vector Ctrl",
            1.1,
            0.9,
            0.8,
            None,
            None,
            0.7,
            0.6,
            0.5,
            None,
            None,
            0.4,
            0.3,
            0.2,
            None,
            None,
            0.5,
            0.4,
            0.3,
            None,
        ]
    )
    p_lin = tmp_path / "lin.xlsx"
    wb_lin.save(p_lin)
    df_lin = parse_lin_2023_hlae_sp_nkg2(p_lin)
    assert "dmso_vehicle" in set(df_lin["arm_id"])
    assert "vector_ctrl" in set(df_lin["arm_id"])
    assert {c for c in df_lin["control_arm_id"] if c} <= set(df_lin["arm_id"])

    # 3. Murakoshi Table S3 no-peptide baselines (cols D:F) restored
    wb_mur = openpyxl.Workbook()
    ws_s3 = wb_mur.active
    assert ws_s3 is not None
    ws_s3.title = "Table S3"
    ws_s3.append(["Table S3"])
    ws_s3.append([None, "Donor ID", "KIR", "CD107a/IFNg"])
    ws_s3.append(
        [None, None, None, "no peptide", None, None, "IY10", None, None, "IY10-9A", None, None]
    )
    ws_s3.append(
        [None, "SH448", "2DL2+2DS2+2DL3-", 13.0, 14.0, 12.0, 10.0, 9.0, 9.5, 12.5, 13.5, 11.0]
    )
    p_mur = tmp_path / "murakoshi.xlsx"
    wb_mur.save(p_mur)
    df_mur = parse_murakoshi_2025_kir2dl2_hlac12(p_mur)
    assert "SH448_2DL2+2DS2+2DL3-_no_peptide" in set(df_mur["arm_id"])
    assert {c for c in df_mur["control_arm_id"] if c} <= set(df_mur["arm_id"])


def test_1229_kaur_comparison_membership_and_stopfer_surequant_arms(tmp_path: Path) -> None:
    # 1. Stopfer 2021 registry declares distinct case-sensitive SureQuant + LFQ arms
    qreg = load_quantitative_ms_registry()["stopfer_2021_surequant_isomhc"]["arm_metadata"]
    for arm in (
        "skmel5_binimetinib_100nm",
        "skmel5_binimetinib_100nM",
        "skmel5_binimetinib_100nM_adjusted",
        "skmel5_lfq_untreated",
    ):
        assert arm in qreg
        assert qreg[arm]["cell_line_name"] == "SK-MEL-5"
    assert (
        qreg["skmel5_binimetinib_100nM"]["contrast_group_id"]
        != qreg["skmel5_binimetinib_100nm"]["contrast_group_id"]
    )
    assert (
        qreg["skmel5_binimetinib_100nM_adjusted"]["contrast_group_id"]
        != qreg["skmel5_binimetinib_100nM"]["contrast_group_id"]
    )

    # 2. Kaur legend tracks both comparisons without duplicating shared WT control runs
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "B4405-WT vs. B4405-TPN-KO"
    ws1.append(["title"])
    ws1.append(["B*44:05-WT (six runs)", "B*44:05-TPN-KO (six runs)"])
    ws1.append(["RUN_SHARED", "RUN_KO"])
    ws1.append(["RUN_WT_ONLY_KO", None])
    ws2 = wb.create_sheet("B4405-WT vs. B4402-WT ")
    ws2.append(["title"])
    ws2.append(["B*44:05-WT (six runs)", "B*44:02-WT (six runs)"])
    ws2.append(["RUN_SHARED", "RUN_B4402"])
    ws2.append(["RUN_WT_ONLY_4402", None])
    ws3 = wb.create_sheet("Additional runs")
    ws3.append(["excluded"])
    ws3.append(["B*44:05-WT", "B*44:05-TPN-KO"])
    ws3.append(["RUN_EXTRA", None])
    wb.save(tmp_path / "Legend_for_Identifiers_of_Mass_spectrometry_files.xlsx")

    mzid_xml = """<?xml version="1.0" encoding="UTF-8"?>
<MzIdentML xmlns="http://psidev.info/psi/pi/mzIdentML/1.1">
  <SequenceCollection>
    <DBSequence id="DB1" accession="P12345"/>
    <Peptide id="PEP1"><PeptideSequence>EEFGHIJKY</PeptideSequence></Peptide>
    <PeptideEvidence id="PE1" dBSequence_ref="DB1" peptide_ref="PEP1"/>
  </SequenceCollection>
  <DataCollection>
    <Inputs>
      <SpectraData id="SD1" location="RUN_SHARED.mgf"/>
      <SpectraData id="SD2" location="RUN_WT_ONLY_KO.mgf"/>
      <SpectraData id="SD3" location="RUN_WT_ONLY_4402.mgf"/>
      <SpectraData id="SD4" location="RUN_KO.mgf"/>
      <SpectraData id="SD5" location="RUN_EXTRA.mgf"/>
    </Inputs>
    <AnalysisData>
      <SpectrumIdentificationList id="SIL1">
        <SpectrumIdentificationResult id="SIR1" spectraData_ref="SD1">
          <SpectrumIdentificationItem id="SII1" peptide_ref="PEP1" chargeState="2" passThreshold="true">
            <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
          </SpectrumIdentificationItem>
        </SpectrumIdentificationResult>
        <SpectrumIdentificationResult id="SIR2" spectraData_ref="SD2">
          <SpectrumIdentificationItem id="SII2" peptide_ref="PEP1" chargeState="2" passThreshold="true">
            <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
          </SpectrumIdentificationItem>
        </SpectrumIdentificationResult>
        <SpectrumIdentificationResult id="SIR3" spectraData_ref="SD3">
          <SpectrumIdentificationItem id="SII3" peptide_ref="PEP1" chargeState="2" passThreshold="true">
            <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
          </SpectrumIdentificationItem>
        </SpectrumIdentificationResult>
        <SpectrumIdentificationResult id="SIR4" spectraData_ref="SD4">
          <SpectrumIdentificationItem id="SII4" peptide_ref="PEP1" chargeState="2" passThreshold="true">
            <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
          </SpectrumIdentificationItem>
        </SpectrumIdentificationResult>
        <SpectrumIdentificationResult id="SIR5" spectraData_ref="SD5">
          <SpectrumIdentificationItem id="SII5" peptide_ref="PEP1" chargeState="2" passThreshold="true">
            <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
          </SpectrumIdentificationItem>
        </SpectrumIdentificationResult>
      </SpectrumIdentificationList>
    </AnalysisData>
  </DataCollection>
</MzIdentML>
"""
    with gzip.open(tmp_path / "peptides_1_1_0.mzid.gz", "wt", encoding="utf-8") as fh:
        fh.write(mzid_xml)

    df_k = parse_kaur_2023_b44_tapasin(tmp_path)
    assert len(df_k) == 5  # zero duplication of shared run
    by_r = df_k.set_index("run_id")
    assert by_r.loc["RUN_SHARED", "contrast_group_id"] == (
        "kaur_2023_b4405_tpn_ko;kaur_2023_b4405_vs_b4402"
    )
    assert by_r.loc["RUN_WT_ONLY_KO", "contrast_group_id"] == "kaur_2023_b4405_tpn_ko"
    assert by_r.loc["RUN_WT_ONLY_4402", "contrast_group_id"] == "kaur_2023_b4405_vs_b4402"
    assert by_r.loc["RUN_EXTRA", "eligibility_status"] == "excluded_batch_per_author_legend"


def test_1516_1517_primary_flanks_parity_and_independent_gene_ambiguity(tmp_path: Path) -> None:
    mp = pd.DataFrame(
        [
            # Non-canonical isoform appears first physically; canonical should win (#1516)
            {
                "peptide": "SIINFEKL",
                "proteome": "human_r112",
                "protein_id": "ENSP_NONCANON",
                "gene_id": "ENSG_A",
                "gene_name": "GENEA",
                "gene_biotype": "protein_coding",
                "transcript_id": "ENST_NONCANON",
                "is_canonical_transcript": False,
                "position": 50,
                "n_flank": "AAA",
                "c_flank": "BBB",
            },
            {
                "peptide": "SIINFEKL",
                "proteome": "human_r112",
                "protein_id": "ENSP_CANON",
                "gene_id": "ENSG_B",
                "gene_name": "GENEB",
                "gene_biotype": "protein_coding",
                "transcript_id": "ENST_CANON",
                "is_canonical_transcript": True,
                "position": 10,
                "n_flank": "AAA",
                "c_flank": "BBB",
            },
            # Same protein_id mapped at two positions -> n_mappings=2 vs n_protein_mappings=1 (#1517)
            {
                "peptide": "REPEATPEP",
                "proteome": "human_r112",
                "protein_id": "ENSP_REP",
                "gene_id": "ENSG_REP",
                "gene_name": "REP1",
                "gene_biotype": "protein_coding",
                "transcript_id": "ENST_REP",
                "is_canonical_transcript": True,
                "position": 10,
                "n_flank": "CCC",
                "c_flank": "DDD",
            },
            {
                "peptide": "REPEATPEP",
                "proteome": "human_r112",
                "protein_id": "ENSP_REP",
                "gene_id": "ENSG_REP",
                "gene_name": "REP1",
                "gene_biotype": "protein_coding",
                "transcript_id": "ENST_REP",
                "is_canonical_transcript": True,
                "position": 90,
                "n_flank": "EEE",
                "c_flank": "FFF",
            },
        ]
    )
    p = tmp_path / "peptide_mappings.parquet"
    mp.to_parquet(p, index=False)

    pf = build_primary_flanks_table(mp).set_index("peptide")
    tc = _primary_flank_summary(p).set_index("peptide")

    # Exact representative parity between primary_flanks and training_corpus (#1516)
    for col in (
        "protein_id",
        "gene_id",
        "gene_name",
        "transcript_id",
        "n_flank",
        "c_flank",
        "n_mappings",
    ):
        assert pf.loc["SIINFEKL", col] == tc.loc["SIINFEKL", col]
        assert pf.loc["REPEATPEP", col] == tc.loc["REPEATPEP", col]
    assert tc.loc["SIINFEKL", "protein_id"] == "ENSP_CANON"
    assert tc.loc["SIINFEKL", "gene_id"] == "ENSG_B"

    # Independent gene ambiguity vs flank uniqueness (#1517)
    assert tc.loc["SIINFEKL", "flank_status"] == "unique_flank_pair"
    assert tc.loc["SIINFEKL", "n_genes_mapped"] == 2
    assert tc.loc["SIINFEKL", "gene_mapping_status"] == "ambiguous_gene"

    assert tc.loc["REPEATPEP", "flank_status"] == "ambiguous_flank_pair"
    assert tc.loc["REPEATPEP", "n_mappings"] == 2
    assert tc.loc["REPEATPEP", "n_protein_mappings"] == 1
    assert tc.loc["REPEATPEP", "n_genes_mapped"] == 1
    assert tc.loc["REPEATPEP", "gene_mapping_status"] == "unique_gene"


def test_1406_unified_instrument_classification_and_1515_fdr_recovery() -> None:
    assert "qqq" in INSTRUMENT_FAMILY_VALUES
    cases = [
        ("LTQ", "ion_trap", "IonTrap"),
        ("LTQ-FT", "fticr", "FTICR"),
        ("LTQ Orbitrap XL", "orbitrap", "Orbitrap"),
        ("TSQ Altis", "qqq", "QqQ"),
        ("triple quadrupole (TSQ Altis)", "qqq", "QqQ"),
        ("LCQ; TSQ", "mixed", "Mixed"),
        ("TSQ; LCQ", "mixed", "Mixed"),
        ("Orbitrap Fusion Lumos / TripleTOF 5600+", "mixed", "Mixed"),
        ("TripleTOF 5600+ / Orbitrap Fusion Lumos", "mixed", "Mixed"),
        ("MALDI-TOF/TOF", "maldi", "MALDI"),
        ("Q Exactive / Q Exactive HF", "orbitrap", "Orbitrap"),
    ]
    for raw_inst, exp_fam, exp_type in cases:
        assert classify_instrument_family(raw_inst) == exp_fam, raw_inst
        assert _classify_instrument(raw_inst) == exp_type, raw_inst

    # #1515: all four PRIDE studies now declare verified scoped FDR thresholds
    ms_acq = load_ms_acquisition()["pmids"]
    for pmid in (31154438, 29393594, 31530632, 29632046):
        fdr_raw = str(ms_acq[pmid].get("fdr") or "").strip()
        assert fdr_raw, pmid
        fmin, fmax, tier, lvl = parse_fdr_metadata(fdr_raw)
        assert fmin == 1.0 and fmax == 5.0
        assert tier == "moderate_le_5pct"
        assert lvl in {"peptide", "mixed"}
