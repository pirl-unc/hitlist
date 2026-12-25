"""Tests for #1128 Wave B: non-classical MHC & NK / KIR / innate-receptor assays."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pytest

from hitlist.processing_assays import (
    PROCESSING_ASSAY_COLUMNS,
    ingest_processing_assay_dataset,
    ingestible_processing_assay_datasets,
    load_processing_assays_registry,
    parse_huisman_2023_hlae_nkg2x,
    parse_lin_2023_hlae_sp_nkg2,
    parse_morales_2025_hlag_hcmv,
    parse_murakoshi_2025_kir2dl2_hlac12,
    parse_sim_2021_kir2dl2_3_hlac,
    validate_processing_assays_frame,
)


def _save_workbook(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        assert ws is not None
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def test_wave_b_registry_entries_and_honest_audits():
    reg = load_processing_assays_registry()
    ingestible = set(ingestible_processing_assay_datasets())
    for ds_id in (
        "huisman_2023_hlae_nkg2x",
        "lin_2023_hlae_sp_nkg2",
        "murakoshi_2025_kir2dl2_hlac12",
        "sim_2021_kir2dl2_3_hlac",
        "morales_2025_hlag_hcmv",
    ):
        assert ds_id in reg
        assert ds_id in ingestible
        assert reg[ds_id]["source_assets"][0]["sha256"]

    for audited_id, expected_status in (
        ("dulberger_2017_hlaf_elution", "access_gated_or_manual_download"),
        ("garcia_beltran_2016_hlaf_kir3ds1", "no_public_machine_readable_table"),
        ("sim_2023_kir_hlac_specificity", "access_gated_or_manual_download"),
        ("hammer_2018_ul40_nkg2c", "no_public_machine_readable_table"),
        ("mr1_cd1d_nonpeptidic_ligands", "non_peptidic_small_molecule_ligandome"),
    ):
        assert audited_id in reg
        assert audited_id not in ingestible
        assert reg[audited_id]["ingestion_status"] == expected_status


def test_parse_huisman_2023_hlae_nkg2x(tmp_path: Path):
    row_9 = [None] * 32
    row_9[15], row_9[16] = "VMAPRTLLL", 420
    row_9[18], row_9[19] = "VMAPRTLFL", 315
    row_9[21], row_9[22] = "VMAPRTLVL", 88
    row_9[24], row_9[25] = "VMAPRTLIL", 95
    row_9[27], row_9[28] = "VMPPRTLLL", 64
    row_9[30], row_9[31] = "VMAPRTVLL", 120
    row_10 = [None] * 11
    row_10[9], row_10[10] = "VMAPRTLLLA", 55
    xlsx = _save_workbook(
        tmp_path / "41467_2023_40220_MOESM3_ESM.xlsx",
        {
            "9mer peptides": [["hdr"] * 32, row_9],
            "10mer peptides": [["hdr"] * 11, row_10],
        },
    )
    df = parse_huisman_2023_hlae_nkg2x(xlsx)
    assert tuple(df.columns) == PROCESSING_ASSAY_COLUMNS
    validate_processing_assays_frame(df)
    assert len(df) == 7
    assert set(df["mhc_allele_set"]) == {"HLA-E*01:03"}
    assert df["effector_receptor_family"].value_counts().to_dict() == {
        "nkg2c_cd94": 4,
        "nkg2a_cd94": 3,
    }
    assert (df["endpoint"] == "nkg2_cd94_binding").all()
    assert set(df["cell_line_name"]) == {"Saccharomyces_cerevisiae_RJY100"}
    dispatched = ingest_processing_assay_dataset("huisman_2023_hlae_nkg2x", tmp_path)
    assert len(dispatched) == 7


def test_parse_lin_2023_hlae_sp_nkg2(tmp_path: Path):
    xlsx = _save_workbook(
        tmp_path / "41590_2023_1523_MOESM8_ESM.xlsx",
        {
            "b": [
                [None, "Jurkat-NKG2A", None, None, "p", "Jurkat-NKG2C", None, None, "p"],
                ["1A/3A/4A/2C", 34.9, 34.4, 32.0, 3.6e-6, 27.9, 26.4, 27.6, 1.0e-6],
                ["G", 81.9, 82.6, 81.7, 1.7e-9, 68.9, 69.3, 69.4, 3.8e-9],
                ["DMSO", 1.7, 1.5, 1.1, None, 1.1, 0.1, 0.8, None],
            ],
            "c": [
                [
                    None,
                    "NKG2A E0101",
                    None,
                    None,
                    "p",
                    None,
                    "NKG2A E0103",
                    None,
                    None,
                    "p",
                    None,
                    "NKG2C E0101",
                    None,
                    None,
                    "p",
                    None,
                    "NKG2C E0103",
                    None,
                    None,
                    "p",
                ],
                [
                    "1C",
                    44.4,
                    49.7,
                    49.0,
                    9.3e-6,
                    None,
                    61.5,
                    65.0,
                    66.0,
                    1.3e-6,
                    None,
                    10.2,
                    11.0,
                    10.5,
                    2.0e-4,
                    None,
                    18.0,
                    19.0,
                    17.5,
                    5.0e-5,
                ],
            ],
        },
    )
    df = parse_lin_2023_hlae_sp_nkg2(xlsx)
    validate_processing_assays_frame(df)
    assert len(df) == 30  # 24 peptide rows + 6 DMSO vehicle control rows (#1227)
    assert {p for p in df["peptide"] if p} == {"VMAPRTLLL", "VMAPRTLFL", "VMAPRTLIL"}
    assert "dmso_vehicle" in set(df["arm_id"])
    assert set(df["mhc_allele_set"]) == {"HLA-E*01:01", "HLA-E*01:03"}
    assert set(df["effector_receptor_family"]) == {"nkg2a_cd94", "nkg2c_cd94"}


def test_parse_murakoshi_2025_and_sim_2021_kir(tmp_path: Path):
    from hitlist.processing_assays import _deterministic_assay_record_id

    mura_xlsx = _save_workbook(
        tmp_path / "41467_2025_64768_MOESM4_ESM.xlsx",
        {
            "Fig4": [
                ["Fig.4a"],
                [None, "left panel:HLA-C*12:02-PolIY10"],
                [
                    None,
                    "KIR2D concentration (mM):x-axis",
                    "KIR2DL2 (RU):y-axis-circle",
                    "KIR3DL3 (RU):y-axis-square",
                    "KIR2DS2 (RU):y-axis-triangle",
                ],
                [None, 1.7, 163.9, 128.3, -1.9],
                [None, "Right panel:HLA-C*12:02-PolIY11"],
                [
                    None,
                    "KIR2D concentration (mM):x-axis",
                    "KIR2DL2 (RU):y-axis-circle",
                    "KIR3DL3 (RU):y-axis-square",
                    "KIR2DS2 (RU):y-axis-triangle",
                ],
                [None, 1.7, 0.2, 0.4, -1.4],
            ],
            "Table S3": [
                ["Table S3"],
                [None, "Donor ID", "KIR", "CD107a/IFNg"],
                [None, None, None, "no peptide", None, None, "IY10", None, None, "IY10-9A"],
                [
                    None,
                    "SH448",
                    "2DL2+2DS2+2DL3-",
                    13.3,
                    14.3,
                    11.8,
                    10.1,
                    9.0,
                    9.7,
                    12.8,
                    13.9,
                    10.9,
                ],
            ],
        },
    )
    df_mura = parse_murakoshi_2025_kir2dl2_hlac12(mura_xlsx)
    validate_processing_assays_frame(df_mura)
    assert len(df_mura) == 15  # 6 SPR + 6 pulsed flow + 3 no_peptide baseline flow (#1227)
    assert {p for p in df_mura["peptide"] if p} == {"ILKEPVHGVY", "ILKEPVHGVYY", "ILKEPVHGAY"}
    assert set(df_mura["mhc_allele_set"]) == {"HLA-C*12:02"}
    assert set(df_mura["effector_receptor_family"]) == {"kir"}
    assert set(df_mura["endpoint"]) == {"kir_binding", "nk_degranulation_ifng"}

    # #1264: Verify Fig. 4a SPR reconciliation (receptors, analyte concentration, coordinates & aliases)
    spr = df_mura[df_mura["endpoint"] == "kir_binding"]
    flow = df_mura[df_mura["endpoint"] == "nk_degranulation_ifng"]
    assert len(spr) == 6
    assert len(flow) == 9
    assert "SH448_2DL2+2DS2+2DL3-_no_peptide" in set(flow["arm_id"])

    # Reconciled KIR2DL3 replaces KIR3DL3 in active_machinery, arm_id, contrast_group_id, perturbation_target
    assert set(spr["effector_receptor_name"]) == {"KIR2DL2", "KIR2DL3", "KIR2DS2"}
    assert set(spr["effector_receptor_reported_raw"]) == {"KIR2DL2", "KIR3DL3", "KIR2DS2"}
    assert not spr["active_machinery"].str.contains("KIR3DL3").any()
    assert not spr["arm_id"].str.contains("kir3dl3").any()
    assert not spr["contrast_group_id"].str.contains("KIR3DL3").any()
    assert not spr["perturbation_target"].str.contains("KIR3DL3").any()
    assert not spr["source_locator"].str.contains("KIR").any()

    # Column D (KIR3DL3 -> KIR2DL3) preserves both spellings, receptor-independent coordinate, and legacy alias
    col_d = spr[spr["effector_receptor_name"] == "KIR2DL3"]
    assert len(col_d) == 2
    assert (col_d["effector_receptor_reported_raw"] == "KIR3DL3").all()
    assert (col_d["active_machinery"] == "B2M;HLA-C;KIR2DL3").all()
    pol10_d = col_d[col_d["peptide"] == "ILKEPVHGVY"].iloc[0]
    assert pol10_d["source_locator"] == "41467_2025_64768_MOESM4_ESM.xlsx!Fig4:D4;conc=B4;hdr=D3,B3"
    assert pol10_d["assay_record_id_aliases"] == _deterministic_assay_record_id(
        "murakoshi_2025_kir2dl2_hlac12", ("fig4a_spr", "PolIY10", "KIR3DL3", 1.7)
    )
    assert pol10_d["assay_record_id"] != pol10_d["assay_record_id_aliases"]
    assert "KIR3DL3" in pol10_d["source_conflict_note"]
    assert "KIR2DL3" in pol10_d["source_conflict_note"]
    assert "mM" in pol10_d["source_conflict_note"]
    assert "uM" in pol10_d["source_conflict_note"]

    # Analyte concentration is strictly separate from inhibitor_concentration_um across all SPR rows
    assert spr["inhibitor_concentration_um"].isna().all()
    assert (spr["analyte_concentration_um"] == 1.7).all()
    assert (spr["analyte_concentration_raw"] == "1.7").all()
    assert (spr["analyte_concentration_unit_raw"] == "mM").all()

    # Table S3 flow observations stay cleanly separate and untouched
    assert flow["inhibitor_concentration_um"].isna().all()
    assert flow["analyte_concentration_um"].isna().all()
    assert (flow["assay_record_id_aliases"] == "").all()
    assert (flow["source_conflict_note"] == "").all()

    # Validator rejects negative analyte_concentration_um
    bad_analyte = df_mura.copy()
    bad_analyte.loc[bad_analyte.index[0], "analyte_concentration_um"] = -0.5
    with pytest.raises(ValueError, match="negative analyte_concentration_um"):
        validate_processing_assays_frame(bad_analyte)

    sim_xlsx = _save_workbook(
        tmp_path / "41467_2021_22359_MOESM4_ESM.xlsx",
        {
            "Fig3B": [
                [None, "2DL2 C*0702 RL9", None, None, None, None, "2DL3 C*0702 RL9"],
                ["WT", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                ["K44A", 1.32, 1.14, 0.93, 0.81, 1.34, 0.96, 0.83, 0.91, None],
            ],
            "Fig3C": [
                [None, "2DL2 C*0304 GL9", None, None, None, None, "2DL3 C*0304 GL9"],
                ["WT", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ],
        },
    )
    df_sim = parse_sim_2021_kir2dl2_3_hlac(sim_xlsx)
    validate_processing_assays_frame(df_sim)
    assert len(df_sim) == 26
    assert set(df_sim["mhc_allele_set"]) == {"HLA-C*07:02", "HLA-C*03:04"}
    assert set(df_sim["peptide"]) == {"RYRPGTVAL", "GAVDPLLAL"}
    assert set(df_sim["effector_receptor_family"]) == {"kir"}


def test_parse_morales_2025_hlag_hcmv(tmp_path: Path):
    s3_buf = io.BytesIO()
    wb3 = openpyxl.Workbook()
    ws3 = wb3.active
    assert ws3 is not None
    ws3.append(["S3 Table"])
    ws3.append([])
    ws3.append(["Name", "Sequence", "Length", "Protein", "Gene", "Position", "Protein ID"])
    ws3.append(["VM9L", "VMVSSSLVL", 9, "vIL-10", "UL111A", "4-12", "Q0QIF7"])
    ws3.append(["HL9L", "HLVPSGNVL", 9, "DNA pol", "UL54", "126-134", "Q9WHN3"])
    wb3.save(s3_buf)

    s6_buf = io.BytesIO()
    wb6 = openpyxl.Workbook()
    ws6 = wb6.active
    assert ws6 is not None
    ws6.append(["S6 Table"])
    ws6.append([])
    ws6.append([])
    ws6.append(["Peptide", "Rank", "Binding to RMA-S/G1m", "Binding to RMA-S/E"])
    ws6.append(["VM9L", 0.2, "***", "*"])
    ws6.append(["HL9L", 0.9, "**", "-"])
    wb6.save(s6_buf)

    zpath = tmp_path / "PMC12065092_supplementaryFiles.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("TAN-105-e70089-s002.xlsx", s3_buf.getvalue())
        zf.writestr("TAN-105-e70089-s007.xlsx", s6_buf.getvalue())

    df = parse_morales_2025_hlag_hcmv(zpath)
    validate_processing_assays_frame(df)
    assert len(df) == 6
    assert set(df["mhc_allele_set"]) == {"HLA-G*01:01", "HLA-E*01:03"}
    assert set(df["endpoint"]) == {"mhc_capture_detection", "mhc_surface_stabilization"}
