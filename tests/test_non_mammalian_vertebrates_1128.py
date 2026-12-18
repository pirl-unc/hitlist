"""Tests for #1128 Wave C: expanded non-mammalian vertebrate MHC datasets & proteomes."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl

from hitlist.downloads import SPECIES_PROTEOMES
from hitlist.processing_assays import (
    PROCESSING_ASSAY_COLUMNS,
    ingest_processing_assay_dataset,
    ingestible_processing_assay_datasets,
    load_processing_assays_registry,
    parse_cagi_2026_cyhv2_mhcii,
    parse_halabi_2021_chicken_blb2,
    parse_harrison_2026_chicken_bf2_2101,
    validate_processing_assays_frame,
)


def test_wave_c_teleost_proteomes_and_registry_entries():
    assert SPECIES_PROTEOMES["Salmo salar"] == {
        "kind": "uniprot",
        "proteome_id": "UP001652741",
        "expected_taxon_id": 8030,
    }
    assert SPECIES_PROTEOMES["Danio rerio"] == {
        "kind": "uniprot",
        "proteome_id": "UP000000437",
        "expected_taxon_id": 7955,
    }
    assert SPECIES_PROTEOMES["Gadus morhua"] == {
        "kind": "uniprot",
        "proteome_id": "UP000694546",
        "expected_taxon_id": 8049,
    }

    reg = load_processing_assays_registry()
    ingestible = set(ingestible_processing_assay_datasets())
    for ds_id in (
        "halabi_2021_chicken_blb2",
        "harrison_2026_chicken_bf2_2101",
        "cagi_2026_cyhv2_mhcii",
    ):
        assert ds_id in reg
        assert ds_id in ingestible
        assert all(asset["sha256"] for asset in reg[ds_id]["source_assets"])

    for audited_id in (
        "dieseth_2008_salmon_sasa_uba",
        "star_2011_cod_mhc_loss",
        "dijkstra_2015_zebrafish_mhc_lineages",
        "wu_2021_shark_mhc_class1",
    ):
        assert audited_id in reg
        assert audited_id not in ingestible
        assert reg[audited_id]["ingestion_status"] == "no_public_machine_readable_table"


def test_parse_halabi_2021_chicken_blb2(tmp_path: Path):
    for fname, rows in (
        (
            "pbio.3001057.s016.xlsx",
            [
                [None, 2019],
                [None, "uninfected bursal B cells"],
                ["Length", "Sequence", "Gene", "Protein Group Accessions", "BLB Motif"],
                [15, "NPFVTSDRmKLAQST", "ACTB", "P60706;A0A1D5", "1"],
            ],
        ),
        (
            "pbio.3001057.s017.xlsx",
            [
                [None, 2019],
                [None, "RB1B-infected bursal B cells"],
                ["Length", "Sequence", "Gene", "Protein Group Accessions", "BLB Motif"],
                [14, "TRAPAIAYLKQSDT", "MDV060", "Q9E6M8", "2"],
            ],
        ),
    ):
        wb = openpyxl.Workbook()
        ws = wb.active
        assert ws is not None
        for r in rows:
            ws.append(r)
        wb.save(tmp_path / fname)

    df = parse_halabi_2021_chicken_blb2(tmp_path)
    assert tuple(df.columns) == PROCESSING_ASSAY_COLUMNS
    validate_processing_assays_frame(df)
    assert len(df) == 2
    assert set(df["mhc_species"]) == {"Gallus gallus"}
    assert set(df["mhc_class"]) == {"II"}
    assert set(df["mhc_allele_set"]) == {"Gaga-BLB1*02:01;Gaga-BLB2*02:01"}
    by_pep = df.set_index("peptide")
    assert by_pep.loc["NPFVTSDRMKLAQST", "peptide_modifications_raw"] == "Met_ox"
    assert by_pep.loc["NPFVTSDRMKLAQST", "control_arm_id"] == ""
    assert by_pep.loc["TRAPAIAYLKQSDT", "control_arm_id"] == "m11_b2_2019_uninfected"
    assert len(ingest_processing_assay_dataset("halabi_2021_chicken_blb2", tmp_path)) == 2


def test_halabi_controls_require_a_measured_same_year_baseline(tmp_path: Path):
    # Only S3 and S4 share S2's 2019 experiment.
    for suffix in range(15, 21):
        wb = openpyxl.Workbook()
        ws = wb.active
        assert ws is not None
        ws.append(["Sequence"])
        if suffix != 16:
            ws.append(["NPFVTSDRMKLAQST"])
        wb.save(tmp_path / f"pbio.3001057.s{suffix:03d}.xlsx")

    without_baseline = parse_halabi_2021_chicken_blb2(tmp_path)
    assert len(without_baseline) == 5
    assert without_baseline["control_arm_id"].eq("").all()

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Sequence"])
    ws.append(["NPFVTSDRMKLAQST"])
    wb.save(tmp_path / "pbio.3001057.s016.xlsx")
    measured = parse_halabi_2021_chicken_blb2(tmp_path)
    assert len(measured) == 6
    baseline = "m11_b2_2019_uninfected"
    assert measured.set_index("arm_id")["control_arm_id"].to_dict() == {
        "m11_b2_2018_rb1b": "",
        baseline: "",
        "m11_b2_2019_rb1b": baseline,
        "m11_b2_2019_cvi988": baseline,
        "m11_b2_2020_rb1b": "",
        "m11_b2_2020_cvi988": "",
    }


def test_parse_harrison_2026_chicken_bf2_2101(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Immunopeptidomics"
    ws.append(["Original immunopeptidomics data"])
    ws.append([])
    ws.append(["Peptide", "-10lgP", "Mass", "ppm", "m/z", "RT", "Scan", "instrument", "len", "acc"])
    ws.append(["GVAEEYGASTL", 42.5, 1080.5, 1.2, 541.2, 32.1, "F1:100", "TT", 11, "P21804"])
    ws.append(["KM(+15.99)DTLRVL", 31.0, 990.1, 0.8, 496.0, 28.4, "F1:101", "TT", 8, "Q5ZJ20"])
    fpath = tmp_path / "elife-111098-fig17-data1-v1.xlsx"
    wb.save(fpath)

    df = parse_harrison_2026_chicken_bf2_2101(fpath)
    validate_processing_assays_frame(df)
    assert len(df) == 2
    assert set(df["mhc_allele_set"]) == {"Gaga-BF2*021:01"}
    assert set(df["b2m_species"]) == {"Gallus gallus"}
    assert set(df["peptide"]) == {"GVAEEYGASTL", "KMDTLRVL"}
    by_pep = df.set_index("peptide")
    assert by_pep.loc["KMDTLRVL", "peptide_modifications_raw"] == "(+15.99)"
    assert len(ingest_processing_assay_dataset("harrison_2026_chicken_bf2_2101", tmp_path)) == 2


def test_parse_cagi_2026_cyhv2_mhcii(tmp_path: Path):
    buf = io.BytesIO()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Table S1: C. gibelio MHC-II CyHV-2 peptides"])
    ws.append(["Peptide Sequences", "PSM Score", "Corresponding Protein", "Categories"])
    ws.append(["FRANELRKVDT", 0.343, "ORF88", "Unclassified proteins"])
    ws.append(["SPKPLMYVQT", 0.309, "ORF88", "Unclassified proteins"])
    wb.save(buf)

    zpath = tmp_path / "PMC12911862_supplementaryFiles.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("jvi.01870-25-s0004.xlsx", buf.getvalue())

    df = parse_cagi_2026_cyhv2_mhcii(zpath)
    validate_processing_assays_frame(df)
    assert len(df) == 2
    assert set(df["mhc_species"]) == {"Carassius gibelio"}
    assert set(df["source_organism"]) == {"Cyprinid herpesvirus 2"}
    assert set(df["mhc_allele_set"]) == {"CarassiusGibelio-DDA;CarassiusGibelio-DFA"}
    assert len(ingest_processing_assay_dataset("cagi_2026_cyhv2_mhcii", tmp_path)) == 2
