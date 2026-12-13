"""Tests for #1143: MEROPS 15-aa flank backfill, Soh 2024 20S kinetics, and ProteomeTools MS1."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd

from hitlist.processing_assays import (
    index_source_assets,
    load_processing_assays_registry,
    parse_merops_endolysosomal_proteases,
    parse_proteometools_ms1,
    parse_soh2024_digestion,
)


def _merops_line(
    cle_id: str,
    m_code: str,
    p_toks: tuple[str, ...],
    uniprot: str,
    p1_pos: str,
    organism: str = "Homo sapiens",
    method: str = "MS",
    cleavage_type: str = "physiological",
) -> str:
    # 23 tab-separated columns matching MEROPS Substrate_search.txt
    cols = [""] * 23
    cols[0] = f"'{cle_id}'"
    cols[1] = f"'{m_code}'"
    for i, tok in enumerate(p_toks):
        cols[4 + i] = f"'{tok}'"
    cols[12] = "'TestRef 2022'"
    cols[13] = f"'{uniprot}'" if uniprot else "NULL"
    cols[14] = f"'{p1_pos}'" if p1_pos else "NULL"
    cols[15] = f"'{organism}'"
    cols[20] = f"'{method}'"
    cols[22] = f"'{cleavage_type}'"
    return "\t".join(cols)


def test_merops_backfills_substrate_sequence_and_verified_15aa_flanks(tmp_path: Path):
    # 40-aa synthetic protein:
    # 1..15: M A C D E F G H I K L M N P Q
    # 16..20: R S T V W  (P4..P1 at p1_pos=20 -> S T V W)
    # 21..35: Y A C D E F G H I K L M N P Q (P1'..P4' -> Y A C D)
    # 36..40: R S T V W
    seq = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW"
    assert len(seq) == 40
    lines = [
        # Exact coordinate match at interior position p1_pos=20 (STVW | YACD)
        _merops_line(
            "CLE1",
            "C01.034",
            ("Ser", "Thr", "Val", "Trp", "Tyr", "Ala", "Cys", "Asp"),
            "P12345",
            "20",
        ),
        # Coordinate mismatch at p1_pos=10 — must NOT fabricate flanks or populate substrate_sequence
        _merops_line(
            "CLE2",
            "C01.034",
            ("Ser", "Thr", "Val", "Trp", "Tyr", "Ala", "Cys", "Asp"),
            "P12345",
            "10",
        ),
        # Exact match near N-terminus (p1_pos=2: M A | C D E F)
        _merops_line(
            "CLE3", "C01.032", ("-", "-", "Met", "Ala", "Cys", "Asp", "Glu", "Phe"), "P12345", "2"
        ),
        # Unresolved UniProt accession — keeps original 4-aa MEROPS flanks
        _merops_line(
            "CLE4",
            "C13.004",
            ("Gly", "Ala", "Val", "Asn", "Leu", "Ile", "Phe", "Tyr"),
            "Q99999",
            "20",
        ),
    ]
    src = tmp_path / "Substrate_search.txt"
    src.write_text("\n".join(lines) + "\n", encoding="latin-1")

    df = parse_merops_endolysosomal_proteases(src, substrate_sequences={"P12345": seq})
    assert len(df) == 4
    by_id = {row["assay_record_id"]: row for row in df.to_dict("records")}

    # CLE1: verified interior 15-aa flanks + full substrate_sequence
    r1 = by_id["merops2022:CLE1"]
    assert r1["substrate_sequence"] == seq
    assert r1["n_flank_15"] == seq[5:20]
    assert len(r1["n_flank_15"]) == 15
    assert r1["n_flank_15"].endswith("STVW")
    assert r1["c_flank_15"] == seq[20:35]
    assert len(r1["c_flank_15"]) == 15
    assert r1["c_flank_15"].startswith("YACD")
    assert r1["is_substrate_n_term"] is False
    assert r1["is_substrate_c_term"] is False

    # CLE2: coordinate mismatch -> no substrate_sequence, original 4-aa flanks preserved
    r2 = by_id["merops2022:CLE2"]
    assert r2["substrate_sequence"] == ""
    assert r2["n_flank_15"] == "STVW"
    assert r2["c_flank_15"] == "YACD"

    # CLE3: near N-terminus -> 2-aa N-flank, 15-aa C-flank
    r3 = by_id["merops2022:CLE3"]
    assert r3["substrate_sequence"] == seq
    assert r3["n_flank_15"] == "MA"
    assert r3["c_flank_15"] == seq[2:17]
    assert len(r3["c_flank_15"]) == 15

    # CLE4: unresolved accession -> original 4-aa flanks preserved
    r4 = by_id["merops2022:CLE4"]
    assert r4["substrate_sequence"] == ""
    assert r4["n_flank_15"] == "GAVN"
    assert r4["c_flank_15"] == "LIFY"


def test_parse_soh2024_digestion_nested_zip_restores_il_and_preserves_caveats(tmp_path: Path):
    subseq = "ABCDEFGHIJKLMNOPQRSTUVWYACDEFGHIKLMNPQRSTVW"
    # Slice 16..24 (1-based): P Q R S T U? Wait use canonical 20 AAs only!
    subseq = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW"
    # 1-based positions 10..18 -> seq[9:18] = "KLMNPQRST" (contains I? Let's use 8..16 -> "HIKLMNPQR")
    assert subseq[7:16] == "HIKLMNPQR"

    header = (
        "substrateID,pepSeq,biological_replicate,digestTimes,intensities,substrateSeq,"
        "productType,spliceType,positions,noScans,assignedScans,spectralAngles,qValues,"
        "ionScores,deltaRTs,charges,modifications\n"
    )
    annexin_csv = (
        header
        # PCP with I->L substitution in pepSeq ("HLKLMNPQR") -> must restore native "HIKLMNPQR"!
        + f"AnnexinA1,HLKLMNPQR,M1,0;1;4,0;1500.5;NA,{subseq},PCP,PCP,8_16,2,s1;s2,0.8;0.9,0.001;0.002,20;25,0.1;0.2,2;2,HLKLMNPQR;HLKLMNPQR\n"
        # Spliced cis PSP
        + f"AnnexinA1,MACDVWYA,M1,0;2,0;500.0,{subseq},PSP,cis;revCis,1_4_19_22,1,s3,0.85,0.005,18,0.1,2,MACDVWYA\n"
        # Annotation-only NA row -> skipped cleanly
        + f"AnnexinA1,MACDEFGH,NA,NA,NA,{subseq},NA,NA,NA,0,,NA,NA,NA,NA,NA,NA\n"
    )
    rf1_csv = (
        header
        + f"RF1,HIKLMNPQR,b1,0;1,0;900.0,{subseq},PCP,PCP,8_16,1,s4,0.8,0.001,20,0.1,2,HIKLMNPQR\n"
    )

    outer_zip = tmp_path / "aSPIRE_outputs_zip.zip"
    with zipfile.ZipFile(outer_zip, "w") as outer:
        for ctx, csv_text in (("aSPIRE_AnnexinA1", annexin_csv), ("aSPIRE_RF1", rf1_csv)):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as inner:
                inner.writestr(f"{ctx}/{ctx.removeprefix('aSPIRE_')}_finalKinetics.csv", csv_text)
            outer.writestr(f"aSPIRE_outputs_zip/{ctx}.zip", buf.getvalue())

    df = parse_soh2024_digestion(tmp_path)
    # 3 time points (PCP) + 2 time points (PSP) + 2 time points (RF1 b1) = 7 rows
    assert len(df) == 7
    assert set(df["dataset_id"]) == {"soh2024_digestion"}
    assert set(df["processing_pathway"]) == {"cell_free_proteasome_digest"}
    assert set(df["endpoint"]) == {"proteasome_cleavage"}

    pcp_rows = df[(df["substrate_id"] == "AnnexinA1") & (~df["is_spliced"])]
    assert len(pcp_rows) == 3
    # Native I/L restored from substrateSeq
    assert set(pcp_rows["peptide"]) == {"HIKLMNPQR"}
    assert set(pcp_rows["n_flank_15"]) == {subseq[0:7]}
    assert set(pcp_rows["c_flank_15"]) == {subseq[16:31]}
    assert set(pcp_rows["start_pos"]) == {8}
    assert set(pcp_rows["end_pos"]) == {16}
    assert set(pcp_rows["instrument"]) == {"Q Exactive HF-X"}
    assert set(pcp_rows["eligibility_status"]) == {
        "postprocessing_forced_zero",
        "admitted",
        "postprocessing_missing",
    }

    psp_rows = df[df["is_spliced"]]
    assert len(psp_rows) == 2
    assert set(psp_rows["splice_type"]) == {"cis"}

    rf1_rows = df[df["substrate_id"] == "RF1"]
    assert len(rf1_rows) == 2
    assert set(rf1_rows["eligibility_status"]) == {"rf1_b1_time_conflict"}
    assert set(rf1_rows["source_organism"]) == {"Escherichia coli"}


def test_parse_proteometools_ms1_planned_observed_and_unobserved(tmp_path: Path):
    # Create synthetic planned-peptides workbook
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "HLA Class I"
    ws1.append(["Pool name", "Sequence"])
    ws1.append(["TUM_HLA_1", "SIINFEKLI"])  # admitted (unmodified, PEP < 0.01)
    ws1.append(["TUM_HLA_1", "GILGFVFTI"])  # modified -> intended_modified_or_high_pep
    ws1.append(["TUM_HLA_1", "NLVPMVATI"])  # unobserved -> planned_unobserved_synthesis_or_ms
    ws2 = wb.create_sheet("HLA Class II")
    ws2.append(["Pool name", "Sequence"])
    ws2.append(["TUM_HLA2_1", "AAAKPVTNIQRSQ"])
    wb.save(tmp_path / "41467_2021_23713_MOESM4_ESM.xlsx")

    # Stage TUM_HLA_1 pool files
    p1 = tmp_path / "pools" / "TUM_HLA_1"
    p1.mkdir(parents=True)
    (p1 / "peptides.txt").write_text(
        "Sequence\tIntensity\tPEP\tReverse\tPotential contaminant\n"
        "SIINFEKLI\t25000000\t0.0005\t\t\n"
        "GILGFVFTI\t12000000\t0.001\t\t\n"
        "OFFPLANNI\t5000000\t0.0002\t\t\n"
        "REVPEPTII\t9999999\t0.0001\t+\t\n",
        encoding="utf-8",
    )
    (p1 / "modificationSpecificPeptides.txt").write_text(
        "Sequence\tModifications\tReverse\tPotential contaminant\n"
        "SIINFEKLI\tUnmodified\t\t\n"
        "GILGFVFTI\tOxidation (M)\t\t\n"
        "OFFPLANNI\tUnmodified\t\t\n",
        encoding="utf-8",
    )

    df = parse_proteometools_ms1(tmp_path)
    # 3 non-reverse observed + 1 planned-unobserved = 4 rows
    assert len(df) == 4
    assert set(df["dataset_id"]) == {"proteometools_ms1"}
    assert set(df["processing_pathway"]) == {"synthetic_ms_library"}
    assert set(df["included_processing_stages"]) == {"ms_detection"}
    assert set(df["mhc_construct"]) == {"none"}
    assert set(df["extraction_method"]) == {"synthetic_pool"}
    assert set(df["endpoint"]) == {"synthetic_ms1_response"}
    assert set(df["mhc_class"]) == {"I"}
    assert set(df["lod_basis"]) == {"empirical_run_min"}

    by_pep = {row["peptide"]: row for row in df.to_dict("records")}
    assert "REVPEPTII" not in by_pep
    assert by_pep["SIINFEKLI"]["eligibility_status"] == "admitted"
    assert by_pep["SIINFEKLI"]["value_status"] == "observed"
    assert by_pep["GILGFVFTI"]["eligibility_status"] == "intended_modified_or_high_pep"
    assert by_pep["GILGFVFTI"]["peptide_modifications_raw"] == "Oxidation (M)"
    assert by_pep["OFFPLANNI"]["eligibility_status"] == "off_planned_identification"
    assert by_pep["NLVPMVATI"]["eligibility_status"] == "planned_unobserved_synthesis_or_ms"
    assert by_pep["NLVPMVATI"]["value_status"] == "missing"
    assert pd.isna(by_pep["NLVPMVATI"]["quant_value"])


def test_registry_indexes_soh2024_and_proteometools_remote_zip_members():
    reg = load_processing_assays_registry()
    assert "soh2024_digestion" in reg
    assert "proteometools_ms1" in reg
    assert reg["soh2024_digestion"]["ingestion_status"] == "ingestible"
    assert reg["proteometools_ms1"]["ingestion_status"] == "ingestible"

    pt_assets = index_source_assets(reg["proteometools_ms1"])
    assert "41467_2021_23713_MOESM4_ESM.xlsx" in pt_assets
    assert "pools/TUM_HLA_1/peptides.txt" in pt_assets
    assert "pools/TUM_HLA2_1/peptides.txt" in pt_assets
    assert len(pt_assets["pools/TUM_HLA_1/peptides.txt"]["sha256"]) == 64
    assert pt_assets["pools/TUM_HLA_1/peptides.txt"]["url"].startswith(
        "https://ftp.pride.ebi.ac.uk/"
    )
