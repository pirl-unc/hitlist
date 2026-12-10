"""Unit tests for Welsh 2020 H2-O (HLA-DO) WT vs KO Stage 5 quantitative MS adapter (#1096)."""

from __future__ import annotations

import openpyxl

from hitlist.quantitative_ms import (
    ingestible_quantitative_ms_datasets,
    load_quantitative_ms_registry,
    parse_welsh_2020_h2o_ko_tables,
)


def _write_xlsx(path, sheet_name: str, rows: list[list[object]]) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = sheet_name
    for row in rows:
        ws.append(row)
    wb.save(path)


def test_welsh_2020_registered_and_ingestible():
    reg = load_quantitative_ms_registry()
    assert "welsh_2020_h2o_ko" in reg
    assert "welsh_2020_h2o_ko" in ingestible_quantitative_ms_datasets()
    entry = reg["welsh_2020_h2o_ko"]
    assert entry["pmid"] == 32069316
    assert entry["mhc_species"] == "Mus musculus"
    assert entry["mhc_class"] == "II"
    assert entry["processing_pathway"] == "endogenous_whole_cell"
    assert len(entry["source_assets"]) == 3
    for asset in entry["source_assets"]:
        assert len(asset["sha256"]) == 64
        assert asset["url"].startswith("https://journals.plos.org/plosbiology/article/file")


def test_parse_welsh_2020_h2o_ko_tables(tmp_path):
    _write_xlsx(
        tmp_path / "s1_table_shared.xlsx",
        "S1 Table - Shared Peptides",
        [
            [
                "Predicted Affinity Score",
                "Protein ",
                "Peptide Core Sequence",
                "DO-WT times seen",
                "DO-KO times seen",
            ],
            [0.06, "LRP10 ", "(T)ITYSYAGARAPmG(Q)", 14, 19],
            [0.24, "ApoB-100 ", "(F)LSQEYSGSVANEAN(V)\n", 6, 4],
        ],
    )
    _write_xlsx(
        tmp_path / "s2_table_do_wt_unique.xlsx",
        "S2 Table - DO-WT Unique ",
        [
            ["Predicted Affinity Score", "Protein ", "Peptide Core Sequence", "DO-WT times seen"],
            [0.55, "Rab-5C ", "(L)APmYYRGAQAAIVVY(D)", 21],
            [75.37, "ChAT ", "(G)LGETLqEK(L)", 1],
        ],
    )
    _write_xlsx(
        tmp_path / "s3_table_do_ko_unique.xlsx",
        "S3 Table - DO-KO Unique ",
        [
            ["Predicted Affinity Score", "Protein", "Peptide Core Sequence ", "DO-KO times seen "],
            [1.52, "Fcrla", "(P)GPGSREAASPVAITVQEL(F) ", 4],
        ],
    )

    df = parse_welsh_2020_h2o_ko_tables(tmp_path)
    # 5 peptides x 2 arms = 10 rows
    assert len(df) == 10
    assert set(df["condition_id"]) == {"b6_bcell_do_wt", "b6_bcell_do_ko"}
    assert set(df["mhc_allele_set"]) == {"H2-AA*b/AB*b"}
    assert set(df["measurement_unit"]) == {"psm_count"}
    assert set(df["contrast_group_id"]) == {"welsh_2020_b6_bcell_h2o"}
    assert (df["source_url"].astype(str) != "").all()
    assert (df["source_sha256"].astype(str).str.len() == 64).all()

    # Check flank stripping + modification preservation
    lrp_wt = df[(df["peptide"] == "ITYSYAGARAPMG") & (df["condition_id"] == "b6_bcell_do_wt")]
    assert len(lrp_wt) == 1
    assert float(lrp_wt.iloc[0]["quantitative_value"]) == 14.0
    assert lrp_wt.iloc[0]["peptide_modifications_raw"] == "oxidation(M)@12"
    assert "(T)ITYSYAGARAPmG(Q)" in lrp_wt.iloc[0]["source_locator"]

    # Check deamidation preservation & explicit missing on DO-KO arm for S2 WT-unique peptide
    chat_wt = df[(df["peptide"] == "LGETLQEK") & (df["condition_id"] == "b6_bcell_do_wt")]
    chat_ko = df[(df["peptide"] == "LGETLQEK") & (df["condition_id"] == "b6_bcell_do_ko")]
    assert chat_wt.iloc[0]["peptide_modifications_raw"] == "deamidation(Q)@6"
    assert chat_wt.iloc[0]["value_status"] == "observed"
    assert chat_ko.iloc[0]["value_status"] == "missing"
    assert chat_ko.iloc[0]["eligibility_status"] == "unobserved_in_run"

    # Check explicit missing on DO-WT arm for S3 KO-unique peptide
    fcrla_wt = df[
        (df["peptide"] == "GPGSREAASPVAITVQEL") & (df["condition_id"] == "b6_bcell_do_wt")
    ]
    fcrla_ko = df[
        (df["peptide"] == "GPGSREAASPVAITVQEL") & (df["condition_id"] == "b6_bcell_do_ko")
    ]
    assert fcrla_wt.iloc[0]["value_status"] == "missing"
    assert fcrla_ko.iloc[0]["value_status"] == "observed"
    assert float(fcrla_ko.iloc[0]["quantitative_value"]) == 4.0

    # Stage 5 machinery metadata
    ko_rows = df[df["condition_id"] == "b6_bcell_do_ko"]
    assert (ko_rows["perturbation_mode"] == "knockout").all()
    assert (ko_rows["absent_machinery"] == "H2-O").all()
