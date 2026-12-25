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

"""Tests for #1710 direct i20S/c20S proteasome, ERAP1/ERAP2/IRAP, and murine TAP datasets."""

from __future__ import annotations

import math
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.processing_assays import (
    ingest_processing_assay_dataset,
    ingestible_processing_assay_datasets,
    load_processing_assays_registry,
    parse_burgevin_2008_mouse_tap,
    parse_stamatakis_2021_erap1_allotypes,
    parse_winter_2017_proteasome_mhc_cleavage,
    validate_processing_assays_frame,
)
from hitlist.training_corpus import _harmonize_processing_assays_frame


def test_registry_pins_all_four_1710_datasets() -> None:
    reg = load_processing_assays_registry()
    ingestible = set(ingestible_processing_assay_datasets())
    expected = {
        "winter_2017_proteasome_mhc_cleavage": (29182146, "cell_free_proteasome_digest"),
        "stamatakis_2021_erap1_allotypes": (34688668, "cell_free_erap_digest"),
        "stamatakis_2020_erap1_erap2_irap": (32931291, "cell_free_erap_digest"),
        "burgevin_2008_mouse_tap": (18545702, "purified_tap_transport"),
    }
    for ds_id, (pmid, pathway) in expected.items():
        assert ds_id in reg
        assert ds_id in ingestible
        entry = reg[ds_id]
        assert int(entry["pmid"]) == pmid
        assert entry["processing_pathway"] == pathway
        assert entry.get("lod_notes")
        assert entry.get("source_assets")


def test_parse_winter_2017_proteasome_mhc_cleavage_dedup_and_nec_flags(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_fasta = wb.active
    assert ws_fasta is not None
    ws_fasta.title = "MHC Library FASTA"
    ws_fasta.append([">Prot1|Prot1|UNREADABLE"])
    ws_fasta.append(["QEPVNTLGDISGNKR"])
    ws_fasta.append([">Prot4|Prot4|UNREADABLE"])
    ws_fasta.append(["DDSKLEYNVDAANGR"])

    def _fill_report(
        title: str,
        searches: list[str],
        hits: list[tuple[str, int, str, str, float, float, float]],
    ) -> None:
        ws = wb.create_sheet(title)
        for s in searches:
            ws.append(["Search Name:", s])
        hdr_search: list[object] = [None, None]
        hdr_cols: list[object] = [None, "Acc #"]
        for s in searches:
            hdr_search.extend([s] + [None] * 9)
            hdr_cols.extend(
                [
                    "m/z",
                    "Intensity",
                    "Prev AA",
                    "DB Peptide",
                    "Peptide",
                    "Next AA",
                    "Fraction",
                    "RT",
                    "Score",
                    "Expect",
                ]
            )
        ws.append(hdr_search)
        ws.append(hdr_cols)
        for acc, blk_idx, db_pep, mod_pep, rt_val, score_val, expect_val in hits:
            row: list[object] = [None] * (2 + 10 * len(searches))
            row[0] = "[1]"
            row[1] = acc
            base = 2 + 10 * blk_idx
            row[base + 0] = 700.0
            row[base + 1] = 0
            row[base + 2] = "#NAME?"
            row[base + 3] = db_pep
            row[base + 4] = mod_pep
            row[base + 5] = "-"
            row[base + 6] = f"{searches[blk_idx].split('/')[0]}_ITMSms2cid"
            row[base + 7] = rt_val
            row[base + 8] = score_val
            row[base + 9] = expect_val
            ws.append(row)

    searches_1 = [
        "T20161007-02/T20161007-02_PA28_0015",
        "T20161007-04/T20161007-04_i20S-2-1_0015",
        "T20161007-20/T20161007-20_c20S-2-1_0015",
    ]
    _fill_report(
        "Peptide Report 1",
        searches_1,
        [
            # NEC background cleavage of Prot4
            ("Prot4", 0, "SKLEYNVDAANGR", "SKLEYNVDAANGR", 41.0, 44.0, 1e-10),
            # Intact precursor in i20S
            ("Prot4", 1, "DDSKLEYNVDAANGR", "DDSKLEYNVDAANGR", 48.5, 47.0, 1e-12),
            # Pure i20S cleavage (2 PSMs)
            ("Prot1", 1, "QEPVNTL", "QEPVNTL", 33.1, 38.2, 2e-8),
            ("Prot1", 1, "QEPVNTL", "QEPVNTL", 33.5, 40.5, 1e-9),
            # NEC-contaminated fragment also seen in i20S
            ("Prot4", 1, "SKLEYNVDAANGR", "SKLEYNVDAANGR", 41.2, 42.1, 3e-9),
            # Matched c20S cleavage at 15 min
            ("Prot1", 2, "QEPVNTL", "QEPVNTL", 33.0, 35.0, 4e-7),
        ],
    )
    # Peptide Report 2 repeats the exact same PA28_0015 run + adds replicate 3-1
    searches_2 = [
        "T20161007-02/T20161007-02_PA28_0015",
        "T20161009-01/T20161009-01_i20S-3-1_0015",
    ]
    _fill_report(
        "Peptide Report 2",
        searches_2,
        [
            ("Prot4", 0, "SKLEYNVDAANGR", "SKLEYNVDAANGR", 41.0, 44.0, 1e-10),
            ("Prot1", 1, "QEPVNTL", "QEPVNTL", 33.2, 39.0, 5e-9),
        ],
    )

    xlsx = tmp_path / "elife-27364-fig4-data1-v1.xlsx"
    wb.save(xlsx)

    df = parse_winter_2017_proteasome_mhc_cleavage(xlsx)
    validate_processing_assays_frame(df)
    _harmonize_processing_assays_frame(df)

    # Deduplicated NEC run appears once (psm_count == 1, not 2)
    nec = df[df["enzyme_isoform"] == "NEC_PA28"]
    assert len(nec) == 1
    assert nec.iloc[0]["quant_value"] == pytest.approx(1.0)
    assert nec.iloc[0]["eligibility_status"] == "negative_control_no_enzyme"

    # Pure i20S cleavage aggregated across 2 PSMs with exact 1-based coords & flanks
    i20s_pure = df[
        (df["enzyme_isoform"] == "i20S")
        & (df["replicate_id"] == "2-1")
        & (df["peptide"] == "QEPVNTL")
    ].iloc[0]
    assert i20s_pure["quant_value"] == pytest.approx(2.0)
    assert i20s_pure["start_pos"] == 1
    assert i20s_pure["end_pos"] == 7
    assert i20s_pure["n_flank_15"] == ""
    assert i20s_pure["c_flank_15"] == "GDISGNKR"
    assert bool(i20s_pure["is_substrate_n_term"]) is True
    assert bool(i20s_pure["is_substrate_c_term"]) is False
    assert i20s_pure["eligibility_status"] == "admitted"
    assert i20s_pure["control_arm_id"] == "winter2017_c20s_15m"
    assert "D-Arg" in i20s_pure["source_conflict_note"]

    # NEC-present cleavage in i20S is explicitly tagged, never silently admitted
    i20s_nec = df[(df["enzyme_isoform"] == "i20S") & (df["peptide"] == "SKLEYNVDAANGR")].iloc[0]
    assert i20s_nec["eligibility_status"] == "nec_background_present"

    # Intact 15-mer precursor is tagged uncleaved_intact_precursor
    intact = df[df["peptide"] == "DDSKLEYNVDAANGR"].iloc[0]
    assert intact["eligibility_status"] == "uncleaved_intact_precursor"

    # Every non-empty control_arm_id exists in arm_id
    all_arms = set(df["arm_id"])
    assert {c for c in df["control_arm_id"] if c} <= all_arms


def test_parse_stamatakis_2021_erap1_allotypes_low_and_high_enzyme(tmp_path: Path) -> None:
    p0_seq = load_processing_assays_registry()["stamatakis_2021_erap1_allotypes"][
        "substrate_sequence"
    ]
    # Exact 15-mer precursor at [265-279] and its trimmed 9-mer [271-279]
    prec_15 = p0_seq[264:279]
    trim_9 = p0_seq[270:279]
    assert len(prec_15) == 15 and len(trim_9) == 9 and prec_15.endswith(trim_9)

    wb1 = openpyxl.Workbook()
    ws1 = wb1.active
    assert ws1 is not None
    ws1.title = "PeptideGroups"
    ws1.append(
        [
            "Confidence",
            "Sequence",
            "Modifications",
            "Qvality q-value",
            "Positions in Master Proteins",
            "Abundance Ratio: (1) / (Control)",
            "Abundance Ratio: (10) / (Control)",
            "Abundance Ratio Adj. P-Value: (1) / (Control)",
            "Abundance Ratio Adj. P-Value: (10) / (Control)",
            "Abundances (Grouped): 1",
            "Abundances (Grouped): 10",
            "Abundances (Grouped): Control",
            "Found in Sample: [S2] F2: Sample, 1, 1",
            "Found in Sample: [S31] F31: Sample, 10, 1",
            "Found in Sample: [S1] F1: Sample, Control, 1",
            "Top Apex RT [min]",
        ]
    )
    ws1.append(
        [
            "High",
            trim_9,
            "",
            0.001,
            "P0DTC2 [271-279]",
            8.0,
            2.0,
            0.005,
            0.12,
            8e6,
            2e6,
            1e6,
            "High",
            "Peak Found",
            "Not Found",
            22.4,
        ]
    )
    ws1.append(
        [
            "High",
            prec_15,
            "",
            0.0005,
            "P0DTC2 [265-279]",
            0.25,
            None,
            0.002,
            None,
            2.5e6,
            None,
            1e7,
            "High",
            "Not Found",
            "High",
            31.2,
        ]
    )
    wb1.save(tmp_path / "stamatakis2021_mmc1.xlsx")

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    assert ws2 is not None
    ws2.title = "PeptideGroups"
    ws2.append(
        [
            "Confidence",
            "Sequence",
            "Modifications",
            "Positions in Master Proteins",
            "Abundance Ratio: (Hap1) / (Buffer)",
            "Abundance Ratio Adj. P-Value: (Hap1) / (Buffer)",
            "Abundances (Grouped): Buffer",
            "Abundances (Grouped): Hap1",
            "Found in Sample: [S1] F1: Sample, Buffer, 1",
            "Found in Sample: [S4] F4: Sample, Hap1, 4",
            "Top Apex RT [min]",
        ]
    )
    ws2.append(
        [
            "High",
            trim_9,
            "1xDeamidated [Q3]",
            "P0DTC2 [271-279]",
            16.0,
            0.0001,
            1e6,
            1.6e7,
            "Not Found",
            "High",
            22.1,
        ]
    )
    wb2.save(tmp_path / "stamatakis2021_mmc2.xlsx")

    df = parse_stamatakis_2021_erap1_allotypes(tmp_path)
    validate_processing_assays_frame(df)
    _harmonize_processing_assays_frame(df)

    # Low enzyme (100 nM) Hap1 trimmed 9-mer recovers exact 15-mer precursor and log2_fc = 3.0
    low_h1 = df[
        (df["arm_id"] == "stamatakis2021_low_100nm_erap1_hap1") & (df["peptide"] == trim_9)
    ].iloc[0]
    assert low_h1["analyte_concentration_um"] == pytest.approx(0.1)
    assert low_h1["precursor_sequence"] == prec_15
    assert low_h1["n_flank_15"] == p0_seq[255:270]
    assert low_h1["log2_fc_vs_control"] == pytest.approx(3.0)
    assert low_h1["adj_pvalue"] == pytest.approx(0.005)
    assert low_h1["ms_id_evidence"] == "msms"
    assert low_h1["control_arm_id"] == "stamatakis2021_low_100nm_no_enzyme_control"
    assert low_h1["eligibility_status"] == "admitted"

    # Peak Found only -> match_between_runs
    low_h10 = df[
        (df["arm_id"] == "stamatakis2021_low_100nm_erap1_hap10") & (df["peptide"] == trim_9)
    ].iloc[0]
    assert low_h10["ms_id_evidence"] == "match_between_runs"

    # Blank abundance stays missing/NaN, never 0
    low_h10_miss = df[
        (df["arm_id"] == "stamatakis2021_low_100nm_erap1_hap10") & (df["peptide"] == prec_15)
    ].iloc[0]
    assert math.isnan(low_h10_miss["quant_value"])
    assert low_h10_miss["value_status"] == "missing"

    # High enzyme (300 nM) Hap1 maps to 0.3 uM
    hi_h1 = df[df["arm_id"] == "stamatakis2021_high_300nm_erap1_hap1"].iloc[0]
    assert hi_h1["analyte_concentration_um"] == pytest.approx(0.3)
    assert hi_h1["log2_fc_vs_control"] == pytest.approx(4.0)
    assert hi_h1["peptide_modifications_raw"] == "1xDeamidated [Q3]"
    assert {c for c in df["control_arm_id"] if c} <= set(df["arm_id"])


def test_parse_stamatakis_2020_erap1_erap2_irap_machinery_and_lfq(tmp_path: Path) -> None:
    p0_seq = load_processing_assays_registry()["stamatakis_2020_erap1_erap2_irap"][
        "substrate_sequence"
    ]
    trim_14 = p0_seq[261:275]  # P0DTC2 [262-275], ends on 275 = 15 + 4*65
    prec_15 = p0_seq[260:275]
    assert prec_15.endswith(trim_14)

    txt_dir = tmp_path / "txt"
    txt_dir.mkdir()
    pd.DataFrame(
        [
            {
                "Sequence": trim_14,
                "Proteins": "P0DTC2",
                "Start position": "262",
                "End position": "275",
                "PEP": "1e-6",
                "Score": "92.5",
                "Reverse": "",
                "Potential contaminant": "",
                "Experiment Neg_Control_2": "1",
                "Intensity Neg_Control_2": "1000000",
                "LFQ intensity Neg_Control_2": "1000000",
                "Experiment ERAP2_1": "2",
                "Intensity ERAP2_1": "4500000",
                "LFQ intensity ERAP2_1": "4000000",
                "Experiment ERAP1_ERAP2_1": "0",
                "Intensity ERAP1_ERAP2_1": "0",
                "LFQ intensity ERAP1_ERAP2_1": "0",
                "Experiment IRAP_1": "1",
                "Intensity IRAP_1": "2000000",
                "LFQ intensity IRAP_1": "2000000",
            },
            {
                "Sequence": "KQTALVELVK",
                "Proteins": "CON__P02769",
                "Start position": "549",
                "End position": "558",
                "PEP": "1e-5",
                "Score": "80.0",
                "Reverse": "",
                "Potential contaminant": "+",
                "Experiment Neg_Control_2": "1",
                "Intensity Neg_Control_2": "500000",
                "LFQ intensity Neg_Control_2": "500000",
                "Experiment ERAP2_1": "1",
                "Intensity ERAP2_1": "500000",
                "LFQ intensity ERAP2_1": "500000",
                "Experiment ERAP1_ERAP2_1": "0",
                "Intensity ERAP1_ERAP2_1": "0",
                "LFQ intensity ERAP1_ERAP2_1": "0",
                "Experiment IRAP_1": "0",
                "Intensity IRAP_1": "0",
                "LFQ intensity IRAP_1": "0",
            },
        ]
    ).to_csv(txt_dir / "peptides.txt", sep="\t", index=False)

    df = ingest_processing_assay_dataset("stamatakis_2020_erap1_erap2_irap", tmp_path)
    validate_processing_assays_frame(df)
    _harmonize_processing_assays_frame(df)

    erap2_row = df[(df["arm_id"] == "stamatakis2020_erap2") & (df["peptide"] == trim_14)].iloc[0]
    assert erap2_row["active_machinery"] == "ERAP2"
    assert "ERAP1" in erap2_row["absent_machinery"]
    assert erap2_row["precursor_sequence"] == prec_15
    assert erap2_row["log2_fc_vs_control"] == pytest.approx(2.0)
    assert erap2_row["analyte_concentration_um"] == pytest.approx(0.05)
    assert erap2_row["eligibility_status"] == "admitted"
    assert erap2_row["lod_basis"] == "empirical_run_min"

    # MaxQuant 0 LFQ intensity is never coerced to 0.0
    co_row = df[(df["arm_id"] == "stamatakis2020_erap1_erap2") & (df["peptide"] == trim_14)].iloc[0]
    assert co_row["active_machinery"] == "ERAP1;ERAP2"
    assert math.isnan(co_row["quant_value"])
    assert co_row["value_status"] == "missing"

    # IRAP maps cleanly to canonical gene LNPEP
    irap_row = df[(df["arm_id"] == "stamatakis2020_irap") & (df["peptide"] == trim_14)].iloc[0]
    assert irap_row["active_machinery"] == "LNPEP"
    assert irap_row["log2_fc_vs_control"] == pytest.approx(1.0)

    # Contaminant excluded
    cont = df[df["peptide"] == "KQTALVELVK"]
    assert (cont["eligibility_status"] == "contaminant_or_decoy_excluded").all()
    assert {c for c in df["control_arm_id"] if c} <= set(df["arm_id"])


def test_parse_burgevin_2008_mouse_tap_exact_and_censored(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Table S1. Experimentally Measured Murine TAP Binding Affinities."])
    ws.append(["9-mer peptides"])
    ws.append(["Inequality *)", "log IC50", "Peptide"])
    ws.append(["=", -1.0, "AAFEFINSL"])
    ws.append([">", 2.0, "DDDDDDDDD"])
    ws.append(["8, 10 and 11-mer peptides"])
    ws.append(["Inequality *)", "log IC50", "Peptide"])
    ws.append(["=", 0.0, "SIINFEKL"])
    xlsx = tmp_path / "pone.0002402.s001.xlsx"
    wb.save(xlsx)

    df = parse_burgevin_2008_mouse_tap(xlsx)
    validate_processing_assays_frame(df)
    _harmonize_processing_assays_frame(df)

    assert len(df) == 3
    exact_hi = df[df["peptide"] == "AAFEFINSL"].iloc[0]
    assert exact_hi["quant_value"] == pytest.approx(40.0)
    assert exact_hi["qualifier"] == "="
    assert math.isnan(exact_hi["upper_bound_value"])
    assert exact_hi["organism_name"] == "Mus musculus"

    censored = df[df["peptide"] == "DDDDDDDDD"].iloc[0]
    assert censored["quant_value"] == pytest.approx(40000.0)
    assert censored["qualifier"] == ">"
    assert censored["upper_bound_value"] == pytest.approx(40000.0)

    octamer = df[df["peptide"] == "SIINFEKL"].iloc[0]
    assert octamer["quant_value"] == pytest.approx(400.0)
    assert "section=8_10_11mer" in octamer["source_locator"]
