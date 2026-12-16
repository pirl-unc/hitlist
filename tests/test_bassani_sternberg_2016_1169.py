"""Tests for Bassani-Sternberg 2016 melanoma recovery (#1169) and Tier 4 baseline sample linkage (#1155)."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.quantitative_ms import (
    BASSANI_STERNBERG_2016_PATIENT_HLA_I,
    parse_bassani_sternberg_2016_melanoma_workbook,
    resolve_quantitative_ms_sample_links,
    validate_quantitative_ms_frame,
)
from hitlist.supplement import load_supplementary_manifest, scan_supplementary


def test_parse_bassani_sternberg_2016_workbook_classes_mods_and_typing(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Supplementary data 2"
    ws.append(["Supplementary data 2: synthetic melanoma HLA-I/II fixture"])
    ws.append(
        [
            "Intensity Mel-8_HLA-I (arbitrary units)",
            "Intensity Mel-15_HLA-I (arbitrary units)",
            "Intensity Mel-15_HLA-II (arbitrary units)",
            "Intensity Mel-5_HLA-I (arbitrary units)",
            "Intensity Mel-20_HLA-I (arbitrary units)",
            "Modifications",
            "Posterior error probability, PEP",
            "Sequence",
            "Proteins",
            "Gene Names",
        ]
    )
    # Repeat peptide across Mel-8 (4-digit), Mel-15 (4-digit), Mel-5 (2-digit), Mel-20 (untyped)
    ws.append([25.4, 27.1, None, 22.0, 20.5, "Unmodified", 0.001, "YLDWLGVPL", "P12345", "PMEL"])
    # Modified peptide on Mel-15 HLA-I AND HLA-II
    ws.append([None, 24.0, 26.2, None, None, "Phospho (STY)", 0.004, "RSPSPLLL", "Q99999", "TYR"])
    # Zero/missing only -> must not be emitted
    ws.append([None, 0.0, None, None, None, "Unmodified", 0.01, "AAAAAAAAA", "P00001", "GENE1"])

    wb_path = tmp_path / "ncomms13404-s3.xlsx"
    wb.save(wb_path)

    df = parse_bassani_sternberg_2016_melanoma_workbook(tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 6  # 4 from row 1 + 2 from row 2; 0/None row omitted

    hla1 = df[df["mhc_class"] == "I"]
    hla2 = df[df["mhc_class"] == "II"]
    assert len(hla1) == 5
    assert len(hla2) == 1
    assert set(hla1["measured_pool"]) == {"hla_class_i_elution"}
    assert set(hla2["measured_pool"]) == {"hla_class_ii_elution"}
    assert set(hla1["ip_antibody"]) == {"W6/32"}
    assert set(hla2["ip_antibody"]) == {"HB-145"}

    # Verify per-patient typing resolution: 4-digit Mel-8/15, 2-digit Mel-5, untyped Mel-20 & HLA-II
    by_lbl = df.set_index(["sample_label", "peptide"])
    assert (
        by_lbl.loc[("Mel-8 HLA-I", "YLDWLGVPL"), "mhc_allele_set"]
        == BASSANI_STERNBERG_2016_PATIENT_HLA_I["Mel-8"]
    )
    assert (
        by_lbl.loc[("Mel-5 HLA-I", "YLDWLGVPL"), "mhc_allele_set"]
        == "HLA-A*01;HLA-A*25;HLA-B*08;HLA-B*18"
    )
    assert by_lbl.loc[("Mel-20 HLA-I", "YLDWLGVPL"), "mhc_allele_set"] == ""
    assert by_lbl.loc[("Mel-15 HLA-II", "RSPSPLLL"), "mhc_allele_set"] == ""
    assert by_lbl.loc[("Mel-15 HLA-I", "RSPSPLLL"), "peptide_modifications_raw"] == "Phospho (STY)"
    assert by_lbl.loc[("Mel-8 HLA-I", "YLDWLGVPL"), "peptide_modifications_raw"] == ""


def test_bassani_sternberg_2016_manifest_and_synthetic_supplement(tmp_path: Path) -> None:
    entries = [
        e
        for e in load_supplementary_manifest()
        if e["file"] == "bassani_sternberg_2016_melanoma.csv.gz"
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["pmid"] == 27869121
    assert entry["sha256"]
    assert entry["size_bytes"] > 1_000_000

    # Fast synthetic unit test of scan_supplementary preserving PTMs & multiallelic class restriction
    synth = pd.DataFrame(
        [
            {
                "peptide": "YLDWLGVPL",
                "mhc_class": "I",
                "mhc_restriction": "HLA class I",
                "host_mhc_types": "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
                "attributed_sample_label": "Mel-8 HLA-I",
                "host_sex": "male",
                "peptide_modifications": "",
                "source_molecule": "PMEL",
                "ms_pep": 0.001,
                "intensity_log2": 25.4,
                "in_class_ii_pulldown": False,
                "source_row": 12,
                "source_column": "Intensity Mel-8_HLA-I (arbitrary units)",
            },
            {
                "peptide": "YLDWLGVPL",
                "mhc_class": "I",
                "mhc_restriction": "HLA class I",
                "host_mhc_types": "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
                "attributed_sample_label": "Mel-8 HLA-I",
                "host_sex": "male",
                "peptide_modifications": "Oxidation (M)",
                "source_molecule": "PMEL",
                "ms_pep": 0.004,
                "intensity_log2": 21.1,
                "in_class_ii_pulldown": False,
                "source_row": 13,
                "source_column": "Intensity Mel-8_HLA-I (arbitrary units)",
            },
            {
                "peptide": "DRVLKTYQELVKL",
                "mhc_class": "II",
                "mhc_restriction": "HLA class II",
                "host_mhc_types": "",
                "attributed_sample_label": "Mel-15 HLA-II",
                "host_sex": "male",
                "peptide_modifications": "",
                "source_molecule": "TYR",
                "ms_pep": 0.002,
                "intensity_log2": 24.0,
                "in_class_ii_pulldown": True,
                "source_row": 14,
                "source_column": "Intensity Mel-15_HLA-II (arbitrary units)",
            },
        ]
    )
    synth_path = tmp_path / "bs2016_synth.csv.gz"
    synth.to_csv(synth_path, index=False, compression="gzip")
    synth_entry = {**entry, "file": synth_path.name}
    synth_entry.pop("sha256", None)
    synth_entry.pop("size_bytes", None)
    scanned = scan_supplementary(
        classify_source=False,
        entries=[synth_entry],
        directory=tmp_path,
        allow_download=False,
    )
    assert len(scanned) == 3
    assert int(scanned["has_ptm"].sum()) == 1
    assert set(scanned["mhc_restriction"]) == {
        "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
        "HLA class II",
    }


@pytest.mark.integration
def test_bassani_sternberg_2016_packaged_supplement_reconciles_legacy_subset() -> None:
    entries = [
        e
        for e in load_supplementary_manifest()
        if e["file"] == "bassani_sternberg_2016_melanoma.csv.gz"
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["pmid"] == 27869121

    supp_path = (
        Path(__file__).resolve().parent.parent
        / "hitlist"
        / "data"
        / "supplementary"
        / "bassani_sternberg_2016_melanoma.csv.gz"
    )
    raw = pd.read_csv(supp_path, dtype=str).fillna("")
    assert len(raw) == 173_626
    assert int((raw["mhc_class"] == "I").sum()) == 148_990
    assert int((raw["mhc_class"] == "II").sum()) == 24_636
    # Multiallelic samples must not assign peptides to a single allele
    assert set(raw.loc[raw["mhc_class"] == "I", "mhc_restriction"]) == {"HLA class I"}
    assert set(raw.loc[raw["mhc_class"] == "II", "mhc_restriction"]) == {"HLA class II"}

    # Exact reproduction of MHCflurry legacy 4-patient class-II overlap filter (44,150 / 35,969)
    legacy_labels = {"Mel-8 HLA-I", "Mel-12 HLA-I", "Mel-15 HLA-I", "Mel-16 HLA-I"}
    leg = raw[
        raw["attributed_sample_label"].isin(legacy_labels)
        & (raw["in_class_ii_pulldown"] == "false")
    ]
    assert len(leg.drop_duplicates(["attributed_sample_label", "peptide"])) == 44_150
    assert leg["peptide"].nunique() == 35_969

    # Verify scan_supplementary preserves distinct modified vs unmodified peptidoforms on a slice
    scanned = scan_supplementary(
        classify_source=False,
        entries=[entry],
        directory=supp_path.parent,
        allow_download=False,
    )
    assert len(scanned) == 173_626
    assert int(scanned["has_ptm"].sum()) > 10_000


def test_tier4_baseline_genotype_linkage_protects_perturbed_arms() -> None:
    samples = pd.DataFrame(
        [
            {
                "sample_id": "s_baseline_dq25",
                "pmid": 25502872,
                "mhc_class": "II",
                "condition_id": "ebv_lcls",
                "attributed_sample_label": "",
                "sample_label": "EBV-LCLs",
                "mhc_allele_set": "HLA-DQA1*05:01/DQB1*02:01",
                "condition_knockout_genes": "none",
                "condition_drugs": "",
                "perturbation": "",
                "apm_perturbed": False,
                "study_apm_perturbed": False,
            },
            {
                "sample_id": "s_ko_h2o",
                "pmid": 32069316,
                "mhc_class": "II",
                "condition_id": "h2o_ko",
                "attributed_sample_label": "",
                "sample_label": "H2-O KO",
                "mhc_allele_set": "H2-AA*b/AB*b",
                "condition_knockout_genes": "H2-O",
                "condition_drugs": "",
                "perturbation": "H2-O KO",
                "apm_perturbed": True,
                "study_apm_perturbed": True,
            },
            {
                "sample_id": "s_pooled_erap2",
                "pmid": 29769354,
                "mhc_class": "I",
                "condition_id": "",
                "attributed_sample_label": "",
                "sample_label": "",
                "mhc_allele_set": "HLA-A*29:02",
                "condition_knockout_genes": "",
                "condition_drugs": "",
                "perturbation": "",
                "apm_perturbed": False,
                "study_apm_perturbed": True,  # study-level APM perturbation must block Tier 4
            },
        ]
    )
    qms = pd.DataFrame(
        [
            # 1. Baseline unperturbed DQ2.5 -> links cleanly via Tier 4!
            {
                "pmid": 25502872,
                "mhc_class": "II",
                "measured_pool": "hla_class_ii_elution",
                "condition_id": "dq25_arm",
                "sample_label": "DQ2.5",
                "mhc_allele_set": "HLA-DQA1*05:01/DQB1*02:01",
                "perturbation_target": "",
                "perturbation_mode": "none",
            },
            # 2. Perturbed quantitative arm on baseline sample -> must NOT link via Tier 4
            {
                "pmid": 25502872,
                "mhc_class": "II",
                "measured_pool": "hla_class_ii_elution",
                "condition_id": "dq25_ifng",
                "sample_label": "DQ2.5 +IFNg",
                "mhc_allele_set": "HLA-DQA1*05:01/DQB1*02:01",
                "perturbation_target": "IFNG",
                "perturbation_mode": "cytokine",
            },
            # 3. WT arm vs KO-only sample -> must NOT link via Tier 4
            {
                "pmid": 32069316,
                "mhc_class": "II",
                "measured_pool": "hla_class_ii_elution",
                "condition_id": "h2o_wt",
                "sample_label": "H2-O WT",
                "mhc_allele_set": "H2-AA*b/AB*b",
                "perturbation_target": "",
                "perturbation_mode": "none",
            },
            # 4. Control arm vs pooled study_apm_perturbed=True sample -> must NOT link via Tier 4
            {
                "pmid": 29769354,
                "mhc_class": "I",
                "measured_pool": "hla_class_i_elution",
                "condition_id": "pf97387_gfp_ctrl",
                "sample_label": "GFP ctrl",
                "mhc_allele_set": "HLA-A*29:02",
                "perturbation_target": "",
                "perturbation_mode": "none",
            },
        ]
    )
    linked = resolve_quantitative_ms_sample_links(qms, samples).tolist()
    assert linked == ["s_baseline_dq25", "", "", ""]

    # Also verify Arrow stringified boolean columns (as serialized in samples.parquet)
    samples_str = samples.copy()
    samples_str["apm_perturbed"] = pd.Series(["False", "True", ""], dtype="string")
    samples_str["study_apm_perturbed"] = pd.Series(["False", "True", "True"], dtype="string")
    assert resolve_quantitative_ms_sample_links(qms, samples_str).tolist() == [
        "s_baseline_dq25",
        "",
        "",
        "",
    ]
