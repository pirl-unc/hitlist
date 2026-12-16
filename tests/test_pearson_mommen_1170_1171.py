"""Tests for Pearson 2016 / Bassani-Sternberg 2017 S2 (#1170) and Mommen 2014 EThcD (#1171)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.curation import load_pmid_overrides, restriction_evidence_for_row
from hitlist.lineage import attach_lineage, load_lineage
from hitlist.quantitative_ms import (
    MOMMEN_2014_GR_HLA_2DIGIT,
    PEARSON_2016_DONOR_HLA_I,
    parse_bassani_sternberg_2017_s1_zip,
    parse_mommen_2014_gr_ethcd_workbook,
    parse_pearson_2016_bs2017_s2_zip,
    validate_quantitative_ms_frame,
)
from hitlist.supplement import load_supplementary_manifest, scan_supplementary


def test_s1_vs_s2_separation_shared_peptide_and_explicit_missing_hlac(tmp_path: Path) -> None:
    """Verify S1 (PXD005231, log2) vs S2 (PXD004023, raw), multi-donor peptide, and missing HLA-C."""
    # Synthetic S2 archive (Pearson 2016 reanalysis, linear raw intensities, 0 = absent)
    s2_tsv = "\n".join(
        [
            "Sequence\tLength\tMass\tProteins\tLeading razor protein\tGene names\tProtein names\tCharges\tPEP\tScore\tIntensity pat_AC2\tIntensity pat_CELG\tIntensity pat_NT",
            "SHAREDPEP\t9\t900.1\tP12345\tP12345\tGENE1\tProt1\t2\t0.001\t120.5\t1250000\t2500000\t0",
            "NTPEPTIDE\t9\t910.2\tP67890\tP67890\tGENE2\tProt2\t2\t0.002\t95.0\t0\t0\t980000",
            "ZEROROWAA\t9\t800.0\tP00001\tP00001\tGENE0\tProt0\t2\t0.01\t50.0\t0\t0\t0",
        ]
    )
    s2_zip = tmp_path / "pcbi.1005725.s003.zip"
    with zipfile.ZipFile(s2_zip, "w") as zf:
        zf.writestr("Dataset2/Dataset2.txt", s2_tsv)

    # Synthetic S1 archive (Bassani-Sternberg 2017 10 new samples, log2 intensities, NaN = absent)
    s1_tsv = "\n".join(
        [
            "Intensity CD165\tIntensity TIL1\tLength\tMass\tPEP\tScore\tSequence\tProteins\tGene names\tProtein names",
            "25.5\tNaN\t9\t900.1\t0.001\t140.0\tSHAREDPEP\tP12345\tGENE1\tProt1",
            "NaN\t26.1\t9\t920.3\t0.003\t110.0\tTILONLYAA\tQ11111\tGENE3\tProt3",
        ]
    )
    s1_zip = tmp_path / "pcbi.1005725.s002.zip"
    with zipfile.ZipFile(s1_zip, "w") as zf:
        zf.writestr("Dataset1/Dataset1.txt", s1_tsv)

    df_s2 = parse_pearson_2016_bs2017_s2_zip(tmp_path)
    df_s1 = parse_bassani_sternberg_2017_s1_zip(tmp_path)
    validate_quantitative_ms_frame(df_s2)
    validate_quantitative_ms_frame(df_s1)

    # S2 keeps original PMID 27841757 & PXD004023 with raw scale and reanalysis locator
    assert len(df_s2) == 3  # SHAREDPEP x2 donors + NTPEPTIDE x1; ZEROROWAA excluded
    assert set(df_s2["pmid"].tolist()) == {27841757}
    assert set(df_s2["source_accession"].tolist()) == {"PXD004023"}
    assert set(df_s2["quantity_scale"].tolist()) == {"raw"}
    assert all("reanalysis_pmid=28832583" in loc for loc in df_s2["source_locator"])

    # One peptide detected in two donors emits two distinct donor-attributed rows
    shared = df_s2[df_s2["peptide"] == "SHAREDPEP"].set_index("biological_replicate")
    assert set(shared.index) == {"pat_AC2", "pat_CELG"}
    # pat_AC2 lacks HLA-C (explicitly omitted); pat_CELG has verified HLA-A/B/C
    assert "HLA-C*" not in shared.loc["pat_AC2", "mhc_allele_set"]
    assert shared.loc["pat_AC2", "mhc_allele_set"] == PEARSON_2016_DONOR_HLA_I["pat_AC2"]
    assert "HLA-C*03:03" in shared.loc["pat_CELG", "mhc_allele_set"]
    # pat_NT carries verified HLA-B*08:01 (Pearson 2016 Table S1 + BS2017 S1 PDF p.10)
    nt_row = df_s2[df_s2["biological_replicate"] == "pat_NT"].iloc[0]
    assert nt_row["mhc_allele_set"] == "HLA-A*01:01;HLA-A*32:01;HLA-B*08:01"

    # S1 stays strictly separate under PMID 28832583 & PXD005231 with log2 scale
    assert len(df_s1) == 2
    assert set(df_s1["pmid"].tolist()) == {28832583}
    assert set(df_s1["source_accession"].tolist()) == {"PXD005231"}
    assert set(df_s1["quantity_scale"].tolist()) == {"log2"}
    assert set(df_s1["sample_label"].tolist()) == {
        "CD165 (EBV-LCL)",
        "TIL1 (melanoma TIL, expanded)",
    }


def test_pxd004023_shared_acquisition_groups_across_publications() -> None:
    """Shared PXD004023 primary IEDB pool, S2 donor rows, and PASS01473 share one lineage origin."""
    registry = load_lineage()
    rows = pd.DataFrame(
        {
            "pmid": [27841757, 27841757, 27841757, 32357974],
            "condition_id": [
                "ebv_lcls_multiple_donors",
                "pat_ac2_pearson_2016_b_lcl",
                "pat_celg_pearson_2016_b_lcl",
                "ebv_lcls_healthy_donors",
            ],
            "sample_attribution": "curated_sample_label",
        }
    )
    resolved = attach_lineage(rows, registry)
    # Pooled IEDB row, S2 donor rows, and Mei 2020 PASS01473 share origin:PXD004023:ebv_lcls_multiple_donors
    for idx in (0, 1, 2):
        assert json.loads(resolved.loc[idx, "experimental_origin_ids"]) == [
            "origin:PXD004023:ebv_lcls_multiple_donors"
        ]
    assert "origin:PXD004023:ebv_lcls_multiple_donors" in json.loads(
        resolved.loc[3, "experimental_origin_ids"]
    )
    # Donor IDs stay distinct per S2 donor and unknown on pooled IEDB row
    assert json.loads(resolved.loc[0, "donor_ids"]) == []
    assert json.loads(resolved.loc[1, "donor_ids"]) == ["donor:PXD004023:pat_ac2"]
    assert json.loads(resolved.loc[2, "donor_ids"]) == ["donor:PXD004023:pat_celg"]


def test_mommen_2014_methods_repeats_and_low_resolution_hla(tmp_path: Path) -> None:
    """Verify overlapping fragmentation methods, missing Precursor Area, and verbatim 2-digit HLA."""
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "EThcD"
    ws1.append(
        [
            "Activation Type",
            "Sequence",
            "Length",
            "Protein Group Accessions",
            "Modifications",
            "Precursor Area",
            "q-Value",
            "PEP",
            "Charge",
            "RT [min]",
            "Spectrum File",
        ]
    )
    ws1.append(
        ["EThcD", "APFLRIAF", 8, "Q05655", "", 11094259.75, 0.004, 0.0156, 2, 42.3, "ethcd_1.raw"]
    )
    # Repeat detection of same peptide with missing Precursor Area -> honest value_status=missing
    ws1.append(["EThcD", "APFLRIAF", 8, "Q05655", "", None, 0.006, 0.021, 2, 42.5, "ethcd_2.raw"])

    ws2 = wb.create_sheet("SCX EThcD")
    ws2.append(
        [
            "Processing Node No",
            "Sequence",
            "Length",
            "Protein Group Accessions",
            "Modifications",
            "Precursor Area",
            "q-Value",
            "PEP",
            "Charge",
            "RT [min]",
            "Spectrum File",
        ]
    )
    # Overlapping sequence with oxidation modification (lowercase m normalized to uppercase M + mod)
    ws2.append(
        [
            "SCX EThcD",
            "mRKKLILF",
            8,
            "O75376",
            "M1(Oxidation)",
            5670480.2,
            0.001,
            0.0008,
            3,
            31.2,
            "scx_1.raw",
        ]
    )
    ws2.append(
        ["SCX EThcD", "APFLRIAF", 8, "Q05655", "", 18000000.0, 0.002, 0.009, 2, 42.1, "scx_2.raw"]
    )

    wb_path = tmp_path / "sd01.xlsx"
    wb.save(wb_path)

    df = parse_mommen_2014_gr_ethcd_workbook(tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 4
    # All fragmentation methods share the single GR specimen (biological_replicate=GR)
    assert set(df["sample_label"].tolist()) == {"GR (EBV-LCL)"}
    assert set(df["biological_replicate"].tolist()) == {"GR"}
    assert set(df["technical_replicate"].tolist()) == {"EThcD", "SCX EThcD"}
    assert set(df["mhc_allele_set"].tolist()) == {MOMMEN_2014_GR_HLA_2DIGIT}
    # Never guesses 4-digit alleles
    assert ":01" not in MOMMEN_2014_GR_HLA_2DIGIT
    assert df["value_status"].value_counts().to_dict() == {"observed": 3, "missing": 1}
    mod_row = df[df["peptide"] == "MRKKLILF"].iloc[0]
    assert mod_row["peptide_modifications_raw"] == "M1(Oxidation)"
    assert int(mod_row["precursor_charge"]) == 3

    # Verify predicted-restriction separation: IEDB single-allele highlight -> predicted;
    # multiallelic 2-digit GR genotype -> unknown (measured multiallelic, not predicted)
    assert restriction_evidence_for_row("HLA-B27", pmid=24616531) == "predicted"
    assert restriction_evidence_for_row("HLA-A1", pmid=24616531) == "predicted"
    assert restriction_evidence_for_row(MOMMEN_2014_GR_HLA_2DIGIT, pmid=24616531) == "unknown"
    assert restriction_evidence_for_row("HLA-B*44:03", pmid=27841757) == "predicted"
    assert (
        restriction_evidence_for_row(PEARSON_2016_DONOR_HLA_I["pat_AC2"], pmid=27841757)
        == "unknown"
    )

    # Fast synthetic scan_supplementary round-trip for low-resolution Mommen export
    entry = next(
        e for e in load_supplementary_manifest() if e["file"] == "mommen_2014_gr_ethcd.csv.gz"
    )
    synth = pd.DataFrame(
        [
            {
                "peptide": "APFLRIAF",
                "mhc_class": "I",
                "mhc_restriction": "HLA class I",
                "host_mhc_types": MOMMEN_2014_GR_HLA_2DIGIT,
                "attributed_sample_label": "GR (EBV-LCL)",
                "peptide_modifications": "",
                "source_molecule": "Q05655",
                "fragmentation_methods": "EThcD;SCX EThcD",
                "in_ethcd_sheet": "true",
                "n_psm_detections": 3,
                "best_qvalue": 0.002,
                "best_pep": 0.009,
                "max_precursor_area": 18000000.0,
                "source_sheets": "EThcD;SCX EThcD",
                "source_row": "EThcD:2",
            }
        ]
    )
    synth_path = tmp_path / "mommen_synth.csv.gz"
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
    assert len(scanned) == 1
    # Sample-level 2-digit genotype stays verbatim in host_mhc_types; never guessed to 4-digit
    assert scanned.loc[0, "host_mhc_types"] == MOMMEN_2014_GR_HLA_2DIGIT
    assert scanned.loc[0, "mhc_restriction"] == "HLA class I"
    assert scanned.loc[0, "mhc_allele_set"] == ""
    assert scanned.loc[0, "restriction_evidence"] == "unknown"


def test_pmid_overrides_pearson_donors_and_mommen_gr() -> None:
    overrides = load_pmid_overrides()
    p27 = overrides[27841757]
    assert p27["restriction_evidence"] == "predicted"
    cids = {s["condition_id"] for s in p27["ms_samples"]}
    assert "ebv_lcls_multiple_donors" in cids
    assert len(cids) == 19  # 1 pooled IEDB + 18 Pearson donors
    assert len(p27["hla_alleles"]) == 18

    p24 = overrides[24616531]
    assert p24["restriction_evidence"] == "predicted"
    assert p24["hla_alleles"]["GR"] == [
        "HLA-A*01",
        "HLA-A*03",
        "HLA-B*07",
        "HLA-B*27",
        "HLA-C*02",
        "HLA-C*07",
    ]


@pytest.mark.integration
def test_packaged_pearson_s2_and_mommen_supplements_reconcile_legacy_counts() -> None:
    supp_dir = Path(__file__).resolve().parent.parent / "hitlist" / "data" / "supplementary"
    entries = {e["file"]: e for e in load_supplementary_manifest()}

    # Pearson 2016 S2: exact 47,050 rows, 22,302 distinct peptides across 18 donors
    p_raw = pd.read_csv(supp_dir / "pearson_2016_bs2017_s2.csv.gz", dtype=str).fillna("")
    assert len(p_raw) == 47_050
    assert p_raw["peptide"].nunique() == 22_302
    assert p_raw["attributed_sample_label"].nunique() == 18
    assert set(p_raw["mhc_restriction"]) == {"HLA class I"}
    p_scanned = scan_supplementary(
        classify_source=False,
        entries=[entries["pearson_2016_bs2017_s2.csv.gz"]],
        directory=supp_dir,
        allow_download=False,
    )
    assert len(p_scanned) == 47_050
    assert set(p_scanned["restriction_evidence"]) == {"unknown"}

    # Mommen 2014 GR: 13,074 peptidoforms, 12,202 distinct peptides, 3,306 exact EThcD sequences
    m_raw = pd.read_csv(supp_dir / "mommen_2014_gr_ethcd.csv.gz", dtype=str).fillna("")
    assert len(m_raw) == 13_074
    assert m_raw["peptide"].nunique() == 12_202
    assert m_raw.loc[m_raw["in_ethcd_sheet"] == "true", "peptide"].nunique() == 3_306
    assert set(m_raw["host_mhc_types"]) == {MOMMEN_2014_GR_HLA_2DIGIT}
    m_scanned = scan_supplementary(
        classify_source=False,
        entries=[entries["mommen_2014_gr_ethcd.csv.gz"]],
        directory=supp_dir,
        allow_download=False,
    )
    assert len(m_scanned) == 13_074
    assert set(m_scanned["restriction_evidence"]) == {"unknown"}
