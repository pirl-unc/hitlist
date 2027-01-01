"""Tests for PR 3 cell-line genotype additions, PMID 28467828 curation, and outlier metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import bundle_tables, curation, export, mhc_genotypes


@pytest.mark.parametrize(
    "cell_name,mhc_class,expected_name,expected_subset",
    [
        ("SaOS-2", "I", "SaOS-2", {"HLA-A*02:01", "HLA-A*24:02", "HLA-B*44:02"}),
        (
            "HCT 116 cell (epithelial cell)",
            "I",
            "HCT 116",
            {"HLA-A*01:01", "HLA-A*02:01", "HLA-B*18:01", "HLA-B*45:01"},
        ),
        (
            "HCT 15 cell (epithelial cell)",
            "I",
            "HCT-15",
            {"HLA-A*02:01", "HLA-A*24:02", "HLA-C*07:06"},
        ),
        (
            "MDA-MB-468 cell (epithelial cell)",
            "I",
            "MDA-MB-468",
            {"HLA-A*23:01", "HLA-A*30:02", "HLA-B*53:01"},
        ),
        ("SK-MEL-37", "I", "SK-MEL-37", {"HLA-A*02:01", "HLA-B*15:01", "HLA-B*56:01"}),
        (
            "SW620 cell (epithelial cell)",
            "I",
            "SW620",
            {"HLA-A*02:01", "HLA-A*24:02", "HLA-B*07:02", "HLA-B*15:18"},
        ),
        (
            "MOU cell (B cell)",
            "II",
            "MOU",
            {"HLA-DRB1*07:01", "HLA-DQA1*02:01/DQB1*02:02", "HLA-DPA1*01:03/DPB1*02:01"},
        ),
    ],
)
def test_new_reference_cell_line_genotypes(cell_name, mhc_class, expected_name, expected_subset):
    match = mhc_genotypes.lookup_cell_line_genotype(cell_name, mhc_class=mhc_class)
    assert match is not None
    assert match.name == expected_name
    assert expected_subset <= set(match.reported_alleles)
    if expected_name == "HCT-15":
        assert match.unresolved_alleles == ("HLA-C*07:06",)
        assert set(match.alleles) == {
            "HLA-A*02:01",
            "HLA-A*24:02",
            "HLA-B*08:01",
            "HLA-B*35:01",
            "HLA-C*04:01",
        }
    else:
        assert expected_subset <= set(match.alleles)


def test_mou_dq_restriction_narrows_to_single_heterodimer():
    obs = pd.DataFrame(
        {
            "pmid": [34078123],
            "peptide": ["LQPFPQPQLPYPQPQ"],
            "mhc_class": ["II"],
            "mhc_species": ["Homo sapiens"],
            "mhc_restriction": ["HLA-DQ"],
            "mhc_allele_set": [""],
            "mhc_allele_provenance": ["unmatched"],
            "mhc_allele_set_size": [0],
            "cell_line_name": ["MOU cell (B cell)"],
        }
    )
    recovered = mhc_genotypes.recover_bundle_allele_sets(obs)
    assert recovered.loc[0, "mhc_allele_set"] == "HLA-DQA1*02:01/DQB1*02:02"
    assert recovered.loc[0, "mhc_allele_provenance"] == "reference_cell_line_genotype"


def test_pmid_28467828_both_arms_discriminated_and_recovered():
    overrides = curation.load_pmid_overrides()
    entry = overrides[28467828]
    assert len(entry["ms_samples"]) == 2
    obs = pd.DataFrame(
        {
            "pmid": [28467828, 28467828],
            "peptide": ["LQPFPQPQLPYPQPQ", "AAAFKPVPLAAAFKP"],
            "mhc_class": ["II", "II"],
            "mhc_species": ["Homo sapiens", "Homo sapiens"],
            "mhc_restriction": ["HLA-DR1", "HLA-DR"],
            "mhc_allele_set": ["", ""],
            "mhc_allele_provenance": ["unmatched", "unmatched"],
            "mhc_allele_set_size": [0, 0],
            "cell_name": ["B cell", "B cell"],
            "assay_comments": [
                "The epitope was eluted from HLA-DR from a B cell line expressing HLA-DR1.",
                "The epitope was eluted from HLA-DR from a B cell line expressing HLA-DR15 and HLA-DR51.",
            ],
        }
    )
    pats, codes = export.attribute_observation_condition_patterns(obs)
    rec = mhc_genotypes.recover_bundle_allele_sets(obs, patterns_df=pats, pattern_codes=codes)
    assert pats.loc[codes[0], "condition_id"] == "ooi_2017_ihw09004_dr1"
    assert pats.loc[codes[1], "condition_id"] == "ooi_2017_ihw09013_dr15_dr51"
    assert rec.loc[0, "mhc_allele_set"] == "HLA-DRB1*01:01"
    assert rec.loc[1, "mhc_allele_set"] == "HLA-DRB1*15:01;HLA-DRB5*01:01"
    assert rec["mhc_allele_provenance"].tolist() == [
        "curated_sample_typing",
        "curated_sample_typing",
    ]


def test_samples_table_counts_class_label_implausible_outliers():
    obs = pd.DataFrame(
        {
            "pmid": [1001, 1001, 1001, 1002],
            "source": ["iedb"] * 4,
            "mhc_class": ["I", "I", "I", "II"],
            "mhc_species": ["Homo sapiens"] * 4,
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01", "HLA-A*02:01", "HLA-DRB1*01:01"],
            "peptide": [
                "GILGFVFTL",  # 9-mer Class I -> ok
                "AAAAAAAAAAAAAAAAAAAAAA",  # 22-mer Class I -> implausible (>=18)
                "AAAAA",  # 5-mer Class I -> implausible (<=7)
                "AAAAAAAAAAAAAAAAAAAAAAAAA",  # 25-mer Class II -> ok (<45)
            ],
        }
    )
    samples = bundle_tables.build_samples_table(obs, include_curated_conditions=False).set_index(
        "pmid"
    )
    assert int(samples.loc[1001, "n_class_label_implausible_rows"]) == 2
    assert samples.loc[1001, "class_label_implausible_fraction"] == pytest.approx(2.0 / 3.0)
    assert int(samples.loc[1002, "n_class_label_implausible_rows"]) == 0
    assert samples.loc[1002, "class_label_implausible_fraction"] == pytest.approx(0.0)
