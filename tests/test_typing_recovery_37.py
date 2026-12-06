"""Regression tests for #37 primary-source typing recovery and #1080 HLA-B*43:01 removal."""

import pandas as pd

from hitlist.curation import (
    attribute_peptide_to_per_sample_typings,
    expand_allele_set,
    load_pmid_overrides,
    peptide_typings_for_pmid,
)
from hitlist.mhc_genotypes import (
    annotate_allele_set_quality,
    load_reference_mhc_genotypes,
    recover_bundle_allele_sets,
)
from tests.test_curation_sanity_pass import _export


def test_reference_mhc_genotypes_includes_klatt_and_uwb_lines():
    reg = load_reference_mhc_genotypes()["cell_lines"]
    assert set(reg["AML14"]["class_i_alleles"]) == {
        "HLA-A*02:01",
        "HLA-A*32:01",
        "HLA-B*44:02",
        "HLA-B*51:01",
        "HLA-C*05:01",
        "HLA-C*14:02",
    }
    assert set(reg["BV-173"]["class_i_alleles"]) == {
        "HLA-A*02:01",
        "HLA-A*30:01",
        "HLA-B*15:10",
        "HLA-B*18:01",
        "HLA-C*03:04",
        "HLA-C*12:03",
    }
    assert set(reg["JMN"]["class_i_alleles"]) == {
        "HLA-A*02:01",
        "HLA-B*08:01",
        "HLA-C*07:01",
    }
    assert set(reg["UWB1.289"]["class_i_alleles"]) == {
        "HLA-A*03:01",
        "HLA-A*68:01",
        "HLA-B*07:02",
        "HLA-C*03:32",
        "HLA-C*07:02",
    }


def test_chong_2018_uwb1289_arms_carry_verified_hla_i_genotype():
    entry = load_pmid_overrides()[29242379]
    uwb_arms = [
        s for s in entry["ms_samples"] if s.get("sample_group") == "UWB.1 289 (ovarian carcinoma)"
    ]
    assert len(uwb_arms) == 2
    for arm in uwb_arms:
        assert arm["mhc"] == "HLA-A*03:01 HLA-A*68:01 HLA-B*07:02 HLA-C*03:32 HLA-C*07:02"


def test_klatt_2020_32897882_resolves_bv173_aml14_and_jmn(monkeypatch):
    rows = [
        {
            "pmid": 32897882,
            "cell_name": "AML14 cell (myeloblast)",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*32:01",
            "assay_comments": (
                "The epitope was eluted from AML14 cells using each of the following "
                "concentration(s) of acetonitrile: 40%, 50%."
            ),
        },
        {
            "pmid": 32897882,
            "cell_name": "BV-173 cell (myeloid cell)",
            "mhc_class": "I",
            "mhc_restriction": "HLA class I",
            "assay_comments": (
                "The epitope was eluted from 50 million BV173 cells using each of the "
                "following immunopurification/elution reagents or conditions: 500ug of W6/32 antibody."
            ),
        },
        {
            "pmid": 32897882,
            "cell_name": "epithelial cell",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "assay_comments": (
                "The epitope was eluted from JMN cells using each of the following "
                "concentrations of acetonitrile: 40%, 50%."
            ),
        },
    ]
    res = _export(monkeypatch, rows)
    assert res.condition_id.tolist() == [
        "aml14_leukemia",
        "bv173_b_all_cml_blast_crisis",
        "jmn_mesothelioma",
    ]
    obs = pd.DataFrame(
        [
            {
                "pmid": 32897882,
                "peptide": "AAAAALLLK",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": r["mhc_restriction"],
                "serotypes": "",
                "host_mhc_types": "",
                "mhc_allele_set": "",
                "mhc_allele_provenance": "unmatched",
                "mhc_allele_set_size": 0,
                "cell_line_name": r["cell_name"],
                "cell_name": r["cell_name"],
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": False,
                "restriction_evidence": "predicted"
                if r["mhc_restriction"] != "HLA class I"
                else "",
                "mhc_restriction_evidence_code": "",
            }
            for r in rows
        ]
    )
    recovered = annotate_allele_set_quality(
        recover_bundle_allele_sets(
            obs,
            patterns_df=res[["sample_label", "sample_mhc"]]
            .rename(columns={"sample_mhc": "mhc"})
            .assign(condition_knockout_genes="", condition_mhc_context=""),
            pattern_codes=pd.RangeIndex(len(rows)).to_numpy(),
        )
    )
    assert recovered["mhc_allele_set_completeness"].tolist() == [
        "complete",
        "complete",
        "complete",
    ]
    assert recovered["mhc_allele_set_size"].tolist() == [6, 6, 3]


def test_pfammatter_2020_32502341_resolves_ball_10h080_xenograft(monkeypatch):
    from hitlist.export import attribute_observation_condition_patterns, generate_ms_samples_table

    rows = [
        {
            "pmid": 32502341,
            "cell_name": "lymphoblast",
            "mhc_class": "I",
            "mhc_restriction": "HLA-B*40:01",
            "assay_comments": (
                "The epitope was eluted using the pan-MHC Class I mAb W6/32. "
                "The MHC allele was predicted based on binding affinity. "
                "The epitope was eluted from the following conditions: Native (20,60,100 millions)."
            ),
        },
        # B-LCL row carrying shared allele HLA-B*44:03 MUST NOT bleed onto b_all_10h080_xenograft
        {
            "pmid": 32502341,
            "cell_name": "lymphoblast",
            "mhc_class": "I",
            "mhc_restriction": "HLA-B*44:03",
            "assay_comments": (
                "The epitope was eluted using the pan-MHC Class I mAb W6/32. "
                "The MHC allele was predicted based on binding affinity. "
                "The epitope was eluted from the following conditions: native 90 min, TMT 180 minute."
            ),
        },
    ]
    res = _export(monkeypatch, rows)
    assert res.condition_id.tolist() == ["b_all_10h080_xenograft", "b_lcl_tmt"]
    assert res.sample_attribution.tolist() == ["allele_exact", "elution_conditions"]
    assert res.sample_mhc.tolist() == [
        "HLA-A*02:01 HLA-A*11:01 HLA-B*40:01 HLA-B*44:03 HLA-C*03:04 HLA-C*16:01",
        "HLA class I",
    ]

    patterns_df, pattern_codes = attribute_observation_condition_patterns(
        pd.DataFrame(rows), samples=generate_ms_samples_table()
    )
    assert [patterns_df.iloc[c]["mhc"] for c in pattern_codes] == [
        "HLA-A*02:01 HLA-A*11:01 HLA-B*40:01 HLA-B*44:03 HLA-C*03:04 HLA-C*16:01",
        "HLA class I",
    ]


def test_sudhir_2022_34932366_class_scoped_peptide_attributions():
    typings = peptide_typings_for_pmid(34932366)
    assert len(typings) >= 3_500

    # Unattributed peptide stays unmatched (no bleed to the 6 other B-LCLs)
    assert expand_allele_set("HLA class I", "", 34932366, "I") == ("", "unmatched", 0)
    assert expand_allele_set("HLA class II", "", 34932366, "II") == ("", "unmatched", 0)

    c1_pep = next(
        p for p in typings if attribute_peptide_to_per_sample_typings(34932366, p, mhc_class="I")
    )
    c1_hits = attribute_peptide_to_per_sample_typings(34932366, c1_pep, mhc_class="I")
    assert len(c1_hits) == 1
    lbl1, als1 = c1_hits[0]
    assert lbl1 == "GM02675_GM02676"
    assert len(als1) == 6
    _, prov1, sz1 = expand_allele_set("HLA class I", "", 34932366, "I", als1)
    assert (prov1, sz1) == ("peptide_attribution", 6)

    c2_pep = next(
        p for p in typings if attribute_peptide_to_per_sample_typings(34932366, p, mhc_class="II")
    )
    c2_hits = attribute_peptide_to_per_sample_typings(34932366, c2_pep, mhc_class="II")
    assert len(c2_hits) == 1
    lbl2, als2 = c2_hits[0]
    assert lbl2 == "GM02675_GM02676"
    assert len(als2) == 8
    _, prov2, sz2 = expand_allele_set("HLA class II", "", 34932366, "II", als2)
    assert (prov2, sz2) == ("peptide_attribution", 8)


def test_khazan_kost_35580925_p10_omits_nonexistent_hla_b4301_1080():
    entry = load_pmid_overrides()[35580925]
    p10 = next(
        s
        for s in entry["ms_samples"]
        if s.get("condition_id") == "p10_pleural_effusion_lung_adenocarcinoma"
    )
    assert "HLA-B*43:01" not in p10["mhc"]
    assert p10["mhc"] == "HLA-A*25:01 HLA-A*32:01 HLA-B*18:01 HLA-C*04:01 HLA-C*12:03"
    assert p10["mhc_basis"] == "partial_subset"
