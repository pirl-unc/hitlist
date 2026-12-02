"""Tests for allele pool granularity tightening and over-diploid audit (#37)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hitlist import curation, mhc_genotypes


def test_pmid_29786170_no_longer_falsely_promotes_pan_hla_i_to_monoallelic_a0201():
    """Ternette 2018 TNBC (PMID 29786170) is 6-donor pan-HLA-I W6/32 IP, not HLA-A*02:01 only."""
    overrides = curation.load_pmid_overrides()
    entry = overrides.get(29786170) or overrides.get("29786170")
    assert entry is not None
    assert "hla_alleles" not in entry

    allele_set, provenance, size = curation.expand_allele_set(
        "HLA class I",
        "",
        29786170,
        "I",
    )
    assert allele_set == ""
    assert provenance == "unmatched"
    assert size == 0


def test_tighten_pool_allele_sets_narrows_pmid_pool_and_over_diploid_typing_ambiguity():
    """Tighten study pools & over-diploid typing-ambiguity bags via curated strict-subset typing."""
    thp1_curated = "HLA-A*02:01;HLA-B*15:11;HLA-B*35:01;HLA-C*03:03;HLA-C*03:04"
    ritz_22_pool = ";".join(
        [
            "HLA-A*01:01",
            "HLA-A*02:01",
            "HLA-A*03:01",
            "HLA-A*24:02",
            "HLA-B*07:02",
            "HLA-B*08:01",
            "HLA-B*15:11",
            "HLA-B*35:01",
            "HLA-B*40:01",
            "HLA-B*44:02",
            "HLA-C*03:03",
            "HLA-C*03:04",
            "HLA-C*04:01",
            "HLA-C*07:01",
        ]
    )
    sturm_11_ambiguity = ";".join(
        [
            "HLA-A*02:01",
            "HLA-B*15:11",
            "HLA-B*35:01",
            "HLA-C*03:03",
            "HLA-C*03:04",
            "HLA-C*03:09",
            "HLA-C*03:13",
            "HLA-C*03:17",
            "HLA-C*03:20",
        ]
    )
    diploid_donor = "HLA-A*02:01;HLA-A*03:01;HLA-B*07:02;HLA-B*15:11;HLA-C*03:03;HLA-C*07:02"

    obs = pd.DataFrame(
        {
            "peptide": [
                "GILGFVFTL",  # 0: pmid_class_pool narrowed to curated strict-subset THP-1
                "NLVPMVATV",  # 1: over-diploid sample_allele_match narrowed to curated THP-1
                "SLYNTVATL",  # 2: curated alleles NOT a strict subset -> untouched
                "KLQCVDLHV",  # 3: already-diploid sample_allele_match -> untouched
                "FMYSDFHFI",  # 4: B2M KO arm -> untouched
                "YLEPGPVTA",  # 5: curated typing itself over-diploid -> untouched
                "SIINFEKLA",  # 6: monoallelic exact -> untouched
            ],
            "mhc_class": ["I"] * 7,
            "mhc_species": ["Homo sapiens"] * 7,
            "mhc_restriction": [
                "HLA class I",
                "HLA class I",
                "HLA class I",
                "HLA class I",
                "HLA class I",
                "HLA class I",
                "HLA-A*02:01",
            ],
            "host_mhc_types": [""] * 7,
            "mhc_allele_set": [
                ritz_22_pool,
                sturm_11_ambiguity,
                ritz_22_pool,
                diploid_donor,
                ritz_22_pool,
                ritz_22_pool,
                "HLA-A*02:01",
            ],
            "mhc_allele_provenance": [
                "pmid_class_pool",
                "sample_allele_match",
                "pmid_class_pool",
                "sample_allele_match",
                "pmid_class_pool",
                "pmid_class_pool",
                "exact",
            ],
            "mhc_allele_set_size": [14, 9, 14, 6, 14, 14, 1],
            "cell_line_name": ["THP-1", "THP-1", "Other", "Donor", "THP-1", "Pool", ""],
            "cell_name": [""] * 7,
            "host": ["Homo sapiens"] * 7,
            "attributed_sample_label": ["THP-1", "THP-1", "Other", "Donor", "THP-1 B2M KO", "", ""],
        }
    )

    patterns_df = pd.DataFrame(
        {
            "mhc": [
                thp1_curated,
                thp1_curated,
                "HLA-A*02:01;HLA-A*68:01",  # HLA-A*68:01 not in ritz_22_pool -> not a subset
                "HLA-A*02:01;HLA-B*15:11",  # diploid donor already <=2/gene -> do not narrow
                thp1_curated,  # B2M KO -> guard blocks tightening
                "HLA-A*01:01;HLA-A*02:01;HLA-A*03:01",  # 3 HLA-A -> over-diploid -> reject
                thp1_curated,
            ],
            "condition_knockout_genes": ["none", "none", "none", "none", "B2M", "none", "none"],
            "condition_mhc_context": [""] * 7,
            "sample_label": ["THP-1", "THP-1", "Other", "Donor", "THP-1 B2M KO", "Pool", ""],
        }
    )
    pattern_codes = np.arange(len(obs), dtype=np.int32)

    recovered = mhc_genotypes.recover_bundle_allele_sets(
        obs,
        patterns_df=patterns_df,
        pattern_codes=pattern_codes,
    )

    # Row 0: pmid_class_pool tightened from 14 -> 5
    assert recovered.loc[0, "mhc_allele_set"] == thp1_curated
    assert recovered.loc[0, "mhc_allele_provenance"] == "curated_sample_typing"
    assert int(recovered.loc[0, "mhc_allele_set_size"]) == 5

    # Row 1: over-diploid sample_allele_match tightened from 9 -> 5
    assert recovered.loc[1, "mhc_allele_set"] == thp1_curated
    assert recovered.loc[1, "mhc_allele_provenance"] == "curated_sample_typing"
    assert int(recovered.loc[1, "mhc_allele_set_size"]) == 5

    # Row 2: non-subset curated typing does NOT contradict existing bag
    assert recovered.loc[2, "mhc_allele_set"] == ritz_22_pool
    assert recovered.loc[2, "mhc_allele_provenance"] == "pmid_class_pool"
    assert int(recovered.loc[2, "mhc_allele_set_size"]) == 14

    # Row 3: diploid sample_allele_match stays untouched
    assert recovered.loc[3, "mhc_allele_set"] == diploid_donor
    assert recovered.loc[3, "mhc_allele_provenance"] == "sample_allele_match"
    assert int(recovered.loc[3, "mhc_allele_set_size"]) == 6

    # Row 4: B2M KO row stays untouched
    assert recovered.loc[4, "mhc_allele_set"] == ritz_22_pool
    assert recovered.loc[4, "mhc_allele_provenance"] == "pmid_class_pool"

    # Row 5: over-diploid curated typing rejected
    assert recovered.loc[5, "mhc_allele_set"] == ritz_22_pool
    assert recovered.loc[5, "mhc_allele_provenance"] == "pmid_class_pool"

    # Row 6: monoallelic exact stays untouched
    assert recovered.loc[6, "mhc_allele_set"] == "HLA-A*02:01"
    assert recovered.loc[6, "mhc_allele_provenance"] == "exact"


def test_bag_quality_flags_over_diploid_single_copy_cohort_pools_and_preserves_diploid_pairs():
    """Catch 7-12 allele multi-donor cohort pools while keeping diploid trans-pairs & Mamu valid."""
    # 1. 8-allele human Class I cohort pool (3 A + 3 B + 2 C) in sample_allele_match -> over-diploid
    cohort_8 = ";".join(
        [
            "HLA-A*01:01",
            "HLA-A*02:01",
            "HLA-A*03:01",
            "HLA-B*07:02",
            "HLA-B*08:01",
            "HLA-B*44:02",
            "HLA-C*04:01",
            "HLA-C*07:01",
        ]
    )
    card, comp, pair = mhc_genotypes._classify_allele_set_quality(
        cohort_8, "sample_allele_match", "", ""
    )
    assert card == "multi_allelic"
    assert comp == "study_pool_over_diploid"
    assert pair == "single_chain_class_i"

    # 2. Diploid human Class I heterozygote (2 A + 2 B + 2 C = 6 alleles) -> complete
    diploid_6 = "HLA-A*01:01;HLA-A*02:01;HLA-B*07:02;HLA-B*08:01;HLA-C*04:01;HLA-C*07:01"
    card, comp, pair = mhc_genotypes._classify_allele_set_quality(
        diploid_6, "sample_allele_match", "", ""
    )
    assert card == "multi_allelic"
    assert comp == "complete"
    assert pair == "single_chain_class_i"

    # 3. Diploid trans-paired DQ heterozygote (2 DQA1 x 2 DQB1 = 4 pairs) -> complete
    diploid_dq_4 = ";".join(
        [
            "HLA-DQA1*01:02/DQB1*05:01",
            "HLA-DQA1*01:02/DQB1*06:02",
            "HLA-DQA1*05:01/DQB1*05:01",
            "HLA-DQA1*05:01/DQB1*06:02",
        ]
    )
    card, comp, pair = mhc_genotypes._classify_allele_set_quality(
        diploid_dq_4, "sample_allele_match", "", ""
    )
    assert card == "multi_allelic"
    assert comp == "complete"
    assert pair == "paired_alpha_beta"

    # 4. Pooled DQ bag with 3 distinct DQA1 alleles -> study_pool_over_diploid
    pooled_dq_3 = ";".join(
        [
            "HLA-DQA1*01:02/DQB1*05:01",
            "HLA-DQA1*03:01/DQB1*05:01",
            "HLA-DQA1*05:01/DQB1*05:01",
        ]
    )
    _, comp, _ = mhc_genotypes._classify_allele_set_quality(
        pooled_dq_3, "sample_allele_match", "", ""
    )
    assert comp == "study_pool_over_diploid"

    # 5. Multi-copy non-human macaque Mamu-B (>2 alleles is biologically normal) -> NOT over-diploid
    mamu_bag = "Mamu-A1*001:01;Mamu-B*008:01;Mamu-B*017:01;Mamu-B*029:01"
    _, comp, _ = mhc_genotypes._classify_allele_set_quality(mamu_bag, "sample_allele_match", "", "")
    assert comp == "complete"
