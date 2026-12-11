"""Regression tests for Wave 2 curation_gap arm-resolution sweep (v2.112.0)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import observations
from hitlist.curation import (
    load_pmid_overrides,
    reported_mhc_genotype_matches,
    validate_elution_condition_ids,
)
from hitlist.export import generate_observations_table

EXPECTED_WAVE2_VERDICTS: dict[int, str] = {
    35239002: "resolved",
    36185575: "resolved",
    42653321: "resolved",
    30429286: "resolved",
    41191777: "resolved",
    29508533: "resolved",
    28011936: "resolved",
    41534530: "resolved",
    26495903: "resolved",
    33091337: "resolved",
    27452731: "resolved",
    32152506: "resolved",
    35580925: "resolved",
    27893789: "resolved",
    31253788: "resolved",
    35051231: "multi_arm_evidence",
    34171305: "multi_arm_evidence",
    31844290: "multi_arm_evidence",
    31154438: "arm_not_recorded",
    25576301: "arm_not_recorded",
    31092671: "no_row_discriminator",
    36423003: "no_row_discriminator",
}


@pytest.mark.parametrize(("pmid", "expected_verdict"), sorted(EXPECTED_WAVE2_VERDICTS.items()))
def test_wave2_settled_cohorts_carry_verdict_and_note(pmid: int, expected_verdict: str) -> None:
    entry = load_pmid_overrides()[pmid]
    assert entry.get("arm_resolution") == expected_verdict
    assert len(str(entry.get("arm_resolution_note") or "")) > 40


def test_validate_elution_token_separator_and_list_targets() -> None:
    valid_entry = {
        "pmid": 99999001,
        "ms_samples": [
            {"condition_id": "arm_a_uninf"},
            {"condition_id": "arm_b_uninf"},
            {"condition_id": "arm_a_inf"},
        ],
        "elution_token_condition_ids": {
            "prefix": "Conditions:",
            "separator": ";",
            "tokens": {
                "uninfected": ["arm_a_uninf", "arm_b_uninf"],
                "infected": "arm_a_inf",
            },
        },
        "disease_condition_ids": {
            "": "arm_a_uninf",
            "cancer": ["arm_b_uninf", "arm_a_inf"],
        },
    }
    validate_elution_condition_ids(valid_entry)

    bad_token_entry = {
        **valid_entry,
        "elution_token_condition_ids": {
            "prefix": "Conditions:",
            "separator": ";",
            "tokens": {"uninfected": ["arm_a_uninf", "unknown_arm"]},
        },
    }
    with pytest.raises(ValueError, match="unknown or unprofiled"):
        validate_elution_condition_ids(bad_token_entry)

    bad_disease_entry = {
        **valid_entry,
        "disease_condition_ids": {"": "missing_arm"},
    }
    with pytest.raises(ValueError, match="unknown or unprofiled"):
        validate_elution_condition_ids(bad_disease_entry)


def test_reported_mhc_genotype_matches_semantics() -> None:
    donor1 = "HLA-A*01:01;HLA-A*02:01;HLA-B*15:01;HLA-B*44:27;HLA-C*03:03;HLA-C*07:04"
    donor1_space = (
        "HLA-A*01:01 HLA-A*02:01 HLA-B*15:01 HLA-B*44:27 HLA-C*03:03 HLA-C*07:04 "
        "HLA-DRB1*04:01 HLA-DRB1*15:01"
    )
    donor2_space = "HLA-A*02:01 HLA-A*03:01 HLA-B*15:01 HLA-B*18:01 HLA-C*03:04 HLA-C*05:01"

    assert reported_mhc_genotype_matches(donor1, donor1_space) is True
    assert reported_mhc_genotype_matches(donor1, donor2_space) is False
    # Single-allele observation must return None (never interferes with single-allele join)
    assert reported_mhc_genotype_matches("HLA-A*02:01", donor1_space) is None
    # Class-only sample is undetermined (None), never falsely excluded
    assert reported_mhc_genotype_matches(donor1, "HLA class I") is None


def _base_row(**kwargs) -> dict:
    row = {
        "peptide": "SIINFEKLA",
        "pmid": 35239002,
        "mhc_restriction": "HLA class I",
        "mhc_class": "I",
        "mhc_species": "Homo sapiens",
        "source": "iedb",
        "is_binding_assay": False,
        "assay_method": "mass spectrometry",
        "response_measured": "ligand presentation",
        "qualitative_measurement": "Positive",
        "cell_name": "PBMC",
        "source_tissue": "blood",
        "disease": "",
        "antigen_processing_comments": "",
        "assay_comments": "",
        "restriction_evidence": "curated",
        "attributed_sample_label": "",
    }
    row.update(kwargs)
    return row


def test_synthetic_wave2_replay_routes_disease_tokens_and_genotypes(tmp_path, monkeypatch) -> None:
    rows = [
        # 1. Nelde 2022 (35239002) disease_condition_ids
        _base_row(peptide="P_NELDE_AML", pmid=35239002, disease="acute myeloid leukemia"),
        _base_row(peptide="P_NELDE_HLTH", pmid=35239002, disease="healthy"),
        # 2. Comduhr 2026 (42653321) blank disease -> healthy
        _base_row(peptide="P_COM_PSA", pmid=42653321, disease="psoriatic arthritis"),
        _base_row(peptide="P_COM_HLTH", pmid=42653321, disease=""),
        # 3. Wang 2026 (41534530) 4-way disease + tissue split (no MS CNS bleed into MS B-LCL!)
        _base_row(
            peptide="P_WANG_HLCL",
            pmid=41534530,
            mhc_class="II",
            mhc_restriction="HLA-DRB5*01:01",
            cell_name="B cell",
            source_tissue="blood",
            disease="",
        ),
        _base_row(
            peptide="P_WANG_THYM",
            pmid=41534530,
            mhc_class="II",
            mhc_restriction="HLA-DRB5*01:01",
            cell_name="cell found in tissue",
            source_tissue="thymus",
            disease="",
        ),
        _base_row(
            peptide="P_WANG_MSLCL",
            pmid=41534530,
            mhc_class="II",
            mhc_restriction="HLA-DRB1*15:01",
            cell_name="B cell",
            source_tissue="blood",
            disease="multiple sclerosis",
        ),
        _base_row(
            peptide="P_WANG_MSCNS",
            pmid=41534530,
            mhc_class="II",
            mhc_restriction="HLA-DRB1*15:01",
            cell_name="cell found in tissue",
            source_tissue="central nervous system (CNS)",
            disease="multiple sclerosis",
        ),
        # 4. Weingarten-Gabbay 2021 (34171305) semicolon token map + A549/HEK293T groups
        _base_row(
            peptide="P_WG_A549_INF",
            pmid=34171305,
            cell_name="A-549 cell (epithelial cell)",
            source_tissue="lung",
            assay_comments=(
                "The epitope was eluted from the following experimental conditions(s): "
                "3 hpi; 24 hpi."
            ),
        ),
        _base_row(
            peptide="P_WG_HEK_UNINF",
            pmid=34171305,
            cell_name="HEK293 cell (epithelial cell)",
            source_tissue="kidney",
            assay_comments=(
                "The epitope was eluted from the following experimental conditions(s): "
                "uninfected cells."
            ),
        ),
        _base_row(
            peptide="P_WG_A549_BOTH",
            pmid=34171305,
            cell_name="A-549 cell (epithelial cell)",
            source_tissue="lung",
            assay_comments=(
                "The epitope was eluted from the following experimental conditions(s): "
                "uninfected cells; 24 hpi."
            ),
        ),
        # 5. Nicholas 2022 (35051231) token map + exact multi-allele genotype narrowing
        _base_row(
            peptide="P_NICH_P2_WIS",
            pmid=35051231,
            mhc_restriction=(
                "HLA-A*01:01;HLA-A*02:01;HLA-B*15:01;HLA-B*44:27;HLA-C*03:03;HLA-C*07:04"
            ),
            cell_name="cell found in tissue",
            source_tissue="lung",
            assay_comments=(
                "The epitope was eluted from cells under the following conditions: "
                "A/Wisconsin/67/2005(H3N2) infection."
            ),
        ),
        _base_row(
            peptide="P_NICH_P2_MULTI",
            pmid=35051231,
            mhc_restriction=(
                "HLA-A*01:01;HLA-A*02:01;HLA-B*15:01;HLA-B*44:27;HLA-C*03:03;HLA-C*07:04"
            ),
            cell_name="cell found in tissue",
            source_tissue="lung",
            assay_comments=(
                "The epitope was eluted from cells under the following conditions: "
                "A/Wisconsin/67/2005(H3N2) infection, A/X-31 H3N2 infection."
            ),
        ),
        # 6. Leddy 2025 (41191777) exact Class II donor genotype narrowing
        _base_row(
            peptide="P_LEDDY_D2",
            pmid=41191777,
            mhc_class="II",
            mhc_restriction=(
                "HLA-DPA1*01:03;HLA-DPB1*04:01;HLA-DQA1*01:01;HLA-DQA1*05:01;"
                "HLA-DQB1*02:01;HLA-DQB1*05:01;HLA-DRB1*01:03;HLA-DRB1*03:01;HLA-DRB3*01:01"
            ),
            cell_name="dendritic cell",
            source_tissue="blood",
        ),
        # 7. Sarkizova 2020 (31844290) mono-allelic healthy vs patient tumor B*40:02
        _base_row(
            peptide="P_SARK_B40",
            pmid=31844290,
            mhc_restriction="HLA-B*40:02",
            cell_name="B cell",
            source_tissue="lymphoid",
            disease="healthy",
        ),
        # 8. Wang 2020 (33091337) mononuclear cell vs B cell
        _base_row(
            peptide="P_W20_MONO",
            pmid=33091337,
            mhc_class="II",
            mhc_restriction="HLA-DRB5*01:01",
            cell_name="mononuclear cell",
            source_tissue="blood",
        ),
        _base_row(
            peptide="P_W20_BCELL",
            pmid=33091337,
            mhc_class="II",
            mhc_restriction="HLA-DRB5*01:01",
            cell_name="B cell",
            source_tissue="blood",
        ),
        # 9. Sofron 2016 (26495903) BALB/c spleen vs A20 lymphoma
        _base_row(
            peptide="P_SOFRON_SPLEEN",
            pmid=26495903,
            mhc_class="II",
            mhc_species="Mus musculus",
            mhc_restriction="H2-d class II",
            cell_name="splenocyte",
            source_tissue="spleen",
        ),
        _base_row(
            peptide="P_SOFRON_A20",
            pmid=26495903,
            mhc_class="II",
            mhc_species="Mus musculus",
            mhc_restriction="H2-d class II",
            cell_name="B cell",
            source_tissue="lymphoid",
        ),
        # 10. Wan 2020 (32152506) islets vs pLN
        _base_row(
            peptide="P_WAN_ISLET",
            pmid=32152506,
            mhc_class="II",
            mhc_species="Mus musculus",
            mhc_restriction="H2-AA*d/AB*g7",
            cell_name="other",
            source_tissue="pancreas",
        ),
        _base_row(
            peptide="P_WAN_PLN",
            pmid=32152506,
            mhc_class="II",
            mhc_species="Mus musculus",
            mhc_restriction="H2-AA*d/AB*g7",
            cell_name="lymph node cells",
            source_tissue="pancreas",
        ),
    ]
    path = tmp_path / "obs_wave2.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    out = generate_observations_table(exclude_non_peptide_ligand=False).set_index("peptide")

    assert out.loc["P_NELDE_AML", "condition_id"] == "nelde_2022_aml_pbmc"
    assert out.loc["P_NELDE_HLTH", "condition_id"] == "nelde_2022_healthy_pbmc_hpc"
    assert out.loc["P_COM_PSA", "condition_id"] == "comduhr_2026_psa_pbmc"
    assert out.loc["P_COM_HLTH", "condition_id"] == "comduhr_2026_healthy_pbmc"
    assert out.loc["P_WANG_HLCL", "condition_id"] == "wang_2026_healthy_ebv_lcl_dr15"
    assert out.loc["P_WANG_THYM", "condition_id"] == "wang_2026_thymus_dr15"
    assert out.loc["P_WANG_MSLCL", "condition_id"] == "wang_2026_ms_ebv_lcl_dr15"
    assert out.loc["P_WANG_MSCNS", "condition_id"] == "wang_2026_ms_cns_dr15"
    assert out.loc["P_WG_A549_INF", "condition_id"] == "a549_ace2_tmprss2_sars_cov_2_infected"
    assert out.loc["P_WG_HEK_UNINF", "condition_id"] == "hek293t_ace2_tmprss2_uninfected"
    assert out.loc["P_WG_A549_BOTH", "condition_id"] == ""
    assert out.loc["P_WG_A549_BOTH", "sample_group"] == "A549-ACE2-TMPRSS2 (A-549)"
    assert (
        out.loc["P_WG_A549_BOTH", "supported_condition_ids"]
        == "a549_ace2_tmprss2_sars_cov_2_infected;a549_ace2_tmprss2_uninfected"
    )
    assert out.loc["P_NICH_P2_WIS", "condition_id"] == "p2_lung_wisconsin_infected"
    assert out.loc["P_NICH_P2_MULTI", "condition_id"] == ""
    assert (
        out.loc["P_NICH_P2_MULTI", "supported_condition_ids"]
        == "p2_lung_wisconsin_infected;p2_lung_x31_infected"
    )
    assert out.loc["P_LEDDY_D2", "condition_id"] == "leddy_2025_modc_donor2_mtb"
    assert out.loc["P_SARK_B40", "condition_id"] == "721_221_hla_b_40_02"
    assert out.loc["P_W20_MONO", "condition_id"] == "primary_monocytes"
    assert out.loc["P_W20_BCELL", "condition_id"] == "primary_b_cells"
    assert out.loc["P_SOFRON_SPLEEN", "condition_id"] == "sofron_2016_balbc_spleen_class2"
    assert out.loc["P_SOFRON_A20", "condition_id"] == "sofron_2016_a20_lymphoma_class2"
    assert out.loc["P_WAN_ISLET", "condition_id"] == "wan_2020_nod_islets"
    assert out.loc["P_WAN_PLN", "condition_id"] == "wan_2020_nod_pln"
