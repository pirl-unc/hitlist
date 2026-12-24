"""Unit tests for canonical NK/KIR/LILRB coreceptor & T-cell protocol covariates (#1616)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist.processing_assays import (
    PROCESSING_ASSAY_COLUMNS,
    _finalize_processing_assays_frame,
    validate_processing_assays_frame,
)
from hitlist.species_contexts import (
    CANONICAL_CORECEPTOR_VALUES,
    CORECEPTOR_RECEPTOR_GENE_MAP,
    resolve_canonical_coreceptor,
)
from hitlist.tcell_immunogenicity import (
    IMMUNOGENICITY_COLUMNS,
    IMMUNOGENICITY_SCHEMA,
    classify_antigen_delivery,
    classify_apc_context,
    classify_culture_protocol,
    classify_in_vivo_exposure,
)
from hitlist.training_corpus import _harmonize_processing_assays_frame


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"effector_receptor_family": "nkg2a_cd94"}, ("NKG2A_CD94", "KLRC1;KLRD1")),
        ({"effector_receptor_family": "nkg2c_cd94"}, ("NKG2C_CD94", "KLRC2;KLRD1")),
        ({"effector_receptor_family": "lilrb1"}, ("LILRB1", "LILRB1")),
        ({"effector_receptor_family": "lilrb2"}, ("LILRB2", "LILRB2")),
        ({"effector_receptor_family": "tcr_cd8"}, ("CD8", "CD8A;CD8B")),
        ({"effector_receptor_family": "tcr_cd4"}, ("CD4", "CD4")),
        (
            {"effector_receptor_family": "kir", "effector_receptor_name": "KIR2DL2"},
            ("KIR2DL2", "KIR2DL2"),
        ),
        (
            {"effector_receptor_family": "kir", "effector_receptor_name": "KIR2DS4"},
            ("KIR2DS4", "KIR2DS4"),
        ),
        (
            {"effector_receptor_family": "kir", "perturbation_target": "KIR2DL2_M70A"},
            ("KIR2DL2", "KIR2DL2"),
        ),
        (
            {"effector_receptor_family": "kir", "perturbation_target": "KIR2DL3_WT"},
            ("KIR2DL3", "KIR2DL3"),
        ),
        # Single-positive flow gate resolves cleanly; dual-positive & KIR-negative stay null
        (
            {
                "effector_receptor_family": "kir",
                "perturbation_target": "2DL2-2DS2-2DL3+",
                "active_machinery": "B2M;HLA-C;KIR2DL2;KIR2DL3;KIR2DS2",
            },
            ("KIR2DL3", "KIR2DL3"),
        ),
        (
            {
                "effector_receptor_family": "kir",
                "perturbation_target": "2DL2+2DS2+2DL3-",
                "active_machinery": "B2M;HLA-C;KIR2DL2;KIR2DL3;KIR2DS2",
            },
            (None, None),
        ),
        (
            {
                "effector_receptor_family": "kir",
                "perturbation_target": "2DL2-2DS2-2DL3-",
                "active_machinery": "B2M;HLA-C;KIR2DL2;KIR2DL3;KIR2DS2",
            },
            (None, None),
        ),
        # Unreported T-cell coreceptor stays null (never guessed from MHC class)
        ({"effector_receptor_family": "unknown", "effector_cell_name": "PBMC"}, (None, None)),
    ],
)
def test_resolve_canonical_coreceptor_strict_evidence(kwargs, expected) -> None:
    assert resolve_canonical_coreceptor(**kwargs) == expected
    if expected[0] is not None:
        assert expected[0] in CANONICAL_CORECEPTOR_VALUES
        assert CORECEPTOR_RECEPTOR_GENE_MAP[expected[0]] == expected[1]


def test_processing_assays_finalize_and_harmonize_backfill_coreceptor() -> None:
    """Both finalized fresh rows and harmonized legacy v13 rows gain nullable coreceptor/receptor_gene."""
    assert "coreceptor" in PROCESSING_ASSAY_COLUMNS
    assert "receptor_gene" in PROCESSING_ASSAY_COLUMNS

    raw = pd.DataFrame(
        [
            {
                "assay_record_id": "pa:1",
                "dataset_id": "huisman_2023_hlae_nkg2x",
                "processing_pathway": "innate_receptor_binding",
                "active_machinery": "B2M;HLA-E;KLRC1;KLRD1",
                "absent_machinery": "TAP1;TAP2",
                "mhc_construct": "yeast_display_single_chain",
                "extraction_method": "synthetic_pool",
                "effector_receptor_family": "nkg2a_cd94",
                "mhc_class": "non-classical",
                "mhc_allele_set": "HLA-E*01:03",
                "peptide": "VMAPRTLIL",
                "endpoint": "nkg2_cd94_binding",
                "quant_value": 100.0,
                "qualifier": "=",
                "value_status": "observed",
            },
            {
                "assay_record_id": "pa:2",
                "dataset_id": "sim_2021_kir2dl2_3_hlac",
                "processing_pathway": "innate_receptor_binding",
                "active_machinery": "B2M;HLA-C;KIR2DL2",
                "absent_machinery": "TAP1;TAP2",
                "mhc_construct": "soluble_recombinant",
                "extraction_method": "purified_in_vitro",
                "effector_receptor_family": "kir",
                "perturbation_target": "KIR2DL2_WT",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-C*07:02",
                "peptide": "RYRPGTVAL",
                "endpoint": "kir_binding",
                "quant_value": 1.0,
                "qualifier": "=",
                "value_status": "observed",
            },
            {
                "assay_record_id": "pa:3",
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "processing_pathway": "innate_receptor_activation",
                "active_machinery": "B2M;HLA-C;KIR2DL2;KIR2DL3;KIR2DS2",
                "absent_machinery": "TAP1;TAP2",
                "mhc_construct": "cell_surface_pulsed",
                "extraction_method": "synthetic_pool",
                "effector_receptor_family": "kir",
                "perturbation_target": "2DL2+2DS2+2DL3-",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-C*12:02",
                "peptide": "ILKEPVHGVY",
                "endpoint": "nk_degranulation_ifng",
                "quant_value": 25.0,
                "qualifier": "=",
                "value_status": "observed",
            },
            {
                "assay_record_id": "pa:4",
                "dataset_id": "erap1_trimming",
                "processing_pathway": "cell_free_erap_digest",
                "active_machinery": "ERAP1",
                "absent_machinery": "",
                "mhc_construct": "none",
                "extraction_method": "purified_in_vitro",
                "effector_receptor_family": "",
                "mhc_class": "I",
                "mhc_allele_set": "",
                "peptide": "SIINFEKL",
                "endpoint": "erap_trimming_rate",
                "quant_value": 0.5,
                "qualifier": "=",
                "value_status": "observed",
            },
        ]
    )

    finalized = _finalize_processing_assays_frame(raw)
    assert finalized.loc[0, "coreceptor"] == "NKG2A_CD94"
    assert finalized.loc[0, "receptor_gene"] == "KLRC1;KLRD1"
    assert finalized.loc[1, "coreceptor"] == "KIR2DL2"
    assert finalized.loc[1, "receptor_gene"] == "KIR2DL2"
    assert pd.isna(finalized.loc[2, "coreceptor"])
    assert pd.isna(finalized.loc[3, "coreceptor"])

    # Invalid coreceptor fails validation
    bad = finalized.copy()
    bad.loc[0, "coreceptor"] = "BOGUS_RECEPTOR"
    with pytest.raises(ValueError, match="Invalid coreceptor"):
        validate_processing_assays_frame(bad)

    # Legacy frame missing coreceptor/receptor_gene columns is backfilled during corpus harmonization
    legacy = finalized.drop(columns=["coreceptor", "receptor_gene"])
    harmonized = _harmonize_processing_assays_frame(legacy)
    assert harmonized.loc[0, "coreceptor"] == "NKG2A_CD94"
    assert harmonized.loc[1, "coreceptor"] == "KIR2DL2"
    assert pd.isna(harmonized.loc[2, "coreceptor"])
    assert pd.isna(harmonized.loc[3, "coreceptor"])


def test_tcell_structured_protocol_covariates_preserve_evidence_and_nulls() -> None:
    """T-cell schema exposes canonical nullable delivery, culture, exposure, APC, and coreceptor."""
    for col in (
        "coreceptor",
        "receptor_gene",
        "antigen_delivery",
        "culture_protocol",
        "in_vivo_exposure",
        "apc_context",
    ):
        assert col in IMMUNOGENICITY_COLUMNS
        assert col in IMMUNOGENICITY_SCHEMA.names

    assert (
        classify_antigen_delivery(
            assay_family="pmhc_multimer", antigen_delivery_mode="exogenous_peptide"
        )
        == "preformed_pmhc_multimer"
    )
    assert (
        classify_antigen_delivery(
            assay_family="soluble_factor_release", antigen_delivery_mode="endogenous_processed"
        )
        == "endogenous"
    )
    assert (
        classify_antigen_delivery(
            assay_family="soluble_factor_release", antigen_delivery_mode="exogenous_peptide"
        )
        == "exogenous_peptide"
    )
    assert (
        classify_antigen_delivery(
            assay_family="soluble_factor_release", antigen_delivery_mode="other"
        )
        is None
    )

    assert (
        classify_culture_protocol(
            repertoire_type="tcr_clone_or_transduced",
            in_vitro_process_raw="",
            in_vitro_process_type="ex_vivo_direct",
            effector_culture_condition="",
        )
        == "clone_or_hybridoma"
    )
    assert (
        classify_culture_protocol(
            repertoire_type="endogenous_polyclonal",
            in_vitro_process_raw="Restimulation",
            in_vitro_process_type="restimulation_in_vitro",
            effector_culture_condition="",
        )
        == "in_vitro_restimulated"
    )
    assert (
        classify_culture_protocol(
            repertoire_type="endogenous_polyclonal",
            in_vitro_process_raw="Primary induction in vitro",
            in_vitro_process_type="primary_induction_in_vitro",
            effector_culture_condition="",
        )
        == "in_vitro_primed"
    )
    assert (
        classify_culture_protocol(
            repertoire_type="endogenous_polyclonal",
            in_vitro_process_raw="",
            in_vitro_process_type="ex_vivo_direct",
            effector_culture_condition="Direct ex vivo",
        )
        == "direct_ex_vivo"
    )
    # Unreported culture stays null instead of guessing direct_ex_vivo
    assert (
        classify_culture_protocol(
            repertoire_type="endogenous_polyclonal",
            in_vitro_process_raw="",
            in_vitro_process_type="ex_vivo_direct",
            effector_culture_condition="",
        )
        is None
    )

    assert classify_in_vivo_exposure("no_immunization") == "healthy_naive"
    assert classify_in_vivo_exposure("infectious_disease") == "infection"
    assert classify_in_vivo_exposure("vaccination") == "vaccination"
    assert classify_in_vivo_exposure("cancer") == "cancer"
    assert classify_in_vivo_exposure("autoimmunity") == "autoimmunity"
    assert classify_in_vivo_exposure("unreported") is None

    assert (
        classify_apc_context(assay_family="pmhc_multimer", apc_lineage="unreported", apc_name="")
        == "none_multimer"
    )
    assert (
        classify_apc_context(assay_family="cytotoxicity", apc_lineage="t2", apc_name="T2 cell")
        == "t2_tap_deficient"
    )
    assert (
        classify_apc_context(
            assay_family="soluble_factor_release",
            apc_lineage="dc",
            apc_name="Monocyte-derived dendritic cell (moDC)",
        )
        == "modc"
    )
    assert (
        classify_apc_context(
            assay_family="soluble_factor_release", apc_lineage="ebv_lcl", apc_name="JY EBV-LCL"
        )
        == "b_lcl"
    )
    assert (
        classify_apc_context(
            assay_family="soluble_factor_release", apc_lineage="k562", apc_name="K562-A2"
        )
        == "monoallelic_line"
    )
    assert (
        classify_apc_context(
            assay_family="cytotoxicity", apc_lineage="tumor_cell", apc_name="Melanoma cell line"
        )
        == "tumor_target"
    )
    assert (
        classify_apc_context(
            assay_family="soluble_factor_release", apc_lineage="unreported", apc_name=""
        )
        is None
    )
