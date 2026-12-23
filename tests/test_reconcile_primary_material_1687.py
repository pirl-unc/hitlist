"""Regression tests for #1687 primary material, treatment, and arm-routing reconciliations."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist.bundle_tables import build_samples_table
from hitlist.curation import load_pmid_overrides, validate_elution_condition_ids
from hitlist.export import (
    _run_curated_sample_attribution,
    attribute_observation_condition_patterns,
    generate_ms_samples_table,
)
from hitlist.qc import engineering_drift_audit
from hitlist.species_contexts import generate_species_contexts_table


def _obs_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "peptide": "SIINFEKLA",
        "pmid": 21913724,
        "source": "iedb",
        "mhc_class": "II",
        "mhc_species": "Mus musculus",
        "mhc_restriction": "H2-AA*d/AB*d",
        "mhc_allele_set": "H2-AA*d/AB*d",
        "cell_name": "",
        "source_tissue": "",
        "disease": "",
        "antigen_processing_comments": "",
        "assay_comments": "",
        "restriction_evidence": "curated",
        "attributed_sample_label": "",
        "is_ms_observation": True,
    }
    row.update(overrides)
    return row


def _run_both_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Run direct and pattern attribution paths and assert exact parity."""
    samples = generate_ms_samples_table()
    direct = df.copy()
    _run_curated_sample_attribution(direct, samples=samples)

    patterns, codes = attribute_observation_condition_patterns(df.copy(), samples=samples)
    expanded = patterns.iloc[codes].reset_index(drop=True)

    for col in (
        "condition_id",
        "supported_condition_ids",
        "sample_attribution",
        "condition_status",
        "condition_material",
        "condition_mhc_context",
        "condition_stimulation",
        "condition_infection",
        "condition_transfection",
        "condition_background",
        "species_context_id",
        "presenting_species",
        "introduced_mhc_species",
    ):
        left = direct[col].fillna("").astype(str).reset_index(drop=True)
        right = expanded[col].fillna("").astype(str).reset_index(drop=True)
        assert (left == right).all(), f"Direct vs pattern mismatch on column {col!r}"
    return direct


def test_validate_cell_name_and_antigen_processing_condition_maps() -> None:
    """Declarative cell_name and antigen_processing condition maps validate strictly."""
    base = {
        "pmid": 999991687,
        "ms_samples": [
            {"condition_id": "arm_a"},
            {"condition_id": "arm_b"},
        ],
    }
    validate_elution_condition_ids(
        {
            **base,
            "cell_name_condition_ids": {
                "B cell": "arm_a",
                "dendritic cell": ["arm_a", "arm_b"],
            },
            "antigen_processing_condition_ids": {
                "Normal spleen.": "arm_a",
            },
        }
    )

    for field in ("cell_name_condition_ids", "antigen_processing_condition_ids"):
        with pytest.raises(ValueError, match="nonempty mapping"):
            validate_elution_condition_ids({**base, field: {}})
        with pytest.raises(ValueError, match="stripped text"):
            validate_elution_condition_ids({**base, field: {" padded ": "arm_a"}})
        with pytest.raises(ValueError, match="unknown or unprofiled"):
            validate_elution_condition_ids({**base, field: {"val": "missing_arm"}})
        with pytest.raises(ValueError, match="distinct condition_ids"):
            validate_elution_condition_ids({**base, field: {"val": ["arm_a", "arm_a"]}})


def test_engineering_drift_remains_zero_after_1687_reconciliation() -> None:
    assert engineering_drift_audit().empty


def test_reconciled_registry_entries_and_species_contexts() -> None:
    """All 16 #1687 studies reflect primary material, treatment, and species-context facts."""
    overrides = load_pmid_overrides()
    samples = generate_ms_samples_table()
    by_key = samples.set_index(["pmid", "condition_id"])

    # 9064319: Kbm8 pooled thymus + BW5147 (mixed, blank material); Kbm3 Con A blasts (cultured)
    kbm8 = by_key.loc[(9064319, "pmid_9064319_kbm8_thymus")]
    assert kbm8["condition_status"] == "mixed"
    assert kbm8["condition_material"] == ""
    assert kbm8["effective_override"] == ""
    assert kbm8["species_context_id"] == "tallquist_1996_mouse_h2kbm_native"

    kbm3 = by_key.loc[(9064319, "pmid_9064319_t2_kbm3")]
    assert kbm3["condition_status"] == "annotated"
    assert kbm3["condition_material"] == "cultured"
    assert kbm3["condition_stimulation"] == "ConA"
    assert kbm3["condition_background"] == ""
    assert kbm3["condition_transfection"] == ""
    assert kbm3["effective_override"] == "noncancer_cell_line"
    assert kbm3["species_context_id"] == "tallquist_1996_mouse_h2kbm_native"

    # 11581311: whole C57BL/6 thymus rather than thymocytes
    sasada = by_key.loc[(11581311, "pmid_11581311_b6_thymocytes_kb")]
    assert "whole c57bl/6 thymus" in sasada["sample_label"].lower()
    assert "whole c57bl/6 thymus" in sasada["condition"].lower()
    assert sasada["condition_material"] == "direct_ex_vivo"

    # 14722359: separate mouse-CD1d and human-CD1d arms with mhc_transfectant;soluble_mhc
    m_cd1d = by_key.loc[(14722359, "pmid_14722359_mouse_cd1d_lipid")]
    h_cd1d = by_key.loc[(14722359, "pmid_14722359_human_cd1d_lipid")]
    assert m_cd1d["species"] == "Mus musculus"
    assert m_cd1d["condition_mhc_context"] == "mhc_transfectant;soluble_mhc"
    assert h_cd1d["species"] == "Homo sapiens"
    assert h_cd1d["condition_status"] == "partial"
    assert h_cd1d["condition_mhc_context"] == "mhc_transfectant;soluble_mhc"

    # 21296978: cultured BMDCs; dead EB arm is partial without unverified heat-killed claim
    assert by_key.loc[(21296978, "pmid_21296978_b6_bmdc_live_cmur"), "condition_material"] == (
        "cultured"
    )
    dead_eb = by_key.loc[(21296978, "pmid_21296978_b6_bmdc_dead_cmur")]
    assert dead_eb["condition_material"] == "cultured"
    assert dead_eb["condition_status"] == "partial"
    assert "heat-killed" not in dead_eb["condition"].lower()

    # 21913724: both arms include in vivo PolyIC alongside Flt3L expansion
    for cid in ("pmid_21913724_splenic_dc_iad", "pmid_21913724_splenic_bcell_iad"):
        assert by_key.loc[(21913724, cid), "condition_stimulation"] == (
            "Flt3L in vivo expansion;PolyIC"
        )

    # 24244658: ovalbumin comparator reports primary 100 ug/mL unit
    ova = by_key.loc[(24244658, "pmid_24244658_modc_ova")]
    assert "100 ug/mL ovalbumin" in ova["condition"]

    # 25738816: cultured BMDCs; C57BL/6 Table 2 arm is Chlamydia trachomatis
    assert by_key.loc[(25738816, "pmid_25738816_b6_bmdc_iab"), "condition_infection"] == (
        "Chlamydia trachomatis"
    )
    for cid in (
        "pmid_25738816_b6_bmdc_iab",
        "pmid_25738816_c3h_bmdc_iak",
        "pmid_25738816_c3h_bmdc_iek",
    ):
        assert by_key.loc[(25738816, cid), "condition_material"] == "cultured"

    # 27550523: 4 distinct lines; 2048EBV autologous to 2048mel and overridden as ebv_lcl
    assert {s["condition_id"] for s in overrides[27550523]["ms_samples"]} == {
        "pmid_27550523_1363mel_dr",
        "pmid_27550523_2048mel_dr",
        "pmid_27550523_2048ebv_dr",
        "pmid_27550523_1102mel_dr",
    }
    assert by_key.loc[(27550523, "pmid_27550523_2048ebv_dr"), "effective_override"] == "ebv_lcl"

    # 27977791: maintained non-malignant LSEC line
    lsec = by_key.loc[(27977791, "pmid_27977791_b6_lsec_mcmv_db")]
    assert lsec["condition_material"] == "cultured"
    assert lsec["effective_override"] == "noncancer_cell_line"

    # 31156619: p33-transfected B16F10 is no longer an unperturbed control
    b16 = by_key.loc[(31156619, "pmid_31156619_b16f10_class1")]
    assert b16["condition_transfection"] == "p33"
    assert b16["condition_culture"] == "DMEM"
    assert "unperturbed" not in b16["condition"].lower()

    # 32002300: HeLa soluble H2-Dq context + linked sibling species_contexts records
    hela_dq = by_key.loc[(32002300, "pmid_32002300_hela_pymt_dq")]
    assert hela_dq["condition_mhc_context"] == "mhc_transfectant;soluble_mhc"
    assert hela_dq["species_context_id"] == "devette_2020_hela_pymt_soluble_h2dq"
    assert hela_dq["presenting_species"] == "Homo sapiens"
    assert hela_dq["introduced_mhc_species"] == "Mus musculus"

    tumor_dq = by_key.loc[(32002300, "pmid_32002300_fvb_pymt_tumor_dq")]
    assert tumor_dq["species_context_id"] == "kretzschmar_2019_fvb_mouse_mmtv_pymt"
    assert tumor_dq["presenting_species"] == "Mus musculus"

    sc = generate_species_contexts_table()
    sc_32002300 = sc[sc["pmid"] == 32002300]
    assert set(sc_32002300["species_context_id"]) == {
        "kretzschmar_2019_fvb_mouse_mmtv_pymt",
        "devette_2020_hela_pymt_soluble_h2dq",
    }
    assert all(
        "no human material exists" not in note for note in sc_32002300["species_context_note"]
    )

    # 34741035: GM-CSF-cultured BMDCs
    assert (
        by_key.loc[(34741035, "pmid_34741035_balbc_bmdc_pulsed_kd"), "condition_material"]
        == "cultured"
    )

    # 34880863: cultured BMDC/BMDM pulsed with heat-killed yeasts (not live infection)
    for cid in ("pmid_34880863_b6_bmdc_hcaps", "pmid_34880863_b6_bmdm_hcaps"):
        arm = by_key.loc[(34880863, cid)]
        assert arm["condition_material"] == "cultured"
        assert arm["condition_infection"] == ""
        assert arm["condition_stimulation"] == "heat-killed Histoplasma capsulatum"
        assert arm["antigen_expression_mode"] == "exogenous_pulsed"

    # 37471146: synovial tissue elution
    lyme = by_key.loc[(37471146, "pmid_37471146_lyme_synovial_dr")]
    assert "synovial tissue" in lyme["condition"].lower()
    assert "fluid/tissue" not in lyme["condition"].lower()


def test_synthetic_1687_routing_and_direct_pattern_parity() -> None:
    """Replay deposited row shapes across both export paths and build_samples_table()."""
    rows = [
        # 9064319: Kbm8 pooled thymus+BW5147 vs Kbm3 Con A blasts
        _obs_row(
            peptide="EQYKFYSL",
            pmid=9064319,
            mhc_class="I",
            mhc_restriction="H2-K*b Y22F M23I E24S D30N mutant",
            source_tissue="thymus",
            cell_name="Unknown/Unspecified",
            assay_comments="The epitope was eluted from Kbm8.",
        ),
        _obs_row(
            peptide="EQYKFYSV",
            pmid=9064319,
            mhc_class="I",
            mhc_restriction="H2-K*b D77S K89A mutant",
            source_tissue="blood",
            cell_name="B cell",
            assay_comments="The epitope was eluted from Kbm3 on T 2 cells.",
        ),
        # 14722359: mouse-CD1d vs human-CD1d
        _obs_row(
            peptide="LIPID_M",
            pmid=14722359,
            mhc_class="non-classical",
            mhc_restriction="mouse-CD1d",
            cell_name="plasma cell",
            source_tissue="blood",
        ),
        _obs_row(
            peptide="LIPID_H",
            pmid=14722359,
            mhc_class="non-classical",
            mhc_species="Homo sapiens",
            mhc_restriction="human-CD1d",
            cell_name="B cell",
            source_tissue="blood",
        ),
        # 21296978: live vs dead Chlamydia muridarum EBs
        _obs_row(
            peptide="CMUR_LIVE",
            pmid=21296978,
            mhc_class="II",
            mhc_restriction="H2-AA*b/AB*b",
            cell_name="dendritic cell",
            assay_comments=(
                "The epitope was eluted from dendritic cells pulsed with live elemental "
                "bodies of Chlamydia muridarum."
            ),
        ),
        _obs_row(
            peptide="CMUR_DEAD",
            pmid=21296978,
            mhc_class="II",
            mhc_restriction="H2-AA*b/AB*b",
            cell_name="dendritic cell",
            assay_comments=(
                "The epitope was eluted from dendritic cells pulsed with dead elemental "
                "bodies of Chlamydia muridarum."
            ),
        ),
        # 21913724: B-cell-only, DC-only, and shared B-cell+DC (including IEDB typo)
        _obs_row(
            peptide="BOZ_BCELL",
            pmid=21913724,
            cell_name="B cell",
            source_tissue="spleen",
            antigen_processing_comments=(
                "Mice were injected with B16 Flt3L melanoma cells in order to expand the "
                "number of dendritic cells in vivo."
            ),
        ),
        _obs_row(
            peptide="BOZ_DC",
            pmid=21913724,
            cell_name="dendritic cell",
            source_tissue="spleen",
            antigen_processing_comments=(
                "Mice were injected with B16 Flt3L melanoma cells in order to expand the "
                "number of dendritic cells in vivo."
            ),
        ),
        _obs_row(
            peptide="BOZ_SHARED",
            pmid=21913724,
            cell_name="dendritic cell",
            source_tissue="spleen",
            antigen_processing_comments=(
                "Mice were injected with B16 Flt3L melanoma cells in order to expand the "
                "number of dendritic cells in vivo."
            ),
            assay_comments=(
                "The epitope was eluted from H2-IAd-expressing B cells and dendtritic cells."
            ),
        ),
        # 27550523: 4 lines + conjunctive shared + disjunctive 'or' + blank comment
        _obs_row(
            peptide="MAL_1363",
            pmid=27550523,
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-DR",
            cell_name="fibroblast",
            disease="skin melanoma",
            assay_comments="The epitope was eluted from melanoma cell line 1363mel (HLA-DRB1*0101).",
        ),
        _obs_row(
            peptide="MAL_2048EBV",
            pmid=27550523,
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-DR",
            cell_name="B cell",
            assay_comments=(
                "The epitope was eluted from the 2048EBV cell line "
                "(HLA-DRB1*0101, -DRB1*0404, and -DRB4*0103)."
            ),
        ),
        _obs_row(
            peptide="MAL_SHARED_AND",
            pmid=27550523,
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-DR",
            cell_name="fibroblast",
            disease="skin melanoma",
            assay_comments=(
                "The epitope was eluted from melanoma cell line 2048 mel "
                "(HLA-DRB1*0101, -DRB1*0404, and -DRB4*0103) and 2048EBV."
            ),
        ),
        _obs_row(
            peptide="MAL_DISJ_OR",
            pmid=27550523,
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-DR",
            cell_name="fibroblast",
            disease="skin melanoma",
            assay_comments=(
                "The epitope was eluted from melanoma cell lines 1363mel (HLA-DRB1*0101)  "
                "or 2048 mel (HLA-DRB1*0101, -DRB1*0404, and -DRB4*0103)."
            ),
        ),
        # 28159928: primary AML/CLL/CML PBMC vs pooled MM BMNC + cell lines
        _obs_row(
            peptide="BACK_AML",
            pmid=28159928,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-A*02:01",
            cell_name="PBMC",
            source_tissue="blood",
            disease="acute myeloid leukemia",
        ),
        _obs_row(
            peptide="BACK_MM",
            pmid=28159928,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-A*02:01",
            cell_name="PBMC",
            source_tissue="blood",
            disease="multiple myeloma",
            antigen_processing_comments=(
                "Cells were isolated from 4 patients with multiple myeloma and one Myeloma cell line."
            ),
        ),
        # 28314751: primary leukemia vs normal spleen vs pooled spleen/tonsil/JY
        _obs_row(
            peptide="OGL_LEUK",
            pmid=28314751,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-B*07:02",
            cell_name="B cell",
            source_tissue="blood",
            disease="acute lymphoblastic leukemia",
            antigen_processing_comments=(
                "Circulating tumor cells were taken from a patient with B-cell acute "
                "lymphoblastic leukemia."
            ),
        ),
        _obs_row(
            peptide="OGL_SPLEEN",
            pmid=28314751,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-B*07:02",
            cell_name="other",
            source_tissue="spleen",
            disease="healthy",
            antigen_processing_comments="The cells used were taken from normal spleen.",
        ),
        _obs_row(
            peptide="OGL_JY_MIX",
            pmid=28314751,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-B*07:02",
            cell_name="other",
            source_tissue="spleen",
            disease="healthy",
            antigen_processing_comments=(
                "The cells used were taken from normal spleen and tonsil from healthy "
                "individuals and the well-characterized EBV transformed B cell line JY "
                "created from a healthy donor (ECACC-94022533)."
            ),
        ),
        # 34880863: cultured BMDC vs BMDM with heat-killed H. capsulatum
        _obs_row(
            peptide="HCAP_DC",
            pmid=34880863,
            mhc_class="II",
            mhc_restriction="H2 class II",
            cell_name="dendritic cell",
            source_tissue="bone marrow",
        ),
        _obs_row(
            peptide="HCAP_MAC",
            pmid=34880863,
            mhc_class="II",
            mhc_restriction="H2 class II",
            cell_name="macrophage",
            source_tissue="bone marrow",
        ),
    ]

    df = pd.DataFrame(rows)
    out = _run_both_paths(df).set_index("peptide")

    assert out.loc["EQYKFYSL", "condition_id"] == "pmid_9064319_kbm8_thymus"
    assert out.loc["EQYKFYSL", "condition_status"] == "mixed"
    assert out.loc["EQYKFYSL", "condition_material"] == ""
    assert out.loc["EQYKFYSV", "condition_id"] == "pmid_9064319_t2_kbm3"
    assert out.loc["EQYKFYSV", "condition_stimulation"] == "ConA"
    assert out.loc["EQYKFYSV", "condition_background"] == ""

    assert out.loc["LIPID_M", "condition_id"] == "pmid_14722359_mouse_cd1d_lipid"
    assert out.loc["LIPID_H", "condition_id"] == "pmid_14722359_human_cd1d_lipid"

    assert out.loc["CMUR_LIVE", "condition_id"] == "pmid_21296978_b6_bmdc_live_cmur"
    assert out.loc["CMUR_LIVE", "condition_material"] == "cultured"
    assert out.loc["CMUR_DEAD", "condition_id"] == "pmid_21296978_b6_bmdc_dead_cmur"
    assert out.loc["CMUR_DEAD", "condition_status"] == "partial"

    assert out.loc["BOZ_BCELL", "condition_id"] == "pmid_21913724_splenic_bcell_iad"
    assert out.loc["BOZ_DC", "condition_id"] == "pmid_21913724_splenic_dc_iad"
    assert out.loc["BOZ_SHARED", "condition_id"] == ""
    assert out.loc["BOZ_SHARED", "sample_attribution"] == "pmid_ambiguous"
    assert out.loc["BOZ_SHARED", "supported_condition_ids"] == (
        "pmid_21913724_splenic_bcell_iad;pmid_21913724_splenic_dc_iad"
    )
    assert out.loc["BOZ_SHARED", "condition_stimulation"] == "Flt3L in vivo expansion;PolyIC"

    assert out.loc["MAL_1363", "condition_id"] == "pmid_27550523_1363mel_dr"
    assert out.loc["MAL_2048EBV", "condition_id"] == "pmid_27550523_2048ebv_dr"
    assert out.loc["MAL_SHARED_AND", "condition_id"] == ""
    assert out.loc["MAL_SHARED_AND", "supported_condition_ids"] == (
        "pmid_27550523_2048ebv_dr;pmid_27550523_2048mel_dr"
    )
    assert out.loc["MAL_DISJ_OR", "condition_id"] == ""
    assert out.loc["MAL_DISJ_OR", "supported_condition_ids"] == ""

    assert out.loc["BACK_AML", "condition_id"] == "backert_2017_hematologic_pbmcs"
    assert out.loc["BACK_AML", "condition_material"] == "direct_ex_vivo"
    assert out.loc["BACK_MM", "condition_id"] == "backert_2017_mm_bmnc_and_lines"
    assert out.loc["BACK_MM", "condition_status"] == "mixed"
    assert out.loc["BACK_MM", "condition_material"] == ""

    assert out.loc["OGL_LEUK", "condition_id"] == "pmid_28314751_leukemia_b0702"
    assert out.loc["OGL_LEUK", "condition_material"] == "direct_ex_vivo"
    assert out.loc["OGL_SPLEEN", "condition_id"] == "pmid_28314751_healthy_spleen_b0702"
    assert out.loc["OGL_SPLEEN", "condition_material"] == "direct_ex_vivo"
    assert out.loc["OGL_JY_MIX", "condition_id"] == "pmid_28314751_healthy_spleen_tonsil_jy_b0702"
    assert out.loc["OGL_JY_MIX", "condition_status"] == "mixed"
    assert out.loc["OGL_JY_MIX", "condition_material"] == ""

    assert out.loc["HCAP_DC", "condition_id"] == "pmid_34880863_b6_bmdc_hcaps"
    assert out.loc["HCAP_MAC", "condition_id"] == "pmid_34880863_b6_bmdm_hcaps"
    assert out.loc["HCAP_DC", "condition_material"] == "cultured"
    assert out.loc["HCAP_MAC", "condition_infection"] == ""

    # build_samples_table() succeeds cleanly across all reconciled sample groups
    built = build_samples_table(df)
    assert not built.empty
    assert set(built["pmid"].astype(int)) == {
        9064319,
        14722359,
        21296978,
        21913724,
        27550523,
        28159928,
        28314751,
        34880863,
    }
