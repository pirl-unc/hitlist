"""Regression tests for #1198 Slice A multi-arm MS exposure curation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from hitlist.aggregate import attribute_peptides, summarize_peptide_attribution
from hitlist.bundle_tables import _compute_sample_ids_with_patterns
from hitlist.curation import load_pmid_overrides, parse_elution_condition_spec
from hitlist.export import StatementMap, generate_observations_table
from hitlist.perturbation_schema import (
    OBSERVATION_ARM_LINKAGE_COLUMNS,
    attach_observation_arm_linkage_from_patterns,
)
from hitlist.supplement import load_supplementary_manifest, scan_supplementary

_DATA_DIR = Path(__file__).resolve().parent.parent / "hitlist" / "data"


def _attach_linkage(df: pd.DataFrame) -> pd.DataFrame:
    """Run the real builder.py attribution + observation-level arm-linkage pipeline."""
    out = df.copy()
    sample_ids, _cond_series, patterns_df, pattern_codes = _compute_sample_ids_with_patterns(out)
    out["sample_id"] = sample_ids
    return attach_observation_arm_linkage_from_patterns(out, patterns_df, pattern_codes)


def _base_obs_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "peptide": "SIINFEKLAA",
        "pmid": 0,
        "cell_name": "",
        "source_tissue": "",
        "disease": "",
        "mhc_restriction": "",
        "mhc_class": "I",
        "mhc_species": "Homo sapiens",
        "is_monoallelic": False,
        "is_binding_assay": False,
        "qualitative_measurement": "Positive",
        "source": "iedb",
        "restriction_evidence": "reported",
        "assay_comments": "",
        "antigen_processing_comments": "",
        "attributed_sample_label": "",
    }
    row.update(overrides)
    return row


def test_parse_elution_condition_spec_detected_groups_and_statement_map_suffix() -> None:
    """parse_elution_condition_spec supports detected_groups; StatementMap supports suffix."""
    # Plain list form
    det, not_det, grps = parse_elution_condition_spec(
        ["arm_a", "arm_b"], pmid=12345, allowed_condition_ids={"arm_a", "arm_b", "arm_c"}
    )
    assert det == ["arm_a", "arm_b"]
    assert not_det == []
    assert grps == {}

    # detected_groups form
    det2, not_det2, grps2 = parse_elution_condition_spec(
        {
            "detected_groups": {"wt": ["wt_1", "wt_2"], "ko": ["ko_1"]},
            "not_detected": ["other_1"],
        },
        pmid=12345,
        allowed_condition_ids={"wt_1", "wt_2", "ko_1", "other_1"},
    )
    assert det2 == ["wt_1", "wt_2", "ko_1"]
    assert not_det2 == ["other_1"]
    assert grps2 == {"wt": ["wt_1", "wt_2"], "ko": ["ko_1"]}

    # Validation errors
    with pytest.raises(ValueError, match="exactly one of 'detected' or 'detected_groups'"):
        parse_elution_condition_spec(
            {"detected": ["wt_1"], "detected_groups": {"wt": ["wt_1"]}}, pmid=12345
        )
    with pytest.raises(ValueError, match="disjoint"):
        parse_elution_condition_spec(
            {"detected_groups": {"wt": ["wt_1"]}, "not_detected": ["wt_1"]}, pmid=12345
        )
    with pytest.raises(ValueError, match="nonempty mapping"):
        parse_elution_condition_spec({"detected_groups": {}}, pmid=12345)
    with pytest.raises(ValueError, match="nonempty, stripped text"):
        parse_elution_condition_spec({"detected_groups": {" wt ": ["wt_1"]}}, pmid=12345)

    # StatementMap prefix + suffix token slicing
    smap = StatementMap(
        targets={},
        arm_classes={"a_dac": frozenset({"I"}), "a_wt": frozenset({"I"})},
        token_prefix="condition=",
        token_suffix="; prm=",
        token_separator=";",
        token_map={"DAC_5aza": ["a_dac"], "untreated": ["a_wt"]},
    )
    assert smap.allowed("noncHLAp; condition=DAC_5aza; prm=True") == ["a_dac"]
    assert smap.allowed("noncHLAp; condition=DAC_5aza;untreated; prm=False") == ["a_dac", "a_wt"]
    assert smap.allowed("noncHLAp; condition=DAC_5aza") is None
    assert smap.allowed("noncHLAp; condition=; prm=True") is None


def test_chong_2020_dac_supplement_and_iedb_exposure_linkage(tmp_path: Path) -> None:
    """PMID 32157095: exact 62 DAC-only / 62 untreated / 103 shared + 4 Class-II excluded."""
    entries = [
        e for e in load_supplementary_manifest() if e["file"] == "chong_2020_noncanonical.csv.gz"
    ]
    assert len(entries) == 1
    shutil.copy2(_DATA_DIR / "supplementary" / entries[0]["file"], tmp_path / entries[0]["file"])
    supp_df = scan_supplementary(entries=entries, directory=tmp_path, allow_download=False)
    assert len(supp_df) == 575

    # Add one synthetic IEDB Class-I row for 0D5P (no treatment comment) to verify it is NOT
    # falsely treated as baseline unperturbed_control once 0D5P has both untreated and DAC arms.
    iedb_0d5p = pd.DataFrame(
        [
            _base_obs_row(
                peptide="ALAKAAAAV",
                pmid=32157095,
                cell_name="0D5P",
                source_tissue="Skin",
                disease="melanoma",
                mhc_restriction="HLA-A*01:01",
                mhc_class="I",
                source="iedb",
                assay_comments="",
            )
        ]
    )
    combined = pd.concat([supp_df, iedb_0d5p], ignore_index=True)
    linked = _attach_linkage(combined)
    assert len(linked) == len(combined)
    for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
        assert col in linked.columns

    supp_linked = linked.iloc[: len(supp_df)]
    dac_lines = supp_linked[supp_linked["cell_name"].isin(["0D5P", "0MM745", "0NVC"])]
    assert len(dac_lines) == 227

    dac_only = dac_lines[
        dac_lines["arm_id"].isin(["0d5p_melanoma_dac", "0mm745_melanoma_dac", "0nvc_melanoma_dac"])
    ]
    untreated_only = dac_lines[
        dac_lines["arm_id"].isin(["0d5p_melanoma", "0mm745_melanoma", "0nvc_melanoma"])
    ]
    shared = dac_lines[dac_lines["arm_condition_linkage"].eq("shared_multi_arm")]

    assert len(dac_only) == 62
    assert dac_only["arm_condition_linkage"].eq("direct_sample_condition").all()
    assert dac_only["intervention_type"].eq("small_molecule_drug").all()
    assert (~dac_only["is_control_arm"].astype(bool)).all()

    assert len(untreated_only) == 62
    assert untreated_only["arm_condition_linkage"].eq("direct_sample_condition").all()
    assert untreated_only["intervention_type"].eq("unperturbed_control").all()
    assert untreated_only["is_control_arm"].astype(bool).all()
    assert untreated_only["control_role"].eq("untreated").all()

    assert len(shared) == 103
    assert shared["arm_id"].isna().all()
    assert shared["condition_id"].isna().all()
    assert shared["intervention_type"].eq("").all()
    assert shared["intervention_types"].eq("small_molecule_drug;unperturbed_control").all()
    assert (~shared["is_control_arm"].astype(bool)).all()
    expected_pairs = {
        "0d5p_melanoma;0d5p_melanoma_dac",
        "0mm745_melanoma;0mm745_melanoma_dac",
        "0nvc_melanoma;0nvc_melanoma_dac",
    }
    assert shared["supported_condition_ids"].isin(expected_pairs).all()

    # All 4 Class-II rows in the supplement must NOT attach to Class-I-only curated arms.
    cls2 = supp_linked[supp_linked["mhc_class"].eq("II")]
    assert len(cls2) == 4
    assert cls2["arm_id"].isna().all()
    assert cls2["condition_id"].isna().all()
    assert cls2["supported_condition_ids"].eq("").all()
    assert (~cls2["is_control_arm"].astype(bool)).all()

    # IEDB 0D5P Class-I row without treatment comment must remain multi_arm_ambiguous, never baseline.
    iedb_row = linked.iloc[-1]
    assert pd.isna(iedb_row["arm_id"])
    assert pd.isna(iedb_row["condition_id"])
    assert iedb_row["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert not bool(iedb_row["is_control_arm"])


def test_shraibman_2016_dac_iedb_vs_systemhc_separation() -> None:
    """PMID 27412690: all 3 GBM lines resolve DAC/untreated/shared; SysteMHC stays separate."""
    c_dac = "The epitope was eluted from Decitabine-treated cells."
    c_unt = "The epitope was eluted from untreated cells."
    c_both = (
        "The epitope was eluted from untreated cells. "
        "The epitope was eluted from Decitabine-treated cells."
    )
    cases = [
        (
            "U-87MG cell (epithelial cell)",
            "HLA-A*02:01",
            "u_87_mg_gbm_untreated",
            "u_87_mg_dac_gbm_decitabine",
        ),
        (
            "T98G cell (epithelial cell)",
            "HLA-A*02:01",
            "t98g_gbm_untreated",
            "t98g_dac_gbm_decitabine",
        ),
        (
            "LNT-229",
            "HLA-A*03:01",
            "lnt_229_gbm_untreated",
            "lnt_229_dac_gbm_decitabine",
        ),
    ]
    rows: list[dict[str, object]] = []
    for idx, (cell_name, allele, _unt_id, _dac_id) in enumerate(cases):
        for j, comment in enumerate([c_dac, c_unt, c_both]):
            rows.append(
                _base_obs_row(
                    peptide=f"GLV{idx}{j}AAAAV",
                    pmid=27412690,
                    cell_name=cell_name,
                    source_tissue="Brain",
                    disease="glioblastoma",
                    mhc_restriction=allele,
                    mhc_class="I",
                    assay_comments=comment,
                )
            )
    # SysteMHC Atlas (SYSMHC00007) row with blank assay_comments must remain separate
    rows.append(
        _base_obs_row(
            peptide="SYSMHCPEPV",
            pmid=27412690,
            cell_name="U-87MG cell (epithelial cell)",
            source_tissue="Brain",
            disease="glioblastoma",
            mhc_restriction="HLA-A*02:01",
            mhc_class="I",
            source="systemhc_atlas",
            assay_comments="",
        )
    )

    linked = _attach_linkage(pd.DataFrame(rows))
    assert len(linked) == 10

    for idx, (_cell_name, _allele, unt_id, dac_id) in enumerate(cases):
        base = idx * 3
        # DAC-only
        r_dac = linked.iloc[base]
        assert r_dac["arm_id"] == dac_id
        assert r_dac["arm_condition_linkage"] == "direct_sample_condition"
        assert r_dac["intervention_type"] == "small_molecule_drug"
        assert not bool(r_dac["is_control_arm"])

        # Untreated-only
        r_unt = linked.iloc[base + 1]
        assert r_unt["arm_id"] == unt_id
        assert r_unt["arm_condition_linkage"] == "direct_sample_condition"
        assert r_unt["intervention_type"] == "unperturbed_control"
        assert bool(r_unt["is_control_arm"])
        assert r_unt["control_role"] == "untreated"

        # Shared DAC + untreated
        r_both = linked.iloc[base + 2]
        assert pd.isna(r_both["arm_id"])
        assert pd.isna(r_both["condition_id"])
        assert r_both["supported_condition_ids"] == ";".join(sorted([unt_id, dac_id]))
        assert r_both["arm_condition_linkage"] == "shared_multi_arm"
        assert r_both["intervention_type"] == ""
        assert r_both["intervention_types"] == "small_molecule_drug;unperturbed_control"
        assert not bool(r_both["is_control_arm"])

    # SysteMHC Atlas row stays separate and unattributed
    r_sys = linked.iloc[9]
    assert pd.isna(r_sys["arm_id"])
    assert r_sys["supported_condition_ids"] == ""
    assert r_sys["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert not bool(r_sys["is_control_arm"])


def test_norcross_2012_abacavir_exclusive_vs_disjunctive(monkeypatch: pytest.MonkeyPatch) -> None:
    """PMID 22617051: abacavir-exclusive vs disjunctive 'untreated or treated'."""
    c_abac = (
        "The epitope was eluted from soluble HLA-B*57:01 expressed in 721.221 cells treated "
        "with abacavir. The epitope was not eluted from cells before abacavir treatment."
    )
    c_disj = (
        "The epitope was eluted from soluble HLA-B*57:01 expressed in 721.221 cells "
        "untreated or treated with abacavir."
    )
    df = pd.DataFrame(
        [
            _base_obs_row(
                peptide="KTFKPFKIV",
                pmid=22617051,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=c_abac,
            ),
            _base_obs_row(
                peptide="KTFKPFKIW",
                pmid=22617051,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=c_disj,
            ),
        ]
    )
    linked = _attach_linkage(df)
    assert len(linked) == 2

    # Abacavir-exclusive row
    r_abac = linked.iloc[0]
    assert r_abac["arm_id"] == "s721_221_hla_b_57_01_abacavir"
    assert r_abac["arm_condition_linkage"] == "direct_sample_condition"
    assert r_abac["intervention_type"] == "small_molecule_drug"
    assert not bool(r_abac["is_control_arm"])

    # Disjunctive row stays honestly multi_arm_ambiguous, never shared or baseline
    r_disj = linked.iloc[1]
    assert pd.isna(r_disj["arm_id"])
    assert r_disj["supported_condition_ids"] == ""
    assert r_disj["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert not bool(r_disj["is_control_arm"])

    # Verify explicit not_detected propagation via generate_observations_table
    monkeypatch.setattr("hitlist.observations.load_observations", lambda **kwargs: df.copy())
    exported = generate_observations_table(exclude_non_peptide_ligand=False)
    assert exported.iloc[0]["excluded_condition_ids"] == "s721_221_hla_b_57_01_untreated"
    assert exported.iloc[1]["excluded_condition_ids"] == ""


def test_ostrov_2012_abacavir_typo_and_assay_1958183() -> None:
    """PMID 22645359: untreated, typo 'untreared', assay 1958183 'untreated', and shared."""
    prefix = "The epitope was eluted from HLA-B*57:01 single allele-transfected 721.221 cells. "
    df = pd.DataFrame(
        [
            _base_obs_row(
                peptide="KAAKAAAAW",
                pmid=22645359,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=prefix
                + "The epitope was eluted from cells not treated with abacavir.",
            ),
            _base_obs_row(
                peptide="KAAKAAAAV",
                pmid=22645359,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=prefix
                + "The epitope was eluted from cells treated with abacavir, but not from untreared cells.",
            ),
            _base_obs_row(
                peptide="KAAKAAAAI",
                pmid=22645359,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=prefix
                + "The epitope was eluted from cells treated with abacavir, but not from untreated cells.",
            ),
            _base_obs_row(
                peptide="KAAKAAAAF",
                pmid=22645359,
                cell_name="721.221",
                mhc_restriction="HLA-B*57:01",
                assay_comments=prefix
                + "The epitope was eluted from cells with or without abacavir treatment.",
            ),
        ]
    )
    linked = _attach_linkage(df)
    assert len(linked) == 4

    assert linked.iloc[0]["arm_id"] == "blcl_hla_b_57_01_untreated"
    assert bool(linked.iloc[0]["is_control_arm"])

    # Both the 252-row 'untreared' typo and verbatim assay 1958183 'untreated' resolve to abacavir
    for idx in (1, 2):
        assert linked.iloc[idx]["arm_id"] == "blcl_hla_b_57_01_abacavir"
        assert linked.iloc[idx]["intervention_type"] == "small_molecule_drug"
        assert not bool(linked.iloc[idx]["is_control_arm"])

    # Shared row preserves both memberships with blank scalar arm_id and 0 row multiplication
    assert pd.isna(linked.iloc[3]["arm_id"])
    assert (
        linked.iloc[3]["supported_condition_ids"]
        == "blcl_hla_b_57_01_abacavir;blcl_hla_b_57_01_untreated"
    )
    assert linked.iloc[3]["arm_condition_linkage"] == "shared_multi_arm"
    assert not bool(linked.iloc[3]["is_control_arm"])


def test_vomund_2013_ifng_and_tissue_scope_separation() -> None:
    """PMID 22872234: NIT-1 +/- IFN-gamma vs primary NOD spleen/thymus stay scope-distinct."""
    df = pd.DataFrame(
        [
            _base_obs_row(
                peptide="SYFPEITHI",
                pmid=22872234,
                cell_name="Other",
                mhc_restriction="H2-K*d",
                mhc_species="Mus musculus",
                assay_comments=(
                    "The epitope was elutred from untreated NIT-1 cells, but not from NIT-1 cells "
                    "treated with IFN-y, or from spleen or thymus cells from NOD mice."
                ),
            ),
            _base_obs_row(
                peptide="SYFPEITHV",
                pmid=22872234,
                cell_name="Other",
                mhc_restriction="H2-D*b",
                mhc_species="Mus musculus",
                assay_comments=(
                    "The epitope was eluted from NIT-1 cells treated with IFN-y, but not from "
                    "untreated NIT-1 cells or spleen or thymus cells from NOD mice."
                ),
            ),
            _base_obs_row(
                peptide="SYFPEITHL",
                pmid=22872234,
                cell_name="Other",
                mhc_restriction="H2-K*d",
                mhc_species="Mus musculus",
                assay_comments=(
                    "The epitope was eluted from NIT-1 cells treated with IFN-y, as well as "
                    "spleen cells from NOD mice. The epitope was not eluted from untreated NIT-1 "
                    "cells or thymus cells from NOD mice."
                ),
            ),
            _base_obs_row(
                peptide="SYFPEITHM",
                pmid=22872234,
                cell_name="Other",
                mhc_restriction="H2-K*d",
                mhc_species="Mus musculus",
                assay_comments=(
                    "The epitope was eluted from untreated NIT-1 cells and  NIT-1 cells treated "
                    "with IFN-y, as well as spleen and thymus cells from NOD mice."
                ),
            ),
        ]
    )
    linked = _attach_linkage(df)
    assert len(linked) == 4

    assert linked.iloc[0]["arm_id"] == "nit1_untreated"
    assert linked.iloc[0]["intervention_type"] == "unperturbed_control"
    assert bool(linked.iloc[0]["is_control_arm"])

    assert linked.iloc[1]["arm_id"] == "nit1_ifng"
    assert linked.iloc[1]["intervention_type"] == "cytokine"
    assert not bool(linked.iloc[1]["is_control_arm"])

    assert pd.isna(linked.iloc[2]["arm_id"])
    assert linked.iloc[2]["supported_condition_ids"] == "nit1_ifng;nod_spleen"
    assert linked.iloc[2]["arm_condition_linkage"] == "shared_multi_arm"
    assert linked.iloc[2]["intervention_types"] == "cytokine;unperturbed_control"
    assert not bool(linked.iloc[2]["is_control_arm"])

    assert pd.isna(linked.iloc[3]["arm_id"])
    assert (
        linked.iloc[3]["supported_condition_ids"]
        == "nit1_ifng;nit1_untreated;nod_spleen;nod_thymus"
    )
    assert linked.iloc[3]["arm_condition_linkage"] == "shared_multi_arm"
    assert not bool(linked.iloc[3]["is_control_arm"])


def test_lorente_2019_detected_groups_and_2020_positive_control() -> None:
    """PMID 31530632 keeps all 5 clones & unknown clone identity; PMID 32265295 positive control."""
    # Confirm all 5 curated #452 clone arms remain intact
    entry_2019 = load_pmid_overrides()[31530632]
    assert {a["condition_id"] for a in entry_2019["ms_samples"]} == {
        "c1r_hla_b_40_02_wt",
        "c1r_hla_b_40_02_wt1",
        "c1r_hla_b_40_02_wt2",
        "c1r_hla_b_40_02_erap2_ko1",
        "c1r_hla_b_40_02_erap2_ko3",
    }

    common_2019 = (
        "The HLA-B*40:02 peptidomes from wild-type and ERAP2-KO cells were compared in order to "
        "study the effects of ERAP2 depletion. This peptide was identified "
    )
    df_2019 = pd.DataFrame(
        [
            _base_obs_row(
                peptide="REAAAAAAA",
                pmid=31530632,
                cell_name="C1R cells-B cell",
                source_tissue="Lymphoid",
                mhc_restriction="HLA-B*40:02",
                assay_comments=common_2019 + "in the wild-type cells only.",
            ),
            _base_obs_row(
                peptide="RECCCCCCC",
                pmid=31530632,
                cell_name="C1R cells-B cell",
                source_tissue="Lymphoid",
                mhc_restriction="HLA-B*40:02",
                assay_comments=common_2019 + "in the ERAP2-KO cells only.",
            ),
            _base_obs_row(
                peptide="REDDDDDDD",
                pmid=31530632,
                cell_name="C1R cells-B cell",
                source_tissue="Lymphoid",
                mhc_restriction="HLA-B*40:02",
                assay_comments=common_2019 + "in both cells.",
            ),
        ]
    )
    linked_2019 = _attach_linkage(df_2019)
    assert len(linked_2019) == 3
    # Unknown clone identity is preserved on every row (scalar arm_id stays Arrow-null)
    assert linked_2019["arm_id"].isna().all()
    assert linked_2019["condition_id"].isna().all()

    # WT-only group
    assert linked_2019.iloc[0]["supported_condition_ids"] == "group:c1r_hla_b_40_02_wt"
    assert linked_2019.iloc[0]["arm_condition_linkage"] == "homogeneous_multi_arm"
    assert linked_2019.iloc[0]["intervention_type"] == "unperturbed_control"
    assert bool(linked_2019.iloc[0]["is_control_arm"])

    # KO-only group
    assert linked_2019.iloc[1]["supported_condition_ids"] == "group:c1r_hla_b_40_02_erap2_ko"
    assert linked_2019.iloc[1]["arm_condition_linkage"] == "homogeneous_multi_arm"
    assert linked_2019.iloc[1]["intervention_type"] == "knockout"
    assert not bool(linked_2019.iloc[1]["is_control_arm"])

    # Shared WT + KO groups
    assert (
        linked_2019.iloc[2]["supported_condition_ids"]
        == "group:c1r_hla_b_40_02_erap2_ko;group:c1r_hla_b_40_02_wt"
    )
    assert linked_2019.iloc[2]["arm_condition_linkage"] == "shared_multi_arm"
    assert linked_2019.iloc[2]["intervention_type"] == ""
    assert linked_2019.iloc[2]["intervention_types"] == "knockout;unperturbed_control"
    assert not bool(linked_2019.iloc[2]["is_control_arm"])

    # Positive control: Lorente 2020 (PMID 32265295, 2 exact arms)
    df_2020 = pd.DataFrame(
        [
            _base_obs_row(
                peptide="RRAAAAAAA",
                pmid=32265295,
                cell_name="B27-C1R",
                mhc_restriction="HLA-B*27:05",
                assay_comments=(
                    "The epitope was eluted from B27-C1R cells, but not from mutant C1R cells "
                    "missing ERAP2 exons 5 and 6."
                ),
            ),
            _base_obs_row(
                peptide="RRCCCCCCC",
                pmid=32265295,
                cell_name="B27-C1R",
                mhc_restriction="HLA-B*27:05",
                assay_comments=(
                    "The epitope was eluted only from mutant C1R cells with ERAP2 exons 5 and 6 "
                    "deleted."
                ),
            ),
            _base_obs_row(
                peptide="RRDDDDDDD",
                pmid=32265295,
                cell_name="B27-C1R",
                mhc_restriction="HLA-B*27:05",
                assay_comments=(
                    "The epitope was eluted from B27-C1R cells and mutant B27-C1R cells missing "
                    "ERAP2 exons 5 and 6."
                ),
            ),
        ]
    )
    linked_2020 = _attach_linkage(df_2020)
    assert len(linked_2020) == 3
    assert linked_2020.iloc[0]["arm_id"] == "b27_c1r_wt"
    assert bool(linked_2020.iloc[0]["is_control_arm"])
    assert linked_2020.iloc[1]["arm_id"] == "b27_c1r_erap2_ko"
    assert linked_2020.iloc[1]["intervention_type"] == "knockout"
    assert not bool(linked_2020.iloc[1]["is_control_arm"])
    assert pd.isna(linked_2020.iloc[2]["arm_id"])
    assert linked_2020.iloc[2]["supported_condition_ids"] == "b27_c1r_erap2_ko;b27_c1r_wt"
    assert linked_2020.iloc[2]["arm_condition_linkage"] == "shared_multi_arm"


def test_valenzano_2025_cross_presentation_and_shared_memberships() -> None:
    """PMID 40505327: cross_presentation (not condition_infection) + class-matched shared arms."""
    entry = load_pmid_overrides()[40505327]
    for arm in entry["ms_samples"]:
        assert not arm.get("condition_infection")
        if "babesia" in arm["condition_id"]:
            assert arm["condition_antigen_exposure"] == "cross_presentation"

    c_uninf = "The epitope was eluted from uninfected macrophages."
    c_exp = "The epitope was eluted from B.bovis-infected macrophages."
    c_both = "The epitope was eluted from uninfected macrophages and B.bovis-infected macrophages."

    df = pd.DataFrame(
        [
            # Class I: control, exposed, shared
            _base_obs_row(
                peptide="ALAAAAAAA",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class I",
                mhc_class="I",
                mhc_species="Bos taurus",
                assay_comments=c_uninf,
            ),
            _base_obs_row(
                peptide="ALCCCCCCC",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class I",
                mhc_class="I",
                mhc_species="Bos taurus",
                assay_comments=c_exp,
            ),
            _base_obs_row(
                peptide="ALDDDDDDD",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class I",
                mhc_class="I",
                mhc_species="Bos taurus",
                assay_comments=c_both,
            ),
            # Class II: exposed, shared, blank-comment ambiguous
            _base_obs_row(
                peptide="ALEEEEEEEEEEEEE",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class II",
                mhc_class="II",
                mhc_species="Bos taurus",
                assay_comments=c_exp,
            ),
            _base_obs_row(
                peptide="ALFFFFFFFFFFFFF",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class II",
                mhc_class="II",
                mhc_species="Bos taurus",
                assay_comments=c_both,
            ),
            _base_obs_row(
                peptide="ALGGGGGGGGGGGGG",
                pmid=40505327,
                cell_name="Macrophage",
                mhc_restriction="BoLA class II",
                mhc_class="II",
                mhc_species="Bos taurus",
                assay_comments="",
            ),
        ]
    )
    linked = _attach_linkage(df)
    assert len(linked) == 6

    # Class I control
    assert linked.iloc[0]["arm_id"] == "valenzano_2025_bovine_mac_uninfected_class1"
    assert linked.iloc[0]["intervention_type"] == "unperturbed_control"
    assert bool(linked.iloc[0]["is_control_arm"])

    # Class I exposed -> antigen_exposure (NOT infection)
    assert linked.iloc[1]["arm_id"] == "valenzano_2025_bovine_mac_babesia_class1"
    assert linked.iloc[1]["intervention_type"] == "antigen_exposure"
    assert not bool(linked.iloc[1]["is_control_arm"])

    # Class I shared -> exact class1 pair only
    assert pd.isna(linked.iloc[2]["arm_id"])
    assert (
        linked.iloc[2]["supported_condition_ids"]
        == "valenzano_2025_bovine_mac_babesia_class1;valenzano_2025_bovine_mac_uninfected_class1"
    )
    assert linked.iloc[2]["arm_condition_linkage"] == "shared_multi_arm"
    assert linked.iloc[2]["intervention_types"] == "antigen_exposure;unperturbed_control"
    assert not bool(linked.iloc[2]["is_control_arm"])

    # Class II exposed
    assert linked.iloc[3]["arm_id"] == "valenzano_2025_bovine_mac_babesia_class2"
    assert linked.iloc[3]["intervention_type"] == "antigen_exposure"

    # Class II shared -> exact class2 pair only
    assert pd.isna(linked.iloc[4]["arm_id"])
    assert (
        linked.iloc[4]["supported_condition_ids"]
        == "valenzano_2025_bovine_mac_babesia_class2;valenzano_2025_bovine_mac_uninfected_class2"
    )
    assert linked.iloc[4]["arm_condition_linkage"] == "shared_multi_arm"

    # Class II blank-comment stays honestly multi_arm_ambiguous
    assert pd.isna(linked.iloc[5]["arm_id"])
    assert linked.iloc[5]["supported_condition_ids"] == ""
    assert linked.iloc[5]["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert not bool(linked.iloc[5]["is_control_arm"])


def test_attribute_peptides_propagates_slice_a_shared_and_treated_exposure() -> None:
    """Tsarina downstream contract: attribute_peptides preserves native Slice A linkage columns."""
    df = pd.DataFrame(
        [
            _base_obs_row(
                peptide="CTAEXPOSV",
                pmid=27412690,
                cell_name="T98G cell (epithelial cell)",
                source_tissue="Brain",
                disease="glioblastoma",
                mhc_restriction="HLA-A*02:01",
                assay_comments="The epitope was eluted from Decitabine-treated cells.",
            ),
            _base_obs_row(
                peptide="CTASHAREV",
                pmid=27412690,
                cell_name="T98G cell (epithelial cell)",
                source_tissue="Brain",
                disease="glioblastoma",
                mhc_restriction="HLA-A*02:01",
                assay_comments=(
                    "The epitope was eluted from untreated cells. "
                    "The epitope was eluted from Decitabine-treated cells."
                ),
            ),
            _base_obs_row(
                peptide="CTACTRLV",
                pmid=27412690,
                cell_name="T98G cell (epithelial cell)",
                source_tissue="Brain",
                disease="glioblastoma",
                mhc_restriction="HLA-A*02:01",
                assay_comments="The epitope was eluted from untreated cells.",
            ),
            # Second GBM cell line in the same study so cell_name varies as in the corpus
            _base_obs_row(
                peptide="OTHERLINEV",
                pmid=27412690,
                cell_name="U-87MG cell (epithelial cell)",
                source_tissue="Brain",
                disease="glioblastoma",
                mhc_restriction="HLA-A*02:01",
                assay_comments="The epitope was eluted from untreated cells.",
            ),
        ]
    )
    linked = _attach_linkage(df)
    # Add columns expected by attribute_peptides / filter_positive_ms
    linked["assay_modality"] = "ms"
    linked["ms_outcome_status"] = "positive_result"
    linked["is_ms_observation"] = True
    linked["sample_type"] = "cell_line"
    linked["is_cancer"] = True
    linked["is_healthy"] = False
    linked["is_cell_line"] = True
    linked["is_activated_apc"] = False
    linked["is_adjacent_to_tumor"] = False

    attributed = attribute_peptides(["CTAEXPOSV", "CTASHAREV", "CTACTRLV"], linked)
    assert len(attributed) == 3
    by_pep = attributed.set_index("peptide")

    assert by_pep.loc["CTAEXPOSV", "arm_id"] == "t98g_dac_gbm_decitabine"
    assert by_pep.loc["CTAEXPOSV", "intervention_type"] == "small_molecule_drug"
    assert not bool(by_pep.loc["CTAEXPOSV", "is_control_arm"])

    assert pd.isna(by_pep.loc["CTASHAREV", "arm_id"])
    assert (
        by_pep.loc["CTASHAREV", "supported_condition_ids"]
        == "t98g_dac_gbm_decitabine;t98g_gbm_untreated"
    )
    assert by_pep.loc["CTASHAREV", "arm_condition_linkage"] == "shared_multi_arm"
    assert not bool(by_pep.loc["CTASHAREV", "is_control_arm"])

    assert by_pep.loc["CTACTRLV", "arm_id"] == "t98g_gbm_untreated"
    assert by_pep.loc["CTACTRLV", "intervention_type"] == "unperturbed_control"
    assert bool(by_pep.loc["CTACTRLV", "is_control_arm"])

    summary = summarize_peptide_attribution(attributed)
    assert len(summary) == 3
    sum_by_pep = summary.set_index("peptide")
    assert sum_by_pep.loc["CTAEXPOSV", "arm_ids"] == "t98g_dac_gbm_decitabine"
    assert (
        sum_by_pep.loc["CTASHAREV", "supported_condition_ids"]
        == "t98g_dac_gbm_decitabine;t98g_gbm_untreated"
    )
    assert sum_by_pep.loc["CTACTRLV", "n_control_arm_observations"] == 1
    assert sum_by_pep.loc["CTAEXPOSV", "n_perturbed_observations"] == 1
    assert sum_by_pep.loc["CTASHAREV", "n_control_arm_observations"] == 0
