"""Regression tests for native observation-level arm linkage and attribution propagation (#1570)."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hitlist import builder, downloads, mappings, observations
from hitlist.aggregate import attribute_peptides, summarize_peptide_attribution
from hitlist.parquet_io import atomic_write_parquet
from hitlist.perturbation_schema import (
    ARM_CONDITION_LINKAGE_VALUES,
    OBSERVATION_ARM_LINKAGE_COLUMNS,
    extract_structured_perturbation_contrasts,
    resolve_observation_arm_linkage,
)
from tests.test_build_smoke import _write_synthetic_iedb


def _write_test_overrides(path):
    entries = [
        # Study 1: Multi-arm heterogeneous (WT control + DAC drug + vehicle transfection + mixed + unresolved)
        {
            "pmid": 9950001,
            "study_label": "MultiArm_Test",
            "override": "cell_line",
            "ms_samples": [
                {
                    "sample_label": "MelA untreated",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "mela_untreated",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                    "condition_drugs": "none",
                },
                {
                    "sample_label": "MelA DAC 1uM",
                    "mhc": "HLA-A*02:01",
                    "condition": "decitabine 1 uM",
                    "condition_id": "mela_dac",
                    "condition_status": "annotated",
                    "condition_drugs": "decitabine",
                },
                {
                    "sample_label": "MelA empty-vector vehicle",
                    "mhc": "HLA-A*02:01",
                    "condition": "empty vector transfection control",
                    "condition_id": "mela_empty_vec",
                    "condition_status": "annotated",
                    "condition_control": "vehicle",
                    "condition_transfection": "empty_vector",
                },
                {
                    "sample_label": "MelA mixed pool",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "mela_mixed",
                    "condition_status": "mixed",
                },
                {
                    "sample_label": "MelA role-free unresolved",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "mela_unresolved",
                    "condition_status": "annotated",
                },
            ],
        },
        # Study 2: Single-arm curated study
        {
            "pmid": 9950002,
            "study_label": "SingleArm_Test",
            "override": "cancer_patient",
            "ms_samples": [
                {
                    "sample_label": "Primary melanoma cohort",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "mel_primary_ctrl",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                }
            ],
        },
        # Study 3: Homogeneous multi-arm study (2 unperturbed control arms, distinct patients)
        {
            "pmid": 9950003,
            "study_label": "HomogMultiArm_Test",
            "override": "cancer_patient",
            "ms_samples": [
                {
                    "sample_label": "Patient cohort A",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "cohort_a_ctrl",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                },
                {
                    "sample_label": "Patient cohort B",
                    "mhc": "HLA-B*07:02",
                    "condition": "unperturbed",
                    "condition_id": "cohort_b_ctrl",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                },
            ],
        },
        # Study 4: Six-arm #1575-style study (parental, mock, inhibitor, knockout, 2 cytokines)
        {
            "pmid": 9950004,
            "study_label": "SixArm_1575_Test",
            "override": "cell_line",
            "ms_samples": [
                {
                    "sample_label": "INS-1E parental",
                    "mhc": "RT1-A1*c",
                    "condition": "parental control",
                    "condition_id": "ins1e_parental",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                    "profiled": True,
                },
                {
                    "sample_label": "INS-1E mock",
                    "mhc": "RT1-A1*c",
                    "condition": "mock vehicle",
                    "condition_id": "ins1e_mock",
                    "condition_status": "annotated",
                    "condition_control": "vehicle",
                    "profiled": True,
                },
                {
                    "sample_label": "INS-1E inhibitor",
                    "mhc": "RT1-A1*c",
                    "condition": "inhibitor",
                    "condition_id": "ins1e_inhibitor",
                    "condition_status": "annotated",
                    "condition_drugs": "small_molecule_x",
                    "profiled": True,
                },
                {
                    "sample_label": "INS-1E KO",
                    "mhc": "RT1-A1*c",
                    "condition": "knockout",
                    "condition_id": "ins1e_ko",
                    "condition_status": "annotated",
                    "condition_knockout_genes": "ERAP1",
                    "profiled": True,
                },
                {
                    "sample_label": "INS-1E IFNg",
                    "mhc": "RT1-A1*c",
                    "condition": "IFNG",
                    "condition_id": "ins1e_ifng",
                    "condition_status": "annotated",
                    "condition_cytokines": "IFNG",
                    "profiled": True,
                },
                {
                    "sample_label": "INS-1E IL1B+IFNg",
                    "mhc": "RT1-A1*c",
                    "condition": "IL1B+IFNG",
                    "condition_id": "ins1e_il1b_ifng",
                    "condition_status": "annotated",
                    "condition_cytokines": "IL1B;IFNG",
                    "profiled": True,
                },
            ],
        },
    ]
    path.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
    return path


def test_resolve_observation_arm_linkage_priority_invariants_and_comparator_separation(tmp_path):
    overrides_path = _write_test_overrides(tmp_path / "pmid_overrides.yaml")

    # Samples table intentionally carries legacy derived string is_control_arm="true"
    # on mixed, unresolved, and empty-vector transfection arms to prove linkage reads
    # explicit comparator role from contrasts rather than the sample-level derived flag.
    samples = pd.DataFrame(
        [
            {
                "sample_id": "s_direct_ctrl",
                "condition_id": "mela_untreated",
                "supported_condition_ids": "mela_untreated",
                "sample_attribution": "discriminated",
                "is_control_arm": "true",
            },
            {
                "sample_id": "s_direct_mixed",
                "condition_id": "mela_mixed",
                "supported_condition_ids": "mela_mixed",
                "sample_attribution": "discriminated",
                "is_control_arm": "true",
            },
            {
                "sample_id": "s_direct_unresolved",
                "condition_id": "mela_unresolved",
                "supported_condition_ids": "mela_unresolved",
                "sample_attribution": "discriminated",
                "is_control_arm": "true",
            },
            {
                "sample_id": "s_direct_empty_vec",
                "condition_id": "mela_empty_vec",
                "supported_condition_ids": "mela_empty_vec",
                "sample_attribution": "discriminated",
                "is_control_arm": "true",
            },
            {
                "sample_id": "s_shared_dac_ctrl",
                "condition_id": "",
                "supported_condition_ids": "mela_dac;mela_untreated",
                "sample_attribution": "pmid_ambiguous",
                "is_control_arm": "",
            },
            {
                "sample_id": "s_six_arm_shared",
                "condition_id": "",
                "supported_condition_ids": (
                    "ins1e_parental;ins1e_mock;ins1e_inhibitor;ins1e_ko;ins1e_ifng;ins1e_il1b_ifng"
                ),
                "sample_attribution": "pmid_ambiguous",
                "is_control_arm": "",
            },
            {
                "sample_id": "s_vetoed",
                "condition_id": "",
                "supported_condition_ids": "",
                "sample_attribution": "elution_conditions_excluded",
                "is_control_arm": "",
            },
            {
                "sample_id": "unpub:shared000001",
                "condition_id": "",
                "supported_condition_ids": "",
                "sample_attribution": "",
                "is_control_arm": "",
            },
        ]
    )

    obs = pd.DataFrame(
        [
            # 0: Direct sample_id -> condition_id control arm (patient label != sample_label)
            {
                "pmid": 9950001,
                "sample_id": "s_direct_ctrl",
                "attributed_sample_label": "Mel-24 HLA-I",
                "reference_iri": "ref:0",
            },
            # 1: Direct sample_id -> mixed arm with sample is_control_arm="true" -> contrast False
            {
                "pmid": 9950001,
                "sample_id": "s_direct_mixed",
                "attributed_sample_label": "",
                "reference_iri": "ref:1",
            },
            # 2: Direct sample_id -> role-free unresolved arm -> contrast False
            {
                "pmid": 9950001,
                "sample_id": "s_direct_unresolved",
                "attributed_sample_label": "",
                "reference_iri": "ref:2",
            },
            # 3: Direct sample_id -> empty-vector transfection comparator (background + role independent!)
            {
                "pmid": 9950001,
                "sample_id": "s_direct_empty_vec",
                "attributed_sample_label": "",
                "reference_iri": "ref:3",
            },
            # 4: Shared multi-arm DAC + untreated -> 1 row, nullable arm_id, never unperturbed_control
            {
                "pmid": 9950001,
                "sample_id": "s_shared_dac_ctrl",
                "attributed_sample_label": "",
                "reference_iri": "ref:4",
            },
            # 5: Direct label match fallback when sample_id has no sample row
            {
                "pmid": 9950001,
                "sample_id": "s_unlisted",
                "attributed_sample_label": "MelA DAC 1uM",
                "reference_iri": "ref:5",
            },
            # 6: Heterogeneous multi-arm unlinked -> multi_arm_ambiguous, never unperturbed_control
            {
                "pmid": 9950001,
                "sample_id": "s_unlisted_2",
                "attributed_sample_label": "Patient-99",
                "reference_iri": "ref:6",
            },
            # 7: Statement-excluded row on single-arm study -> never falls back to single_arm_study
            {
                "pmid": 9950002,
                "sample_id": "s_vetoed",
                "attributed_sample_label": "",
                "reference_iri": "ref:7",
            },
            # 8: Single-arm study fallback
            {
                "pmid": 9950002,
                "sample_id": "s_single_fallback",
                "attributed_sample_label": "Mel-01",
                "reference_iri": "ref:8",
            },
            # 9: Homogeneous multi-arm study -> nullable arm_id, unanimous control metadata propagated
            {
                "pmid": 9950003,
                "sample_id": "s_homog_fallback",
                "attributed_sample_label": "Patient-X",
                "reference_iri": "ref:9",
            },
            # 10: Six-arm #1575-style shared observation -> 1 row, nullable arm_id, 6 supported IDs
            {
                "pmid": 9950004,
                "sample_id": "s_six_arm_shared",
                "attributed_sample_label": "",
                "reference_iri": "ref:10",
            },
            # 11 & 12: Null-PMID rows sharing an unpub sample_id preserve original references
            {
                "pmid": pd.NA,
                "sample_id": "unpub:shared000001",
                "attributed_sample_label": "",
                "reference_iri": "iedb_ref:1022782",
            },
            {
                "pmid": pd.NA,
                "sample_id": "unpub:shared000001",
                "attributed_sample_label": "",
                "reference_iri": "iedb_ref:1027271",
            },
            # 13: Unregistered integer PMID
            {
                "pmid": 88888888,
                "sample_id": "s_unreg",
                "attributed_sample_label": "",
                "reference_iri": "ref:13",
            },
        ],
        index=[f"row_{i}" for i in range(14)],
    )

    res = resolve_observation_arm_linkage(obs, samples=samples, overrides_path=overrides_path)

    # Strict 1:1 row-count and index invariance + closed linkage vocabulary
    assert len(res) == len(obs)
    assert list(res.index) == list(obs.index)
    assert tuple(res.columns) == OBSERVATION_ARM_LINKAGE_COLUMNS
    assert set(res["arm_condition_linkage"].unique()).issubset(set(ARM_CONDITION_LINKAGE_VALUES))
    # Original obs reference_iri untouched (including null-PMID rows)
    assert list(obs.loc[["row_11", "row_12"], "reference_iri"]) == [
        "iedb_ref:1022782",
        "iedb_ref:1027271",
    ]

    # Row 0: direct sample_id -> condition_id control arm
    r0 = res.loc["row_0"]
    assert r0["arm_condition_linkage"] == "direct_sample_condition"
    assert r0["arm_id"] == "mela_untreated"
    assert r0["condition_id"] == "mela_untreated"
    assert r0["supported_condition_ids"] == "mela_untreated"
    assert r0["intervention_type"] == "unperturbed_control"
    assert bool(r0["is_control_arm"]) is True
    assert r0["control_role"] == "untreated"

    # Row 1: mixed arm -> sample is_control_arm="true" MUST NOT override contrast False
    r1 = res.loc["row_1"]
    assert r1["arm_condition_linkage"] == "direct_sample_condition"
    assert r1["arm_id"] == "mela_mixed"
    assert r1["intervention_type"] == "mixed"
    assert r1["condition_status"] == "mixed"
    assert bool(r1["is_control_arm"]) is False
    assert r1["control_role"] == ""

    # Row 2: unresolved role-free arm -> sample is_control_arm="true" MUST NOT override contrast False
    r2 = res.loc["row_2"]
    assert r2["arm_condition_linkage"] == "direct_sample_condition"
    assert r2["arm_id"] == "mela_unresolved"
    assert r2["intervention_type"] == "unresolved"
    assert bool(r2["is_control_arm"]) is False
    assert r2["control_role"] == ""

    # Row 3: empty-vector comparator -> background exposure and comparator role stored independently
    r3 = res.loc["row_3"]
    assert r3["arm_condition_linkage"] == "direct_sample_condition"
    assert r3["arm_id"] == "mela_empty_vec"
    assert r3["intervention_type"] == "transfection"
    assert bool(r3["is_control_arm"]) is True
    assert r3["control_role"] == "vehicle"

    # Row 4: shared multi-arm (DAC + untreated)
    r4 = res.loc["row_4"]
    assert r4["arm_condition_linkage"] == "shared_multi_arm"
    assert pd.isna(r4["arm_id"])
    assert pd.isna(r4["condition_id"])
    assert r4["supported_condition_ids"] == "mela_dac;mela_untreated"
    assert r4["intervention_type"] == ""
    assert r4["intervention_types"] == "small_molecule_drug;unperturbed_control"
    assert bool(r4["is_control_arm"]) is False
    assert r4["control_role"] == ""

    # Row 5: direct label match fallback
    r5 = res.loc["row_5"]
    assert r5["arm_condition_linkage"] == "direct_label_match"
    assert r5["arm_id"] == "mela_dac"
    assert r5["intervention_type"] == "small_molecule_drug"
    assert bool(r5["is_control_arm"]) is False

    # Row 6: heterogeneous multi-arm ambiguous -> never defaults to unperturbed_control
    r6 = res.loc["row_6"]
    assert r6["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert pd.isna(r6["arm_id"])
    assert pd.isna(r6["condition_id"])
    assert r6["supported_condition_ids"] == ""
    assert r6["intervention_type"] == ""
    assert r6["intervention_types"] == ""
    assert bool(r6["is_control_arm"]) is False

    # Row 7: statement-excluded veto overrides single-arm fallback
    r7 = res.loc["row_7"]
    assert r7["arm_condition_linkage"] == "statement_excluded"
    assert pd.isna(r7["arm_id"])
    assert r7["intervention_type"] == ""
    assert bool(r7["is_control_arm"]) is False

    # Row 8: single-arm study fallback
    r8 = res.loc["row_8"]
    assert r8["arm_condition_linkage"] == "single_arm_study"
    assert r8["arm_id"] == "mel_primary_ctrl"
    assert r8["intervention_type"] == "unperturbed_control"
    assert bool(r8["is_control_arm"]) is True
    assert r8["control_role"] == "untreated"

    # Row 9: homogeneous multi-arm -> nullable arm_id, unanimous control metadata propagated
    r9 = res.loc["row_9"]
    assert r9["arm_condition_linkage"] == "homogeneous_multi_arm"
    assert pd.isna(r9["arm_id"])
    assert pd.isna(r9["condition_id"])
    assert r9["supported_condition_ids"] == ""
    assert r9["intervention_type"] == "unperturbed_control"
    assert bool(r9["is_control_arm"]) is True
    assert r9["control_role"] == "untreated"

    # Row 10: 6-arm #1575 shared observation -> single row, 6 supported IDs, nullable scalar arm_id
    r10 = res.loc["row_10"]
    assert r10["arm_condition_linkage"] == "shared_multi_arm"
    assert pd.isna(r10["arm_id"])
    assert pd.isna(r10["condition_id"])
    assert len(r10["supported_condition_ids"].split(";")) == 6
    assert r10["intervention_type"] == ""
    assert bool(r10["is_control_arm"]) is False
    assert r10["profiled"] == "true"

    # Rows 11, 12, 13: unregistered / null PMID
    for key in ("row_11", "row_12", "row_13"):
        rk = res.loc[key]
        assert rk["arm_condition_linkage"] == "unregistered_pmid"
        assert pd.isna(rk["arm_id"])
        assert pd.isna(rk["condition_id"])
        assert rk["intervention_type"] == ""
        assert bool(rk["is_control_arm"]) is False


def test_attribute_peptides_and_summary_propagate_arm_linkage_and_source_flags(tmp_path):
    overrides_path = _write_test_overrides(tmp_path / "pmid_overrides.yaml")
    contrasts = extract_structured_perturbation_contrasts(
        overrides_path=overrides_path, include_unprofiled=True
    )

    # Pre-v13 bundle dir with sibling samples.parquet (auto-discovered via attrs["dataset_path"])
    bundle_dir = tmp_path / "pre_v13_bundle"
    bundle_dir.mkdir()
    samples_df = pd.DataFrame(
        [
            {
                "sample_id": "sid_ctrl",
                "condition_id": "mela_untreated",
                "supported_condition_ids": "mela_untreated",
                "sample_attribution": "discriminated",
            },
            {
                "sample_id": "sid_shared",
                "condition_id": "",
                "supported_condition_ids": "mela_dac;mela_untreated",
                "sample_attribution": "pmid_ambiguous",
            },
        ]
    )
    atomic_write_parquet(samples_df, bundle_dir / "samples.parquet")

    obs = pd.DataFrame(
        [
            # Peptide A: 1 direct unperturbed control observation (adjacent to tumor)
            {
                "peptide": "SIINFEKL",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "source_tissue": "lung",
                "attributed_sample_label": "Mel-24 HLA-I",
                "sample_id": "sid_ctrl",
                "src_cancer": False,
                "src_adjacent_to_tumor": True,
                "src_activated_apc": False,
                "src_healthy_tissue": True,
                "pmid": 9950001,
            },
            # Peptide A: 1 shared DAC+untreated observation (activated APC)
            {
                "peptide": "SIINFEKL",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "source_tissue": "blood",
                "attributed_sample_label": "DC_shared",
                "sample_id": "sid_shared",
                "src_cancer": False,
                "src_adjacent_to_tumor": False,
                "src_activated_apc": True,
                "src_healthy_tissue": False,
                "pmid": 9950001,
            },
            # Peptide B: 1 direct label match to DAC drug arm
            {
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "source_tissue": "skin",
                "attributed_sample_label": "MelA DAC 1uM",
                "sample_id": "sid_other",
                "src_cancer": True,
                "src_adjacent_to_tumor": False,
                "src_activated_apc": False,
                "src_healthy_tissue": False,
                "pmid": 9950001,
            },
            # Peptide C: 1 ambiguous multi-arm observation
            {
                "peptide": "NLVPMVATV",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "source_tissue": "skin",
                "attributed_sample_label": "Unmapped-Pat",
                "sample_id": "sid_ambig",
                "src_cancer": True,
                "src_adjacent_to_tumor": False,
                "src_activated_apc": False,
                "src_healthy_tissue": False,
                "pmid": 9950001,
            },
        ]
    )
    obs.attrs["dataset_path"] = str(bundle_dir)

    attr = attribute_peptides(
        ["SIINFEKL", "GILGFVFTL", "NLVPMVATV", "UNOBSERVED"],
        obs,
        requested_alleles=["HLA-A*02:01"],
        contrasts=contrasts,
    )

    # 1:1 observation count for matched rows (2 + 1 + 1) + 1 no_match row = 5 total rows
    assert len(attr) == 5
    for col in (
        "attributed_sample_label",
        "src_adjacent_to_tumor",
        "src_activated_apc",
        "sample_id",
        *OBSERVATION_ARM_LINKAGE_COLUMNS,
    ):
        assert col in attr.columns

    siin = attr[attr["peptide"] == "SIINFEKL"].reset_index(drop=True)
    assert len(siin) == 2
    assert siin.loc[0, "attributed_sample_label"] == "Mel-24 HLA-I"
    assert bool(siin.loc[0, "src_adjacent_to_tumor"]) is True
    assert bool(siin.loc[0, "src_activated_apc"]) is False
    assert siin.loc[0, "arm_id"] == "mela_untreated"
    assert siin.loc[0, "arm_condition_linkage"] == "direct_sample_condition"
    assert siin.loc[0, "intervention_type"] == "unperturbed_control"
    assert bool(siin.loc[0, "is_control_arm"]) is True
    assert siin.loc[0, "control_role"] == "untreated"

    assert siin.loc[1, "attributed_sample_label"] == "DC_shared"
    assert bool(siin.loc[1, "src_activated_apc"]) is True
    assert pd.isna(siin.loc[1, "arm_id"])
    assert pd.isna(siin.loc[1, "condition_id"])
    assert siin.loc[1, "supported_condition_ids"] == "mela_dac;mela_untreated"
    assert siin.loc[1, "arm_condition_linkage"] == "shared_multi_arm"
    assert bool(siin.loc[1, "is_control_arm"]) is False

    gil = attr[attr["peptide"] == "GILGFVFTL"].iloc[0]
    assert gil["arm_id"] == "mela_dac"
    assert gil["arm_condition_linkage"] == "direct_label_match"
    assert gil["intervention_type"] == "small_molecule_drug"
    assert bool(gil["is_control_arm"]) is False

    nlv = attr[attr["peptide"] == "NLVPMVATV"].iloc[0]
    assert pd.isna(nlv["arm_id"])
    assert nlv["arm_condition_linkage"] == "multi_arm_ambiguous"
    assert nlv["intervention_type"] == ""
    assert bool(nlv["is_control_arm"]) is False

    unobs = attr[attr["peptide"] == "UNOBSERVED"].iloc[0]
    assert pd.isna(unobs["arm_id"])
    assert pd.isna(unobs["condition_id"])
    assert unobs["arm_condition_linkage"] == ""
    assert bool(unobs["is_control_arm"]) is False
    assert bool(unobs["src_activated_apc"]) is False
    assert bool(unobs["src_adjacent_to_tumor"]) is False

    # Summary aggregation preserves every new signal without KeyError
    summary = summarize_peptide_attribution(attr).set_index("peptide")
    assert bool(summary.loc["SIINFEKL", "ms_in_adjacent_to_tumor"]) is True
    assert bool(summary.loc["SIINFEKL", "ms_in_activated_apc"]) is True
    assert summary.loc["SIINFEKL", "arm_ids"] == "mela_untreated"
    assert summary.loc["SIINFEKL", "supported_condition_ids"] == "mela_dac;mela_untreated"
    assert (
        summary.loc["SIINFEKL", "arm_condition_linkages"]
        == "direct_sample_condition;shared_multi_arm"
    )
    assert (
        summary.loc["SIINFEKL", "intervention_types"] == "small_molecule_drug;unperturbed_control"
    )
    assert int(summary.loc["SIINFEKL", "n_control_arm_observations"]) == 1
    assert int(summary.loc["SIINFEKL", "n_unperturbed_control_observations"]) == 1
    assert int(summary.loc["SIINFEKL", "n_shared_multi_arm_observations"]) == 1
    assert int(summary.loc["SIINFEKL", "n_perturbed_observations"]) == 0
    assert int(summary.loc["SIINFEKL", "n_ambiguous_arm_observations"]) == 0

    assert int(summary.loc["GILGFVFTL", "n_perturbed_observations"]) == 1
    assert int(summary.loc["NLVPMVATV", "n_ambiguous_arm_observations"]) == 1
    assert int(summary.loc["UNOBSERVED", "n_ms_observations"]) == 0
    assert int(summary.loc["UNOBSERVED", "n_control_arm_observations"]) == 0

    # Trimmed frame without new columns still summarizes cleanly
    trimmed = attr.drop(
        columns=[
            "src_adjacent_to_tumor",
            "src_activated_apc",
            *OBSERVATION_ARM_LINKAGE_COLUMNS,
        ]
    )
    trimmed_summary = summarize_peptide_attribution(trimmed).set_index("peptide")
    assert int(trimmed_summary.loc["SIINFEKL", "n_ms_observations"]) == 2
    assert bool(trimmed_summary.loc["SIINFEKL", "ms_in_adjacent_to_tumor"]) is False
    assert int(trimmed_summary.loc["SIINFEKL", "n_control_arm_observations"]) == 0


def test_attribute_peptides_preserves_native_v13_linkage_columns_without_overwriting():
    native_obs = pd.DataFrame(
        [
            {
                "peptide": "EAAGIGILTV",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "attributed_sample_label": "Native-Sample",
                "sample_id": "pmid9999999:abcdef012345",
                "arm_id": "native_custom_arm",
                "condition_id": "native_custom_arm",
                "supported_condition_ids": "native_custom_arm",
                "arm_condition_linkage": "direct_sample_condition",
                "intervention_type": "cytokine",
                "intervention_types": "cytokine",
                "is_control_arm": False,
                "control_role": "",
                "condition_status": "annotated",
                "profiled": "true",
                "src_cancer": True,
                "src_adjacent_to_tumor": False,
                "src_activated_apc": True,
                "src_healthy_tissue": False,
                "pmid": 9999999,
            }
        ]
    )
    attr = attribute_peptides(["EAAGIGILTV"], native_obs, requested_alleles=["HLA-A*02:01"])
    assert len(attr) == 1
    assert attr.loc[0, "arm_id"] == "native_custom_arm"
    assert attr.loc[0, "arm_condition_linkage"] == "direct_sample_condition"
    assert attr.loc[0, "intervention_type"] == "cytokine"
    assert attr.loc[0, "profiled"] == "true"
    assert bool(attr.loc[0, "src_activated_apc"]) is True


def test_build_observations_materializes_arm_linkage_on_ms_and_elides_from_binding(
    tmp_path, monkeypatch, _isolated_curation_root
):
    from hitlist import supplement

    # Write a curated single-arm entry matching synthetic IEDB PMID 12345678 if present,
    # plus test all-null behavior on uncurated PMIDs cleanly.
    overrides = [
        {
            "pmid": 33858848,
            "override": "cell_line",
            "ms_samples": [
                {
                    "sample_label": "Synthetic WT",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "synth_wt",
                    "condition_status": "annotated",
                    "condition_evidence": "primary_source",
                    "condition_reference": "Methods",
                    "condition_control": "untreated",
                    "condition_material": "cultured",
                    "profiled": True,
                }
            ],
        }
    ]
    (_isolated_curation_root / "pmid_overrides.yaml").write_text(
        yaml.safe_dump(overrides, sort_keys=False), encoding="utf-8"
    )
    source = tmp_path / "iedb.csv"
    _write_synthetic_iedb(source)
    downloads.register("iedb", source)
    monkeypatch.setattr(supplement, "scan_supplementary", lambda **kw: pd.DataFrame())

    def empty_index(path):
        frame = pd.DataFrame()
        atomic_write_parquet(frame, path)
        return frame

    monkeypatch.setattr(
        builder, "build_bulk_proteomics", lambda **kw: empty_index(builder._bulk_proteomics_path())
    )
    monkeypatch.setattr(
        builder, "build_line_expression", lambda **kw: empty_index(builder._line_expression_path())
    )

    def tiny_mappings(**kwargs):
        path = mappings.mappings_path()
        frame = kwargs.get("obs_override")
        if frame is None:
            frame = pd.read_parquet(builder._observations_path())
        atomic_write_parquet(frame[["peptide"]], path)
        mappings.mappings_meta_path().write_text(
            json.dumps({"observations": mappings._obs_fingerprint()})
        )
        return path

    monkeypatch.setattr(mappings, "build_peptide_mappings", tiny_mappings)

    obs_path = builder.build_observations()
    bundle = obs_path.parent
    pf = pq.ParquetFile(obs_path)
    schema_names = set(pf.schema_arrow.names)
    for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
        assert col in schema_names
    assert pa.types.is_dictionary(pf.schema_arrow.field("arm_id").type)
    assert pa.types.is_dictionary(pf.schema_arrow.field("arm_condition_linkage").type)
    assert pa.types.is_boolean(pf.schema_arrow.field("is_control_arm").type)

    loaded_ms = observations.load_observations()
    for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
        assert col in loaded_ms.columns
    assert loaded_ms["arm_condition_linkage"].isin(ARM_CONDITION_LINKAGE_VALUES).all()
    # Curated synthetic PMID 33858848 must resolve cleanly to synth_wt
    curated = loaded_ms[loaded_ms["pmid"] == 33858848]
    assert not curated.empty
    assert curated["arm_id"].eq("synth_wt").all()
    assert curated["condition_id"].eq("synth_wt").all()
    assert curated["supported_condition_ids"].eq("synth_wt").all()
    assert curated["arm_condition_linkage"].eq("direct_sample_condition").all()
    assert curated["intervention_type"].eq("unperturbed_control").all()
    assert curated["is_control_arm"].astype(bool).all()
    assert curated["control_role"].eq("untreated").all()

    # Unregistered synthetic PMIDs must have Arrow-null arm_id / condition_id, never unperturbed_control
    unreg = loaded_ms[loaded_ms["arm_condition_linkage"].eq("unregistered_pmid")]
    assert not unreg.empty
    assert unreg["arm_id"].isna().all()
    assert unreg["condition_id"].isna().all()
    assert unreg["intervention_type"].eq("").all()
    assert (~unreg["is_control_arm"].astype(bool)).all()

    # Binding parquet must NOT gain MS-only arm-linkage columns
    binding_path = bundle / "binding.parquet"
    if binding_path.exists():
        b_cols = set(pq.read_schema(binding_path).names)
        for col in OBSERVATION_ARM_LINKAGE_COLUMNS:
            assert col not in b_cols

    # Context join keeps row count and native linkage intact
    with_ctx = observations.load_ms_observations_with_context(bundle=bundle)
    assert len(with_ctx) == len(loaded_ms)
    assert "arm_id" in with_ctx.columns
    assert "arm_condition_linkage" in with_ctx.columns
    assert "canonical_organ" in with_ctx.columns


def test_packaged_overrides_do_not_inherit_sample_baseline_flag_for_non_control_contrasts():
    from hitlist.export import generate_ms_samples_table

    samples = generate_ms_samples_table()
    contrasts = extract_structured_perturbation_contrasts(include_unprofiled=True)
    # Find arms where generate_ms_samples_table derived is_control_arm == "true"
    # while extract_structured_perturbation_contrasts has is_control_arm == False (#1570).
    s_true = samples[(samples["is_control_arm"] == "true") & (samples["condition_id"].ne(""))][
        ["pmid", "condition_id"]
    ].drop_duplicates()
    merged = s_true.merge(
        contrasts[["pmid", "arm_id", "intervention_type", "is_control_arm", "control_role"]],
        left_on=["pmid", "condition_id"],
        right_on=["pmid", "arm_id"],
        how="inner",
    )
    divergent = merged[~merged["is_control_arm"].astype(bool)].head(20)
    assert not divergent.empty

    probe_obs = pd.DataFrame(
        {
            "pmid": divergent["pmid"].values,
            "condition_id": divergent["condition_id"].values,
            "attributed_sample_label": "",
        }
    )
    linked = resolve_observation_arm_linkage(probe_obs, contrasts=contrasts)
    assert (linked["arm_condition_linkage"] == "direct_sample_condition").all()
    assert (~linked["is_control_arm"]).all()
    assert (linked["control_role"] == "").all()
    assert list(linked["intervention_type"]) == list(divergent["intervention_type"])


def test_attribute_peptides_preserves_partial_caller_supplied_condition_columns_1605():
    """#1605: partial caller-supplied condition columns must not be clobbered by registry lookup."""
    obs = pd.DataFrame(
        [
            {
                "peptide": "PEP_BOTH",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "src_cancer": True,
                "pmid": "111",
                "intervention_type": "unperturbed_control",
                "is_control_arm": True,
                "control_role": "untreated",
                "condition_status": "annotated",
                "arm_profiled": True,
                "antigen_expression_mode": "endogenous",
            },
            {
                "peptide": "PEP_REG",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "src_cancer": True,
                "pmid": 33858848,
                "intervention_type": "",
                "is_control_arm": pd.NA,
                "control_role": "",
                "condition_status": "",
                "arm_profiled": pd.NA,
                "antigen_expression_mode": "endogenous",
            },
        ]
    )
    attr = attribute_peptides(
        ["PEP_BOTH", "PEP_REG"],
        obs,
        requested_alleles=["HLA-A*02:01"],
        mhc_class=None,
    )
    assert len(attr) == 2
    by_pep = attr.set_index("peptide")

    # Caller-supplied values on unregistered PMID must survive intact
    assert by_pep.loc["PEP_BOTH", "intervention_type"] == "unperturbed_control"
    assert by_pep.loc["PEP_BOTH", "intervention_types"] == "unperturbed_control"
    assert bool(by_pep.loc["PEP_BOTH", "is_control_arm"]) is True
    assert by_pep.loc["PEP_BOTH", "control_role"] == "untreated"
    assert by_pep.loc["PEP_BOTH", "condition_status"] == "annotated"
    assert by_pep.loc["PEP_BOTH", "profiled"] == "true"

    # Blank rows for registered PMIDs still fall back cleanly to registry linkage
    assert by_pep.loc["PEP_REG", "arm_condition_linkage"] == "homogeneous_multi_arm"
    assert by_pep.loc["PEP_REG", "intervention_type"] == "unperturbed_control"

    summ = summarize_peptide_attribution(attr).set_index("peptide")
    assert int(summ.loc["PEP_BOTH", "n_unperturbed_control_observations"]) == 1
    assert int(summ.loc["PEP_BOTH", "n_control_arm_observations"]) == 1
    assert int(summ.loc["PEP_BOTH", "n_ambiguous_arm_observations"]) == 0


def test_summarize_unperturbed_control_excludes_unprofiled_and_engineered_1605():
    """#1605 secondary note: unprofiled or engineered rows are excluded from unperturbed baselines."""
    obs = pd.DataFrame(
        [
            {
                "peptide": "PEP_UNPROFILED",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "pmid": "111",
                "intervention_type": "unperturbed_control",
                "is_control_arm": True,
                "arm_profiled": "false",
                "antigen_expression_mode": "endogenous",
            },
            {
                "peptide": "PEP_MINIGENE",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "pmid": "111",
                "intervention_type": "unperturbed_control",
                "is_control_arm": True,
                "profiled": "true",
                "antigen_expression_mode": "minigene",
            },
            {
                "peptide": "PEP_CLEAN",
                "mhc_restriction": "HLA-A*02:01",
                "is_monoallelic": True,
                "pmid": "111",
                "intervention_type": "unperturbed_control",
                "is_control_arm": True,
                "profiled": "true",
                "antigen_expression_mode": "endogenous",
            },
        ]
    )
    attr = attribute_peptides(
        ["PEP_UNPROFILED", "PEP_MINIGENE", "PEP_CLEAN"],
        obs,
        requested_alleles=["HLA-A*02:01"],
        mhc_class=None,
    )
    summ = summarize_peptide_attribution(attr).set_index("peptide")
    assert int(summ.loc["PEP_UNPROFILED", "n_unperturbed_control_observations"]) == 0
    assert int(summ.loc["PEP_MINIGENE", "n_unperturbed_control_observations"]) == 0
    assert int(summ.loc["PEP_CLEAN", "n_unperturbed_control_observations"]) == 1
