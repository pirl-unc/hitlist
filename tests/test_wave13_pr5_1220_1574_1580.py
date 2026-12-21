# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wave 13 PR 5 regression tests for #1220 (compound/target separation), #1574 (APC stimulus specificity), and #1580 (PMID 39890694 opposite calls)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hitlist.binding_assay_context import (
    binding_condition_review_registry,
    expand_binding_condition_calls,
)
from hitlist.cell_lineage import (
    attach_orthogonal_cell_lineage,
    classify_cell_lineage,
    load_cell_lineage_ontology,
)
from hitlist.perturbation_schema import (
    EXPOSURE_RECORD_COLUMNS,
    extract_exposure_records,
    extract_structured_perturbation_contrasts,
    query_exposure_evidence,
)
from hitlist.quantitative_ms import parse_strazar_2023_monoallelic_ssv
from hitlist.training_corpus import (
    _harmonize_processing_assays_frame,
    _harmonize_quantitative_ms_frame,
)

# ---------------------------------------------------------------------------
# #1220 — Separate compound, target, and exposure status across tables
# ---------------------------------------------------------------------------


def test_1220_strazar_separates_reported_compound_from_target_and_preserves_control(tmp_path: Path):
    hdr = (
        "filename;charge;retentionTimeMin;totalIntensity;sequence;variableSites;"
        "deltaForwardReverseScore;species;accession_number;entry_name\n"
    )
    ssv_dir = tmp_path / "Expi293_monoallelic_HLA2_psmReports"
    ssv_dir.mkdir(parents=True)
    (ssv_dir / "DRB1101_DRA0101_1hr.PSMexport.1.ssv").write_text(
        hdr + "RUN1.1.1.2;2;12.0;4000.0;PKYVKQNTLKLAT;;50.0;Human;P22222;LAMP1\n",
        encoding="utf-8",
    )
    (ssv_dir / "DRB1101_DRA0101_1hr_TorinTreated.PSMexport.1.ssv").write_text(
        hdr + "RUN2.2.2.3;3;14.0;6200.0;PKYVKQNTLKLAT;;55.0;Human;P22222;LAMP1\n",
        encoding="utf-8",
    )
    (ssv_dir / "DRB1101_DRA0101_1hr_TorinTreated_2xDNA.PSMexport.1.ssv").write_text(
        hdr + "RUN3.3.3.3;3;15.0;5800.0;PKYVKQNTLKLAT;;51.0;Human;P22222;LAMP1\n",
        encoding="utf-8",
    )
    (ssv_dir / "DRB1101_DRA0101_1hr_PBSstarvation.PSMexport.1.ssv").write_text(
        hdr + "RUN4.4.4.2;2;16.0;3100.0;PKYVKQNTLKLAT;;48.0;Human;P22222;LAMP1\n",
        encoding="utf-8",
    )

    raw_df = parse_strazar_2023_monoallelic_ssv(tmp_path)
    by_cond = raw_df.set_index("condition_id")

    # 1. Explicitly untreated control arm
    ctrl = by_cond.loc["strepii_hla_drb1_11_01_1hr"]
    assert ctrl["perturbation_mode"] == "none"
    assert ctrl["inhibitor_compound"] == ""
    assert ctrl["perturbation_target"] == ""
    assert ctrl["control_condition_id"] == ""
    assert pd.isna(ctrl["inhibitor_concentration_um"])

    # 2. Torin-treated arms: compound separated from unasserted target, no fabricated Torin1/dose
    for cid, expected_capture in (
        ("strepii_hla_drb1_11_01_torin", "1hr_TorinTreated"),
        ("strepii_hla_drb1_11_01_torin_2xdna", "1hr_TorinTreated_2xDNA"),
    ):
        row = by_cond.loc[cid]
        assert row["perturbation_mode"] == "inhibitor"
        assert row["inhibitor_compound"] == "Torin"
        assert row["perturbation_target"] == ""
        assert pd.isna(row["inhibitor_concentration_um"])
        assert row["control_condition_id"] == "strepii_hla_drb1_11_01_1hr"
        assert row["contrast_group_id"] == "strazar_2023_strepii_hla_drb1_11_01_autophagy"
        assert expected_capture in row["sample_label"]
        assert f"capture={expected_capture}" in row["source_locator"]

    # 3. PBS starvation arm
    starv = by_cond.loc["strepii_hla_drb1_11_01_pbs_starvation"]
    assert starv["perturbation_mode"] == "other"
    assert starv["perturbation_target"] == "PBS_starvation"
    assert starv["inhibitor_compound"] == ""
    assert starv["control_condition_id"] == "strepii_hla_drb1_11_01_1hr"

    # 4. Harmonized exported training-corpus view preserves the exact same separation!
    exported_df = _harmonize_quantitative_ms_frame(raw_df)
    exp_by_cond = exported_df.set_index("condition_id")
    assert exp_by_cond.loc["strepii_hla_drb1_11_01_torin", "inhibitor_compound"] == "Torin"
    assert exp_by_cond.loc["strepii_hla_drb1_11_01_torin", "perturbation_target"] == ""
    assert exp_by_cond.loc["strepii_hla_drb1_11_01_1hr", "perturbation_mode"] == "none"


def test_1220_exposure_status_three_way_and_cross_table_query():
    # Three distinct states in quantitative_ms (raw AND exported):
    # - explicitly untreated (perturbation_mode='none')
    # - unreported (perturbation_mode='')
    # - treated with agent (single + multi-compound 'doxycycline;dTAG-13')
    qms_raw = pd.DataFrame(
        [
            {
                "dataset_id": "strazar_2023_monoallelic_hla2",
                "arm_id": "arm_untreated",
                "control_arm_id": "",
                "sample_label": "StrepII-HLA-DRB1*11:01",
                "perturbation_mode": "none",
                "perturbation_target": "",
                "inhibitor_compound": "",
                "inhibitor_concentration_um": np.nan,
                "quantitative_value": 100.0,
                "quantitative_raw": "100",
                "quantity_kind": "area",
                "measurement_unit": "peak_area",
                "value_status": "observed",
                "mhc_allele_set": "HLA-DRA*01:01/DRB1*11:01",
                "pmid": 37301199,
                "quantification_level": "peptide",
            },
            {
                "dataset_id": "baseline_atlas",
                "arm_id": "arm_unreported",
                "control_arm_id": "",
                "sample_label": "Baseline biopsy",
                "perturbation_mode": "",
                "perturbation_target": "",
                "inhibitor_compound": "",
                "inhibitor_concentration_um": np.nan,
                "quantitative_value": 200.0,
                "quantitative_raw": "200",
                "quantity_kind": "intensity",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "mhc_allele_set": "HLA-A*02:01",
                "pmid": 27869121,
                "quantification_level": "peptide",
            },
            {
                "dataset_id": "strazar_2023_monoallelic_hla2",
                "arm_id": "arm_torin",
                "control_arm_id": "arm_untreated",
                "sample_label": "StrepII-HLA-DRB1*11:01 (1hr_TorinTreated)",
                "perturbation_mode": "inhibitor",
                "perturbation_target": "",
                "inhibitor_compound": "Torin",
                "inhibitor_concentration_um": np.nan,
                "quantitative_value": 300.0,
                "quantitative_raw": "300",
                "quantity_kind": "area",
                "measurement_unit": "peak_area",
                "value_status": "observed",
                "mhc_allele_set": "HLA-DRA*01:01/DRB1*11:01",
                "pmid": 37301199,
                "quantification_level": "peptide",
            },
            {
                "dataset_id": "pollock_2021_tomahaq",
                "arm_id": "arm_dual_drug",
                "control_arm_id": "arm_untreated",
                "sample_label": "MC38 doxycycline + dTAG-13",
                "perturbation_mode": "drug",
                "perturbation_target": "Adpgk",
                "inhibitor_compound": "doxycycline;dTAG-13",
                "inhibitor_concentration_um": 0.5,
                "quantitative_value": 400.0,
                "quantitative_raw": "400",
                "quantity_kind": "intensity",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "mhc_allele_set": "H2-D*b",
                "pmid": 34129938,
                "quantification_level": "peptide",
            },
        ]
    )
    qms_exported = _harmonize_quantitative_ms_frame(qms_raw)

    # Processing assays fixture with an IFN-gamma READOUT (NOT a cytokine exposure!)
    pa_df = pd.DataFrame(
        [
            {
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "assay_record_id": "pa:nk_readout_1",
                "sample_label": "NK donor 1",
                "endpoint": "nk_degranulation_ifng",
                "cytokine_or_readout": "IFNg",
                "response_measured": "IFN-gamma release",
                "perturbation_mode": "none",
                "perturbation_target": "",
                "inhibitor_compound": "",
                "inhibitor_concentration_um": np.nan,
            },
            {
                "dataset_id": "temponeras_erap2_biochem",
                "assay_record_id": "pa:dg011a_1",
                "sample_label": "ERAP2 + DG011A",
                "endpoint": "erap_trimming_rate",
                "perturbation_mode": "inhibitor",
                "perturbation_target": "ERAP2",
                "inhibitor_compound": "DG011A",
                "inhibitor_concentration_um": 1.0,
            },
        ]
    )

    # MS samples fixture with multi-exposure arm (drug + cytokine) + untreated + unreported
    ms_df = pd.DataFrame(
        [
            {
                "pmid": 99990010,
                "condition_id": "ms_multi_exp",
                "sample_label": "Melanoma DAC + IFNG",
                "condition_drugs": "decitabine",
                "condition_cytokines": "IFNG",
                "condition_control": "",
                "condition_dose": 0.5,
                "condition_dose_unit": "uM",
            },
            {
                "pmid": 99990010,
                "condition_id": "ms_untreated",
                "sample_label": "Melanoma DMSO",
                "condition_drugs": "none",
                "condition_cytokines": "none",
                "condition_control": "vehicle",
            },
            {
                "pmid": 99990010,
                "condition_id": "ms_unreported",
                "sample_label": "Melanoma baseline",
                "condition_drugs": "",
                "condition_cytokines": "",
                "condition_control": "",
            },
        ]
    )

    for qms_view in (qms_raw, qms_exported):
        all_exp = query_exposure_evidence(
            quantitative_ms=qms_view,
            processing_assays=pa_df,
            ms_samples=ms_df,
        )
        assert list(all_exp.columns) == list(EXPOSURE_RECORD_COLUMNS)

        qms_recs = all_exp[all_exp["table_kind"].eq("quantitative_ms")]
        assert set(
            qms_recs.loc[qms_recs["arm_or_sample_id"].eq("arm_untreated"), "exposure_status"]
        ) == {"explicitly_untreated"}
        assert set(
            qms_recs.loc[qms_recs["arm_or_sample_id"].eq("arm_unreported"), "exposure_status"]
        ) == {"unreported"}

        # Torin query finds agent without conflated target
        torin_hits = query_exposure_evidence(quantitative_ms=qms_view, compound="Torin")
        assert len(torin_hits) == 1
        assert torin_hits.iloc[0]["exposure_agent"] == "Torin"
        assert torin_hits.iloc[0]["perturbation_target"] == ""
        assert pd.isna(torin_hits.iloc[0]["dose_value"])
        assert torin_hits.iloc[0]["dose_unit"] == ""
        assert torin_hits.iloc[0]["control_arm_id"] == "arm_untreated"

        # Multi-compound arm splits into two rows with shared target
        dual = qms_recs[qms_recs["arm_or_sample_id"].eq("arm_dual_drug")]
        assert set(dual["exposure_agent"]) == {"doxycycline", "dTAG-13"}
        assert set(dual["perturbation_target"]) == {"Adpgk"}
        assert dual["dose_value"].isna().all()
        assert dual["dose_unit"].eq("").all()

        # Multi-exposure MS arm emits both drug and cytokine records with distinct scopes
        ms_multi = all_exp[all_exp["arm_or_sample_id"].eq("ms_multi_exp")]
        assert set(ms_multi["exposure_kind"]) == {"drug", "cytokine"}
        assert ms_multi["dose_value"].isna().all()
        assert ms_multi["dose_unit"].eq("").all()
        assert set(ms_multi["evidence_scope"]) == {
            "ms_samples:arm:drug",
            "ms_samples:arm:cytokine",
        }

        # Cytokine query MUST return IFNG exposure in ms_samples and MUST NOT return
        # the nk_degranulation_ifng cytokine READOUT in processing_assays!
        cyt_hits = query_exposure_evidence(
            quantitative_ms=qms_view,
            processing_assays=pa_df,
            ms_samples=ms_df,
            exposure_kind="cytokine",
        )
        assert set(cyt_hits["arm_or_sample_id"]) == {"ms_multi_exp"}
        assert "pa:nk_readout_1" not in set(cyt_hits["arm_or_sample_id"])

        # Processing readout row is explicitly untreated, not cytokine-exposed
        pa_recs = extract_exposure_records(pa_df, table_kind="processing_assays")
        nk_row = pa_recs[pa_recs["arm_or_sample_id"].eq("pa:nk_readout_1")].iloc[0]
        assert nk_row["exposure_status"] == "explicitly_untreated"


def test_comparison_targets_do_not_establish_exposure():
    raw = pd.DataFrame(
        {
            "dataset_id": "comparison",
            "pmid": 1,
            "arm_id": ["baseline", "unknown", "treated"],
            "perturbation_mode": ["none", "", "cytokine"],
            "perturbation_target": "IFNG",
            "inhibitor_concentration_um": ["", pd.NA, None],
            "quantification_level": "peptide",
        }
    )
    for kind, harmonize in (
        ("quantitative_ms", _harmonize_quantitative_ms_frame),
        ("processing_assays", _harmonize_processing_assays_frame),
    ):
        for frame in (raw, harmonize(raw)):
            result = extract_exposure_records(frame, table_kind=kind)
            assert result["perturbation_target"].eq("IFNG").all()
            assert result["exposure_status"].tolist() == [
                "explicitly_untreated",
                "unreported",
                "exposed",
            ]
            assert result["exposure_agent"].tolist() == ["", "", "IFNG"]


def test_sample_doses_and_controls_use_their_own_study_and_arm():
    # Bundles store missing doses as blank strings. Control rows name their treated arms.
    samples = pd.DataFrame(
        {
            "pmid": [1, 1, 1, 1, 2, 2],
            "condition_id": ["a", "b", "single", "pair", "c", "single"],
            "condition_control_for": ["single;pair", "single", "", "", "single", ""],
            "condition_control": ["untreated", "untreated", "", "", "untreated", ""],
            "condition_drugs": ["none", "", "drug", "a;b", "", "drug"],
            "condition_dose": ["", pd.NA, "0.5", "1", None, " "],
            "condition_dose_unit": ["", "", "uM", "nM", "", ""],
        }
    )
    result = extract_exposure_records(samples, table_kind="samples")
    assert result["control_arm_id"].tolist() == ["", "", "a;b", "a", "a", "", "c"]
    assert result["dose_value"].dropna().tolist() == [0.5]
    assert result["dose_unit"].tolist() == ["", "", "uM", "", "", "", ""]
    assert result.loc[0, "exposure_status"] == "explicitly_untreated"

    contrasts = pd.DataFrame(
        {
            "study_id": ["study", "study"],
            "arm_id": ["baseline", "single"],
            "control_arm_id": ["", "baseline"],
            "drugs": ["none", "drug"],
            "dose": [np.nan, 0.5],
            "dose_unit": ["", "uM"],
            "control_role": ["untreated", ""],
        }
    )
    result = query_exposure_evidence(ms_samples=contrasts, compound="drug")
    assert result["control_arm_id"].tolist() == ["baseline"]
    assert result["dose_value"].tolist() == [0.5]


def test_sample_control_role_and_axis_specific_absence_do_not_imply_untreated():
    samples = pd.DataFrame(
        {
            "condition_id": ["control", "unknown", "construct", "both"],
            "condition_control": ["positive", "", "", ""],
            "condition_drugs": ["", "none", "none", "agent"],
            "condition_transfection": ["", "", "construct", ""],
            "condition_transduction": ["", "", "", "vector"],
            "condition_dose": ["", "", "", "10"],
            "condition_dose_unit": ["", "", "", "nM"],
        }
    )
    result = query_exposure_evidence(ms_samples=samples)
    assert result["exposure_status"].tolist() == ["unreported"] * 2 + ["exposed"] * 3
    assert result["exposure_agent"].tolist() == ["", "", "construct", "agent", "vector"]
    assert result["dose_value"].isna().all()
    assert result["dose_unit"].eq("").all()


def test_sample_label_takes_precedence_over_per_peptide_locator_for_exposures():
    raw = pd.DataFrame(
        {
            "dataset_id": "study",
            "condition_id": ["treated", "treated", "control"],
            "sample_label": ["agent-treated", "agent-treated", ""],
            "source_locator": ["sheet!R1", "sheet!R2", "sheet!R3"],
            "perturbation_mode": ["inhibitor", "inhibitor", "none"],
            "inhibitor_compound": ["agent", "agent", ""],
            "inhibitor_concentration_um": [0.5, 0.5, np.nan],
        }
    )
    result = query_exposure_evidence(quantitative_ms=raw)
    assert result["source_label"].tolist() == ["agent-treated", "sheet!R3"]
    assert result["dose_value"].dropna().tolist() == [0.5]
    assert result["dose_unit"].tolist() == ["uM", ""]
    assert raw["source_locator"].tolist() == ["sheet!R1", "sheet!R2", "sheet!R3"]


# ---------------------------------------------------------------------------
# #1574 — Specific APC stimulus classification & untreated != resting
# ---------------------------------------------------------------------------


def test_1574_kessler_a20_negative_controls_and_true_lps_preserved():
    ontology = load_cell_lineage_ontology()
    allowed_states = set(ontology["vocabularies"]["activation_state"])

    contrasts = extract_structured_perturbation_contrasts(
        pmids=[39827205, 39475096, 36605211], include_unprofiled=True
    ).set_index("arm_id")

    # Kessler 2025 (PMID 39827205): Amplivant (TLR1/2) & PolyI:C (TLR3) MUST NOT be activated_lps
    assert (
        contrasts.loc["kessler_2025_dc_slp_amplivant", "activation_state"] == "activated_amplivant"
    )
    assert contrasts.loc["kessler_2025_dc_slp_amplivant", "stimulation"] == "Amplivant"
    assert contrasts.loc["kessler_2025_dc_slp_polyic", "activation_state"] == "activated_poly_ic"
    assert contrasts.loc["kessler_2025_dc_slp_polyic", "stimulation"] == "PolyIC"

    # Li 2024 A20 (PMID 39475096): MPLA (TLR4), CpG (TLR9), MDP (NOD2), PBS vehicle
    assert contrasts.loc["pmid_39475096_a20_mpla", "activation_state"] == "activated_mpla"
    assert contrasts.loc["pmid_39475096_a20_mpla", "stimulation"] == "MPLA"
    assert contrasts.loc["pmid_39475096_a20_cpg", "activation_state"] == "activated_cpg"
    assert contrasts.loc["pmid_39475096_a20_cpg", "stimulation"] == "CpG"
    assert contrasts.loc["pmid_39475096_a20_mdp", "activation_state"] == "activated_mdp"
    assert contrasts.loc["pmid_39475096_a20_pbs", "activation_state"] == "cultured"

    # True LPS positive control preserved (PMID 36605211)
    assert (
        contrasts.loc["brito_sierra_2022_modc_aav_vp1_lps", "activation_state"] == "activated_lps"
    )
    assert contrasts.loc["brito_sierra_2022_modc_aav_vp1_lps", "stimulation"] == "LPS"

    # Every arm across the entire committed inventory uses a valid ontology state and
    # every activated_lps arm actually cites LPS/lipopolysaccharide!
    full = extract_structured_perturbation_contrasts(include_unprofiled=True)
    assert set(full["activation_state"]).issubset(allowed_states)
    lps_arms = full[full["activation_state"].eq("activated_lps")]
    # Supplement pp. 2-3 applies the same maturation condition to
    # each donor before the two captures in Figure 1 (#1534).
    peyron = lps_arms[lps_arms.pmid.eq(29025906)]
    assert len(lps_arms) - len(peyron) == 8
    assert len(peyron) == 18
    assert set(peyron.arm_id) == {
        f"peyron_2018_modc_fviii_{donor}_{locus}" for donor in "abcdefghi" for locus in ("dr", "dq")
    }
    assert peyron.stimulation.eq("LPS;dc_maturation").all()
    for _, row in lps_arms.iterrows():
        blob = f"{row['stimulation']} {row['sample_label']}".casefold()
        assert "lps" in blob or "lipopolysaccharide" in blob


def test_1574_stimulus_priority_receptor_only_and_untreated_not_resting():
    # 1. Reviewed stimulus token wins over noisy free text.
    reviewed_wins = classify_cell_lineage(
        cell_name="moDC",
        condition="TLR4 agonist control compared to LPS benchmark",
        condition_stimulation="MPLA",
    )
    assert reviewed_wins.activation_state == "activated_mpla"

    # 2. Named agents map to specific classes, never activated_lps.
    assert (
        classify_cell_lineage(cell_name="moDC", condition="Poly(I:C) 24h").activation_state
        == "activated_poly_ic"
    )
    assert (
        classify_cell_lineage(
            cell_name="moDC", condition="Amplivant conjugated SLP"
        ).activation_state
        == "activated_amplivant"
    )
    assert (
        classify_cell_lineage(cell_name="B cell", condition="CpG ODN 1826").activation_state
        == "activated_cpg"
    )

    # 3. Receptor-only strings use the broader activation class (never activated_lps).
    assert (
        classify_cell_lineage(
            cell_name="moDC", condition="TLR4 agonist stimulated"
        ).activation_state
        == "activated_tlr_agonist"
    )
    assert (
        classify_cell_lineage(cell_name="moDC", condition_stimulation="TLR1/2").activation_state
        == "activated_tlr_agonist"
    )
    assert (
        classify_cell_lineage(cell_name="B cell", condition="PRR adjuvant").activation_state
        == "activated_prr_agonist"
    )

    # 4. No stimulus evidence -> unknown (or cultured if condition_material='cultured').
    assert classify_cell_lineage(cell_name="moDC", condition="").activation_state == "unknown"

    # 5. Bare 'untreated' flag relative to a treatment MUST NOT establish 'resting' on its own!
    assert (
        classify_cell_lineage(cell_name="moDC", condition="untreated").activation_state == "unknown"
    )
    assert (
        classify_cell_lineage(
            cell_name="moDC", condition="untreated control", condition_material="cultured"
        ).activation_state
        == "cultured"
    )
    # Explicit resting/unperturbed still classifies as resting.
    assert (
        classify_cell_lineage(cell_name="moDC", condition="resting baseline").activation_state
        == "resting"
    )

    # 6. Vectorized attach_orthogonal_cell_lineage respects condition_stimulation column.
    vec = attach_orthogonal_cell_lineage(
        pd.DataFrame(
            [
                {"cell_name": "moDC", "condition_stimulation": "Amplivant"},
                {"cell_name": "moDC", "condition_stimulation": "TLR3"},
                {"cell_name": "moDC", "condition": "untreated"},
            ]
        )
    )
    assert vec["activation_state"].tolist() == [
        "activated_amplivant",
        "activated_tlr_agonist",
        "unknown",
    ]


# ---------------------------------------------------------------------------
# #1580 — PMID 39890694 opposite condition-specific calls behind 615 positives
# ---------------------------------------------------------------------------


_COMMENT_LOWER_ONLY = (
    "A positive result was only seen when 1 μg/ml  of the HLA-A*02:01 dimer "
    "was used in the assay. 10 μg/ml was measured as non-reactive."
)
_COMMENT_HIGHER_ONLY = (
    "A positive result was only seen when 10 μg/ml  of the HLA-A*02:01 dimer "
    "was used in the assay. 1 μg/ml was measured as non-reactive."
)
_COMMENT_AMBIGUOUS = (
    "A positive result was seen when 1 or 10 μg/ml  of the HLA-A*02:01 dimer was used in the assay."
)


def test_1580_pmid_39890694_anchor_assays_and_615_cohort_invariants():
    reg = binding_condition_review_registry()
    assert reg["revision"] == "binding_condition_reviews_v1"

    # Build the exact 615-row distribution (130 lower-only + 153 higher-only + 332 ambiguous),
    # anchoring the 3 explicit issue examples (23005167, 23005162, 23005160) plus an unrelated PMID.
    rows: list[dict[str, object]] = [
        {
            "pmid": 39890694,
            "reference_iri": "http://www.iedb.org/reference/1047082",
            "assay_iri": "http://www.iedb.org/assay/23005167",
            "peptide": "ALAAYCLAT",
            "mhc_restriction": "HLA-A*02:01",
            "qualitative_measurement": "Positive",
            "assay_comments": _COMMENT_LOWER_ONLY,
        },
        {
            "pmid": 39890694,
            "reference_iri": "http://www.iedb.org/reference/1047082",
            "assay_iri": "http://www.iedb.org/assay/23005162",
            "peptide": "AIFGPLWVL",
            "mhc_restriction": "HLA-A*02:01",
            "qualitative_measurement": "Positive",
            "assay_comments": _COMMENT_HIGHER_ONLY,
        },
        {
            "pmid": 39890694,
            "reference_iri": "http://www.iedb.org/reference/1047082",
            "assay_iri": "http://www.iedb.org/assay/23005160",
            "peptide": "ACLWMMFLV",
            "mhc_restriction": "HLA-A*02:01",
            "qualitative_measurement": "Positive",
            "assay_comments": _COMMENT_AMBIGUOUS,
        },
    ]
    for i in range(129):
        rows.append(
            {
                "pmid": 39890694,
                "reference_iri": "http://www.iedb.org/reference/1047082",
                "assay_iri": f"http://www.iedb.org/assay/9001{i:04d}",
                "peptide": f"ALAAYC{i:03d}",
                "mhc_restriction": "HLA-A*02:01",
                "qualitative_measurement": "Positive",
                "assay_comments": _COMMENT_LOWER_ONLY,
            }
        )
    for i in range(152):
        rows.append(
            {
                "pmid": 39890694,
                "reference_iri": "http://www.iedb.org/reference/1047082",
                "assay_iri": f"http://www.iedb.org/assay/9002{i:04d}",
                "peptide": f"AIFGPL{i:03d}",
                "mhc_restriction": "HLA-A*02:01",
                "qualitative_measurement": "Positive",
                "assay_comments": _COMMENT_HIGHER_ONLY,
            }
        )
    for i in range(331):
        rows.append(
            {
                "pmid": 39890694,
                "reference_iri": "http://www.iedb.org/reference/1047082",
                "assay_iri": f"http://www.iedb.org/assay/9003{i:04d}",
                "peptide": f"ACLWMM{i:03d}",
                "mhc_restriction": "HLA-A*02:01",
                "qualitative_measurement": "Positive",
                "assay_comments": _COMMENT_AMBIGUOUS,
            }
        )
    assert len(rows) == 615

    # Include an unreviewed reference to prove strict reference scoping.
    rows.append(
        {
            "pmid": 12345678,
            "reference_iri": "http://www.iedb.org/reference/9999999",
            "assay_iri": "http://www.iedb.org/assay/11111111",
            "peptide": "SIINFEKL",
            "mhc_restriction": "HLA-A*02:01",
            "qualitative_measurement": "Positive",
            "assay_comments": _COMMENT_LOWER_ONLY,
        }
    )

    expanded = expand_binding_condition_calls(pd.DataFrame(rows))

    # Non-reviewed reference stays untouched (1 row).
    other = expanded[expanded["pmid"] == 12345678]
    assert len(other) == 1
    assert other.iloc[0]["condition_call_status"] == "not_condition_reviewed"
    assert other.iloc[0]["condition_call_scope"] == "published_aggregate_only"

    sub = expanded[expanded["pmid"] == 39890694]
    # 283 resolved pairs (566 rows) + 332 unexpanded ambiguous rows = 898 rows (no extra 3rd aggregate row!)
    assert len(sub) == 283 * 2 + 332

    resolved = sub[sub["condition_call_scope"].eq("condition_specific")]
    ambig = sub[sub["condition_call_status"].eq("ambiguous_unresolved")]
    assert len(resolved) == 566
    assert resolved["assay_iri"].nunique() == 283
    assert int(resolved["condition_qualitative_measurement"].eq("Positive").sum()) == 283
    assert int(resolved["condition_qualitative_measurement"].eq("Negative").sum()) == 283
    assert len(ambig) == 332
    assert set(ambig["condition_call_scope"]) == {"published_aggregate_only"}
    assert ambig["condition_value"].isna().all()

    # Check the three named anchor assays explicitly:
    a_lower = sub[sub["assay_iri"].eq("http://www.iedb.org/assay/23005167")].sort_values(
        "condition_value"
    )
    assert len(a_lower) == 2
    assert a_lower["condition_value"].tolist() == [1.0, 10.0]
    assert a_lower["condition_qualitative_measurement"].tolist() == ["Positive", "Negative"]
    assert set(a_lower["published_aggregate_qualitative_measurement"]) == {"Positive"}
    assert set(a_lower["qualitative_measurement"]) == {"Positive"}
    assert set(a_lower["baseline_condition_status"]) == {"unresolved"}

    a_higher = sub[sub["assay_iri"].eq("http://www.iedb.org/assay/23005162")].sort_values(
        "condition_value"
    )
    assert len(a_higher) == 2
    assert a_higher["condition_value"].tolist() == [1.0, 10.0]
    assert a_higher["condition_qualitative_measurement"].tolist() == ["Negative", "Positive"]
    assert set(a_higher["published_aggregate_qualitative_measurement"]) == {"Positive"}
    assert set(a_higher["baseline_condition_status"]) == {"unresolved"}

    a_ambig = sub[sub["assay_iri"].eq("http://www.iedb.org/assay/23005160")]
    assert len(a_ambig) == 1
    assert a_ambig.iloc[0]["condition_call_status"] == "ambiguous_unresolved"
    assert a_ambig.iloc[0]["published_aggregate_qualitative_measurement"] == "Positive"
    assert a_ambig.iloc[0]["condition_qualitative_measurement"] == "Positive"
    assert pd.isna(a_ambig.iloc[0]["condition_value"])

    # Aggregating back by source assay_iri yields all 615 published positives without double counting!
    by_assay = sub.groupby("assay_iri", sort=False).agg(
        pub_qual=("published_aggregate_qualitative_measurement", "first"),
        any_cond_pos=("condition_qualitative_measurement", lambda s: bool((s == "Positive").any())),
    )
    assert len(by_assay) == 615
    assert int(by_assay["pub_qual"].eq("Positive").sum()) == 615
    assert int(by_assay["any_cond_pos"].sum()) == 615

    # Unrecognized comment drift is explicitly flagged rather than silently misclassified.
    drifted = expand_binding_condition_calls(
        pd.DataFrame(
            [
                {
                    "pmid": 39890694,
                    "reference_iri": "http://www.iedb.org/reference/1047082",
                    "assay_iri": "http://www.iedb.org/assay/99999999",
                    "peptide": "ALAAYCLAT",
                    "mhc_restriction": "HLA-A*02:01",
                    "qualitative_measurement": "Positive",
                    "assay_comments": "Unexpected new upstream wording.",
                }
            ]
        )
    )
    assert drifted.iloc[0]["condition_call_status"] == "upstream_comment_changed_requires_rereview"
