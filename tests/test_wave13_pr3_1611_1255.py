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

"""Wave 13 PR 3 regression tests for #1611 (all-perturbed shared_multi_arm) and #1255 (study labels)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from hitlist.aggregate import attribute_peptides, summarize_peptide_attribution
from hitlist.processing_assays import (
    load_processing_assays_registry,
    parse_morales_2025_hlag_hcmv,
    parse_murakoshi_2025_kir2dl2_hlac12,
    parse_sim_2021_kir2dl2_3_hlac,
    validate_study_label_metadata,
)
from hitlist.qc import (
    check_study_label_author_consistency,
    extract_study_label_lead_surnames,
    find_registry_studies_by_label,
)
from hitlist.quantitative_ms import load_quantitative_ms_registry

# ---------------------------------------------------------------------------
# #1611 — summarize_peptide_attribution() all-perturbed shared_multi_arm rows
# ---------------------------------------------------------------------------


def _make_attributed_row(
    peptide: str,
    *,
    arm_condition_linkage: str = "shared_multi_arm",
    intervention_type: str = "",
    intervention_types: object = "",
    is_control_arm: bool = False,
    profiled: str = "true",
    antigen_expression_mode: str = "endogenous",
) -> dict[str, object]:
    return {
        "peptide": peptide,
        "ms_evidence_status": "matched",
        "ms_attribution_tier": "exact_requested_mhc",
        "matched_requested_alleles": "HLA-A*02:01",
        "mhc_restriction_normalized": "HLA-A*02:01",
        "mhc_resolution": "exact_allele",
        "donor_set_alleles": "",
        "is_monoallelic": False,
        "is_predicted_restriction": False,
        "restriction_evidence": "direct",
        "mhc_allele_set_completeness": "complete",
        "mhc_typing_resolution": "4-digit",
        "antigen_expression_mode": antigen_expression_mode,
        "pmid": 99990001,
        "src_cancer": False,
        "src_adjacent_to_tumor": False,
        "src_activated_apc": False,
        "src_healthy_tissue": True,
        "is_vital_organ": False,
        "canonical_organ": "",
        "src_healthy_thymus": False,
        "src_healthy_reproductive": False,
        "src_healthy_reproductive_female": False,
        "src_healthy_reproductive_male": False,
        "src_cell_line": False,
        "src_ebv_lcl": False,
        "src_ex_vivo": True,
        "arm_id": pd.NA,
        "condition_id": pd.NA,
        "supported_condition_ids": "arm_a;arm_b",
        "arm_condition_linkage": arm_condition_linkage,
        "intervention_type": intervention_type,
        "intervention_types": intervention_types,
        "is_control_arm": is_control_arm,
        "control_role": "",
        "condition_status": "specified",
        "profiled": profiled,
        "epitope_mutation_raw": "",
    }


def test_1611_all_perturbed_shared_multi_arm_counted():
    attributed = pd.DataFrame(
        [
            # All-perturbed shared_multi_arm (the #1611 case: 9,516 rows in observations.parquet)
            _make_attributed_row(
                "PEPTIDEA",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="cytokine;maturation",
            ),
            # Another all-perturbed shared_multi_arm across drug + infection
            _make_attributed_row(
                "PEPTIDEA",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="infection;small_molecule_drug",
            ),
            # Shared across perturbed + unperturbed_control: MUST NOT count as perturbed
            _make_attributed_row(
                "PEPTIDEB",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="small_molecule_drug;unperturbed_control",
            ),
            # Shared across perturbed + unresolved: MUST NOT count as perturbed
            _make_attributed_row(
                "PEPTIDEC",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="cytokine;unresolved",
            ),
            # Shared across perturbed + mixed: MUST NOT count as perturbed
            _make_attributed_row(
                "PEPTIDED",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="cytokine;mixed",
            ),
            # Single arm explicitly marked mixed: MUST count as ambiguous, not perturbed
            _make_attributed_row(
                "PEPTIDEE",
                arm_condition_linkage="direct_sample_condition",
                intervention_type="mixed",
                intervention_types="cytokine;maturation",
            ),
            # True multi_arm_ambiguous with empty intervention_types
            _make_attributed_row(
                "PEPTIDEF",
                arm_condition_linkage="multi_arm_ambiguous",
                intervention_type="",
                intervention_types="",
            ),
            # Nullable NA intervention_types with empty intervention_type (pandas 3 safety)
            _make_attributed_row(
                "PEPTIDEG",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types=pd.NA,
            ),
            # Direct scalar perturbed arm still counts
            _make_attributed_row(
                "PEPTIDEH",
                arm_condition_linkage="direct_sample_condition",
                intervention_type="cytokine",
                intervention_types="cytokine",
            ),
        ]
    )

    summary = summarize_peptide_attribution(attributed).set_index("peptide")

    assert summary.loc["PEPTIDEA", "n_perturbed_observations"] == 2
    assert summary.loc["PEPTIDEA", "n_shared_multi_arm_observations"] == 2
    assert summary.loc["PEPTIDEA", "n_ambiguous_arm_observations"] == 0
    assert summary.loc["PEPTIDEA", "n_unperturbed_control_observations"] == 0

    assert summary.loc["PEPTIDEB", "n_perturbed_observations"] == 0
    assert summary.loc["PEPTIDEB", "n_shared_multi_arm_observations"] == 1
    assert summary.loc["PEPTIDEB", "n_ambiguous_arm_observations"] == 0

    assert summary.loc["PEPTIDEC", "n_perturbed_observations"] == 0
    assert summary.loc["PEPTIDED", "n_perturbed_observations"] == 0

    assert summary.loc["PEPTIDEE", "n_perturbed_observations"] == 0
    assert summary.loc["PEPTIDEE", "n_ambiguous_arm_observations"] == 1

    assert summary.loc["PEPTIDEF", "n_perturbed_observations"] == 0
    assert summary.loc["PEPTIDEF", "n_ambiguous_arm_observations"] == 1

    assert summary.loc["PEPTIDEG", "n_perturbed_observations"] == 0
    assert summary.loc["PEPTIDEH", "n_perturbed_observations"] == 1


def test_1611_missing_intervention_type_column_uses_intervention_types():
    attributed = pd.DataFrame(
        [
            _make_attributed_row(
                "ONLYTYPES",
                arm_condition_linkage="shared_multi_arm",
                intervention_type="",
                intervention_types="cytokine;maturation",
            ),
        ]
    ).drop(columns=["intervention_type"])

    summary = summarize_peptide_attribution(attributed).set_index("peptide")
    assert summary.loc["ONLYTYPES", "n_perturbed_observations"] == 1
    assert summary.loc["ONLYTYPES", "n_unperturbed_control_observations"] == 0


def test_1611_end_to_end_attribute_peptides_and_summarize():
    obs = pd.DataFrame(
        [
            {
                "peptide": "KLQCVDLHV",
                "mhc_restriction": "HLA-A*02:01",
                "host_mhc_types": "",
                "mhc_class": "I",
                "pmid": 99990002,
                "src_cancer": False,
                "src_healthy_tissue": False,
                "src_cell_line": True,
                "src_ex_vivo": False,
                "arm_id": pd.NA,
                "condition_id": pd.NA,
                "supported_condition_ids": "dc_ifng;dc_matured",
                "arm_condition_linkage": "shared_multi_arm",
                "intervention_type": "",
                "intervention_types": "cytokine;maturation",
                "is_control_arm": False,
                "control_role": "",
                "condition_status": "specified",
                "profiled": "true",
                "antigen_expression_mode": "endogenous",
            }
        ]
    )
    candidates = pd.DataFrame([{"peptide": "KLQCVDLHV", "mhc_allele": "HLA-A*02:01"}])
    attributed = attribute_peptides(candidates, observations=obs)
    summary = summarize_peptide_attribution(attributed)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_ms_observations"] == 1
    assert row["n_shared_multi_arm_observations"] == 1
    assert row["n_perturbed_observations"] == 1
    assert row["n_ambiguous_arm_observations"] == 0
    assert row["n_unperturbed_control_observations"] == 0
    assert row["intervention_types"] == "cytokine;maturation"


# ---------------------------------------------------------------------------
# #1255 — Five registry study_label PubMed corrections, aliases, and QC check
# ---------------------------------------------------------------------------


_EXPECTED_1255_RECORDS = [
    (
        "processing_assays",
        "murakoshi_2025_kir2dl2_hlac12",
        41198628,
        "Chikata 2025",
        "Murakoshi 2025",
        "7458c3c6b5039f0b3b7127160931e5bfcd1911a63c813e07e64ed9d91b045848",
    ),
    (
        "processing_assays",
        "sim_2021_kir2dl2_3_hlac",
        33846289,
        "Moradi 2021",
        "Sim 2021",
        "dcebb1ed9a819ec4fdf315b10a8dccdd2b967e7ad24bd14a510005bb4c26abb2",
    ),
    (
        "processing_assays",
        "morales_2025_hlag_hcmv",
        40347012,
        "Altadill 2025",
        "Morales 2025",
        "793e936ab6b5c8c7f9b59d435f0db7b5e4456ab965ff8808de30e1be6c87e2fc",
    ),
    (
        "processing_assays",
        "dieseth_2008_salmon_sasa_uba",
        18206244,
        "Zhao 2008",
        "Dieseth 2008",
        None,
    ),
    (
        "quantitative_ms",
        "chong_2022_uorf_cancer_atlas",
        35239002,
        "Nelde 2022",
        "Chong 2022",
        None,
    ),
]


def test_1255_registry_labels_aliases_and_preserved_pins():
    proc_reg = load_processing_assays_registry()
    qms_reg = load_quantitative_ms_registry()
    regs = {"processing_assays": proc_reg, "quantitative_ms": qms_reg}

    for reg_name, ds_id, pmid, new_prefix, legacy_prefix, expected_sha in _EXPECTED_1255_RECORDS:
        entry = regs[reg_name][ds_id]
        assert int(entry["pmid"]) == pmid
        assert str(entry["study_label"]).startswith(new_prefix)
        aliases = entry.get("study_label_aliases") or []
        assert any(str(a).startswith(legacy_prefix) for a in aliases)
        if expected_sha is not None:
            shas = {asset["sha256"] for asset in entry["source_assets"]}
            assert expected_sha in shas


def test_1255_validate_study_label_metadata_errors():
    validate_study_label_metadata(
        "ok_ds",
        {
            "study_label": "Chikata 2025 — example",
            "study_label_aliases": ["Murakoshi 2025 — example"],
            "study_label_kind": "author",
        },
    )
    with pytest.raises(ValueError, match="study_label_kind"):
        validate_study_label_metadata("bad_kind", {"study_label_kind": "unknown_kind"})
    with pytest.raises(ValueError, match="must be a list"):
        validate_study_label_metadata("bad_type", {"study_label_aliases": "Murakoshi 2025"})
    with pytest.raises(ValueError, match="non-empty string"):
        validate_study_label_metadata("empty_alias", {"study_label_aliases": ["   "]})
    with pytest.raises(ValueError, match="duplicates study_label"):
        validate_study_label_metadata(
            "dup_primary",
            {
                "study_label": "Chikata 2025 — test",
                "study_label_aliases": ["Chikata 2025 — test"],
            },
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_study_label_metadata(
            "dup_alias",
            {"study_label_aliases": ["Legacy 2025", "Legacy 2025"]},
        )


def test_1255_parsers_emit_updated_study_labels_and_preserve_dataset_ids(tmp_path: Path):
    # 1. Chikata 2025 (murakoshi_2025_kir2dl2_hlac12)
    mura_wb = openpyxl.Workbook()
    ws = mura_wb.active
    assert ws is not None
    ws.title = "Fig4"
    ws.append(["Fig.4a", "PolIY10", None, None, None])
    ws.append([None, "Concentration (mM)", "KIR2DL2", "KIR3DL3", "KIR2DS2"])
    ws.append([None, 1.7, 10.5, 4.2, 1.1])
    mura_path = tmp_path / "mura.xlsx"
    mura_wb.save(mura_path)
    df_mura = parse_murakoshi_2025_kir2dl2_hlac12(mura_path)
    assert not df_mura.empty
    assert set(df_mura["dataset_id"]) == {"murakoshi_2025_kir2dl2_hlac12"}
    assert all(str(v).startswith("Chikata 2025") for v in df_mura["study_label"])

    # 2. Moradi 2021 (sim_2021_kir2dl2_3_hlac)
    sim_wb = openpyxl.Workbook()
    ws_sim = sim_wb.active
    assert ws_sim is not None
    ws_sim.title = "Fig3B"
    ws_sim.append(
        ["Mutant", "L2_1", "L2_2", "L2_3", "L2_4", "L2_5", "L3_1", "L3_2", "L3_3", "L3_4"]
    )
    ws_sim.append(["WT", 1.0, 0.9, 1.1, 1.0, 1.0, 0.4, 0.5, 0.45, 0.42])
    sim_path = tmp_path / "sim.xlsx"
    sim_wb.save(sim_path)
    df_sim = parse_sim_2021_kir2dl2_3_hlac(sim_path)
    assert not df_sim.empty
    assert set(df_sim["dataset_id"]) == {"sim_2021_kir2dl2_3_hlac"}
    assert all(str(v).startswith("Moradi 2021") for v in df_sim["study_label"])

    # 3. Altadill 2025 (morales_2025_hlag_hcmv)
    s002_wb = openpyxl.Workbook()
    ws_s002 = s002_wb.active
    assert ws_s002 is not None
    ws_s002.append(["Table S3"])
    ws_s002.append([])
    ws_s002.append(["Name", "Sequence", "Len", "Protein", "Start", "End", "Score"])
    ws_s002.append(["UL40_1", "VMAPRTLIL", 9, "UL40", 15, 23, 99.0])
    s002_path = tmp_path / "TAN-105-e70089-s002.xlsx"
    s002_wb.save(s002_path)
    zpath = tmp_path / "morales.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(s002_path, arcname="TAN-105-e70089-s002.xlsx")
    df_alt = parse_morales_2025_hlag_hcmv(zpath)
    assert not df_alt.empty
    assert set(df_alt["dataset_id"]) == {"morales_2025_hlag_hcmv"}
    assert all(str(v).startswith("Altadill 2025") for v in df_alt["study_label"])


def test_1255_searchable_aliases_find_legacy_and_corrected_names():
    for reg_name, ds_id, pmid, new_prefix, legacy_prefix, _ in _EXPECTED_1255_RECORDS:
        hits_legacy = find_registry_studies_by_label(legacy_prefix)
        assert ds_id in set(hits_legacy["dataset_id"]), (
            f"Legacy query {legacy_prefix!r} missed {ds_id}"
        )
        legacy_row = hits_legacy[hits_legacy["dataset_id"].eq(ds_id)].iloc[0]
        assert legacy_row["registry"] == reg_name
        assert legacy_row["matched_field"] == "study_label_aliases"
        assert int(legacy_row["pmid"]) == pmid

        hits_new = find_registry_studies_by_label(new_prefix)
        assert ds_id in set(hits_new["dataset_id"]), f"New query {new_prefix!r} missed {ds_id}"
        new_row = hits_new[hits_new["dataset_id"].eq(ds_id)].iloc[0]
        assert new_row["matched_field"] == "study_label"

        hits_id = find_registry_studies_by_label(ds_id)
        assert ds_id in set(hits_id["dataset_id"])


def test_1255_citation_consistency_check_semantics():
    pubmed_authors = {
        41198628: ["Chikata T", "Kuroki K", "Takiguchi M"],
        33846289: ["Moradi S", "Stankovic S", "Vivian JP"],
        40347012: ["Altadill M", "Álvarez I", "López-Botet M"],
        18206244: ["Zhao H", "Hermsen T", "Savelkoul HF"],
        35239002: ["Nelde A", "Flötotto L", "Wethmar K"],
        # Verified co-author case cited explicitly in #1255:
        42064070: ["Aggio JB", "Wacker M", "Guo W", "Altenburg AF", "Boyle LH"],
        # Non-author resource/journal/cell-line/cohort cases:
        29145643: ["Rawlings ND", "Barrett AJ"],
        41459947: ["Xu C", "Li Y"],
        40189142: ["Nikopaschou M", "Stratikos E"],
        42653321: ["Comdühr S", "Bauer J"],
        # Diacritics & nobiliary surname cases:
        29774024: ["Álvaro-Benito M", "Freund C"],
        36185575: ["de Beijer MTA", "Buschow SI"],
    }

    # 1. Live registries pass with zero errors on all supplied PMIDs.
    live_report = check_study_label_author_consistency(pubmed_authors)
    supplied = live_report[live_report["pmid"].isin(pubmed_authors)]
    assert (supplied["severity"] == "error").sum() == 0

    by_id = supplied.set_index("dataset_id")
    for _, ds_id, _, _, _, _ in _EXPECTED_1255_RECORDS:
        assert by_id.loc[ds_id, "status"] == "first_author_match"
        assert by_id.loc[ds_id, "severity"] == "info"

    # Altenburg 2026 on Aggio (PMID 42064070) is a verified co-author, NOT an error.
    assert by_id.loc["altenburg_2026_mouse_tapbpr", "status"] == "coauthor_match"
    assert by_id.loc["altenburg_2026_mouse_tapbpr", "severity"] == "info"

    live_warn = check_study_label_author_consistency(
        pubmed_authors, warn_non_first_author=True
    ).set_index("dataset_id")
    assert live_warn.loc["altenburg_2026_mouse_tapbpr", "severity"] == "warn"

    # Consortium / resource / journal / cell-line / cohort labels are allowed cleanly.
    for non_author_id in (
        "merops_2022_endolysosomal_proteases",
        "cagi_2026_cyhv2_mhcii",
        "a375_2025_erap1_ko_inh",
        "psoriatic_arthritis_2026_pasef",
    ):
        assert by_id.loc[non_author_id, "status"] == "consortium_or_non_author_label"
        assert by_id.loc[non_author_id, "severity"] == "info"

    # Diacritics and nobiliary prefixes match cleanly.
    assert by_id.loc["alvaro_benito_2018_hla_dm", "status"] == "first_author_match"
    assert by_id.loc["de_beijer_2022_hbv_hepatocytes", "status"] == "first_author_match"

    # 2. The five pre-fix legacy labels ARE caught as severity="error".
    legacy_registry = {
        "legacy": {
            "murakoshi_2025_kir2dl2_hlac12": {
                "pmid": 41198628,
                "study_label": "Murakoshi 2025 — KIR2DL2/KIR2DL3/KIR2DS2",
            },
            "sim_2021_kir2dl2_3_hlac": {
                "pmid": 33846289,
                "study_label": "Sim 2021 — KIR2DL2 vs KIR2DL3",
            },
            "morales_2025_hlag_hcmv": {
                "pmid": 40347012,
                "study_label": "Morales 2025 — HLA-G*01:01 HCMV",
            },
            "dieseth_2008_salmon_sasa_uba": {
                "pmid": 18206244,
                "study_label": "Dieseth 2008 — Atlantic salmon",
            },
            "chong_2022_uorf_cancer_atlas": {
                "pmid": 35239002,
                "study_label": "Chong 2022 — uORF cancer atlas",
            },
            "consortium_custom": {
                "pmid": 35239002,
                "study_label": "ImmunoPept Consortium 2022 — atlas",
            },
            "explicit_consortium_kind": {
                "pmid": 35239002,
                "study_label": "AtlasGroup 2022 — atlas",
                "study_label_kind": "consortium",
            },
            "documented_transliteration": {
                "pmid": 18206244,
                "study_label": "Chao 2008 — transliteration alias test",
                "author_surname_aliases": ["Chao"],
            },
        }
    }
    legacy_report = check_study_label_author_consistency(
        pubmed_authors,
        registries=legacy_registry,
        consortium_names={"ImmunoPept Consortium"},
    ).set_index("dataset_id")

    for _, ds_id, _, _, _, _ in _EXPECTED_1255_RECORDS:
        assert legacy_report.loc[ds_id, "status"] == "author_not_in_pubmed_list"
        assert legacy_report.loc[ds_id, "severity"] == "error"

    assert legacy_report.loc["consortium_custom", "status"] == "consortium_or_non_author_label"
    assert (
        legacy_report.loc["explicit_consortium_kind", "status"] == "consortium_or_non_author_label"
    )
    assert legacy_report.loc["documented_transliteration", "status"] == "documented_alias_match"
    assert legacy_report.loc["documented_transliteration", "severity"] == "info"

    # Caller-supplied documented_aliases also resolves cleanly.
    aliased = check_study_label_author_consistency(
        pubmed_authors,
        registries={
            "legacy": {
                "chong_2022_uorf_cancer_atlas": legacy_registry["legacy"][
                    "chong_2022_uorf_cancer_atlas"
                ]
            }
        },
        documented_aliases={"chong_2022_uorf_cancer_atlas": ["Chong"]},
    )
    assert aliased.iloc[0]["status"] == "documented_alias_match"
    assert aliased.iloc[0]["severity"] == "info"

    # Lead-surname extractor sanity checks.
    assert extract_study_label_lead_surnames("Rappazzo, Huisman & Birnbaum 2020 — yeast") == [
        "Rappazzo",
        "Huisman",
        "Birnbaum",
    ]
    assert extract_study_label_lead_surnames("Holec et al. 2025 (Birnbaum Lab) — yeast") == [
        "Holec"
    ]
    assert extract_study_label_lead_surnames("MEROPS 12 — proteases") == []
    assert extract_study_label_lead_surnames("A-375 2025 — ERAP1") == []
