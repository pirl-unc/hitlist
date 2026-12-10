"""Regression tests for the 15-cohort curation_gap arm-resolution sweep (v2.109.0)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import observations
from hitlist.curation import load_pmid_overrides, parse_elution_condition_targets
from hitlist.export import generate_observations_table

EXPECTED_VERDICTS: dict[int, str] = {
    34391887: "resolved",
    26992070: "resolved",
    27846572: "resolved",
    29314611: "resolved",
    28871256: "resolved",
    18507432: "resolved",
    26768311: "arm_not_recorded",
    29493099: "multi_arm_evidence",
    33936100: "multi_arm_evidence",
    36010968: "multi_arm_evidence",
    34087483: "multi_arm_evidence",
    33043033: "multi_arm_evidence",
    36210013: "multi_arm_evidence",
    29371260: "multi_arm_evidence",
    19748539: "multi_arm_evidence",
}


@pytest.mark.parametrize(("pmid", "expected_verdict"), sorted(EXPECTED_VERDICTS.items()))
def test_settled_cohorts_carry_verdict_note_and_statement_map(
    pmid: int, expected_verdict: str
) -> None:
    overrides = load_pmid_overrides()
    entry = overrides[pmid]
    assert entry.get("arm_resolution") == expected_verdict
    assert len(str(entry.get("arm_resolution_note") or "")) > 40
    elution_map = entry.get("elution_condition_ids")
    assert isinstance(elution_map, dict) and elution_map


def test_komov_2021_splits_ifng_and_ifnb1_arms() -> None:
    entry = load_pmid_overrides()[34087483]
    by_cid = {s["condition_id"]: s for s in entry["ms_samples"]}
    assert set(by_cid) == {
        "breast_adenocarcinoma_cell_line_untreated",
        "breast_adenocarcinoma_cell_line_ifn_gamma",
        "breast_adenocarcinoma_cell_line_ifn_beta",
    }
    assert by_cid["breast_adenocarcinoma_cell_line_ifn_gamma"]["condition_cytokines"] == "IFNG"
    assert by_cid["breast_adenocarcinoma_cell_line_ifn_beta"]["condition_cytokines"] == "IFNB1"
    assert by_cid["breast_adenocarcinoma_cell_line_ifn_gamma"]["condition_status"] == "annotated"
    assert by_cid["breast_adenocarcinoma_cell_line_ifn_beta"]["condition_status"] == "annotated"


def test_gutierrez_hoffmann_2020_includes_lta_arm() -> None:
    entry = load_pmid_overrides()[33043033]
    by_cid = {s["condition_id"]: s for s in entry["ms_samples"]}
    assert "dcs_lta_stimulation" in by_cid
    assert by_cid["dcs_lta_stimulation"]["condition_stimulation"] == "LTA"


def test_exclusive_contrast_studies_preserve_not_detected_negatives() -> None:
    overrides = load_pmid_overrides()
    for pmid in (33936100, 19748539):
        elution_map = overrides[pmid]["elution_condition_ids"]
        has_not_detected = any(
            bool(parse_elution_condition_targets(spec, pmid=pmid)[1])
            for spec in elution_map.values()
        )
        assert has_not_detected, f"PMID {pmid} should encode explicit not_detected arms"


def test_spencer_2015_monoallelic_pairs_share_sample_group() -> None:
    entry = load_pmid_overrides()[26768311]
    groups: dict[str, list[str]] = {}
    for sample in entry["ms_samples"]:
        sg = sample.get("sample_group")
        assert sg
        groups.setdefault(sg, []).append(sample["condition_id"])
    assert len(groups) == 5
    assert all(len(cids) == 2 for cids in groups.values())


def test_synthetic_replay_fixes_ritz_sera_and_routes_arms(tmp_path, monkeypatch) -> None:
    rows = [
        {
            "peptide": "SIINFEKLA",
            "pmid": 26992070,
            "mhc_restriction": "HLA-A*02:01;HLA-A*24:02;HLA-B*15:11;HLA-B*35:01;HLA-C*03:03",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "mononuclear cell",
            "source_tissue": "blood",
            "antigen_processing_comments": "",
            "assay_comments": (
                "Class I ligands were eluted from soluble MHC obtained from the sera "
                "of melanoma patients."
            ),
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
        {
            "peptide": "SIINFEKLB",
            "pmid": 34391887,
            "mhc_restriction": "HLA-A*01:01;HLA-A*03:01;HLA-B*07:02;HLA-C*07:02",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "epithelial cell",
            "source_tissue": "skin",
            "antigen_processing_comments": "",
            "assay_comments": "The epitope was observed on 3784Mel cells.",
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
        {
            "peptide": "SIINFEKLC",
            "pmid": 34087483,
            "mhc_restriction": "HLA class I",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "epithelial cell",
            "source_tissue": "breast",
            "antigen_processing_comments": "",
            "assay_comments": "The epitope was eluted from IFN-B treated cells.",
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
        {
            "peptide": "SIINFEKLD",
            "pmid": 33043033,
            "mhc_restriction": "HLA class II",
            "mhc_class": "II",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "dendritic cell",
            "source_tissue": "blood",
            "antigen_processing_comments": "",
            "assay_comments": (
                "The epitope was eluted from cells stimulated with LTA from Staphylococcus aureus."
            ),
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
        {
            "peptide": "SIINFEKLE",
            "pmid": 26768311,
            "mhc_restriction": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "HeLa cell (epithelial cell)",
            "source_tissue": "uterine cervix",
            "antigen_processing_comments": "",
            "assay_comments": "The epitope was eluted from virus-infected cells.",
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
        {
            "peptide": "SIINFEKLF",
            "pmid": 26768311,
            "mhc_restriction": "HLA-A*01:01",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source": "iedb",
            "is_binding_assay": False,
            "assay_method": "mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "cell_name": "HeLa cell (epithelial cell)",
            "source_tissue": "uterine cervix",
            "antigen_processing_comments": "",
            "assay_comments": "",
            "restriction_evidence": "curated",
            "attributed_sample_label": "",
        },
    ]
    path = tmp_path / "obs_sweep.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    monkeypatch.setattr(observations, "observations_path", lambda: path)
    out = generate_observations_table(exclude_non_peptide_ligand=False).set_index("peptide")

    assert out.loc["SIINFEKLA", "condition_id"] == "melanoma_patient_sera"
    assert out.loc["SIINFEKLB", "condition_id"] == "qi_2021_melanoma_lines"
    assert out.loc["SIINFEKLC", "condition_id"] == "breast_adenocarcinoma_cell_line_ifn_beta"
    assert out.loc["SIINFEKLD", "condition_id"] == "dcs_lta_stimulation"
    assert out.loc["SIINFEKLE", "condition_id"] == "hela_shla_hla_a_02_01_vaccinia_vacv"
    assert out.loc["SIINFEKLF", "condition_id"] == ""
    assert out.loc["SIINFEKLF", "sample_group"] == "HeLa-sHLA-HLA-A*01:01"
