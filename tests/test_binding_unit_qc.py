"""Tests for binding/stability unit-QC flags and canonical study_id fallback (#1142)."""

from __future__ import annotations

import pandas as pd

from hitlist.binding_assay_context import (
    UNIT_REVIEW_COLUMNS,
    binding_unit_review_registry,
    canonical_binding_study_id,
    review_binding_units,
    summarize_binding_unit_reviews,
)
from hitlist.model_training import (
    prepare_affinity_training_data,
    prepare_stability_training_data,
    qualify_binding_measurements,
)


def _sample_binding_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Suspect half-life: reference/1014192 (Ebola iTopia EDS, hours entered as min)
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:1621688",
                "peptide": "SIINFEKLA",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 0.8,
                "pmid": pd.NA,
                "submission_id": "1000426",
                "reference_iri": "http://www.iedb.org/reference/1014192",
                "assay_iri": "http://www.iedb.org/assay/1621688",
                "assay_comments": "This assay was run as part of the Beckman Coulter iTopia EDS.",
                "source": "iedb",
            },
            # Suspect half-life: reference/1014194 (Poxvirus iTopia EDS, hours entered as min)
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:1627861",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 0.7,
                "pmid": pd.NA,
                "submission_id": "1000427",
                "reference_iri": "http://www.iedb.org/reference/1014194",
                "assay_iri": "http://www.iedb.org/assay/1627861",
                "assay_comments": "This assay was run as part of the Beckman Coulter iTopia EDS.",
                "source": "iedb",
            },
            # Same reference 1014192, but IC50 (nM) — must NOT be flagged!
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:1621689",
                "peptide": "SIINFEKLA",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 120.0,
                "pmid": pd.NA,
                "submission_id": "1000426",
                "reference_iri": "http://www.iedb.org/reference/1014192",
                "assay_iri": "http://www.iedb.org/assay/1621689",
                "assay_comments": "This assay was run as part of the Beckman Coulter iTopia EDS.",
                "source": "iedb",
            },
            # Valid null-PMID half-life study in min (DTU large scale stability, 1028293)
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:2000001",
                "peptide": "NLVPMVATV",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/direct/radioactivity",
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 348.0,
                "pmid": pd.NA,
                "submission_id": "1000639",
                "reference_iri": "http://www.iedb.org/reference/1028293",
                "assay_iri": "http://www.iedb.org/assay/2000001",
                "assay_comments": "",
                "source": "iedb",
            },
            # Valid PMID-backed NetMHCstabpan half-life in hours
            {
                "evidence_kind": "binding",
                "evidence_row_id": "netmhcstabpan:1",
                "peptide": "GLCTLVAML",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "scintillation proximity assay",
                "response_measured": "half life",
                "measurement_units": "h",
                "measurement_inequality": "=",
                "quantitative_value": 1.5,
                "pmid": 27402703,
                "submission_id": "",
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/27402703/",
                "assay_iri": "",
                "assay_comments": "",
                "source": "netmhcstabpan",
            },
        ]
    )


def test_binding_unit_review_registry_loads_and_covers_1014192_1014194():
    reg = binding_unit_review_registry()
    assert reg["schema_version"] == 1
    assert reg["revision"] == "binding_unit_reviews_v1"
    refs = {r["reference_iri"] for r in reg["reviews"]}
    assert refs >= {
        "http://www.iedb.org/reference/1014192",
        "http://www.iedb.org/reference/1014194",
    }


def test_review_binding_units_flags_suspect_half_lives_without_mutating_values():
    df = _sample_binding_rows()
    reviewed = review_binding_units(df)
    assert set(UNIT_REVIEW_COLUMNS) <= set(reviewed.columns)

    # Values and units are preserved verbatim (never rescaled or dropped).
    assert reviewed["quantitative_value"].tolist() == df["quantitative_value"].tolist()
    assert reviewed["measurement_units"].tolist() == df["measurement_units"].tolist()

    flags = reviewed["unit_qc_flag"].tolist()
    assert flags == [
        "unit_suspect_hours_as_minutes",
        "unit_suspect_hours_as_minutes",
        "",
        "",
        "",
    ]
    assert reviewed["unit_review_status"].tolist() == [
        "unit_suspect_hours_as_minutes",
        "unit_suspect_hours_as_minutes",
        "not_unit_reviewed",
        "not_unit_reviewed",
        "not_unit_reviewed",
    ]
    assert all(reviewed.loc[[0, 1], "unit_review_note"].str.len() > 20)

    summary = summarize_binding_unit_reviews(reviewed)
    assert summary["n_rows"] == 5
    assert summary["n_flagged_rows"] == 2
    assert summary["by_unit_qc_flag"] == {"unit_suspect_hours_as_minutes": 2}


def test_review_binding_units_flags_upstream_unit_drift():
    df = _sample_binding_rows().iloc[[0]].copy()
    df["measurement_units"] = "h"
    reviewed = review_binding_units(df)
    assert reviewed["unit_qc_flag"].iloc[0] == "upstream_unit_changed_requires_rereview"
    assert reviewed["unit_review_status"].iloc[0] == "upstream_unit_changed_requires_rereview"


def test_canonical_binding_study_id_non_empty_and_distinct_on_null_pmids():
    df = pd.DataFrame(
        [
            {"pmid": 27402703, "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/27402703/"},
            {"pmid": pd.NA, "reference_iri": "http://www.iedb.org/reference/1014192"},
            {"pmid": pd.NA, "reference_iri": "http://www.iedb.org/reference/1014194"},
            {"pmid": pd.NA, "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/19734234/"},
            {"pmid": pd.NA, "reference_iri": "https://example.org/study/abc"},
            {"pmid": pd.NA, "reference_iri": "", "submission_id": "1000999"},
            {"pmid": pd.NA, "reference_iri": "", "submission_id": "", "source": "cedar"},
            {"pmid": pd.NA, "reference_iri": "", "submission_id": "", "source": ""},
        ]
    )
    study_ids = canonical_binding_study_id(df).tolist()
    assert study_ids == [
        "pmid:27402703",
        "iedb_ref:1014192",
        "iedb_ref:1014194",
        "pmid:19734234",
        "ref:https://example.org/study/abc",
        "iedb_submission:1000999",
        "source:cedar",
        "unknown_study",
    ]
    assert all(isinstance(s, str) and len(s) > 0 for s in study_ids)
    assert study_ids[1] != study_ids[2]


def test_prepare_stability_and_affinity_preserve_flags_and_study_id():
    df = _sample_binding_rows()
    qualified = qualify_binding_measurements(df)
    assert "study_id" in qualified.columns
    assert "unit_qc_flag" in qualified.columns
    assert qualified["study_id"].tolist() == [
        "iedb_ref:1014192",
        "iedb_ref:1014194",
        "iedb_ref:1014192",
        "iedb_ref:1028293",
        "pmid:27402703",
    ]

    # Default prepare_stability_training_data keeps suspect rows flagged (does not silently drop).
    stab_default = prepare_stability_training_data(df, species="Homo sapiens")
    assert len(stab_default.accepted) == 4
    assert stab_default.summary["n_unique_studies"] == 4
    assert stab_default.summary["by_unit_qc_flag"] == {"unit_suspect_hours_as_minutes": 2}
    flagged = stab_default.accepted[stab_default.accepted["unit_qc_flag"].ne("")]
    assert set(flagged["study_id"]) == {"iedb_ref:1014192", "iedb_ref:1014194"}
    # Raw values are NOT multiplied by 60.
    assert sorted(flagged["measurement_value"].tolist()) == [0.7, 0.8]

    # Explicit exclude_unit_suspect=True routes flagged rows to excluded with clear reason.
    stab_clean = prepare_stability_training_data(
        df, species="Homo sapiens", exclude_unit_suspect=True
    )
    assert len(stab_clean.accepted) == 2
    assert set(stab_clean.accepted["study_id"]) == {"iedb_ref:1028293", "pmid:27402703"}
    assert (
        stab_clean.summary["by_exclusion_reason"]["unit_qc_flagged:unit_suspect_hours_as_minutes"]
        == 2
    )

    # IC50 row from reference/1014192 stays completely unflagged in affinity table and keeps study_id.
    aff = prepare_affinity_training_data(df, species="Homo sapiens")
    assert len(aff.accepted) == 1
    assert aff.accepted["study_id"].iloc[0] == "iedb_ref:1014192"
    assert aff.accepted["unit_qc_flag"].iloc[0] == ""
