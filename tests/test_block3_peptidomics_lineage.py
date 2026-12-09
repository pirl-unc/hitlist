"""Offline tests for Block 3 quantitative peptidomics & specimen-lineage guards.

Covers:
- #811: PeptidomicsDB qualification, capture-vs-compartment hazards (PPD017/PPD070/PPD016),
        and PEAKS reanalysis provenance
- #817: Nanaware 2024 quantitative grain, accession-token normalization, and DC channel guard
- #705: HLA Ligand Atlas SDRF/inventory specimen-lineage & QC-inclusion audit guard
"""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist.atlas import atlas_specimen_lineage_contract, audit_atlas_sdrf_specimen_lineage
from hitlist.downloads import available_dataset_catalog
from hitlist.lymph_composition import (
    audit_nanaware_accession_token_normalization,
    guard_nanaware_quantity_aggregation,
    nanaware_quantitative_grain_contract,
)
from hitlist.study_qualifications import load_study_contract


def test_peptidomicsdb_contract_and_catalog_registration():
    contract = load_study_contract("peptidomicsdb")
    assert contract["tracked_issue"] == 811
    assert contract["doi"] == "10.1093/nar/gkag1032"
    assert contract["current_n_qualified_native_apc_cohorts"] == 0
    assert contract["ooxml_verified_nonempty_values"] == 63761
    assert (
        contract["metadata_workbooks"]["sample-download.xlsx"]["sha256"]
        == "739fd96bf13f90988cc00548b0250d640a0f97bbf25ecb737b7d89fc165b1f39"
    )
    cat = available_dataset_catalog(category="perturbation_and_calibration")
    assert "peptidomicsdb_metadata" in cat
    assert cat["peptidomicsdb_metadata"]["group"] == "peptidomics_qualification"


def test_nanaware_quantitative_grain_and_accession_normalization_guards():
    contract = nanaware_quantitative_grain_contract()
    assert contract["tracked_issue"] == 817
    assert contract["safe_summed_total_peptide_quantity_established"] is False
    assert contract["dc_declared_replicates"] == {"cervical": 3, "mesenteric": 6}
    assert contract["dc_exported_quantity_channels"] == {"cervical": 3, "mesenteric": 3}
    assert contract["dc_channel_to_replicate_correspondence"] == "unresolved"

    ok = guard_nanaware_quantity_aggregation("representative_charge_feature")
    assert ok["allowed"] is True

    with pytest.raises(ValueError, match="disallowed"):
        guard_nanaware_quantity_aggregation("sum_across_charge_features")
    with pytest.raises(ValueError, match="disallowed"):
        guard_nanaware_quantity_aggregation("pool_db_and_library_as_replicates")
    with pytest.raises(ValueError, match="remains unresolved"):
        guard_nanaware_quantity_aggregation(
            "representative_charge_feature",
            dc_channel_map={"ch1": "cervical_1"},
        )

    norm = audit_nanaware_accession_token_normalization(
        raw_labels=["sp|P02768|ALBU_HUMAN", "P01857|IGHG1_HUMAN", "Q99999"],
        reference_accessions=["P02768", "sp|P01857|IGHG1_HUMAN", "tr|P01857|ALT"],
    )
    assert norm["preserves_original_raw_labels"] is True
    assert norm["substitutes_external_modern_references"] is False
    assert norm["n_exact_raw_matches"] == 0
    assert norm["n_normalized_token_matches"] == 2
    assert norm["n_missing_deposited_references"] == 1
    assert norm["rows"][0]["raw_label"] == "sp|P02768|ALBU_HUMAN"
    assert norm["rows"][0]["candidate_deposited_accessions"] == ["P02768"]
    assert norm["rows"][1]["candidate_deposited_accessions"] == [
        "sp|P01857|IGHG1_HUMAN",
        "tr|P01857|ALT",
    ]


def test_atlas_specimen_lineage_contract_and_audit_guard():
    contract = atlas_specimen_lineage_contract()
    assert contract["tracked_issue"] == 705
    assert contract["crosswalk_snapshot_date"] == "2026-11-10"
    sdrf_meta = contract["pinned_sources"]["PXD019643_community_annotated.sdrf.tsv"]
    assert sdrf_meta["n_rows"] == 1468
    assert sdrf_meta["n_exact_data_file_inventory_matches"] == 1468
    assert sdrf_meta["n_exact_raw_inventory_matches"] == 1466
    assert sdrf_meta["n_exact_peak_inventory_matches"] == 2
    assert contract["n_multi_source_name_primary_groups"] == 5
    assert contract["qc_inclusion_status"] == "unknown"
    assert contract["observation_specimen_status"] == "unknown"
    assert contract["acquisition_independence_verdict"] == "inconclusive"

    sdrf_df = pd.DataFrame(
        [
            {
                "source name": "AUT01-DN17-Heart",
                "comment[data file]": "run1.mzML",
                "donor": "AUT01-DN17",
                "tissue": "Heart",
                "hla_class": "HLA-I",
            },
            {
                "source name": "AUT01-DN17-Duo-A",
                "comment[data file]": "run2.mzML",
                "donor": "AUT01-DN17",
                "tissue": "Duodenum",
                "hla_class": "HLA-II",
            },
            {
                "source name": "AUT01-DN17-Duo-B",
                "comment[data file]": "run3.mzML",
                "donor": "AUT01-DN17",
                "tissue": "duodenum ",
                "hla_class": "HLA-II",
            },
        ]
    )
    inv_df = pd.DataFrame(
        [
            {"fileName": "run1.mzML", "fileCategory": "PEAK"},
            {"fileName": "run2.mzML", "fileCategory": "PEAK"},
            {"fileName": "run3.mzML", "fileCategory": "PEAK"},
            {"fileName": "run1.raw", "fileCategory": "RAW"},
        ]
    )
    groups_df = pd.DataFrame(
        [
            {
                "donor": "AUT01-DN17",
                "tissue": "Heart",
                "hla_class": "HLA-I",
                "n_observations": 1000,
            },
            {
                "donor": "AUT01-DN17",
                "tissue": "Duodenum",
                "hla_class": "HLA-II",
                "n_observations": 500,
            },
        ]
    )
    audit = audit_atlas_sdrf_specimen_lineage(sdrf_df, inv_df, groups_df)
    assert audit["n_exact_unique_data_file_matches"] == 3
    assert audit["n_exact_unique_peak_matches"] == 3
    assert audit["n_exact_unique_raw_matches"] == 0
    assert audit["n_unmatched_peak_files"] == 0

    # Also verify v1.1.0 RAW+PEAK mixed data-file matching (#705, 2026-11-10 snapshot)
    sdrf_raw = sdrf_df.copy()
    sdrf_raw.loc[0, "comment[data file]"] = "run1.raw"
    audit_raw = audit_atlas_sdrf_specimen_lineage(sdrf_raw, inv_df, groups_df)
    assert audit_raw["n_exact_unique_data_file_matches"] == 3
    assert audit_raw["n_exact_unique_raw_matches"] == 1
    assert audit_raw["n_exact_unique_peak_matches"] == 2
    assert audit_raw["n_unmatched_peak_files"] == 0
    assert audit["n_multi_source_name_groups"] == 1
    assert audit["n_multi_source_name_observations"] == 500
    assert audit["n_observations_qc_resolved"] == 0
    assert audit["qc_inclusion_status"] == "unknown"
    assert audit["observation_specimen_status"] == "unknown"
    assert audit["acquisition_independence_verdict"] == "inconclusive"

    # Submodule exports remain callable (deprecated top-level shims tested in test_public_api.py)
    assert callable(load_study_contract)
    assert callable(nanaware_quantitative_grain_contract)
    assert callable(atlas_specimen_lineage_contract)
