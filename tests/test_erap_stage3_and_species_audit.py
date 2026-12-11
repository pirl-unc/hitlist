"""Regression & completeness tests for Stage 3 ERAP1/2 (#1094) and #13/#7 species curation (v2.113.0)."""

from __future__ import annotations

import math

import openpyxl
import pytest

from hitlist.curation import load_pmid_overrides, ms_excluded_pmids
from hitlist.processing_assays import load_processing_assays_registry
from hitlist.quantitative_ms import (
    load_quantitative_ms_registry,
    parse_a375_2025_bulk_proteome,
)


def test_a375_2025_registry_carries_verified_hfx_instrument_and_pxd060572_assets() -> None:
    reg = load_quantitative_ms_registry()
    entry = reg["a375_2025_erap1_ko_inh"]
    assert entry["pmid"] == 40189142
    assert entry["instrument"] == "Q Exactive HF-X"
    assert set(entry["source_accessions"]) >= {
        "PXD054491",
        "PXD054494",
        "PXD060572",
        "PXD060575",
        "PMC12136889",
    }
    assert "matched_bulk_proteomics" in entry["measured_pools"]
    pool_ov = entry["pool_overrides"]["matched_bulk_proteomics"]
    assert pool_ov["processing_pathway"] == "bulk_proteome"
    assert pool_ov["mhc_construct"] == "none"
    assert pool_ov["extraction_method"] == "whole_cell_lysate"
    assert pool_ov["prep_protocol"] == "enzymatic_digest"
    assert pool_ov["ip_antibody"] == "none"
    assert pool_ov["search_engine"] == "DIA-NN"

    assets_by_name = {a["filename"]: a for a in entry["source_assets"]}
    assert {
        "mmc2.xlsx",
        "Stratikos_30431_181224_report.pg_matrix.tsv",
        "KEY_30431.xlsx",
    } <= set(assets_by_name)
    for asset in assets_by_name.values():
        assert len(str(asset["sha256"])) == 64
        assert str(asset["url"]).startswith("https://")


def test_parse_a375_2025_bulk_proteome_preserves_unimputed_missing_and_pool_metadata(
    tmp_path,
) -> None:
    key_xlsx = tmp_path / "KEY_30431.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Raw File Number", "Biological Sample"])
    ws.append([15476, "WT_1"])
    ws.append([15480, "Compound_1"])
    ws.append([15484, "ERAP1_KO_1"])
    wb.save(key_xlsx)

    pg_tsv = tmp_path / "Stratikos_30431_181224_report.pg_matrix.tsv"
    pg_tsv.write_text(
        "\t".join(
            [
                "Protein.Group",
                "Protein.Names",
                "Genes",
                "First.Protein.Description",
                r"Y:\HF_X_2022\Stratikos_30431\15476_1.raw",
                r"Y:\HF_X_2022\Stratikos_30431\15480_2.raw",
                r"Y:\HF_X_2022\Stratikos_30431\15484_3.raw",
            ]
        )
        + "\n"
        + "\t".join(["P04406", "G3P_HUMAN", "GAPDH", "Glyceraldehyde", "123456.5", "", "98765.0"])
        + "\n"
        + "\t".join(["Q9NZ08", "ERAP1_HUMAN", "ERAP1", "ERAP1", "55000.0", "51000.0", "NaN"])
        + "\n",
        encoding="utf-8",
    )

    df = parse_a375_2025_bulk_proteome(pg_tsv, key_xlsx)
    assert len(df) == 6
    assert set(df["measured_pool"]) == {"matched_bulk_proteomics"}
    assert set(df["processing_pathway"]) == {"bulk_proteome"}
    assert set(df["mhc_construct"]) == {"none"}
    assert set(df["extraction_method"]) == {"whole_cell_lysate"}
    assert set(df["prep_protocol"]) == {"enzymatic_digest"}
    assert set(df["ip_antibody"]) == {"none"}
    assert set(df["search_engine"]) == {"DIA-NN"}
    assert set(df["instrument"]) == {"Q Exactive HF-X"}
    assert set(df["mhc_class"]) == {""}
    assert set(df["mhc_allele_set"]) == {""}
    assert set(df["peptide"]) == {""}
    assert set(df["condition_id"]) == {
        "a375_wt",
        "a375_erap1_inhibitor_10um",
        "a375_erap1_ko",
    }

    # Check unimputed NaN/blank rows remain explicitly missing & retained_non_observed
    missing_rows = df[df["value_status"] == "missing"]
    assert len(missing_rows) == 2
    assert set(missing_rows["eligibility_status"]) == {"retained_non_observed"}
    assert all(math.isnan(v) for v in missing_rows["quantitative_value"])

    # Check ERAP1 KO row has expected biological/technical replicate & control link
    ko_gapdh = df[
        (df["condition_id"] == "a375_erap1_ko")
        & (df["parent_protein_raw"].str.startswith("P04406"))
    ]
    assert len(ko_gapdh) == 1
    row = ko_gapdh.iloc[0]
    assert row["control_condition_id"] == "a375_wt"
    assert row["biological_replicate"] == "1"
    assert row["technical_replicate"] == "3"
    assert row["run_id"] == "15484_3"
    assert row["contrast_group_id"] == "a375_2025_erap1_ko_inh_bulk"
    assert row["perturbation_target"] == "ERAP1"
    assert row["perturbation_mode"] == "knockout"
    assert row["source_sha256"] == (
        "c2d886c602931decd0539cae451c480ebe6ca0463b5354f387cc28f7f3bd7d6c"
    )


def test_stage3_erap_1094_all_tracked_studies_accounted_for() -> None:
    proc = load_processing_assays_registry()
    qms = load_quantitative_ms_registry()

    assert proc["maben_2021_erap1_kinetics"]["ingestion_status"] == "ingestible"
    assert (
        proc["evnouchidou_2008_erap1_internal"]["ingestion_status"]
        == "no_public_machine_readable_table"
    )
    for ds_id in (
        "temponeras_2022_erap2i",
        "a375_2025_erap1_ko_inh",
        "tsao_2024_erap_hlae",
        "chen_2020_b51_erap1_kd",
        "sanz_bravo_2018b_erap2_oe",
    ):
        assert qms[ds_id]["ingestion_status"] == "ingestible"
    assert qms["barnea_2017_b27_rat_erap1_ko"]["ingestion_status"] == "large_archive_only_26gb"


def test_nonhuman_species_13_and_7_curated_coverage() -> None:
    overrides = load_pmid_overrides()
    excluded = ms_excluded_pmids()
    # Key benchmark non-human species from #13 (mouse) and #7 (missing species)
    expected_species_pmids = {
        34428180: "Mus musculus",
        26495903: "Mus musculus",
        30084848: "Mus musculus",
        33460454: "Sarcophilus harrisii",
        28188227: "Rattus norvegicus",
        36146698: "Sus scrofa",
        21209280: "Pan troglodytes",
    }
    for pmid, species_prefix in expected_species_pmids.items():
        assert pmid in overrides
        assert pmid not in excluded
        entry = overrides[pmid]
        assert entry.get("ms_samples"), f"PMID {pmid} missing ms_samples"
        sp = str(entry.get("species") or "")
        assert species_prefix.lower() in sp.lower() or pmid == 28188227


@pytest.mark.integration
def test_zero_uncurated_nonhuman_ms_pmids_in_corpus(full_observations_df) -> None:
    overrides = load_pmid_overrides()
    excluded = ms_excluded_pmids()
    non_human = full_observations_df[
        full_observations_df["mhc_species"].fillna("").astype(str).ne("Homo sapiens")
        & full_observations_df["mhc_species"].fillna("").astype(str).ne("")
    ]
    pmids = {int(p) for p in non_human["pmid"].dropna().unique()}
    uncurated = sorted(p for p in pmids if p not in overrides and p not in excluded)
    assert uncurated == [], f"Uncurated non-human MS PMIDs remain: {uncurated}"
