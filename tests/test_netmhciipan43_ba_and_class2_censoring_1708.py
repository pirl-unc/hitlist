"""Tests for NetMHCIIpan-4.3 BA ingestion and Class II censoring/granularity audits (#1708)."""

from __future__ import annotations

import io
import math
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from hitlist.binding_assay_context import (
    CENSOR_REVIEW_COLUMNS,
    CENSOR_REVIEW_STATUSES,
    MEASUREMENT_GRANULARITY_STATUSES,
    review_binding_censoring,
    summarize_binding_censoring_reviews,
)
from hitlist.binding_sources import (
    NETMHCIIPAN43_BA_DATASET,
    NETMHCIIPAN43_BA_PARTITION,
    NETMHCIIPAN43_BA_PROVENANCE_COLUMNS,
    deduplicate_netmhciipan43_ba_against_binding,
    load_netmhciipan43_el_crosswalk,
    netmhciipan43_ba_source_contract,
    reconcile_netmhciipan43_el_with_corpus,
    resolve_netmhciipan43_el_token,
    scan_netmhciipan43_ba_archive_index,
    scan_netmhciipan43_ba_binding,
    scan_netmhciipan43_el_positives,
)
from hitlist.downloads import FETCHABLE_DATASETS
from hitlist.model_training import prepare_affinity_training_data, qualify_binding_measurements
from hitlist.provenance import ContributorCollector


def _make_synthetic_netmhciipan43_tar(path: Path) -> Path:
    """Create a compact synthetic NetMHCIIpan_train.tar.gz containing BA + EL members."""
    # y = 1 - log50k(IC50) -> y=0.0 => >=50000 nM; y=1.0 => <=1 nM; y=0.5 => ~223.606798 nM
    c000_ba = "\n".join(
        [
            "AAFNNAIKAGTGGAY 0.0 DRB1_0901 XXXXXXXXXXXX",
            "APEVKYTVFETALKK 1.0 HLA-DQA10501-DQB10301 XXXXXXXXXXXX",
            "KFTVFEAAFNKAIKE 0.5 HLA-DPA10103-DPB10401 XXXXXXXXXXXX",
            "GLVAGKAVDVLKAAK 0.65 H-2-IAb XXXXXXXXXXXX",
        ]
    ).encode("utf-8")
    c001_ba = "\n".join(
        [
            "YTVFETALKKAITAM 0.35 DRB4_0101 XXXXXXXXXXXX",
            "SHAREDPRIMARYPP 0.5 DRB1_0701 XXXXXXXXXXXX",
            "SHAREDCLAMPEDPP 0.0 DRB1_0701 XXXXXXXXXXXX",
        ]
    ).encode("utf-8")
    # EL file MUST be strictly ignored by scan_netmhciipan43_ba_binding
    c000_el = b"SHOULDNEVERAPPEAR 1 DRB1_0101 XXXXXXXXXXXX\n"

    with tarfile.open(path, "w:gz") as tf:
        for member_name, payload in (
            ("NetMHCIIpan_train/c000_ba", c000_ba),
            ("NetMHCIIpan_train/c001_ba", c001_ba),
            ("NetMHCIIpan_train/c000_el", c000_el),
        ):
            info = tarfile.TarInfo(name=member_name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return path


def test_netmhciipan43_ba_contract_and_download_registration() -> None:
    """YAML source contract and downloads.SOURCES stay pinned, non-bundled, and consistent (#1708)."""
    spec = netmhciipan43_ba_source_contract()
    assert spec["dataset"] == NETMHCIIPAN43_BA_DATASET
    assert spec["benchmark_partition"] == NETMHCIIPAN43_BA_PARTITION
    assert spec["bundled"] is False
    assert spec["expected_reconciliation"]["n_observations"] == 129_110
    assert spec["expected_reconciliation"]["n_resolved_mhc_strings"] == 80
    assert spec["expected_reconciliation"]["n_unresolved_mhc_strings"] == 0
    assert len(spec["ba_members"]) == 5
    assert all(m["member"].endswith("_ba") for m in spec["ba_members"])

    src = FETCHABLE_DATASETS[NETMHCIIPAN43_BA_DATASET]
    assert src["url"] == spec["url"]
    assert src["expected_sha256"] == spec["sha256"]
    assert src["expected_size"] == spec["size_bytes"]


def test_netmhciipan43_ba_scan_dedup_and_benchmark_exclusion(tmp_path: Path) -> None:
    """Scan skips c00*_el, honors log50k boundary censoring, deduplicates against IEDB, and excludes cleanly."""
    tar_path = _make_synthetic_netmhciipan43_tar(tmp_path / "netmhciipan43.tar.gz")
    prov = ContributorCollector()
    scanned = scan_netmhciipan43_ba_binding(
        tar_path, provenance=prov, verify_pinned_digest=False, classify_source=True
    )

    # Strictly ignores c000_el
    assert "SHOULDNEVERAPPEAR" not in set(scanned["peptide"])
    assert len(scanned) == 7
    assert set(NETMHCIIPAN43_BA_PROVENANCE_COLUMNS) <= set(scanned.columns)
    assert (scanned["source"] == NETMHCIIPAN43_BA_DATASET).all()
    assert (scanned["benchmark_partition"] == NETMHCIIPAN43_BA_PARTITION).all()
    assert (scanned["mhc_class"] == "II").all()
    assert (scanned["qualitative_measurement"] == "").all()
    # #1814: mixed compilation must NOT fabricate assay_method / preparation
    assert (scanned["assay_method"] == "").all()

    by_pep = scanned.set_index("peptide")
    # y=0.0 -> >= 50000 nM floor clamp
    assert by_pep.loc["AAFNNAIKAGTGGAY", "measurement_inequality"] == ">="
    assert by_pep.loc["AAFNNAIKAGTGGAY", "quantitative_value"] == pytest.approx(50000.0)
    assert (
        by_pep.loc["AAFNNAIKAGTGGAY", "censoring_evidence_status"]
        == "log50k_floor_clamped_ge_50000nm"
    )
    assert by_pep.loc["AAFNNAIKAGTGGAY", "mhc_restriction"] == "HLA-DRB1*09:01"

    # y=1.0 -> <= 1.0 nM ceiling clamp
    assert by_pep.loc["APEVKYTVFETALKK", "measurement_inequality"] == "<="
    assert by_pep.loc["APEVKYTVFETALKK", "quantitative_value"] == pytest.approx(1.0)
    assert (
        by_pep.loc["APEVKYTVFETALKK", "censoring_evidence_status"]
        == "log50k_ceiling_clamped_le_1nm"
    )
    assert by_pep.loc["APEVKYTVFETALKK", "mhc_restriction"] == "HLA-DQA1*05:01/DQB1*03:01"

    # Interior 0 < y < 1 -> blank inequality (never fabricated '=')
    assert by_pep.loc["KFTVFEAAFNKAIKE", "measurement_inequality"] == ""
    assert by_pep.loc["KFTVFEAAFNKAIKE", "quantitative_value"] == pytest.approx(
        math.sqrt(50000.0), rel=1e-5
    )
    assert (
        by_pep.loc["KFTVFEAAFNKAIKE", "censoring_evidence_status"]
        == "source_transform_omits_operator"
    )
    assert by_pep.loc["GLVAGKAVDVLKAAK", "mhc_restriction"] == "H2-AA*b/AB*b"
    assert by_pep.loc["GLVAGKAVDVLKAAK", "mhc_species"] == "Mus musculus"

    # Primary IEDB records covering 2 of the 7 pairs (1 exact, 1 right-censored) + 1 IEDB-only row
    iedb_pid_exact = prov.observe(prov.record("iedb", 1, {"peptide": "SHAREDPRIMARYPP"}, ["1"]))
    iedb_pid_clamp = prov.observe(prov.record("iedb", 2, {"peptide": "SHAREDCLAMPEDPP"}, ["2"]))
    iedb_pid_only = prov.observe(prov.record("iedb", 3, {"peptide": "ALAYTVFETALKKAI"}, ["3"]))
    primary = pd.DataFrame(
        [
            {
                "peptide": "SHAREDPRIMARYPP",
                "mhc_restriction": "HLA-DRB1*07:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source": "iedb",
                "assay_iri": "http://www.iedb.org/assay/1001",
                "reference_iri": "http://www.iedb.org/reference/1019527",
                "pmid": pd.NA,
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "224",
                "quantitative_value": 224.0,
                "qualitative_measurement": "Positive-Intermediate",
                "assay_modality": "mhc_binding",
                "is_binding_assay": True,
                "provenance_id": iedb_pid_exact,
            },
            {
                "peptide": "SHAREDCLAMPEDPP",
                "mhc_restriction": "HLA-DRB1*07:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source": "iedb",
                "assay_iri": "http://www.iedb.org/assay/1002",
                "reference_iri": "http://www.iedb.org/reference/1019527",
                "pmid": pd.NA,
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": ">",
                "quantitative_measurement": "46700",
                "quantitative_value": 46700.0,
                "qualitative_measurement": "Negative",
                "assay_modality": "mhc_binding",
                "is_binding_assay": True,
                "provenance_id": iedb_pid_clamp,
            },
            {
                "peptide": "ALAYTVFETALKKAI",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "source": "iedb",
                "assay_iri": "http://www.iedb.org/assay/1003",
                "reference_iri": "http://www.iedb.org/reference/1019527",
                "pmid": pd.NA,
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "42",
                "quantitative_value": 42.0,
                "qualitative_measurement": "Positive-High",
                "assay_modality": "mhc_binding",
                "is_binding_assay": True,
                "provenance_id": iedb_pid_only,
            },
        ]
    )

    retained, summary = deduplicate_netmhciipan43_ba_against_binding(
        scanned, primary, provenance=prov, annotate_binding=True
    )
    assert summary["n_input_rows"] == 7
    assert summary["n_dropped_verified_duplicates"] == 2
    assert summary["n_retained_rows"] == 5
    assert summary["n_redirect_links"] == 2
    assert set(retained["peptide"]) == {
        "AAFNNAIKAGTGGAY",
        "APEVKYTVFETALKK",
        "KFTVFEAAFNKAIKE",
        "GLVAGKAVDVLKAAK",
        "YTVFETALKKAITAM",
    }
    assert primary.loc[0, "netmhciipan43_overlap_status"] == "confirmed_iedb_exact_match"
    assert primary.loc[1, "netmhciipan43_overlap_status"] == "confirmed_iedb_clamped_ceiling_match"
    assert primary.loc[2, "netmhciipan43_overlap_status"] == ""

    # Combined table qualifies cleanly and supports full benchmark + contributor exclusion (#1625)
    combined = pd.concat([primary, retained], ignore_index=True)
    sel_all = prepare_affinity_training_data(combined, species="all", mhc_class="II")
    assert len(sel_all.accepted) == 8
    assert (
        sel_all.accepted.loc[
            sel_all.accepted["peptide"] == "AAFNNAIKAGTGGAY", "censoring_status"
        ].iloc[0]
        == "right_censored_gte"
    )
    assert (
        sel_all.accepted.loc[
            sel_all.accepted["peptide"] == "APEVKYTVFETALKK", "censoring_status"
        ].iloc[0]
        == "left_censored_lte"
    )
    assert (
        sel_all.accepted.loc[
            sel_all.accepted["peptide"] == "KFTVFEAAFNKAIKE", "censoring_status"
        ].iloc[0]
        == "unreported_operator_numeric"
    )

    sel_excluded = prepare_affinity_training_data(
        combined,
        species="all",
        mhc_class="II",
        exclude_benchmark_partitions=[NETMHCIIPAN43_BA_PARTITION],
    )
    # Only ALAYTVFETALKKAI survives: all 5 direct n43 rows + 2 overlap-linked IEDB rows excluded!
    assert sel_excluded.accepted["peptide"].tolist() == ["ALAYTVFETALKKAI"]


def test_review_binding_censoring_detects_study_negative_max_decade_bins_and_range_comments() -> (
    None
):
    """Non-destructive #1708 screens flag study ceilings, decade bins, and range comments without mutating values."""
    rows = []
    # 1. Cross-allele study negative-max ceiling (PMID 22786768 pattern: 15 continuous + 6 Negative at 50,000 across 6 alleles)
    for i in range(15):
        rows.append(
            {
                "reference_iri": "http://www.iedb.org/reference/1023103",
                "pmid": "22786768",
                "mhc_restriction": f"HLA-DRB1*{i % 6 + 1:02d}:01",
                "mhc_class": "II",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "quantitative_value": float(25 + i * 173),
                "measurement_units": "nM",
                "measurement_inequality": "",
                "qualitative_measurement": "Positive-Intermediate",
                "assay_comments": "",
            }
        )
    for i in range(6):
        rows.append(
            {
                "reference_iri": "http://www.iedb.org/reference/1023103",
                "pmid": "22786768",
                "mhc_restriction": f"HLA-DRB1*{i + 1:02d}:01",
                "mhc_class": "II",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "quantitative_value": 50000.0,
                "measurement_units": "nM",
                "measurement_inequality": "",
                "qualitative_measurement": "Negative",
                "assay_comments": "",
            }
        )

    # 2. Decade-binned study (PMID 30828331 pattern: 12 rows all in {100, 1000, 10000, 100000})
    for i in range(12):
        rows.append(
            {
                "reference_iri": "http://www.iedb.org/reference/1034868",
                "pmid": "30828331",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "dissociation constant KD (~IC50)",
                "quantitative_value": float([100.0, 1000.0, 10000.0, 100000.0][i % 4]),
                "measurement_units": "nM",
                "measurement_inequality": "",
                "qualitative_measurement": "Positive-Low",
                "assay_comments": "",
            }
        )

    # 3. Explicit range-comment row (PMID 9746595 pattern)
    rows.append(
        {
            "reference_iri": "http://www.iedb.org/reference/1000430",
            "pmid": "9746595",
            "mhc_restriction": "HLA-DRB1*04:01",
            "mhc_class": "II",
            "assay_method": "purified MHC/competitive/fluorescence",
            "response_measured": "half maximal inhibitory concentration (IC50)",
            "quantitative_value": 1000000.0,
            "measurement_units": "nM",
            "measurement_inequality": "",
            "qualitative_measurement": "Positive-Low",
            "assay_comments": "The concentration producing 50% inhibition range between 100 to 1000 micromolar.",
        }
    )

    frame = pd.DataFrame(rows)
    reviewed = review_binding_censoring(frame)
    assert set(CENSOR_REVIEW_COLUMNS) <= set(reviewed.columns)
    assert set(reviewed["censor_review_status"]).issubset(CENSOR_REVIEW_STATUSES)
    assert set(reviewed["measurement_granularity_status"]).issubset(
        MEASUREMENT_GRANULARITY_STATUSES
    )
    # Never mutates raw values or inequalities
    assert reviewed["quantitative_value"].tolist() == frame["quantitative_value"].tolist()
    assert reviewed["measurement_inequality"].tolist() == frame["measurement_inequality"].tolist()

    # Study negative-max ceiling caught across alleles; continuous rows below ceiling stay unflagged
    study_ceils = reviewed.iloc[15:21]
    assert (
        study_ceils["censor_review_status"] == "suspected_upper_limit_heap_study_negative_max"
    ).all()
    assert (study_ceils["limit_applicability_status"] == "suspected_limit_unconfirmed").all()
    assert (reviewed.iloc[:15]["censor_review_status"] == "blank_inequality_unreviewed").all()
    assert (reviewed.iloc[:15]["measurement_granularity_status"] == "continuous_or_unflagged").all()

    # Decade-binned study flagged without mutating numbers
    decade_rows = reviewed.iloc[21:33]
    assert (decade_rows["measurement_granularity_status"] == "binned_decade_scale_unreviewed").all()

    # Range-comment row flagged
    assert (
        reviewed.iloc[33]["measurement_granularity_status"] == "interval_range_comment_unreviewed"
    )

    summary = summarize_binding_censoring_reviews(reviewed)
    assert summary["n_suspected_heap_rows"] == 6
    assert summary["by_measurement_granularity_status"]["binned_decade_scale_unreviewed"] == 12
    assert summary["by_measurement_granularity_status"]["interval_range_comment_unreviewed"] == 1

    # Also verify qualify_binding_measurements refreshes measurement_granularity_status cleanly
    pre = frame.copy()
    pre["censor_review_status"] = "blank_inequality_unreviewed"
    q = qualify_binding_measurements(pre)
    assert "measurement_granularity_status" in q.columns
    assert (
        q.loc[q["pmid"] == "30828331", "measurement_granularity_status"]
        == "binned_decade_scale_unreviewed"
    ).all()


def test_netmhciipan43_el_scan_reconciliation_and_ba_archive_index_1815_1816(
    tmp_path: Path,
) -> None:
    """#1815 & #1816: EL positive-only reconciliation (zeros excluded, multi-allelic intact) + BA index."""
    # Synthetic archive with BA + 2 EL folds + allelelist:
    # - positive repeated across c000_el & c001_el (Racle_S1)
    # - generated negative zero row (MUST be counted in n_zero_rows_excluded, NEVER emitted!)
    # - unknown sample token (UnknownLab_X -> ambiguous_sample_token)
    # - I/L-only candidate (PEPTIDEI matches corpus PEPTIDEL -> il_collapsed_candidate)
    # - same sequence in two different samples (Racle_S1 + Ooi__DR15_mouse)
    # - multi-allelic bag in allelelist (DRB1_0101,DRB1_1501)
    c000_ba = "\n".join(
        [
            "AAFNNAIKAGTGGAY 0.0 DRB1_0901 XXXXXXXXXXXX",
            "APEVKYTVFETALKK 1.0 HLA-DQA10501-DQB10301 XXXXXXXXXXXX",
            "KFTVFEAAFNKAIKE 0.5 HLA-DPA10103-DPB10401 XXXXXXXXXXXX",
        ]
    ).encode("utf-8")
    c001_ba = b"AAFNNAIKAGTGGAY 0.0 DRB1_0901 XXXXXXXXXXXX\n"
    allelelist = "\n".join(
        [
            "Racle_S1 DRB1_0101,DRB1_1501",
            "Ooi__DR15_mouse DRB1_1501,DRB5_0101",
            "Saghar_9090_DQ HLA-DQA10102-DQB10602",
        ]
    ).encode("utf-8")
    c000_el = "\n".join(
        [
            "SHAREDEXACTPEPP 1 Racle_S1",
            "SHAREDEXACTPEPP 1 Ooi__DR15_mouse",
            "GENERATEDNEGATZ 0 Racle_S1",
            "ILONLYCANDIDATI 1 Saghar_9090_DQ",
            "UNKNOWNSAMPLEPP 1 UnknownLab_X",
            "GENUINEGAPPEPTI 1 Ooi__DR15_mouse",
        ]
    ).encode("utf-8")
    c001_el = "\n".join(
        [
            # Repeated positive across folds (raw=2, distinct pair=1)
            "SHAREDEXACTPEPP 1 Racle_S1",
            "ANOTHERZEROROWW 0 Saghar_9090_DQ",
        ]
    ).encode("utf-8")

    tar_path = tmp_path / "synthetic_el_ba.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, payload in (
            ("NetMHCIIpan_train/c000_ba", c000_ba),
            ("NetMHCIIpan_train/c001_ba", c001_ba),
            ("NetMHCIIpan_train/c000_el", c000_el),
            ("NetMHCIIpan_train/c001_el", c001_el),
            ("NetMHCIIpan_train/allelelist", allelelist),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    # 1. Crosswalk YAML loads cleanly & covers all example tokens from #1815
    cw = load_netmhciipan43_el_crosswalk()
    assert cw["schema_version"] == 1
    assert len(cw["study_prefixes"]) == 20
    for example_tok in (
        "Ooi__DR15_mouse",
        "Ooi__DR1_mouse",
        "PvanBalen_DP_K562-DPB1_15:01",
        "Saghar_9090_DQ",
        "Abelin__MAPTAC_HLA_DQB10602_DQA10102",
    ):
        resolved = resolve_netmhciipan43_el_token(example_tok, cw)
        assert resolved["mapped"] is True

    # 2. BA scanner & BA archive index remain completely untouched by EL members
    ba_df = scan_netmhciipan43_ba_binding(tar_path, verify_pinned_digest=False)
    assert len(ba_df) == 4
    assert "SHAREDEXACTPEPP" not in set(ba_df["peptide"])
    ba_idx = scan_netmhciipan43_ba_archive_index(tar_path, verify_pinned_digest=False)
    assert ba_idx["n_input_source_records"] == 4
    assert ba_idx["n_unique_input_pairs"] == 3
    assert ba_idx["by_fold_count"] == {"0": 3, "1": 1}

    # 3. EL positive scanner separates zeros & keeps multi-allelic bags intact
    el_scan = scan_netmhciipan43_el_positives(tar_path, verify_pinned_digest=False)
    assert el_scan["n_positive_rows"] == 6
    assert el_scan["n_zero_rows_excluded"] == 2
    assert el_scan["n_distinct_peptides"] == 4
    assert el_scan["n_distinct_peptide_sample_pairs"] == 5
    assert el_scan["allelelist"]["Racle_S1"] == ("DRB1_0101", "DRB1_1501")
    assert "GENERATEDNEGATZ" not in {r[2] for r in el_scan["positive_rows"]}

    # 4. Reconciliation against synthetic pre-split bundle (exact PMID match + I/L candidate + gap)
    bundle = tmp_path / "bundle_el"
    bundle.mkdir()
    pd.DataFrame(
        [
            {"peptide": "SHAREDEXACTPEPP", "pmid": 31611696},  # matches Racle primary PMID!
            {"peptide": "ILONLYCANDIDATL", "pmid": 35154160},  # differs only at I vs L!
        ]
    ).to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)

    report = reconcile_netmhciipan43_el_with_corpus(
        tar_path,
        bundle_dir=bundle,
        verify_pinned_digest=False,
    )
    assert report["all_positives_accounted_for"] is True
    assert report["n_positive_rows"] == 6
    assert report["n_zero_rows_excluded"] == 2
    assert report["n_distinct_peptide_sample_pairs"] == 5
    assert report["n_unmatched_exact_peptides"] == 3
    assert report["n_unmatched_il_peptides"] == 2
    assert report["by_status"]["confirmed_primary_measurement"] == {
        "n_positive_rows": 2,  # repeated across c000_el + c001_el!
        "n_distinct_peptide_sample_pairs": 1,
    }
    assert report["by_status"]["peptide_only_exact_candidate"] == {
        "n_positive_rows": 1,  # same peptide in Ooi__DR15_mouse without Ooi PMID match
        "n_distinct_peptide_sample_pairs": 1,
    }
    assert report["by_status"]["il_collapsed_candidate"] == {
        "n_positive_rows": 1,
        "n_distinct_peptide_sample_pairs": 1,
    }
    assert report["by_status"]["ambiguous_sample_token"] == {
        "n_positive_rows": 1,
        "n_distinct_peptide_sample_pairs": 1,
    }
    assert report["by_status"]["unresolved_source_gap"] == {
        "n_positive_rows": 1,
        "n_distinct_peptide_sample_pairs": 1,
    }
    assert report["by_sample_token"]["Racle_S1"]["is_multiallelic"] is True
    assert report["by_sample_token"]["Racle_S1"]["n_coexpressed_alleles"] == 2
    assert report["by_sample_token"]["Racle_S1"]["alleles"] == ["DRB1_0101", "DRB1_1501"]
