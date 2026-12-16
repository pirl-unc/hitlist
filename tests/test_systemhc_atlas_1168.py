"""Tests for historical SysteMHC Atlas 180409_master_final ingestion & reconciliation (#1168)."""

from __future__ import annotations

import bz2
import io
import tarfile
from pathlib import Path

import pandas as pd

from hitlist.provenance import ContributorCollector
from hitlist.systemhc_atlas import (
    ATLAS_PMID,
    clean_systemhc_sample_id,
    extract_systemhc_legacy_view,
    load_systemhc_atlas_contract,
    parse_systemhc_top_allele,
    reconcile_systemhc_against_observations,
    scan_systemhc_atlas,
)


def _write_synthetic_systemhc_tar(path: Path, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    bz2_bytes = bz2.compress(csv_bytes)
    with tarfile.open(path, "w:bz2") as tf:
        info = tarfile.TarInfo(name="data.csv.bz2")
        info.size = len(bz2_bytes)
        tf.addfile(info, io.BytesIO(bz2_bytes))
    return path


def test_parse_systemhc_top_allele_and_sample_id_cleaning() -> None:
    assert parse_systemhc_top_allele("HLA-A02:01") == ("HLA-A*02:01", "single_inferred")
    assert parse_systemhc_top_allele("H-2-Kb") == ("H2-K*b", "single_inferred")
    assert parse_systemhc_top_allele("H-2-Db;H-2-Kb") == ("H2-D*b;H2-K*b", "ambiguous_tie")
    assert parse_systemhc_top_allele("HLA-A01:01;HLA-A02:01") == (
        "HLA-A*01:01;HLA-A*02:01",
        "ambiguous_tie",
    )
    assert parse_systemhc_top_allele("unclassified") == ("", "unassigned")
    assert parse_systemhc_top_allele(None) == ("", "unassigned")
    assert parse_systemhc_top_allele("NOT_AN_MHC_TOKEN_XYZ") == ("", "unresolved")

    raw_html = '<a href="/dataset_replicates/?dataset_id=SYSMHC00010">SYSMHC00010_pat_PF1</a>'
    assert clean_systemhc_sample_id(raw_html) == "SYSMHC00010_pat_PF1"


def test_scan_and_reconcile_systemhc_reanalyses_repeats_unresolved_and_prob_boundary(
    tmp_path: Path,
) -> None:
    tar_path = _write_synthetic_systemhc_tar(
        tmp_path / "synth_systemhc.tar.bz2",
        [
            # 1. Reanalysis of Pearson 2016 (SYSMHC00010 -> PMID 27841757) already in IEDB
            {
                "dir0": "1.csv:pat_PF1",
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": '<a href="/x">SYSMHC00010_pat_PF1</a>',
                "protein_id": "sp|P12345|PROT1_HUMAN",
                "search_hit": "GILGFVFTL",
                "prob": 0.995,
                "annotation_score": 12.4,
                "numNeighbors": 3,
                "spectral_counts": 5,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            # 2. Novel peptide repeated across two distinct samples (both retained; legacy view collapses)
            {
                "dir0": "2.csv:pat_C",
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": "SYSMHC00010_pat_C",
                "protein_id": "sp|P12345|PROT1_HUMAN",
                "search_hit": "NAVELPEPT",
                "prob": 0.99,  # exact probability boundary -> INCLUDED (>= 0.99)
                "annotation_score": 45.0,
                "numNeighbors": 2,
                "spectral_counts": 2,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "dir0": "2.csv:pat_J",
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": "SYSMHC00010_pat_J",
                "protein_id": "sp|P12345|PROT1_HUMAN",
                "search_hit": "NAVELPEPT",
                "prob": 0.998,
                "annotation_score": 45.0,
                "numNeighbors": 2,
                "spectral_counts": 4,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            # 3. Just below 0.99 probability boundary -> retained in raw scan, excluded by 0.99 filter
            {
                "dir0": "3.csv:pat_J",
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": "SYSMHC00010_pat_J",
                "protein_id": "sp|P99999|PROT2_HUMAN",
                "search_hit": "LAWPRACAA",
                "prob": 0.9899,
                "annotation_score": 18.0,
                "numNeighbors": 1,
                "spectral_counts": 1,
                "top_allele": "HLA-B07:02",
                "MHCClass": "I",
                "Organism": "Human",
            },
            # 4. Unresolved top_allele -> falls back cleanly to HLA class I with unknown evidence
            {
                "dir0": "4.csv:s1",
                "SysteMHC_ID": "SYSMHC00001",
                "SampleID": "SYSMHC00001_pilot_1",
                "protein_id": "sp|Q00001|P3_HUMAN",
                "search_hit": "ANRESALEL",
                "prob": 0.999,
                "annotation_score": None,
                "numNeighbors": 0,
                "spectral_counts": 1,
                "top_allele": "UNPARSEABLE_XYZ",
                "MHCClass": "I",
                "Organism": "Human",
            },
            # 5. Ambiguous tie in mouse (SYSMHC00018 -> PMID 30084848)
            {
                "dir0": "5.csv:mouse",
                "SysteMHC_ID": "SYSMHC00018",
                "SampleID": "SYSMHC00018_spleen",
                "protein_id": "sp|P00002|M1_MOUSE",
                "search_hit": "SIINFEKL",
                "prob": 0.999,
                "annotation_score": 5.0,
                "numNeighbors": 1,
                "spectral_counts": 10,
                "top_allele": "H-2-Db;H-2-Kb",
                "MHCClass": "I",
                "Organism": "Mouse",
            },
            # 6. Synthetic peptide library (SYSMHC00022) -> excluded from cellular MS presentation
            {
                "dir0": "6.csv:synpep",
                "SysteMHC_ID": "SYSMHC00022",
                "SampleID": "SYSMHC00022_synpep",
                "protein_id": "sp|P00003|S1_HUMAN",
                "search_hit": "SYNPEPTID",
                "prob": 0.999,
                "annotation_score": 10.0,
                "numNeighbors": 1,
                "spectral_counts": 3,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
        ],
    )

    prov = ContributorCollector()
    scanned = scan_systemhc_atlas(tar_path, verify_pinned_digest=False, provenance=prov)
    assert len(scanned) == 7
    # Never converts annotation_score into measured binding affinity
    assert (scanned["is_binding_assay"] == False).all()  # noqa: E712
    assert scanned["quantitative_value"].isna().all()
    assert scanned["systemhc_annotation_score"].notna().sum() == 6

    # Check traced PMIDs & shared lineage origin
    by_pep = scanned.set_index("peptide")
    assert int(by_pep.loc["GILGFVFTL", "pmid"]) == 27841757
    assert (
        by_pep.loc["GILGFVFTL", "systemhc_shared_lineage_origin"]
        == "origin:PXD004023:ebv_lcls_multiple_donors"
    )
    assert int(by_pep.loc["ANRESALEL", "pmid"]) == ATLAS_PMID  # untraced multi-lab pilot
    assert by_pep.loc["ANRESALEL", "systemhc_allele_assignment_status"] == "unresolved"
    assert by_pep.loc["ANRESALEL", "mhc_restriction"] == "HLA class I"
    assert by_pep.loc["ANRESALEL", "restriction_evidence"] == "unknown"
    assert by_pep.loc["SIINFEKL", "mhc_restriction"] == "H2-D*b;H2-K*b"
    assert by_pep.loc["SIINFEKL", "mhc_species"] == "Mus musculus"
    assert by_pep.loc["SIINFEKL", "restriction_evidence"] == "predicted"
    assert bool(by_pep.loc["SYNPEPTID", "systemhc_is_synthetic_library"]) is True

    # Legacy view reproduces prob >= 0.99 + single_inferred deduped by (allele, peptide)
    legacy = extract_systemhc_legacy_view(scanned, min_probability=0.99)
    assert set(zip(legacy["systemhc_top_allele_norm"], legacy["peptide"], strict=True)) == {
        ("HLA-A*02:01", "GILGFVFTL"),
        ("HLA-A*02:01", "NAVELPEPT"),
        ("HLA-A*02:01", "SYNPEPTID"),
    }
    # Higher-prob NAVELPEPT row (0.998) wins tie-break in legacy view
    assert float(legacy.loc[legacy["peptide"] == "NAVELPEPT", "systemhc_prob"].iloc[0]) == 0.998

    # Reconcile against existing IEDB observation containing Pearson 2016 GILGFVFTL
    existing_obs = pd.DataFrame(
        [
            {
                "pmid": 27841757,
                "peptide": "GILGFVFTL",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*02:01",
                "provenance_id": "iedb:row:1",
            }
        ]
    )
    retained, summary = reconcile_systemhc_against_observations(
        scanned, existing_obs, min_probability=0.99, provenance=prov
    )
    assert summary["n_raw_rows"] == 7
    assert summary["n_matched_same_study"] == 1  # GILGFVFTL deduplicated & redirected
    assert summary["n_provenance_redirects"] == 1
    assert summary["n_excluded_synthetic"] == 1  # SYNPEPTID excluded
    assert summary["n_excluded_below_prob"] == 1  # LAWPRACAA (0.9899 < 0.99) excluded
    assert summary["n_unresolved_allele"] == 1  # ANRESALEL counted honestly
    assert summary["n_retained_rows"] == 4  # NAVELPEPT x2 samples + ANRESALEL + SIINFEKL
    assert len(retained) == 4
    assert "GILGFVFTL" not in set(retained["peptide"])
    assert "SYNPEPTID" not in set(retained["peptide"])
    assert "LAWPRACAA" not in set(retained["peptide"])
    assert int((retained["peptide"] == "NAVELPEPT").sum()) == 2  # both distinct samples preserved
    assert "SYSMHC00010" in summary["by_dataset"]
    assert "HLA-A*02:01" in summary["by_allele"]


def test_systemhc_contract_covers_all_23_datasets() -> None:
    contract = load_systemhc_atlas_contract()
    assert contract["source"]["sha256"] == (
        "3db7aaa297f03ff201f46d06e6a2702ce07038aef89593d15604feb315d4164a"
    )
    assert len(contract["datasets"]) == 23
    syn = {k for k, v in contract["datasets"].items() if v["is_synthetic_library"]}
    assert syn == {"SYSMHC00020", "SYSMHC00021", "SYSMHC00022"}


def test_scan_systemhc_atlas_reads_extensionless_staged_archive(tmp_path: Path) -> None:
    """#1188: datacache.materialize() stages inputs without file extensions."""
    tar_path = _write_synthetic_systemhc_tar(
        tmp_path / "data_systemhcatlas.tar.bz2",
        [
            {
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": "SYSMHC00010_pat_PF1",
                "protein_id": "sp|P00001|T1_HUMAN",
                "search_hit": "GILGFVFTL",
                "prob": 0.999,
                "annotation_score": 12.5,
                "numNeighbors": 1,
                "spectral_counts": 5,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            }
        ],
    )
    staged_path = tmp_path / "systemhc_atlas"
    staged_path.write_bytes(tar_path.read_bytes())

    scanned = scan_systemhc_atlas(staged_path, verify_pinned_digest=False)
    assert len(scanned) == 1
    assert scanned.loc[0, "peptide"] == "GILGFVFTL"
    assert scanned.loc[0, "mhc_restriction"] == "HLA-A*02:01"


def test_parse_systemhc_top_allele_rejects_deleted_hla_c_03_01(tmp_path: Path) -> None:
    """#1279: obsolete deleted IMGT/HLA C*03:01 is unresolved rather than emitting unaccessioned HLA."""
    assert parse_systemhc_top_allele("HLA-C03:01") == ("", "unresolved")
    assert parse_systemhc_top_allele("HLA-A02:01;HLA-C03:01") == ("", "unresolved")
    assert parse_systemhc_top_allele("HLA-C03:03") == ("HLA-C*03:03", "single_inferred")

    tar_path = _write_synthetic_systemhc_tar(
        tmp_path / "deleted_allele.tar.bz2",
        [
            {
                "SysteMHC_ID": "SYSMHC00010",
                "SampleID": "SYSMHC00010_Subject_06",
                "protein_id": "sp|P00001|T1_HUMAN",
                "search_hit": "ALDFEQEMT",
                "prob": 0.999,
                "annotation_score": 15.0,
                "numNeighbors": 1,
                "spectral_counts": 3,
                "top_allele": "HLA-C03:01",
                "MHCClass": "I",
                "Organism": "Human",
            }
        ],
    )
    scanned = scan_systemhc_atlas(tar_path, verify_pinned_digest=False)
    assert scanned.loc[0, "systemhc_top_allele_raw"] == "HLA-C03:01"
    assert scanned.loc[0, "systemhc_allele_assignment_status"] == "unresolved"
    assert scanned.loc[0, "mhc_restriction"] == "HLA class I"
    assert scanned.loc[0, "restriction_evidence"] == "unknown"
    assert not bool(scanned.loc[0, "is_predicted_restriction"])
