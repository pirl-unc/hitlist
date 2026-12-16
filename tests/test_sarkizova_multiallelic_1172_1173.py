"""Tests for #1172 (Sarkizova 2020) and #1173 (historical multiallelic reconciliation)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from hitlist.curation import (
    _pmid_sample_alleles,
    attribute_peptide_to_per_sample_typings,
    peptide_typings_for_pmid,
)
from hitlist.lineage import load_lineage
from hitlist.supplement import load_supplementary_manifest, scan_supplementary

_DATA_DIR = Path(__file__).resolve().parent.parent / "hitlist" / "data"
_REV_DIR = _DATA_DIR / "evidence_revisions"


def test_sarkizova_2020_reconciliation_contract() -> None:
    """#1172: Verify pinned MOESM3/MOESM4 reconciliation ledger and Abelin lineage."""
    rev_path = _REV_DIR / "sarkizova_2020_reconciliation.json"
    doc = json.loads(rev_path.read_text(encoding="utf-8"))

    assert doc["pmid"] == 31844290
    assert doc["sources"]["moesm3_monoallelic"]["n_allele_sheets"] == 95
    assert doc["sources"]["moesm3_monoallelic"]["n_distinct_allele_peptide_pairs"] == 207894
    assert (
        doc["sources"]["massive_quantitative_ms"]["dataset_id"] == "sarkizova_2020_monoallelic_hla1"
    )

    cov = doc["class_i_and_non_classical_coverage"]
    assert cov["n_moesm3_valid_20aa_pairs"] == 207889
    assert cov["n_moesm3_matched_in_observations"] == 207889
    assert cov["n_moesm3_unmatched_ambiguous_aa"] == 5
    assert cov["non_classical_allele"] == "HLA-G*01:01"
    assert cov["legacy_2_3_0_101_class_i_only_misses_breakdown"] == {
        "present_under_non_classical_hla_g": 99,
        "ambiguous_iupac_non_20aa_excluded": 2,
    }

    unmatched = doc["unmatched_moesm3_dispositions"]
    assert len(unmatched) == 5
    for entry in unmatched:
        # Every excluded MOESM3 sequence contains ambiguous IUPAC B or X.
        assert any(ch in entry["peptide"] for ch in ("B", "X"))
        assert entry["disposition"].startswith("excluded_non_standard_amino_acid")

    # Verify all 16 Abelin 2017 MSV000080527 reused monoallelic lines are linked.
    assert doc["reused_abelin_2017_lineage"]["n_reused_monoallelic_lines"] == 16
    lineage = load_lineage()
    abelin_origins = {
        str(ent.get("identity_id", ""))
        for ent in lineage.get("entities", [])
        if str(ent.get("identity_id", "")).startswith("origin:MSV000080527:")
    }
    assert len(abelin_origins) >= 16

    # Verify MOESM4 patient cohort attribution table exists and matches audit count.
    moesm4 = doc["moesm4_patient_cohort_audit"]
    assert moesm4["n_attributed_peptides"] == 29357
    assert moesm4["n_typed_attributed_peptides"] == 28031
    assert len(peptide_typings_for_pmid(31844290)) == 28031


def test_historical_multiallelic_reconciliation_contract() -> None:
    """#1173: Verify reconciliation ledger, HEK293 note, Shraibman holdouts, and JY/JYpp65 separation."""
    rev_path = _REV_DIR / "historical_multiallelic_reconciliation.json"
    doc = json.loads(rev_path.read_text(encoding="utf-8"))

    studies = doc["studies"]
    assert set(studies.keys()) == {"25576301", "27600516", "23481700", "26992070"}

    bs2015 = studies["25576301"]
    assert [p["peptide"] for p in bs2015["recovered_peptides"]] == [
        "FLDITNPKA",
        "GSHSMRYFH",
        "TWAGSHSMRY",
    ]
    assert bs2015["n_attributed_peptides"] == 22244

    gloger = studies["27600516"]
    assert [p["peptide"] for p in gloger["recovered_peptides"]] == ["VLAPEGSVPNK"]
    assert gloger["n_attributed_peptides"] == 10239

    hassan = studies["23481700"]
    assert hassan["n_attributed_peptides"] == 11511
    assert hassan["n_unquantified_nq_both_samples"] == 2554

    ritz = studies["26992070"]
    assert ritz["n_missing_peptides"] == 0
    assert "HLA-C*07:02" in ritz["genotype_notes"]
    assert "HLA-C*07:01" in ritz["genotype_notes"]

    holdouts = doc["shraibman_holdout_verification"]
    assert set(holdouts.keys()) == {"27412690", "31154438"}
    assert holdouts["27412690"]["status"] == "covered"
    assert "holdout" in holdouts["31154438"]["status"]

    # #680 guard: Hassan 2013 JYpp65 must NOT be merged with Bassani-Sternberg 2015 JY.
    lineage = load_lineage()
    jy_origins: dict[int, set[str]] = {23481700: set(), 25576301: set()}
    for ctx in lineage.get("contexts", []):
        pmid = ctx.get("pmid")
        if pmid in jy_origins and "jy" in str(ctx.get("condition_id", "")).casefold():
            for axis in ("experimental_origin", "specimen", "donor"):
                ids = (ctx.get(axis) or {}).get("ids") or []
                jy_origins[pmid].update(str(i) for i in ids)
    assert jy_origins[23481700].isdisjoint(jy_origins[25576301])


def test_hassan_2013_peptide_attributions() -> None:
    """#1173: Hassan 2013 JYpp65 vs HHC per-sample peptide attributions resolve cleanly."""
    pt = peptide_typings_for_pmid(23481700)
    assert len(pt) == 11511

    sa = _pmid_sample_alleles(23481700)
    assert "HHC (EBV-LCL)" in sa
    assert "JYpp65 (EBV-LCL, CMV pp65 transduced)" in sa

    # Shared peptide -> both JYpp65 and HHC with their distinct genotypes
    shared = dict(pt["AAAAPSPVL"])
    assert set(shared.keys()) == {
        "HHC (EBV-LCL)",
        "JYpp65 (EBV-LCL, CMV pp65 transduced)",
    }
    assert shared["JYpp65 (EBV-LCL, CMV pp65 transduced)"] == frozenset(
        {"HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:02"}
    )
    assert shared["HHC (EBV-LCL)"] == frozenset(
        {"HLA-A*02:01", "HLA-B*07:02", "HLA-B*44:02", "HLA-C*05:01", "HLA-C*07:02"}
    )

    # HHC-only peptide does not receive JYpp65
    hhc_only = dict(pt["AAADIAVGV"])
    assert set(hhc_only.keys()) == {"HHC (EBV-LCL)"}


def test_gloger_2016_peptide_attributions_tissue_scoped() -> None:
    """#1173: Gloger 2016 cell-line attributions apply to skin melanoma rows, never blood sera."""
    pt = peptide_typings_for_pmid(27600516)
    assert len(pt) == 10239

    skin_match = attribute_peptide_to_per_sample_typings(
        27600516, "AAAALGRAP", mhc_class="I", source_tissue="Skin"
    )
    assert len(skin_match) == 1
    assert skin_match[0][0] == "FM-82 (melanoma)"
    assert "HLA-A*02:01" in skin_match[0][1]

    # Patient serum sHLA rows (source_tissue='Blood') must NEVER inherit melanoma cell-line genotypes
    blood_match = attribute_peptide_to_per_sample_typings(
        27600516, "AAAALGRAP", mhc_class="I", source_tissue="Blood"
    )
    assert blood_match == ()


def test_bassani_sternberg_2015_peptide_attributions() -> None:
    """#1173: Bassani-Sternberg 2015 attributes all 22,244 peptides across 7 cell lines."""
    pt = peptide_typings_for_pmid(25576301)
    assert len(pt) == 22244

    # SupB15 shared across WT and RT
    supb15 = dict(pt["AAAAAAAQSVY"])
    assert set(supb15.keys()) == {
        "SupB15RT (Ph+ ALL, imatinib-resistant)",
        "SupB15WT (Ph+ ALL)",
    }

    # HCT116-specific peptide
    hct116 = dict(pt["AAAAASRGVGAK"])
    assert set(hct116.keys()) == {"HCT116 (colorectal carcinoma)"}
    assert hct116["HCT116 (colorectal carcinoma)"] == frozenset(
        {
            "HLA-A*01:01",
            "HLA-A*02:01",
            "HLA-B*18:01",
            "HLA-B*45:01",
            "HLA-C*05:01",
            "HLA-C*07:01",
        }
    )


def test_recovered_iedb_gap_supplements_scan(tmp_path: Path) -> None:
    """#1173: Scan both verified IEDB gap supplements (3 Bassani-Sternberg 2015 + 1 Gloger 2016)."""
    target_files = {
        "bassani_sternberg_2015_iedb_gap.csv.gz",
        "gloger_2016_iedb_gap.csv.gz",
    }
    entries = [e for e in load_supplementary_manifest() if e["file"] in target_files]
    assert len(entries) == 2

    supp_dir = _DATA_DIR / "supplementary"
    for entry in entries:
        shutil.copy2(supp_dir / entry["file"], tmp_path / entry["file"])

    df = scan_supplementary(entries=entries, directory=tmp_path, allow_download=False)
    assert len(df) == 4

    by_pep = {row["peptide"]: row for _, row in df.iterrows()}
    assert set(by_pep.keys()) == {"FLDITNPKA", "GSHSMRYFH", "TWAGSHSMRY", "VLAPEGSVPNK"}

    # Bassani-Sternberg 2015 JY row
    jy = by_pep["FLDITNPKA"]
    assert int(jy["pmid"]) == 25576301
    assert jy["cell_name"] == "JY"
    assert jy["source_tissue"] == "Blood"
    assert jy["mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"

    # Bassani-Sternberg 2015 HCT116 rows
    for pep in ("GSHSMRYFH", "TWAGSHSMRY"):
        row = by_pep[pep]
        assert int(row["pmid"]) == 25576301
        assert row["cell_name"] == "HCT116"
        assert row["source_tissue"] == "Colon"
        assert row["mhc_allele_set"] == (
            "HLA-A*01:01;HLA-A*02:01;HLA-B*18:01;HLA-B*45:01;HLA-C*05:01;HLA-C*07:01"
        )

    # Gloger 2016 SK-Mel-5 row
    gloger = by_pep["VLAPEGSVPNK"]
    assert int(gloger["pmid"]) == 27600516
    assert gloger["cell_name"] == "SK-Mel-5"
    assert gloger["source_tissue"] == "Skin"
    assert gloger["mhc_allele_set"] == (
        "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*40:01;HLA-C*03:04;HLA-C*07:02"
    )
