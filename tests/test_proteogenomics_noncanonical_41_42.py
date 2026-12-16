"""Tests for #41/#42 (proteogenomic non-canonical ORFs) and #666/#674 (dated canine audit)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from hitlist.curation import load_pmid_overrides
from hitlist.supplement import load_supplementary_manifest, scan_supplementary

_DATA_DIR = Path(__file__).resolve().parent.parent / "hitlist" / "data"
_REV_DIR = _DATA_DIR / "evidence_revisions"


def test_proteogenomics_and_canine_audit_contract() -> None:
    """#41/#42/#666/#674: Verify pinned checksums, counts, and honest missing canine coverage."""
    doc = json.loads(
        (_REV_DIR / "proteogenomics_noncanonical_audit.json").read_text(encoding="utf-8")
    )

    supps = doc["non_canonical_orf_supplements"]
    chong = supps["chong_2020_noncanonical"]
    assert chong["pmid"] == 32157095
    assert chong["pmc_id"] == "PMC7064602"
    assert chong["n_rows"] == 575
    assert chong["n_unique_peptides"] == 511
    assert chong["n_newly_recovered_peptides_vs_iedb"] == 50
    assert chong["n_decoys_excluded"] == 1

    nelde = supps["nelde_2022_uorf_ligands"]
    assert nelde["pmid"] == 35239002
    assert nelde["pmc_id"] == "PMC8894207"
    assert nelde["n_rows"] == 204
    assert nelde["n_unique_peptides"] == 125
    assert nelde["n_newly_recovered_peptides_vs_iedb"] == 42
    assert sum(nelde["cohorts"].values()) == 204

    canine = doc["canine_normal_tissue_dla_audit"]
    assert canine["normal_heart_brain_lung_dla_coverage_status"] == "missing"
    assert canine["n_qualifying_dogs_heart_brain_lung"] == 0
    assert "orfdata" in canine["pfizer_bulk_upstream_owner"]


def test_chong_2020_and_nelde_2022_noncanonical_supplements_scan(tmp_path: Path) -> None:
    """#42: Verify both non-canonical ORF supplements scan cleanly with per-row metadata."""
    target_files = {
        "chong_2020_noncanonical.csv.gz",
        "nelde_2022_uorf_ligands.csv.gz",
    }
    entries = [e for e in load_supplementary_manifest() if e["file"] in target_files]
    assert len(entries) == 2

    supp_dir = _DATA_DIR / "supplementary"
    for entry in entries:
        shutil.copy2(supp_dir / entry["file"], tmp_path / entry["file"])

    df = scan_supplementary(entries=entries, directory=tmp_path, allow_download=False)
    chong_df = df[df["pmid"] == 32157095]
    nelde_df = df[df["pmid"] == 35239002]

    assert len(chong_df) == 575
    assert chong_df["peptide"].nunique() == 511
    # Verify per-row metadata propagation (cell_name, source_tissue, disease, assay_comments)
    od5p = chong_df[chong_df["cell_name"] == "0D5P"]
    assert not od5p.empty
    assert set(od5p["source_tissue"]) == {"Skin"}
    assert set(od5p["disease"]) == {"Melanoma"}
    assert all("noncHLAp" in c for c in od5p["assay_comments"])
    # Matched normal lung rows preserve healthy/Lung ex vivo classification
    normal_lung = chong_df[chong_df["attributed_sample_label"].str.contains("matched normal lung")]
    assert not normal_lung.empty
    assert set(normal_lung["source_tissue"]) == {"Lung"}
    assert set(normal_lung["disease"]) == {"healthy"}
    # All Chong 2020 sample labels match curated ms_samples in pmid_overrides.yaml
    chong_curated_labels = {
        s["sample_label"] for s in load_pmid_overrides()[32157095].get("ms_samples", [])
    }
    assert set(chong_df["attributed_sample_label"]).issubset(chong_curated_labels)

    assert len(nelde_df) == 204
    assert nelde_df["peptide"].nunique() == 125
    assert set(nelde_df["disease"]) == {
        "acute myeloid leukemia",
        "chronic lymphocytic leukemia",
        "melanoma",
        "ovarian carcinoma",
        "healthy",
    }
    # All Nelde 2022 cohort labels match curated ms_samples in pmid_overrides.yaml
    nelde_curated_labels = {
        s["sample_label"] for s in load_pmid_overrides()[35239002].get("ms_samples", [])
    }
    assert set(nelde_df["attributed_sample_label"]).issubset(nelde_curated_labels)
    # 2-digit HLA restrictions are preserved honestly without fabricated 4-digit guesses
    a02_rows = nelde_df[nelde_df["mhc_restriction"] == "HLA-A*02"]
    assert not a02_rows.empty
    assert set(a02_rows["allele_resolution"]) == {"two_digit"}
