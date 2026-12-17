"""Regression tests for #1174 (Schuster 2018 conflicts) and #1175 (2020/2023 IEDB reconciliation)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hitlist.assays import annotate_assays, positive_ms_mask
from hitlist.curation import (
    load_pmid_overrides,
    ms_excluded_pmids,
    resolve_mhc_annotation,
)
from hitlist.lineage import load_lineage
from hitlist.provenance import ContributorCollector

_REV_DIR = Path(__file__).resolve().parent.parent / "hitlist" / "data" / "evidence_revisions"


def test_schuster_2018_restriction_reconciliation_contract() -> None:
    """#1174: Verify Schuster 2018 1,330 H2-D*b/H2-K*b conflict resolution & motif proof."""
    doc = json.loads(
        (_REV_DIR / "schuster_2018_restriction_reconciliation.json").read_text(encoding="utf-8")
    )

    assert doc["pmid"] == 30084848
    assert doc["iedb_reference_id"] == 1033621
    assert doc["pride_accession"] == "PXD008733"
    assert doc["schema_version"] == 2
    assert doc["revision"] == "schuster_2018_restriction_reconciliation_v2"

    # #1217: Reconciled SYSMHC00018 archive counts vs exported observation counts
    sys18 = doc["sources"]["systemhc_atlas_180409"]
    assert sys18["sha256"] == "3db7aaa297f03ff201f46d06e6a2702ce07038aef89593d15604feb315d4164a"
    arc18 = sys18["archive_counts"]
    assert arc18["n_sysmhc00018_rows"] == 46578
    assert arc18["n_distinct_sample_labels"] == 171
    assert arc18["n_prob_ge_099_rows"] == 34950
    assert arc18["n_prob_ge_099_rows"] + arc18["n_excluded_below_prob"] == 46578
    exp18 = sys18["exported_observation_counts"]
    assert exp18["n_retained_exported_rows"] == 12976
    assert (
        arc18["n_excluded_below_prob"]
        + exp18["n_matched_same_study_redirected"]
        + exp18["n_within_systemhc_duplicate"]
        + exp18["n_retained_exported_rows"]
        == arc18["n_sysmhc00018_rows"]
    )
    cmp18 = sys18["live_iedb_comparison"]
    assert cmp18["n_exact_allele_peptide_matches_to_live_iedb"] == 1917
    assert cmp18["n_predicted_db_in_live_kb"] == 4
    assert cmp18["n_predicted_kb_in_live_db"] == 4

    # Source transition: all 33,043 legacy 2020 assay IDs replaced by 34,498 mAb-annotated rows
    vt = doc["version_transition"]
    assert vt["n_shared_assay_ids_2020_vs_live"] == 0
    assert vt["n_shared_assay_ids_2023_vs_live"] == 34498
    assert vt["n_distinct_pairs_2023_minus_live"] == 0

    # Complete accounting of all conflicts in both directions
    ca = doc["conflict_accounting"]
    assert ca["disposition"] == "superseded_iedb_gastrointestinal_tract_allele_swap"
    assert ca["do_not_append_legacy_2020_rows"] is True
    assert ca["n_mhcflurry_2020_db_to_live_kb_corpus_wide"] == 802
    assert ca["n_mhcflurry_2020_kb_to_live_db_corpus_wide"] == 528
    assert (
        ca["n_mhcflurry_2020_db_to_live_kb_corpus_wide"]
        + ca["n_mhcflurry_2020_kb_to_live_db_corpus_wide"]
        == ca["n_mhcflurry_2020_unmatched_corpus_wide"]
        == 1330
    )
    assert (
        ca["n_conflicts_from_2020_gastrointestinal_tract_only"]
        == ca["n_total_2020_iedb_only_pairs"]
    )
    assert ca["fraction_from_2020_gastrointestinal_tract_only"] == 1.0
    assert ca["n_unresolved_conflicts"] == 0

    # Independent motif validation proves both directions favor live mAb-annotated IEDB
    mv = doc["independent_motif_validation"]
    assert mv["legacy_2020_kb_to_live_db"]["n_db_motif"] > 500
    assert mv["legacy_2020_kb_to_live_db"]["n_kb_motif"] == 0
    assert mv["legacy_2020_db_to_live_kb"]["n_kb_motif"] > 700
    assert mv["legacy_2020_db_to_live_kb"]["n_db_motif"] <= 5

    # Exemplars exist for BOTH conflict directions and carry canonical motifs
    ex = doc["exemplars"]
    assert len(ex["legacy_2020_db_to_live_kb"]) >= 3
    for row in ex["legacy_2020_db_to_live_kb"]:
        assert row["iedb_2020_allele"] == "H2-D*b"
        assert row["live_allele"] == "H2-K*b"
        assert row["iedb_2020_tissue"] == "Gastrointestinal Tract"
        assert row["live_antibody"] == "Y-3"
        assert len(row["peptide"]) == 8 and row["peptide"][4] in ("F", "Y")

    assert len(ex["legacy_2020_kb_to_live_db"]) >= 3
    for row in ex["legacy_2020_kb_to_live_db"]:
        assert row["iedb_2020_allele"] == "H2-K*b"
        assert row["live_allele"] == "H2-D*b"
        assert row["iedb_2020_tissue"] == "Gastrointestinal Tract"
        assert row["live_antibody"] == "B22-249.R1"
        assert len(row["peptide"]) == 9 and row["peptide"][4] == "N"

    # PMID 30084848 note documents both physical mAb IP and computational filtering
    overrides = load_pmid_overrides()
    note = str(overrides[30084848].get("note", ""))
    assert "B22-249.R1" in note
    assert "Y-3" in note
    assert "Gastrointestinal Tract" in note

    # Lineage registry keeps Schuster 2018 arms linked under PRIDE:PXD008733
    lineage = load_lineage()
    pxd_ids = {
        str(ent.get("identity_id", ""))
        for ent in lineage.get("entities", [])
        if str(ent.get("identity_id", "")).startswith("origin:PXD008733:")
    }
    assert set(doc["evidence_separation"]["experimental_origins"]).issubset(pxd_ids)


def test_historical_iedb_2020_2023_reconciliation_contract() -> None:
    """#1175: Verify complete accounting of 2020/2023 binding, qualitative, MS, and equine parity."""
    doc = json.loads(
        (_REV_DIR / "historical_iedb_reconciliation_2020_2023.json").read_text(encoding="utf-8")
    )

    qa = doc["quantitative_binding_audit"]
    assert qa["fit_2020"]["n_quantitative_rows"] == 136922
    assert qa["fit_2020"]["n_no_matching_nm_pmhc"] == 1
    assert qa["fit_2_3_0"]["n_quantitative_rows"] == 144796
    assert qa["fit_2_3_0"]["n_no_matching_nm_pmhc"] == 0
    assert qa["fit_2_3_0"]["n_rel_err_ge_1e4_or_op_mismatch"] == 7
    assert qa["fit_2_3_0"]["n_unresolved"] == 0

    # All 8 residual 2020 binding rows enumerated (1 quantitative + 7 qualitative)
    res_2020 = doc["residual_2020_binding_rows"]
    assert len(res_2020) == 8
    assert sum(1 for r in res_2020 if r["measurement_type"] == "quantitative") == 1
    assert sum(1 for r in res_2020 if r["measurement_type"] == "qualitative") == 7
    assert {r["iedb_reference_id"] for r in res_2020} == {1032559, 1014917}

    # All 7 residual 2.3.0 Sette numeric discrepancies traced to retired duplicates
    res_230 = doc["residual_2_3_0_sette_discrepancies"]
    assert len(res_230) == 7
    for r in res_230:
        assert r["retired_2023_assay_id"] != r["retained_live_assay_id"]
        assert r["disposition"].startswith("superseded_iedb_duplicate_")

    # Qualitative affinity: 143 non-classical + 247 other_assays, 0 missing
    qual = doc["qualitative_affinity_audit_2_3_0"]
    assert qual["n_qualitative_rows"] == 41450
    assert qual["n_matched_non_classical_binding"] == 143
    assert qual["n_matched_other_assays"] == 247
    assert qual["n_truly_missing"] == 0
    assert "Edman degradation" in qual["other_assays_methods"]
    assert "coelution" in qual["other_assays_methods"]

    # Unmatched MS: negative outcomes quarantined + 2 Xia/Yan 2008 rows excluded via exclude_from_ms
    ms = doc["unmatched_ms_audit_2_3_0"]
    assert ms["n_negative_ms_quarantined_in_other_assays"] >= 2115
    xia = ms["xia_yan_2008_secreted_mhc_rows"]
    assert len(xia) == 2
    assert {r["peptide"] for r in xia} == {"KILTIYSTV", "TIGECPKYV"}
    assert 18687473 in ms_excluded_pmids()

    # Equine parity
    eq = doc["equine_allele_parity"]
    assert eq["n_binding_rows_2_3_0"] == eq["n_binding_rows_live"] == 758
    assert eq["n_ms_rows_2_3_0"] == eq["n_ms_rows_live"] == 104


def test_equine_and_chicken_allele_alias_normalization() -> None:
    """#1175 / #559: Verify archived equine spellings resolve and chicken Gaga-BF2*021:01 is preserved."""
    eq1 = resolve_mhc_annotation("Eqca-1*00101", "I", "Equus caballus").as_record_fields()
    eq2 = resolve_mhc_annotation("Eqca-1*00201", "I", "Equus caballus").as_record_fields()
    eq16 = resolve_mhc_annotation("Eqca-16*00101", "I", "Equus caballus").as_record_fields()
    assert eq1["mhc_restriction"] == "Eqca-1*001:01"
    assert eq2["mhc_restriction"] == "Eqca-1*002:01"
    assert eq16["mhc_restriction"] == "Eqca-16*001:01"

    # #559 guard: Gaga-BF2*021:01 is preserved as deposited rather than zero-stripped
    bf2_ipd = resolve_mhc_annotation("Gaga-BF2*021:01", "I", "Gallus gallus").as_record_fields()
    assert bf2_ipd["mhc_restriction"] == "Gaga-BF2*021:01"


def test_negative_ms_and_qualitative_methods_never_enter_positive_ms() -> None:
    """#1175: Negative MS rows and Edman/coelution rows are excluded from positive_ms_mask."""
    frame = pd.DataFrame(
        [
            {
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "assay_comments": "",
                "source": "iedb",
            },
            {
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Negative",
                "assay_comments": "",
                "source": "iedb",
            },
            {
                "assay_method": "cellular MHC/Edman degradation",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "assay_comments": "",
                "source": "iedb",
            },
            {
                "assay_method": "purified MHC/coelution",
                "response_measured": "qualitative binding",
                "qualitative_measurement": "Positive",
                "assay_comments": "",
                "source": "iedb",
            },
        ]
    )
    annotated = annotate_assays(frame)
    mask = positive_ms_mask(annotated)
    assert list(mask) == [True, False, False, False]


def test_contributor_redirect_deduplicates_superseded_versions_without_duplicating_rows(
    tmp_path: Path,
) -> None:
    """#1174 / #1175: Superseded source versions redirect cleanly via ContributorCollector."""
    out_path = tmp_path / "contributors.parquet"
    with ContributorCollector() as collector:
        live_src = collector.record(
            "iedb:2026",
            1,
            {
                "assay_iri": "http://www.iedb.org/assay/22755958",
                "peptide": "FPVRPQVPL",
                "mhc_restriction": "HLA-B*07:02",
                "quantitative_value": 7.1,
                "measurement_inequality": "=",
            },
            ["22755958", "FPVRPQVPL", "HLA-B*07:02", "7.1", "="],
        )
        live_obs = collector.observe(live_src)

        retired_src = collector.record(
            "iedb:2023",
            1,
            {
                "assay_iri": "http://www.iedb.org/assay/202879",
                "peptide": "FPVRPQVPL",
                "mhc_restriction": "HLA-B*07:02",
                "quantitative_value": 13.0,
                "measurement_inequality": "=",
            },
            ["202879", "FPVRPQVPL", "HLA-B*07:02", "13.0", "="],
        )
        retired_obs = collector.observe(retired_src)
        collector.redirect(retired_obs, live_obs, "supplementary_overlap")

        collector.write([pd.DataFrame([{"provenance_id": live_obs}])], out_path)
    rows = pd.read_parquet(out_path)
    # Both source records survive in contributor provenance pointing to one canonical observation
    assert len(rows) == 2
    assert set(rows["provenance_id"]) == {live_obs}
    assert set(rows["source_dataset"]) == {"iedb:2026", "iedb:2023"}
    assert {tuple(json.loads(r)) for r in rows["relationships"]} == {
        ("retained",),
        ("supplementary_overlap",),
    }
