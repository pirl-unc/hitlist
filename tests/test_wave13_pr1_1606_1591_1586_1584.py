"""Regression tests for Wave 13 PR 1 (#1606, #1591, #1586, #1584)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hitlist import bundle_tables, curation, prepare_affinity_training_data
from hitlist.binding_assay_context import (
    METHOD_REVIEW_COLUMNS,
    METHOD_REVIEW_REVISION,
    binding_method_review_contract,
    review_binding_assay_methods,
    summarize_binding_method_reviews,
)
from hitlist.curation import classify_ms_row
from hitlist.curation_yaml import load_curation_yaml
from hitlist.line_expression import (
    compute_peptide_origin,
    resolve_sample_expression_anchor,
)
from hitlist.perturbation_schema import (
    PERTURBED_INTERVENTION_TYPES,
    extract_structured_perturbation_contrasts,
)
from hitlist.training_corpus import (
    _enrich_quantitative_ms_expression_anchors,
    export_training_corpus,
    verify_training_corpus,
)

# ── #1606: Buus 2010 1019xxx direct-folding calibration group ────────────────


def test_1606_contract_pins_empirical_audit_and_separates_calibration_groups() -> None:
    contract = binding_method_review_contract()
    assert contract["schema_version"] == 2
    assert contract["revision"] == METHOD_REVIEW_REVISION == "binding_assay_method_reviews_v2"
    assert "resolved_assay_mechanism" in METHOD_REVIEW_COLUMNS
    assert "assay_calibration_group" in METHOD_REVIEW_COLUMNS

    dtu_comp = next(
        r
        for r in contract["reviews"]
        if r["protocol_id"] == "iedb:pmid:12135423:dtu_competitive_fluorescence_kd:v1"
    )
    assert dtu_comp["resolved_assay_mechanism"] == "direct_refolding_assembly_kd"
    assert dtu_comp["assay_calibration_group"] == "purified_mhc_direct_refolding_kd_pmid_12135423"
    audit = dtu_comp["empirical_audit"]
    assert (
        audit["presto_ci_corpus_v12_matched_pairs"]["vs_buus_direct_fluorescence"][
            "n_matched_pairs"
        ]
        == 185
    )
    assert (
        audit["hitlist_ci_corpus_v13_equality_matched_pairs"]["vs_direct_fluorescence"][
            "n_matched_pairs"
        ]
        == 183
    )
    assert (
        abs(
            audit["hitlist_ci_corpus_v13_equality_matched_pairs"]["vs_direct_fluorescence"][
                "median_log10_diff"
            ]
        )
        < 0.01
    )
    assert (
        audit["hitlist_ci_corpus_v13_equality_matched_pairs"][
            "vs_competitive_fluorescence_non_1019"
        ]["median_log10_diff"]
        < -2.0
    )

    sample = pd.DataFrame(
        [
            {
                "provenance_id": "obs:1019",
                "assay_iri": "http://www.iedb.org/assay/1715424",
                "reference_iri": "http://www.iedb.org/reference/1019354",
                "submission_id": "1000447",
                "pmid": pd.NA,
                "peptide": "SLYNTVATL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "dissociation constant KD",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "64.9",
                "quantitative_value": 64.9,
                "is_binding_assay": True,
                "assay_comments": "Quantitative peptide-HLA assay (see PMID: 12135423).",
            },
            {
                "provenance_id": "obs:true_comp_fl",
                "assay_iri": "http://www.iedb.org/assay/9900101",
                "reference_iri": "http://www.iedb.org/reference/1039999",
                "submission_id": "",
                "pmid": 31201628,
                "peptide": "SLYNTVATL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "dissociation constant KD",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "14000.0",
                "quantitative_value": 14000.0,
                "is_binding_assay": True,
                "assay_comments": "Fluorescence polarization competition.",
            },
            {
                "provenance_id": "obs:loci",
                "assay_iri": "http://www.iedb.org/assay/9900102",
                "reference_iri": "http://www.iedb.org/reference/1029999",
                "submission_id": "1000700",
                "pmid": pd.NA,
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "dissociation constant KD (~EC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "35.0",
                "quantitative_value": 35.0,
                "is_binding_assay": True,
                "assay_comments": "Luminescence Oxygen Channeling Immunoassay (LOCI).",
            },
            {
                "provenance_id": "obs:drift",
                "assay_iri": "http://www.iedb.org/assay/1715998",
                "reference_iri": "http://www.iedb.org/reference/1019354",
                "submission_id": "1000447",
                "pmid": pd.NA,
                "peptide": "NLVPMVATV",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/direct/ELISA",
                "response_measured": "dissociation constant KD",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_measurement": "20.0",
                "quantitative_value": 20.0,
                "is_binding_assay": True,
                "assay_comments": "Quantitative peptide-HLA assay (see PMID: 12135423).",
            },
        ]
    )

    reviewed = review_binding_assay_methods(sample)
    # Raw IEDB tags and measurements stay untouched verbatim
    assert reviewed["assay_method"].tolist() == sample["assay_method"].tolist()
    assert reviewed["response_measured"].tolist() == sample["response_measured"].tolist()
    assert reviewed["quantitative_value"].tolist() == sample["quantitative_value"].tolist()

    by_id = reviewed.set_index("provenance_id")
    # 1019xxx is separated from true competitive/fluorescence in assay_calibration_group
    assert (
        by_id.loc["obs:1019", "assay_calibration_group"]
        == "purified_mhc_direct_refolding_kd_pmid_12135423"
    )
    assert by_id.loc["obs:1019", "resolved_assay_mechanism"] == "direct_refolding_assembly_kd"
    assert (
        by_id.loc["obs:true_comp_fl", "assay_calibration_group"]
        == "purified MHC/competitive/fluorescence"
    )
    assert (
        by_id.loc["obs:1019", "assay_calibration_group"]
        != by_id.loc["obs:true_comp_fl", "assay_calibration_group"]
    )
    # LOCI stays untouched
    assert by_id.loc["obs:loci", "method_review_status"] == "not_source_reviewed"
    assert by_id.loc["obs:loci", "assay_calibration_group"] == "purified MHC/direct/fluorescence"
    # Drift detection prevents silent re-pooling
    assert (
        by_id.loc["obs:drift", "method_review_status"] == "upstream_tag_changed_requires_rereview"
    )
    assert by_id.loc["obs:drift", "resolved_assay_mechanism"] == ""
    assert by_id.loc["obs:drift", "assay_calibration_group"] == ""

    summary = summarize_binding_method_reviews(reviewed)
    assert (
        summary["by_assay_calibration_group"]["purified_mhc_direct_refolding_kd_pmid_12135423"] == 1
    )
    assert summary["by_resolved_assay_mechanism"]["direct_refolding_assembly_kd"] == 1

    # Propagates into prepare_affinity_training_data()
    sel = prepare_affinity_training_data(sample, species="Homo sapiens")
    acc = sel.accepted.set_index("provenance_id")
    assert (
        acc.loc["obs:1019", "assay_calibration_group"]
        == "purified_mhc_direct_refolding_kd_pmid_12135423"
    )
    assert acc.loc["obs:1019", "resolved_assay_mechanism"] == "direct_refolding_assembly_kd"
    assert acc.loc["obs:1019", "assay_method"] == "purified MHC/competitive/fluorescence"


# ── #1591: PMID 34357683 C1R cancer & EBV flags ──────────────────────────────


def test_1591_pmid_34357683_c1r_flags_at_fact_and_sample_level_and_controls() -> None:
    # Fact-level replay of representative assays 16275220 (DR), 16275217 (DQ), 16275265 (DP)
    from hitlist.curation import expand_allele_set

    representative = [
        ("http://www.iedb.org/assay/16275220", "HLA-DR", "APGNYLGLVSLD"),
        ("http://www.iedb.org/assay/16275217", "HLA-DQ", "DPAQVNGLVSLD"),
        ("http://www.iedb.org/assay/16275265", "HLA-DP", "EPVTYLGLVSLD"),
    ]
    obs_rows = []
    for iri, locus, pep in representative:
        allele_set, _, _ = expand_allele_set(locus, pmid=34357683, mhc_class="II")
        res = classify_ms_row(
            process_type="No immunization",
            disease="",
            culture_condition="Cell Line / Clone",
            source_tissue="blood",
            cell_name="B cell",
            pmid=34357683,
            mhc_restriction=locus,
        )
        assert res["src_cancer"] is False
        assert res["src_ebv_lcl"] is True
        assert res["src_cell_line"] is True
        assert res["src_ex_vivo"] is False
        assert res["is_monoallelic"] is False
        assert res["monoallelic_host"] == ""
        assert res["cell_line_name"] == "C1R"
        assert res["cell_type"] == "B-cell"
        obs_rows.append(
            {
                "assay_iri": iri,
                "pmid": 34357683,
                "source": "iedb",
                "peptide": pep,
                "mhc_restriction": locus,
                "mhc_allele_set": allele_set,
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_name": "B cell",  # raw IEDB name preserved verbatim
                "source_tissue": "blood",
                "culture_condition": "Cell Line / Clone",
                "process_type": "No immunization",
                "disease": "",
                **res,
            }
        )

    # Sample-level check: DR, DQ, DP remain 3 distinct samples with restored flags & raw name intact
    obs_df = pd.DataFrame(obs_rows)
    assert set(obs_df["cell_name"]) == {"B cell"}
    samples = bundle_tables.build_samples_table(obs_df)
    assert len(samples) == 3
    assert set(samples["mhc_allele_set"]) == {
        "HLA-DRB1*12:01",
        "HLA-DQB1*03:01",
        "HLA-DPB1*04:01",
    }
    assert samples["sample_id"].nunique() == 3
    assert (~samples["src_cancer"]).all()
    assert samples["src_ebv_lcl"].all()
    assert samples["src_cell_line"].all()
    assert (~samples["is_monoallelic"]).all()
    assert set(samples["cell_line_name"]) == {"C1R"}
    if "cell_name" in samples.columns:
        assert set(samples["cell_name"]) == {"B cell"}

    # Control 1: PMID 25880248 C1R monoallelic control keeps its exact flags
    c1r_ctrl = classify_ms_row(
        process_type="No immunization",
        disease="",
        culture_condition="Cell Line / Clone",
        source_tissue="blood",
        cell_name="HMy2.C1R cell (B cell)",
        pmid=25880248,
        mhc_restriction="HLA-A*01:01",
    )
    assert c1r_ctrl["src_cancer"] is False
    assert c1r_ctrl["src_ebv_lcl"] is True
    assert c1r_ctrl["src_cell_line"] is True
    assert c1r_ctrl["is_monoallelic"] is True
    assert c1r_ctrl["monoallelic_host"] == "C1R"

    # Control 2: Generic B cell in an unrelated study is NOT changed
    generic_b_line = classify_ms_row(
        process_type="No immunization",
        disease="",
        culture_condition="Cell Line / Clone",
        source_tissue="blood",
        cell_name="B cell",
        pmid=99999991,
        mhc_restriction="HLA-DR",
    )
    assert generic_b_line["src_cancer"] is True
    assert generic_b_line["src_ebv_lcl"] is False
    assert generic_b_line["cell_line_name"] == "B cell"

    generic_b_primary = classify_ms_row(
        process_type="No immunization",
        disease="",
        culture_condition="Direct Ex Vivo",
        source_tissue="blood",
        cell_name="B cell",
        pmid=99999992,
        mhc_restriction="HLA-DR",
    )
    assert generic_b_primary["src_cancer"] is False
    assert generic_b_primary["src_ebv_lcl"] is False
    assert generic_b_primary["src_cell_line"] is False
    assert generic_b_primary["src_healthy_tissue"] is True


# ── #1586: Unresolved tissue labels never enter line_expression FKs ──────────


def test_1586_molt4_regression_and_four_expression_states_distinct() -> None:
    indexed = frozenset(
        {("GTEx:Liver", "gtex_rnaseq"), ("HPA:lymph node", "hpa_tissue"), ("HeLa", "depmap_rna")}
    )

    # 1. MOLT-4 (temponeras_2022_erap2i) with disease context T-ALL and no MOLT-4 profile:
    #    must stay unassigned (tier 6, empty key), never emitting ("T-ALL", "hpa_tissue").
    molt4_missing = resolve_sample_expression_anchor(
        "MOLT-4 Control",
        cell_name="MOLT-4",
        pmid=35163832,
        lineage_tissue="T-ALL",
        available_profiles=indexed,
    )
    assert molt4_missing.expression_match_tier == 6
    assert molt4_missing.expression_key == ""
    assert molt4_missing.expression_backend == "none"
    assert "T-ALL" in molt4_missing.reason
    assert "unindexed tissue" in molt4_missing.reason

    # 2. Unknown / missing tissue vs unindexed tissue remain distinguishable in reason
    unknown_tissue = resolve_sample_expression_anchor(
        "Unlabeled primary biopsy",
        lineage_tissue="unknown",
        available_profiles=indexed,
    )
    assert unknown_tissue.expression_match_tier == 6
    assert unknown_tissue.expression_key == ""
    assert unknown_tissue.expression_backend == "none"
    assert "unindexed tissue" not in unknown_tissue.reason

    unindexed_tissue = resolve_sample_expression_anchor(
        "Primary melanoma TIL",
        lineage_tissue="Melanoma TIL",
        available_profiles=indexed,
    )
    assert unindexed_tissue.expression_match_tier == 6
    assert unindexed_tissue.expression_key == ""
    assert unindexed_tissue.expression_backend == "none"
    assert "unindexed tissue 'Melanoma TIL'" in unindexed_tissue.reason

    # 3. Valid indexed tissue proxy (tier 5) stays distinct from exact-line expression (tier 1)
    tissue_proxy = resolve_sample_expression_anchor(
        "Primary liver biopsy",
        lineage_tissue="liver",
        available_profiles=indexed,
    )
    assert tissue_proxy.expression_match_tier == 5
    assert tissue_proxy.expression_backend == "gtex_rnaseq"
    assert tissue_proxy.expression_key == "GTEx:Liver"

    exact_line = resolve_sample_expression_anchor(
        "HeLa cells",
        available_profiles=indexed,
    )
    assert exact_line.expression_match_tier == 1
    assert exact_line.expression_backend == "depmap_rna"
    assert exact_line.expression_key == "HeLa"

    # 4. Measured zero TPM in an indexed profile remains distinct from unassigned (no_anchor)
    zero_expr = pd.DataFrame(
        {
            "line_key": ["HeLa"],
            "backend": ["depmap_rna"],
            "source_id": ["DepMap_24Q4_gene"],
            "granularity": ["gene"],
            "gene_id": ["ENSG000001"],
            "gene_name": ["MAGEA1"],
            "transcript_id": [""],
            "tpm": [0.0],
            "log2_tpm": [0.0],
        }
    )
    origin_zero = compute_peptide_origin(
        "EADPTGHSY",
        candidate_genes=["MAGEA1"],
        line_expression_df=zero_expr,
    )
    assert origin_zero["peptide_origin_tpm"] == 0.0
    assert origin_zero["peptide_origin_resolution"] == "gene_only"

    origin_no_anchor = compute_peptide_origin(
        "EADPTGHSY",
        candidate_genes=["MAGEA1"],
        line_expression_df=zero_expr.iloc[:0],
    )
    assert pd.isna(origin_no_anchor["peptide_origin_tpm"])
    assert origin_no_anchor["peptide_origin_resolution"] == "no_anchor"


def test_1586_samples_and_qms_expression_fk_validation_including_linked_rows(
    tmp_path: Path,
) -> None:
    # Build a minimal bundle containing both an indexed profile (HeLa) and an unindexed tissue
    # (T-ALL / trachea), plus a linked quantitative_ms row inheriting from samples.
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    line_expr = pd.DataFrame(
        [
            {
                "line_key": "HeLa",
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_gene",
                "granularity": "gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 0.0,
                "log2_tpm": 0.0,
            },
            {
                "line_key": "HPA:lymph node",
                "backend": "hpa_tissue",
                "source_id": "HPA_v24_tissue_rna",
                "granularity": "gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "",
                "tpm": 15.2,
                "log2_tpm": 4.02,
            },
        ]
    )
    line_expr.to_parquet(bundle / "line_expression.parquet", index=False)

    obs = pd.DataFrame(
        [
            {
                "provenance_id": "obs:1",
                "pmid": 35163832,
                "source": "iedb",
                "assay_iri": "http://example/a1",
                "reference_iri": "http://example/r1",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_name": "MOLT-4",
                "cell_line_name": "MOLT-4",
                "source_tissue": "T-ALL",
                "src_cell_line": True,
                "is_monoallelic": False,
                "is_non_peptide_ligand": False,
                "is_potential_contaminant": False,
                "has_ptm": False,
            },
            {
                "provenance_id": "obs:2",
                "pmid": 20000002,
                "source": "iedb",
                "assay_iri": "http://example/a2",
                "reference_iri": "http://example/r2",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "peptide": "SLYNTVATL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_name": "HeLa",
                "cell_line_name": "HeLa",
                "source_tissue": "cervix",
                "src_cell_line": True,
                "is_monoallelic": False,
                "is_non_peptide_ligand": False,
                "is_potential_contaminant": False,
                "has_ptm": False,
            },
            {
                "provenance_id": "obs:3",
                "pmid": 20000003,
                "source": "iedb",
                "assay_iri": "http://example/a3",
                "reference_iri": "http://example/r3",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "peptide": "NLVPMVATV",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_name": "primary tissue",
                "cell_line_name": "",
                "source_tissue": "lymph node",
                "src_cell_line": False,
                "is_monoallelic": False,
                "is_non_peptide_ligand": False,
                "is_potential_contaminant": False,
                "has_ptm": False,
            },
        ]
    )
    samples = bundle_tables.build_samples_table(obs, line_expression=line_expr)
    by_pmid = samples.set_index("pmid")
    # MOLT-4 / T-ALL has no indexed profile -> unassigned tier 6, original source_tissue preserved
    assert by_pmid.loc[35163832, "line_key"] == ""
    assert by_pmid.loc[35163832, "expression_backend"] == "none"
    assert int(by_pmid.loc[35163832, "expression_match_tier"]) == 6
    assert bool(by_pmid.loc[35163832, "has_line_expression"]) is False
    assert by_pmid.loc[35163832, "source_tissue"] == "T-ALL"
    # Indexed exact line & indexed HPA tissue proxy both resolve cleanly
    assert by_pmid.loc[20000002, "line_key"] == "HeLa"
    assert by_pmid.loc[20000002, "expression_backend"] == "depmap_rna"
    assert bool(by_pmid.loc[20000002, "has_line_expression"]) is True
    assert by_pmid.loc[20000003, "line_key"] == "HPA:lymph node"
    assert by_pmid.loc[20000003, "expression_backend"] == "hpa_tissue"
    assert bool(by_pmid.loc[20000003, "has_line_expression"]) is True

    # Attach sample_id onto observations and write minimal bundle for export + verify
    obs["sample_id"] = obs["pmid"].map(samples.set_index("pmid")["sample_id"])
    obs.to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)
    samples.to_parquet(bundle / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "provenance_id": "b:1",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "pmid": 20000004,
                "assay_iri": "http://example/b1",
                "reference_iri": "http://example/rb1",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 15.0,
                "qualitative_measurement": "Positive",
                "is_binding_assay": True,
                "is_non_peptide_ligand": False,
            }
        ]
    ).to_parquet(bundle / "binding.parquet", index=False)
    (bundle / "observations_meta.json").write_text(json.dumps({"artifact_version": 11}) + "\n")

    molt4_sid = str(by_pmid.loc[35163832, "sample_id"])
    hela_sid = str(by_pmid.loc[20000002, "sample_id"])
    qms_path = tmp_path / "qms.parquet"
    pd.DataFrame(
        [
            {
                "measurement_id": "q:molt4_unlinked",
                "dataset_id": "temponeras_2022_erap2i",
                "pmid": 35163832,
                "ms_sample_id": "",
                "cell_line_name": "MOLT-4",
                "sample_label": "MOLT-4 Control",
                "source_tissue": "T-ALL",
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "proteasome;tap_transport;mhc_binding;ms_detection",
                "excluded_processing_stages": "",
                "active_machinery": "",
                "absent_machinery": "",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "quant_value": 1000.0,
                "value_status": "observed",
            },
            {
                "measurement_id": "q:molt4_linked",
                "dataset_id": "temponeras_2022_erap2i",
                "pmid": 35163832,
                "ms_sample_id": molt4_sid,
                "cell_line_name": "MOLT-4",
                "sample_label": "MOLT-4 Control",
                "source_tissue": "T-ALL",
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "proteasome;tap_transport;mhc_binding;ms_detection",
                "excluded_processing_stages": "",
                "active_machinery": "",
                "absent_machinery": "",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "quant_value": 1100.0,
                "value_status": "observed",
            },
            {
                "measurement_id": "q:hela_linked",
                "dataset_id": "demo_hela",
                "pmid": 20000002,
                "ms_sample_id": hela_sid,
                "cell_line_name": "HeLa",
                "sample_label": "HeLa",
                "source_tissue": "cervix",
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "proteasome;tap_transport;mhc_binding;ms_detection",
                "excluded_processing_stages": "",
                "active_machinery": "",
                "absent_machinery": "",
                "peptide": "SLYNTVATL",
                "mhc_restriction": "HLA-A*02:01",
                "quant_value": 2500.0,
                "value_status": "observed",
            },
        ]
    ).to_parquet(qms_path, index=False)

    out_dir = tmp_path / "exported"
    export_training_corpus(
        out_dir,
        bundle_dir=bundle,
        quantitative_ms_file=qms_path,
        include_processing_assays=False,
        include_mappings=False,
        include_bulk_proteomics=False,
    )
    assert verify_training_corpus(out_dir)["verified"] is True

    qms_out = pd.read_parquet(out_dir / "quantitative_ms.parquet").set_index("measurement_id")
    assert qms_out.loc["q:molt4_unlinked", "line_key"] == ""
    assert qms_out.loc["q:molt4_unlinked", "expression_backend"] == "none"
    assert qms_out.loc["q:molt4_linked", "line_key"] == ""
    assert qms_out.loc["q:molt4_linked", "expression_backend"] == "none"
    assert qms_out.loc["q:hela_linked", "line_key"] == "HeLa"
    assert qms_out.loc["q:hela_linked", "expression_backend"] == "depmap_rna"

    # Also verify _enrich_quantitative_ms_expression_anchors clears stale linked sample keys
    stale_samples = samples.copy()
    stale_samples.loc[stale_samples["pmid"] == 35163832, "line_key"] = "T-ALL"
    stale_samples.loc[stale_samples["pmid"] == 35163832, "expression_backend"] = "hpa_tissue"
    enriched = _enrich_quantitative_ms_expression_anchors(
        pd.read_parquet(qms_path),
        samples_df=stale_samples,
        available_profiles=frozenset({("HeLa", "depmap_rna"), ("HPA:lymph node", "hpa_tissue")}),
    ).set_index("measurement_id")
    assert enriched.loc["q:molt4_linked", "line_key"] == ""
    assert enriched.loc["q:molt4_linked", "expression_backend"] == "none"

    # Tampering quantitative_ms.parquet or samples.parquet with an unindexed FK fails verification
    def _refresh_manifest(filename: str) -> None:
        mf_path = out_dir / "manifest.json"
        mf = json.loads(mf_path.read_text())
        raw = (out_dir / filename).read_bytes()
        mf["files"][filename]["sha256"] = hashlib.sha256(raw).hexdigest()
        mf["files"][filename]["size_bytes"] = len(raw)
        mf_path.write_text(json.dumps(mf, indent=2) + "\n")

    bad_qms = pd.read_parquet(out_dir / "quantitative_ms.parquet")
    bad_qms.loc[0, "line_key"] = "T-ALL"
    bad_qms.loc[0, "expression_backend"] = "hpa_tissue"
    bad_qms.to_parquet(out_dir / "quantitative_ms.parquet", index=False)
    _refresh_manifest("quantitative_ms.parquet")
    with pytest.raises(ValueError, match="unindexed \\(line_key, expression_backend\\)"):
        verify_training_corpus(out_dir)


# ── #1584: Explicit absence ('none') distinct from unknown ('') ──────────────


def test_1584_three_state_assertions_and_gene_lists_preserved(tmp_path: Path) -> None:
    fixture = [
        {
            "pmid": 99991584,
            "study_label": "Synthetic #1584 three-state fixture",
            "ms_samples": [
                {
                    "sample_label": "Missing cytokines (unestablished)",
                    "condition": "baseline uncurated",
                    "condition_id": "missing_arm",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                },
                {
                    "sample_label": "Explicit no cytokines / no drug / no KO",
                    "condition": "unperturbed explicit absence",
                    "condition_id": "explicit_none_arm",
                    "condition_status": "annotated",
                    "condition_control": "untreated",
                    "condition_cytokines": "none",
                    "condition_drugs": "none",
                    "condition_knockout_genes": "none",
                    "condition_knockdown_genes": "none",
                    "condition_overexpression_genes": "none",
                },
                {
                    "sample_label": "Unspecified cytokine exposure",
                    "condition": "cytokine stimulated",
                    "condition_id": "unspecified_arm",
                    "condition_status": "annotated",
                    "condition_cytokines": "unspecified",
                },
                {
                    "sample_label": "Multi-intervention KO + KD + OE + cytokine",
                    "condition": "ERAP1;ERAP2 KO + TAPBP KD + NLRC5 OE + IFNG",
                    "condition_id": "multi_gene_arm",
                    "condition_status": "annotated",
                    "condition_combination": "simultaneous",
                    "condition_knockout_genes": "ERAP1;ERAP2",
                    "condition_knockdown_genes": "TAPBP",
                    "condition_overexpression_genes": "NLRC5",
                    "condition_cytokines": "IFNG",
                },
            ],
        }
    ]
    path = tmp_path / "overrides.yaml"
    path.write_text(yaml.safe_dump(fixture))

    df = extract_structured_perturbation_contrasts(overrides_path=path).set_index("arm_id")
    # Missing stays ""
    assert df.loc["missing_arm", "cytokines"] == ""
    assert df.loc["missing_arm", "intervention_type"] == "unperturbed_control"
    # Explicit "none" round-trips verbatim and never promotes to an active exposure
    assert df.loc["explicit_none_arm", "cytokines"] == "none"
    assert df.loc["explicit_none_arm", "drugs"] == "none"
    assert df.loc["explicit_none_arm", "knockout_genes"] == "none"
    assert df.loc["explicit_none_arm", "knockdown_genes"] == "none"
    assert df.loc["explicit_none_arm", "overexpression_genes"] == "none"
    assert df.loc["explicit_none_arm", "intervention_type"] == "unperturbed_control"
    assert df.loc["explicit_none_arm", "intervention_types"] == "unperturbed_control"
    assert bool(df.loc["explicit_none_arm", "is_control_arm"]) is True
    # "unspecified" activates the intervention without inventing a gene target
    assert df.loc["unspecified_arm", "cytokines"] == "unspecified"
    assert df.loc["unspecified_arm", "intervention_type"] == "cytokine"
    assert df.loc["unspecified_arm", "target_gene"] == ""
    # Multi-intervention arm preserves original KO/KD/OE gene lists verbatim
    assert df.loc["multi_gene_arm", "knockout_genes"] == "ERAP1;ERAP2"
    assert df.loc["multi_gene_arm", "knockdown_genes"] == "TAPBP"
    assert df.loc["multi_gene_arm", "overexpression_genes"] == "NLRC5"
    assert df.loc["multi_gene_arm", "cytokines"] == "IFNG"
    assert df.loc["multi_gene_arm", "intervention_type"] == "knockout"
    assert set(df.loc["multi_gene_arm", "intervention_types"].split(";")) == {
        "cytokine",
        "knockdown",
        "knockout",
        "overexpression",
    }


def test_1584_live_registry_40684438_37759700_and_all_explicit_none_roundtrip() -> None:
    # Check the missing cytokine field on Neumann's own arm (#1571).
    spot = extract_structured_perturbation_contrasts(
        pmids=[40684438, 37759700, 23817722], include_unprofiled=True
    ).set_index("arm_id")
    for spleen_id in (
        "nanaware_2025_spleen_healthy_class1",
        "nanaware_2025_spleen_healthy_class2",
    ):
        assert spot.loc[spleen_id, "cytokines"] == "none"
        assert spot.loc[spleen_id, "intervention_type"] == "unperturbed_control"
        assert "cytokine" not in spot.loc[spleen_id, "intervention_types"].split(";")
    assert spot.loc["neumann_2013_nsclc_non_classical", "cytokines"] == ""
    assert spot.loc["nanaware_2025_islets_cytokines_class1", "cytokines"] == "IFNG;IL1B;TNF"
    assert spot.loc["nanaware_2025_islets_cytokines_class1", "intervention_type"] == "cytokine"

    assert spot.loc["schmalen_2023_a549_untreated", "cytokines"] == "none"
    assert spot.loc["schmalen_2023_a549_untreated", "intervention_type"] == "unperturbed_control"
    assert spot.loc["schmalen_2023_a549_ifng", "cytokines"] == "IFNG"
    assert spot.loc["schmalen_2023_a549_ifng", "intervention_type"] == "cytokine"

    # 2. Full registry round-trip of every explicit 'none' assertion across all curated arms
    field_to_col_and_itype = {
        "condition_knockout_genes": ("knockout_genes", "knockout"),
        "condition_knockdown_genes": ("knockdown_genes", "knockdown"),
        "condition_overexpression_genes": ("overexpression_genes", "overexpression"),
        "condition_genetic_variants": ("variant_or_allele", None),
        "condition_cytokines": ("cytokines", "cytokine"),
        "condition_drugs": ("drugs", "small_molecule_drug"),
        "condition_infection": ("infection", "infection"),
        "condition_stimulation": ("stimulation", "stimulation"),
        "condition_transfection": ("transfection", "transfection"),
        "condition_transduction": ("transduction", "overexpression"),
        "condition_antigen_exposure": ("antigen_exposure", "antigen_exposure"),
        "condition_vehicle": ("vehicle", None),
        "condition_baseline_engineering": ("baseline_engineering", None),
    }
    full = extract_structured_perturbation_contrasts(include_unprofiled=True)
    by_pmid_arm = {(int(row["pmid"]), str(row["arm_id"])): row for row in full.to_dict("records")}

    entries = load_curation_yaml(curation._data_path("pmid_overrides.yaml"))
    n_none_roundtripped = 0
    for study in entries:
        pmid = int(study["pmid"])
        for arm in study.get("ms_samples") or []:
            arm_id = str(arm.get("condition_id") or "").strip()
            if not arm_id:
                continue
            projected = by_pmid_arm[(pmid, arm_id)]
            active_types = set(str(projected["intervention_types"]).split(";"))
            for yaml_key, (out_col, associated_itype) in field_to_col_and_itype.items():
                raw = arm.get(yaml_key)
                if isinstance(raw, str) and raw.strip().casefold() == "none":
                    assert projected[out_col] == "none", (pmid, arm_id, yaml_key)
                    n_none_roundtripped += 1
                    # An explicit 'none' on an intervention axis must never alone activate it
                    if (
                        associated_itype is not None
                        and projected["condition_status"] != "mixed"
                        and associated_itype != "overexpression"
                    ):
                        assert associated_itype not in active_types, (
                            pmid,
                            arm_id,
                            yaml_key,
                            active_types,
                        )
                    # If EVERY structured intervention field on the arm is missing or explicit
                    # 'none' (and condition prose doesn't name LPS/maturation), zero perturbed
                    # intervention types may appear.
                    cond_prose = str(arm.get("condition") or "").casefold()
                    prose_maturation = any(
                        tok in cond_prose for tok in ("lps", "maturation", "mature dc", "poly(i:c)")
                    )
                    if (
                        not prose_maturation
                        and not any(
                            isinstance(arm.get(k), str)
                            and arm[k].strip()
                            and arm[k].strip().casefold() != "none"
                            for k in (
                                "condition_knockout_genes",
                                "condition_knockdown_genes",
                                "condition_overexpression_genes",
                                "condition_transduction",
                                "condition_transfection",
                                "condition_cytokines",
                                "condition_drugs",
                                "condition_infection",
                                "condition_stimulation",
                                "condition_antigen_exposure",
                            )
                        )
                        and projected["condition_status"] != "mixed"
                    ):
                        assert active_types.isdisjoint(PERTURBED_INTERVENTION_TYPES), (
                            pmid,
                            arm_id,
                            active_types,
                        )
    assert n_none_roundtripped >= 106
