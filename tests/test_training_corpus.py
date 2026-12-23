"""Unit tests for the general multi-modality training corpus exporter (v2.111.0)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hitlist.cli import main as cli_main
from hitlist.line_expression import resolve_sample_expression_anchor
from hitlist.training_corpus import (
    FACT_TABLES,
    LOD_BASIS_VALUES,
    QUANTITATIVE_FACT_TABLES,
    UNIFIED_FACT_COLUMNS,
    UNIFIED_QUANTITATIVE_COLUMNS,
    UNIFIED_STAGE_COLUMNS,
    derive_lod_basis,
    derive_sample_processing_stages,
    export_training_corpus,
    verify_training_corpus,
)


def _write_synthetic_bundle(root: Path) -> tuple[Path, Path, Path]:
    bundle = root / "bundle_v7"
    bundle.mkdir(parents=True)

    samples = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "pmid": 40113210,
                "condition_id": "hap1_wildtype",
                "sample_label": "HAP1 wildtype",
                "sample_attribution": "elution_conditions",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "is_chimeric_mhc_host": False,
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "is_monoallelic": False,
                "proteome_id": "homo_sapiens",
                "cell_line_name": "HAP1",
                "line_key": "HAP1",
                "condition_knockout_genes": "none",
                "condition_mhc_context": "endogenous_mhc",
                "condition_drugs": "",
                "n_rows": 2,
            },
            {
                "sample_id": "s2",
                "pmid": 40113210,
                "condition_id": "hap1_tap1_ko",
                "sample_label": "HAP1 TAP1 KO",
                "sample_attribution": "elution_conditions",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "is_chimeric_mhc_host": False,
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "is_monoallelic": False,
                "proteome_id": "homo_sapiens",
                "cell_line_name": "HAP1",
                "line_key": "HAP1",
                "condition_knockout_genes": "TAP1",
                "condition_mhc_context": "endogenous_mhc",
                "condition_drugs": "",
                "n_rows": 1,
            },
            {
                "sample_id": "s3",
                "pmid": 32069316,
                "condition_id": "welsh_2020_h2o_ko",
                "sample_label": "Mouse splenic B cells H2-O KO",
                "sample_attribution": "single_sample_pmid",
                "mhc_class": "II",
                "mhc_species": "Mus musculus",
                "host_species": "Mus musculus",
                "is_chimeric_mhc_host": False,
                "mhc_allele_set": "H2-AA*b/AB*b",
                "is_monoallelic": True,
                "proteome_id": "mus_musculus",
                "cell_line_name": "",
                "line_key": "",
                "condition_knockout_genes": "H2-O",
                "condition_mhc_context": "endogenous_mhc",
                "condition_drugs": "",
                "n_rows": 1,
            },
        ]
    )
    samples.to_parquet(bundle / "samples.parquet", index=False)

    obs = pd.DataFrame(
        [
            {
                "provenance_id": "obs:1",
                "sample_id": "s1",
                "pmid": 40113210,
                "source": "iedb",
                "assay_iri": "http://example/a1",
                "assay_type_iri": "urn:source:ms",
                "assay_ontology_code": "urn:source:ms",
                "assay_method": "mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "related_object_epitope_relation": "variant",
                "related_object_name": "linked form",
                "epitope_reference_name": "assayed form",
                "reported_mhc_name_raw": "HLA-A*02:01",
                "reference_iri": "http://example/r1",
                "peptide": "SIINFEKLA",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "none",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 2,
                "mhc_typing_resolution": "multi_allele",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "single_chain_class_i",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": False,
                "is_predicted_restriction": False,
                "restriction_evidence": "experimental",
                "ms_confidence_tier": "high",
                "ms_id_evidence": "ms2",
                "is_potential_contaminant": False,
                "contaminant_basis": "none",
                "is_non_peptide_ligand": False,
            },
            {
                "provenance_id": "obs:2",
                "sample_id": "s1",
                "pmid": 40113210,
                "source": "iedb",
                "assay_iri": "http://example/a2",
                "assay_method": "mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "reference_iri": "http://example/r1",
                "peptide": "SIINFEKLB",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "none",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 2,
                "mhc_typing_resolution": "multi_allele",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "single_chain_class_i",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": False,
                "is_predicted_restriction": False,
                "restriction_evidence": "experimental",
                "ms_confidence_tier": "high",
                "ms_id_evidence": "ms2",
                "is_potential_contaminant": True,
                "contaminant_basis": "predictor_unassigned_supplementary",
                "is_non_peptide_ligand": False,
            },
            {
                "provenance_id": "obs:3",
                "sample_id": "s2",
                "pmid": 40113210,
                "source": "iedb",
                "assay_iri": "http://example/a3",
                "assay_method": "mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "reference_iri": "http://example/r1",
                "peptide": "LLGATCMFV",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "none",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*40:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 2,
                "mhc_typing_resolution": "multi_allele",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "single_chain_class_i",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": False,
                "is_predicted_restriction": False,
                "restriction_evidence": "experimental",
                "ms_confidence_tier": "high",
                "ms_id_evidence": "ms2",
                "is_potential_contaminant": False,
                "contaminant_basis": "none",
                "is_non_peptide_ligand": False,
            },
            {
                "provenance_id": "obs:4",
                "sample_id": "s3",
                "pmid": 32069316,
                "source": "iedb",
                "assay_iri": "http://example/a4",
                "assay_method": "mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "reference_iri": "http://example/r2",
                "peptide": "ASFEAQGALANIAVDKA",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "none",
                "mhc_restriction": "H2-AA*b/AB*b",
                "mhc_allele_set": "H2-AA*b/AB*b",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "mhc_typing_resolution": "single_allele",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "paired_alpha_beta",
                "mhc_class": "II",
                "mhc_species": "Mus musculus",
                "source_organism": "Mus musculus",
                "is_monoallelic": True,
                "is_predicted_restriction": False,
                "restriction_evidence": "experimental",
                "ms_confidence_tier": "high",
                "ms_id_evidence": "ms2",
                "is_potential_contaminant": False,
                "contaminant_basis": "none",
                "is_non_peptide_ligand": False,
            },
        ]
    )
    obs.to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)

    binding = pd.DataFrame(
        [
            {
                "provenance_id": "bind:1",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "has_ptm": False,
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "pmid": 12345678,
                "assay_iri": "http://example/b1",
                "assay_type_iri": "http://purl.obolibrary.org/obo/OBI_0001606",
                "assay_ontology_code": "OBI:0001606",
                "epitope_reference_name": "sample A",
                "related_object_epitope_relation": "variant",
                "related_object_name": "parent form",
                "reference_iri": "http://example/rb1",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 12.5,
                "qualitative_measurement": "Positive-High",
                "is_binding_assay": True,
                "is_non_peptide_ligand": False,
            },
            {
                "provenance_id": "bind:2",
                "peptide": "NLVPMVATV",
                "peptide_modifications": "",
                "has_ptm": False,
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "pmid": 23456789,
                "assay_iri": "http://example/b2",
                "assay_type_iri": "urn:source:stability",
                "assay_ontology_code": "urn:source:stability",
                "epitope_reference_name": "sample B",
                "related_object_epitope_relation": "variant",
                "related_object_name": None,
                "reference_iri": "http://example/rb2",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "measurement_units": "min",
                "measurement_inequality": "=",
                "quantitative_value": 180.0,
                "qualitative_measurement": "Positive",
                "is_binding_assay": True,
                "is_non_peptide_ligand": False,
            },
        ]
    )
    binding.to_parquet(bundle / "binding.parquet", index=False)

    mappings = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKLA",
                "proteome": "homo_sapiens",
                "protein_id": "P12345",
                "gene_id": "ENSG000001",
                "gene_name": "GENE1",
                "transcript_id": "ENST000001",
                "n_flank": "AAAAA",
                "c_flank": "CCCCC",
            }
        ]
    )
    mappings.to_parquet(bundle / "peptide_mappings.parquet", index=False)

    bulk = pd.DataFrame(
        [
            {
                "cell_line_name": "HAP1",
                "gene_symbol": "GENE1",
                "log2_intensity": 20.5,
            }
        ]
    )
    bulk.to_parquet(bundle / "bulk_proteomics.parquet", index=False)

    alleles = pd.DataFrame(
        [
            {
                "allele": "HLA-A*02:01",
                "mhc_species": "Homo sapiens",
                "species_taxon_id": 9606,
                "mhc_class": "I",
                "gene": "A",
                "allele_resolution": "four_digit",
                "is_accessioned": True,
                "n_ms_monoallelic_peptides": 0,
                "n_ms_multiallelic_peptides": 2,
                "n_binding_peptides": 2,
                "n_other_assay_peptides": 0,
                "n_studies": 3,
            }
        ]
    )
    alleles.to_parquet(bundle / "alleles.parquet", index=False)

    (bundle / "observations_meta.json").write_text(json.dumps({"artifact_version": 11}) + "\n")

    pa_path = root / "processing_assays.parquet"
    pd.DataFrame(
        [
            {
                "assay_record_id": "pa:1",
                "dataset_id": "peters_2003_tap_affinity",
                "pmid": 12902473,
                "organism_name": "Homo sapiens",
                "mhc_species": "",
                "mhc_class": "I",
                "processing_pathway": "purified_tap_transport",
                "included_processing_stages": "tap_transport",
                "excluded_processing_stages": "proteasome;mhc_binding",
                "active_machinery": "TAP1;TAP2",
                "absent_machinery": "",
                "peptide": "RRYQKSTEL",
                "endpoint": "tap_ic50",
                "quant_value": 50.0,
                "value_status": "observed",
            }
        ]
    ).to_parquet(pa_path, index=False)

    qms_path = root / "quantitative_ms.parquet"
    pd.DataFrame(
        [
            {
                "measurement_id": "qms:1",
                "dataset_id": "shapiro_2025_hap1",
                "pmid": 40113210,
                "condition_id": "hap1_tap1_ko",
                "cell_line_name": "A-375",
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "mhc_class": "I",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "proteasome;mhc_binding;ms_detection",
                "excluded_processing_stages": "tap_transport",
                "active_machinery": "",
                "absent_machinery": "TAP1",
                "peptide": "LLGATCMFV",
                "quantitative_value": float("nan"),
                "value_status": "missing",
                "lod_value": float("nan"),
                "lloq_value": float("nan"),
            }
        ]
    ).to_parquet(qms_path, index=False)

    return bundle, pa_path, qms_path


def test_derive_sample_processing_stages_handles_class_i_ii_ko_and_refolded() -> None:
    pway, inc, exc, _, absent = derive_sample_processing_stages(
        "I", condition_knockout_genes="TAP1"
    )
    assert pway == "endogenous_whole_cell"
    assert "tap_transport" not in inc.split(";")
    assert "tap_transport" in exc.split(";")
    assert absent == "TAP1"

    pway2, inc2, exc2, _, absent2 = derive_sample_processing_stages(
        "II", condition_knockout_genes="HLA-DM"
    )
    assert pway2 == "endogenous_whole_cell"
    assert "endolysosomal_proteolysis" in inc2.split(";")
    assert "hla_dm_do_editing" in exc2.split(";")
    assert absent2 == "HLA-DM"

    pway3, inc3, exc3, _, _ = derive_sample_processing_stages(
        "I", condition_mhc_context="refolded_mhc"
    )
    assert pway3 == "purified_mhc_binding"
    assert inc3 == "mhc_binding;ms_detection"
    assert "proteasome" in exc3.split(";")


def test_expression_anchor_fixes_a375_and_helam() -> None:
    a375 = resolve_sample_expression_anchor(
        "A-375",
        available_profiles=frozenset({("A375", "depmap_rna")}),
    )
    assert a375.matched_alias == "a-375"
    assert a375.expression_key == "A375"

    helam = resolve_sample_expression_anchor(
        "HeLaM.ABC-KO",
        available_profiles=frozenset({("HeLa", "depmap_rna")}),
    )
    assert helam.matched_alias == "helam.abc-ko"
    assert helam.expression_key == "HeLa"

    # Without an indexed profile, neither emits a dangling raw-tissue key (#1586).
    a375_unindexed = resolve_sample_expression_anchor("A-375", available_profiles=frozenset())
    assert a375_unindexed.matched_alias == "a-375"
    assert a375_unindexed.expression_key == ""
    assert a375_unindexed.expression_backend == "none"
    assert a375_unindexed.expression_match_tier == 6


def test_derive_lod_basis_explicit_categories() -> None:
    df = pd.DataFrame(
        {
            "value_status": ["observed", "missing", "zero_reported", "observed", "missing"],
            "lod_value": [float("nan"), float("nan"), float("nan"), 1.0, 0.5],
            "lloq_value": [float("nan"), float("nan"), float("nan"), float("nan"), 2.0],
        }
    )
    basis = derive_lod_basis(df).tolist()
    assert basis == [
        "not_applicable",
        "unreported_not_detected",
        "unreported_not_detected",
        "reported_lod",
        "reported_lloq",
    ]
    assert set(basis) <= LOD_BASIS_VALUES


def test_short_class_ii_evidence_requires_individual_review(tmp_path: Path) -> None:
    from hitlist import (
        load_binding_dataset,
        prepare_affinity_training_data,
        prepare_stability_training_data,
    )

    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    path = bundle / "binding.parquet"
    original = pd.read_parquet(path)
    short = original.assign(
        mhc_class="II",
        mhc_restriction="HLA-DRB1*07:01",
        assay_iri=["urn:affinity", "urn:stability"],
        provenance_id=["short:1", "short:2"],
    )
    # Exercise a legacy index with no stored flag.
    pd.concat([original, short], ignore_index=True).to_parquet(path, index=False)
    assert load_binding_dataset(bundle=bundle, mhc_class="II").empty
    assert len(load_binding_dataset(bundle=bundle, mhc_class="II", clean=False)) == 2

    out = tmp_path / "exported"
    export_training_corpus(
        out, bundle_dir=bundle, processing_assays_file=pa_path, quantitative_ms_file=qms_path
    )
    summaries = json.loads((out / "exclusion_summary.json").read_text())
    for name in ("binding_affinity", "pmhc_stability"):
        assert summaries[name]["by_exclusion_reason"]["short_class_ii_binding_review"] == 1
        assert pd.read_parquet(out / f"{name}.parquet").mhc_class.tolist() == ["I"]

    # Neither allowing the length nor reviewing another assay clears the hold.
    held = prepare_affinity_training_data(
        short, min_peptide_length=1, reviewed_short_class_ii_assay_iris=["urn:stability"]
    )
    assert held.accepted.empty
    assert held.excluded.is_short_class_ii_binding.all()
    assert held.excluded.exclusion_reason.tolist() == [
        "short_class_ii_binding_review",
        "endpoint_not_selected:half_life",
    ]
    missing = short.iloc[:1].assign(assay_iri="urn:no-unit", measurement_units="")
    blank = short.iloc[:1].assign(assay_iri="", measurement_inequality="")
    cases = pd.concat([short, missing, blank], ignore_index=True)
    reviewed = prepare_affinity_training_data(
        cases, reviewed_short_class_ii_assay_iris=cases.assay_iri
    )
    assert reviewed.accepted.assay_iri.tolist() == ["urn:affinity"]
    assert reviewed.accepted.is_short_class_ii_binding.all()
    assert reviewed.excluded.exclusion_reason.tolist() == [
        "endpoint_not_selected:half_life",
        "missing_unit",
        "short_class_ii_binding_review",
    ]
    stability = prepare_stability_training_data(
        short, reviewed_short_class_ii_assay_iris="urn:stability"
    )
    assert stability.accepted.assay_iri.tolist() == ["urn:stability"]


def test_source_ligand_type_controls_single_chain_training(tmp_path: Path) -> None:
    """Even canonical names and a stale false flag must respect explicit types."""
    from hitlist.bundle_tables import build_alleles_table
    from hitlist.model_training import prepare_ms_training_data

    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    other = pd.DataFrame(
        {
            "mhc_restriction": ["human-MR1", "human-MR1"],
            "peptide": ["SLYNTVATL", "SLYNTVATL"],
            "epitope_object_type_raw": ["Non-peptidic", "Non-peptidic"],
        }
    )
    build_alleles_table(other=other).to_parquet(bundle / "alleles.parquet", index=False)
    for filename in ("binding.parquet", "mhc_ligand_ms_observations.parquet"):
        path = bundle / filename
        original = pd.read_parquet(path).assign(
            epitope_object_type_raw="Linear peptide",
            ligand_type="linear_peptide",
            is_non_peptide_restriction=False,
        )
        parts = [original]
        for raw, kind in (
            ("Non-peptidic", "non_peptidic"),
            ("Discontinuous peptide on multi chain", "discontinuous_peptide"),
        ):
            copy = original.iloc[:2].copy()
            copy["provenance_id"] += ":" + kind
            copy["assay_iri"] += "/" + kind
            copy["epitope_object_type_raw"] = raw
            copy["ligand_type"] = kind
            parts.append(copy)
        frame = pd.concat(parts, ignore_index=True)
        frame.to_parquet(path, index=False)
        if filename.startswith("mhc_ligand"):
            selection = prepare_ms_training_data(frame, allow_modified_peptides=True)
            assert selection.excluded.exclusion_reason.value_counts()["non_peptide_ligand"] == 2
            assert selection.excluded.exclusion_reason.value_counts()["discontinuous_peptide"] == 2

    out = tmp_path / "exported"
    export_training_corpus(
        out, bundle_dir=bundle, processing_assays_file=pa_path, quantitative_ms_file=qms_path
    )
    summaries = json.loads((out / "exclusion_summary.json").read_text())
    alleles = pd.read_parquet(out / "alleles.parquet").set_index("allele")
    assert alleles.loc["human-MR1", "n_other_assay_peptides"] == 0
    assert alleles.loc["human-MR1", "n_other_assay_materials"] == 1
    assert alleles.loc["human-MR1", "n_other_assay_non_peptidic_materials"] == 1
    assert alleles.loc["HLA-A*02:01", "n_binding_linear_peptides"] == 2
    assert alleles.loc["HLA-A*02:01", "n_binding_non_peptidic_materials"] == 0
    for key, expected in (("binding_affinity", 1), ("pmhc_stability", 1), ("ms_presentation", 3)):
        summary = summaries[key]
        reasons = summary[
            "exclusion_reasons" if key == "ms_presentation" else "by_exclusion_reason"
        ]
        assert reasons["non_peptide_ligand"] == reasons["discontinuous_peptide"] == 2
        accepted = pd.read_parquet(out / f"{key}.parquet")
        assert accepted.ligand_type.tolist() == ["linear_peptide"] * expected
        assert accepted.epitope_object_type_raw.eq("Linear peptide").all()
        assert not accepted.is_non_peptide_restriction.any()


def test_export_and_verify_training_corpus_roundtrip(tmp_path: Path) -> None:
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "exported_corpus"

    manifest = export_training_corpus(
        out_dir,
        split_fractions=(0.5, 0.25, 0.25),
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    assert manifest["schema_version"] == 2
    assert manifest["sequence_authority"] == "mhcseqs"

    receipt = verify_training_corpus(out_dir)
    assert receipt["verified"] is True
    assert receipt["n_ms_rows"] == 3  # 1 contaminant excluded
    assert receipt["n_binding_affinity_rows"] == 1
    assert receipt["n_pmhc_stability_rows"] == 1
    assert receipt["n_processing_assay_rows"] == 1
    assert receipt["n_quantitative_ms_rows"] == 1
    assert receipt["n_cross_partition_reuse"] == 0

    # Cross-table v2 schema harmonization checks across all 5 fact tables
    for fact_name in FACT_TABLES:
        fdf = pd.read_parquet(out_dir / fact_name)
        assert set(UNIFIED_FACT_COLUMNS).issubset(fdf.columns), fact_name
        assert (fdf["study_id"].astype(str).str.strip() != "").all(), fact_name
        if fact_name in QUANTITATIVE_FACT_TABLES:
            assert set(UNIFIED_QUANTITATIVE_COLUMNS).issubset(fdf.columns), fact_name

    pa_out = pd.read_parquet(out_dir / "processing_assays.parquet")
    assert pa_out.iloc[0]["measurement_value"] == 50.0
    assert pa_out.iloc[0]["measurement_kind"] == "tap_ic50"
    assert pa_out.iloc[0]["study_id"] == "pmid:12902473"

    pm_out = pd.read_parquet(out_dir / "peptide_mappings.parquet")
    assert "proteome_id" in pm_out.columns
    assert "proteome" not in pm_out.columns
    bp_out = pd.read_parquet(out_dir / "bulk_proteomics.parquet")
    assert "gene_name" in bp_out.columns
    assert "gene_symbol" not in bp_out.columns

    ms = pd.read_parquet(out_dir / "ms_presentation.parquet")
    assert set(UNIFIED_STAGE_COLUMNS).issubset(ms.columns)
    assert set(ms["mhc_species"]) == {"Homo sapiens", "Mus musculus"}
    siin = ms[ms["peptide"] == "SIINFEKLA"].iloc[0]
    assert siin["epitope_reference_name"] == "assayed form"
    assert siin["related_object_name"] == "linked form"
    assert siin["reported_mhc_name_raw"] == "HLA-A*02:01"
    assert siin["response_measured"] == "ligand presentation"
    assert siin["assay_method"] == "mass spectrometry"
    assert siin["assay_type_iri"] == siin["assay_ontology_code"] == "urn:source:ms"
    assert ms["assay_type_iri"].isna().sum() == len(ms) - 1
    affinity = pd.read_parquet(out_dir / "binding_affinity.parquet").iloc[0]
    stability = pd.read_parquet(out_dir / "pmhc_stability.parquet").iloc[0]
    assert affinity["epitope_reference_name"] == "sample A"
    assert affinity["assay_ontology_code"] == "OBI:0001606"
    assert affinity["assay_type_iri"].endswith("OBI_0001606")
    assert stability["assay_type_iri"] == stability["assay_ontology_code"] == "urn:source:stability"
    assert affinity["related_object_name"] == "parent form"
    assert stability["epitope_reference_name"] == "sample B"
    assert stability["related_object_epitope_relation"] == "variant"
    assert pd.isna(stability["related_object_name"])
    assert siin["n_flank"] == "AAAAA"
    assert siin["c_flank"] == "CCCCC"
    assert siin["flank_status"] == "unique_flank_pair"

    # Cross-modality split consistency + all 3 partitions populated on 5 distinct PMIDs
    split_audit_data = json.loads((out_dir / "split_audit.json").read_text())
    assert split_audit_data["cross_partition_reuse"] == []
    assert all(split_audit_data["n_units_by_partition"][p] >= 1 for p in ("train", "val", "test"))

    qms = pd.read_parquet(out_dir / "quantitative_ms.parquet")
    ms_40113210_parts = set(ms.loc[ms["pmid"] == 40113210, "split_partition"])
    qms_40113210_parts = set(qms.loc[qms["pmid"] == 40113210, "split_partition"])
    assert len(ms_40113210_parts) == 1
    assert ms_40113210_parts == qms_40113210_parts
    assert qms.iloc[0]["line_key"] in {"A375", ""}
    if qms.iloc[0]["line_key"] == "":
        assert qms.iloc[0]["expression_backend"] == "none"
        assert int(qms.iloc[0]["expression_match_tier"]) == 6
    assert qms.iloc[0]["lod_basis"] == "unreported_not_detected"
    # #1154 shotgun MS intensity & ms_sample_id linkage checks
    for col in (
        "ms_sample_id",
        "quantification_level",
        "is_imputed",
        "is_match_between_runs",
        "n_supporting_psms",
        "identification_qvalue",
        "retention_time_min",
        "ion_mobility_inv_k0",
    ):
        assert col in qms.columns
    assert qms.iloc[0]["quantification_level"] == "peptide"
    assert bool(qms.iloc[0]["is_imputed"]) is False
    # Verify verify_training_corpus catches an orphan ms_sample_id
    bad_qms = qms.copy()
    bad_qms.loc[0, "ms_sample_id"] = "pmid99999999:nonexistent"
    bad_qms.to_parquet(out_dir / "quantitative_ms.parquet", index=False)
    # Refresh manifest digest for quantitative_ms.parquet so FK check runs
    mf_path = out_dir / "manifest.json"
    mf_data = json.loads(mf_path.read_text())
    import hashlib

    raw_bytes = (out_dir / "quantitative_ms.parquet").read_bytes()
    mf_data["files"]["quantitative_ms.parquet"]["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    mf_data["files"]["quantitative_ms.parquet"]["size_bytes"] = len(raw_bytes)
    mf_path.write_text(json.dumps(mf_data, indent=2) + "\n")
    with pytest.raises(ValueError, match="orphan ms_sample_id"):
        verify_training_corpus(out_dir)
    # Restore valid quantitative_ms.parquet before tampering check
    qms.to_parquet(out_dir / "quantitative_ms.parquet", index=False)
    orig_bytes = (out_dir / "quantitative_ms.parquet").read_bytes()
    mf_data["files"]["quantitative_ms.parquet"]["sha256"] = hashlib.sha256(orig_bytes).hexdigest()
    mf_data["files"]["quantitative_ms.parquet"]["size_bytes"] = len(orig_bytes)
    mf_path.write_text(json.dumps(mf_data, indent=2) + "\n")

    # Tampering must be detected by verify_training_corpus
    (out_dir / "README.md").write_text("tampered\n")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify_training_corpus(out_dir)


def test_cli_export_training_corpus_help_and_invocation(tmp_path: Path, monkeypatch) -> None:
    import sys

    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "cli_out"

    from hitlist import dataset, processing_assays, quantitative_ms

    monkeypatch.setattr(dataset, "dataset_path", lambda name, **kw: bundle / name)
    monkeypatch.setattr(processing_assays, "processing_assays_path", lambda: pa_path)
    monkeypatch.setattr(quantitative_ms, "quantitative_ms_path", lambda: qms_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hitlist",
            "export",
            "training-corpus",
            "--output-dir",
            str(out_dir),
            "--split-fractions",
            "0.5,0.25,0.25",
            "--verify",
        ],
    )

    cli_main()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "ms_presentation.parquet").exists()


def test_pkg_version_hitlist_uses_module_version():
    import hitlist
    from hitlist.training_corpus import _pkg_version

    assert _pkg_version("hitlist") == hitlist.__version__


def test_training_corpus_5mod_alleles_and_canonicalization(tmp_path: Path) -> None:
    """alleles.parquet covers all 5 fact tables with canonical mhcgnomes tokens and catches orphans."""
    import hashlib

    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)

    # Add alleles that ONLY exist in processing_assays (chicken BF2 + peptide-less allele property like Bashirova 2020)
    # and quantitative_ms (non-canonical DP pair + H2-IAb)
    pa_df = pd.read_parquet(pa_path)
    pa_df["mhc_allele_set"] = ["Gaga-BF2*21:01"]
    bashirova_row = pa_df.iloc[[0]].copy()
    bashirova_row["assay_record_id"] = "pa:2"
    bashirova_row["dataset_id"] = "bashirova_2020_tapasin_dependence"
    bashirova_row["pmid"] = 33097667
    bashirova_row["peptide"] = ""
    bashirova_row["mhc_allele_set"] = "HLA-C*18:02"
    pa_df = pd.concat([pa_df, bashirova_row], ignore_index=True)
    pa_df.to_parquet(pa_path, index=False)

    qms_df = pd.read_parquet(qms_path)
    qms_df["mhc_allele_set"] = ["HLA-DPA1*01:03/HLA-DPB1*04:01;H2-IAb;nan"]
    qms_df.to_parquet(qms_path, index=False)

    out_dir = tmp_path / "exported_5mod"
    export_training_corpus(
        out_dir,
        split_fractions=(0.5, 0.25, 0.25),
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    receipt = verify_training_corpus(out_dir)
    assert receipt["verified"] is True

    # Confirm canonicalization in exported processing_assays & quantitative_ms
    pa_out = pd.read_parquet(out_dir / "processing_assays.parquet")
    assert pa_out.iloc[0]["mhc_allele_set"] == "Gaga-BF2*021:01"
    qms_out = pd.read_parquet(out_dir / "quantitative_ms.parquet")
    assert qms_out.iloc[0]["mhc_allele_set"] == "HLA-DPA1*01:03/DPB1*04:01;H2-AA*b/AB*b"

    # Confirm alleles.parquet covers every allele across all 5 fact tables + new count columns
    alleles_out = pd.read_parquet(out_dir / "alleles.parquet").set_index("allele")
    assert "n_processing_assay_peptides" in alleles_out.columns
    assert "n_quantitative_ms_peptides" in alleles_out.columns
    for expected in (
        "HLA-A*02:01",
        "HLA-B*40:01",
        "H2-AA*b/AB*b",
        "Gaga-BF2*021:01",
        "HLA-C*18:02",
        "HLA-DPA1*01:03/DPB1*04:01",
    ):
        assert expected in alleles_out.index
    assert int(alleles_out.loc["Gaga-BF2*021:01", "n_processing_assay_peptides"]) == 1
    assert int(alleles_out.loc["HLA-C*18:02", "n_processing_assay_peptides"]) == 0
    assert int(alleles_out.loc["HLA-C*18:02", "n_studies"]) == 1
    assert int(alleles_out.loc["HLA-DPA1*01:03/DPB1*04:01", "n_quantitative_ms_peptides"]) == 1
    assert receipt["n_alleles"] == len(alleles_out)

    # Confirm verify_training_corpus catches an orphan allele missing from alleles.parquet
    trimmed = alleles_out.drop(index=["Gaga-BF2*021:01"]).reset_index()
    trimmed.to_parquet(out_dir / "alleles.parquet", index=False)
    mf_path = out_dir / "manifest.json"
    mf_data = json.loads(mf_path.read_text())
    raw = (out_dir / "alleles.parquet").read_bytes()
    mf_data["files"]["alleles.parquet"]["sha256"] = hashlib.sha256(raw).hexdigest()
    mf_data["files"]["alleles.parquet"]["size_bytes"] = len(raw)
    mf_data["files"]["alleles.parquet"]["n_rows"] = len(trimmed)
    mf_path.write_text(json.dumps(mf_data, indent=2) + "\n")
    with pytest.raises(ValueError, match="orphan allele"):
        verify_training_corpus(out_dir)
