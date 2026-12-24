# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for #1617: source-protein subcellular localization and sample-matched TPM linkage."""

from __future__ import annotations

import gzip
import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from hitlist import downloads
from hitlist.line_expression import (
    SAMPLE_EXPRESSION_LINK_COLUMNS,
    SAMPLE_GENE_TPM_COLUMNS,
    backfill_line_expression_gene_ids,
    build_sample_expression_links,
    build_sample_gene_tpm_table,
    query_sample_gene_tpm,
)
from hitlist.subcellular_localization import (
    SUBCELLULAR_LOCALIZATION_COLUMNS,
    SUBCELLULAR_LOCALIZATION_SET,
    annotate_host_protein_subcellular_localization,
    extract_uniprot_accession,
    parse_uniprot_subcellular_cc,
)
from hitlist.training_corpus import export_training_corpus, verify_training_corpus


def _write_hpa_zip(path: Path, rows: list[dict[str, str]]) -> Path:
    df = pd.DataFrame(rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("subcellular_location.tsv", df.to_csv(sep="\t", index=False))
    return path


def _write_uniprot_tsv_gz(path: Path, rows: list[dict[str, str]]) -> Path:
    df = pd.DataFrame(rows)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        df.to_csv(fh, sep="\t", index=False)
    return path


def _make_mini_bundle(
    bundle_dir: Path,
    *,
    host_proteins_df: pd.DataFrame,
    peptide_mappings_df: pd.DataFrame,
    line_expression_df: pd.DataFrame,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    obs = pd.DataFrame(
        [
            {
                "provenance_id": "prov-1",
                "sample_id": "samp-jy",
                "pmid": 28099872,
                "source": "iedb",
                "assay_iri": "assay/1",
                "reference_iri": "ref/1",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "assay_type": "mass_spectrometry",
                "assay_modality": "ms_elution",
                "assay_modality_source": "iedb",
                "ms_outcome_status": "positive",
                "is_ms_observation": True,
                "qualitative_measurement": "Positive",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "curated",
                "host_mhc_types": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": True,
                "is_predicted_restriction": False,
                "restriction_evidence": "monoallelic",
                "is_potential_contaminant": False,
                "contaminant_basis": "",
                "is_non_peptide_ligand": False,
            },
            {
                "provenance_id": "prov-2",
                "sample_id": "samp-hela",
                "pmid": 28099873,
                "source": "iedb",
                "assay_iri": "assay/2",
                "reference_iri": "ref/2",
                "assay_method": "cellular MHC/mass spectrometry",
                "response_measured": "ligand presentation",
                "assay_type": "mass_spectrometry",
                "assay_modality": "ms_elution",
                "assay_modality_source": "iedb",
                "ms_outcome_status": "positive",
                "is_ms_observation": True,
                "qualitative_measurement": "Positive",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "curated",
                "host_mhc_types": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "is_monoallelic": True,
                "is_predicted_restriction": False,
                "restriction_evidence": "monoallelic",
                "is_potential_contaminant": False,
                "contaminant_basis": "",
                "is_non_peptide_ligand": False,
            },
        ]
    )
    samples = pd.DataFrame(
        [
            {
                "sample_id": "samp-jy",
                "pmid": 28099872,
                "condition_id": "jy-wt",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "proteome_id": "Homo sapiens",
                "n_rows": 1,
                "line_key": "JY",
                "expression_backend": "packaged_rnaseq",
                "expression_match_tier": 1,
                "expression_parent_key": "",
                "has_line_expression": True,
                "is_chimeric_mhc_host": False,
            },
            {
                "sample_id": "samp-hela",
                "pmid": 28099873,
                "condition_id": "hela-wt",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "proteome_id": "Homo sapiens",
                "n_rows": 1,
                "line_key": "HELA",
                "expression_backend": "depmap_rna",
                "expression_match_tier": 1,
                "expression_parent_key": "",
                "has_line_expression": True,
                "is_chimeric_mhc_host": False,
            },
        ]
    )
    binding = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "source": "iedb",
                "pmid": 28099872,
                "assay_iri": "assay/b1",
                "reference_iri": "ref/1",
                "peptide": "SIINFEKL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "quantitative_value": 25.0,
                "measurement_inequality": "=",
                "measurement_unit": "nM",
                "qualitative_measurement": "Positive-High",
                "has_ptm": False,
            }
        ]
    )

    obs.to_parquet(bundle_dir / "observations.parquet", index=False)
    samples.to_parquet(bundle_dir / "samples.parquet", index=False)
    binding.to_parquet(bundle_dir / "binding.parquet", index=False)
    peptide_mappings_df.to_parquet(bundle_dir / "peptide_mappings.parquet", index=False)
    host_proteins_df.to_parquet(bundle_dir / "host_protein_sequences.parquet", index=False)
    line_expression_df.to_parquet(bundle_dir / "line_expression.parquet", index=False)
    return bundle_dir


def test_parse_uniprot_subcellular_cc_distinguishes_er_lumen_vs_membrane_and_drops_notes():
    er_lumen = parse_uniprot_subcellular_cc(
        "SUBCELLULAR LOCATION: Endoplasmic reticulum lumen {ECO:0000269|PubMed:12345}. "
        "Note=Does not localize to the nucleus or plasma membrane."
    )
    assert er_lumen is not None
    assert er_lumen.compartments == ("er_lumen",)
    assert er_lumen.primary == "er_lumen"
    assert er_lumen.reliability == "curated_swissprot"

    er_mem = parse_uniprot_subcellular_cc(
        "SUBCELLULAR LOCATION: Endoplasmic reticulum {ECO:0000269}; "
        "Single-pass type I membrane protein {ECO:0000255}. "
        "Golgi apparatus membrane {ECO:0000269}."
    )
    assert er_mem is not None
    assert er_mem.compartments == ("er_membrane", "golgi")
    assert er_mem.primary == "er_membrane"

    # Bare "Membrane" without a compartment name must not fabricate plasma_membrane.
    bare_mem = parse_uniprot_subcellular_cc(
        "SUBCELLULAR LOCATION: Membrane {ECO:0000305}; Multi-pass membrane protein {ECO:0000255}."
    )
    assert bare_mem is None


def test_extract_uniprot_accession_handles_pipe_and_bare_accessions():
    assert extract_uniprot_accession("sp|P27797|CALR_HUMAN") == "P27797"
    assert extract_uniprot_accession("tr|A0A3Q1LSX9-2|FMNL2_BOVIN") == "A0A3Q1LSX9"
    assert extract_uniprot_accession("Q03518") == "Q03518"
    assert extract_uniprot_accession("ENSP00000316448") == ""
    assert extract_uniprot_accession("") == ""


def test_annotate_host_proteins_combines_uniprot_hpa_and_enforces_species_isolation(tmp_path):
    hpa_zip = _write_hpa_zip(
        tmp_path / "subcellular_location.tsv.zip",
        [
            {
                "Gene": "ENSG00000179218",
                "Gene name": "CALR",
                "Reliability": "Enhanced",
                "Main location": "Endoplasmic reticulum",
                "Additional location": "",
                "Extracellular location": "",
            },
            {
                "Gene": "ENSG00000168394",
                "Gene name": "TAP1",
                "Reliability": "Supported",
                "Main location": "Endoplasmic reticulum;Golgi apparatus",
                "Additional location": "",
                "Extracellular location": "",
            },
            {
                "Gene": "ENSG00000141510",
                "Gene name": "TP53",
                "Reliability": "Approved",
                "Main location": "Nucleoplasm",
                "Additional location": "Cytosol",
                "Extracellular location": "",
            },
            {
                "Gene": "ENSG00000110092",
                "Gene name": "CCND1",
                "Reliability": "Supported",
                "Main location": "Endoplasmic reticulum",
                "Additional location": "",
                "Extracellular location": "",
            },
        ],
    )
    up_gz = _write_uniprot_tsv_gz(
        tmp_path / "uniprot_subcell.tsv.gz",
        [
            {
                "Entry": "P27797",
                "Gene Names (primary)": "CALR",
                "Ensembl": "ENST00000316448.10 [P27797-1];",
                "Subcellular location [CC]": (
                    "SUBCELLULAR LOCATION: Endoplasmic reticulum lumen {ECO:0000269}. "
                    "Secreted, extracellular space {ECO:0000269}."
                ),
            },
            {
                "Entry": "Q03518",
                "Gene Names (primary)": "TAP1",
                "Ensembl": "ENST00000354258.5;",
                "Subcellular location [CC]": (
                    "SUBCELLULAR LOCATION: Endoplasmic reticulum membrane {ECO:0000269}; "
                    "Multi-pass membrane protein {ECO:0000255}."
                ),
            },
            {
                "Entry": "A0A3Q1LSX9",
                "Gene Names (primary)": "FMNL2",
                "Ensembl": "",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Cell membrane {ECO:0000250}.",
            },
        ],
    )

    host_df = pd.DataFrame(
        [
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000320866",
                "sequence": "MLLSVPLLLG",
                "sequence_sha256": hashlib.sha256(b"MLLSVPLLLG").hexdigest(),
            },
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000346221",
                "sequence": "MASSRCPAPR",
                "sequence_sha256": hashlib.sha256(b"MASSRCPAPR").hexdigest(),
            },
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000269305",
                "sequence": "MEEPQSDPSV",
                "sequence_sha256": hashlib.sha256(b"MEEPQSDPSV").hexdigest(),
            },
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000227507",
                "sequence": "MEHQLLCCEV",
                "sequence_sha256": hashlib.sha256(b"MEHQLLCCEV").hexdigest(),
            },
            {
                # Mouse protein sharing symbol TP53/CALR must NEVER borrow human HPA/UniProt by symbol!
                "proteome_id": "Mus musculus",
                "protein_id": "ENSMUSP00000001000",
                "sequence": "MLLSVPLLLG",
                "sequence_sha256": hashlib.sha256(b"MLLSVPLLLG").hexdigest(),
            },
            {
                # Bovine protein with direct sp|ACC| matches UniProt by accession!
                "proteome_id": "Bos taurus",
                "protein_id": "sp|A0A3Q1LSX9|FMNL2_BOVIN",
                "sequence": "MGNAGSMDSQ",
                "sequence_sha256": hashlib.sha256(b"MGNAGSMDSQ").hexdigest(),
            },
        ]
    )
    pm_df = pd.DataFrame(
        [
            {
                "proteome": "Homo sapiens",
                "protein_id": "ENSP00000320866",
                "gene_id": "ENSG00000179218.14",
                "gene_name": "CALR",
                "transcript_id": "ENST00000316448.10",
            },
            {
                "proteome": "Homo sapiens",
                "protein_id": "ENSP00000346221",
                "gene_id": "ENSG00000168394",
                "gene_name": "TAP1",
                "transcript_id": "ENST00000354258",
            },
            {
                "proteome": "Homo sapiens",
                "protein_id": "ENSP00000269305",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "ENST00000269305",
            },
            {
                "proteome": "Homo sapiens",
                "protein_id": "ENSP00000227507",
                "gene_id": "ENSG00000110092",
                "gene_name": "CCND1",
                "transcript_id": "ENST00000227507",
            },
            {
                "proteome": "Mus musculus",
                "protein_id": "ENSMUSP00000001000",
                "gene_id": "ENSMUSG00000003814",
                "gene_name": "CALR",
                "transcript_id": "ENSMUST00000003912",
            },
        ]
    )

    out = annotate_host_protein_subcellular_localization(
        host_df,
        peptide_mappings=pm_df,
        hpa_path=hpa_zip,
        uniprot_path=up_gz,
    ).set_index("protein_id")

    # CALR: UniProt er_lumen + secreted supersedes generic HPA "er"
    assert out.loc["ENSP00000320866", "subcellular_localization"] == "er_lumen;secreted"
    assert out.loc["ENSP00000320866", "primary_subcellular_localization"] == "er_lumen"
    assert out.loc["ENSP00000320866", "subcellular_localization_source"] == "uniprot+hpa"
    assert out.loc["ENSP00000320866", "subcellular_localization_reliability"] == "curated_swissprot"
    assert out.loc["ENSP00000320866", "gene_id"] == "ENSG00000179218"

    # TAP1: UniProt er_membrane + HPA golgi, dropping redundant generic "er"
    assert out.loc["ENSP00000346221", "subcellular_localization"] == "er_membrane;golgi"
    assert out.loc["ENSP00000346221", "primary_subcellular_localization"] == "er_membrane"
    assert out.loc["ENSP00000346221", "subcellular_localization_source"] == "uniprot+hpa"

    # TP53: HPA-only (Nucleoplasm main, Cytosol additional)
    assert out.loc["ENSP00000269305", "subcellular_localization"] == "cytosol;nucleus"
    assert out.loc["ENSP00000269305", "primary_subcellular_localization"] == "nucleus"
    assert out.loc["ENSP00000269305", "subcellular_localization_source"] == "hpa"
    assert out.loc["ENSP00000269305", "subcellular_localization_reliability"] == "hpa_approved"

    # CCND1: HPA-only ER keeps honest unqualified "er" instead of guessing lumen vs membrane
    assert out.loc["ENSP00000227507", "subcellular_localization"] == "er"
    assert out.loc["ENSP00000227507", "primary_subcellular_localization"] == "er"
    assert out.loc["ENSP00000227507", "subcellular_localization_source"] == "hpa"

    # Mouse CALR must remain unknown (no cross-species symbol leakage)
    assert out.loc["ENSMUSP00000001000", "subcellular_localization"] == "unknown"
    assert out.loc["ENSMUSP00000001000", "subcellular_localization_source"] == "unreported"

    # Bovine direct sp|ACC| matches UniProt directly
    assert out.loc["sp|A0A3Q1LSX9|FMNL2_BOVIN", "subcellular_localization"] == "plasma_membrane"
    assert out.loc["sp|A0A3Q1LSX9|FMNL2_BOVIN", "subcellular_localization_source"] == "uniprot"


def test_backfill_line_expression_gene_ids_is_strict_one_to_one():
    df = pd.DataFrame(
        [
            {
                "backend": "gtex_rnaseq",
                "line_key": "GTEx:Whole Blood",
                "granularity": "gene",
                "gene_id": "ENSG00000141510.12",
                "gene_name": "TP53",
                "species": "Homo sapiens",
                "tpm": 25.0,
            },
            # Ambiguous symbol AMBIG maps to two distinct ENSG IDs -> must NOT backfill
            {
                "backend": "gtex_rnaseq",
                "line_key": "GTEx:Whole Blood",
                "granularity": "gene",
                "gene_id": "ENSG00000000001",
                "gene_name": "AMBIG",
                "species": "Homo sapiens",
                "tpm": 5.0,
            },
            {
                "backend": "gtex_rnaseq",
                "line_key": "GTEx:Whole Blood",
                "granularity": "gene",
                "gene_id": "ENSG00000000002",
                "gene_name": "AMBIG",
                "species": "Homo sapiens",
                "tpm": 6.0,
            },
            # DepMap rows with blank / stringified "nan" gene_id
            {
                "backend": "depmap_rna",
                "line_key": "HELA",
                "granularity": "gene",
                "gene_id": "nan",
                "gene_name": "TP53",
                "species": "Homo sapiens",
                "tpm": 42.0,
            },
            {
                "backend": "depmap_rna",
                "line_key": "HELA",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "AMBIG",
                "species": "Homo sapiens",
                "tpm": 3.0,
            },
            # Non-human row must not receive a human ENSG ID
            {
                "backend": "packaged_rnaseq",
                "line_key": "EL4",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "TP53",
                "species": "Mus musculus",
                "tpm": 10.0,
            },
        ]
    )

    out = backfill_line_expression_gene_ids(df)
    assert out.loc[3, "gene_id"] == "ENSG00000141510"
    assert out.loc[4, "gene_id"] == ""
    assert out.loc[5, "gene_id"] == ""


def test_export_and_verify_training_corpus_includes_localization_and_sample_tpm_linkage(tmp_path):
    hpa_zip = _write_hpa_zip(
        tmp_path / "subcellular_location.tsv.zip",
        [
            {
                "Gene": "ENSG00000141510",
                "Gene name": "TP53",
                "Reliability": "Enhanced",
                "Main location": "Nucleoplasm",
                "Additional location": "Cytosol",
                "Extracellular location": "",
            }
        ],
    )
    up_gz = _write_uniprot_tsv_gz(
        tmp_path / "uniprot_subcell.tsv.gz",
        [
            {
                "Entry": "P04637",
                "Gene Names (primary)": "TP53",
                "Ensembl": "ENST00000269305.8;",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Nucleus {ECO:0000269}.",
            }
        ],
    )

    host_proteins_df = pd.DataFrame(
        [
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000269305",
                "sequence": "MEEPQSDPSV",
                "sequence_sha256": hashlib.sha256(b"MEEPQSDPSV").hexdigest(),
            },
            {
                "proteome_id": "Homo sapiens",
                "protein_id": "ENSP00000999999",
                "sequence": "MUNKNOWNXX",
                "sequence_sha256": hashlib.sha256(b"MUNKNOWNXX").hexdigest(),
            },
        ]
    )
    peptide_mappings_df = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "proteome": "Homo sapiens",
                "protein_id": "ENSP00000269305",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "transcript_id": "ENST00000269305",
                "n_flank": "AAA",
                "c_flank": "BBB",
            }
        ]
    )
    line_expression_df = pd.DataFrame(
        [
            {
                "backend": "packaged_rnaseq",
                "source_id": "JY_pkg_gene",
                "line_key": "JY",
                "granularity": "gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "tpm": 80.5,
                "log2_tpm": 6.3487,
                "species": "Homo sapiens",
            },
            {
                "backend": "depmap_rna",
                "source_id": "DepMap_24Q4_HELA_gene",
                "line_key": "HELA",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "TP53",
                "tpm": 15.25,
                "log2_tpm": 4.0224,
                "species": "Homo sapiens",
            },
        ]
    )

    bundle_dir = _make_mini_bundle(
        tmp_path / "bundle",
        host_proteins_df=host_proteins_df,
        peptide_mappings_df=peptide_mappings_df,
        line_expression_df=line_expression_df,
    )
    out_dir = tmp_path / "corpus"
    manifest = export_training_corpus(
        out_dir,
        bundle_dir=bundle_dir,
        include_processing_assays=False,
        include_quantitative_ms=False,
        hpa_subcellular_file=hpa_zip,
        uniprot_subcellular_file=up_gz,
    )

    assert "host_protein_sequences.parquet" in manifest["files"]
    assert "sample_expression_links.parquet" in manifest["files"]

    receipt = verify_training_corpus(out_dir)
    assert receipt["verified"] is True
    assert receipt["n_host_proteins"] == 2
    assert receipt["n_sample_expression_links"] == 2

    # Check host_protein_sequences.parquet annotations
    hp_out = pd.read_parquet(out_dir / "host_protein_sequences.parquet").set_index("protein_id")
    for col in SUBCELLULAR_LOCALIZATION_COLUMNS:
        assert col in hp_out.columns
    assert hp_out.loc["ENSP00000269305", "subcellular_localization"] == "cytosol;nucleus"
    assert hp_out.loc["ENSP00000269305", "primary_subcellular_localization"] == "nucleus"
    assert hp_out.loc["ENSP00000269305", "subcellular_localization_source"] == "uniprot+hpa"
    assert hp_out.loc["ENSP00000999999", "subcellular_localization"] == "unknown"
    assert hp_out.loc["ENSP00000999999", "subcellular_localization_source"] == "unreported"

    # Check backfilled depmap_rna gene_id + sample_expression_links.parquet
    links_out = pd.read_parquet(out_dir / "sample_expression_links.parquet")
    assert list(links_out.columns) == list(SAMPLE_EXPRESSION_LINK_COLUMNS)
    assert set(links_out["sample_id"]) == {"samp-jy", "samp-hela"}
    assert (links_out["n_gene_ids_available"] == 1).all()

    # Check unified (sample_id, gene_id) -> tpm query API (including versioned ENSG query)
    tpm_df = query_sample_gene_tpm(out_dir, gene_ids=["ENSG00000141510.12"]).set_index("sample_id")
    assert list(tpm_df.reset_index().columns) == list(SAMPLE_GENE_TPM_COLUMNS)
    assert tpm_df.loc["samp-jy", "tpm"] == pytest.approx(80.5)
    assert tpm_df.loc["samp-hela", "tpm"] == pytest.approx(15.25)
    assert tpm_df.loc["samp-hela", "gene_id"] == "ENSG00000141510"
    assert tpm_df.loc["samp-hela", "expression_backend"] == "depmap_rna"


def test_downloads_registers_hpa_and_uniprot_subcellular_datasets():
    assert "hpa_subcellular_location" in downloads.FETCHABLE_DATASETS
    assert "uniprot_human_subcellular" in downloads.FETCHABLE_DATASETS
    hpa_spec = downloads.FETCHABLE_DATASETS["hpa_subcellular_location"]
    assert hpa_spec["expected_sha256"] == (
        "f01de8b4102bc0b8922d40cd036719830d3274392add11ea558229d652af3d08"
    )
    assert hpa_spec["min_size_bytes"] > 0
    assert downloads.FETCHABLE_DATASETS["uniprot_human_subcellular"]["min_size_bytes"] > 0


def test_build_sample_expression_links_and_tpm_table_in_memory():
    samples = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "line_key": "JY",
                "expression_backend": "packaged_rnaseq",
                "expression_match_tier": 1,
                "expression_parent_key": "",
            },
            {
                "sample_id": "s_none",
                "line_key": "",
                "expression_backend": "none",
                "expression_match_tier": 6,
                "expression_parent_key": "",
            },
        ]
    )
    le = pd.DataFrame(
        [
            {
                "line_key": "JY",
                "backend": "packaged_rnaseq",
                "granularity": "gene",
                "gene_id": "ENSG00000141510",
                "gene_name": "TP53",
                "tpm": 55.0,
                "log2_tpm": 5.807,
                "source_id": "src_a",
            }
        ]
    )
    links = build_sample_expression_links(samples, le)
    assert len(links) == 1
    assert links.loc[0, "sample_id"] == "s1"
    assert links.loc[0, "n_genes_available"] == 1
    assert links.loc[0, "n_gene_ids_available"] == 1

    tpm = build_sample_gene_tpm_table(links, le, sample_ids="s1", gene_names=["TP53"])
    assert len(tpm) == 1
    assert tpm.loc[0, "gene_id"] == "ENSG00000141510"
    assert tpm.loc[0, "tpm"] == pytest.approx(55.0)
    assert set(SUBCELLULAR_LOCALIZATION_SET) >= {"cytosol", "er_lumen", "er_membrane", "unknown"}
