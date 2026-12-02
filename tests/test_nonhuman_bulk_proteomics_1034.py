"""Tests for non-human whole-proteome bulk MS expansion (#1034 Part 2 / #666)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from hitlist import bulk_proteomics as bp
from hitlist import downloads
from hitlist.builder import build_bulk_proteomics
from hitlist.cli_export import _export_bulk


def test_nonhuman_bulk_catalog_covers_major_vertebrates_with_canonical_species():
    catalog = bp.load_nonhuman_bulk_catalog()
    assert len(catalog) >= 12

    species_tax = {(entry["species"], entry["species_taxon_id"]) for entry in catalog}
    expected = {
        ("Mus musculus", 10090),
        ("Rattus norvegicus", 10116),
        ("Bos taurus", 9913),
        ("Gallus gallus", 9031),
        ("Canis lupus familiaris", 9615),
        ("Sus scrofa", 9823),
        ("Equus caballus", 9796),
    }
    assert expected <= species_tax

    for entry in catalog:
        assert "(" not in entry["species"]
        assert entry["adapter"] in {"peptideatlas_apd", "paxdb_v5"}
        assert entry["granularity"] in {"peptide", "protein"}
        assert entry["limitations"]
        for asset in entry["assets"].values():
            assert asset["url"].startswith("https://")
            assert asset["size_bytes"] > 0
        if entry["adapter"] == "paxdb_v5":
            assert len(entry["assets"]["table"]["sha256"]) == 64

    # Default load_bulk_sources() preserves legacy human-only contract.
    human_only = bp.load_bulk_sources()
    assert all(s["species"] == "Homo sapiens" for s in human_only)

    # Opt-in include_nonhuman + species filtering works by binomial, alias, and TaxID.
    mouse_by_name = bp.load_bulk_sources(include_nonhuman=True, species="Mus musculus")
    mouse_by_alias = bp.load_bulk_sources(include_nonhuman=True, species="mouse")
    mouse_by_taxid = bp.load_bulk_sources(include_nonhuman=True, species=10090)
    assert len(mouse_by_name) == 2
    assert {s["source_id"] for s in mouse_by_name} == {s["source_id"] for s in mouse_by_alias}
    assert {s["source_id"] for s in mouse_by_name} == {s["source_id"] for s in mouse_by_taxid}
    assert {s["granularity"] for s in mouse_by_name} == {"peptide", "protein"}


def test_parse_peptideatlas_apd_handles_8col_and_10col_and_drops_contaminants_and_decoys(tmp_path):
    fasta = tmp_path / "APD_test.fasta"
    fasta.write_text(
        ">PAp00000001\nSIINFEKLK\n>PAp00000002\nGILGFVFTLR\n>PAp00000003\nAAAAAAAAK\n",
        encoding="utf-8",
    )

    # 10-column newer format (Mouse / Chicken / Canine) with flanking residues
    hits_10 = tmp_path / "hits_10.tsv"
    hits_10.write_text(
        "\n".join(
            [
                "PAp00000001\t9\tP01012\t9\t100\t257\t265\tE\tT\t0",
                "PAp00000001\t9\tENSMUSP00000146139.2\t9\t100\t257\t265\tE\tT\t0",
                "PAp00000001\t9\tP01012\t9\t100\t257\t265\tE\tT\t0",  # duplicate -> deduped
                "PAp00000002\t10\tDECOY_P01012\t10\t100\t1\t10\tM\tA\t0",  # decoy -> dropped
                "PAp00000002\t10\tCONTAM_TRYP\t10\t100\t1\t10\tM\tA\t0",  # contam -> dropped
                "PAp00000002\t10\tK2C1_HUMAN\t10\t100\t1\t10\tM\tA\t0",  # human contam -> dropped
                "PAp00000003\t9\tP99999\t9\t88.9\t10\t18\tR\tK\t1",  # mismatch -> dropped
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mouse_meta = bp._nonhuman_source_spec("PeptideAtlas_Mus_musculus_2026_10")
    df10 = bp.parse_peptideatlas_apd(fasta, hits_10, mouse_meta)
    assert len(df10) == 2
    assert set(df10["protein_id"]) == {"P01012", "ENSMUSP00000146139.2"}
    assert set(df10["uniprot_acc"]) == {"P01012", ""}
    assert set(df10["ensembl_protein_id"]) == {"ENSMUSP00000146139.2", ""}
    assert df10["prev_aa"].tolist() == ["E", "E"]
    assert df10["next_aa"].tolist() == ["T", "T"]
    assert df10["species"].unique().tolist() == ["Mus musculus"]
    assert df10["species_taxon_id"].unique().tolist() == [10090]
    assert df10["evidence_kind"].unique().tolist() == ["bulk_proteomics"]
    assert df10["granularity"].unique().tolist() == ["peptide"]

    # 8-column older format (Rat / Cow / Pig / Horse) without flanking residues
    hits_8 = tmp_path / "hits_8.tsv"
    hits_8.write_text(
        "\n".join(
            [
                "PAp00000001\t9\tP12799\t9\t100\t364\t372\t0",
                "PAp00000001\t9\tENSBTAP00000008877\t9\t100\t363\t371\t0",
                "PAp00000002\t10\tK2C1_HUMAN\t10\t100\t549\t558\t0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cow_meta = bp._nonhuman_source_spec("PeptideAtlas_Bos_taurus_2011_12")
    df8 = bp.parse_peptideatlas_apd(fasta, hits_8, cow_meta)
    assert len(df8) == 2
    assert set(df8["protein_id"]) == {"P12799", "ENSBTAP00000008877"}
    assert df8["species"].unique().tolist() == ["Bos taurus"]
    assert df8["species_taxon_id"].unique().tolist() == [9913]
    assert df8["prev_aa"].tolist() == ["", ""]


def test_parse_paxdb_abundance_preserves_ppm_and_computes_within_species_percentile(tmp_path):
    table = tmp_path / "9913-WHOLE_ORGANISM-integrated.txt"
    table.write_text(
        "#id: 1047829202\n"
        "#name: B.taurus - Whole organism (Integrated)\n"
        "#string_external_id\tabundance\n"
        "9913.ENSBTAP00000019538\t68302\n"
        "9913.ENSBTAP00000000001\t100.5\n"
        "9913.P12799\t4.0\n",
        encoding="utf-8",
    )
    cow_meta = bp._nonhuman_source_spec("PaxDb5_Bos_taurus")
    df = bp.parse_paxdb_abundance(table, cow_meta)
    assert len(df) == 3
    assert df["species"].unique().tolist() == ["Bos taurus"]
    assert df["species_taxon_id"].unique().tolist() == [9913]
    assert df["granularity"].unique().tolist() == ["protein"]
    assert df["evidence_kind"].unique().tolist() == ["bulk_proteomics"]
    assert df["protein_id"].tolist() == ["ENSBTAP00000019538", "ENSBTAP00000000001", "P12799"]
    assert df["ensembl_protein_id"].tolist() == ["ENSBTAP00000019538", "ENSBTAP00000000001", ""]
    assert df["uniprot_acc"].tolist() == ["", "", "P12799"]
    assert df["abundance_ppm"].tolist() == [68302.0, 100.5, 4.0]
    assert df.loc[0, "abundance_percentile"] == pytest.approx(1.0)
    assert df.loc[2, "abundance_log2_normalized"] == pytest.approx(2.0)


def test_load_nonhuman_bulk_source_is_offline_safe_when_uncached(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    with pytest.raises(FileNotFoundError, match="not cached locally"):
        bp.load_nonhuman_bulk_source("PaxDb5_Bos_taurus", fetch=False)


def test_build_and_query_unified_human_and_nonhuman_bulk_proteomics_parquet(tmp_path, monkeypatch):
    # Test-owned minimal human CSVs
    peptides = pd.DataFrame(
        {
            "peptide": ["GILGFVFTL"],
            "cell_line": ["HeLa"],
            "gene_symbol": ["TP53"],
            "uniprot_acc": ["P04637"],
            "length": [9],
            "start_position": [1],
            "end_position": [9],
            "digestion_enzyme": ["Trypsin/P"],
            "n_fractions_in_run": [14],
            "enrichment": ["none"],
            "fractionation_ph": [8.0],
            "n_replicates_detected": [1],
            "modifications": [""],
            "source": ["Bekker-Jensen_2017"],
            "reference": ["PMID:28601559"],
        }
    )
    proteins = pd.DataFrame(
        {
            "cell_line": ["HeLa"],
            "gene_symbol": ["TP53"],
            "uniprot_acc": ["P04637"],
            "digestion_enzyme": ["Trypsin/P"],
            "n_fractions_in_run": [14],
            "enrichment": ["none"],
            "fractionation_ph": [8.0],
            "modifications": [""],
            "abundance_percentile": [0.9],
            "n_peptides": [1],
            "log2_intensity": [20.0],
            "source": ["Bekker-Jensen_2017"],
            "reference": ["PMID:28601559"],
        }
    )
    ccle = pd.DataFrame(
        {
            "cell_line": ["A549"],
            "gene_symbol": ["TP53"],
            "uniprot_acc": ["P04637"],
            "abundance_log2_normalized": [1.5],
        }
    )
    for fn, frame in (
        ("bekker_jensen_2017_peptides.csv.gz", peptides),
        ("bekker_jensen_2017_protein_abundance.csv.gz", proteins),
        ("ccle_nusinow_2020.csv.gz", ccle),
    ):
        frame.to_csv(tmp_path / fn, index=False, compression="gzip")

    # Stage offline verified non-human PaxDb + PeptideAtlas fixtures into managed cache
    built_dir = tmp_path / "built"
    monkeypatch.setattr(bp, "_bulk_data_path", lambda filename: str(tmp_path / filename))
    monkeypatch.setattr(downloads, "_override_data_dir", built_dir)

    pax_bytes = b"#id: 1\n9913.ENSBTAP00000019538\t68302\n9913.ENSBTAP00000000002\t10\n"
    pa_fasta_bytes = b">PAp1\nSIINFEKLK\n"
    pa_hits_bytes = b"PAp1\t9\tP01012\t9\t100\t257\t265\tE\tT\t0\n"

    fake_catalog = [
        {
            **bp._nonhuman_source_spec("PaxDb5_Bos_taurus"),
            "assets": {
                "table": {
                    "filename": "9913-WHOLE_ORGANISM-integrated.txt",
                    "url": "https://pax-db.org/downloads/5.0/datasets/9913/9913-WHOLE_ORGANISM-integrated.txt",
                    "size_bytes": len(pax_bytes),
                    "sha256": hashlib.sha256(pax_bytes).hexdigest(),
                }
            },
        },
        {
            **bp._nonhuman_source_spec("PeptideAtlas_Mus_musculus_2026_10"),
            "assets": {
                "fasta": {
                    "filename": "APD_Mm_all.fasta",
                    "url": "https://peptideatlas.org/builds/mouse/202610/APD_Mm_all.fasta",
                    "size_bytes": len(pa_fasta_bytes),
                    "sha256": hashlib.sha256(pa_fasta_bytes).hexdigest(),
                },
                "hits": {
                    "filename": "APD_ensembl_hits.tsv",
                    "url": "https://peptideatlas.org/builds/mouse/202610/APD_ensembl_hits.tsv",
                    "size_bytes": len(pa_hits_bytes),
                    "sha256": hashlib.sha256(pa_hits_bytes).hexdigest(),
                },
            },
        },
    ]
    monkeypatch.setattr(bp, "_load_nonhuman_catalog_raw", lambda: fake_catalog)

    for entry, payloads in (
        (fake_catalog[0], {"table": pax_bytes}),
        (fake_catalog[1], {"fasta": pa_fasta_bytes, "hits": pa_hits_bytes}),
    ):
        for k, raw in payloads.items():
            p: Path = bp._nonhuman_asset_paths(entry)[k]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)

    for cache in (bp._load_bj, bp._load_bj_protein, bp._load_ccle, bp._read_parquet_cached):
        cache.cache_clear()

    built = build_bulk_proteomics(include_nonhuman=True)
    assert "species_taxon_id" in built.columns
    assert "ms1_resolution_tier" in built.columns
    assert set(built["species"]) == {"Homo sapiens", "Bos taurus", "Mus musculus"}
    assert set(built["species_taxon_id"].dropna().astype(int)) == {9606, 9913, 10090}

    # Query protein table filtered by bovine species / TaxID
    cow_prot = bp.load_bulk_proteomics(species="Bos taurus")
    assert len(cow_prot) == 2
    assert set(cow_prot["source"]) == {"PaxDb5_Bos_taurus"}
    assert len(bp.load_bulk_proteomics(species=9913)) == 2
    assert len(bp.load_bulk_proteomics(species="cow")) == 2

    # Query peptide table filtered by mouse species / TaxID; non-BJ provenance preserved honestly
    mouse_pep = bp.load_bulk_peptides(species="Mus musculus")
    assert mouse_pep["peptide"].tolist() == ["SIINFEKLK"]
    assert mouse_pep["modifications_scope"].tolist() == ["compendium_unmodified_sequence"]
    assert mouse_pep["experiment_scope_provenance"].tolist() == ["compendium_aggregate"]
    assert len(bp.load_bulk_peptides(species=10090)) == 1

    # CLI _export_bulk supports --species and non-human --source cleanly
    cli_df = _export_bulk(
        argparse.Namespace(
            granularity="both",
            species=["Bos taurus", "Mus musculus"],
            source=None,
            cell_line=None,
            gene_name=None,
            uniprot_acc=None,
            digestion_enzyme=None,
            n_fractions=None,
            enrichment="none",
            fractionation_ph=None,
            length_min=None,
            length_max=None,
            abundance_percentile_min=None,
            abundance_percentile_max=None,
        )
    )
    assert set(cli_df["species"]) == {"Bos taurus", "Mus musculus"}
    assert set(cli_df["granularity"]) == {"protein", "peptide"}
