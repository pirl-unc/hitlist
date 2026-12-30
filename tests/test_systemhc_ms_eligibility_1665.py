"""Regression tests for reconciled SysteMHC Atlas MS eligibility across all paths (#1665)."""

from __future__ import annotations

import bz2
import io
import json
import tarfile
from pathlib import Path

import pandas as pd

from hitlist import (
    assays,
    builder,
    bundle_tables,
    downloads,
    export,
    mappings,
    ml_datasets,
    model_training,
    observations,
    provenance,
    supplement,
    training_corpus,
)
from tests.test_provenance import _row
from tests.test_scanner import _write_tiny_iedb_csv
from tests.test_training_corpus import _write_synthetic_bundle


def _write_synthetic_systemhc_tar(path: Path, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    bz2_bytes = bz2.compress(csv_bytes)
    with tarfile.open(path, "w:bz2") as tf:
        info = tarfile.TarInfo(name="data.csv.bz2")
        info.size = len(bz2_bytes)
        tf.addfile(info, io.BytesIO(bz2_bytes))
    return path


def test_systemhc_assay_annotations_preserve_missing_outcome_without_inference(
    tmp_path: Path,
) -> None:
    """Missing qualitative outcomes on SysteMHC reanalyses stay unestablished everywhere."""
    frame = pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3, 4],
            "source": ["iedb", "supplement", "systemhc_atlas", "systemhc_atlas", "iedb"],
            "assay_method": [
                "cellular MHC/mass spectrometry",
                "",
                "mass spectrometry (SysteMHC Atlas reanalysis)",
                "mass spectrometry (SysteMHC Atlas reanalysis)",
                "cellular MHC/mass spectrometry",
            ],
            "response_measured": ["ligand presentation", "", None, "", "ligand presentation"],
            "qualitative_measurement": ["Positive", "", None, "", "Negative"],
            "assay_comments": ["", "", "", "", ""],
        }
    )

    annotated = assays.annotate_assays(frame.copy())
    assert annotated["assay_modality"].astype("string").tolist() == ["ms"] * 5
    assert annotated["assay_modality_source"].astype("string").tolist() == [
        "assay_method",
        "curated_ms_supplement",
        "assay_method",
        "assay_method",
        "assay_method",
    ]
    assert annotated["is_ms_observation"].tolist() == [True, True, False, False, False]
    assert annotated["ms_outcome_status"].tolist() == [
        "positive_result",
        "curated_ligand_table",
        "unestablished",
        "unestablished",
        "negative",
    ]
    assert assays.ms_exclusion_reasons(annotated).tolist() == [
        "",
        "",
        "unestablished_ms_outcome",
        "unestablished_ms_outcome",
        "negative_ms_outcome",
    ]
    # Original outcome text is never mutated or inferred as Positive.
    assert pd.isna(annotated.loc[2, "qualitative_measurement"])
    assert annotated.loc[3, "qualitative_measurement"] == ""

    # Arrow positive_ms_expression agrees identically with scalar rules.
    pq_path = tmp_path / "obs.parquet"
    frame.to_parquet(pq_path, index=False)
    admitted = pd.read_parquet(
        pq_path, columns=["row_id"], filters=assays.positive_ms_expression(frame.columns)
    )
    assert admitted["row_id"].tolist() == [0, 1]


def test_build_observations_routes_systemhc_to_other_assays_preserving_contributors(
    tmp_path: Path, monkeypatch, _isolated_curation_root
) -> None:
    """build_observations keeps SysteMHC reanalyses in other_assays with full contributors."""
    (_isolated_curation_root / "pmid_overrides.yaml").write_text("[]\n")
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path / "indexes")

    # IEDB study PMID 25548167 with two established positive MS assays
    iedb_path = tmp_path / "iedb.csv"
    r1 = _row("http://iedb.org/assay/2554816701")
    r1[2], r1[5] = "25548167", "GILGFVFTL"
    r1[14], r1[22], r1[23] = "Positive", "cellular MHC/mass spectrometry", "ligand presentation"
    r2 = _row("http://iedb.org/assay/2554816702")
    r2[2], r2[5] = "25548167", "NLVPMVATV"
    r2[14], r2[22], r2[23] = "Positive", "cellular MHC/mass spectrometry", "ligand presentation"
    _write_tiny_iedb_csv(iedb_path, [r1, r2])
    downloads.register("iedb", iedb_path)

    # SysteMHC Atlas SYSMHC00003 (PMID 25548167):
    # - GILGFVFTL overlaps same-study IEDB -> redirected onto IEDB contributor
    # - ATLASPEPA (x2 same sample) -> 1 retained row in other_assays + 1 within-Atlas redirect
    # - ATLASPEPK (distinct sample) -> 1 retained row in other_assays
    # - LAWPRACAA (prob 0.90 < 0.99) -> excluded below prob
    # - SYNPEPTID (SYSMHC00022 synthetic) -> excluded synthetic
    sys_tar = _write_synthetic_systemhc_tar(
        tmp_path / "systemhc.tar.bz2",
        [
            {
                "SysteMHC_ID": "SYSMHC00003",
                "SampleID": "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
                "protein_id": "sp|P00001|P1_HUMAN",
                "search_hit": "GILGFVFTL",
                "prob": 0.999,
                "annotation_score": 10.0,
                "numNeighbors": 1,
                "spectral_counts": 5,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "SysteMHC_ID": "SYSMHC00003",
                "SampleID": "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
                "protein_id": "sp|P00002|P2_HUMAN",
                "search_hit": "ATLASPEPA",
                "prob": 0.999,
                "annotation_score": 15.0,
                "numNeighbors": 1,
                "spectral_counts": 4,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "SysteMHC_ID": "SYSMHC00003",
                "SampleID": "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
                "protein_id": "sp|P00002|P2_HUMAN",
                "search_hit": "ATLASPEPA",
                "prob": 0.995,
                "annotation_score": 18.0,
                "numNeighbors": 1,
                "spectral_counts": 2,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "SysteMHC_ID": "SYSMHC00003",
                "SampleID": "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_2",
                "protein_id": "sp|P00003|P3_HUMAN",
                "search_hit": "ATLASPEPK",
                "prob": 0.998,
                "annotation_score": None,
                "numNeighbors": 0,
                "spectral_counts": 1,
                "top_allele": "unclassified",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "SysteMHC_ID": "SYSMHC00003",
                "SampleID": "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_2",
                "protein_id": "sp|P00004|P4_HUMAN",
                "search_hit": "LAWPRACAA",
                "prob": 0.90,
                "annotation_score": 25.0,
                "numNeighbors": 1,
                "spectral_counts": 1,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
            {
                "SysteMHC_ID": "SYSMHC00022",
                "SampleID": "SYSMHC00022_syn_1",
                "protein_id": "sp|P00005|P5_HUMAN",
                "search_hit": "SYNPEPTID",
                "prob": 0.999,
                "annotation_score": 12.0,
                "numNeighbors": 1,
                "spectral_counts": 3,
                "top_allele": "HLA-A02:01",
                "MHCClass": "I",
                "Organism": "Human",
            },
        ],
    )
    downloads.register("systemhc_atlas", sys_tar)
    orig_scan = builder._scan_systemhc_atlas

    def _scan_unpinned(path: Path, prov) -> pd.DataFrame:
        from hitlist.systemhc_atlas import scan_systemhc_atlas

        return scan_systemhc_atlas(
            path,
            min_probability=None,
            exclude_synthetic_libraries=False,
            verify_pinned_digest=False,
            provenance=prov,
        )

    assert orig_scan is not None
    monkeypatch.setattr(builder, "_scan_systemhc_atlas", _scan_unpinned)
    monkeypatch.setattr(supplement, "scan_supplementary", lambda **kw: pd.DataFrame())

    def empty(path: Path) -> pd.DataFrame:
        frame = pd.DataFrame()
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        return frame

    monkeypatch.setattr(
        builder, "build_bulk_proteomics", lambda **kw: empty(builder._bulk_proteomics_path())
    )
    monkeypatch.setattr(
        builder, "build_line_expression", lambda **kw: empty(builder._line_expression_path())
    )

    def capture_mappings(**kwargs):
        empty(mappings.mappings_path())
        mappings.mappings_meta_path().write_text("{}\n")

    monkeypatch.setattr(mappings, "build_peptide_mappings", capture_mappings)

    # Default build_observations() skips legacy systemhc_atlas scan (#1827).
    assert "systemhc_atlas" not in builder._source_paths()
    assert "systemhc_atlas" in builder._source_paths(include_systemhc_atlas=True)

    obs_path = builder.build_observations(include_systemhc_atlas=True)
    bundle = obs_path.parent

    # Positive MS partition and all positive-MS readers contain ONLY the 2 IEDB rows.
    raw_obs = pd.read_parquet(obs_path)
    assert set(raw_obs["source"].unique()) == {"iedb"}
    assert set(raw_obs["peptide"]) == {"GILGFVFTL", "NLVPMVATV"}
    assert raw_obs["is_ms_observation"].all()

    ms_loaded = observations.load_observations()
    assert set(ms_loaded["peptide"]) == {"GILGFVFTL", "NLVPMVATV"}
    assert set(ms_loaded["source"].unique()) == {"iedb"}
    assert observations.load_observations(source="systemhc_atlas").empty

    gen_obs = export.generate_observations_table(exclude_non_peptide_ligand=False)
    assert set(gen_obs["peptide"]) == {"GILGFVFTL", "NLVPMVATV"}
    assert set(gen_obs["source"].unique()) == {"iedb"}

    ms_ds = ml_datasets.load_ms_dataset(bundle=bundle, mhc_class="I", clean=False)
    assert set(ms_ds["peptide"]) == {"GILGFVFTL", "NLVPMVATV"}

    # Unestablished SysteMHC rows land in other_assays.parquet with original outcome & material.
    other = observations.load_other_assays()
    assert len(other) == 2
    assert set(other["source"].unique()) == {"systemhc_atlas"}
    assert set(other["peptide"]) == {"ATLASPEPA", "ATLASPEPK"}
    assert other["assay_modality"].eq("ms").all()
    assert other["ms_outcome_status"].eq("unestablished").all()
    assert (~other["is_ms_observation"].astype(bool)).all()
    assert other["qualitative_measurement"].isna().all()
    assert set(other["attributed_sample_label"].unique()) == {
        "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
        "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_2",
    }

    # load_all_evidence exposes both populations with distinct evidence_kind.
    all_ev = observations.load_all_evidence()
    assert all_ev.groupby("evidence_kind").size().to_dict() == {"ms": 2, "other": 2}

    # Contributor evidence is preserved across both partitions, including same-study and within-Atlas redirects.
    contribs = provenance.load_contributors(all_ev["provenance_id"])
    assert (
        len(contribs) == 6
    )  # 2 IEDB + 2 retained Atlas + 1 same-study redirect + 1 within-Atlas redirect
    assert (contribs["source_dataset"] == "iedb").sum() == 2
    assert (contribs["source_dataset"] == "systemhc_atlas").sum() == 4
    gilg_pid = raw_obs.loc[raw_obs["peptide"] == "GILGFVFTL", "provenance_id"].iloc[0]
    gilg_contribs = contribs[contribs["provenance_id"] == gilg_pid]
    assert set(gilg_contribs["source_dataset"]) == {"iedb", "systemhc_atlas"}
    atlas_a_pid = other.loc[other["peptide"] == "ATLASPEPA", "provenance_id"].iloc[0]
    assert len(contribs[contribs["provenance_id"] == atlas_a_pid]) == 2


def test_legacy_v13_reexport_reconciles_readers_corpus_and_training(
    tmp_path: Path, monkeypatch
) -> None:
    """Re-exporting a v13-like bundle with SysteMHC rows in obs reconciles every path."""
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)

    # Mirror v13 mhc_ligand_ms_observations.parquet (is_binding_assay elided per #990):
    # - PMID 25548167: 2 IEDB positive rows (I + II) and 3 SysteMHC Atlas unestablished rows
    # - PMID 28985418 (SYSMHC00001): 2 Atlas-only rows (no IEDB rows in this study)
    # - PMID 27869121: 1 IEDB positive row + 1 SysteMHC Atlas row
    # - PMID 31844290: 1 curated supplement row (blank method + blank outcome -> curated_ligand_table)
    # - PMID 25548167: 1 explicit negative IEDB MS row
    obs_rows = [
        {
            "provenance_id": "iedb:25548167:1",
            "pmid": 25548167,
            "source": "iedb",
            "assay_iri": "http://www.iedb.org/assay/255481671",
            "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/25548167/",
            "assay_method": "cellular MHC/mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "assay_modality": "ms",
            "assay_modality_source": "assay_method",
            "ms_outcome_status": "positive_result",
            "is_ms_observation": True,
            "peptide": "GILGFVFTL",
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set_size": 1,
            "mhc_typing_resolution": "single_allele",
            "mhc_allele_set_completeness": "complete",
            "allele_pairing_status": "single_chain_class_i",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "cell_name": "B cell",
            "source_tissue": "blood",
            "attributed_sample_label": "",
            "is_monoallelic": False,
            "is_predicted_restriction": False,
            "restriction_evidence": "experimental",
            "is_potential_contaminant": False,
            "contaminant_basis": "none",
            "is_non_peptide_ligand": False,
        },
        {
            "provenance_id": "iedb:25548167:2",
            "pmid": 25548167,
            "source": "iedb",
            "assay_iri": "http://www.iedb.org/assay/255481672",
            "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/25548167/",
            "assay_method": "cellular MHC/mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "assay_modality": "ms",
            "assay_modality_source": "assay_method",
            "ms_outcome_status": "positive_result",
            "is_ms_observation": True,
            "peptide": "PKYVKQNTLKLAT",
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": "HLA-DRB1*04:01",
            "mhc_allele_set": "HLA-DRB1*04:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set_size": 1,
            "mhc_typing_resolution": "single_allele",
            "mhc_allele_set_completeness": "complete",
            "allele_pairing_status": "dr_beta_only",
            "mhc_class": "II",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "cell_name": "B cell",
            "source_tissue": "blood",
            "attributed_sample_label": "",
            "is_monoallelic": False,
            "is_predicted_restriction": False,
            "restriction_evidence": "experimental",
            "is_potential_contaminant": False,
            "contaminant_basis": "none",
            "is_non_peptide_ligand": False,
        },
        {
            "provenance_id": "iedb:25548167:neg",
            "pmid": 25548167,
            "source": "iedb",
            "assay_iri": "http://www.iedb.org/assay/255481673",
            "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/25548167/",
            "assay_method": "cellular MHC/mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Negative",
            "assay_modality": "ms",
            "assay_modality_source": "assay_method",
            "ms_outcome_status": "negative",
            "is_ms_observation": False,
            "peptide": "NEGATIVEP",
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set_size": 1,
            "mhc_typing_resolution": "single_allele",
            "mhc_allele_set_completeness": "complete",
            "allele_pairing_status": "single_chain_class_i",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "cell_name": "B cell",
            "source_tissue": "blood",
            "attributed_sample_label": "",
            "is_monoallelic": False,
            "is_predicted_restriction": False,
            "restriction_evidence": "experimental",
            "is_potential_contaminant": False,
            "contaminant_basis": "none",
            "is_non_peptide_ligand": False,
        },
        {
            "provenance_id": "iedb:27869121:1",
            "pmid": 27869121,
            "source": "iedb",
            "assay_iri": "http://www.iedb.org/assay/278691211",
            "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/27869121/",
            "assay_method": "cellular MHC/mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "assay_modality": "ms",
            "assay_modality_source": "assay_method",
            "ms_outcome_status": "positive_result",
            "is_ms_observation": True,
            "peptide": "SLYNTVATL",
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set_size": 1,
            "mhc_typing_resolution": "single_allele",
            "mhc_allele_set_completeness": "complete",
            "allele_pairing_status": "single_chain_class_i",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "cell_name": "melanoma",
            "source_tissue": "skin",
            "attributed_sample_label": "",
            "is_monoallelic": False,
            "is_predicted_restriction": False,
            "restriction_evidence": "experimental",
            "is_potential_contaminant": False,
            "contaminant_basis": "none",
            "is_non_peptide_ligand": False,
        },
        {
            "provenance_id": "supp:31844290:1",
            "pmid": 31844290,
            "source": "supplement",
            "assay_iri": "supplement:sarkizova_2020:1",
            "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/31844290/",
            "assay_method": "",
            "response_measured": "",
            "qualitative_measurement": "",
            "assay_modality": "ms",
            "assay_modality_source": "curated_ms_supplement",
            "ms_outcome_status": "curated_ligand_table",
            "is_ms_observation": True,
            "peptide": "KLQCVDLHV",
            "peptide_modifications": "",
            "has_ptm": False,
            "ptm_category": "unmodified",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set_size": 1,
            "mhc_typing_resolution": "single_allele",
            "mhc_allele_set_completeness": "complete",
            "allele_pairing_status": "single_chain_class_i",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "source_organism": "Homo sapiens",
            "cell_name": "B721.221",
            "source_tissue": "",
            "attributed_sample_label": "HLA-A*02:01",
            "is_monoallelic": True,
            "is_predicted_restriction": False,
            "restriction_evidence": "monoallelic",
            "is_potential_contaminant": False,
            "contaminant_basis": "none",
            "is_non_peptide_ligand": False,
        },
    ]

    # Add 6 SysteMHC Atlas reanalysis rows across 3 PMIDs (3 in 25548167, 2 in 28985418, 1 in 27869121)
    for idx, (pmid, pep, sample_lbl, rest, aset, aprov, rev) in enumerate(
        [
            (
                25548167,
                "SYSMHCAAA",
                "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
                "HLA-A*02:01",
                "HLA-A*02:01",
                "curated_sample_typing",
                "predicted",
            ),
            (
                25548167,
                "SYSMHCAAB",
                "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
                "HLA class I",
                "HLA-A*02:01;HLA-B*07:02",
                "curated_sample_typing",
                "unknown",
            ),
            (
                25548167,
                "SYSMHCAAC",
                "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_2",
                "HLA class I",
                "",
                "unmatched",
                "unknown",
            ),
            (
                28985418,
                "SYSMHCPIL",
                "SYSMHC00001_pilot_1",
                "HLA-A*02:01",
                "HLA-A*02:01",
                "curated_sample_typing",
                "predicted",
            ),
            (
                28985418,
                "SYSMHCPI2",
                "SYSMHC00001_pilot_2",
                "HLA class I",
                "",
                "unmatched",
                "unknown",
            ),
            (
                27869121,
                "SYSMHCMEL",
                "SYSMHC00023_Mel15",
                "HLA-A*02:01",
                "HLA-A*02:01",
                "curated_sample_typing",
                "predicted",
            ),
        ],
        start=1,
    ):
        obs_rows.append(
            {
                "provenance_id": f"sysmhc:{pmid}:{idx}",
                "pmid": pmid,
                "source": "systemhc_atlas",
                "assay_iri": f"systemhc_atlas:180409:line:{1000 + idx}",
                "reference_iri": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "assay_method": "mass spectrometry (SysteMHC Atlas reanalysis)",
                "response_measured": None,
                "qualitative_measurement": None,
                "assay_modality": "ms",
                "assay_modality_source": "assay_method",
                "ms_outcome_status": "unestablished",
                "is_ms_observation": False,
                "peptide": pep,
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "unmodified",
                "mhc_restriction": rest,
                "mhc_allele_set": aset,
                "mhc_allele_provenance": aprov,
                "mhc_allele_set_size": len(aset.split(";")) if aset else 0,
                "mhc_typing_resolution": "single_allele" if ";" not in aset and aset else "untyped",
                "mhc_allele_set_completeness": "complete" if aset else "untyped",
                "allele_pairing_status": "single_chain_class_i",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "cell_name": None,
                "source_tissue": None,
                "attributed_sample_label": sample_lbl,
                "is_monoallelic": False,
                "is_predicted_restriction": rev == "predicted",
                "restriction_evidence": rev,
                "is_potential_contaminant": False,
                "contaminant_basis": "none",
                "is_non_peptide_ligand": False,
            }
        )

    obs = pd.DataFrame(obs_rows)
    obs["sample_id"] = bundle_tables.compute_sample_ids(obs)
    samples = bundle_tables.build_samples_table(obs)
    assert (samples["source"] == "systemhc_atlas").sum() >= 3

    obs_path = bundle / "mhc_ligand_ms_observations.parquet"
    obs.to_parquet(obs_path, index=False)
    samples.to_parquet(bundle / "samples.parquet", index=False)

    # Confirm all 4 expected positive-MS rows vs 6 unestablished SysteMHC + 1 negative IEDB
    expected_peps = {"GILGFVFTL", "PKYVKQNTLKLAT", "SLYNTVATL", "KLQCVDLHV"}

    monkeypatch.setattr(observations, "observations_path", lambda: obs_path)
    loaded = observations.load_observations()
    assert set(loaded["peptide"]) == expected_peps
    assert "systemhc_atlas" not in set(loaded["source"].unique())

    exported_obs = export.generate_observations_table(exclude_non_peptide_ligand=False)
    assert set(exported_obs["peptide"]) == expected_peps
    assert "systemhc_atlas" not in set(exported_obs["source"].unique())
    # Capture review still resolves IEDB 25548167 cleanly
    p255 = exported_obs[exported_obs["pmid"] == 25548167].set_index("mhc_class")
    assert p255.loc["I", "ip_antibody"] == "W6/32"
    assert p255.loc["II", "ip_antibody"] == "Tü39"

    ms_ds = ml_datasets.load_ms_dataset(bundle=bundle, mhc_class=None, clean=False)
    assert set(ms_ds["peptide"]) == expected_peps
    assert "systemhc_atlas" not in set(ms_ds["source"].unique())

    # export_training_corpus now matches load_observations and generate_observations_table!
    out_dir = tmp_path / "training_corpus"
    training_corpus.export_training_corpus(
        out_dir,
        split_fractions=(0.5, 0.25, 0.25),
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    receipt = training_corpus.verify_training_corpus(out_dir)
    assert receipt["verified"] is True
    assert receipt["n_ms_rows"] == 4

    facts = pd.read_parquet(out_dir / "ms_presentation.parquet")
    assert set(facts["peptide"]) == expected_peps
    assert "systemhc_atlas" not in set(facts["source"].unique())
    # Original outcome is preserved verbatim (never inferred Positive on supplement)
    by_pep = facts.set_index("peptide")
    assert by_pep.loc["GILGFVFTL", "qualitative_measurement"] == "Positive"
    assert by_pep.loc["GILGFVFTL", "ms_outcome_status"] == "positive_result"
    assert by_pep.loc["KLQCVDLHV", "qualitative_measurement"] == ""
    assert by_pep.loc["KLQCVDLHV", "ms_outcome_status"] == "curated_ligand_table"
    assert bool(facts["is_ms_observation"].all())

    # samples.parquet drops SysteMHC-only samples (including Atlas-only PMID 28985418)
    out_samples = pd.read_parquet(out_dir / "samples.parquet")
    assert "systemhc_atlas" not in set(out_samples["source"].unique())
    assert 28985418 not in set(out_samples["pmid"].dropna().astype(int))
    assert set(facts["sample_id"]) <= set(out_samples["sample_id"])

    # exclusion_summary.json accounts explicitly for all 6 SysteMHC + 1 negative IEDB rows
    excl = json.loads((out_dir / "exclusion_summary.json").read_text())["ms_presentation"]
    assert excl["n_input_rows"] == 11
    assert excl["n_accepted_rows"] == 4
    assert excl["n_excluded_rows"] == 7
    assert {k: v for k, v in excl["exclusion_reasons"].items() if v} == {
        "negative_ms_outcome": 1,
        "unestablished_ms_outcome": 6,
    }

    # prepare_ms_training_data on raw v13-like frame (without is_binding_assay) also rejects all 6 Atlas + 1 negative
    sel = model_training.prepare_ms_training_data(
        obs,
        species="Homo sapiens",
        allow_predicted_restrictions=True,
        allow_unpaired_class_ii_chains=True,
    )
    assert set(sel.accepted["peptide"]) == expected_peps
    assert sel.summary["by_exclusion_reason"]["unestablished_ms_outcome"] == 6
    assert sel.summary["by_exclusion_reason"]["negative_ms_outcome"] == 1
    sys_excl = sel.excluded[sel.excluded["exclusion_reason"] == "unestablished_ms_outcome"]
    assert len(sys_excl) == 6
    assert sys_excl["qualitative_measurement"].isna().all()
    assert sys_excl["ms_outcome_status"].eq("unestablished").all()
    assert set(sys_excl["attributed_sample_label"]) == {
        "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_1",
        "Kowalewskid_160817_Rammensee_Germany_PBMC_Buffy_2",
        "SYSMHC00001_pilot_1",
        "SYSMHC00001_pilot_2",
        "SYSMHC00023_Mel15",
    }


def test_export_training_corpus_all_excluded_systemhc_slice_verifies_cleanly(
    tmp_path: Path,
) -> None:
    """An MS slice with only unestablished SysteMHC rows exports a valid empty fact table."""
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    obs = pd.DataFrame(
        [
            {
                "provenance_id": "sysmhc:only:1",
                "pmid": 28985418,
                "source": "systemhc_atlas",
                "assay_iri": "systemhc_atlas:180409:line:500",
                "reference_iri": "https://pubmed.ncbi.nlm.nih.gov/28985418/",
                "assay_method": "mass spectrometry (SysteMHC Atlas reanalysis)",
                "response_measured": None,
                "qualitative_measurement": None,
                "assay_modality": "ms",
                "assay_modality_source": "assay_method",
                "ms_outcome_status": "unestablished",
                "is_ms_observation": False,
                "peptide": "SYSMHCONLY",
                "peptide_modifications": "",
                "has_ptm": False,
                "ptm_category": "unmodified",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "curated_sample_typing",
                "mhc_allele_set_size": 1,
                "mhc_typing_resolution": "single_allele",
                "mhc_allele_set_completeness": "complete",
                "allele_pairing_status": "single_chain_class_i",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "attributed_sample_label": "SYSMHC00001_pilot_1",
                "is_monoallelic": False,
                "is_predicted_restriction": True,
                "restriction_evidence": "predicted",
                "is_potential_contaminant": False,
                "contaminant_basis": "none",
                "is_non_peptide_ligand": False,
            }
        ]
    )
    obs["sample_id"] = bundle_tables.compute_sample_ids(obs)
    samples = bundle_tables.build_samples_table(obs)
    obs.to_parquet(bundle / "mhc_ligand_ms_observations.parquet", index=False)
    samples.to_parquet(bundle / "samples.parquet", index=False)

    out_dir = tmp_path / "sysmhc_only_corpus"
    training_corpus.export_training_corpus(
        out_dir,
        split_fractions=(0.5, 0.25, 0.25),
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    receipt = training_corpus.verify_training_corpus(out_dir)
    assert receipt["verified"] is True
    assert receipt["n_ms_rows"] == 0
    assert receipt["n_samples"] == 0
    excl = json.loads((out_dir / "exclusion_summary.json").read_text())["ms_presentation"]
    assert excl["n_input_rows"] == 1
    assert excl["n_accepted_rows"] == 0
    assert excl["n_excluded_rows"] == 1
    assert {k: v for k, v in excl["exclusion_reasons"].items() if v} == {
        "unestablished_ms_outcome": 1,
    }
