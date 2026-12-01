"""Tests for enriched bundle samples.parquet conditions, sample_id FK, and context loaders."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hitlist import builder, bundle_tables, downloads, mappings, ml_datasets, observations
from hitlist.conditions import ARM_SPECIFIC_CONDITION_COLUMNS
from hitlist.parquet_io import atomic_write_parquet
from hitlist.species_contexts import ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS
from tests.test_build_smoke import _write_synthetic_iedb


def test_derive_sample_id_backward_compatible_and_arm_distinct():
    legacy = bundle_tables.derive_sample_id(
        28228285,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "721.221",
        "B-LCL",
        "",
        "Healthy",
        "a0201",
    )
    with_blank = bundle_tables.derive_sample_id(
        28228285,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "721.221",
        "B-LCL",
        "",
        "Healthy",
        "a0201",
        condition_id="",
    )
    wt = bundle_tables.derive_sample_id(
        28228285,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "721.221",
        "B-LCL",
        "",
        "Healthy",
        "a0201",
        condition_id="wt",
    )
    ifng = bundle_tables.derive_sample_id(
        28228285,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "721.221",
        "B-LCL",
        "",
        "Healthy",
        "a0201",
        condition_id="ifng_24h",
    )
    assert legacy == with_blank
    assert wt != legacy
    assert ifng != legacy
    assert wt != ifng


def test_build_samples_table_separates_discriminated_arms_and_consensus_ambiguous(
    _isolated_curation_root,
):
    overrides = [
        {
            "pmid": 9900001,
            "override": "cell_line",
            "perturbations": ["ERAP1 knockout", "IFN-gamma"],
            "quantification_method": "LFQ",
            "ms_samples": [
                {
                    "sample_label": "HeLa untreated WT",
                    "mhc": "HLA-A*02:01",
                    "condition": "unperturbed",
                    "condition_id": "hela_wt",
                    "condition_status": "annotated",
                    "condition_evidence": "primary_source",
                    "condition_reference": "Methods",
                    "condition_control": "untreated",
                    "condition_knockout_genes": "none",
                    "condition_cytokines": "none",
                    "condition_material": "cultured",
                },
                {
                    "sample_label": "HeLa IFN-gamma treated",
                    "mhc": "HLA-A*02:01",
                    "condition": "IFN-gamma 100 IU/mL 24h",
                    "condition_id": "hela_ifng",
                    "condition_status": "annotated",
                    "condition_evidence": "primary_source",
                    "condition_reference": "Methods",
                    "condition_control_for": "hela_wt",
                    "condition_cytokines": "IFNG",
                    "condition_material": "cultured",
                },
            ],
        },
        {
            "pmid": 9900002,
            "override": "cell_line",
            "perturbations": ["ERAP2 knockout"],
            "ms_samples": [
                {
                    "sample_label": "C1R WT",
                    "mhc": "HLA-B*40:02",
                    "condition": "unperturbed",
                    "condition_id": "c1r_wt",
                    "condition_status": "annotated",
                    "condition_evidence": "primary_source",
                    "condition_reference": "Table 1",
                    "condition_control": "untreated",
                    "condition_knockout_genes": "none",
                    "condition_material": "cultured",
                },
                {
                    "sample_label": "C1R ERAP2 KO",
                    "mhc": "HLA-B*40:02",
                    "condition": "ERAP2 knockout",
                    "condition_id": "c1r_erap2_ko",
                    "condition_status": "annotated",
                    "condition_evidence": "primary_source",
                    "condition_reference": "Table 1",
                    "condition_knockout_genes": "ERAP2",
                    "condition_material": "cultured",
                },
            ],
        },
    ]
    (_isolated_curation_root / "pmid_overrides.yaml").write_text(
        yaml.safe_dump(overrides, sort_keys=False),
        encoding="utf-8",
    )

    obs = pd.DataFrame(
        {
            "pmid": [9900001, 9900001, 9900002, 9900002],
            "source": ["iedb", "iedb", "iedb", "iedb"],
            "mhc_class": pd.Categorical(["I", "I", "I", "I"], categories=["I", "II", ""]),
            "mhc_species": ["Homo sapiens"] * 4,
            "mhc_restriction": pd.Categorical(
                ["HLA-A*02:01", "HLA-A*02:01", "HLA-B*40:02", "HLA-B*40:02"]
            ),
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01", "HLA-B*40:02", "HLA-B*40:02"],
            "is_monoallelic": [True, True, True, True],
            "cell_line_name": pd.Categorical(["HeLa", "HeLa", "C1R", "C1R"]),
            "cell_name": ["HeLa", "HeLa", "C1R", "C1R"],
            "cell_type": ["Carcinoma", "Carcinoma", "B-LCL", "B-LCL"],
            "source_tissue": pd.Categorical(["", "", None, ""]),
            "disease": ["Cervical cancer", "Cervical cancer", "Healthy", "Healthy"],
            "attributed_sample_label": ["", "", "", ""],
            "assay_comments": pd.Categorical(
                [
                    "The epitope was eluted from the following experimental condition(s): untreated HeLa.",
                    "The epitope was eluted from the following experimental condition(s): treated HeLa.",
                    "WT and ERAP2-KO peptidomes were compared.",
                    "WT and ERAP2-KO peptidomes were compared.",
                ]
            ),
            "antigen_processing_comments": ["", "", "", ""],
            "peptide": ["GILGFVFTL", "NLVPMVATV", "AEFGPWQTV", "GEVKLSTQV"],
            "host": ["Homo sapiens", "Homo sapiens", "Homo sapiens", "Homo sapiens"],
        }
    )

    sample_ids = bundle_tables.compute_sample_ids(obs, include_curated_conditions=True)
    samples = bundle_tables.build_samples_table(obs)

    # Discriminated HeLa arms share SAMPLE_KEY_COLUMNS but get two distinct sample_ids!
    assert sample_ids.iloc[0] != sample_ids.iloc[1]
    # Ambiguous C1R rows collapse into one consensus sample_id!
    assert sample_ids.iloc[2] == sample_ids.iloc[3]
    assert set(sample_ids) == set(samples["sample_id"])
    assert len(samples) == 3

    by_sid = samples.set_index("sample_id")
    wt_row = by_sid.loc[sample_ids.iloc[0]]
    ifng_row = by_sid.loc[sample_ids.iloc[1]]
    ambig_row = by_sid.loc[sample_ids.iloc[2]]

    assert wt_row["condition_id"] == "hela_wt"
    assert wt_row["condition_control"] == "untreated"
    assert wt_row["is_control_arm"] == "true"
    assert wt_row["quantification_method"] == "LFQ"
    assert bool(wt_row["study_apm_perturbed"]) is True

    assert ifng_row["condition_id"] == "hela_ifng"
    assert ifng_row["condition_cytokines"] == "IFNG"
    assert ifng_row["is_control_arm"] == "false"
    assert ifng_row["sample_attribution"] == "elution_conditions"

    # Ambiguous study blanks all arm-specific columns while preserving shared material + study APM.
    assert ambig_row["sample_attribution"] == "pmid_ambiguous"
    assert ambig_row["condition_material"] == "cultured"
    assert bool(ambig_row["study_apm_perturbed"]) is True
    for col in ARM_SPECIFIC_CONDITION_COLUMNS:
        assert ambig_row[col] == "", f"expected {col} blank on ambiguous row"
    for col in ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS:
        assert ambig_row[col] == "", f"expected {col} blank on ambiguous row"


def test_build_samples_table_organ_species_expression_and_bulk_flags(_isolated_curation_root):
    (_isolated_curation_root / "pmid_overrides.yaml").write_text("[]\n", encoding="utf-8")
    obs = pd.DataFrame(
        {
            "pmid": [1001, 1002, 1003],
            "source": ["iedb", "iedb", "iedb"],
            "mhc_class": ["I", "I", "I"],
            "mhc_species": ["Homo sapiens", "Homo sapiens", "Canis lupus"],
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01", "DLA-88*501:01"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "DLA-88*501:01"],
            "cell_line_name": ["HeLa", "", ""],
            "cell_type": ["Carcinoma", "Splenocyte", "PBMC"],
            "source_tissue": ["", "Heart", "Spleen"],
            "disease": ["Cancer", "Healthy", "Healthy"],
            "host": ["Homo sapiens", "Mus musculus (C57BL/6)", "Canis lupus familiaris"],
            "peptide": ["GILGFVFTL", "NLVPMVATV", "SLYNTVATL"],
        }
    )
    bulk = pd.DataFrame(
        {
            "cell_line_name": ["HeLa"],
            "species": ["Homo sapiens"],
            "granularity": ["protein"],
        }
    )
    line_expr = pd.DataFrame(
        {
            "line_key": ["HeLa"],
            "gene_symbol": ["TP53"],
            "tpm": [12.3],
        }
    )

    samples = bundle_tables.build_samples_table(
        obs,
        bulk_proteomics=bulk,
        line_expression=line_expr,
    ).set_index("pmid")

    hela = samples.loc[1001]
    assert hela["host_species"] == "Homo sapiens"
    assert bool(hela["is_chimeric_mhc_host"]) is False
    assert hela["line_key"] == "HeLa"
    assert bool(hela["has_line_expression"]) is True
    assert bool(hela["has_bulk_proteomics"]) is True

    # HLA-A*02:01 in Mus musculus host -> chimeric MHC host + vital organ (Heart)
    tg_mouse = samples.loc[1002]
    assert tg_mouse["canonical_organ"] == "heart"
    assert bool(tg_mouse["is_vital_organ"]) is True
    assert tg_mouse["host_species"] == "Mus musculus"
    assert bool(tg_mouse["is_chimeric_mhc_host"]) is True
    assert bool(tg_mouse["has_bulk_proteomics"]) is False

    # Canis lupus familiaris host presenting Canis lupus MHC -> same species (not chimeric)
    dog = samples.loc[1003]
    assert dog["host_species"] == "Canis lupus familiaris"
    assert bool(dog["is_chimeric_mhc_host"]) is False


def test_build_observations_writes_sample_id_fk_and_context_loaders_work(
    tmp_path, monkeypatch, _isolated_curation_root
):
    from hitlist import supplement

    (_isolated_curation_root / "pmid_overrides.yaml").write_text("[]\n", encoding="utf-8")
    source = tmp_path / "iedb.csv"
    _write_synthetic_iedb(source)
    downloads.register("iedb", source)
    monkeypatch.setattr(supplement, "scan_supplementary", lambda **kw: pd.DataFrame())

    def empty_index(path):
        frame = pd.DataFrame()
        atomic_write_parquet(frame, path)
        return frame

    monkeypatch.setattr(
        builder, "build_bulk_proteomics", lambda **kw: empty_index(builder._bulk_proteomics_path())
    )
    monkeypatch.setattr(
        builder, "build_line_expression", lambda **kw: empty_index(builder._line_expression_path())
    )

    def tiny_mappings(**kwargs):
        path = mappings.mappings_path()
        frame = kwargs.get("obs_override")
        if frame is None:
            frame = pd.read_parquet(builder._observations_path())
        atomic_write_parquet(frame[["peptide"]], path)
        mappings.mappings_meta_path().write_text(
            json.dumps({"observations": mappings._obs_fingerprint()})
        )
        return path

    monkeypatch.setattr(mappings, "build_peptide_mappings", tiny_mappings)

    obs_path = builder.build_observations()
    bundle = obs_path.parent

    pf = pq.ParquetFile(obs_path)
    assert "sample_id" in pf.schema_arrow.names
    assert pa.types.is_dictionary(pf.schema_arrow.field("sample_id").type)

    raw_obs = pd.read_parquet(obs_path)
    samples = bundle_tables.load_samples_index(bundle=bundle)
    assert set(raw_obs["sample_id"].astype(str)).issubset(set(samples["sample_id"].astype(str)))
    for col in (
        *bundle_tables.SAMPLE_CONDITION_COLUMNS,
        *bundle_tables.SAMPLE_CONTEXT_EXTRA_COLUMNS,
    ):
        assert col in samples.columns

    # load_ms_observations_with_context attaches context cleanly with exact row count.
    with_ctx = observations.load_ms_observations_with_context(bundle=bundle)
    assert len(with_ctx) == len(raw_obs)
    assert "canonical_organ" in with_ctx.columns
    assert "condition_id" in with_ctx.columns
    assert "has_bulk_proteomics" in with_ctx.columns

    # load_ms_dataset(with_sample_context=True) joins context columns cleanly.
    ms_ds = ml_datasets.load_ms_dataset(bundle=bundle, mhc_class="I", with_sample_context=True)
    assert "sample_id" in ms_ds.columns
    assert "canonical_organ" in ms_ds.columns
    assert "condition_id" in ms_ds.columns


def test_attach_sample_context_handles_legacy_bundle_without_sample_id():
    legacy_obs = pd.DataFrame(
        {
            "pmid": [123456],
            "source": ["iedb"],
            "mhc_class": ["I"],
            "mhc_species": ["Homo sapiens"],
            "mhc_allele_set": ["HLA-A*02:01"],
            "cell_line_name": ["HeLa"],
            "cell_type": ["Carcinoma"],
            "source_tissue": ["Liver"],
            "disease": ["Cancer"],
            "attributed_sample_label": [""],
            "peptide": ["GILGFVFTL"],
        }
    )
    legacy_sid = bundle_tables.derive_sample_id(
        123456,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "HeLa",
        "Carcinoma",
        "Liver",
        "Cancer",
        "",
    )
    legacy_samples = pd.DataFrame(
        {
            "sample_id": [legacy_sid],
            "proteome_id": ["Homo sapiens"],
            "n_rows": [1],
        }
    )
    attached = bundle_tables.attach_sample_context(legacy_obs, samples=legacy_samples)
    assert len(attached) == 1
    assert attached["sample_id"].iloc[0] == legacy_sid
    assert attached["proteome_id"].iloc[0] == "Homo sapiens"
    assert int(attached["n_rows"].iloc[0]) == 1
