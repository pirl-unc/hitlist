"""Tests for #1128 Wave A: chimeric MHC stalk/B2M provenance & effector receptor families."""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest

from hitlist.export import _consensus_meta, generate_ms_samples_table
from hitlist.processing_assays import (
    ASSAY_EFFECTOR_RECEPTOR_FAMILY_VALUES,
    PROCESSING_ASSAY_COLUMNS,
    empty_processing_assays_frame,
    validate_processing_assays_frame,
)
from hitlist.processing_assays import (
    SCHEMA_VERSION as PROCESSING_ASSAYS_SCHEMA_VERSION,
)
from hitlist.species_contexts import (
    EFFECTOR_RECEPTOR_FAMILY_VALUES,
    SPECIES_CONTEXT_COLUMNS,
    classify_effector_receptor_family,
    generate_species_contexts_table,
    load_chimeric_mhc_constructs,
    load_species_contexts,
    resolve_mhc_construct_domains,
)
from hitlist.tcell_immunogenicity import (
    IMMUNOGENICITY_SCHEMA,
    verify_tcell_immunogenicity_bundle,
    write_tcell_immunogenicity_bundle,
)
from tests.test_tcell_immunogenicity_and_genotypes import _make_sources


def test_chimeric_mhc_constructs_registry_is_valid_and_complete():
    payload = load_chimeric_mhc_constructs()
    assert payload["schema_version"] == 1
    assert set(payload["effector_receptor_families"]) == set(EFFECTOR_RECEPTOR_FAMILY_VALUES)
    by_id = {entry["construct_id"]: entry for entry in payload["constructs"]}
    assert {
        "hhd",
        "aad",
        "hla_a2_kb",
        "hla_a11_kb",
        "hla_b7_kb",
        "hla_b7_db_monochain",
        "hla_b27_hu_b2m_tg_rat",
        "h2_t11d3",
        "h2_t23d3",
    } <= set(by_id)

    assert by_id["hhd"]["pmid"] == 9182675
    assert by_id["hhd"]["mhc_stalk_allele"] == "H2-Db"
    assert by_id["hhd"]["b2m_species"] == "Homo sapiens"

    assert by_id["aad"]["pmid"] == 8786307
    assert by_id["aad"]["mhc_stalk_allele"] == "H2-Dd"
    assert by_id["aad"]["b2m_species"] == "Mus musculus"

    assert by_id["hla_a2_kb"]["pmid"] == 1706750
    assert by_id["hla_a2_kb"]["mhc_stalk_allele"] == "H2-Kb"
    assert by_id["hla_a2_kb"]["b2m_species"] == "Mus musculus"


def test_resolve_mhc_construct_domains_covers_chimeric_native_and_ambiguous_hosts():
    hhd = resolve_mhc_construct_domains(
        host_name="Mus musculus HLA-A2/HHD",
        mhc_species="Homo sapiens",
        host_species="Mus musculus",
        mhc_class="I",
    )
    assert hhd.construct_id == "hhd"
    assert hhd.mhc_groove_species == "Homo sapiens"
    assert hhd.mhc_stalk_species == "Mus musculus"
    assert hhd.mhc_stalk_allele == "H2-Db"
    assert hhd.b2m_species == "Homo sapiens"
    assert hhd.is_chimeric_stalk is True

    # HHD-DR1 Class II must NOT inherit the Class I chimeric H2-Db stalk.
    hhd_class2 = resolve_mhc_construct_domains(
        host_name="Mus musculus HHD-DR1",
        mhc_species="Homo sapiens",
        host_species="Mus musculus",
        mhc_class="II",
    )
    assert hhd_class2.construct_id == ""
    assert hhd_class2.is_chimeric_stalk is False
    assert hhd_class2.mhc_stalk_species == ""
    assert hhd_class2.b2m_species == ""

    aad = resolve_mhc_construct_domains(
        host_name="Mus musculus AAD",
        mhc_species="Homo sapiens",
        host_species="Mus musculus",
        mhc_class="I",
    )
    assert aad.construct_id == "aad"
    assert aad.mhc_groove_species == "Homo sapiens"
    assert aad.mhc_stalk_species == "Mus musculus"
    assert aad.mhc_stalk_allele == "H2-Dd"
    assert aad.b2m_species == "Mus musculus"
    assert aad.is_chimeric_stalk is True

    a2_kb = resolve_mhc_construct_domains(
        host_name="Mus musculus HLA-A2.1/Kb Tg",
        mhc_species="Homo sapiens",
        host_species="Mus musculus",
        mhc_class="I",
    )
    assert a2_kb.construct_id == "hla_a2_kb"
    assert a2_kb.mhc_stalk_allele == "H2-Kb"
    assert a2_kb.b2m_species == "Mus musculus"
    assert a2_kb.is_chimeric_stalk is True

    # Native syngeneic Class I vs Class II.
    native_i = resolve_mhc_construct_domains(
        host_name="Homo sapiens",
        mhc_species="Homo sapiens",
        host_species="Homo sapiens",
        mhc_class="I",
    )
    assert native_i.mhc_groove_species == "Homo sapiens"
    assert native_i.mhc_stalk_species == "Homo sapiens"
    assert native_i.b2m_species == "Homo sapiens"
    assert native_i.is_chimeric_stalk is False

    native_ii = resolve_mhc_construct_domains(
        host_name="Homo sapiens",
        mhc_species="Homo sapiens",
        host_species="Homo sapiens",
        mhc_class="II",
    )
    assert native_ii.mhc_groove_species == "Homo sapiens"
    assert native_ii.mhc_stalk_species == "Homo sapiens"
    assert native_ii.b2m_species == ""

    # Unspecified generic HLA-A2 Tg mouse must stay honest (no guessed stalk/B2M).
    generic_tg = resolve_mhc_construct_domains(
        host_name="Mus musculus HLA-A2 Tg",
        mhc_species="Homo sapiens",
        host_species="Mus musculus",
        mhc_class="I",
    )
    assert generic_tg.construct_id == ""
    assert generic_tg.mhc_groove_species == "Homo sapiens"
    assert generic_tg.mhc_stalk_species == ""
    assert generic_tg.b2m_species == ""
    assert generic_tg.is_chimeric_stalk is False


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"effector_cell_name": "CD8+ T cell"}, "tcr_cd8"),
        ({"effector_cell_name": "CTL clone"}, "tcr_cd8"),
        ({"effector_cell_name": "CD4+ T lymphocyte"}, "tcr_cd4"),
        ({"effector_cell_name": "CD4-CD8- double-negative T cell"}, "tcr_dn"),
        ({"effector_cell_name": "MAIT cell"}, "tcr_dn"),
        ({"reported_mhc_name": "human-MR1"}, "tcr_dn"),
        ({"reported_mhc_name": "mouse-CD1d"}, "tcr_dn"),
        ({"effector_cell_name": "gamma-delta T cell"}, "tcr_gd"),
        ({"effector_cell_name": "Vgamma9Vdelta2 T cell"}, "tcr_gd"),
        (
            {"effector_cell_name": "NK cell", "response_measured": "CD94/NKG2A binding"},
            "nkg2a_cd94",
        ),
        ({"effector_cell_name": "NKG2C+ adaptive NK cell"}, "nkg2c_cd94"),
        ({"effector_cell_name": "KIR2DL3+ NK cell"}, "kir"),
        ({"assay_method": "LILRB1-Fc binding"}, "lilrb1"),
        ({"assay_method": "ILT4 tetramer staining"}, "lilrb2"),
        ({"effector_cell_name": "PBMC"}, "unknown"),
        ({}, "unknown"),
    ],
)
def test_classify_effector_receptor_family_controlled_enum(kwargs, expected):
    result = classify_effector_receptor_family(**kwargs)
    assert result == expected
    assert result in EFFECTOR_RECEPTOR_FAMILY_VALUES


def test_species_contexts_domain_and_receptor_fields_propagate_and_consensus():
    assert {
        "mhc_groove_species",
        "mhc_stalk_species",
        "mhc_stalk_allele",
        "b2m_species",
        "effector_receptor_family",
    } <= set(SPECIES_CONTEXT_COLUMNS)

    # Validates entire species_contexts.yaml against the extended schema.
    payload = load_species_contexts()
    assert payload["schema_version"] == 1

    samples = generate_ms_samples_table()
    t11 = samples[
        (samples.pmid == 24958902) & (samples.condition_id == "chen_2014_hela_mouse_h2_t23a_t11")
    ].iloc[0]
    assert t11.mhc_groove_species == "Mus musculus"
    assert t11.mhc_stalk_species == "Mus musculus"
    assert t11.mhc_stalk_allele == "H2-Db"
    assert t11.b2m_species == "Homo sapiens"

    liang = samples[
        (samples.pmid == 42402043)
        & (samples.condition_id == "liang_2026_hla_a2_tg_mouse_spleen_tgondii")
    ].iloc[0]
    assert liang.mhc_groove_species == "Homo sapiens"
    assert liang.mhc_stalk_species == ""
    assert liang.b2m_species == "Homo sapiens"

    b27_rat = samples[
        (samples.pmid == 28188227) & (samples.condition_id == "hla_b27_transgenic_rat_spleen_wt")
    ].iloc[0]
    assert b27_rat.mhc_groove_species == "Homo sapiens"
    assert b27_rat.mhc_stalk_species == "Homo sapiens"
    assert b27_rat.b2m_species == "Homo sapiens"

    contexts = generate_species_contexts_table()
    t2_2c = contexts[
        contexts.species_context_id == "tallquist_1996_human_t2_mouse_h2kbm3_transfectant"
    ].iloc[0]
    assert t2_2c.b2m_species == "Homo sapiens"
    assert t2_2c.effector_receptor_family == "tcr_cd8"

    # Consensus preserves shared domain/receptor axes and clears on disagreement.
    base = {
        "species_context_status": "resolved",
        "species_context_scope": "chimeric stalk",
        "species_context_reference": "PMID 8786307",
        "presenting_species": "Mus musculus",
        "in_vivo_host_species": "Mus musculus",
        "introduced_mhc_species": "Homo sapiens",
        "mhc_groove_species": "Homo sapiens",
        "mhc_stalk_species": "Mus musculus",
        "mhc_stalk_allele": "H2-Dd",
        "b2m_species": "Mus musculus",
        "effector_species": "Mus musculus",
        "effector_receptor_family": "tcr_cd8",
        "species_context_kind": "mhc_transgenic",
    }
    agreed = _consensus_meta(
        [
            ("", "", {**base, "species_context_id": "a1", "species_context_note": "n1"}),
            ("", "", {**base, "species_context_id": "a2", "species_context_note": "n2"}),
        ],
        list(SPECIES_CONTEXT_COLUMNS),
    )
    assert agreed["mhc_stalk_allele"] == "H2-Dd"
    assert agreed["b2m_species"] == "Mus musculus"
    assert agreed["effector_receptor_family"] == "tcr_cd8"

    disagreed = _consensus_meta(
        [
            ("", "", {**base, "species_context_id": "a1", "species_context_note": "n1"}),
            (
                "",
                "",
                {
                    **base,
                    "species_context_id": "a2",
                    "species_context_note": "n2",
                    "mhc_stalk_allele": "H2-Db",
                },
            ),
        ],
        list(SPECIES_CONTEXT_COLUMNS),
    )
    assert disagreed["mhc_stalk_species"] == "Mus musculus"
    assert disagreed["mhc_stalk_allele"] == ""


def test_tcell_immunogenicity_bundle_emits_chimeric_stalk_and_receptor_columns(tmp_path):
    iedb = [
        (
            "10",
            {
                "Host | Name": "Mus musculus AAD",
                "MHC Restriction | Name": "HLA-A*02:01",
                "MHC Restriction | Class": "I",
                "Effector Cell | Name": "CD8+ T cell",
            },
        ),
        (
            "11",
            {
                "Host | Name": "Mus musculus HLA-A2/HHD",
                "MHC Restriction | Name": "HLA-A*02:01",
                "MHC Restriction | Class": "I",
                "Effector Cell | Name": "splenocyte",
            },
        ),
        (
            "12",
            {
                "Host | Name": "Homo sapiens",
                "MHC Restriction | Name": "HLA-E*01:03",
                "MHC Restriction | Class": "non-classical",
                "Effector Cell | Name": "CD94/NKG2A+ NK cell",
            },
        ),
        (
            "13",
            {
                "Host | Name": "Homo sapiens",
                "MHC Restriction | Name": "HLA-A*02:01",
                "MHC Restriction | Class": "I",
                "Effector Cell | Name": "CD4-CD8- double-negative T cell",
            },
        ),
    ]
    paths = _make_sources(tmp_path, iedb, [])
    out = tmp_path / "immuno_1128"
    manifest = write_tcell_immunogenicity_bundle(out, **paths)
    assert manifest["n_chimeric_stalk_examples"] == 2
    assert manifest["effector_receptor_family_coverage"] == {
        "nkg2a_cd94": 1,
        "tcr_cd8": 1,
        "tcr_dn": 1,
        "unknown": 1,
    }
    assert verify_tcell_immunogenicity_bundle(out, catalog_path=paths["catalog_path"]) == manifest

    table = pq.read_table(out / "training.parquet")
    assert table.schema == IMMUNOGENICITY_SCHEMA
    rows = {r["source_assay_id"]: r for r in table.to_pylist()}

    assert rows["10"]["mhc_construct_id"] == "aad"
    assert rows["10"]["mhc_stalk_species"] == "Mus musculus"
    assert rows["10"]["mhc_stalk_allele"] == "H2-Dd"
    assert rows["10"]["b2m_species"] == "Mus musculus"
    assert rows["10"]["is_chimeric_stalk"] is True
    assert rows["10"]["effector_receptor_family"] == "tcr_cd8"

    assert rows["11"]["mhc_construct_id"] == "hhd"
    assert rows["11"]["mhc_stalk_allele"] == "H2-Db"
    assert rows["11"]["b2m_species"] == "Homo sapiens"
    assert rows["11"]["is_chimeric_stalk"] is True
    assert rows["11"]["effector_receptor_family"] == "unknown"

    assert rows["12"]["mhc_groove_species"] == "Homo sapiens"
    assert rows["12"]["is_chimeric_stalk"] is False
    assert rows["12"]["effector_receptor_family"] == "nkg2a_cd94"

    assert rows["13"]["effector_receptor_family"] == "tcr_dn"


def test_processing_assays_schema_v3_domain_and_receptor_validation():
    assert PROCESSING_ASSAYS_SCHEMA_VERSION >= 3
    for col in (
        "mhc_groove_species",
        "mhc_stalk_species",
        "mhc_stalk_allele",
        "b2m_species",
        "effector_species",
        "effector_receptor_family",
    ):
        assert col in PROCESSING_ASSAY_COLUMNS
    assert "" in ASSAY_EFFECTOR_RECEPTOR_FAMILY_VALUES
    assert set(EFFECTOR_RECEPTOR_FAMILY_VALUES) <= set(ASSAY_EFFECTOR_RECEPTOR_FAMILY_VALUES)

    df = empty_processing_assays_frame()
    validate_processing_assays_frame(df)
    df.loc[0, "assay_record_id"] = "test:1"
    df.loc[0, "processing_pathway"] = "purified_mhc_binding"
    df.loc[0, "included_processing_stages"] = "mhc_binding"
    df.loc[0, "excluded_processing_stages"] = "proteasome"
    df.loc[0, "mhc_construct"] = "soluble_recombinant"
    df.loc[0, "mhc_construct_architecture"] = "native_class1_heavy_b2m"
    df.loc[0, "extraction_method"] = "purified_in_vitro"
    df.loc[0, "perturbation_mode"] = "none"
    df.loc[0, "splice_type"] = "none"
    df.loc[0, "endpoint"] = "other"
    df.loc[0, "qualifier"] = "="
    df.loc[0, "value_status"] = "observed"
    df.loc[0, "quant_value"] = 1.0
    df.loc[0, "lod_basis"] = "not_applicable"
    df.loc[0, "ms1_resolution_tier"] = "non_ms"
    df.loc[0, "ms_id_evidence"] = "unreported"
    df.loc[0, "effector_receptor_family"] = "nkg2a_cd94"
    validate_processing_assays_frame(df)

    df.loc[0, "effector_receptor_family"] = "bogus_receptor"
    with pytest.raises(ValueError, match="Invalid effector_receptor_family"):
        validate_processing_assays_frame(df)
