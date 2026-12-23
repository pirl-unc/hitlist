"""Independent primary-literature species-context curation."""

from hitlist.curation import load_pmid_overrides
from hitlist.export import _consensus_meta, generate_ms_samples_table
from hitlist.species_contexts import (
    ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS,
    SPECIES_CONTEXT_COLUMNS,
    generate_species_contexts_table,
    load_species_contexts,
)
from tests.test_curation_sanity_pass import _export

OPTI_PDX_STATEMENT = (
    "The epitope was detected in a patient-derived xenograft cell line that had been treated "
    "with IFN-\N{GREEK SMALL LETTER GAMMA} to up-regulate HLA class I expression. The epitope "
    "was also present in untreated cells, but greater numbers of cells were needed to detect "
    "the epitope in the absence of IFN-\N{GREEK SMALL LETTER GAMMA}."
)
OPTI_BIOPSY_STATEMENTS = (
    "The epitope was eluted from a tumor tissue sample obtained from a patient with liposarcoma.",
    "The epitope was eluted from a tumor tissue sample obtained from a patient with "
    "osteosarcoma and lung metastasis.",
    "The epitope was eluted from a tumor tissue sample obtained from a patient with small "
    "intestine carcinoma.",
)


def test_review_manifest_records_coverage_and_explicit_queue():
    payload = load_species_contexts()
    inventory = payload["inventory"]
    assert inventory["corpus"] == "ci-corpus-v2"
    assert inventory["n_reviewed_pmids"] == 65
    assert inventory["n_reviewed_flagged_rows"] == 95442
    assert inventory["n_flagged_rows"] == 96838
    assert inventory["reviewed_flagged_fraction"] == "0.9856"
    assert inventory["n_review_queue_pmids"] == 171
    assert inventory["n_missing_pmid_flagged_rows"] == 423
    assert set(inventory["reviewed_pmids"]).isdisjoint(inventory["review_queue_pmids"])


def test_complete_registry_includes_unattached_and_unresolved_reviews():
    contexts = generate_species_contexts_table()
    assert contexts.pmid.nunique() == 65
    # This review is useful before observation attribution exists: the audit
    # table carries it, while an empty condition_ids prevents PMID broadcast.
    equine = contexts[contexts.species_context_id == "mouse_p815_expressing_equine_mhc"].iloc[0]
    assert equine.condition_ids == ""
    assert equine.presenting_species == "Mus musculus"
    assert equine.introduced_mhc_species == "Equus caballus"
    assert equine.species_context_status == "partial"
    # A reviewed candidate is not promoted to supported foreign material.
    murine_mhcii = contexts[contexts.pmid == 26495903].iloc[0]
    assert murine_mhcii.reviewed_candidate_species == "Bos taurus"
    assert murine_mhcii.supported_foreign_species == ""


def test_exact_condition_links_attach_context_without_pmid_broadcast():
    samples = generate_ms_samples_table()
    assert set(SPECIES_CONTEXT_COLUMNS) <= set(samples.columns)

    mamu = samples[
        (samples.pmid == 26811146) & (samples.condition_id == "cell_line_expressing_mamu_b_008_01")
    ].iloc[0]
    assert mamu.species == "Homo sapiens"
    assert mamu.presenting_species == "Homo sapiens"
    assert mamu.introduced_mhc_species == "Macaca mulatta"
    assert mamu.species_context_kind == "mhc_transfectant"

    # PMID 29393594 has two independently established systems. The curated
    # sample records carry their own evidence even though the deposited rows
    # cannot yet be mapped to one system or the other.
    mixed = samples[samples.pmid == 29393594].set_index("condition_id")
    assert len(mixed) == 2
    assert set(mixed.condition_mhc_context) == {"mhc_transfectant", "mhc_transgenic"}
    assert mixed.loc["human_cells_expressing_hla_b27", "presenting_species"] == "Homo sapiens"
    assert (
        mixed.loc["hla_b27_transgenic_rat_spleens_lys_p2", "presenting_species"]
        == "Rattus norvegicus"
    )
    assert (
        mixed.loc["hla_b27_transgenic_rat_spleens_lys_p2", "introduced_mhc_species"]
        == "Homo sapiens"
    )


def test_xenograft_at_harvest_and_xenograft_lineage_are_distinct():
    samples = generate_ms_samples_table()
    actual = samples[
        (samples.pmid == 32502341) & (samples.condition_id == "b_all_10h080_xenograft")
    ].iloc[0]
    assert actual.presenting_species == "Homo sapiens"
    assert actual.in_vivo_host_species == "Mus musculus"
    assert actual.lineage_host_species == ""
    assert actual.species_context_kind == "xenograft"

    derived = samples[
        (samples.pmid == 39111711) & (samples.condition_id == "pdx_derived_cell_line_ifn_gamma")
    ].iloc[0]
    assert derived.presenting_species == "Homo sapiens"
    assert derived.in_vivo_host_species == ""
    assert derived.lineage_host_species == "Mus musculus"
    assert derived.species_context_kind == "xenograft_derived_culture"
    assert derived.condition_material == "cultured"
    assert derived.condition_cytokines == "IFNG"
    assert "PMC11405902" in derived.species_context_reference
    assert (
        "supporting (PDX-derived cell line origin): PMID 28123878"
        in derived.species_context_reference
    )
    assert "PMC5215250" in derived.species_context_reference

    biopsies = samples[
        (samples.pmid == 39111711) & (samples.condition_id == "patient_tumor_biopsies")
    ].iloc[0]
    assert biopsies.condition_material == "frozen"
    assert biopsies.lineage_host_species == ""


def test_literature_context_reaches_an_exactly_attributed_observation(monkeypatch):
    result = _export(
        monkeypatch,
        [
            {
                "pmid": 39111711,
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*02:01",
                "assay_comments": OPTI_BIOPSY_STATEMENTS[0],
            }
        ],
    ).iloc[0]
    assert result.condition_id == "patient_tumor_biopsies"
    assert result.sample_attribution == "elution_conditions"
    assert result.species_context_id == "native_human_tumor_biopsies"
    assert result.presenting_species == "Homo sapiens"
    assert result.lineage_host_species == ""


def test_deposited_pdx_statement_preserves_both_reported_culture_arms(monkeypatch):
    result = _export(
        monkeypatch,
        [
            {
                "pmid": 39111711,
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*02:01",
                "assay_comments": OPTI_PDX_STATEMENT,
            }
        ],
    ).iloc[0]
    assert result.condition_id == ""
    assert result.sample_attribution == "pmid_ambiguous"
    assert result.arm_resolution == "multi_arm_evidence"
    assert result.species_context_id == ""
    assert result.presenting_species == "Homo sapiens"
    assert result.lineage_host_species == "Mus musculus"


def test_every_deposited_opti_prm_statement_has_an_exact_arm_mapping():
    mapping = load_pmid_overrides()[39111711]["elution_condition_ids"]
    assert mapping == {
        OPTI_PDX_STATEMENT: [
            "pdx_derived_cell_line_ifn_gamma",
            "pdx_derived_cell_line_untreated",
        ],
        **{statement: ["patient_tumor_biopsies"] for statement in OPTI_BIOPSY_STATEMENTS},
    }


def test_unmapped_mixed_study_does_not_broadcast_an_arm_context(monkeypatch):
    result = _export(
        monkeypatch,
        [
            {
                "pmid": 29393594,
                "mhc_class": "I",
                "mhc_restriction": "HLA-B*27:05",
                "host_organism": "Rattus norvegicus",
                "source_species": "Rattus norvegicus",
            }
        ],
    ).iloc[0]
    assert result.sample_attribution == "pmid_ambiguous"
    assert result.species_context_id == ""
    assert result.presenting_species == ""
    # Both reviewed arms use a human HLA-B27 molecule, so that shared fact is
    # safe even though the presenting system and record identity are not.
    assert result.introduced_mhc_species == "Homo sapiens"


def test_ambiguous_consensus_clears_review_identity_but_keeps_shared_axes():
    common = {
        "species_context_status": "resolved",
        "species_context_scope": "arm-specific scope",
        "species_context_reference": "doi:10/example, Methods",
        "presenting_species": "Homo sapiens",
        "introduced_mhc_species": "Canis lupus familiaris",
        "species_context_kind": "mhc_transfectant",
    }
    candidates = [
        ("", "", {**common, "species_context_id": "one", "species_context_note": "one"}),
        ("", "", {**common, "species_context_id": "two", "species_context_note": "two"}),
    ]
    result = _consensus_meta(candidates, list(SPECIES_CONTEXT_COLUMNS))
    for column in ARM_SPECIFIC_SPECIES_CONTEXT_COLUMNS:
        assert result[column] == ""
    assert result["presenting_species"] == "Homo sapiens"
    assert result["introduced_mhc_species"] == "Canis lupus familiaris"


def test_packaged_condition_links_are_validated_with_pmid_curation():
    # The curation loader performs the cross-registry validation after every
    # condition_id is known. Reaching this assertion proves all records and
    # every linked arm passed both schema guards.
    assert 39111711 in load_pmid_overrides()
    assert 42402043 in load_pmid_overrides()


def test_liang_2026_hla_tg_mouse_context_and_four_axis_schema():
    """#46: PMID 42402043 links cleanly and effector_species / mhc_donor_individual
    are first-class schema columns with consensus preservation."""
    assert {"effector_species", "mhc_donor_individual"} <= set(SPECIES_CONTEXT_COLUMNS)

    samples = generate_ms_samples_table()
    liang = samples[
        (samples.pmid == 42402043)
        & (samples.condition_id == "liang_2026_hla_a2_tg_mouse_spleen_tgondii")
    ].iloc[0]
    assert liang.species_context_kind == "mhc_transgenic"
    assert liang.presenting_species == "Mus musculus"
    assert liang.in_vivo_host_species == "Mus musculus"
    assert liang.introduced_mhc_species == "Homo sapiens"
    assert liang.effector_species == ""
    assert liang.mhc_donor_individual == ""

    # Consensus keeps shared effector_species / mhc_donor_individual and clears
    # them when candidate arms disagree.
    base = {
        "species_context_status": "resolved",
        "species_context_scope": "adoptive TCR xenograft",
        "species_context_reference": "doi:10/example",
        "presenting_species": "Canis lupus familiaris",
        "in_vivo_host_species": "Mus musculus",
        "introduced_mhc_species": "Homo sapiens",
        "effector_species": "Homo sapiens",
        "mhc_donor_individual": "donor_hla_01",
        "species_context_kind": "mhc_transfectant;xenograft",
    }
    same = _consensus_meta(
        [
            ("", "", {**base, "species_context_id": "arm1", "species_context_note": "n1"}),
            ("", "", {**base, "species_context_id": "arm2", "species_context_note": "n2"}),
        ],
        list(SPECIES_CONTEXT_COLUMNS),
    )
    assert same["effector_species"] == "Homo sapiens"
    assert same["mhc_donor_individual"] == "donor_hla_01"

    disagree = _consensus_meta(
        [
            ("", "", {**base, "species_context_id": "arm1", "species_context_note": "n1"}),
            (
                "",
                "",
                {
                    **base,
                    "species_context_id": "arm2",
                    "species_context_note": "n2",
                    "mhc_donor_individual": "donor_hla_02",
                },
            ),
        ],
        list(SPECIES_CONTEXT_COLUMNS),
    )
    assert disagree["effector_species"] == "Homo sapiens"
    assert disagree["mhc_donor_individual"] == ""


def test_wave8_chimeric_queue_links_and_axes():
    """#46: newly reviewed warn chimeric PMIDs link to their curated sample arms."""
    samples = generate_ms_samples_table()

    rinm5f = samples[
        (samples.pmid == 15240697) & (samples.condition_id == "muntasell_2004_rinm5f_hla_dr0401")
    ].iloc[0]
    assert rinm5f.species_context_kind == "mhc_transfectant"
    assert rinm5f.presenting_species == "Rattus norvegicus"
    assert rinm5f.introduced_mhc_species == "Homo sapiens"
    assert "10.4049/jimmunol.173.2.1085" in rinm5f.species_context_reference
    assert "10.4049/jimmunol.173.2.1081" not in rinm5f.species_context_reference

    dq8 = samples[
        (samples.pmid == 16075062) & (samples.condition_id == "suri_2005_nod_hla_dq8_tg_hybridoma")
    ].iloc[0]
    assert dq8.species_context_kind == "mhc_transgenic"
    assert dq8.presenting_species == "Mus musculus"
    assert dq8.introduced_mhc_species == "Homo sapiens"
    assert "PMC1180544" in dq8.species_context_reference
    assert "PMC1242191" not in dq8.species_context_reference

    hela_kb = samples[
        (samples.pmid == 32531997) & (samples.condition_id == "muller_2020_hela_kb_orfv")
    ].iloc[0]
    assert hela_kb.species_context_kind == "mhc_transfectant"
    assert hela_kb.presenting_species == "Homo sapiens"
    assert hela_kb.introduced_mhc_species == "Mus musculus"

    hel = samples[
        (samples.pmid == 41991935) & (samples.condition_id == "pmid_41991935_lk35_2_hel_pulse")
    ].iloc[0]
    assert hel.species_context_kind == "exogenous_antigen"
    assert hel.presenting_species == "Mus musculus"
    assert hel.supported_foreign_species == "Gallus gallus"

    jesthom = samples[
        (samples.pmid == 42155283) & (samples.condition_id == "li_2026_jesthom_ebv_lcl")
    ].iloc[0]
    assert jesthom.species_context_kind == "culture_supplement"
    assert jesthom.supported_foreign_species == "Bos taurus"

    pbmc = samples[(samples.pmid == 42155283) & (samples.condition_id == "li_2026_ms_pbmc")].iloc[0]
    assert pbmc.species_context_kind == "native"
    assert pbmc.in_vivo_host_species == "Homo sapiens"


def test_nonclassical_chimeric_transfectants_and_curated_arms():
    """#8 & #46: newly curated non-classical peptide MS cohorts and promoted chimeric reviews."""
    overrides = load_pmid_overrides()
    samples = generate_ms_samples_table()

    for pmid in (24958902, 40347012, 10657640, 12734347, 16034073):
        assert pmid in overrides
        assert overrides[pmid]["arm_resolution"] == "resolved"
        arms = overrides[pmid]["ms_samples"]
        assert len(arms) == 1
        assert arms[0]["mhc_class"] == "non-classical"

    davies = samples[
        (samples.pmid == 12734347) & (samples.condition_id == "davies_2003_c1r_mouse_qa1b")
    ].iloc[0]
    assert davies.species_context_kind == "mhc_transfectant"
    assert davies.presenting_species == "Homo sapiens"
    assert davies.introduced_mhc_species == "Mus musculus"

    chen = samples[
        (samples.pmid == 24958902) & (samples.condition_id == "chen_2014_hela_mouse_h2_t23a_t11")
    ].iloc[0]
    assert chen.species_context_kind == "mhc_transfectant"
    assert chen.presenting_species == "Homo sapiens"
    assert chen.introduced_mhc_species == "Mus musculus"


def test_ms_chimeric_queue_completion_46():
    """#46: all live MS chimeric queue and unreviewed PMIDs have primary-source contexts."""
    samples = generate_ms_samples_table()
    contexts = generate_species_contexts_table()

    # Cross-species BoLA-DRB3 transfected into murine L cells (PMID 12648094)
    sharif = samples[
        (samples.pmid == 12648094) & (samples.condition_id == "sharif_2003_bola_drb3_12_01")
    ].iloc[0]
    assert sharif.presenting_species == "Mus musculus"
    assert sharif.introduced_mhc_species == "Bos taurus"
    assert sharif.supported_foreign_species == "Bos taurus"
    assert sharif.species_context_kind == "culture_supplement;mhc_transfectant"

    # Three-axis chimeric T2-Kbm3 probed by murine 2C T cells (PMID 9064319)
    t2_kbm3 = contexts[
        contexts.species_context_id == "tallquist_1996_human_t2_mouse_h2kbm3_transfectant"
    ].iloc[0]
    assert t2_kbm3.presenting_species == "Homo sapiens"
    assert t2_kbm3.introduced_mhc_species == "Mus musculus"
    assert t2_kbm3.effector_species == "Mus musculus"
    assert t2_kbm3.species_context_kind == "mhc_transfectant"

    # Mouse RMA-S / HLA-A2-Tg transfectant+transgenic with murine CTL effectors (PMID 22031944)
    rmas = contexts[
        contexts.species_context_id == "lorente_2012_mouse_rmas_hla_transfectant_vacv"
    ].iloc[0]
    assert rmas.presenting_species == "Mus musculus"
    assert rmas.introduced_mhc_species == "Homo sapiens"
    assert rmas.effector_species == "Mus musculus"

    # Bovine PBMC pulsed with exogenous chicken OVA vs native Theileria arms (PMID 33789985)
    ova = samples[
        (samples.pmid == 33789985) & (samples.condition_id == "fisch_2021_pbmc_ova")
    ].iloc[0]
    assert ova.presenting_species == "Bos taurus"
    assert ova.supported_foreign_species == "Gallus gallus"
    assert ova.species_context_kind == "exogenous_antigen;native"

    theileria = samples[
        (samples.pmid == 33789985) & (samples.condition_id == "fisch_2021_2123tp")
    ].iloc[0]
    assert theileria.presenting_species == "Bos taurus"
    assert theileria.supported_foreign_species == ""
    assert theileria.species_context_kind == "native"

    # Cell-free human HLA-DR1 + HLA-DM with exogenous bovine CII (PMID 21037588)
    hartman = samples[
        (samples.pmid == 21037588) & (samples.condition_id == "hartman_2010_cell_free_dr1_dm_plus")
    ].iloc[0]
    assert hartman.presenting_species == ""
    assert hartman.supported_foreign_species == "Bos taurus"
    assert hartman.species_context_kind == "exogenous_antigen"
