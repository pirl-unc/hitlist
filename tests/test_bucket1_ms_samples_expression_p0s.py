"""Regression tests for Wave 12 Bucket 1 PR C (#1246, #1189, #1262, #1232, #1239)."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import bundle_tables, schema_conventions, training_corpus
from hitlist.curation import classify_ms_row
from hitlist.line_expression import resolve_sample_expression_anchor

# ── #1246: source-flag inversions on mixed cohorts ──────────────────────────


def test_1246_neidert_29557506_separates_gbm_gsc_and_benign_cns():
    """Primary GBM tumors and established GSC lines must never be tagged healthy (#1246)."""
    # IEDB assay 8437535-style primary GBM tumor
    gbm = classify_ms_row(
        "Occurrence of cancer",
        "glioblastoma",
        "Direct Ex Vivo",
        "central nervous system (CNS)",
        "cell found in tissue",
        pmid=29557506,
        antigen_processing_comments="Peptides were eluted from primary tumor sample(s) GBM ZH442, from a patient with glioblastoma.",
    )
    assert gbm["src_cancer"] is True
    assert gbm["src_ex_vivo"] is True
    assert gbm["src_cell_line"] is False
    assert gbm["src_healthy_tissue"] is False

    # IEDB assay 8464457-style established GSC cell line
    gsc = classify_ms_row(
        "Occurrence of cancer",
        "glioblastoma",
        "Cell Line / Clone",
        "central nervous system (CNS)",
        "stem cell",
        pmid=29557506,
        antigen_processing_comments="Peptides were eluted from established Glioblastoma Stem Cell (GSC) line(s) GS-2.",
    )
    assert gsc["src_cancer"] is True
    assert gsc["src_cell_line"] is True
    assert gsc["src_ex_vivo"] is False
    assert gsc["src_healthy_tissue"] is False

    # Benign autopsy CNS remains healthy
    benign_cns = classify_ms_row(
        "No immunization",
        "healthy",
        "Direct Ex Vivo",
        "central nervous system (CNS)",
        "cell found in tissue",
        pmid=29557506,
        antigen_processing_comments="Peptides were eluted from tissues obtained from healthy subject(s) brain 01.",
    )
    assert benign_cns["src_healthy_tissue"] is True
    assert benign_cns["src_cancer"] is False
    assert benign_cns["src_cell_line"] is False

    # Fallback without comments still protects glioblastoma from healthy rule
    gbm_no_comment = classify_ms_row(
        "Occurrence of cancer",
        "glioblastoma",
        "Direct Ex Vivo",
        "central nervous system (CNS)",
        "cell found in tissue",
        pmid=29557506,
    )
    assert gbm_no_comment["src_cancer"] is True
    assert gbm_no_comment["src_healthy_tissue"] is False


def test_1246_fortier_18299400_separates_normal_thymocytes_from_el4():
    """Normal C57BL/6 thymocytes must not be marked src_cancer=True (#1246)."""
    # IEDB assay 2485676-style normal mouse thymocytes
    thymocytes = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        "thymus",
        "thymocyte",
        pmid=18299400,
    )
    assert thymocytes["src_cancer"] is False
    assert thymocytes["src_cell_line"] is False
    assert thymocytes["src_ex_vivo"] is True
    assert thymocytes["src_healthy_thymus"] is True

    # EL4 murine thymoma remains malignant cell line
    el4 = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        "lymphoid",
        "EL4 cell (T cell)",
        pmid=18299400,
    )
    assert el4["src_cancer"] is True
    assert el4["src_cell_line"] is True
    assert el4["src_ex_vivo"] is False
    assert el4["src_healthy_thymus"] is False


def test_1246_nicholas_35051231_separates_cell_lines_modcs_and_surgical_lung():
    """THP-1, A-549, and donor P4 moDCs must not be marked src_adjacent_to_tumor (#1246)."""
    thp1 = classify_ms_row(
        "Occurrence of cancer",
        "acute monocytic leukemia",
        "Cell Line / Clone",
        "blood",
        "THP-1 cell (monocyte)",
        pmid=35051231,
    )
    assert thp1["src_cancer"] is True
    assert thp1["src_cell_line"] is True
    assert thp1["src_adjacent_to_tumor"] is False

    a549 = classify_ms_row(
        "Occurrence of cancer",
        "lung adenocarcinoma",
        "Cell Line / Clone",
        "lung",
        "A-549 cell (epithelial cell)",
        pmid=35051231,
    )
    assert a549["src_cancer"] is True
    assert a549["src_cell_line"] is True
    assert a549["src_adjacent_to_tumor"] is False

    modc = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        "blood",
        "dendritic cell",
        pmid=35051231,
    )
    assert modc["src_activated_apc"] is True
    assert modc["src_adjacent_to_tumor"] is False
    assert modc["src_cancer"] is False

    lung = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        "lung",
        "cell found in tissue",
        pmid=35051231,
    )
    assert lung["src_adjacent_to_tumor"] is True
    assert lung["src_cell_line"] is False
    assert lung["src_ex_vivo"] is True


def test_1246_chong_32157095_clears_bogus_cell_line_on_primary_lung_tissue():
    """C3N-02289 matched normal & primary lung tumors must not carry src_cell_line=True (#1246)."""
    # IEDB assay 18650879-style matched normal lung erroneously tagged Cell Line / Clone
    adj_lung = classify_ms_row(
        "No immunization",
        "healthy",
        "Cell Line / Clone",
        "lung",
        "cell found in tissue",
        pmid=32157095,
    )
    assert adj_lung["src_adjacent_to_tumor"] is True
    assert adj_lung["src_cell_line"] is False
    assert adj_lung["src_ex_vivo"] is True
    assert adj_lung["src_cancer"] is False
    assert adj_lung["cell_line_name"] == ""

    # Primary lung SCC erroneously tagged Cell Line / Clone in IEDB
    scc_iedb = classify_ms_row(
        "Occurrence of cancer",
        "lung squamous cell carcinoma",
        "Cell Line / Clone",
        "lung",
        "cell found in tissue",
        pmid=32157095,
    )
    assert scc_iedb["src_cancer"] is True
    assert scc_iedb["src_cell_line"] is False
    assert scc_iedb["src_ex_vivo"] is True
    assert scc_iedb["cell_line_name"] == ""

    # Supplement primary lung SCC / adenocarcinoma with blank Process Type
    for dis in ("Lung squamous cell carcinoma", "Lung adenocarcinoma"):
        supp_tumor = classify_ms_row(
            "No immunization",
            dis,
            "Direct Ex Vivo",
            "Lung",
            "",
            pmid=32157095,
        )
        assert supp_tumor["src_cancer"] is True
        assert supp_tumor["src_ex_vivo"] is True
        assert supp_tumor["src_cell_line"] is False

    # Melanoma cell lines remain cancer cell lines
    mel_line = classify_ms_row(
        "Occurrence of cancer",
        "melanoma",
        "Cell Line / Clone",
        "skin",
        "melanocyte",
        pmid=32157095,
    )
    assert mel_line["src_cancer"] is True
    assert mel_line["src_cell_line"] is True
    assert mel_line["src_ex_vivo"] is False


# ── #1189: null-PMID IEDB submissions must not collide on sample_id ─────────


def _base_obs_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "pmid": pd.NA,
        "source": "iedb",
        "reference_iri": "",
        "submission_id": "",
        "reference_title": "",
        "peptide": "SIINFEKL",
        "mhc_class": "I",
        "mhc_species": "Homo sapiens",
        "mhc_restriction": "HLA-A*02:01",
        "mhc_allele_set": "HLA-A*02:01",
        "mhc_allele_provenance": "exact_allele",
        "mhc_locus_set": "HLA-A",
        "serotypes": "HLA-A2",
        "cell_line_name": "B cell",
        "cell_type": "B-cell",
        "source_tissue": "blood",
        "disease": "",
        "attributed_sample_label": "",
        "host": "Homo sapiens",
        "source_organism": "Homo sapiens",
        "species": "Homo sapiens",
        "is_monoallelic": False,
        "has_ptm": False,
        "is_non_peptide_ligand": False,
        "is_potential_contaminant": False,
        "antigen_expression_mode": "unknown",
        "antigen_processing_comments": "",
        "assay_comments": "",
        "cell_name": "B cell",
        "culture_condition": "Cell Line / Clone",
        "process_type": "No immunization",
    }
    for flag in bundle_tables.SRC_FLAG_COLUMNS:
        row.setdefault(flag, False)
    row.update(overrides)
    return row


def test_1189_null_pmid_iedb_references_get_distinct_sample_ids_and_study_ids():
    """All 7 colliding null-PMID IEDB references must separate cleanly (#1189)."""
    rows = [
        # Collision group 1: B-cell / blood
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1022782",
            submission_id="1000493",
            reference_title="miRNA response elements study",
            peptide="GILGFVFTL",
        ),
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1027271",
            submission_id="1000565",
            reference_title="Genomic polymorphisms MHC-I study",
            peptide="NLVPMVATV",
        ),
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1028836",
            submission_id="1000668",
            reference_title="Non-canonical reading frames study",
            peptide="KLGGALQAK",
        ),
        # Collision group 2: HeLa / uterine cervix
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1026752",
            submission_id="1000519",
            reference_title="Ligand Elution of HLA-A WNV T cell Epitopes",
            cell_line_name="HeLa",
            cell_type="Epithelial cell",
            source_tissue="uterine cervix",
            peptide="ATWAENIQV",
        ),
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1026802",
            submission_id="1000530",
            reference_title="Discovering naturally processed antigenic determinants",
            cell_line_name="HeLa",
            cell_type="Epithelial cell",
            source_tissue="uterine cervix",
            peptide="SVGGVFTSV",
        ),
        # Collision group 3: murine B-cell / lymphoid
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1031895",
            submission_id="1000724",
            reference_title="NetH2pan study submission 1000724",
            mhc_species="Mus musculus",
            host="Mus musculus",
            mhc_restriction="H2-K*b",
            mhc_allele_set="H2-K*b",
            source_tissue="lymphoid",
            peptide="SIINFEKL",
        ),
        _base_obs_row(
            reference_iri="http://www.iedb.org/reference/1031706",
            submission_id="1000726",
            reference_title="NetH2pan study submission 1000726",
            mhc_species="Mus musculus",
            host="Mus musculus",
            mhc_restriction="H2-K*b",
            mhc_allele_set="H2-K*b",
            source_tissue="lymphoid",
            peptide="RGYVYQGL",
        ),
    ]
    obs = pd.DataFrame(rows)
    sids = bundle_tables.compute_sample_ids(obs, include_curated_conditions=False)
    assert sids.nunique() == 7
    assert all(sid.startswith("unpub:") for sid in sids)

    samples = bundle_tables.build_samples_table(obs, include_curated_conditions=False)
    assert len(samples) == 7
    assert samples["study_id"].nunique() == 7
    expected_studies = {
        "iedb_ref:1022782",
        "iedb_ref:1027271",
        "iedb_ref:1028836",
        "iedb_ref:1026752",
        "iedb_ref:1026802",
        "iedb_ref:1031895",
        "iedb_ref:1031706",
    }
    assert set(samples["study_id"]) == expected_studies
    assert samples["reference_title"].nunique() == 7


def test_1189_submission_id_fallback_and_pmid_stability():
    """Submission ID disambiguates when reference_iri is absent; PMID IDs stay byte-identical."""
    obs = pd.DataFrame(
        [
            _base_obs_row(reference_iri="", submission_id="1000493"),
            _base_obs_row(reference_iri="", submission_id="1000565"),
        ]
    )
    samples = bundle_tables.build_samples_table(obs, include_curated_conditions=False)
    assert len(samples) == 2
    assert set(samples["study_id"]) == {"iedb_submission:1000493", "iedb_submission:1000565"}

    # Existing PMID-bearing sample IDs must remain 100% invariant to reference_key
    base_sid = bundle_tables.derive_sample_id(
        29557506, "iedb", "I", "Homo sapiens", "HLA-A*02:01", "", "", "blood", "healthy", ""
    )
    with_ref = bundle_tables.derive_sample_id(
        29557506,
        "iedb",
        "I",
        "Homo sapiens",
        "HLA-A*02:01",
        "",
        "",
        "blood",
        "healthy",
        "",
        reference_key="iedb_ref:999999",
    )
    assert base_sid == with_ref


# ── #1262: order-invariant locus, serotype, and proteome aggregation ────────


def test_1262_build_samples_table_is_permutation_invariant_across_loci_and_proteomes():
    """Multi-locus and host+pathogen samples must produce identical rows under any row order (#1262)."""
    rows = [
        # PMID 41315082-style multi-locus sample (HLA-DQ + HLA-DR)
        _base_obs_row(
            pmid=41315082,
            mhc_class="II",
            mhc_restriction="HLA-DQ",
            mhc_allele_set="",
            mhc_locus_set="HLA-DQ",
            serotypes="HLA-DQ2",
            peptide="LQPFPQPQLPYPQPQ",
        ),
        _base_obs_row(
            pmid=41315082,
            mhc_class="II",
            mhc_restriction="HLA-DR",
            mhc_allele_set="",
            mhc_locus_set="HLA-DR",
            serotypes="HLA-DR4",
            peptide="PKYVKQNTLKLAT",
        ),
        # PMID 40684438-style multi-locus sample (HLA-DP + HLA-DR)
        _base_obs_row(
            pmid=40684438,
            mhc_class="II",
            mhc_restriction="HLA-DP",
            mhc_allele_set="",
            mhc_locus_set="HLA-DP",
            serotypes="HLA-DP4",
            peptide="AAKAAAAKAAAAK",
        ),
        _base_obs_row(
            pmid=40684438,
            mhc_class="II",
            mhc_restriction="HLA-DR",
            mhc_allele_set="",
            mhc_locus_set="HLA-DR",
            serotypes="HLA-DR1",
            peptide="VVKAAAAKAAAAK",
        ),
        # PMID 33731925-style host + bacterial pathogen sample (human host with bacterial peptides)
        _base_obs_row(
            pmid=33731925,
            mhc_class="I",
            host="Homo sapiens",
            mhc_species="Homo sapiens",
            source_organism="Mycobacterium tuberculosis",
            species="Mycobacterium tuberculosis",
            peptide="KLIANNTRV",
        ),
        _base_obs_row(
            pmid=33731925,
            mhc_class="I",
            host="Homo sapiens",
            mhc_species="Homo sapiens",
            source_organism="Mycobacterium tuberculosis",
            species="Mycobacterium tuberculosis",
            peptide="VLTDGNPPEV",
        ),
        _base_obs_row(
            pmid=33731925,
            mhc_class="I",
            host="Homo sapiens",
            mhc_species="Homo sapiens",
            source_organism="Homo sapiens",
            species="Homo sapiens",
            peptide="GILGFVFTL",
        ),
    ]
    df_fwd = pd.DataFrame(rows)
    df_rev = df_fwd.iloc[::-1].reset_index(drop=True)
    df_shuf = df_fwd.iloc[[1, 4, 3, 6, 0, 5, 2]].reset_index(drop=True)

    s_fwd = bundle_tables.build_samples_table(df_fwd, include_curated_conditions=False)
    s_rev = bundle_tables.build_samples_table(df_rev, include_curated_conditions=False)
    s_shuf = bundle_tables.build_samples_table(df_shuf, include_curated_conditions=False)

    pd.testing.assert_frame_equal(s_fwd, s_rev)
    pd.testing.assert_frame_equal(s_fwd, s_shuf)

    by_pmid = s_fwd.set_index("pmid")
    assert by_pmid.loc[41315082, "mhc_locus_set"] == "HLA-DQ;HLA-DR"
    assert by_pmid.loc[40684438, "mhc_locus_set"] == "HLA-DP;HLA-DR"
    # Even with 2 bacterial rows vs 1 human row, host_species=Homo sapiens resolves host proteome
    assert by_pmid.loc[33731925, "proteome_id"] == "Homo sapiens"


# ── #1232: comparator/group sample_label must not hijack exact cell_name ────


@pytest.mark.parametrize(
    ("pmid", "cell_name", "sample_label", "forbidden_key"),
    [
        (
            34391887,
            "PC-9 cell (epithelial cell)",
            "EGFR-mutant lung adenocarcinoma cell lines (PC-9, NCI-H1975, RA007)",
            "NCIH1975",
        ),
        (
            34391887,
            "epithelial cell",
            "EGFR-mutant lung adenocarcinoma cell lines (PC-9, NCI-H1975, RA007)",
            "NCIH1975",
        ),
        (33141586, "JY", "monocytic leukemia cell line (likely THP-1)", "THP1"),
        (26154972, "JY", "multiple cell lines (JY, Jurkat, C1R transfectants)", "JURKAT"),
        (26154972, "C1R", "multiple cell lines (JY, Jurkat, C1R transfectants)", "JURKAT"),
        (
            27543614,
            "dendritic cell",
            "MUTZ3 dendritic cells and THP1 macrophages (HLA-I)",
            "THP1",
        ),
        (38117652, "A549", "SARS-CoV-2 infected HEK293 and A549 cells (HLA class II)", "HEK293"),
        (38691588, "U-937", "THP-1 / U-937 monocyte lines (HLA-E)", "THP1"),
        (
            29314611,
            "lymphoblast",
            "MAVER-1 / DOHH2 lymphoblastoid cell lines (class II)",
            "MAVER1",
        ),
        (
            35051231,
            "Dendritic cell",
            "moDC cross-presentation — Wisconsin-infected A549 feeders",
            "A549",
        ),
    ],
)
def test_1232_group_or_comparator_label_cannot_hijack_tier1_profile(
    pmid: int,
    cell_name: str,
    sample_label: str,
    forbidden_key: str,
):
    anchor = resolve_sample_expression_anchor(
        sample_label,
        cell_name=cell_name,
        pmid=pmid,
    )
    assert anchor.expression_key != forbidden_key


def test_1232_same_line_derivative_and_engineering_safeguards_preserved():
    """Exact cell_name still allows derivative refinement on the SAME line and retains Tier-2 demotion."""
    # C1R + C1R-HLA-B*27:02 share reference line C1R -> derivative C1R-HLA -> Tier 2 parent C1R
    c1r_tx = resolve_sample_expression_anchor("C1R-HLA-B*27:02", cell_name="C1R")
    assert c1r_tx.expression_key == "C1R"
    assert c1r_tx.expression_match_tier == 2
    assert c1r_tx.expression_parent_key == "C1R"

    # JY vs THP-1 comparator: JY resolves via EBV-LCL anchor (never THP1)
    jy = resolve_sample_expression_anchor(
        "monocytic leukemia cell line (likely THP-1)",
        cell_name="JY",
        pmid=33141586,
    )
    assert jy.expression_key in {"JY", "GM12878"}
    assert jy.expression_key != "THP1"

    # Disjunctive MAVER-1 / DOHH2 falls back to tissue proxy (Tier 5) or unresolved (Tier 6), never Tier 1
    maver_dohh = resolve_sample_expression_anchor(
        "MAVER-1 / DOHH2 lymphoblastoid cell lines (class II)",
        cell_name="lymphoblast",
        pmid=29314611,
        lineage_tissue="lymphoid",
    )
    assert maver_dohh.expression_match_tier >= 5
    assert maver_dohh.expression_key != "MAVER1"

    # Uninformative tissue sentinel ("other") must fall through to Tier 6, never a bogus Tier 5 "other"
    mutz3_other = resolve_sample_expression_anchor(
        "MUTZ3 dendritic cells and THP1 macrophages (HLA-I)",
        cell_name="dendritic cell",
        pmid=27543614,
        lineage_tissue="other",
    )
    assert mutz3_other.expression_match_tier == 6
    assert mutz3_other.expression_key == ""
    assert mutz3_other.expression_backend == "none"


# ── #1239: quantitative_ms vs samples expression alignment & cross-species ──


def test_1239_nonhuman_species_get_no_human_expression_proxy():
    """Bos taurus (Nielsen 29115832) and Sus scrofa (Mötz 36146698) must get Tier 6 / none (#1239)."""
    obs = pd.DataFrame(
        [
            _base_obs_row(
                pmid=29115832,
                mhc_species="Bos taurus",
                host="Bos taurus",
                source_organism="Bos taurus",
                species="Bos taurus",
                mhc_restriction="BoLA-1*023:01",
                mhc_allele_set="BoLA-1*023:01",
                cell_line_name="Lymphoblast",
                cell_type="Lymphoblast",
                source_tissue="blood",
            ),
            _base_obs_row(
                pmid=36146698,
                mhc_species="Sus scrofa",
                host="Sus scrofa",
                source_organism="Sus scrofa",
                species="Sus scrofa",
                mhc_restriction="SLA-1*04:01",
                mhc_allele_set="SLA-1*04:01",
                cell_line_name="Alveolar macrophage",
                cell_type="Macrophage",
                source_tissue="lung",
            ),
        ]
    )
    samples = bundle_tables.build_samples_table(obs, include_curated_conditions=False)
    assert "expression_match_tier" in samples.columns
    assert "expression_parent_key" in samples.columns
    assert (samples["line_key"] == "").all()
    assert (samples["expression_match_tier"] == 6).all()
    assert (samples["expression_backend"] == "none").all()

    qms = pd.DataFrame(
        {
            "ms_sample_id": samples["sample_id"].tolist(),
            "pmid": [29115832, 36146698],
            "cell_line_name": ["Lymphoblast", "Alveolar macrophage"],
            "mhc_species": ["Bos taurus", "Sus scrofa"],
            "source_tissue": ["blood", "lung"],
        }
    )
    enriched = training_corpus._enrich_quantitative_ms_expression_anchors(qms, samples_df=samples)
    assert (enriched["line_key"] == "").all()
    assert (enriched["expression_match_tier"] == 6).all()
    assert (enriched["expression_backend"] == "none").all()

    # Unlinked non-human quantitative MS rows are also gated off human proxies
    qms_unlinked = qms.assign(ms_sample_id="")
    enriched_unlinked = training_corpus._enrich_quantitative_ms_expression_anchors(qms_unlinked)
    assert (enriched_unlinked["line_key"] == "").all()
    assert (enriched_unlinked["expression_match_tier"] == 6).all()
    assert (enriched_unlinked["expression_backend"] == "none").all()


def test_1239_chong_cm467_shapiro_wt_and_meurer_engineered_align_across_tables():
    """Linked quantitative_ms and samples agree on CM467, Shapiro WT, and Meurer engineered HeLa (#1239)."""
    # 1. Chong 2018 CM467: attributed_sample_label carries CM467 while sample_label is blank
    obs_cm467 = pd.DataFrame(
        [
            _base_obs_row(
                pmid=29242379,
                cell_line_name="B cell",
                cell_type="B-cell",
                source_tissue="blood",
                attributed_sample_label="CM467",
            )
        ]
    )
    samples_cm467 = bundle_tables.build_samples_table(obs_cm467, include_curated_conditions=False)
    assert samples_cm467.loc[0, "line_key"] == "GM12878"
    assert int(samples_cm467.loc[0, "expression_match_tier"]) == 3
    assert samples_cm467.loc[0, "expression_backend"] == "encode_rnaseq"
    assert samples_cm467.loc[0, "expression_parent_key"] == "GM12878"

    # 2. Linked Shapiro WT (tier 1) + Meurer engineered HeLa (tier 2) + CM467 (tier 3)
    samples_joined = pd.DataFrame(
        {
            "sample_id": ["s_cm467", "s_shapiro_wt", "s_meurer_dp"],
            "line_key": ["GM12878", "HAP1", "HeLa"],
            "expression_match_tier": [3, 1, 2],
            "expression_backend": ["encode_rnaseq", "depmap_rna", "depmap_rna"],
            "expression_parent_key": ["GM12878", "", "HeLa"],
        }
    )
    qms = pd.DataFrame(
        {
            "ms_sample_id": ["s_cm467", "s_shapiro_wt", "s_meurer_dp"],
            "pmid": [29242379, 40113210, 33025005],
            "cell_line_name": ["CM467", "HAP1", "HeLa"],
            "mhc_species": ["Homo sapiens", "Homo sapiens", "Homo sapiens"],
        }
    )
    enriched = training_corpus._enrich_quantitative_ms_expression_anchors(
        qms, samples_df=samples_joined
    )
    assert enriched["line_key"].tolist() == ["GM12878", "HAP1", "HeLa"]
    assert enriched["expression_match_tier"].tolist() == [3, 1, 2]
    assert enriched["expression_backend"].tolist() == [
        "encode_rnaseq",
        "depmap_rna",
        "depmap_rna",
    ]
    assert enriched["expression_parent_key"].tolist() == ["GM12878", "", "HeLa"]

    # 3. Codebook synonym normalization maps legacy expression_tier -> expression_match_tier
    legacy = pd.DataFrame({"sample_id": ["s1"], "expression_tier": [2]})
    norm = schema_conventions.normalize_assay_frame(legacy)
    assert "expression_match_tier" in norm.columns
    assert "expression_tier" not in norm.columns
    assert norm["expression_match_tier"].tolist() == [2]
