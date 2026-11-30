"""Regression tests for Human Curation Coverage Wave 7 (#33, #36)."""

import pandas as pd
import pytest

from hitlist.curation import classify_ms_row, load_pmid_overrides, ms_excluded_pmids
from hitlist.export import generate_observations_table

WAVE7_PMIDS = (
    42402043,
    42797554,
    41130749,
    37606040,
    36605211,
    38511327,
    27090790,
    38923358,
    38779658,
    25135637,
    28819312,
    32373127,
    33220791,
    31924123,
    28560793,
    23719902,
    32218997,
    22942358,
    15104674,
    21081667,
)


def _export(monkeypatch, rows):
    frame = pd.DataFrame(rows)
    frame["peptide"] = "AAAAAAAAA"
    frame["source"] = "iedb"
    frame["mhc_species"] = "Homo sapiens"
    frame["is_binding_assay"] = False
    monkeypatch.setattr("hitlist.observations.load_observations", lambda **kwargs: frame.copy())
    return generate_observations_table(exclude_non_peptide_ligand=False)


def test_wave7_all_twenty_pmids_loaded():
    overrides = load_pmid_overrides()
    missing = [pmid for pmid in WAVE7_PMIDS if pmid not in overrides]
    assert missing == []


def test_pmid_32218997_cell_free_in_vitro_is_excluded_from_ms():
    """Ebner 2020 (NPJ Vaccines) used a cell-free reconstituted HLA-DR/DM/cathepsin
    system (no cells) and must be excluded from cellular MS analyses."""
    excluded = ms_excluded_pmids()
    assert 32218997 in excluded


def test_pmid_37606040_kobayashi_rcc_tumor_vs_adjacent_normal(monkeypatch):
    """Kobayashi 2023 tags all rows as renal cell carcinoma in IEDB; matched normal
    kidney rows must reclassify to adjacent normal rather than tumor."""
    tumor = classify_ms_row(
        "Occurrence of cancer",
        "renal cell carcinoma",
        "Direct Ex Vivo",
        source_tissue="kidney",
        cell_name="cell found in tissue",
        pmid=37606040,
        assay_comments="The epitope was eluted using a HLA-A24-specific antibody from patient tumor tissue.",
    )
    assert tumor["src_cancer"] is True
    assert tumor["src_adjacent_to_tumor"] is False

    adjacent = classify_ms_row(
        "Occurrence of cancer",
        "renal cell carcinoma",
        "Direct Ex Vivo",
        source_tissue="kidney",
        cell_name="cell found in tissue",
        pmid=37606040,
        assay_comments="The epitope was eluted using a HLA-A24-specific antibody from normal patient tissue.",
    )
    assert adjacent["src_adjacent_to_tumor"] is True
    assert adjacent["src_cancer"] is False
    assert adjacent["src_healthy_tissue"] is False

    result = _export(
        monkeypatch,
        [
            {
                "pmid": 37606040,
                "cell_name": "cell found in tissue",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*24:02",
                "assay_comments": "The epitope was eluted using a HLA-A24-specific antibody from patient tumor tissue.",
            },
            {
                "pmid": 37606040,
                "cell_name": "cell found in tissue",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*24:02",
                "assay_comments": "The epitope was eluted using a HLA-A24-specific antibody from normal patient tissue.",
            },
            {
                "pmid": 37606040,
                "cell_name": "cell found in tissue",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*24:02",
                "assay_comments": (
                    "The epitope was eluted using a HLA-A24-specific antibody from patient tumor tissue.; "
                    "The epitope was eluted using a HLA-A24-specific antibody from normal patient tissue."
                ),
            },
        ],
    )
    assert result.condition_id.tolist() == [
        "kobayashi_2023_rcc_tumor",
        "kobayashi_2023_rcc_adjacent_normal",
        "",
    ]


def test_pmid_41130749_nikopaschou_erap1_allotypes_resolve(monkeypatch):
    """Nikopaschou 2026 A-375 ERAP1-KO allotype 2 vs 10 exclusive statements resolve cleanly."""
    result = _export(
        monkeypatch,
        [
            {
                "pmid": 41130749,
                "cell_name": "A-375 cell (melanocyte)",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01",
                "assay_comments": "The epitope was eluted from A375 cells transfected with ERAP1 allotype 2, but not allotype 10.",
            },
            {
                "pmid": 41130749,
                "cell_name": "A-375 cell (melanocyte)",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01",
                "assay_comments": "The epitope was eluted from A375 cells transfected with ERAP1 allotype 10, but not allotype 2.",
            },
            {
                "pmid": 41130749,
                "cell_name": "A-375 cell (melanocyte)",
                "mhc_class": "I",
                "mhc_restriction": "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03;HLA-B*57:01;HLA-C*06:02;HLA-C*16:01",
                "assay_comments": "The epitope was eluted from A375 cells transfected with either ERAP1 allotype 2 or allotype 10.",
            },
        ],
    )
    assert result.condition_id.tolist() == [
        "nikopaschou_2026_a375_erap1_allotype2",
        "nikopaschou_2026_a375_erap1_allotype10",
        "",
    ]


def test_pmid_28819312_pavlos_nevirapine_arms_resolve(monkeypatch):
    """Pavlos 2017 EBV B-LCL untreated vs nevirapine-treated arms resolve cleanly."""
    flags = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone (EBV transformed, B-LCL)",
        source_tissue="blood",
        cell_name="B cell",
        pmid=28819312,
    )
    assert flags["src_ebv_lcl"] is True
    assert flags["src_cancer"] is False

    result = _export(
        monkeypatch,
        [
            {
                "pmid": 28819312,
                "cell_name": "B cell",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DRB1*01:01",
                "assay_comments": "The epitope was eluted from untreated cells, but not from nevirapine treated cells.",
            },
            {
                "pmid": 28819312,
                "cell_name": "B cell",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DRB1*01:01",
                "assay_comments": "The epitope was eluted from nevirapine treated cells, but not from untreated cells.",
            },
            {
                "pmid": 28819312,
                "cell_name": "B cell",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DRB1*01:01",
                "assay_comments": "The epitope was eluted from nevirapine treated cells.The epitope was also eluted from untreated cells.",
            },
        ],
    )
    assert result.condition_id.tolist() == [
        "pavlos_2017_blcl_untreated",
        "pavlos_2017_blcl_nevirapine",
        "",
    ]


def test_pmid_22942358_mcf10a_noncancer_cell_line_and_elution_arms(monkeypatch):
    """Chornoguz 2012 MCF-10A is non-tumorigenic mammary epithelium (noncancer_cell_line),
    overriding IEDB's inaccurate 'breast adenocarcinoma' tag."""
    flags = classify_ms_row(
        "Occurrence of cancer",
        "breast adenocarcinoma",
        "Cell Line / Clone",
        source_tissue="breast",
        cell_name="MCF-10A cell (epithelial cell)",
        pmid=22942358,
    )
    assert flags["src_cancer"] is False
    assert flags["src_cell_line"] is True
    assert flags["src_ebv_lcl"] is False

    result = _export(
        monkeypatch,
        [
            {
                "pmid": 22942358,
                "cell_name": "MCF-10A cell (epithelial cell)",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DR7",
                "assay_comments": "The peptide was eluted from cells transfected with MHC class II-associated Invariant chain (Ii).",
            },
            {
                "pmid": 22942358,
                "cell_name": "MCF-10A cell (epithelial cell)",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DR7",
                "assay_comments": "The peptide was eluted from cells not transduced with MHC class II-associated Invariant chain (Ii).",
            },
            {
                "pmid": 22942358,
                "cell_name": "MCF-10A cell (epithelial cell)",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DR",
                "assay_comments": "The peptide was eluted from cells expressing MHC class II-associated Invariant chain (Ii).",
            },
            {
                "pmid": 22942358,
                "cell_name": "MCF-10A cell (epithelial cell)",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DR",
                "assay_comments": "The peptide was eluted from cells lacking MHC class II-associated Invariant chain (Ii).",
            },
        ],
    )
    assert result.condition_id.tolist() == [
        "chornoguz_2012_mcf10a_dr7_cd80_ii_pos",
        "chornoguz_2012_mcf10a_dr7_cd80_ii_neg",
        "chornoguz_2012_mcf10a_ciita_ii_pos",
        "chornoguz_2012_mcf10a_ciita_ii_sirna",
    ]


def test_pmid_23719902_pediatric_thymus_vs_bm21_blcl():
    """Collado 2013 separates fresh healthy pediatric thymus from BM21 EBV B-LCL."""
    thymus = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        source_tissue="thymus",
        cell_name="Unknown/Unspecified",
        pmid=23719902,
        assay_comments=(
            "The epitope was eluted from pediatric thymus tissue samples which expressed "
            "the specific HLA. Allele assignment was done by binding predictions and/or MHC binding assays."
        ),
    )
    assert thymus["src_healthy_thymus"] is True
    assert thymus["src_cancer"] is False

    bm21 = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        source_tissue="lymphoid",
        cell_name="lymphoblast",
        pmid=23719902,
        assay_comments="The epitope was eluted from the HLA-DR11 positive lymphoblastoid cell line BM21.",
    )
    assert bm21["src_ebv_lcl"] is True
    assert bm21["src_cancer"] is False


@pytest.mark.parametrize("pmid", [36605211, 33220791, 31924123])
def test_wave7_mapps_modc_studies_classify_as_activated_apc(pmid):
    flags = classify_ms_row(
        "No immunization",
        "healthy",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="dendritic cell",
        pmid=pmid,
    )
    assert flags["src_activated_apc"] is True
    assert flags["src_healthy_tissue"] is False
    assert flags["src_cancer"] is False


def test_pmid_38923358_santamorena_hff_vs_smartdc_rules():
    hff = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        source_tissue="other",
        cell_name="fibroblast",
        pmid=38923358,
    )
    assert hff["src_cell_line"] is True
    assert hff["src_cancer"] is False

    dc = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="dendritic cell",
        pmid=38923358,
    )
    assert dc["src_activated_apc"] is True
    assert dc["src_cancer"] is False


def test_pmid_28560793_sorde_cross_species_rules():
    modc = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="dendritic cell",
        pmid=28560793,
    )
    assert modc["src_activated_apc"] is True

    pbmc = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="PBMC",
        pmid=28560793,
    )
    assert pbmc["src_healthy_tissue"] is True

    spleen = classify_ms_row(
        "No immunization",
        "",
        "Direct Ex Vivo",
        source_tissue="spleen",
        cell_name="splenocyte",
        pmid=28560793,
    )
    assert spleen["src_healthy_tissue"] is True


def test_pmid_32373127_lio_plasma_healthy_vs_cad():
    healthy = classify_ms_row(
        "No immunization",
        "healthy",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="Unknown/Unspecified",
        pmid=32373127,
    )
    assert healthy["src_healthy_tissue"] is True
    assert healthy["src_cancer"] is False

    cad = classify_ms_row(
        "Occurrence of autoimmune disease",
        "autoimmune atherosclerosis",
        "Direct Ex Vivo",
        source_tissue="blood",
        cell_name="Unknown/Unspecified",
        pmid=32373127,
    )
    assert cad["src_healthy_tissue"] is False
    assert cad["src_cancer"] is False


def test_pmid_42402043_transgenic_mouse_and_remaining_wave7_classifications():
    overrides = load_pmid_overrides()
    assert overrides[42402043]["species"] == "Mus musculus (mouse)"
    assert overrides[42402043]["ms_samples"][0]["condition_mhc_context"] == "mhc_transgenic"
    assert overrides[38779658]["restriction_evidence"] == "monoallelic"

    expi = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        source_tissue="kidney",
        cell_name="HEK293 cell (epithelial cell)",
        pmid=38779658,
    )
    assert expi["src_cell_line"] is True
    assert expi["src_cancer"] is False

    thp1 = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        source_tissue="blood",
        cell_name="THP-1 cell (monocyte)",
        pmid=42797554,
    )
    assert thp1["src_cell_line"] is True
    assert thp1["src_cancer"] is True

    for pmid in (27090790, 15104674):
        lcl = classify_ms_row(
            "No immunization",
            "",
            "Cell Line / Clone (EBV transformed, B-LCL)",
            source_tissue="lymphoid",
            cell_name="B cell",
            pmid=pmid,
        )
        assert lcl["src_ebv_lcl"] is True
        assert lcl["src_cancer"] is False
