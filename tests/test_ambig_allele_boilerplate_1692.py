"""Regression tests for #1692 ambiguous-allele boilerplate filtering and B/T-cell bigrams."""

from __future__ import annotations

import pandas as pd

from hitlist.export import (
    _identifier_tokens,
    _label_tokens,
    _run_curated_sample_attribution,
    _select_best_candidate,
    _select_group,
    attribute_observation_condition_patterns,
    generate_ms_samples_table,
)


def _obs_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "peptide": "SIINFEKLA",
        "pmid": 33995376,
        "source": "iedb",
        "mhc_class": "II",
        "mhc_species": "Mus musculus",
        "mhc_restriction": "H2-AA*b/AB*b",
        "mhc_allele_set": "H2-AA*b/AB*b",
        "cell_name": "",
        "source_tissue": "",
        "disease": "",
        "antigen_processing_comments": "",
        "assay_comments": "",
        "restriction_evidence": "curated",
        "attributed_sample_label": "",
        "is_ms_observation": True,
    }
    row.update(overrides)
    return row


def test_immune_cell_bigrams_preserved_without_false_suffix_matches() -> None:
    """Single-letter B/T-cell prefixes survive tokenization while HEK293T does not match."""
    assert "b_cell" in _label_tokens("B cell")
    assert "b_cell" in _label_tokens("C57BL/6 splenic B cells (I-Ad)")
    assert "b_cell" in _label_tokens("EBV-B-cell line")
    assert "t_cell" in _label_tokens("CD8+ T cells")
    assert "t_cell" in _label_tokens("T-cell lymphoma")
    assert "b_cell" in _identifier_tokens("B cell")
    assert "t_cell" in _identifier_tokens("T cell")

    # Non-lineage alphanumeric suffixes like HEK293T or 3T3 must not emit t_cell.
    assert "t_cell" not in _label_tokens("HEK293T cell")
    assert "t_cell" not in _identifier_tokens("HEK293T cell")
    assert "b_cell" not in _label_tokens("dendritic cell")

    # _select_group distinguishes B cell from dendritic cell instead of matching both via "cell".
    cands = [
        ("B cells", "", {"sample_group": "B cell", "condition_id": "arm_b"}),
        ("dendritic cells", "", {"sample_group": "dendritic cell", "condition_id": "arm_dc"}),
    ]
    assert _select_group(cands, "B cell", "spleen", "", "") == "B cell"
    assert _select_group(cands, "dendritic cell", "spleen", "", "") == "dendritic cell"

    # _select_best_candidate distinguishes B cell from dendritic cell when comments are absent.
    pick_b = _select_best_candidate(cands, "B cell", "spleen", "", "")
    pick_dc = _select_best_candidate(cands, "dendritic cell", "spleen", "", "")
    assert pick_b is not None and pick_b["condition_id"] == "arm_b"
    assert pick_dc is not None and pick_dc["condition_id"] == "arm_dc"


def test_ambig_allele_boilerplate_filtered_and_corpus_cohorts_reconciled() -> None:
    """Constant comments no longer collapse ambiguous-(pmid, allele) rows (#1692)."""
    rows = [
        # 29393594: constant disjunctive C1R/HeLa-or-rat-spleen assay_comments must stay ambiguous
        _obs_row(
            peptide="YAIR_B2705",
            pmid=29393594,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-B*27:05",
            cell_name="lymphoblast",
            source_tissue="blood",
            assay_comments=(
                "The epitope was eluted from C1R or HeLa cells transfected with the HLA, "
                "or from spleen cells isolated from HLA-B27 transgenic rats."
            ),
        ),
        # 29615400: HeLa vs 721.221 resolve cleanly via cell_name despite copy-pasted assay_comments
        _obs_row(
            peptide="DEV_HELA",
            pmid=29615400,
            mhc_class="I",
            mhc_species="Mus musculus",
            mhc_restriction="H2-D*q",
            cell_name="HeLa cell (epithelial cell)",
            source_tissue="uterine cervix",
            assay_comments="Epitope eluted from soluble H2-Dq from 721 cells.",
        ),
        _obs_row(
            peptide="DEV_721",
            pmid=29615400,
            mhc_class="I",
            mhc_species="Mus musculus",
            mhc_restriction="H2-D*q",
            cell_name="B cell",
            source_tissue="lymphoid",
            assay_comments="Epitope eluted from soluble H2-Dq from 721 cells.",
        ),
        # 33995376: Nanaware 2021 resolves single-arm and preserves exact multi-arm tokens
        _obs_row(
            peptide="NANA_DC",
            pmid=33995376,
            cell_name="dendritic cell",
            source_tissue="spleen",
            antigen_processing_comments="Thymi and spleens were isolated from mice.",
            assay_comments="The epitope was eluted from the following cell types: Splenic DCs.",
        ),
        _obs_row(
            peptide="NANA_THYMUS",
            pmid=33995376,
            cell_name="cell found in tissue",
            source_tissue="thymus",
            antigen_processing_comments="Thymi and spleens were isolated from mice.",
            assay_comments="The epitope was eluted from the following cell types: Thymus cells.",
        ),
        _obs_row(
            peptide="NANA_BCELL",
            pmid=33995376,
            cell_name="B cell",
            source_tissue="spleen",
            antigen_processing_comments="Thymi and spleens were isolated from mice.",
            assay_comments="The epitope was eluted from the following cell types: Splenic B cells.",
        ),
        _obs_row(
            peptide="NANA_SHARED",
            pmid=33995376,
            cell_name="B cell",
            source_tissue="spleen",
            antigen_processing_comments="Thymi and spleens were isolated from mice.",
            assay_comments=(
                "The epitope was eluted from the following cell types: "
                "Splenic B cells, Splenic DCs."
            ),
        ),
        # 27600516: constant multi-line boilerplate must not pick one melanoma line over another
        _obs_row(
            peptide="GLOGER_B40",
            pmid=27600516,
            mhc_class="I",
            mhc_species="Homo sapiens",
            mhc_restriction="HLA-B*40:01",
            cell_name="fibroblast",
            source_tissue="skin",
            disease="skin melanoma",
            antigen_processing_comments=(
                "HLA-peptide complexes were eluted from established human melanoma cell lines "
                "(FM-82, FM-93/2, Mel-624, MeWo, SK-Mel-5)."
            ),
        ),
        # 31253788: all 22 DC2.4 rows stay deterministically resolved via cell_name_condition_ids
        _obs_row(
            peptide="WU_DC24",
            pmid=31253788,
            mhc_class="I",
            mhc_species="Mus musculus",
            mhc_restriction="H2-D*b",
            cell_name="dendritic cell",
            source_tissue="bone marrow",
            antigen_processing_comments=(
                "DC2.4 cells harvested from B6 mice were infected with Influenza A virus."
            ),
        ),
        # 39147027: varying assay_comments win once constant splenocyte boilerplate is excluded
        _obs_row(
            peptide="GUL_LFQ",
            pmid=39147027,
            mhc_class="I",
            mhc_species="Mus musculus",
            mhc_restriction="H2-K*b",
            cell_name="splenocyte",
            source_tissue="spleen",
            antigen_processing_comments=(
                "Mice were infected with L. monocytogenes and splenocytes were subjected to IP."
            ),
            assay_comments="The epitope was eluted in the label-free experiment.",
        ),
        _obs_row(
            peptide="GUL_TMT",
            pmid=39147027,
            mhc_class="I",
            mhc_species="Mus musculus",
            mhc_restriction="H2-K*b",
            cell_name="splenocyte",
            source_tissue="spleen",
            antigen_processing_comments=(
                "Mice were infected with L. monocytogenes and splenocytes were subjected to IP."
            ),
            assay_comments="The epitope was eluted in the TMT-labeled experiment.",
        ),
    ]

    df = pd.DataFrame(rows)
    samples = generate_ms_samples_table()
    direct = df.copy()
    _run_curated_sample_attribution(direct, samples=samples)
    pats, codes = attribute_observation_condition_patterns(df.copy(), samples=samples)
    expanded = pats.iloc[codes].reset_index(drop=True)

    for col in ("condition_id", "supported_condition_ids", "sample_attribution"):
        assert (
            direct[col].fillna("").astype(str).reset_index(drop=True)
            == expanded[col].fillna("").astype(str).reset_index(drop=True)
        ).all(), f"Direct vs pattern mismatch on {col}"

    out = direct.set_index("peptide")
    assert out.loc["YAIR_B2705", "condition_id"] == ""
    assert out.loc["YAIR_B2705", "sample_attribution"] == "pmid_ambiguous"

    assert out.loc["DEV_HELA", "condition_id"] == "devette_2018_hela_h2_dq"
    assert out.loc["DEV_721", "condition_id"] == "devette_2018_721_221_h2_dq"

    assert out.loc["NANA_DC", "condition_id"] == "nanaware_2021_c57bl6_splenic_dc"
    assert out.loc["NANA_THYMUS", "condition_id"] == "nanaware_2021_c57bl6_thymus"
    assert out.loc["NANA_BCELL", "condition_id"] == "nanaware_2021_c57bl6_splenic_bcell"
    assert out.loc["NANA_SHARED", "condition_id"] == ""
    assert out.loc["NANA_SHARED", "supported_condition_ids"] == (
        "nanaware_2021_c57bl6_splenic_bcell;nanaware_2021_c57bl6_splenic_dc"
    )

    assert out.loc["GLOGER_B40", "condition_id"] == ""
    assert out.loc["GLOGER_B40", "sample_attribution"] == "pmid_ambiguous"

    assert out.loc["WU_DC24", "condition_id"] == "dc2_4_influenza_infected"

    assert out.loc["GUL_LFQ", "condition_id"] == "gul_2024_listeria_spleen_lfq"
    assert out.loc["GUL_TMT", "condition_id"] == "gul_2024_listeria_spleen_tmt"
