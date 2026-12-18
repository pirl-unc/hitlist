"""Regression tests for Wave 13 PR 2 (#1384 header resolution & in_vitro_process_type + #1198 Slice B)."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from hitlist import bundle_tables
from hitlist.bundle_tables import _compute_sample_ids_with_patterns
from hitlist.curation import classify_ms_row, load_pmid_overrides
from hitlist.perturbation_schema import (
    attach_observation_arm_linkage_from_patterns,
    extract_structured_perturbation_contrasts,
)
from hitlist.scanner import _resolve_columns, scan
from hitlist.schema_conventions import normalize_assay_frame


def _attach_linkage(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, default in (
        ("peptide", "SIINFEKLAA"),
        ("source", "iedb"),
        ("cell_name", ""),
        ("source_tissue", ""),
        ("disease", ""),
        ("mhc_restriction", ""),
        ("mhc_species", "Homo sapiens"),
        ("is_monoallelic", False),
        ("is_binding_assay", False),
        ("qualitative_measurement", "Positive"),
        ("restriction_evidence", "reported"),
        ("assay_comments", ""),
        ("antigen_processing_comments", ""),
        ("attributed_sample_label", ""),
    ):
        if col not in out.columns:
            out[col] = default
    sample_ids, _cond_series, patterns_df, pattern_codes = _compute_sample_ids_with_patterns(out)
    out["sample_id"] = sample_ids
    return attach_observation_arm_linkage_from_patterns(out, patterns_df, pattern_codes)


# Real 112-column IEDB layout (including competing IRI and in vitro headings from #1384)
_REAL_IEDB_112_HEADERS: dict[int, tuple[str, str]] = {
    0: ("Assay ID", "IEDB IRI"),
    1: ("Reference", "IEDB IRI"),
    3: ("Reference", "PMID"),
    4: ("Reference", "Submission ID"),
    8: ("Reference", "Title"),
    11: ("Epitope", "Name"),
    23: ("Epitope", "Source Organism"),
    24: ("Epitope", "Source Organism IRI"),
    25: ("Epitope", "Species"),
    26: ("Epitope", "Species IRI"),
    43: ("Host", "Name"),
    44: ("Host", "IRI"),
    48: ("Host", "Age"),
    49: ("Host", "MHC Types Present"),
    50: ("in vivo Process", "Process Type"),
    51: ("in vivo Process", "Disease"),
    52: ("in vivo Process", "Disease IRI"),
    53: ("in vivo Process", "Disease Stage"),
    72: ("In vitro Process", "Process Type"),
    75: ("In vitro Process", "Name"),
    88: ("Antigen Processing", "Comments"),
    90: ("Assay", "Method"),
    91: ("Assay", "Response measured"),
    92: ("Assay", "Units"),
    94: ("Assay", "Qualitative Measurement"),
    95: ("Assay", "Measurement Inequality"),
    96: ("Assay", "Quantitative measurement"),
    101: ("Assay", "Comments"),
    102: ("Antigen Presenting Cell", "Source Tissue"),
    103: ("Antigen Presenting Cell", "Source Tissue IRI"),
    104: ("Antigen Presenting Cell", "Name"),
    105: ("Antigen Presenting Cell", "IRI"),
    106: ("Antigen Presenting Cell", "Culture Condition"),
    107: ("MHC Restriction", "Name"),
    111: ("MHC Restriction", "Class"),
}


def _build_112_header() -> tuple[list[str], list[str]]:
    cat = [""] * 112
    fld = [""] * 112
    for idx, (c, f) in _REAL_IEDB_112_HEADERS.items():
        cat[idx] = c
        fld[idx] = f
    return cat, fld


def _write_csv(path: Path, cat: list[str], fld: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cat)
        w.writerow(fld)
        w.writerows(rows)


# ── #1384: Section-aware header matching & ambiguity guards ──────────────────


def test_1384_unmodified_and_swapped_competing_headers_resolve_and_scan_in_both_paths(
    tmp_path: Path,
) -> None:
    cat, fld = _build_112_header()
    resolved = _resolve_columns(cat, fld)
    assert resolved["source_organism"] == 23
    assert resolved["species"] == 25
    assert resolved["host"] == 43
    assert resolved["process_type"] == 50
    assert resolved["disease"] == 51
    assert resolved["in_vitro_process_type"] == 72
    assert resolved["source_tissue"] == 102

    # Swap EVERY competing column before its intended column (including 50 <-> 72)
    cat_sw = list(cat)
    fld_sw = list(fld)
    for intended_idx, competing_idx in (
        (23, 24),
        (25, 26),
        (43, 44),
        (50, 72),
        (51, 52),
        (102, 103),
    ):
        cat_sw[intended_idx], cat_sw[competing_idx] = cat_sw[competing_idx], cat_sw[intended_idx]
        fld_sw[intended_idx], fld_sw[competing_idx] = fld_sw[competing_idx], fld_sw[intended_idx]

    swapped = _resolve_columns(cat_sw, fld_sw)
    assert swapped["source_organism"] == 24
    assert swapped["species"] == 26
    assert swapped["host"] == 44
    assert swapped["process_type"] == 72
    assert swapped["in_vitro_process_type"] == 50
    assert swapped["disease"] == 52
    assert swapped["source_tissue"] == 103

    # Scan with BOTH fast path (row_len > max_column) and safe path (row_len <= max_column)
    def _make_row(assay_id: str, pep: str, *, full_width: bool) -> list[str]:
        row = [""] * (114 if full_width else 112)
        row[swapped["assay_iri"]] = f"http://www.iedb.org/assay/{assay_id}"
        row[swapped["ref_iri"]] = "http://www.iedb.org/reference/1000001"
        row[swapped["pmid"]] = "10661408"
        row[swapped["epitope_name"]] = pep
        row[swapped["source_organism"]] = "Influenza A virus"
        row[23] = "http://purl.obolibrary.org/obo/NCBITaxon_11320"  # competing IRI
        row[swapped["species"]] = "Influenza A virus"
        row[25] = "http://purl.obolibrary.org/obo/NCBITaxon_11320"  # competing IRI
        row[swapped["host"]] = "Mus musculus"
        row[43] = "http://purl.obolibrary.org/obo/NCBITaxon_10090"  # competing IRI
        row[swapped["process_type"]] = "No immunization"
        row[swapped["in_vitro_process_type"]] = "Antigen administered in vitro"
        row[swapped["disease"]] = "healthy"
        row[51] = "http://purl.obolibrary.org/obo/DOID_0"  # competing IRI
        row[swapped["source_tissue"]] = "spleen"
        row[102] = "http://purl.obolibrary.org/obo/UBERON_0002106"  # competing IRI
        row[swapped["cell_name"]] = "P815 cell (mast cell)"
        row[swapped["culture_condition"]] = "Cell Line / Clone"
        row[swapped["assay_method"]] = "cellular MHC/mass spectrometry"
        row[swapped["qualitative_measurement"]] = "Positive"
        row[swapped["mhc_restriction"]] = "H2-Kd"
        row[swapped["mhc_class"]] = "I"
        return row

    src = tmp_path / "swapped_iedb.csv"
    _write_csv(
        src,
        cat_sw,
        fld_sw,
        [
            _make_row("900001", "TYQRTRALV", full_width=True),  # fast path (> max_column=111)
            _make_row("900002", "SYIGSINNI", full_width=False),  # safe path (<= max_column=111)
        ],
    )
    out = scan(iedb_path=src, cedar_path=None, mhc_species=None, classify_source=True)
    assert len(out) == 2
    for col, expected in (
        ("source_organism", "Influenza A virus"),
        ("species", "Influenza A virus"),
        ("host", "Mus musculus"),
        ("process_type", "No immunization"),
        ("in_vitro_process_type", "Antigen administered in vitro"),
        ("disease", "healthy"),
        ("source_tissue", "spleen"),
    ):
        assert out[col].tolist() == [expected, expected], col


@pytest.mark.parametrize(
    ("key", "intended_idx"),
    [
        ("source_organism", 23),
        ("species", 25),
        ("host", 43),
        ("process_type", 50),
        ("disease", 51),
        ("source_tissue", 102),
    ],
)
def test_1384_deleting_intended_column_never_falls_back_to_competing_iri_or_stage(
    key: str, intended_idx: int
) -> None:
    cat, fld = _build_112_header()
    cat[intended_idx] = ""
    fld[intended_idx] = ""
    with pytest.raises(ValueError, match=key):
        _resolve_columns(cat, fld)


def test_1384_duplicate_qualified_host_process_header_raises_with_both_positions() -> None:
    cat, fld = _build_112_header()
    cat[72] = "in vivo Process"
    fld[72] = "Process Type"
    with pytest.raises(ValueError, match=r"process_type.*\[50, 72\]"):
        _resolve_columns(cat, fld)


# ── #1384 + #1198: in_vitro_process_type separation & sample projection ──────


def test_1384_1198_in_vitro_process_stage_projection_and_host_isolation(tmp_path: Path) -> None:
    cat, fld = _build_112_header()

    def _row(
        assay_id: str,
        pmid: str,
        pep: str,
        invivo: str,
        invitro: str,
        method: str,
        cell: str,
        culture: str,
        mhc: str,
        mhc_cls: str,
    ) -> list[str]:
        r = [""] * 112
        r[0] = f"http://www.iedb.org/assay/{assay_id}"
        r[1] = f"http://www.iedb.org/reference/{assay_id}"
        r[3] = pmid
        r[11] = pep
        r[23] = "Homo sapiens"
        r[25] = "Homo sapiens"
        r[43] = "Homo sapiens"
        r[50] = invivo
        r[72] = invitro
        r[90] = method
        r[94] = "Positive"
        r[102] = "blood"
        r[104] = cell
        r[106] = culture
        r[107] = mhc
        r[111] = mhc_cls
        return r

    src = tmp_path / "stages.csv"
    _write_csv(
        src,
        cat,
        fld,
        [
            # PMID 10661408: MS/coelution keeps both host No immunization and in vitro process
            _row(
                "22380",
                "10661408",
                "TYQRTRALV",
                "No immunization",
                "Antigen administered in vitro",
                "coelution",
                "P815 cell (mast cell)",
                "Cell Line / Clone",
                "H2-Kd",
                "I",
            ),
            # PMID 10661408: affinity assay 22333 keeps BOTH blank (no backfill by PMID)
            _row(
                "22333",
                "10661408",
                "TYQRTRALV",
                "",
                "",
                "cellular MHC/direct/fluorescence",
                "",
                "",
                "H2-Kd",
                "I",
            ),
            # Both in vivo AND in vitro stages survive on ONE observation without multiplying rows
            _row(
                "22390481",
                "36605211",
                "APGNYLGLVSLD",
                "Environmental exposure to endemic/ubiquitous agent without evidence for disease",
                "Antigen administered in vitro",
                "cellular MHC/mass spectrometry",
                "dendritic cell",
                "Direct Ex Vivo",
                "HLA-DQA1*02:01/DQB1*03:03",
                "II",
            ),
            # Host "No immunization" on Direct Ex Vivo primary cells CANNOT mark in vitro exposed row healthy
            _row(
                "999001",
                "99999001",
                "GILGFVFTL",
                "No immunization",
                "Antigen administered in vitro",
                "cellular MHC/mass spectrometry",
                "PBMC",
                "Direct Ex Vivo",
                "HLA-A*02:01",
                "I",
            ),
            # Control: identical Direct Ex Vivo row WITHOUT in vitro process IS healthy tissue
            _row(
                "999002",
                "99999002",
                "GILGFVFTL",
                "No immunization",
                "",
                "cellular MHC/mass spectrometry",
                "PBMC",
                "Direct Ex Vivo",
                "HLA-A*02:01",
                "I",
            ),
        ],
    )
    out = scan(iedb_path=src, cedar_path=None, mhc_species=None, classify_source=True)
    assert len(out) == 5
    by_iri = out.set_index("assay_iri")

    # 22380 vs 22333 (PMID 10661408)
    assert by_iri.loc["http://www.iedb.org/assay/22380", "process_type"] == "No immunization"
    assert (
        by_iri.loc["http://www.iedb.org/assay/22380", "in_vitro_process_type"]
        == "Antigen administered in vitro"
    )
    assert by_iri.loc["http://www.iedb.org/assay/22333", "process_type"] == ""
    assert by_iri.loc["http://www.iedb.org/assay/22333", "in_vitro_process_type"] == ""

    # 22390481 retains BOTH stages on a single row
    assert (
        by_iri.loc["http://www.iedb.org/assay/22390481", "process_type"]
        == "Environmental exposure to endemic/ubiquitous agent without evidence for disease"
    )
    assert (
        by_iri.loc["http://www.iedb.org/assay/22390481", "in_vitro_process_type"]
        == "Antigen administered in vitro"
    )

    # Host "No immunization" cannot make in-vitro-exposed Direct Ex Vivo row healthy_tissue
    assert bool(by_iri.loc["http://www.iedb.org/assay/999001", "src_healthy_tissue"]) is False
    assert bool(by_iri.loc["http://www.iedb.org/assay/999002", "src_healthy_tissue"]) is True

    # Sample-level scalar projection: unanimous projects scalar, mixed clears to ""
    mixed_obs = pd.DataFrame(
        [
            {
                "pmid": 99990010,
                "source": "iedb",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_line_name": "HeLa",
                "process_type": "No immunization",
                "in_vitro_process_type": "Antigen administered in vitro",
            },
            {
                "pmid": 99990010,
                "source": "iedb",
                "peptide": "SLYNTVATL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_line_name": "HeLa",
                "process_type": "No immunization",
                "in_vitro_process_type": "",
            },
            {
                "pmid": 99990011,
                "source": "iedb",
                "peptide": "NLVPMVATV",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host": "Homo sapiens",
                "cell_line_name": "HeLa",
                "process_type": "No immunization",
                "in_vitro_process_type": "Antigen administered in vitro",
            },
        ]
    )
    samples = bundle_tables.build_samples_table(mixed_obs).set_index("pmid")
    assert samples.loc[99990010, "process_type"] == "No immunization"
    assert samples.loc[99990010, "in_vitro_process_type"] == ""  # mixed -> blank
    assert samples.loc[99990011, "process_type"] == "No immunization"
    assert samples.loc[99990011, "in_vitro_process_type"] == "Antigen administered in vitro"

    # Compatibility alias normalizes in_vivo_process_type -> process_type while keeping in_vitro separate
    aliased = normalize_assay_frame(
        pd.DataFrame(
            {
                "in_vivo_process_type": ["No immunization"],
                "in_vitro_process_type": ["Antigen administered in vitro"],
            }
        )
    )
    assert aliased["process_type"].tolist() == ["No immunization"]
    assert aliased["in_vitro_process_type"].tolist() == ["Antigen administered in vitro"]


# ── #1198 Slice B: Legacy fixtures + nonexclusive membership validation ──────


def test_1198_slice_b_legacy_fixtures_preserve_comparisons_without_doubling() -> None:
    overrides = load_pmid_overrides()
    for pmid in (11465720, 11121542, 12919753, 20975736, 23372163):
        assert pmid in overrides

    obs = pd.DataFrame(
        [
            # PMID 11465720 (2442709, 2442710): shared across uninfected & Salmonella-infected C1R
            {
                "assay_iri": "http://www.iedb.org/assay/2442709",
                "pmid": 11465720,
                "mhc_class": "I",
                "cell_name": "HMy2.C1R cell (B cell)",
                "assay_comments": "Infection of the cells with S. typhimurium did not alter the elution of the epitope from the cells.",
            },
            {
                "assay_iri": "http://www.iedb.org/assay/2442710",
                "pmid": 11465720,
                "mhc_class": "I",
                "cell_name": "HMy2.C1R cell (B cell)",
                "assay_comments": "Infection of the cells with S. typhimurium did not alter the elution of the epitope from the cells.",
            },
            # PMID 11121542 (2118423): Priess B-LCL uninfected vs MVV infected
            {
                "assay_iri": "http://www.iedb.org/assay/2118423",
                "pmid": 11121542,
                "mhc_class": "II",
                "cell_name": "B cell",
                "assay_comments": "Human B-cells (Priess B-cell line) infected with MVV demonstrated an enhanced pattern of self-peptide production after MVV infection.",
            },
            # PMID 12919753 (1478190): single ex vivo MVV-infected donor EBV-LCL arm
            {
                "assay_iri": "http://www.iedb.org/assay/1478190",
                "pmid": 12919753,
                "mhc_class": "II",
                "cell_name": "B cell",
                "assay_comments": "The epitope was identified by tandem mass spectra analyses of peptide extract from measles virus infected cells.",
            },
            # PMID 20975736 (1833403): specific comment resolves RSV-infected; blank comment stays ambiguous
            {
                "assay_iri": "http://www.iedb.org/assay/1833403",
                "pmid": 20975736,
                "mhc_class": "I",
                "cell_name": "",
                "assay_comments": "The epitope was identified by mass spectrometry of the extract of B27-C1R cells infected with human respiratory syncytial virus.",
            },
            {
                "assay_iri": "http://www.iedb.org/assay/20975736_ambig",
                "pmid": 20975736,
                "mhc_class": "I",
                "cell_name": "",
                "assay_comments": "",
            },
            # PMID 23372163 (1984235): blank comment in multi-arm donor panel stays ambiguous, never baseline
            {
                "assay_iri": "http://www.iedb.org/assay/1984235",
                "pmid": 23372163,
                "mhc_class": "II",
                "cell_name": "dendritic cell",
                "assay_comments": "",
            },
        ]
    )

    linked = _attach_linkage(obs)
    assert len(linked) == len(obs)  # strict 1:1 row invariance — zero doubling
    by_iri = linked.set_index(obs["assay_iri"])

    # 11465720: both rows shared across uninfected & infected with blank scalar arm_id
    for iri in ("http://www.iedb.org/assay/2442709", "http://www.iedb.org/assay/2442710"):
        assert by_iri.loc[iri, "arm_condition_linkage"] == "shared_multi_arm"
        assert pd.isna(by_iri.loc[iri, "arm_id"])
        assert (
            by_iri.loc[iri, "supported_condition_ids"]
            == "pmid_11465720_c1r_b2705_salmonella_infected;pmid_11465720_c1r_b2705_uninfected"
        )

    # 11121542: shared comparison context + Priess EBV-LCL flags
    assert (
        by_iri.loc["http://www.iedb.org/assay/2118423", "arm_condition_linkage"]
        == "shared_multi_arm"
    )
    assert pd.isna(by_iri.loc["http://www.iedb.org/assay/2118423", "arm_id"])
    assert (
        by_iri.loc["http://www.iedb.org/assay/2118423", "supported_condition_ids"]
        == "pmid_11121542_priess_mvv_infected;pmid_11121542_priess_uninfected"
    )
    cls_priess = classify_ms_row(
        "No immunization",
        "",
        "Cell Line / Clone",
        "blood",
        "B cell",
        pmid=11121542,
        mhc_restriction="HLA-DRB1*04:01",
        in_vitro_process_type="Antigen administered in vitro",
    )
    assert cls_priess["src_ebv_lcl"] is True
    assert cls_priess["src_cancer"] is False

    # 12919753: single ex vivo infected EBV-LCL arm
    assert (
        by_iri.loc["http://www.iedb.org/assay/1478190", "arm_id"]
        == "pmid_12919753_ebv_lcl_measles_infected"
    )
    assert by_iri.loc["http://www.iedb.org/assay/1478190", "intervention_type"] == "infection"

    # 20975736: matched comment -> RSV infected; blank comment -> multi_arm_ambiguous (never guessed)
    assert (
        by_iri.loc["http://www.iedb.org/assay/1833403", "arm_id"]
        == "pmid_20975736_b27_c1r_rsv_infected"
    )
    assert (
        by_iri.loc["http://www.iedb.org/assay/20975736_ambig", "arm_condition_linkage"]
        == "multi_arm_ambiguous"
    )
    assert pd.isna(by_iri.loc["http://www.iedb.org/assay/20975736_ambig", "arm_id"])

    # 23372163: blank IEDB comments stay ambiguous; structured contrasts expose cross_presentation + vehicle + isotype
    assert (
        by_iri.loc["http://www.iedb.org/assay/1984235", "arm_condition_linkage"]
        == "multi_arm_ambiguous"
    )
    c23 = extract_structured_perturbation_contrasts(pmids=[23372163]).set_index("arm_id")
    assert c23.loc["pmid_23372163_modc_fviii_loaded", "antigen_exposure"] == "cross_presentation"
    assert c23.loc["pmid_23372163_modc_vwf_loaded", "antigen_exposure"] == "cross_presentation"
    assert c23.loc["pmid_23372163_modc_donor10_vehicle", "control_role"] == "vehicle"
    assert c23.loc["pmid_23372163_modc_donor15_isotype", "control_role"] == "isotype"


def test_1198_slice_b_42735508_nonexclusive_sets_and_40505327_controls() -> None:
    # PMID 42735508: 4 distinct shared patterns must NOT collapse to all 3 genotypes, and no IFNG leak
    c42 = extract_structured_perturbation_contrasts(pmids=[42735508])
    assert (c42["cytokines"] == "").all()

    prefix = (
        "pMHC complexes were immunoprecipitated from primary human epidermal keratinocytes.  "
        "The epitope was identified in "
    )
    obs42 = pd.DataFrame(
        [
            {
                "pmid": 42735508,
                "mhc_class": "I",
                "assay_comments": prefix + "only individuals carrying the ERAP2 AA genotype.",
            },
            {
                "pmid": 42735508,
                "mhc_class": "I",
                "assay_comments": prefix + "individuals carrying the ERAP2 AA and AG genotypes.",
            },
            {
                "pmid": 42735508,
                "mhc_class": "I",
                "assay_comments": prefix + "individuals carrying the ERAP2 AA and GG genotypes.",
            },
            {
                "pmid": 42735508,
                "mhc_class": "I",
                "assay_comments": prefix + "individuals carrying the ERAP2 AG and GG genotypes.",
            },
            {
                "pmid": 42735508,
                "mhc_class": "I",
                "assay_comments": prefix
                + "individuals carrying the ERAP2 AA, AG, and GG genotypes.",
            },
        ]
    )
    l42 = _attach_linkage(obs42)
    assert len(l42) == 5
    assert l42.loc[0, "arm_id"] == "jorgensen_2026_hek_erap2_aa"
    assert l42.loc[1, "supported_condition_ids"] == (
        "jorgensen_2026_hek_erap2_aa;jorgensen_2026_hek_erap2_ag"
    )
    assert l42.loc[2, "supported_condition_ids"] == (
        "jorgensen_2026_hek_erap2_aa;jorgensen_2026_hek_erap2_gg"
    )
    assert l42.loc[3, "supported_condition_ids"] == (
        "jorgensen_2026_hek_erap2_ag;jorgensen_2026_hek_erap2_gg"
    )
    assert l42.loc[4, "supported_condition_ids"] == (
        "jorgensen_2026_hek_erap2_aa;jorgensen_2026_hek_erap2_ag;jorgensen_2026_hek_erap2_gg"
    )
    assert l42.loc[1:4, "arm_id"].isna().all()

    # PMID 40505327: control 28549839, exposure 28549840, shared 28549867
    obs40 = pd.DataFrame(
        [
            {
                "assay_iri": "http://www.iedb.org/assay/28549839",
                "pmid": 40505327,
                "mhc_class": "I",
                "assay_comments": "The epitope was eluted from uninfected macrophages.",
            },
            {
                "assay_iri": "http://www.iedb.org/assay/28549840",
                "pmid": 40505327,
                "mhc_class": "I",
                "assay_comments": "The epitope was eluted from B.bovis-infected macrophages.",
            },
            {
                "assay_iri": "http://www.iedb.org/assay/28549867",
                "pmid": 40505327,
                "mhc_class": "I",
                "assay_comments": "The epitope was eluted from uninfected macrophages and B.bovis-infected macrophages.",
            },
        ]
    )
    l40 = _attach_linkage(obs40).set_index(obs40["assay_iri"])
    assert (
        l40.loc["http://www.iedb.org/assay/28549839", "arm_id"]
        == "valenzano_2025_bovine_mac_uninfected_class1"
    )
    assert (
        l40.loc["http://www.iedb.org/assay/28549840", "arm_id"]
        == "valenzano_2025_bovine_mac_babesia_class1"
    )
    assert l40.loc["http://www.iedb.org/assay/28549840", "intervention_type"] == "antigen_exposure"
    assert (
        l40.loc["http://www.iedb.org/assay/28549867", "arm_condition_linkage"] == "shared_multi_arm"
    )
    assert pd.isna(l40.loc["http://www.iedb.org/assay/28549867", "arm_id"])
    assert (
        l40.loc["http://www.iedb.org/assay/28549867", "supported_condition_ids"]
        == "valenzano_2025_bovine_mac_babesia_class1;valenzano_2025_bovine_mac_uninfected_class1"
    )
