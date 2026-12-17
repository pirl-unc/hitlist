"""Regression tests for Wave 12 Bucket 1 P0 data-integrity fixes (#1245, #1210, #1241, #1223, #1191)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hitlist.binding_assay_context import review_binding_targets
from hitlist.model_training import (
    prepare_affinity_training_data,
    prepare_stability_training_data,
    qualify_binding_measurements,
)
from hitlist.processing_assays import load_processing_assays_registry
from hitlist.quantitative_ms import (
    _scalar_str,
    normalize_nanaware_lymph_package,
    parse_stopfer_2021_quantitative_tables,
    validate_quantitative_ms_frame,
)
from hitlist.training_corpus import (
    _harmonize_binding_like_frame,
    verify_training_corpus,
)

# ── #1245: Yeast display host RJY100 registry citations ────────────────────────


def test_yeast_display_registry_hosts_and_citations_1245():
    reg = load_processing_assays_registry()
    for ds_id in (
        "huisman_2023_hlae_nkg2x",
        "rappazzo_2020_scmhc2_yeast",
        "huisman_2022_pathogen_scmhc2",
        "huisman_2023_peptide_display_mhc2",
    ):
        assert reg[ds_id]["cell_line_name"] == "Saccharomyces_cerevisiae_RJY100"
        assert "RJY100" in str(reg[ds_id].get("display_host_citation") or "")
    # Holec 2025 (PMC12663924) has no confirming strain citation -> left unresolved
    assert reg["holec_2025_sct_class1_yeast"]["cell_line_name"] == ""
    assert "unresolved" in str(
        reg["holec_2025_sct_class1_yeast"].get("display_host_citation") or ""
    )


# ── #1241: NaN-safe string conversion & missing peptide / replicate / run_id ─


def test_scalar_str_handles_missing_without_blanket_string_replacement():
    assert _scalar_str(None) == ""
    assert _scalar_str(float("nan")) == ""
    assert _scalar_str(np.nan) == ""
    assert _scalar_str(pd.NA) == ""
    # Genuine string literals survive verbatim (no blanket replacement)
    assert _scalar_str("NAN") == "NAN"
    assert _scalar_str("nan") == "nan"
    assert _scalar_str("NaN") == "NaN"
    assert _scalar_str(0) == "0"
    assert _scalar_str(42) == "42"


def test_nanaware_adapter_preserves_missing_vs_literal_nan_tokens(tmp_path: Path):
    """#1241: missing peptide_sequence and biological_replicate_raw become '', never 'NAN'/'nan',
    while genuine 'NAN' peptides, literal 'nan' replicate IDs, and raw 'NaN' measurements survive."""
    pd.DataFrame(
        [
            {
                "sample_id": "s_missing_rep",
                "sample_label_raw": "Human Lymph Sample 1",
                "biological_replicate_raw": None,
            },
            {
                "sample_id": "s_literal_nan_rep",
                "sample_label_raw": "Human Lymph Sample 2",
                "biological_replicate_raw": "nan",
            },
        ]
    ).to_parquet(tmp_path / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "context_id": "nanaware2024:human_native",
                "organism_name": "Homo sapiens",
                "mhc_class": "",
                "mhc_genotype": "",
                "measured_pool": "extracellular_lymph_peptidome",
                "normalization_policy": "raw",
            }
        ]
    ).to_parquet(tmp_path / "contexts.parquet", index=False)
    pd.DataFrame(
        [
            {
                "observation_id": "o_unres_cterm",
                "peptide_raw": "L.TDYISKVKE",
                "sequence_parse_status": "unsupported_or_noncanonical_sequence",
                "peptide_modifications_raw": None,
                "charge_raw": "2",
            },
            {
                "observation_id": "o_unres_mod",
                "peptide_raw": "K.HEEAPGHRPTTNPN(+.98)AS.K",
                "sequence_parse_status": "unsupported_or_noncanonical_sequence",
                "peptide_modifications_raw": None,
                "charge_raw": "3",
            },
            {
                "observation_id": "o_literal_nan_pep",
                "peptide_raw": "NAN",
                "sequence_parse_status": "recognized_source_notation",
                "peptide_modifications_raw": None,
                "charge_raw": "1",
            },
            {
                "observation_id": "o_raw_nan_meas",
                "peptide_raw": "SIINFEKL",
                "sequence_parse_status": "recognized_source_notation",
                "peptide_modifications_raw": None,
                "charge_raw": "2",
            },
        ]
    ).to_parquet(tmp_path / "observations.parquet", index=False)
    pd.DataFrame(
        [
            {
                "source_record_id": "sr1",
                "source_file": "NIHMS2005243-supplement-9.xlsx",
                "source_locator": "Suppl Table S6 (a)!row:11",
            },
        ]
    ).to_parquet(tmp_path / "source_records.parquet", index=False)
    pd.DataFrame(
        [
            {
                "measurement_id": "m_unres_1",
                "sample_id": "s_missing_rep",
                "context_id": "nanaware2024:human_native",
                "observation_id": "o_unres_cterm",
                "source_record_id": "sr1",
                "source_cell": "Suppl Table S6 (a)!K11",
                "peptide_sequence": None,
                "parent_label_raw": "sp|O75915|PRAF3_HUMAN",
                "quantity_kind": "area",
                "quantitative_value": 10803000.0,
                "quantitative_raw": "10803000",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "eligibility_status": "admitted",
            },
            {
                "measurement_id": "m_unres_2",
                "sample_id": "s_missing_rep",
                "context_id": "nanaware2024:human_native",
                "observation_id": "o_unres_mod",
                "source_record_id": "sr1",
                "source_cell": "Suppl Table S6 (a)!K1399",
                "peptide_sequence": None,
                "parent_label_raw": "sp|P21291|CSRP1_HUMAN",
                "quantity_kind": "area",
                "quantitative_value": 568460.0,
                "quantitative_raw": "568460",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "eligibility_status": "source_evidence_not_training_admitted",
            },
            {
                "measurement_id": "m_real_nan_pep",
                "sample_id": "s_literal_nan_rep",
                "context_id": "nanaware2024:human_native",
                "observation_id": "o_literal_nan_pep",
                "source_record_id": "sr1",
                "source_cell": "Suppl Table S6 (a)!K99",
                "peptide_sequence": "NAN",
                "parent_label_raw": "P_TEST",
                "quantity_kind": "area",
                "quantitative_value": 12345.0,
                "quantitative_raw": "12345",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "eligibility_status": "admitted",
            },
            {
                "measurement_id": "m_raw_nan_meas",
                "sample_id": "s_missing_rep",
                "context_id": "nanaware2024:human_native",
                "observation_id": "o_raw_nan_meas",
                "source_record_id": "sr1",
                "source_cell": "Suppl Table S6 (a)!K100",
                "peptide_sequence": "SIINFEKL",
                "parent_label_raw": "P_OVA",
                "quantity_kind": "area",
                "quantitative_value": math.nan,
                "quantitative_raw": "NaN",
                "value_status": "missing",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
                "eligibility_status": "admitted",
            },
        ]
    ).to_parquet(tmp_path / "quantities.parquet", index=False)

    df = normalize_nanaware_lymph_package(tmp_path)
    validate_quantitative_ms_frame(df)
    by_id = df.set_index("measurement_id")

    # Missing peptide_sequence becomes "", never "NAN", preserves raw identity & parse status, not admitted
    assert by_id.loc["m_unres_1", "peptide"] == ""
    assert by_id.loc["m_unres_1", "peptide_modifications_raw"] == "L.TDYISKVKE"
    assert "unsupported_or_noncanonical_sequence" in by_id.loc["m_unres_1", "source_conflict_note"]
    assert by_id.loc["m_unres_1", "eligibility_status"] == "unresolved_peptide_identity"
    assert by_id.loc["m_unres_1", "biological_replicate"] == ""

    assert by_id.loc["m_unres_2", "peptide"] == ""
    assert by_id.loc["m_unres_2", "peptide_modifications_raw"] == "K.HEEAPGHRPTTNPN(+.98)AS.K"
    assert by_id.loc["m_unres_2", "eligibility_status"] == "source_evidence_not_training_admitted"

    # Genuine "NAN" peptide & literal string "nan" replicate ID survive without blanket replacement
    assert by_id.loc["m_real_nan_pep", "peptide"] == "NAN"
    assert by_id.loc["m_real_nan_pep", "biological_replicate"] == "nan"
    assert by_id.loc["m_real_nan_pep", "eligibility_status"] == "admitted"

    # Raw "NaN" measurement token survives verbatim with missing status
    assert by_id.loc["m_raw_nan_meas", "quantitative_raw"] == "NaN"
    assert by_id.loc["m_raw_nan_meas", "value_status"] == "missing"
    assert pd.isna(by_id.loc["m_raw_nan_meas", "quantitative_value"])

    # Validator rejects empty peptide marked admitted
    bad = df.copy()
    bad.loc[bad["measurement_id"].eq("m_unres_1"), "eligibility_status"] = "admitted"
    with pytest.raises(ValueError, match="empty peptide"):
        validate_quantitative_ms_frame(bad)


def test_stopfer_s3a_missing_run_id_becomes_empty_while_literal_nan_survives(
    tmp_path: Path, monkeypatch
):
    """#1241: missing verified_acquisition_replicate in Stopfer DatasetS3A becomes '',
    while a non-null literal 'nan' run_id survives verbatim."""
    for name in (
        "pnas.2111173118.sd01.xlsx",
        "pnas.2111173118.sd03.xlsx",
        "pnas.2111173118.sd06.xlsx",
    ):
        (tmp_path / name).write_bytes(b"placeholder")

    cal_df = pd.DataFrame(
        [
            {
                "peptide": "SLYNTVATL",
                "source_sheet": "DatasetS3A",
                "source_cell": "C10",
                "nominal_standard_amount_fmol": 10.0,
                "source_ordinal_column": "1",
                "reported_signal_area": 189108913.7,
                "reported_signal_raw": "189108913.7",
                "value_state": "observed",
                "verified_acquisition_replicate": np.nan,
                "modified_sequence": None,
                "gene": "GAG",
            },
            {
                "peptide": "NAN",
                "source_sheet": "DatasetS3A",
                "source_cell": "D10",
                "nominal_standard_amount_fmol": 10.0,
                "source_ordinal_column": "2",
                "reported_signal_area": 202131500.5,
                "reported_signal_raw": "202131500.5",
                "value_state": "observed",
                "verified_acquisition_replicate": "nan",
                "modified_sequence": None,
                "gene": "TEST",
            },
        ]
    )
    monkeypatch.setattr(
        "hitlist.iso18_calibration.parse_iso18_calibration_workbooks",
        lambda root: {"calibration_measurements": cal_df},
    )
    df = parse_stopfer_2021_quantitative_tables(tmp_path)
    validate_quantitative_ms_frame(df)
    by_loc = df.set_index("source_locator")
    assert by_loc.loc["DatasetS3A!C10", "run_id"] == ""
    assert by_loc.loc["DatasetS3A!C10", "peptide_modifications_raw"] == ""
    assert by_loc.loc["DatasetS3A!D10", "run_id"] == "nan"
    assert by_loc.loc["DatasetS3A!D10", "peptide"] == "NAN"


# ── #1223: Exclude PMID 22737070 TCR-avidity pentamer half-lives ─────────────


def test_pmid_22737070_tcr_avidity_excluded_while_19755422_and_ic50_admitted():
    """#1223: assays 2372143-2372148 (PMID 22737070 pentamer TCR avidity decay) are
    excluded from measured pMHC stability while PMID 22737070 IC50s and PMID 19755422
    assay 3477337 (scTCR tetramer probing pMHC complex stability) stay admitted."""
    rows = []
    for aid, pep, val in (
        (2372143, "QLFNHTMFI", 152.0),
        (2372144, "VLMIKALEL", 130.0),
        (2372145, "LLQDSVDFSL", 100.0),
        (2372146, "CINGVCWTV", 90.0),
        (2372147, "KLVALGINAV", 110.0),
        (2372148, "DLMGYIPAV", 110.0),
    ):
        rows.append(
            {
                "evidence_row_id": f"row_{aid}",
                "evidence_source_id": f"src_{aid}",
                "provenance_id": f"prov_{aid}",
                "provenance_status": "verified",
                "evidence_kind": "binding",
                "source": "iedb",
                "pmid": 22737070,
                "assay_iri": f"http://www.iedb.org/assay/{aid}",
                "reference_iri": "http://www.iedb.org/reference/1024516",
                "peptide": pep,
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "cellular MHC/direct/fluorescence",
                "response_measured": "half life",
                "quantitative_value": val,
                "measurement_units": "min",
                "measurement_inequality": "",
                "assay_comments": "The half life for epitope-complexed pentamer staining to fresh CD8+ T cells.",
            }
        )
    # Legitimate purified IC50 row in the same PMID 22737070
    rows.append(
        {
            "evidence_row_id": "row_ic50_22737070",
            "evidence_source_id": "src_ic50",
            "provenance_id": "prov_ic50",
            "provenance_status": "verified",
            "evidence_kind": "binding",
            "source": "iedb",
            "pmid": 22737070,
            "assay_iri": "http://www.iedb.org/assay/2372100",
            "reference_iri": "http://www.iedb.org/reference/1024516",
            "peptide": "CINGVCWTV",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "assay_method": "purified MHC/competitive/radioactivity",
            "response_measured": "half maximal inhibitory concentration (IC50)",
            "quantitative_value": 25.0,
            "measurement_units": "nM",
            "measurement_inequality": "=",
            "assay_comments": "",
        }
    )
    # Counterexample: PMID 19755422 assay 3477337 (scTCR tetramer probing pMHC stability)
    rows.append(
        {
            "evidence_row_id": "row_3477337",
            "evidence_source_id": "src_3477337",
            "provenance_id": "prov_3477337",
            "provenance_status": "verified",
            "evidence_kind": "binding",
            "source": "iedb",
            "pmid": 19755422,
            "assay_iri": "http://www.iedb.org/assay/3477337",
            "reference_iri": "http://www.iedb.org/reference/1017882",
            "peptide": "AIYRYYGL",
            "mhc_restriction": "H2-K*b",
            "mhc_class": "I",
            "mhc_species": "Mus musculus",
            "assay_method": "cellular MHC/direct/fluorescence",
            "response_measured": "half life",
            "quantitative_value": 600.0,
            "measurement_units": "min",
            "measurement_inequality": "",
            "assay_comments": "half-life was measured by detection of peptide-Kb complexes with soluble high affinity m67 scTCR tetramers",
        }
    )
    df = pd.DataFrame(rows)
    qualified = qualify_binding_measurements(df)
    by_row = qualified.set_index("evidence_row_id")
    for aid in range(2372143, 2372149):
        assert (
            by_row.loc[f"row_{aid}", "measured_complex_target"]
            == "tcr_pmhc_avidity_pentamer_staining"
        )
        assert (
            by_row.loc[f"row_{aid}", "target_review_status"] == "non_pmhc_stability_target_excluded"
        )
    assert by_row.loc["row_3477337", "measured_complex_target"] == "pmhc_complex"
    assert by_row.loc["row_ic50_22737070", "measured_complex_target"] == "pmhc_complex"

    stab = prepare_stability_training_data(df, species="all")
    assert list(stab.accepted["evidence_row_id"]) == ["row_3477337"]
    excl_stab = stab.excluded.set_index("evidence_row_id")
    for aid in range(2372143, 2372149):
        assert excl_stab.loc[f"row_{aid}", "exclusion_reason"] == "non_pmhc_stability_target"
        assert (
            excl_stab.loc[f"row_{aid}", "measured_complex_target"]
            == "tcr_pmhc_avidity_pentamer_staining"
        )
        assert float(excl_stab.loc[f"row_{aid}", "quantitative_value"]) > 0.0

    aff = prepare_affinity_training_data(df, species="all")
    assert list(aff.accepted["evidence_row_id"]) == ["row_ic50_22737070"]

    # Drift detection if upstream changes reviewed assay endpoint
    drifted = df[df["evidence_row_id"].eq("row_2372146")].copy()
    drifted["response_measured"] = "dissociation constant KD"
    reviewed_drift = review_binding_targets(drifted)
    assert (
        reviewed_drift.iloc[0]["target_review_status"]
        == "upstream_target_changed_requires_rereview"
    )


# ── #1191: Derive pathway/stages from assay_preparation on binding/stability ─


@pytest.mark.parametrize(
    ("default_pathway", "suffix"),
    [("purified_mhc_binding", "binding"), ("purified_mhc_stability", "stability")],
)
def test_harmonize_binding_like_frame_preserves_mixed_preparations_1191(
    default_pathway: str, suffix: str
):
    """#1191: cellular, lysate, and unknown preparations within a single PMID (e.g.
    PMID 19734234 Ishizuka 2009) are never mislabeled as purified_mhc_*."""
    frame = pd.DataFrame(
        [
            {
                "evidence_row_id": "r_purified",
                "pmid": 19734234,
                "peptide": "SLYNTVATL",
                "allele": "HLA-A*02:01",
                "assay_preparation": "purified_mhc",
                "assay_method": "purified MHC/competitive/radioactivity",
                "measurement_value": 12.0,
                "measurement_unit": "nM",
                "measurement_kind": "ic50",
                "measurement_inequality": "=",
            },
            {
                "evidence_row_id": "r_cellular",
                "pmid": 19734234,
                "peptide": "GILGFVFTL",
                "allele": "HLA-A*02:01",
                "assay_preparation": "cellular_mhc",
                "assay_method": "cellular MHC/competitive/fluorescence",
                "measurement_value": 45.0,
                "measurement_unit": "nM",
                "measurement_kind": "ic50",
                "measurement_inequality": "=",
            },
            {
                "evidence_row_id": "r_lysate",
                "pmid": 19734234,
                "peptide": "NLVPMVATV",
                "allele": "HLA-A*02:01",
                "assay_preparation": "lysate_mhc",
                "assay_method": "lysate MHC/direct/radioactivity",
                "measurement_value": 80.0,
                "measurement_unit": "nM",
                "measurement_kind": "ic50",
                "measurement_inequality": "=",
            },
            {
                "evidence_row_id": "r_unknown",
                "pmid": 19734234,
                "peptide": "ELAGIGILTV",
                "allele": "HLA-A*02:01",
                "assay_preparation": "unknown",
                "assay_method": "binding assay",
                "measurement_value": 100.0,
                "measurement_unit": "nM",
                "measurement_kind": "ic50",
                "measurement_inequality": "=",
            },
        ]
    )
    out = _harmonize_binding_like_frame(frame, default_pathway).set_index("evidence_row_id")
    assert len(out) == 4
    assert out.loc["r_purified", "processing_pathway"] == f"purified_mhc_{suffix}"
    assert "plc_tapasin_editing" in out.loc["r_purified", "excluded_processing_stages"]
    assert out.loc["r_cellular", "processing_pathway"] == f"cellular_mhc_{suffix}"
    assert "plc_tapasin_editing" not in out.loc["r_cellular", "excluded_processing_stages"]
    assert "mhc_binding" in out.loc["r_cellular", "included_processing_stages"]
    assert out.loc["r_lysate", "processing_pathway"] == f"lysate_mhc_{suffix}"
    assert "proteasome" in out.loc["r_lysate", "excluded_processing_stages"]
    assert out.loc["r_unknown", "processing_pathway"] == "unknown"
    assert out.loc["r_unknown", "included_processing_stages"] == ""
    assert out.loc["r_unknown", "excluded_processing_stages"] == ""
    # Values and row identities preserved verbatim
    assert out["measurement_value"].tolist() == [12.0, 45.0, 80.0, 100.0]


def test_verify_training_corpus_rejects_contradictory_prep_and_pathway(tmp_path: Path):
    """#1191: verify_training_corpus catches cellular_mhc labeled purified_mhc_binding."""
    import json

    from hitlist.provenance import file_digest

    # Minimal valid-enough binding_affinity + ms_presentation + samples + alleles manifest
    out = tmp_path / "corpus"
    out.mkdir()
    pd.DataFrame(
        [
            {
                "sample_id": "pmid1:abc",
                "study_id": "pmid:1",
                "pmid": 1,
                "peptide": "SLYNTVATL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "processing_pathway": "endogenous_whole_cell",
                "included_processing_stages": "mhc_binding",
                "excluded_processing_stages": "",
                "active_machinery": "",
                "absent_machinery": "",
                "split_partition": "train",
            }
        ]
    ).to_parquet(out / "ms_presentation.parquet", index=False)
    pd.DataFrame([{"sample_id": "pmid1:abc"}]).to_parquet(out / "samples.parquet", index=False)
    pd.DataFrame([{"allele": "HLA-A*02:01"}]).to_parquet(out / "alleles.parquet", index=False)
    pd.DataFrame(
        [
            {
                "study_id": "pmid:19734234",
                "pmid": 19734234,
                "peptide": "GILGFVFTL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "assay_preparation": "cellular_mhc",
                "processing_pathway": "purified_mhc_binding",
                "included_processing_stages": "mhc_binding",
                "excluded_processing_stages": "proteasome",
                "active_machinery": "",
                "absent_machinery": "",
                "split_partition": "train",
                "measurement_value": 45.0,
                "measurement_unit": "nM",
                "measurement_kind": "ic50",
                "measurement_raw": "45.0",
                "measurement_inequality": "=",
                "value_status": "observed",
                "lod_basis": "not_applicable",
            }
        ]
    ).to_parquet(out / "binding_affinity.parquet", index=False)

    files_meta = {}
    for fname in (
        "ms_presentation.parquet",
        "binding_affinity.parquet",
        "samples.parquet",
        "alleles.parquet",
    ):
        p = out / fname
        df = pd.read_parquet(p)
        d = file_digest(p)
        files_meta[fname] = {
            "sha256": d["sha256"],
            "size_bytes": d["size_bytes"],
            "n_rows": len(df),
            "columns": list(df.columns),
        }
    manifest = {
        "schema_version": 2,
        "files": files_meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="contradictory"):
        verify_training_corpus(out)
