"""Regression tests for #1204: preserve verbatim measurement text & stop deriving reported_lod from inequalities."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import model_training, training_corpus


def _binding_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "evidence_row_id": "row-1",
        "evidence_source_id": "src-1",
        "provenance_id": "prov-1",
        "provenance_status": "verified",
        "assay_iri": "http://www.iedb.org/assay/2683439",
        "reference_iri": "http://www.iedb.org/reference/1029999",
        "pmid": 26496773,
        "source": "iedb",
        "peptide": "SIINFEKL",
        "mhc_restriction": "HLA-A*02:01",
        "mhc_class": "I",
        "mhc_species": "Homo sapiens",
        "assay_method": "purified MHC/competitive/radioactivity",
        "response_measured": "dissociation constant KD",
        "quantitative_measurement": "7817",
        "quantitative_value": 7817.0,
        "measurement_units": "nM",
        "measurement_inequality": "=",
        "is_binding_assay": True,
        "evidence_kind": "binding",
    }
    row.update(overrides)
    return row


def test_1204_preserves_verbatim_source_token_and_raw_vs_normalized_operators():
    """IEDB assay 2683439 ('7817'), blank operators, and inclusive bounds survive verbatim (#1204)."""
    df = pd.DataFrame(
        [
            # Exact integer string token "7817" (must not become "7817.0")
            _binding_row(
                evidence_row_id="r_2683439",
                assay_iri="http://www.iedb.org/assay/2683439",
                quantitative_measurement="7817",
                quantitative_value=7817.0,
                measurement_units="nM",
                measurement_inequality="=",
            ),
            # Blank raw operator (must stay "" in raw_measurement_inequality while normalized is "=")
            _binding_row(
                evidence_row_id="r_blank",
                assay_iri="http://www.iedb.org/assay/2683440",
                quantitative_measurement="0.050",
                quantitative_value=0.05,
                measurement_units="uM",
                measurement_inequality="",
            ),
            # Inclusive right bound ">=" (must stay ">=" in raw_measurement_inequality & right_censored_gte)
            _binding_row(
                evidence_row_id="r_gte",
                assay_iri="http://www.iedb.org/assay/2683441",
                quantitative_measurement="50000",
                quantitative_value=50000.0,
                measurement_units="nM",
                measurement_inequality=">=",
            ),
            # Inclusive left bound "<=" without LoD evidence
            _binding_row(
                evidence_row_id="r_lte",
                assay_iri="http://www.iedb.org/assay/2683442",
                quantitative_measurement="1.0",
                quantitative_value=1.0,
                measurement_units="nM",
                measurement_inequality="<=",
            ),
            # Kim 2014 strict "<" tight binder without detection-limit evidence
            _binding_row(
                evidence_row_id="r_kim_lt",
                assay_iri="https://github.com/openvax/mhcflurry/releases/download/pre-1.1/bdata.20130222.mhci.public.1.txt#line=105517",
                source="kim2014",
                pmid=25017736,
                response_measured="molar binding affinity (mixed IC50/EC50/KD)",
                quantitative_measurement="1.0",
                quantitative_value=1.0,
                measurement_units="nM",
                measurement_inequality="<",
            ),
        ]
    )

    sel = model_training.prepare_affinity_training_data(df, include_excluded=False)
    harm = training_corpus._harmonize_binding_like_frame(sel.accepted, "purified_mhc_binding")
    by_id = harm.set_index("evidence_row_id")

    assert len(by_id) == 5

    # Exact verbatim tokens preserved (no float re-serialization!)
    assert by_id.loc["r_2683439", "raw_measurement_text"] == "7817"
    assert by_id.loc["r_2683439", "measurement_raw"] == "7817"
    assert by_id.loc["r_2683439", "measurement_value"] == pytest.approx(7817.0)
    assert by_id.loc["r_blank", "measurement_raw"] == "0.050"
    assert by_id.loc["r_blank", "raw_measurement_unit"] == "uM"
    assert by_id.loc["r_blank", "measurement_unit"] == "nM"
    assert by_id.loc["r_blank", "measurement_value"] == pytest.approx(50.0)

    # Raw vs normalized operators and censoring_status preserved separately
    assert by_id.loc["r_blank", "raw_measurement_inequality"] == ""
    assert by_id.loc["r_blank", "measurement_inequality"] == "="
    assert by_id.loc["r_blank", "censoring_status"] == "unreported_operator_numeric"

    assert by_id.loc["r_gte", "raw_measurement_inequality"] == ">="
    assert by_id.loc["r_gte", "measurement_inequality"] == ">"
    assert by_id.loc["r_gte", "censoring_status"] == "right_censored_gte"

    assert by_id.loc["r_lte", "raw_measurement_inequality"] == "<="
    assert by_id.loc["r_lte", "measurement_inequality"] == "<"
    assert by_id.loc["r_lte", "censoring_status"] == "left_censored_lte"

    # Kim 2014 strict "<" without LoD evidence stays a usable bound, NEVER reported_lod / below_lod
    assert by_id.loc["r_kim_lt", "measurement_raw"] == "1.0"
    assert by_id.loc["r_kim_lt", "raw_measurement_inequality"] == "<"
    assert by_id.loc["r_kim_lt", "measurement_inequality"] == "<"
    assert by_id.loc["r_kim_lt", "censoring_status"] == "left_censored_lt"
    assert by_id.loc["r_kim_lt", "value_status"] == "observed"
    assert by_id.loc["r_kim_lt", "lod_basis"] == "not_applicable"
    assert by_id.loc["r_lte", "value_status"] == "observed"
    assert by_id.loc["r_lte", "lod_basis"] == "not_applicable"


def test_1204_scoped_lod_and_lloq_annotations_still_resolve_when_evidenced():
    """Rows carrying explicit scoped lod_value / lloq_value still classify below_lod / below_lloq."""
    df = pd.DataFrame(
        {
            "evidence_row_id": ["lod_evidenced", "lloq_evidenced", "bound_only", "missing_row"],
            "study_id": ["pmid:1", "pmid:1", "pmid:1", "pmid:1"],
            "allele": ["HLA-A*02:01"] * 4,
            "assay_preparation": ["purified_mhc"] * 4,
            "measurement_value": [0.5, 2.0, 1.0, float("nan")],
            "measurement_unit": ["min"] * 4,
            "measurement_kind": ["half_life"] * 4,
            "raw_measurement_text": ["0.5", "2.0", "1.0", ""],
            "raw_measurement_inequality": ["<", "<=", "<", ""],
            "measurement_inequality": ["<", "<", "<", ""],
            "lod_value": [0.5, float("nan"), float("nan"), float("nan")],
            "lloq_value": [float("nan"), 2.0, float("nan"), float("nan")],
        }
    )
    harm = training_corpus._harmonize_binding_like_frame(df, "purified_mhc_stability")
    by_id = harm.set_index("evidence_row_id")

    assert by_id.loc["lod_evidenced", "value_status"] == "below_lod"
    assert by_id.loc["lod_evidenced", "lod_basis"] == "reported_lod"

    assert by_id.loc["lloq_evidenced", "value_status"] == "below_lloq"
    assert by_id.loc["lloq_evidenced", "lod_basis"] == "reported_lloq"

    assert by_id.loc["bound_only", "value_status"] == "observed"
    assert by_id.loc["bound_only", "lod_basis"] == "not_applicable"

    assert by_id.loc["missing_row", "value_status"] == "missing"
    assert by_id.loc["missing_row", "lod_basis"] == "unreported_not_detected"


def test_1204_preserves_existing_unit_qc_flags_on_stability():
    """Preserving verbatim tokens and LoD semantics never drops unit_qc_flag (#1142, #1204)."""
    df = pd.DataFrame(
        [
            _binding_row(
                evidence_row_id="s_unit_qc",
                assay_iri="http://www.iedb.org/assay/9990001",
                reference_iri="http://www.iedb.org/reference/1014192",
                pmid=pd.NA,
                response_measured="half life",
                quantitative_measurement="24",
                quantitative_value=24.0,
                measurement_units="min",
                measurement_inequality="=",
            )
        ]
    )
    sel = model_training.prepare_stability_training_data(df, include_excluded=False)
    harm = training_corpus._harmonize_binding_like_frame(sel.accepted, "purified_mhc_stability")
    assert harm.loc[0, "measurement_raw"] == "24"
    assert harm.loc[0, "unit_qc_flag"] == "unit_suspect_hours_as_minutes"
    assert harm.loc[0, "lod_basis"] == "not_applicable"
