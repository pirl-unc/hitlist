"""Unit and regression tests for physical assay covariates and Tm/Td50 separation (#1615, #1192, #1252)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from hitlist.model_training import (
    KINETIC_STABILITY_ENDPOINTS,
    prepare_affinity_training_data,
    prepare_stability_training_data,
)
from hitlist.stability_context import (
    PHYSICAL_COVARIATE_COLUMNS,
    STABILITY_COVARIATE_COLUMNS,
    attach_physical_assay_covariates,
    extract_biophysical_covariates,
)
from hitlist.training_corpus import export_training_corpus, verify_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle


def test_thermal_endpoints_uncertainties_and_deltas_never_enter_assay_temperature_c() -> None:
    """#1192 controls: +/- uncertainty, delta Tm, Tm readout, and C-terminal never leak."""
    # assay/2751476 (PMID 26983786): +/- 0.9°C uncertainty
    unc = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments=(
            "The thermal stability of the epitope/HLA-B*07:02 complex was determined. "
            "There was no significant differences in stability detected between the "
            "RL9\u2013HLA-B*07:02 complex (63.8 ± 0.9°C) and the RFL9\u2013HLA-B*07:02 complex."
        ),
        mhc_class="I",
    )
    assert unc.assay_temperature_c is None
    assert unc.assay_temperature_status == "thermal_endpoint_not_condition"
    assert unc.thermal_endpoint_subtype == "td50"
    assert unc.assay_protocol == "other_stability_protocol"

    # assay/2073391 (PMID 24395804): reduced by 10 °C delta
    delta = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="Mutations Y9H and Y9N at p9 of CTELKLSDY reduced the thermal stability by 10 °C.",
        mhc_class="I",
    )
    assert delta.assay_temperature_c is None
    assert delta.assay_temperature_status == "thermal_endpoint_not_condition"

    # assay/1779827 (PMID 9741848): 44.9 C denaturation endpoint itself
    endpoint = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments=(
            "Modification of the N-terminal residue reduced the thermal denaturation "
            "temperature of the epitope/HLA-A*0201 complex to 44.9 C compared to 64.9 C."
        ),
        mhc_class="I",
    )
    assert endpoint.assay_temperature_c is None
    assert endpoint.assay_temperature_status == "thermal_endpoint_not_condition"

    # assay/1778392: folding transition at 43.1ºC (CD melting transition, not assay temp)
    trans = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments=(
            "The epitope/A2 complex showed two denaturation transitions, one folding "
            "transition at 43.1ºC and a transition around 73ºC, as measured by CD spectroscopy."
        ),
        mhc_class="I",
    )
    assert trans.assay_temperature_c is None
    assert trans.assay_temperature_status == "thermal_endpoint_not_condition"
    assert trans.thermal_endpoint_subtype == "tm_cd"
    assert trans.assay_protocol == "cd_tm"

    # assay/1461222: "3 C-terminal Glu's" must never parse as 3.0°C
    cterm = extract_biophysical_covariates(
        assay_method="purified MHC/competitive/radioactivity",
        response_measured="half maximal inhibitory concentration (IC50)",
        assay_comments="Addition of 3 C-terminal Glu's also increased the binding.",
        mhc_class="II",
        allow_protocol_defaults=False,
    )
    assert cterm.assay_temperature_c is None
    assert cterm.assay_temperature_status == "unreported"


def test_reported_vs_protocol_default_vs_ambiguous_conditions_1252() -> None:
    """#1252 controls: U+00BA notation, SPA protocol defaults, and multi-condition ambiguity."""
    # assay/3477299 (PMID 21937447): U+00BA ºC notation
    deg_ord = extract_biophysical_covariates(
        assay_method="binding assay",
        response_measured="off rate",
        assay_comments="The dissociation of the epitope from HLA-A*02 at 37ºC was measured by fluorescence anisotropy.",
        mhc_class="I",
    )
    assert deg_ord.assay_temperature_c == 37.0
    assert deg_ord.assay_temperature_status == "reported"

    # assay/1634933 (PMID 16868084): both pH 5.5 and pH 7, presence or absence of HLA-DM
    multi_dm = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="half life",
        assay_comments=(
            "Assays were performed in the conditions of the endosomal compartment "
            "(acidic, pH 5.5) or at the cell surface (neutral, pH 7), in the presence "
            "or absence of soluble HLA-DM."
        ),
        mhc_class="II",
    )
    assert multi_dm.assay_ph is None
    assert multi_dm.assay_ph_status == "ambiguous_multiple"
    assert multi_dm.catalyst_context == "ambiguous"
    assert multi_dm.catalyst_context_status == "ambiguous_multiple"

    # SPA default clearly marked protocol_default (not reported)
    spa = extract_biophysical_covariates(
        assay_method="scintillation proximity assay",
        response_measured="half life",
        source="netmhcstabpan",
        mhc_class="I",
    )
    assert spa.assay_temperature_c == 37.0
    assert spa.assay_temperature_status == "protocol_default"
    assert spa.catalyst_context == "none"
    assert spa.catalyst_context_status == "protocol_default"
    assert spa.assay_floor_value == 0.0
    assert spa.assay_floor_status == "protocol_default"

    # Coordinated multi-pH and multi-temperature comments remain NaN / ambiguous_multiple
    for ph_text in (
        "Similar results were obtained at pH 5 and pH 7.",
        "Measurement was done at pH 7 and 5.5 with similar results.",
        "Binding at pH 5.0 (20000nM) and 7.4 (40000nM).",
    ):
        cov = extract_biophysical_covariates(assay_comments=ph_text, allow_protocol_defaults=False)
        assert cov.assay_ph is None and cov.assay_ph_status == "ambiguous_multiple"

    for t_text in (
        "Measured by fluorescence polarization at 26ºC or 32ºC.",
        "Determined at different temperatures (4-37ºC).",
    ):
        cov = extract_biophysical_covariates(assay_comments=t_text, allow_protocol_defaults=False)
        assert cov.assay_temperature_c is None
        assert cov.assay_temperature_status == "ambiguous_multiple"


def test_continuous_covariates_incubation_salt_conc_and_thermal_subtypes() -> None:
    """Extracts verified incubation_time_min, salt_mm, peptide_conc_um, and direct Tm subtypes."""
    cd_salt = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="The thermal stability of the epitope/HLA-A2 complex in 75 mM NaCl was determined by CD spectroscopy.",
        mhc_class="I",
    )
    assert cd_salt.salt_mm == pytest.approx(75.0)
    assert cd_salt.salt_mm_status == "reported"
    assert cd_salt.thermal_endpoint_subtype == "tm_cd"
    assert cd_salt.assay_protocol == "cd_tm"

    dsf = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="The Tm of the pMHC complex was determined by differential scanning fluorimetry.",
        mhc_class="I",
    )
    assert dsf.thermal_endpoint_subtype == "tm_dsf"
    assert dsf.assay_protocol == "dsf_tm"

    dsc = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="Thermal stability measured by differential scanning calorimetry (DSC).",
        mhc_class="I",
    )
    assert dsc.thermal_endpoint_subtype == "tm_dsc"
    assert dsc.assay_protocol == "dsc_tm"

    # Binding affinity comment with peptide conc + incubation time + pH + temp
    aff_cov = extract_biophysical_covariates(
        assay_method="cellular MHC/direct/fluorescence",
        response_measured="half maximal inhibitory concentration (IC50)",
        assay_comments="T2 cells were incubated with 100uM of the indicated peptide for 16 h at 37&#186;C at pH 5.5.",
        mhc_class="I",
        allow_protocol_defaults=False,
    )
    assert aff_cov.peptide_conc_um == pytest.approx(100.0)
    assert aff_cov.peptide_conc_status == "reported"
    assert aff_cov.incubation_time_min == pytest.approx(960.0)
    assert aff_cov.incubation_time_status == "reported"
    assert aff_cov.assay_temperature_c == pytest.approx(37.0)
    assert aff_cov.assay_temperature_status == "reported"
    assert aff_cov.assay_ph == pytest.approx(5.5)
    assert aff_cov.assay_ph_status == "reported"

    # IC50 threshold must NEVER be parsed as peptide_conc_um; t1/2 must NEVER be incubation_time_min
    cutoff = extract_biophysical_covariates(
        assay_comments=(
            "Active versus inactive peptides were based on an upper 1000nM IC50 threshold. "
            "The t1/2 for non-pulsed cells was 30 min."
        ),
        allow_protocol_defaults=False,
    )
    assert cutoff.peptide_conc_um is None and cutoff.peptide_conc_status == "unreported"
    assert cutoff.incubation_time_min is None and cutoff.incubation_time_status == "unreported"


def test_prepare_affinity_stability_and_training_corpus_export_physical_covariates(
    tmp_path,
) -> None:
    """Both binding_affinity.parquet and pmhc_stability.parquet export physical covariates."""
    rows = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "evidence_row_id": "aff_ph55",
                "peptide": "PKYVKQNTLKLAT",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "quantitative_value": 45.0,
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "assay_comments": "Measurement was done at pH 5.5 after 72 hours at 37°C; peptide (150 uM).",
                "pmid": "11111111",
            },
            {
                "evidence_kind": "binding",
                "evidence_row_id": "stab_dsf",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "50% dissociation temperature",
                "quantitative_value": 62.5,
                "measurement_units": "°C",
                "measurement_inequality": "=",
                "assay_comments": "Measured by differential scanning fluorimetry in 150 mM NaCl at pH 7.4.",
                "pmid": "22222222",
            },
        ]
    )

    aff = prepare_affinity_training_data(rows, species="all").accepted
    assert set(PHYSICAL_COVARIATE_COLUMNS) <= set(aff.columns)
    assert math.isclose(aff.loc[0, "assay_ph"], 5.5)
    assert aff.loc[0, "assay_ph_status"] == "reported"
    assert math.isclose(aff.loc[0, "assay_temperature_c"], 37.0)
    assert aff.loc[0, "assay_temperature_status"] == "reported"
    assert math.isclose(aff.loc[0, "incubation_time_min"], 4320.0)
    assert aff.loc[0, "incubation_time_status"] == "reported"
    assert math.isclose(aff.loc[0, "peptide_conc_um"], 150.0)
    assert aff.loc[0, "peptide_conc_status"] == "reported"

    stab = prepare_stability_training_data(
        rows, endpoints=KINETIC_STABILITY_ENDPOINTS, species="all"
    ).accepted
    assert set(STABILITY_COVARIATE_COLUMNS) <= set(stab.columns)
    assert stab.loc[0, "thermal_endpoint_subtype"] == "tm_dsf"
    assert math.isclose(stab.loc[0, "salt_mm"], 150.0)
    assert stab.loc[0, "salt_mm_status"] == "reported"
    assert math.isclose(stab.loc[0, "assay_ph"], 7.4)
    assert pd.isna(stab.loc[0, "assay_temperature_c"])

    # Empty frame preserves exact dtypes
    empty_aff = attach_physical_assay_covariates(pd.DataFrame(), is_stability=False)
    assert list(empty_aff.columns) == list(PHYSICAL_COVARIATE_COLUMNS)

    # Full training_corpus export + verification preserves all physical columns
    bundle, pa_path, qms_path = _write_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "corpus"
    export_training_corpus(
        out_dir,
        bundle_dir=bundle,
        processing_assays_file=pa_path,
        quantitative_ms_file=qms_path,
    )
    assert verify_training_corpus(out_dir)["verified"] is True
    ba_out = pd.read_parquet(out_dir / "binding_affinity.parquet")
    st_out = pd.read_parquet(out_dir / "pmhc_stability.parquet")
    assert set(PHYSICAL_COVARIATE_COLUMNS) <= set(ba_out.columns)
    assert set(STABILITY_COVARIATE_COLUMNS) <= set(st_out.columns)
