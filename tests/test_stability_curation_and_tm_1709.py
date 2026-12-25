"""Unit and regression tests for #1709, #1242, #1243, #1718, and #1615 stability expansion."""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from hitlist.binding_assay_context import (
    binding_target_review_registry,
    binding_unit_review_registry,
    refresh_binding_targets,
    review_binding_targets,
    review_binding_units,
)
from hitlist.binding_sources import (
    JAPPE_2020_DATASET,
    expand_stability_comparator_arms,
    jappe_2020_contract,
    load_pmc_open_stability_tables,
    scan_jappe_2020_thermostability,
)
from hitlist.downloads import FETCHABLE_DATASETS
from hitlist.model_training import (
    KINETIC_STABILITY_ENDPOINTS,
    prepare_stability_training_data,
)
from hitlist.stability_context import (
    extract_biophysical_covariates,
    qualify_stability_and_kinetics,
    stability_study_covariates_registry,
)


def test_pmid_22394599_proimmune_reveal_on_rate_excluded_from_stability_1718() -> None:
    """#1718: PMID 22394599 ProImmune REVEAL association t1/2_on excluded from mhc_stability."""
    reg = binding_target_review_registry()
    ids = {r["review_id"] for r in reg["reviews"]}
    assert "iedb:pmid22394599:proimmune_reveal_association_on_rate_half_time:v1" in ids

    df = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:1957061",
                "source": "iedb",
                "peptide": "AWPKMHTVNGYVNRS",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "quantitative_value": 25.8,
                "measurement_units": "min",
                "measurement_inequality": "=",
                "qualitative_measurement": "Positive-High",
                "pmid": 22394599,
                "reference_iri": "http://www.iedb.org/reference/1025139",
                "assay_iri": "http://www.iedb.org/assay/1957061",
                "assay_comments": "",
            },
            # Same paper non-half-life row (if any) must stay unflagged
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:1957061_ic50",
                "source": "iedb",
                "peptide": "AWPKMHTVNGYVNRS",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/competitive/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "quantitative_value": 50.0,
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "qualitative_measurement": "Positive",
                "pmid": 22394599,
                "reference_iri": "http://www.iedb.org/reference/1025139",
                "assay_iri": "http://www.iedb.org/assay/99999999",
                "assay_comments": "",
            },
        ]
    )
    reviewed = review_binding_targets(df)
    assert reviewed.loc[0, "measured_complex_target"] == "pmhc_association_on_rate_half_time"
    assert reviewed.loc[0, "target_review_status"] == "non_pmhc_stability_target_excluded"
    assert reviewed.loc[1, "measured_complex_target"] == "pmhc_complex"
    assert reviewed.loc[1, "target_review_status"] == "not_target_reviewed"

    # Refresh also catches pre-qualified rows whose target_review_status was previously not_target_reviewed.
    stale = df.copy()
    stale["target_review_status"] = "not_target_reviewed"
    stale["measured_complex_target"] = "pmhc_complex"
    refreshed = refresh_binding_targets(stale)
    assert refreshed.loc[0, "target_review_status"] == "non_pmhc_stability_target_excluded"

    # Stability selector routes it to excluded without dropping raw value.
    sel = prepare_stability_training_data(df.iloc[[0]], species="all")
    assert len(sel.accepted) == 0
    assert len(sel.excluded) == 1
    assert sel.excluded["exclusion_reason"].iloc[0] == "non_pmhc_stability_target"


def test_hla_dm_comparator_disambiguation_and_paired_arm_expansion_1242() -> None:
    """#1242: Intrinsic -HLA-DM primary rows separated from +1.0 uM HLA-DM comparator arms."""
    # Negative control: comparator mention in assay_comments => intrinsic primary (-HLA-DM).
    intrinsic = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="half life",
        assay_comments=(
            "The dissociation rate changed to 1510 in the presence of HLA-DM (DM), "
            "a nonclassical MHC II that also acts as a molecular chaperone."
        ),
        mhc_class="II",
    )
    assert intrinsic.catalyst_context == "none"
    assert intrinsic.catalyst_context_status == "reported_intrinsic_with_comparator"
    assert intrinsic.catalyst_conc_um is None

    # Positive control: primary measured WITH HLA-DM => catalyst_context == "hla_dm" + conc.
    catalyzed = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="half life",
        assay_comments=(
            "Dissociation measured in the presence of 1.0 uM HLA-DM at pH 5.5, 37 °C, 50 mM NaCl."
        ),
        mhc_class="II",
    )
    assert catalyzed.catalyst_context == "hla_dm"
    assert catalyzed.catalyst_context_status == "reported"
    assert catalyzed.catalyst_conc_um == pytest.approx(1.0)
    assert catalyzed.catalyst_conc_status == "reported"
    assert catalyzed.assay_ph == pytest.approx(5.5)
    assert catalyzed.assay_temperature_c == pytest.approx(37.0)
    assert catalyzed.salt_mm == pytest.approx(50.0)

    # Ambiguous control: presence or absence of HLA-DM stays ambiguous.
    ambig = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="half life",
        assay_comments="Measured in the presence or absence of soluble HLA-DM.",
        mhc_class="II",
    )
    assert ambig.catalyst_context == "ambiguous"
    assert ambig.catalyst_context_status == "ambiguous_multiple"

    # End-to-end paired arm expansion for PMID 22966084 (including footnote row 42 assay/2008724).
    raw = pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:2008709",
                "source": "iedb",
                "peptide": "ARHYGVNLNTLPLPNVDL",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "quantitative_measurement": "256",
                "quantitative_value": 256.0,
                "measurement_units": "min",
                "measurement_inequality": "=",
                "pmid": 22966084,
                "reference_iri": "http://www.iedb.org/reference/1026928",
                "assay_iri": "http://www.iedb.org/assay/2008709",
                "assay_location_in_reference": "Table II",
                "assay_comments": (
                    "The dissociation rate changed to 109 in the presence of HLA-DM (DM), "
                    "a nonclassical MHC II that also acts as a molecular chaperone."
                ),
            },
            {
                "evidence_kind": "binding",
                "evidence_row_id": "iedb:2008724",
                "source": "iedb",
                "peptide": "MNFCISMRYQSLIPRLVD",
                "mhc_restriction": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_species": "Homo sapiens",
                "is_binding_assay": True,
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half life",
                "quantitative_measurement": "2440",
                "quantitative_value": 2440.0,
                "measurement_units": "min",
                "measurement_inequality": "=",
                "pmid": 22966084,
                "reference_iri": "http://www.iedb.org/reference/1026928",
                "assay_iri": "http://www.iedb.org/assay/2008724",
                "assay_location_in_reference": "Figure 2 and Table II",
                "assay_comments": (
                    "The dissociation rate changed to 1510 in the presence of HLA-DM (DM), "
                    "a nonclassical MHC II that also acts as a molecular chaperone."
                ),
            },
        ]
    )
    expanded = expand_stability_comparator_arms(raw)
    assert len(expanded) == 4
    # Idempotency check: second call adds zero duplicate rows.
    assert len(expand_stability_comparator_arms(expanded)) == 4

    qual = qualify_stability_and_kinetics(expanded).set_index("evidence_row_id")
    assert qual.loc["iedb:2008709", "catalyst_context"] == "none"
    assert qual.loc["iedb:2008709", "assay_ph"] == pytest.approx(5.5)
    assert qual.loc["iedb:2008709", "assay_ph_status"] == "reported_study_scope"
    assert qual.loc["iedb:2008709", "assay_temperature_c"] == pytest.approx(37.0)
    assert qual.loc["iedb:2008709", "salt_mm"] == pytest.approx(50.0)
    assert qual.loc["iedb:2008709", "standardized_value"] == pytest.approx(256.0)

    assert qual.loc["iedb:2008709:hla_dm_arm", "catalyst_context"] == "hla_dm"
    assert qual.loc["iedb:2008709:hla_dm_arm", "catalyst_conc_um"] == pytest.approx(1.0)
    assert qual.loc["iedb:2008709:hla_dm_arm", "standardized_value"] == pytest.approx(109.0)
    assert qual.loc["iedb:2008724", "catalyst_context"] == "none"
    assert qual.loc["iedb:2008724:hla_dm_arm", "catalyst_context"] == "hla_dm"
    assert qual.loc["iedb:2008724:hla_dm_arm", "standardized_value"] == pytest.approx(1510.0)


def test_unit_conflict_reviews_for_1243_preserve_raw_values() -> None:
    """#1243: Flag PMID 22966084 T3, 21257290 T4 koff, and 36423003 T2 BoLA without rescaling."""
    reg = binding_unit_review_registry()
    review_ids = {r["review_id"] for r in reg["reviews"]}
    assert {
        "iedb:pmid22966084:table3_hours_vs_minutes:v1",
        "iedb:pmid21257290:table4_koff_3600x_scale_conflict:v1",
        "iedb:pmid36423003:table2_bola_hours_as_min:v1",
    } <= review_ids

    df = pd.DataFrame(
        [
            {
                "source": "iedb",
                "reference_iri": "http://www.iedb.org/reference/1026928",
                "assay_iri": "http://www.iedb.org/assay/2008863",
                "response_measured": "half life",
                "measurement_units": "min",
                "quantitative_value": 563.0,
            },
            {
                "source": "iedb",
                "reference_iri": "http://www.iedb.org/reference/1021697",
                "assay_iri": "http://www.iedb.org/assay/1820994",
                "response_measured": "off rate",
                "measurement_units": "1/s",
                "quantitative_value": 10.8,
            },
            {
                "source": "iedb",
                "reference_iri": "http://www.iedb.org/reference/1041699",
                "assay_iri": "http://www.iedb.org/assay/21969826",
                "response_measured": "half life",
                "measurement_units": "min",
                "quantitative_value": 31.74,
            },
            # PMID 36423003 blank/zero non-binder is NOT in the 18 positive assay_ids
            {
                "source": "iedb",
                "reference_iri": "http://www.iedb.org/reference/1041699",
                "assay_iri": "http://www.iedb.org/assay/21969786",
                "response_measured": "half life",
                "measurement_units": "min",
                "quantitative_value": math.nan,
            },
        ]
    )
    reviewed = review_binding_units(df)
    assert reviewed["unit_qc_flag"].tolist() == [
        "unit_suspect_header_vs_deposit_conflict",
        "unit_suspect_rate_scale_conflict",
        "unit_suspect_hours_as_minutes",
        "",
    ]
    # Raw values strictly untouched (no silent 60x / 3600x rescaling).
    assert reviewed.loc[0, "quantitative_value"] == pytest.approx(563.0)
    assert reviewed.loc[1, "quantitative_value"] == pytest.approx(10.8)
    assert reviewed.loc[2, "quantitative_value"] == pytest.approx(31.74)


def test_thermal_subtypes_study_covariates_and_pmc_open_stability_tables() -> None:
    """#1709 & #1615: Thermofluor/tryptophan subtypes, study covariates, and CC-BY PMC tables."""
    tf = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="The stability of HLA-DR1 was determined by a thermofluor assay.",
        mhc_class="II",
    )
    assert tf.thermal_endpoint_subtype == "tm_dsf"
    assert tf.assay_protocol == "dsf_tm"

    trp = extract_biophysical_covariates(
        assay_method="purified MHC/direct/fluorescence",
        response_measured="50% dissociation temperature",
        assay_comments="Assessed by thermal denaturation monitored by tryptophan fluorescence.",
        mhc_class="I",
    )
    assert trp.thermal_endpoint_subtype == "tm_fluorescence"

    study_reg = stability_study_covariates_registry()
    assert len(study_reg["studies"]) >= 10

    pmc_df = load_pmc_open_stability_tables()
    assert len(pmc_df) == 12
    sel = prepare_stability_training_data(
        pmc_df, endpoints=KINETIC_STABILITY_ENDPOINTS, species="all"
    )
    assert len(sel.accepted) == 12
    acc = sel.accepted.set_index("evidence_row_id")
    # Baumgartner 2012 pH 7.4 I-Ad half-lives converted h -> min
    assert acc.loc["PMC3471970:T2:LACK_WT", "measurement_value"] == pytest.approx(4200.0)
    assert acc.loc["PMC3471970:T2:LACK_WT", "assay_ph"] == pytest.approx(7.4)
    assert acc.loc["PMC3471970:T2:LACK_WT", "catalyst_context"] == "none"
    # HLA-E*01:03 nanoDSF Tm rows classified as tm_dsf with pH 8.0
    assert acc.loc["PMC10552778:T1:pp65_85_99", "measurement_value"] == pytest.approx(62.1)
    assert acc.loc["PMC10552778:T1:pp65_85_99", "thermal_endpoint_subtype"] == "tm_dsf"
    assert acc.loc["PMC10552778:T1:pp65_85_99", "assay_ph"] == pytest.approx(8.0)


def test_jappe_2020_contract_and_synthetic_zip_scanner(tmp_path: Path) -> None:
    """#1709: Jappe 2020 CC-BY 4.0 Tm + paired t1/2 scanner & download catalog registration."""
    assert JAPPE_2020_DATASET in FETCHABLE_DATASETS
    cfg = jappe_2020_contract()
    assert cfg["pmid"] == 33298915
    assert cfg["bundled"] is False
    assert len(cfg["excel_members"]) == 4

    def _xlsx_bytes(df: pd.DataFrame, sheet_name: str, *, pad_top: int = 0) -> bytes:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=pad_top)
        return buf.getvalue()

    zip_path = tmp_path / "jappe_synth.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "41467_2020_20166_MOESM6_ESM.xlsx",
            _xlsx_bytes(
                pd.DataFrame({"Ligand": ["SIFKAWAV", "SLGKVFGV"], "Tm": [55.8, 62.9]}), "A0201"
            ),
        )
        zf.writestr(
            "41467_2020_20166_MOESM7_ESM.xlsx",
            _xlsx_bytes(pd.DataFrame({"Ligand": ["HPRAPVLL", None], "Tm": [59.5, None]}), "B0702"),
        )
        zf.writestr(
            "41467_2020_20166_MOESM8_ESM.xlsx",
            _xlsx_bytes(
                pd.DataFrame(
                    {
                        "Ligand": ["FYEPQKGSIYL", "MPDDLLTTL"],
                        "Tm (A0201 data)": [60.5, 53.1],
                        "Tm (B0702 data)": [62.1, 63.4],
                    }
                ),
                "C0401",
            ),
        )
        zf.writestr(
            "41467_2020_20166_MOESM11_ESM.xlsx",
            _xlsx_bytes(
                pd.DataFrame({"Peptide": ["VLADQEVRL"], "t1/2": [3.5], "Tm": [58.0]}),
                "Suppl Fig 4",
                pad_top=2,
            ),
        )

    # Pinned digest verification rejects mismatched synthetic bytes.
    with pytest.raises(ValueError, match="digest mismatch"):
        scan_jappe_2020_thermostability(zip_path, verify_pinned_digest=True)

    df = scan_jappe_2020_thermostability(zip_path, verify_pinned_digest=False, classify_source=True)
    # 2 A0201 Tm + 1 B0702 Tm + 4 C0401 Tm (2 peptides x 2 backgrounds) + 1 A0201 t1/2 = 8 rows
    assert len(df) == 8
    sel = prepare_stability_training_data(df, endpoints=KINETIC_STABILITY_ENDPOINTS, species="all")
    assert len(sel.accepted) == 8
    tm_rows = sel.accepted[sel.accepted["measurement_kind"] == "thermal_stability"]
    t12_rows = sel.accepted[sel.accepted["measurement_kind"] == "half_life"]
    assert len(tm_rows) == 7
    assert (tm_rows["thermal_endpoint_subtype"] == "tm_thermal_ip_ms").all()
    assert (tm_rows["incubation_time_min"] == 10.0).all()
    assert len(t12_rows) == 1
    assert t12_rows["measurement_value"].iloc[0] == pytest.approx(210.0)
    assert t12_rows["assay_temperature_c"].iloc[0] == pytest.approx(37.0)
    # Competing-allele outlier note carried on MPDDLLTTL for HLA-C*04:01
    c04_outlier = df[(df["peptide"] == "MPDDLLTTL") & (df["mhc_restriction"] == "HLA-C*04:01")]
    assert len(c04_outlier) == 2
    assert c04_outlier["assay_comments"].str.contains("Supplementary Table 1").all()
    assert hashlib.sha256(zip_path.read_bytes()).hexdigest() != ""
