"""Regression tests for the final #14 non-human MS curation wave (all 46 remaining mouse cohorts)."""

from __future__ import annotations

import pytest

from hitlist.curation import load_pmid_overrides

NONHUMAN_FINAL_WAVE_14_PMIDS = (
    33649389,  # Darrigrand 2021 — MCA205 +/- IP2 splicing inhibitor
    32069316,  # Welsh 2020 — C57BL/6 splenic B-cell H2-O (HLA-DO) WT vs KO
    21913724,  # Bozzacco 2011 — Flt3L splenic DC & B cell I-Ad
    16479539,  # Suri 2006 — H2-Kd TAP-proficient vs TAP-deficient RMA-S & T2
    11465105,  # Dongre 2001 — C57BL/6 B-cell & macrophage I-Ab
    34880863,  # Kischkel 2021 — C57BL/6 BMDC & BMDM H. capsulatum I-Ab
    19892989,  # Wang 2009 — RMA H2-Kb
    17322886,  # Felix 2007 — CH27 H2-IEk
    39232399,  # Karunakaran 2024 — C57BL/6 BMDC M. bovis BCG MHC-I & II
    39475096,  # Li 2024 — BALB/c A20 H. pylori + PRR adjuvants
    11801660,  # Suri 2002 — M12.C3 I-Ag7 vs I-Ag7PD mutant
    42263117,  # Wu 2026 — BALB/c lung macrophage Ascaris suum
    16393994,  # Felix 2006 — B6P.C3 H2-IEp
    39693359,  # Versteeg 2024 — MC57G T. cruzi H2-Kb/Db
    25738816,  # Karunakaran 2015 — C57BL/6 & C3H BMDC C. muridarum
    18322192,  # Suri 2008 — NIT-1 CIITA I-Ag7
    12756272,  # Seamons 2003 — B10.PL splenocyte I-Au
    21296978,  # Yu 2011 — C57BL/6 BMDC live vs dead C. muridarum
    26491077,  # Mou 2015 — C57BL/6 BMDC L. major
    32923109,  # Hos 2019 — MC-38 H2-Kb/Db neoepitopes
    12682304,  # Suri 2003 — NOD APC I-Ad
    1319610,  # Hunt 1992 — A20-1.11 I-Ad
    23382674,  # Croft 2013 — DC2.4 VACV WR H2-Kb
    10930627,  # Vidal 2000 — CH27mHEL/Hb(64-76) I-Ek
    31156619,  # Mohsen 2019 — B16F10 H2-Kb/Db
    32002300,  # DeVette 2020 — FVB MMTV-PyMT & HeLa-PyMT H2-Dq
    9064319,  # Tallquist 1996 — H2-Kbm8 thymus & T2-Kbm3 mutant
    9285407,  # Hu 1997 — 427.1 TEC H2-Db
    12209622,  # Munz 2002 — M12-C3.A4 I-Ag7
    39140726,  # Danner 2024 — C57BL/6 WT & Il10-/- B. burgdorferi I-Ab
    23933335,  # Cayabyab 2013 — C57BL/6 splenocyte M. tuberculosis H2-Kb/Db
    37429053,  # Arredondo-Hernandez 2023 — JAWS II M. avium I-Ab
    16002697,  # Giabbai 2005 — Drosophila soluble mouse CD1d lipid
    34741035,  # Ebrahimi-Nik 2021 — BALB/c BMDC 18-mer pulsed H2-Kd
    10368978,  # Brockman 1999 — C57BL/6 heart T. cruzi H2-Kb
    12616489,  # Saibil 2003 — 2A9 TEC H2-Db
    30723585,  # Vormehr 2019 — CT26.WT H2-Kd
    1656278,  # Rudensky 1991 — LB27.4 I-Ab
    9710225,  # Dick 1998 — P815 H2-Kd SYFPEITHI
    11017099,  # Reiser 2000 — RMA-S TAP-deficient H2-Kb
    11581311,  # Sasada 2001 — C57BL/6 thymocyte H2-Kb
    12960169,  # Zhong 2003 — EL4 PR8 H2-Db
    14722359,  # Park 2004 — soluble mouse CD1d phosphatidylinositol
    27977791,  # Dekhtiarenko 2016 — C57BL/6 LSEC MCMV H2-Db
    31213507,  # Ziffels 2019 — CT26 CAIX H2-Dd
    35008270,  # Nagaoka 2021 — YTN2 gastric cancer H2-Kb
)


@pytest.mark.parametrize("pmid", NONHUMAN_FINAL_WAVE_14_PMIDS)
def test_nonhuman_wave_14_entry_present_and_typed(pmid: int):
    overrides = load_pmid_overrides()
    assert pmid in overrides
    entry = overrides[pmid]
    assert entry["species"] == "Mus musculus"
    samples = entry.get("ms_samples") or []
    assert samples
    if len(samples) > 1:
        assert entry.get("arm_resolution")
        assert len(entry.get("arm_resolution_note") or "") > 40
    for sample in samples:
        assert sample.get("mhc"), f"PMID {pmid} sample {sample.get('sample_label')} missing mhc"
        assert sample.get("condition_id")
        assert sample.get("condition_evidence") == "primary_source"
        assert sample.get("condition_reference")


def test_nonhuman_wave_14_key_mechanistic_and_typing_annotations():
    overrides = load_pmid_overrides()

    # Welsh 2020: H2-O / HLA-DO WT vs KO contrast
    welsh_kos = {s.get("condition_knockout_genes") for s in overrides[32069316]["ms_samples"]}
    assert welsh_kos == {"none", "HLA-DO"}

    # Suri 2006: TAP-proficient vs TAP-deficient RMA-S and human T2-Kd
    suri_bgs = {s.get("condition_background") for s in overrides[16479539]["ms_samples"]}
    assert "TAP_deficient" in suri_bgs
    assert len(overrides[16479539]["ms_samples"]) == 4

    # Darrigrand 2021: splicing inhibitor IP2 contrast
    assert any(
        s.get("condition_drugs") == "isoginkgetin derivative IP2"
        for s in overrides[33649389]["ms_samples"]
    )

    # C57BL/6 class-only resolution to canonical alleles
    assert overrides[34880863]["ms_samples"][0]["mhc"] == "H2-AA*b/AB*b"
    assert {s["mhc"] for s in overrides[39232399]["ms_samples"]} == {
        "H2-K*b;H2-D*b",
        "H2-AA*b/AB*b",
    }
    assert overrides[37429053]["ms_samples"][0]["mhc"] == "H2-AA*b/AB*b"
    assert overrides[31213507]["ms_samples"][0]["mhc"] == "H2-D*d"

    # Mouse CD1d lipid studies explicitly marked non-classical + soluble_mhc
    arm_16002697 = overrides[16002697]["ms_samples"][0]
    assert arm_16002697["mhc_class"] == "non-classical"
    assert arm_16002697["mhc"] == "mouse-CD1d"
    assert arm_16002697["condition_mhc_context"] == "soluble_mhc"

    # Park 2004 (14722359) reconciles separate mouse-CD1d (NS0) and human-CD1d (.221) arms (#1687)
    arms_14722359 = {s["condition_id"]: s for s in overrides[14722359]["ms_samples"]}
    assert set(arms_14722359) == {
        "pmid_14722359_mouse_cd1d_lipid",
        "pmid_14722359_human_cd1d_lipid",
    }
    assert arms_14722359["pmid_14722359_mouse_cd1d_lipid"]["mhc_class"] == "non-classical"
    assert arms_14722359["pmid_14722359_mouse_cd1d_lipid"]["mhc"] == "mouse-CD1d"
    assert (
        arms_14722359["pmid_14722359_mouse_cd1d_lipid"]["condition_mhc_context"]
        == "mhc_transfectant;soluble_mhc"
    )
    assert arms_14722359["pmid_14722359_human_cd1d_lipid"]["mhc_class"] == "non-classical"
    assert arms_14722359["pmid_14722359_human_cd1d_lipid"]["mhc"] == "human-CD1d"
    assert arms_14722359["pmid_14722359_human_cd1d_lipid"]["species"] == "Homo sapiens"
    assert (
        arms_14722359["pmid_14722359_human_cd1d_lipid"]["condition_mhc_context"]
        == "mhc_transfectant;soluble_mhc"
    )


@pytest.mark.integration
def test_zero_uncurated_nonhuman_ms_pmids_remain(full_observations_df):
    curated = set(load_pmid_overrides().keys())
    nonhuman = full_observations_df[
        full_observations_df["mhc_species"].astype("string") != "Homo sapiens"
    ]
    uncurated_pmids = sorted(
        {int(p) for p in nonhuman["pmid"].dropna().unique() if int(p) not in curated}
    )
    assert uncurated_pmids == [], f"Uncurated non-human MS PMIDs remain: {uncurated_pmids}"
