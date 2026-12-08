"""Regression tests for the #13 mouse MS curation batch and #36695776 chicken BF2 resolution."""

from __future__ import annotations

import pytest

from hitlist.curation import load_pmid_overrides

MOUSE_BATCH_13_PMIDS = (
    36583994,  # BALB/c Brucella (I + II)
    20484733,  # de Verteuil 2010 — Psmb8/Psmb10 dKO BMDCs
    20173027,  # Blanchard 2010 — ERAAP/ERAP1 KO splenocytes
    18299400,  # Fortier 2008 — EL4 vs normal thymocytes
    33822842,  # Wan 2021 — NOD blood B-cell I-Ag7
    21952136,  # Caron 2011 — EL4 + rapamycin
    38689020,  # NIT-1 NOD beta cell ER stress
    28935714,  # Draheim 2017 — MutuDC Plasmodium berghei MHC-II
    23386199,  # ERAP1 KO + TAP1 KO splenocyte MHC-II
    18250455,  # Karunakaran 2008 — BMDC Chlamydia muridarum (I + II)
    20485683,  # GILT/IFI30 KO splenocyte MHC-II
    31361958,  # TAP1 KO splenocyte MHC-I
    41417904,  # C57BL/6 VACV multi-cell-type MHC-I
    19224205,  # C57BL/6 healthy splenocyte MHC-I
    30718433,  # Croft 2019 — DC2.4 VACV MHC-I
)


@pytest.mark.parametrize("pmid", MOUSE_BATCH_13_PMIDS)
def test_mouse_curation_13_entry_present_and_typed(pmid: int):
    overrides = load_pmid_overrides()
    assert pmid in overrides
    entry = overrides[pmid]
    assert entry["species"] == "Mus musculus"
    assert entry.get("arm_resolution")
    samples = entry.get("ms_samples") or []
    assert samples
    for sample in samples:
        assert sample.get("mhc"), f"PMID {pmid} sample {sample.get('sample_label')} missing mhc"
        assert sample.get("condition_id")
        assert sample.get("condition_status") == "annotated"


def test_mouse_curation_13_apm_knockouts_and_drugs():
    overrides = load_pmid_overrides()

    # de Verteuil 2010: LMP7/MECL-1 double KO + non-classical H2-Q1/Q2
    dko_arms = overrides[20484733]["ms_samples"]
    assert any(s.get("condition_knockout_genes") == "PSMB10;PSMB8" for s in dko_arms)
    assert any(s.get("mhc_class") == "non-classical" for s in dko_arms)

    # Blanchard 2010: ERAAP/ERAP1 KO
    assert any(
        s.get("condition_knockout_genes") == "ERAP1" for s in overrides[20173027]["ms_samples"]
    )

    # PMID 23386199: ERAP1 KO and TAP1 KO on Class II I-Ab (plus explicit WT "none")
    ko_genes_23386199 = {
        s.get("condition_knockout_genes")
        for s in overrides[23386199]["ms_samples"]
        if s.get("condition_knockout_genes")
    }
    assert ko_genes_23386199 == {"ERAP1", "TAP1", "none"}

    # PMID 20485683: GILT/IFI30 KO
    assert any(
        s.get("condition_knockout_genes") == "IFI30" for s in overrides[20485683]["ms_samples"]
    )

    # PMID 31361958: TAP1 KO
    assert any(
        s.get("condition_knockout_genes") == "TAP1" for s in overrides[31361958]["ms_samples"]
    )

    # Caron 2011: rapamycin drug perturbation
    assert all(s.get("condition_drugs") == "rapamycin" for s in overrides[21952136]["ms_samples"])


def test_han_2023_chicken_bf2_arms_use_ipd_mhc_alleles():
    entry = load_pmid_overrides()[36695776]
    assert entry["arm_resolution"] == "resolved"
    arms = {s["condition_id"]: s for s in entry["ms_samples"]}
    assert arms["b15_chicken_cells_bf2_1501"]["mhc"] == "Gaga-BF2*015:01"
    assert arms["b19_chicken_cells_bf2_1901"]["mhc"] == "Gaga-BF2*015:02"
    assert arms["mdcc_265l_b19_lymphoblastoid_bf2_1901"]["mhc"] == "Gaga-BF2*015:02"
