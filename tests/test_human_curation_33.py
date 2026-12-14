"""Regression tests for the #33 top-46 remaining uncurated Homo sapiens MS curation wave."""

from __future__ import annotations

import pytest

from hitlist.curation import load_pmid_overrides

HUMAN_WAVE_33_PMIDS = (
    31908851,  # Bettencourt 2020 — THP-1 BCG
    12042320,  # Ramos 2002 — C1R B*27:05 vs B*27:09
    11466336,  # Luckey 2001 — proteasome inhibitors 721 & C1R
    18160138,  # Stodulkova 2008 — PBMC B*27:05
    31276466,  # Lorente 2019 — HOM-2 & JY rVACV-CHIKV
    21467215,  # van Haren 2011 — moDC FVIII
    30001391,  # Nyambura 2018 — THP-1 L. donovani
    12750860,  # Buchsbaum 2003 — soluble HLA-C*04:01 (published Cw*0402; IPD-IMGT/HLA deleted alias)
    31560392,  # de Wit 2020 — PBMC Mumps virus
    27058226,  # Kowalewski 2016 — U266B1 & MM.1S carfilzomib
    15944288,  # Sesma 2005 — 721.220 B*27:05 mTpn vs hTpn
    17975675,  # Wahlstrom 2007 — sarcoidosis BAL DRB1*03:01
    28352266,  # Sim 2017 — 721.221 C*05:01
    26579122,  # Schellens 2015 — B-LCL Measles virus
    27550523,  # Malaker 2017 — 1363mel HLA-DR glycopeptides
    26944932,  # van Lummel 2016 — moDC islet autoantigens
    34638844,  # Lorente 2021 — C1R-B*27:05 VACV acid-stripped
    20220067,  # Hinrichs 2010 — soluble A*30:01 vs A*30:14L
    28329770,  # Khodadoust 2017 — mantle-cell lymphoma Ig neoantigens
    15004565,  # Lemmel 2004 — Awells & normal vs carcinoma colon
    34093574,  # Illing 2021 — C1R-B*57:01 abacavir kinetics
    36582233,  # Srivastava 2022 — HBV HCC liver
    10513815,  # Lamas 1999 — C1R B*27:05
    24244658,  # van Haren 2013 — moDC FVIII vs OVA
    23646949,  # Zhang 2013 — B*13:01
    16115862,  # Merino 2005 — C1R B*14:02 / B*14:03 / B*27:05
    28314751,  # Malaker 2017 — leukemia O-GlcNAc B*07:02
    39919903,  # Tiniakou 2025 — moDC HMGCR
    18802091,  # Escobar 2008 — monoallelic K562 B*35 panel
    22009320,  # Badrinath 2012 — 721.221 soluble B*44:08
    17308301,  # Marcilla 2007 — C1R-B*27:05 proteasome-dependent vs independent
    32244010,  # Lorente 2020 — JY HRSV HLA-DP2/DP4
    11875071,  # Sesma 2002 — C1R B*27:04 vs B*27:06
    36828807,  # Curran 2023 — moDC native vs citrullinated fibrinogen
    35459695,  # Maggi 2022 — RA synovial HLA-DR
    32928873,  # Azoury 2020 — ECN90 beta cells cytokine-stimulated
    15565337,  # Diaz 2005 — HLA-DPw2
    40138458,  # Salzler 2025 — TCRm HLA-A*02:01 tumors & lines
    15777939,  # Ovsyannikova 2005 — DRB1*03:01 EBV-LCL measles
    17547437,  # Philip 2007 — SKOV3-A2 & OVCAR3
    42378906,  # van de Wetering 2026 — K562/Ramos ACPA BCR neoepitopes
    37471146,  # Kanjana 2023 — Lyme arthritis synovial HLA-DR
    42490907,  # Catalan 2026 — RA synovial HLA-I
    29603667,  # Blatnik 2018 — CaSki HPV16 A*02:01
    11782012,  # Barnea 2002 — cancer line soluble HLA-A2/B7
    10562307,  # Peakman 1999 — Priess EBV-LCL IA-2ic DRB1*04:01
)


@pytest.mark.parametrize("pmid", HUMAN_WAVE_33_PMIDS)
def test_human_wave_33_entry_present_and_typed(pmid: int):
    overrides = load_pmid_overrides()
    assert pmid in overrides
    entry = overrides[pmid]
    assert entry["species"] == "Homo sapiens"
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


def test_human_wave_33_key_processing_and_typing_annotations():
    overrides = load_pmid_overrides()

    # Proteasome inhibitor studies (#1092)
    assert all(
        s.get("condition_drugs") == "proteasome_inhibitor"
        for s in overrides[11466336]["ms_samples"]
    )
    assert any(
        s.get("condition_drugs") == "proteasome_inhibitor"
        for s in overrides[17308301]["ms_samples"]
    )

    # Tapasin species editing (#1095)
    assert all(
        s.get("condition_overexpression_genes") == "TAPBP"
        for s in overrides[15944288]["ms_samples"]
    )

    # Abacavir drug remodeling + cell_line override (correcting IEDB healthy label)
    assert overrides[34093574]["override"] == "cell_line"
    assert any(s.get("condition_drugs") == "abacavir" for s in overrides[34093574]["ms_samples"])

    # Soluble MHC-I annotations + canonical HLA-C*04:01 (retired Cw*0402 alias, #1147)
    assert all(
        s.get("condition_mhc_context") == "soluble_mhc" for s in overrides[12750860]["ms_samples"]
    )
    assert overrides[12750860]["ms_samples"][0]["mhc"] == "HLA-C*04:01"
    assert all(
        s.get("condition_mhc_context") == "soluble_mhc" for s in overrides[20220067]["ms_samples"]
    )

    # JY HLA-DP & ECN90 genotype resolution
    assert (
        overrides[32244010]["ms_samples"][0]["mhc"]
        == "HLA-DPA1*01:03/DPB1*02:01;HLA-DPA1*01:03/DPB1*04:01"
    )
    assert (
        overrides[32928873]["ms_samples"][0]["mhc"]
        == "HLA-A*02:01;HLA-A*03:01;HLA-B*40:01;HLA-B*49:01;HLA-C*03:04;HLA-C*07:01"
    )
