"""Regression tests for #18: MS acquisition metadata propagation & conservative multi-arm QC."""

from __future__ import annotations

import pandas as pd

from hitlist import export


def test_18_benchmark_studies_carry_curated_ms_acquisition_metadata():
    """All 6 special-method studies named in #18 carry primary-source acquisition fields."""
    samples = export.generate_ms_samples_table()

    # 32502341 (Pfammatter): TMT-labeled
    s_3250 = samples[samples["pmid"] == 32502341]
    assert not s_3250.empty
    assert set(s_3250["labeling"]) == {"TMT"}
    assert set(s_3250["search_engine"]) == {"PEAKS"}
    assert set(s_3250["fdr"]) == {"1%"}

    # 24715725 (Bourdetsky): SILAC DRiPs
    s_2471 = samples[samples["pmid"] == 24715725]
    assert set(s_2471["labeling"]) == {"SILAC"}
    assert set(s_2471["ip_antibody"]) == {"W6/32"}

    # 32488085 (Stopfer): hipMHC internal standards
    s_3248 = samples[samples["pmid"] == 32488085]
    assert any("hipMHC" in v for v in s_3248["labeling"])
    assert any("Percolator" in v for v in s_3248["fdr"])

    # 31495665 (Abelin): MAPTAC streptavidin pulldown + multi-arm labeling
    s_3149 = samples[samples["pmid"] == 31495665]
    tagged = s_3149[s_3149.condition_id.str.startswith("maptac_")]
    assert len(tagged) == 22
    assert tagged.ip_antibody.eq("").all()
    assert tagged.capture_matrix.eq("streptavidin").all()
    assert tagged.capture_tag.eq("MAPTAC").all()
    assert s_3149.loc[s_3149.condition_id.str.startswith("pbmc_"), "ip_antibody"].eq("tal1b5").all()
    assert {"SILAC", "label-free"} <= set(s_3149["labeling"])

    # 24616531 (Mommen): EThcD fragmentation
    s_2461 = samples[samples["pmid"] == 24616531]
    assert set(s_2461["fragmentation"]) == {"EThcD"}
    assert set(s_2461["fdr"]) == {"1%"}

    # 28834231 (Ritz): DIA acquisition
    s_2883 = samples[samples["pmid"] == 28834231]
    assert any("DIA" in v for v in s_2883["acquisition_mode"])
    assert set(s_2883["fdr"]) == {"1%"}


def test_18_export_propagates_fdr_and_search_engine_and_does_not_fabricate_multi_arm_or_binding(
    monkeypatch,
):
    """Verify #18 export contract across:
    1. Curated single-arm / unanimous-arm MS row -> propagates search_engine & fdr.
    2. Unresolved multi-arm MS row whose arms disagree on fdr/labeling -> blanked,
       NOT overwritten by study-level fallback.
    3. Binding row in generate_training_table() -> search_engine == "" and fdr == "".
    """
    fake_overrides = {
        990001: {
            "study_label": "SingleArmStudy",
            "instrument": "Q Exactive HF",
            "acquisition_mode": "DDA",
            "fragmentation": "HCD",
            "ip_antibody": "W6/32",
            "labeling": "label-free",
            "search_engine": "MaxQuant",
            "fdr": "1% peptide FDR",
            "ms_samples": [
                {
                    "sample_label": "Arm1",
                    "mhc": "HLA-A*02:01",
                    "condition": "untreated",
                    "condition_category": "baseline",
                }
            ],
        },
        990002: {
            "study_label": "HeterogeneousMultiArmStudy",
            "instrument": "Orbitrap Fusion Lumos",
            "acquisition_mode": "DDA",
            "ip_antibody": "W6/32",
            "labeling": "label-free",
            "search_engine": "Mascot",
            "fdr": "1% PSM FDR",
            "ms_samples": [
                {
                    "sample_label": "ArmTMT",
                    "mhc": "HLA-A*02:01",
                    "condition": "treated",
                    "condition_category": "perturbation",
                    "labeling": "TMT",
                    "search_engine": "Proteome Discoverer",
                    "fdr": "Percolator q <= 0.05",
                },
                {
                    "sample_label": "ArmLFQ",
                    "mhc": "HLA-A*02:01",
                    "condition": "untreated",
                    "condition_category": "baseline",
                    "labeling": "label-free",
                    "search_engine": "Mascot",
                    "fdr": "Mascot ion score >= 20",
                },
            ],
        },
    }
    monkeypatch.setattr("hitlist.curation.load_pmid_overrides", lambda: fake_overrides)
    monkeypatch.setattr("hitlist.export.load_pmid_overrides", lambda: fake_overrides)
    monkeypatch.setattr(
        "hitlist.curation.load_ms_acquisition", lambda: {"pmids": {}, "submissions": {}}
    )
    monkeypatch.setattr(
        "hitlist.export.load_ms_acquisition", lambda: {"pmids": {}, "submissions": {}}
    )

    samples = export.generate_ms_samples_table()
    obs = pd.DataFrame(
        {
            "peptide": ["GILGFVFTL", "NLVPMVATV"],
            "pmid": pd.Series([990001, 990002], dtype="Int64"),
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01"],
            "mhc_class": ["I", "I"],
            "mhc_species": ["Homo sapiens", "Homo sapiens"],
            "source_tissue": ["Blood", "Blood"],
            "cell_name": ["", ""],
            "cell_line_name": ["", ""],
            "disease": ["healthy", "healthy"],
            "culture_condition": ["", ""],
            "assay_comments": ["", ""],
            "antigen_processing_comments": ["", ""],
            "attributed_sample_label": ["", ""],
            "assay_iri": ["iri:1", "iri:2"],
            "restriction_evidence": ["measured_elution", "measured_elution"],
        }
    )

    export._run_curated_sample_attribution(obs, samples=samples)

    # Row 0 (single curated arm): propagates curated search_engine, fdr, labeling, instrument
    r0 = obs.iloc[0]
    assert r0["instrument"] == "Q Exactive HF"
    assert r0["ms1_resolution_tier"] == "high_res"
    assert r0["search_engine"] == "MaxQuant"
    assert r0["fdr"] == "1% peptide FDR"
    assert r0["labeling"] == "label-free"
    assert r0["ip_antibody"] == "W6/32"

    # Row 1 (unresolved multi-arm row with disagreeing labeling/search_engine/fdr):
    # unanimous fields survive, disagreeing fields stay blank (NOT overwritten by study fallback!)
    r1 = obs.iloc[1]
    assert r1["instrument"] == "Orbitrap Fusion Lumos"
    assert r1["ip_antibody"] == "W6/32"
    assert r1["labeling"] == ""
    assert r1["search_engine"] == ""
    assert r1["fdr"] == ""

    # Binding defaults in training table never fabricate MS QC metadata
    assert export._TRAINING_DEFAULTS["search_engine"] == ""
    assert export._TRAINING_DEFAULTS["fdr"] == ""
    assert export._TRAINING_DEFAULTS["labeling"] == ""
    assert export._TRAINING_DEFAULTS["ip_antibody"] == ""
    assert export._TRAINING_DEFAULTS["ms1_resolution_tier"] == "unknown"
