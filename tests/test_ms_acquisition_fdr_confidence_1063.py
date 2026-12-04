# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for #1063: harmonized MS acquisition/FDR/alkylation metadata and per-observation MS confidence."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hitlist import bundle_tables, export, qc, scanner
from hitlist.curation import (
    ALKYLATION_STATE_VALUES,
    FDR_LEVEL_VALUES,
    FDR_TIER_VALUES,
    INSTRUMENT_FAMILY_VALUES,
    MS_CONFIDENCE_TIER_VALUES,
    MS_ID_EVIDENCE_VALUES,
    SEARCH_ENGINE_FAMILY_VALUES,
    classify_alkylation_state,
    classify_instrument_family,
    classify_search_engine_family,
    load_ms_acquisition,
    load_pmid_overrides,
    normalize_ms_confidence_tier,
    normalize_ms_id_evidence,
    parse_fdr_metadata,
    peptide_ms_confidence_for_sample,
)
from hitlist.mhc_genotypes import annotate_allele_set_quality
from hitlist.peptide_modifications import annotate_ptm_and_contaminant_provenance


def test_parse_fdr_metadata_structured_and_honest_uncertainty():
    assert parse_fdr_metadata("") == (None, None, "unknown", "unknown")
    assert parse_fdr_metadata(None) == (None, None, "unknown", "unknown")

    # Single-threshold percentages and decimal cutoffs
    assert parse_fdr_metadata("1%") == (1.0, 1.0, "strict_le_1pct", "unknown")
    assert parse_fdr_metadata("1% peptide FDR") == (1.0, 1.0, "strict_le_1pct", "peptide")
    assert parse_fdr_metadata("0.5% PSM FDR") == (0.5, 0.5, "strict_le_1pct", "psm")
    assert parse_fdr_metadata("5% peptide FDR") == (5.0, 5.0, "moderate_le_5pct", "peptide")
    assert parse_fdr_metadata("10% PSM FDR") == (10.0, 10.0, "loose_gt_5pct", "psm")
    assert parse_fdr_metadata("TargetFPRHigh=0.01") == (1.0, 1.0, "strict_le_1pct", "unknown")
    assert parse_fdr_metadata("Percolator q <= 0.05") == (5.0, 5.0, "moderate_le_5pct", "unknown")

    # Multi-threshold strings report [min, max] and conservative upper-bound tier
    assert parse_fdr_metadata("1%;5%", explicit_level="psm") == (
        1.0,
        5.0,
        "moderate_le_5pct",
        "psm",
    )
    assert parse_fdr_metadata("1% / 5% peptide and PSM FDR") == (
        1.0,
        5.0,
        "moderate_le_5pct",
        "mixed",
    )

    # Mixed FDR + non-FDR score cutoffs must NOT be silently coerced to one arm's FDR
    assert parse_fdr_metadata("TMT: Percolator q <= 0.05; label-free: Mascot ion score >= 20") == (
        None,
        None,
        "unknown",
        "unknown",
    )
    assert parse_fdr_metadata("Mascot ion score >= 20") == (None, None, "unknown", "unknown")

    # Explicit fdr_level override and validation
    assert parse_fdr_metadata("1%", explicit_level="peptide") == (
        1.0,
        1.0,
        "strict_le_1pct",
        "peptide",
    )
    with pytest.raises(ValueError, match="Invalid fdr_level"):
        parse_fdr_metadata("1%", explicit_level="fragment")


def test_alkylation_instrument_and_search_engine_classifiers():
    # Alkylation state never fabricates "unalkylated" from absence of cysteine tokens
    assert classify_alkylation_state("") == "unknown"
    assert classify_alkylation_state("M:Oxidation;N:Deamidation") == "unknown"
    assert classify_alkylation_state("C:Carbamidomethyl;M:Oxidation") == "alkylated"
    assert classify_alkylation_state(["C_CAM", "OX:M"]) == "alkylated"
    assert classify_alkylation_state("OX:M;CYSTL:C;ACET:Nterm") == "open_cysteinylation"
    assert classify_alkylation_state("C:Carbamidomethyl;C:Cysteinylation") == "mixed"
    assert classify_alkylation_state("M:Oxidation", explicit_state="unalkylated") == "unalkylated"
    with pytest.raises(ValueError, match="Invalid alkylation_state"):
        classify_alkylation_state("C_CAM", explicit_state="reduced")

    # Instrument families
    assert classify_instrument_family("") == "unknown"
    assert classify_instrument_family("Orbitrap Exploris 480") == "orbitrap"
    assert classify_instrument_family("Q Exactive HF-X") == "orbitrap"
    assert classify_instrument_family("timsTOF Pro-2") == "timstof"
    assert classify_instrument_family("TripleTOF 5600") == "tof"
    assert classify_instrument_family("FT-ICR") == "fticr"
    assert classify_instrument_family("MALDI-TOF") == "maldi"
    assert classify_instrument_family("LTQ") == "ion_trap"
    assert classify_instrument_family("Q Exactive HF; timsTOF Pro") == "mixed"

    # Search engine families
    assert classify_search_engine_family("") == "unknown"
    assert classify_search_engine_family("MaxQuant (Andromeda)") == "maxquant"
    assert classify_search_engine_family("PEAKS Studio X+") == "peaks"
    assert classify_search_engine_family("MSFragger; FragPipe") == "msfragger_fragpipe"
    assert classify_search_engine_family("Proteome Discoverer (Sequest HT)") == "sequest_pd"
    assert classify_search_engine_family("Mascot") == "mascot"
    assert classify_search_engine_family("Comet; Percolator") == "comet_percolator"
    assert classify_search_engine_family("DIA-NN") == "diann_spectronaut"
    assert classify_search_engine_family("MaxQuant; Mascot") == "mixed"

    # Confidence / ID evidence normalizers
    assert normalize_ms_confidence_tier("1%") == "high_le_1pct"
    assert normalize_ms_confidence_tier("5%") == "medium_le_5pct"
    assert normalize_ms_confidence_tier("low_gt_5pct") == "low_gt_5pct"
    assert normalize_ms_confidence_tier("") == "unreported"
    assert normalize_ms_id_evidence("MS/MS") == "msms"
    assert normalize_ms_id_evidence("MBR") == "match_between_runs"
    assert normalize_ms_id_evidence("") == "unreported"


def test_corpus_ms_acquisition_and_overrides_parse_cleanly():
    acq = load_ms_acquisition()
    overrides = load_pmid_overrides()

    # Every curated entry across ms_acquisition.yaml and pmid_overrides.yaml parses cleanly
    for entry in acq["pmids"].values():
        fmin, fmax, tier, lvl = parse_fdr_metadata(
            entry.get("fdr"), explicit_level=entry.get("fdr_level")
        )
        assert tier in FDR_TIER_VALUES
        assert lvl in FDR_LEVEL_VALUES
        if fmin is not None:
            assert fmax is not None and 0.0 <= fmin <= fmax <= 100.0
        assert (
            classify_alkylation_state(
                entry.get("search_modifications"),
                explicit_state=entry.get("alkylation_state"),
            )
            in ALKYLATION_STATE_VALUES
        )
        assert classify_instrument_family(entry.get("instrument")) in INSTRUMENT_FAMILY_VALUES
        assert (
            classify_search_engine_family(entry.get("search_engine")) in SEARCH_ENGINE_FAMILY_VALUES
        )

    for entry in overrides.values():
        fmin, fmax, tier, lvl = parse_fdr_metadata(
            entry.get("fdr"), explicit_level=entry.get("fdr_level")
        )
        assert tier in FDR_TIER_VALUES
        assert lvl in FDR_LEVEL_VALUES
        if fmin is not None:
            assert fmax is not None and 0.0 <= fmin <= fmax <= 100.0

    # Spot-check high-volume OA PMC backfills from #1063
    for pmid_int, exp_min, exp_max, exp_tier, exp_lvl in (
        (42010059, 1.0, 1.0, "strict_le_1pct", "peptide"),
        (36185575, 5.0, 5.0, "moderate_le_5pct", "peptide"),
        (29242379, 1.0, 1.0, "strict_le_1pct", "psm"),
        (35580925, 1.0, 5.0, "moderate_le_5pct", "psm"),
        (34087483, 5.0, 5.0, "moderate_le_5pct", "peptide"),
    ):
        entry = acq["pmids"][pmid_int]
        assert parse_fdr_metadata(entry.get("fdr"), explicit_level=entry.get("fdr_level")) == (
            exp_min,
            exp_max,
            exp_tier,
            exp_lvl,
        )


def test_structured_acquisition_propagates_to_samples_and_consensus(monkeypatch):
    fake_overrides = {
        991001: {
            "study_label": "StructuredSingleArm",
            "instrument": "Orbitrap Exploris 480",
            "search_engine": "MSFragger",
            "search_modifications": "C:Carbamidomethyl;M:Oxidation",
            "fdr": "1% peptide FDR",
            "ms_samples": [
                {
                    "sample_label": "ArmA",
                    "mhc": "HLA-A*02:01",
                    "condition": "untreated",
                    "condition_category": "baseline",
                }
            ],
        },
        991002: {
            "study_label": "StructuredDisagreeingArms",
            "instrument": "Q Exactive HF",
            "search_engine": "MaxQuant",
            "ms_samples": [
                {
                    "sample_label": "Arm1",
                    "mhc": "HLA-A*02:01",
                    "condition": "treated",
                    "condition_category": "perturbation",
                    "fdr": "1% PSM FDR",
                },
                {
                    "sample_label": "Arm2",
                    "mhc": "HLA-A*02:01",
                    "condition": "untreated",
                    "condition_category": "baseline",
                    "fdr": "5% peptide FDR",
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

    obs = pd.DataFrame(
        {
            "pmid": pd.Series([991001, 991002, 991099], dtype="Int64"),
            "source": ["iedb", "iedb", "iedb"],
            "mhc_class": ["I", "I", "I"],
            "mhc_species": ["Homo sapiens"] * 3,
            "mhc_restriction": ["HLA-A*02:01"] * 3,
            "mhc_allele_set": ["HLA-A*02:01"] * 3,
            "cell_line_name": ["", "", ""],
            "cell_type": ["", "", ""],
            "source_tissue": ["Blood"] * 3,
            "disease": ["healthy"] * 3,
            "attributed_sample_label": ["", "", ""],
            "peptide": ["GILGFVFTL", "NLVPMVATV", "ELAGIGILTV"],
        }
    )
    samples = bundle_tables.build_samples_table(obs).set_index("pmid")

    # Single curated arm propagates all 7 structured acquisition columns
    r1 = samples.loc[991001]
    assert r1["instrument_family"] == "orbitrap"
    assert r1["search_engine_family"] == "msfragger_fragpipe"
    assert r1["alkylation_state"] == "alkylated"
    assert r1["fdr_min_pct"] == pytest.approx(1.0)
    assert r1["fdr_max_pct"] == pytest.approx(1.0)
    assert r1["fdr_tier"] == "strict_le_1pct"
    assert r1["fdr_level"] == "peptide"

    # Disagreeing multi-arm consensus keeps shared instrument/engine, blanks disagreeing FDR
    r2 = samples.loc[991002]
    assert r2["instrument_family"] == "orbitrap"
    assert r2["search_engine_family"] == "maxquant"
    assert pd.isna(r2["fdr_min_pct"])
    assert pd.isna(r2["fdr_max_pct"])
    assert r2["fdr_tier"] == "unknown"
    assert r2["fdr_level"] == "unknown"

    # Uncurated study remains explicitly unknown/NaN
    r3 = samples.loc[991099]
    assert r3["instrument_family"] == "unknown"
    assert r3["search_engine_family"] == "unknown"
    assert r3["alkylation_state"] == "unknown"
    assert pd.isna(r3["fdr_min_pct"])
    assert pd.isna(r3["fdr_max_pct"])
    assert r3["fdr_tier"] == "unknown"
    assert r3["fdr_level"] == "unknown"

    # Empty samples table preserves float64 dtypes and schema columns
    empty_samples = bundle_tables.build_samples_table(obs.iloc[:0])
    assert empty_samples["fdr_min_pct"].dtype == np.dtype("float64")
    assert empty_samples["fdr_max_pct"].dtype == np.dtype("float64")
    for col in (
        "instrument_family",
        "search_engine_family",
        "alkylation_state",
        "fdr_tier",
        "fdr_level",
    ):
        assert col in empty_samples.columns

    # Binding defaults never fabricate MS acquisition metadata
    assert math.isnan(export._TRAINING_DEFAULTS["fdr_min_pct"])
    assert math.isnan(export._TRAINING_DEFAULTS["fdr_max_pct"])
    assert export._TRAINING_DEFAULTS["fdr_tier"] == "unknown"
    assert export._TRAINING_DEFAULTS["alkylation_state"] == "unknown"


def test_per_observation_ms_confidence_overlay_and_ms_only_narrowing(
    _isolated_curation_root, tmp_path
):
    data_root = _isolated_curation_root
    (data_root / "pmid_overrides.yaml").write_text(
        "- pmid: 992001\n"
        "  restriction_evidence: experimental\n"
        "  peptide_attributions: conf_attr.csv\n"
        "  ms_samples:\n"
        "    - sample_label: Donor_A\n"
        "      mhc: HLA-A*02:01;HLA-B*07:02\n"
        "    - sample_label: Donor_B\n"
        "      mhc: HLA-A*01:01;HLA-B*08:01\n"
    )
    (data_root / "conf_attr.csv").write_text(
        "peptide,sample_label,alleles,ms_confidence_tier,ms_id_evidence,ms_psm_count,ms_qvalue,ms_pep\n"
        "GILGFVFTL,Donor_A;Donor_B,HLA-A*02:01;HLA-B*07:02|HLA-A*01:01;HLA-B*08:01,"
        "high_le_1pct;medium_le_5pct,msms;match_between_runs,7;2,0.002;0.031,0.0004;0.018\n"
    )

    c_a = peptide_ms_confidence_for_sample(992001, "GILGFVFTL", "Donor_A")
    assert c_a == {
        "ms_confidence_tier": "high_le_1pct",
        "ms_id_evidence": "msms",
        "ms_psm_count": 7,
        "ms_qvalue": pytest.approx(0.002),
        "ms_pep": pytest.approx(0.0004),
        "ms_confidence_source": "conf_attr",
    }
    c_b = peptide_ms_confidence_for_sample(992001, "GILGFVFTL", "Donor_B")
    assert c_b is not None
    assert c_b["ms_confidence_tier"] == "medium_le_5pct"
    assert c_b["ms_id_evidence"] == "match_between_runs"
    assert c_b["ms_psm_count"] == 2
    assert peptide_ms_confidence_for_sample(992001, "UNREPORTED", "Donor_A") is None

    # End-to-end scanner pass emits populated confidence on attributed rows and unreported/NA otherwise
    import csv

    field_header = [
        "Assay IRI",
        "Reference IRI",
        "PMID",
        "Submission ID",
        "Title",
        "Epitope | Name",
        "Epitope | Source Organism",
        "Epitope | Species",
        "Host",
        "Host Age",
        "Host | Process Type",
        "Host | Disease",
        "Host | Disease Stage",
        "Antigen Processing Comments",
        "Qualitative Measurement",
        "Assay Comments",
        "Effector Cells | Source Tissue",
        "Effector Cells | Cell Name",
        "Assay | Culture Condition",
        "MHC Restriction | Name",
        "MHC Allele Class",
        "Host | MHC Types Present",
        "Assay | Method",
        "Assay | Response measured",
        "Assay | Units",
        "Assay | Measurement Inequality",
        "Assay | Quantitative measurement",
    ]
    iedb_csv = tmp_path / "iedb_mini.csv"
    with open(iedb_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] * len(field_header))
        writer.writerow(field_header)
        r1 = [""] * len(field_header)
        r1[0], r1[2], r1[5], r1[6], r1[7], r1[8] = (
            "http://www.iedb.org/assay/1",
            "992001",
            "GILGFVFTL",
            "Homo sapiens",
            "Homo sapiens",
            "Homo sapiens",
        )
        r1[14], r1[19], r1[20], r1[22] = (
            "Positive",
            "HLA class I",
            "I",
            "mass spectrometry",
        )
        r2 = [""] * len(field_header)
        r2[0], r2[2], r2[5], r2[6], r2[7], r2[8] = (
            "http://www.iedb.org/assay/2",
            "992002",
            "NLVPMVATV",
            "Homo sapiens",
            "Homo sapiens",
            "Homo sapiens",
        )
        r2[14], r2[19], r2[20], r2[22] = (
            "Positive",
            "HLA-A*02:01",
            "I",
            "mass spectrometry",
        )
        writer.writerow(r1)
        writer.writerow(r2)
    df = scanner.scan(peptides=None, iedb_path=str(iedb_csv), cedar_path=None)
    assert len(df) == 3  # GILGFVFTL split into Donor_A + Donor_B, plus NLVPMVATV
    a_row = df[df["attributed_sample_label"] == "Donor_A"].iloc[0]
    assert a_row["ms_confidence_tier"] == "high_le_1pct"
    assert a_row["ms_id_evidence"] == "msms"
    assert int(a_row["ms_psm_count"]) == 7
    assert a_row["ms_qvalue"] == pytest.approx(0.002)
    assert a_row["ms_pep"] == pytest.approx(0.0004)
    assert a_row["ms_confidence_source"] == "conf_attr"

    unrep = df[df["peptide"] == "NLVPMVATV"].iloc[0]
    assert unrep["ms_confidence_tier"] == "unreported"
    assert unrep["ms_id_evidence"] == "unreported"
    assert pd.isna(unrep["ms_psm_count"])
    assert pd.isna(unrep["ms_qvalue"])
    assert pd.isna(unrep["ms_pep"])
    assert unrep["ms_confidence_source"] == ""

    # All 6 confidence columns are declared MS-only so binding.parquet elides them
    for col in (
        "ms_confidence_tier",
        "ms_id_evidence",
        "ms_psm_count",
        "ms_qvalue",
        "ms_pep",
        "ms_confidence_source",
    ):
        assert col in bundle_tables.MS_ONLY_COLUMNS
    assert set(MS_CONFIDENCE_TIER_VALUES) == {
        "high_le_1pct",
        "medium_le_5pct",
        "low_gt_5pct",
        "unreported",
    }
    assert set(MS_ID_EVIDENCE_VALUES) == {"msms", "match_between_runs", "unreported"}


def test_presto_readiness_audit_validates_fdr_and_ms_confidence_ranges(tmp_path):
    from hitlist.dataset import MS_LIGAND_FILE

    obs = pd.DataFrame(
        {
            "pmid": pd.Series([11111111], dtype="Int64"),
            "source": ["iedb"],
            "mhc_class": ["I"],
            "mhc_species": ["Homo sapiens"],
            "mhc_allele_set": ["HLA-A*02:01"],
            "mhc_restriction": ["HLA-A*02:01"],
            "mhc_allele_provenance": ["exact"],
            "restriction_evidence": ["monoallelic"],
            "cell_line_name": ["JY"],
            "cell_type": [""],
            "source_tissue": ["Blood"],
            "disease": ["healthy"],
            "attributed_sample_label": [""],
            "peptide": ["GILGFVFTL"],
            "has_ptm": pd.Series([False], dtype="boolean"),
            "peptide_modifications": [""],
            "is_potential_contaminant": [False],
            "supplementary_file": [""],
            "ms_confidence_tier": ["high_le_1pct"],
            "ms_id_evidence": ["msms"],
            "ms_psm_count": pd.array([5], dtype="Int64"),
            "ms_qvalue": [0.005],
            "ms_pep": [0.001],
        }
    )
    obs = annotate_allele_set_quality(obs)
    obs = annotate_ptm_and_contaminant_provenance(obs)
    obs["sample_id"] = bundle_tables.compute_sample_ids(obs)
    samples = bundle_tables.build_samples_table(obs)
    samples["fdr_min_pct"] = 1.0
    samples["fdr_max_pct"] = 1.0
    samples["fdr_tier"] = "strict_le_1pct"
    samples["fdr_level"] = "peptide"
    samples["alkylation_state"] = "alkylated"
    samples["instrument_family"] = "orbitrap"
    samples["search_engine_family"] = "maxquant"

    obs.to_parquet(tmp_path / MS_LIGAND_FILE, index=False)
    samples.to_parquet(tmp_path / "samples.parquet", index=False)

    ok_audit = qc.presto_readiness_audit(bundle=tmp_path)
    assert ok_audit["invariants"]["checks"]["valid_iedb_metadata_ranges"] is True
    assert ok_audit["iedb_metadata_coverage"]["n_invalid_metadata_values"] == 0

    # Corrupt both obs confidence and samples FDR fields -> audit must catch every violation
    bad_obs = obs.copy()
    bad_obs["ms_confidence_tier"] = "bogus_tier"
    bad_obs["ms_psm_count"] = pd.array([0], dtype="Int64")
    bad_obs["ms_qvalue"] = [1.5]
    bad_samples = samples.copy()
    bad_samples["fdr_tier"] = "ultra_strict"
    bad_samples["fdr_min_pct"] = 5.0
    bad_samples["fdr_max_pct"] = 1.0

    bad_obs.to_parquet(tmp_path / MS_LIGAND_FILE, index=False)
    bad_samples.to_parquet(tmp_path / "samples.parquet", index=False)

    bad_audit = qc.presto_readiness_audit(bundle=tmp_path)
    assert bad_audit["invariants"]["checks"]["valid_iedb_metadata_ranges"] is False
    assert bad_audit["iedb_metadata_coverage"]["n_invalid_metadata_values"] == 5
