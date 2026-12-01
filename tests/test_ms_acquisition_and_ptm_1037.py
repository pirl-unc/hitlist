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

"""Tests for #1037: multi-PTM parsing, HYP vs HYL, and MS1/prep/search acquisition metadata."""

from __future__ import annotations

import pandas as pd
import pytest

from hitlist import bundle_tables, export
from hitlist.curation import (
    MS1_RESOLUTION_TIER_VALUES,
    PREP_PROTOCOL_VALUES,
    SEARCH_MODE_VALUES,
    classify_ms1_resolution_tier,
    load_ms_acquisition,
    serialize_search_modifications,
)
from hitlist.peptide_modifications import parse_peptide_modifications


def test_parse_multi_ptm_blocks_and_hyp_vs_hyl():
    # Two distinct PTM blocks in one IEDB string
    bare, mods, has_ptm, ext = parse_peptide_modifications("SMAGIGILTV + OX(M2) + PHOS(S1)")
    assert bare == "SMAGIGILTV"
    assert mods == "OX:M2;PHOS:S1"
    assert has_ptm is True
    assert ext == "S[Phospho]M[Oxidation]AGIGILTV"

    # Three blocks including multi-position
    bare3, mods3, has3, ext3 = parse_peptide_modifications(
        "SMQGIGILMS + OX(M2, M9) + DEAM(Q3) + PHOS(S1)"
    )
    assert bare3 == "SMQGIGILMS"
    assert mods3 == "OX:M2;OX:M9;DEAM:Q3;PHOS:S1"
    assert has3 is True
    assert ext3 == "S[Phospho]M[Oxidation]Q[Deamidated]GIGILM[Oxidation]S"

    # Two modifications on the same residue preserve both tags
    bare_same, mods_same, has_same, ext_same = parse_peptide_modifications(
        "KMAGIGILTV + ACET(K1) + METH(K1)"
    )
    assert bare_same == "KMAGIGILTV"
    assert mods_same == "ACET:K1;METH:K1"
    assert has_same is True
    assert ext_same == "K[Acetyl][Methyl]MAGIGILTV"

    # Explicit HYP (hydroxyproline) distinct from HYL (hydroxylysine)
    bare_hyp, mods_hyp, has_hyp, ext_hyp = parse_peptide_modifications("GPAGPIGPV + HYP(P2, P5)")
    assert bare_hyp == "GPAGPIGPV"
    assert mods_hyp == "HYP:P2;HYP:P5"
    assert has_hyp is True
    assert ext_hyp == "GP[Hydroxyproline]AGP[Hydroxyproline]IGPV"

    bare_hyl, mods_hyl, has_hyl, ext_hyl = parse_peptide_modifications("GKAGKIGKV + HYL(K2)")
    assert bare_hyl == "GKAGKIGKV"
    assert mods_hyl == "HYL:K2"
    assert has_hyl is True
    assert ext_hyl == "GK[Hydroxyl]AGKIGKV"
    assert "[Hydroxyproline]" not in ext_hyl

    # Malformed second block falls back cleanly without dropping raw string
    raw_bad = "SMAGIGILTV + OX(M2) + GARBAGE"
    assert parse_peptide_modifications(raw_bad) == (raw_bad, "", False, raw_bad)


def test_classify_ms1_resolution_tier_and_search_modifications():
    # Blank / unrecognized -> unknown (never fabricated)
    assert classify_ms1_resolution_tier("") == "unknown"
    assert classify_ms1_resolution_tier(None) == "unknown"
    assert classify_ms1_resolution_tier("Custom Mass Spec X9") == "unknown"

    # High-res (<=10 ppm), including LTQ-Orbitrap hybrids
    for inst in (
        "LTQ Orbitrap Elite",
        "Q Exactive",
        "Q Exactive HF-X",
        "Orbitrap Exploris 480",
        "Orbitrap Fusion Lumos",
        "Orbitrap Astral",
        "timsTOF Pro-2",
        "FT-ICR",
    ):
        assert classify_ms1_resolution_tier(inst) == "high_res", inst

    # Medium-res (10-50 ppm)
    for inst in ("TripleTOF 5600", "Q-TOF Premier", "Synapt G2-Si"):
        assert classify_ms1_resolution_tier(inst) == "medium_res", inst

    # Low-res (>100 ppm / unit mass)
    for inst in ("LTQ", "LCQ Deca", "triple quadrupole (TSQ Altis)", "ion trap", "MALDI-TOF"):
        assert classify_ms1_resolution_tier(inst) == "low_res", inst

    # Explicit override wins when validated; invalid raises
    assert classify_ms1_resolution_tier("", explicit_tier="medium_res") == "medium_res"
    with pytest.raises(ValueError, match="Invalid ms1_resolution_tier"):
        classify_ms1_resolution_tier("Q Exactive", explicit_tier="ultra_res")

    # Search modifications serialization
    assert serialize_search_modifications(None) == ""
    assert serialize_search_modifications(["OX:M", "DEAM:NQ", "OX:M", "C_CAM"]) == (
        "OX:M;DEAM:NQ;C_CAM"
    )
    assert serialize_search_modifications("PHOS; OX:M ; PHOS") == "PHOS;OX:M"
    with pytest.raises(ValueError, match="search_modifications"):
        serialize_search_modifications(123)


def test_acquisition_schema_flows_to_ms_samples_and_bundle_samples():
    ms_samples = export.generate_ms_samples_table()
    for col in (
        "instrument",
        "instrument_type",
        "ms1_resolution_tier",
        "fragmentation",
        "acquisition_mode",
        "prep_protocol",
        "search_mode",
        "search_modifications",
    ):
        assert col in ms_samples.columns

    assert set(ms_samples["ms1_resolution_tier"].unique()) <= set(MS1_RESOLUTION_TIER_VALUES)
    assert set(ms_samples["prep_protocol"].unique()) <= set(PREP_PROTOCOL_VALUES)
    assert set(ms_samples["search_mode"].unique()) <= set(SEARCH_MODE_VALUES)

    # Gomez-Zepeda 2024 (PMID 38480730) has curated instrument="timsTOF Pro-2", fragmentation="HCD"
    gz = ms_samples[ms_samples["pmid"] == 38480730]
    assert not gz.empty
    assert set(gz["ms1_resolution_tier"]) == {"high_res"}
    assert set(gz["fragmentation"]) == {"HCD"}

    # Flow into samples.parquet for both a curated study and an uncurated study
    obs = pd.DataFrame(
        {
            "pmid": pd.Series([38480730, 99999999], dtype="Int64"),
            "source": ["supplement", "iedb"],
            "mhc_class": ["I", "I"],
            "mhc_species": ["Homo sapiens", "Homo sapiens"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01"],
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01"],
            "cell_line_name": ["JY", ""],
            "cell_type": ["", ""],
            "source_tissue": ["Blood", "Liver"],
            "disease": ["healthy", "healthy"],
            "attributed_sample_label": ["", ""],
            "peptide": ["GILGFVFTL", "NLVPMVATV"],
        }
    )
    samples = bundle_tables.build_samples_table(obs)
    by_pmid = samples.set_index("pmid")

    assert by_pmid.loc[38480730, "instrument"] == "timsTOF Pro-2"
    assert by_pmid.loc[38480730, "ms1_resolution_tier"] == "high_res"
    assert by_pmid.loc[38480730, "fragmentation"] == "HCD"
    assert by_pmid.loc[38480730, "prep_protocol"] == "acid_elution_ip"
    assert by_pmid.loc[38480730, "search_mode"] == "hybrid"
    assert by_pmid.loc[38480730, "search_modifications"] == "OX:M;CYSTL:C;ACET:Nterm"

    # Uncurated study preserves explicit "unknown" — never fabricated
    assert by_pmid.loc[99999999, "instrument"] == ""
    assert by_pmid.loc[99999999, "ms1_resolution_tier"] == "unknown"
    assert by_pmid.loc[99999999, "prep_protocol"] == "unknown"
    assert by_pmid.loc[99999999, "search_mode"] == "unknown"
    assert by_pmid.loc[99999999, "search_modifications"] == ""


def test_1041_ms_acquisition_yaml_validates_and_propagates_to_samples():
    acq = load_ms_acquisition()
    pmids = acq["pmids"]
    subs = acq["submissions"]
    assert len(pmids) >= 400
    assert {"1000565", "1000724", "1000726"} <= set(subs)

    # Every curated instrument in ms_acquisition.yaml must classify to a non-unknown tier
    for pmid_int, entry in pmids.items():
        assert entry["source"]
        inst = entry.get("instrument")
        if inst:
            tier = classify_ms1_resolution_tier(
                inst, explicit_tier=entry.get("ms1_resolution_tier")
            )
            assert tier != "unknown", f"PMID {pmid_int} instrument={inst!r} mapped to unknown"

    # Verify fallback propagation from ms_acquisition.yaml (e.g. PMID 29557506 & 32938616)
    # and direct IEDB submission_id fallback (1000724 -> TripleTOF 5600 / medium_res)
    obs = pd.DataFrame(
        {
            "pmid": pd.Series([29557506, 32938616, pd.NA], dtype="Int64"),
            "submission_id": ["", "", "1000724"],
            "source": ["iedb", "iedb", "iedb"],
            "mhc_class": ["I", "I", "I"],
            "mhc_species": ["Homo sapiens", "Homo sapiens", "Mus musculus"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "H2-Kb"],
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01", "H2-Kb"],
            "cell_line_name": ["", "", ""],
            "cell_type": ["", "", ""],
            "source_tissue": ["Brain", "Melanoma", "Tumor"],
            "disease": ["glioblastoma", "melanoma", "cancer"],
            "attributed_sample_label": ["", "", ""],
            "peptide": ["GILGFVFTL", "ELAGIGILTV", "SIINFEKL"],
        }
    )
    samples = bundle_tables.build_samples_table(obs)
    row_2955 = samples[samples["pmid"] == 29557506].iloc[0]
    assert row_2955["instrument"] == "LTQ Orbitrap XL"
    assert row_2955["ms1_resolution_tier"] == "high_res"
    assert row_2955["ip_antibody"] == "W6/32"
    assert row_2955["prep_protocol"] == "acid_elution_ip"

    row_3293 = samples[samples["pmid"] == 32938616].iloc[0]
    assert row_3293["instrument"] == "Orbitrap Fusion"
    assert row_3293["proteomics_accessions"] == "PXD014397"
    assert row_3293["search_database_scope"] == "spliced_db"
    assert row_3293["search_mode"] == "hybrid"

    row_sub = samples[samples["pmid"].isna()].iloc[0]
    assert row_sub["instrument"] == "TripleTOF 5600"
    assert row_sub["ms1_resolution_tier"] == "medium_res"
    assert row_sub["search_engine"] == "PEAKS"
