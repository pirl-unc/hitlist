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

"""Tests for #1038: species-, instrument-, and prep-conditioned MS candidate peptide sets,
NGLY1 vs. chemical deamidation, PTM dispositions, and il_key split-leakage checks."""

from __future__ import annotations

import pandas as pd

from hitlist.ms_equivalence import (
    ProteomeILIndex,
    annotate_ms_equivalence_summary,
    classify_deamidation_disposition,
    il_key,
    resolve_ms_peptide_candidates,
)
from hitlist.peptide_modifications import classify_ptm_disposition
from hitlist.proteome import ProteomeIndex
from hitlist.split_audit import audit_splits


def _build_test_il_index(tmp_path) -> ProteomeILIndex:
    fasta = tmp_path / "ref.fasta"
    fasta.write_text(
        "\n".join(
            [
                ">P_PARA1 GN=MAGEA1",
                "AAAAAGILGFVFTLKKKKK",  # GILGFVFTL
                ">P_PARA2 GN=MAGEA4",
                "BBBBBGLLGFVFTLRRRRR",  # GLLGFVFTL (isobaric I/L twin!)
                ">P_UNIQ GN=TP53",
                "CCCCCYMNGTMSQVDDDDD",  # YMNGTMSQV (contains N-G-T glycosite sequon)
                ">P_CTERM GN=GLYCO1",
                "EEEEEACDEFGHPNTSAAA",  # ACDEFGHPN + c_flank TSAAA -> N-T-S across C-term!
                ">P_KQ GN=KQGENE",
                "FFFFFSLQNTVATLGGGGG",  # SLQNTVATL (Q <-> K partner of SLKNTVATL)
                ">P_MOXF GN=MOXFGENE",
                "HHHHHSLFNTVATLIIIII",  # SLFNTVATL (F <-> M(ox) partner of SLMNTVATL)
                ">P_HYP GN=COLL1",
                "JJJJJGPLGPVGPVKKKKK",  # GPLGPVGPV (Hyp <-> I/L partner of GLLGPVGPV)
                ">P_DENOVO GN=INVGENE",
                "MMMMMLSYNTVATLNNNNN",  # LSYNTVATL (P1-P2 swap of SLYNTVATL)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pidx = ProteomeIndex.from_fasta(fasta, verbose=False)
    return ProteomeILIndex.from_proteome_index(pidx)


def test_phase1_il_equivalence_and_synthetic_singleton(tmp_path):
    il_idx = _build_test_il_index(tmp_path)
    assert il_key("GILGFVFTL") == "GLLGFVFTL"

    # MS elution: finds both exact GILGFVFTL (MAGEA1) and isobaric twin GLLGFVFTL (MAGEA4) with distinct flanks
    res = resolve_ms_peptide_candidates("GILGFVFTL", il_index=il_idx, assay_modality="ms")
    assert res["is_il_ambiguous_in_proteome"] is True
    assert res["n_proteome_il_candidates"] == 2
    by_pep = {c["peptide"]: c for c in res["candidates"]}
    assert by_pep["GILGFVFTL"]["match_kind"] == "exact"
    assert by_pep["GILGFVFTL"]["gene_name"] == "MAGEA1"
    assert by_pep["GILGFVFTL"]["n_flank"] == "AAAAA"
    assert by_pep["GLLGFVFTL"]["match_kind"] == "isobaric_il"
    assert by_pep["GLLGFVFTL"]["gene_name"] == "MAGEA4"
    assert by_pep["GLLGFVFTL"]["n_flank"] == "BBBBB"

    # Unmapped exact peptide with a mapped I/L twin flags isobaric_il_reference_match (#1029 trap!)
    trap = resolve_ms_peptide_candidates("GLLGFVFTI", il_index=il_idx, assay_modality="ms")
    assert trap["is_il_ambiguous_in_proteome"] is True
    assert {c["match_kind"] for c in trap["candidates"]} == {"isobaric_il_reference_match"}

    # Completely unmapped peptide retains observed_unmapped (never empty!)
    unmapped = resolve_ms_peptide_candidates("WWWWWWWWW", il_index=il_idx, assay_modality="ms")
    assert unmapped["n_proteome_il_candidates"] == 0
    assert unmapped["is_il_ambiguous_in_proteome"] is False
    assert [(c["peptide"], c["match_kind"]) for c in unmapped["candidates"]] == [
        ("WWWWWWWWW", "observed_unmapped")
    ]

    # Synthetic binding/stability/T-cell assays ALWAYS stay singleton exact
    for mod in ("mhc_binding", "binding", "mhc_stability", "tcell"):
        syn = resolve_ms_peptide_candidates("GILGFVFTL", il_index=il_idx, assay_modality=mod)
        assert syn["is_il_ambiguous_in_proteome"] is False
        assert syn["n_proteome_il_candidates"] == 1
        assert [(c["peptide"], c["match_kind"]) for c in syn["candidates"]] == [
            ("GILGFVFTL", "exact")
        ]


def test_ngly1_vs_chemical_deamidation_and_c_flank_sequon(tmp_path):
    il_idx = _build_test_il_index(tmp_path)

    # Classic tyrosinase NGLY1 sequon YMNGTMSQV -> YMDGTMSQV (MHC-I + glycosite + NGS/NGT overlap!)
    high = classify_deamidation_disposition(
        "YMDGTMSQV",
        mhc_class="I",
        wt_peptide="YMNGTMSQV",
        is_annotated_glycosite=True,
    )
    assert high["deamidation_disposition"] == "ngly1_high_confidence"
    assert high["has_ngly1_sequon"] is True
    assert high["has_ngs_ngt_overlap"] is True

    # Without glycosite/ER-lumenal topology -> ngly1_motif_only
    motif_only = classify_deamidation_disposition(
        "YMDGTMSQV",
        mhc_class="I",
        wt_peptide="YMNGTMSQV",
    )
    assert motif_only["deamidation_disposition"] == "ngly1_motif_only"

    # C-terminal P9 Asn whose X and S/T live in c_flank (ACDEFGHPN + TSAAA -> N-T-S!)
    cterm = classify_deamidation_disposition(
        "ACDEFGHPD",
        mhc_class="I",
        c_flank="TSAAA",
        wt_peptide="ACDEFGHPN",
        has_er_lumenal_topology=True,
    )
    assert cterm["deamidation_disposition"] == "ngly1_high_confidence"
    assert cterm["has_ngly1_sequon"] is True

    # MHC-II / cytosolic non-glycosylated NG hotspot -> chemical_deamidation_hotspot
    chem = classify_deamidation_disposition(
        "YMDGTMSQV",
        mhc_class="II",
        wt_peptide="YMNGTMSQV",
    )
    assert chem["deamidation_disposition"] == "chemical_deamidation_hotspot"
    assert chem["wt_candidate_peptide"] == "YMNGTMSQV"

    # Q -> E separated from Asn hotspots
    gln = classify_deamidation_disposition(
        "LQPFPQPQLPY",
        mhc_class="II",
        peptide_modifications="DEAM:Q8",
    )
    assert gln["deamidation_disposition"] == "glutamine_deamidation_ambiguous"

    # Resolver emits ngly1_deamidated for high-confidence NGLY1 and deamidation_wt_candidate for artifact
    res_ngly1 = resolve_ms_peptide_candidates(
        "YMNGTMSQV",
        il_index=il_idx,
        mhc_class="I",
        has_ptm=True,
        peptide_modifications="DEAM:N3",
        is_annotated_glycosite=True,
    )
    assert res_ngly1["deamidation_disposition"] == "ngly1_high_confidence"
    assert res_ngly1["ptm_disposition"] == "biological_enzymatic"
    assert any(
        c["peptide"] == "YMDGTMSQV" and c["match_kind"] == "ngly1_deamidated"
        for c in res_ngly1["candidates"]
    )

    res_chem = resolve_ms_peptide_candidates(
        "YMDGTMSQV",
        il_index=il_idx,
        mhc_class="II",
        has_ptm=True,
        wt_peptide="YMNGTMSQV",
    )
    assert res_chem["deamidation_disposition"] == "chemical_deamidation_hotspot"
    assert any(
        c["peptide"] == "YMNGTMSQV" and c["match_kind"] == "deamidation_wt_candidate"
        for c in res_chem["candidates"]
    )


def test_ptm_disposition_and_met_ox_bare_and_phase2_gates(tmp_path):
    il_idx = _build_test_il_index(tmp_path)

    # PTM disposition buckets
    assert classify_ptm_disposition(False) == "unmodified"
    assert classify_ptm_disposition(pd.NA) == "unknown"
    assert classify_ptm_disposition(True, "OX:M5") == "prep_artifact_likely"
    assert classify_ptm_disposition(True, "PYRE:Q1") == "prep_artifact_likely"
    assert classify_ptm_disposition(True, "PHOS:S4") == "biological_enzymatic"
    assert classify_ptm_disposition(True, "HYP:P2") == "biological_enzymatic"
    assert (
        classify_ptm_disposition(True, "DEAM:N3", deamidation_disposition="ngly1_high_confidence")
        == "biological_enzymatic"
    )
    assert (
        classify_ptm_disposition(
            True, "DEAM:N3", deamidation_disposition="chemical_deamidation_hotspot"
        )
        == "prep_artifact_likely"
    )
    assert classify_ptm_disposition(True, "DEAM:Q8") == "ambiguous_deamidation"

    # OX:M links bare unmodified sequence (met_ox_bare)
    mox = resolve_ms_peptide_candidates(
        "SLMNTVATL",
        il_index=il_idx,
        has_ptm=True,
        peptide_modifications="OX:M3",
        ms1_resolution_tier="high_res",
    )
    assert mox["ptm_disposition"] == "prep_artifact_likely"
    kinds_high = {c["match_kind"] for c in mox["candidates"]}
    assert "met_ox_bare" in kinds_high
    # high_res MUST NOT fire low_res M(ox) <-> F expansion!
    assert "low_res_mox_f" not in kinds_high

    # Phase 2 low_res MS1 enables K <-> Q, M(ox) <-> F, and Hyp <-> I/L against reference proteome
    mox_low = resolve_ms_peptide_candidates(
        "SLMNTVATL",
        il_index=il_idx,
        has_ptm=True,
        peptide_modifications="OX:M3",
        ms1_resolution_tier="low_res",
    )
    assert any(
        c["peptide"] == "SLFNTVATL" and c["match_kind"] == "low_res_mox_f"
        for c in mox_low["candidates"]
    )

    kq_high = resolve_ms_peptide_candidates(
        "SLKNTVATL", il_index=il_idx, ms1_resolution_tier="high_res"
    )
    assert not any(c["match_kind"] == "low_res_kq" for c in kq_high["candidates"])
    kq_low = resolve_ms_peptide_candidates(
        "SLKNTVATL", il_index=il_idx, ms1_resolution_tier="low_res"
    )
    assert any(
        c["peptide"] == "SLQNTVATL" and c["match_kind"] == "low_res_kq"
        for c in kq_low["candidates"]
    )

    hyp_low = resolve_ms_peptide_candidates(
        "GLLGPVGPV", il_index=il_idx, ms1_resolution_tier="low_res"
    )
    assert any(
        c["peptide"] == "GPLGPVGPV" and c["match_kind"] == "low_res_hyp_il"
        for c in hyp_low["candidates"]
    )

    # Phase 2 de_novo gates P1-P2 inversion
    db_res = resolve_ms_peptide_candidates(
        "SLYNTVATL", il_index=il_idx, search_mode="database_search"
    )
    assert not any(c["match_kind"] == "p1_p2_inversion" for c in db_res["candidates"])
    dn_res = resolve_ms_peptide_candidates("SLYNTVATL", il_index=il_idx, search_mode="de_novo")
    assert any(
        c["peptide"] == "LSYNTVATL" and c["match_kind"] == "p1_p2_inversion"
        for c in dn_res["candidates"]
    )

    # Vectorized summary helper
    obs = pd.DataFrame(
        {
            "peptide": ["GILGFVFTL", "YMNGTMSQV"],
            "has_ptm": pd.Series([False, True], dtype="boolean"),
            "peptide_modifications": ["", "OX:M2"],
        }
    )
    ann = annotate_ms_equivalence_summary(obs, il_index=il_idx)
    assert list(ann["il_key"]) == ["GLLGFVFTL", "YMNGTMSQV"]
    assert list(ann["is_il_ambiguous_in_proteome"]) == [True, False]
    assert list(ann["n_proteome_il_candidates"]) == [2, 1]
    assert list(ann["ptm_disposition"]) == ["unmodified", "prep_artifact_likely"]


def test_audit_splits_reports_il_key_leakage_and_enforces_il_key_disjoint():
    train = pd.DataFrame({"peptide": ["GILGFVFTL", "SIINFEKL"]})
    test = pd.DataFrame({"peptide": ["GLLGFVFTL", "ELAGIGILTV"]})

    # Exact peptide split passes, but il_key overlap catches the I/L twin!
    exact_report = audit_splits({"train": train, "test": test}, policy="peptide_disjoint")
    assert exact_report["verdict"] == "pass"
    pair_overlaps = exact_report["pairs"][0]["overlaps"]
    assert pair_overlaps["peptide"]["n_shared_values"] == 0
    assert pair_overlaps["il_key"]["n_shared_values"] == 1
    assert pair_overlaps["il_key"]["shared_values"] == ["GLLGFVFTL"]

    # il_key_disjoint policy fails on I/L twin leakage
    il_report = audit_splits({"train": train, "test": test}, policy="il_key_disjoint")
    assert il_report["verdict"] == "fail"
