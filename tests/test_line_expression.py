"""Tests for hitlist.line_expression — registry, resolver, peptide origin.

Covers:
- YAML registry parses and contains the issue-#140 starter list.
- The 6-tier fallback resolver fires the right tier for each class of
  sample label (exact / parent / family / tissue / unknown), and honours
  the placeholder-source guard (entries whose only source_ids are
  placeholders must NOT claim tier 1).
- Packaged-CSV loader returns rows before any build has run.
- Peptide-origin scoring — gene-only argmax and transcript-isoform-aware
  sum with hand-crafted fixtures (no pyensembl required).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

from hitlist.line_expression import (
    SampleExpressionAnchor,
    compute_peptide_origin,
    load_line_expression,
    load_line_expression_anchors,
    load_line_expression_sources,
    resolve_sample_expression_anchor,
)

# ── Registry ───────────────────────────────────────────────────────────────


_STARTER_LINES = {
    "C1R",
    "721.221",
    "T2",
    "JY",
    "HHC",
    "GR",
    "CD165",
    "RA957",
    "HAP1",
    "HeLa",
    "HEK293",
    "THP-1",
    "SaOS-2",
    "A375",
    "K562",
    "GM12878",
}


@pytest.fixture(scope="module")
def depmap_index(tmp_path_factory):
    """Build the same packaged plus synthetic index once for read-only resolver tests."""
    from hitlist.line_expression import _load_packaged_union, write_line_expression_index
    from hitlist.parquet_io import concat_non_empty

    extra = pd.DataFrame(
        {
            "line_key": ["HeLa", "SAOS2", "K562"],
            "source_id": "DepMap_24Q4_gene",
            "granularity": "gene",
            "gene_name": "TP53",
            "gene_id": "",
            "transcript_id": "",
            "tpm": 1.0,
            "log2_tpm": 1.0,
        }
    )
    return write_line_expression_index(
        concat_non_empty([_load_packaged_union(), extra], extra.columns, sort=False),
        path=tmp_path_factory.mktemp("depmap") / "line_expression.parquet",
    )


@pytest.fixture
def installed_depmap(depmap_index, monkeypatch):
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", depmap_index.parent)


def test_registry_covers_starter_lines():
    names = {str(e.get("name")) for e in load_line_expression_anchors()}
    missing = _STARTER_LINES - names
    assert not missing, f"registry missing lines: {missing}"


def test_registry_entries_have_required_fields():
    for entry in load_line_expression_anchors():
        assert entry.get("name")
        assert "aliases" in entry
        assert "line_family" in entry
        assert "expression_backend" in entry


def test_sources_yaml_parses():
    sources = load_line_expression_sources()
    ids = {s.get("source_id") for s in sources}
    assert "ENCODE_GM12878_polyA_rnaseq" in ids
    assert "DepMap_24Q4_gene" in ids
    # Every source has a build_status the builder understands.
    for s in sources:
        assert s.get("build_status") in {"packaged", "downloadable", "placeholder"}


# ── Resolver: tier 1 ───────────────────────────────────────────────────────


def test_tier1_hela(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa cells")
    assert a.expression_match_tier == 1
    assert a.expression_key == "HeLa"
    assert a.expression_backend == "depmap_rna"
    assert a.expression_parent_key is None


def test_tier1_gm12878_direct():
    a = resolve_sample_expression_anchor("GM12878 cell line")
    assert a.expression_match_tier == 1
    assert a.expression_key == "GM12878"
    assert a.expression_backend == "encode_rnaseq"


def test_tier1_saos2_typo_alias_raos(installed_depmap):
    # RaOS is curated as a SaOS-2 alias per user note on issue #140.
    a = resolve_sample_expression_anchor("RaOS cells")
    assert a.expression_match_tier == 1
    assert a.expression_key == "SAOS2"


# ── Resolver: tier 2 (parent-line fallback) ────────────────────────────────


def test_tier2_hela_abc_ko_resolves_to_parent_hela(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa.ABC-KO-HLA-B*51:01 (ERAP1 shRNA)")
    assert a.expression_match_tier == 2
    assert a.expression_key == "HeLa"
    assert a.expression_parent_key == "HeLa"


@pytest.mark.parametrize(
    ("pmid", "sample_label"),
    [
        (26768311, "HeLa-sHLA-HLA-A*01:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-A*02:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*07:02 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*35:01 + vaccinia (VACV)"),
        (26768311, "HeLa-sHLA-HLA-B*45:01 + vaccinia (VACV)"),
        (23543059, "HeLa-sClass I + vaccinia (VACV)"),
    ],
)
def test_tier2_infected_shla_arms_do_not_claim_parental_hela_rna(
    installed_depmap, pmid, sample_label
):
    """Their labels hit the ``hela`` alias, and their material is not HeLa (#586).

    These arms left ``condition_mhc_context`` blank, so they resolved at tier 1
    — parental HeLa RNA reported as RNA measured in an sHLA transfectant —
    while their uninfected siblings resolved at tier 2 off the same data.
    """
    a = resolve_sample_expression_anchor(sample_label=sample_label, pmid=pmid)
    assert a.expression_match_tier == 2
    assert a.expression_key == "HeLa"
    assert a.expression_parent_key == "HeLa"


def test_hek293t_ace2_resolves_to_packaged_hek293_parent(tmp_path, monkeypatch):
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    # HEK293 now ships packaged HPA v24 gene TPM, so HEK293T derivatives resolve at tier 2.
    a = resolve_sample_expression_anchor("HEK293T-ACE2-TMPRSS2 (SARS-CoV-2-infected)")
    assert a.expression_match_tier == 2
    assert a.expression_backend == "packaged_rnaseq"
    assert a.expression_key == "HEK293"
    assert a.expression_parent_key == "HEK293"
    # Non-packaged DepMap derivative (HeLa.ABC-KO) falls back to tier 6 when neither
    # DepMap nor an indexed tissue profile is installed (#1586), keeping the tissue hint in reason.
    b = resolve_sample_expression_anchor("HeLa.ABC-KO cells")
    assert b.expression_match_tier == 6
    assert b.expression_backend == "none"
    assert b.expression_key == ""
    assert b.expression_parent_key is None
    assert "cervix, uterine" in b.reason


# ── Resolver: tier 3 (class anchor) ────────────────────────────────────────


def test_tier3_ebv_lcl_jy_falls_through_to_gm12878():
    # JY references a placeholder Pearson source — tier 1 must NOT fire
    # because no CSV ships yet.  Class-anchor = GM12878.
    a = resolve_sample_expression_anchor("JY (EBV-LCL)")
    assert a.expression_match_tier == 3
    assert a.expression_key == "GM12878"
    assert a.expression_backend == "encode_rnaseq"
    assert a.expression_parent_key == "GM12878"


def test_tier3_ebv_lcl_gr_goes_to_gm12878():
    a = resolve_sample_expression_anchor("GR (EBV-LCL)")
    assert a.expression_match_tier == 3
    assert a.expression_key == "GM12878"


def test_tier3_mono_allelic_host_t2_falls_to_k562(installed_depmap):
    a = resolve_sample_expression_anchor("T2 cells")
    assert a.expression_match_tier == 3
    assert a.expression_key == "K562"


def test_tier2_c1r_transfectant_resolves_to_packaged_c1r_parent(installed_depmap):
    # C1R now ships packaged parental RNA-seq (SRP142649 / SRR7065975), so
    # C1R-HLA single-allele transfectants resolve to parent C1R at tier 2.
    a = resolve_sample_expression_anchor("C1R-HLA-B*27:02")
    assert a.expression_match_tier == 2
    assert a.expression_key == "C1R"
    assert a.expression_parent_key == "C1R"


# ── Resolver: tier 5 (tissue surrogate) + tier 6 (no anchor) ───────────────


def test_tier5_caller_supplied_tissue_for_unknown_label():
    # Unindexed tissue never emits a dangling join key (#1586)
    unindexed = resolve_sample_expression_anchor(
        "Some unmapped widget sample",
        lineage_tissue="liver",
        available_profiles=frozenset(),
    )
    assert unindexed.expression_match_tier == 6
    assert unindexed.expression_backend == "none"
    assert unindexed.expression_key == ""
    assert "liver" in unindexed.reason

    # Indexed HPA tissue resolves cleanly at tier 5
    a = resolve_sample_expression_anchor(
        "Some unmapped widget sample",
        lineage_tissue="liver",
        available_profiles=frozenset({("HPA:liver", "hpa_tissue")}),
    )
    assert a.expression_match_tier == 5
    assert a.expression_backend == "hpa_tissue"
    assert a.expression_key == "HPA:liver"


def test_hap1_uses_packaged_depmap_rna(tmp_path, monkeypatch):
    from hitlist import downloads

    # Only packaged data: a stale index in the real data dir must not decide.
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    # DepMap's own HAP1 row ships in the package, so no bundle is needed.
    a = resolve_sample_expression_anchor("HAP1 wildtype")
    assert a.expression_match_tier == 1
    assert a.expression_backend == "depmap_rna"
    assert a.expression_key == "HAP1"


def test_tier6_truly_unknown():
    a = resolve_sample_expression_anchor("completely unknown widget line")
    assert a.expression_match_tier == 6
    assert a.expression_backend == "none"
    assert a.expression_key == ""


# ── Resolver: tier 4 (cancer-type surrogate, caller-supplied backend) ──────


def test_tier4_cancer_type_backend_invoked_for_known_tumor_line():
    # SaOS-2 has tier-1 data via DepMap → tier 4 won't fire for it.  Use a
    # sample whose exact-line and tier-3 don't apply: an unmapped skin
    # melanoma label with an explicit cancer_type and a tier-4 backend.
    def fake_backend(cancer_type):
        assert cancer_type == "cutaneous melanoma"
        return {
            "expression_backend": "pirlygenes_cohort",
            "expression_key": "SKCM_TCGA",
            "source_ids": ["pirlygenes:SKCM"],
        }

    a = resolve_sample_expression_anchor(
        "unmapped melanoma patient sample 42",
        cancer_type="cutaneous melanoma",
        cancer_type_backend=fake_backend,
    )
    assert a.expression_match_tier == 4
    assert a.expression_backend == "pirlygenes_cohort"
    assert a.expression_key == "SKCM_TCGA"


def test_tier4_backend_exception_is_swallowed():
    def bad_backend(cancer_type):
        raise RuntimeError("boom")

    a = resolve_sample_expression_anchor(
        "unmapped widget",
        cancer_type="lymphoma",
        cancer_type_backend=bad_backend,
        lineage_tissue="lymph node",
        available_profiles=frozenset({("HPA:lymph node", "hpa_tissue")}),
    )
    assert a.expression_match_tier == 5  # falls through to indexed tier 5


# ── Packaged-CSV loader ────────────────────────────────────────────────────


def test_packaged_gm12878_csv_loads_without_build(tmp_path, monkeypatch):
    # Point the hitlist data dir at an empty tmp dir so parquet load fails
    # and the loader MUST use the packaged CSV path.
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)
    df = load_line_expression(line_key="GM12878")
    assert not df.empty
    assert set(df["line_key"].unique()) == {"GM12878"}
    # Sanity: ~20k protein-coding genes with TPM > 0 for GM12878.
    assert len(df) > 10_000
    # Every row carries the expected provenance columns.
    for col in ("line_key", "source_id", "granularity", "tpm", "log2_tpm"):
        assert col in df.columns


def test_packaged_gm12878_gene_symbol_query_returns_tpm(tmp_path, monkeypatch):
    """Gene-symbol queries against GM12878 must return rows.

    Regression guard against the missing-``gene_name``-column bug
    (issue #150): if the packaged CSV stored only ``gene_id`` with
    an empty ``gene_name`` column, ``load_line_expression(gene_name="TP53")``
    would silently return zero rows and peptide-origin scoring via the
    EBV-LCL fallback anchor would be useless.
    """
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)
    # These three house-keeping genes must be highly expressed in any
    # healthy B-LCL; the probability of all three being zero is negligible.
    for gene in ("TP53", "GAPDH", "HLA-A"):
        df = load_line_expression(line_key="GM12878", gene_name=gene)
        assert not df.empty, f"gene_name={gene!r} returned no rows — CSV gene_name column empty?"
        assert df["gene_name"].iloc[0] == gene
        assert df["tpm"].iloc[0] > 0


# ── Peptide-origin ─────────────────────────────────────────────────────────


def _gene_only_fixture() -> pd.DataFrame:
    """Fixture: three genes expressed at distinct TPM in one sample."""
    return pd.DataFrame(
        {
            "line_key": ["TEST"] * 3,
            "source_id": ["test"] * 3,
            "granularity": ["gene"] * 3,
            "gene_id": ["ENSG1", "ENSG2", "ENSG3"],
            "gene_name": ["AAA", "BBB", "CCC"],
            "transcript_id": ["", "", ""],
            "tpm": [50.0, 5.0, 500.0],
            "log2_tpm": [5.67, 2.58, 8.97],
        }
    )


def test_peptide_origin_gene_only_picks_highest_tpm():
    df = _gene_only_fixture()
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=["AAA", "BBB", "CCC"],
        line_expression_df=df,
    )
    assert result["peptide_origin_gene"] == "CCC"
    assert result["peptide_origin_tpm"] == pytest.approx(500.0)
    assert result["peptide_origin_resolution"] == "gene_only"
    assert result["peptide_origin_n_supporting_transcripts"] == 0


def test_peptide_origin_gene_only_ignores_absent_genes():
    df = _gene_only_fixture()
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=["AAA", "ZZZ_NOT_IN_BACKEND"],
        line_expression_df=df,
    )
    assert result["peptide_origin_gene"] == "AAA"
    assert result["peptide_origin_tpm"] == pytest.approx(50.0)


def test_peptide_origin_empty_inputs_return_no_anchor():
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=[],
        line_expression_df=_gene_only_fixture(),
    )
    assert result["peptide_origin_resolution"] == "no_anchor"
    assert result["peptide_origin_gene"] == ""


def _transcript_fixture() -> pd.DataFrame:
    """Two genes with per-transcript TPM:

    - GENE_X: ENST-x1 (tpm 100), ENST-x2 (tpm 20).  Peptide PEPPY is encoded
      by ENST-x1 only.  Per-gene TPM = 100 (sum of encoding transcripts).
    - GENE_Y: ENST-y1 (tpm 300).  Peptide PEPPY NOT in ENST-y1's protein.
      Per-gene TPM = 0 (no encoding transcript).  Should lose to GENE_X
      despite raw transcript TPM being higher, because the peptide is
      spliced out.
    """
    rows = [
        ("GENE_X", "ENST-x1", 100.0),
        ("GENE_X", "ENST-x2", 20.0),
        ("GENE_Y", "ENST-y1", 300.0),
    ]
    return pd.DataFrame(
        [
            {
                "line_key": "TEST",
                "source_id": "test",
                "granularity": "transcript",
                "gene_id": "",
                "gene_name": g,
                "transcript_id": t,
                "tpm": tpm,
                "log2_tpm": 0.0,
            }
            for g, t, tpm in rows
        ]
    )


def test_peptide_origin_transcript_isoform_sum_filters_non_encoding_isoforms():
    """GENE_Y has higher raw TPM but splices out the peptide → GENE_X wins."""
    df = _transcript_fixture()

    transcript_protein = {
        "GENE_X": [
            ("ENST-x1", "MSTARTPEPPYENDPROTEIN"),  # contains PEPPY
            ("ENST-x2", "MSTARTNOPEPHEREENDPROTEIN"),  # no PEPPY
        ],
        "GENE_Y": [
            ("ENST-y1", "MSTARTNOPEPHEREENDPROTEIN"),  # no PEPPY
        ],
    }

    def lookup(gene_name):
        return transcript_protein.get(gene_name, [])

    result = compute_peptide_origin(
        peptide="PEPPY",
        candidate_genes=["GENE_X", "GENE_Y"],
        line_expression_df=df,
        transcript_lookup=lookup,
    )
    assert result["peptide_origin_gene"] == "GENE_X"
    assert result["peptide_origin_tpm"] == pytest.approx(100.0)
    assert result["peptide_origin_resolution"] == "transcript_isoform_sum"
    assert result["peptide_origin_dominant_transcript"] == "ENST-x1"
    assert result["peptide_origin_n_supporting_transcripts"] == 1


def test_peptide_origin_transcript_isoform_sum_handles_multiple_encoding_transcripts():
    df = _transcript_fixture()

    # Now both GENE_X transcripts encode the peptide — summed TPM = 120.
    transcript_protein = {
        "GENE_X": [
            ("ENST-x1", "MPEPPYX"),
            ("ENST-x2", "MSTARTPEPPYEND"),
        ],
        "GENE_Y": [
            ("ENST-y1", "MSTARTPEPPY"),  # single encoding transcript, tpm 300
        ],
    }

    def lookup(gene_name):
        return transcript_protein.get(gene_name, [])

    result = compute_peptide_origin(
        peptide="PEPPY",
        candidate_genes=["GENE_X", "GENE_Y"],
        line_expression_df=df,
        transcript_lookup=lookup,
    )
    # GENE_Y wins at 300 (single encoding transcript), GENE_X sum is 120.
    assert result["peptide_origin_gene"] == "GENE_Y"
    assert result["peptide_origin_tpm"] == pytest.approx(300.0)
    assert result["peptide_origin_dominant_transcript"] == "ENST-y1"
    assert result["peptide_origin_n_supporting_transcripts"] == 1


def test_peptide_origin_transcript_fallback_to_gene_only_when_no_lookup():
    """No transcript_lookup → gene-only path even if transcript rows are present."""
    df = pd.concat([_gene_only_fixture(), _transcript_fixture()], ignore_index=True)
    result = compute_peptide_origin(
        peptide="PEPPY",
        candidate_genes=["AAA", "BBB", "CCC"],
        line_expression_df=df,
        transcript_lookup=None,
    )
    assert result["peptide_origin_resolution"] == "gene_only"
    assert result["peptide_origin_gene"] == "CCC"


# ── SampleExpressionAnchor dataclass ───────────────────────────────────────


def test_sample_expression_anchor_is_immutable_dataclass():
    from dataclasses import FrozenInstanceError

    a = SampleExpressionAnchor(
        expression_backend="depmap_rna",
        expression_key="HeLa",
        expression_match_tier=1,
    )
    with pytest.raises(FrozenInstanceError):
        a.expression_backend = "mutated"  # type: ignore[misc]


# ── Word-boundary alias matcher ────────────────────────────────────────────


@pytest.mark.parametrize(
    "label",
    [
        "JYH",  # JY prefix, extra char — must NOT match
        "MC1R",  # C1R prefix on melanocortin receptor gene name
        "FOOHeLa",  # HeLa at end of longer token
        "AHelaX",
        "xhap1",
        "THP11",  # THP-1 / THP1 false positive
    ],
)
def test_word_boundary_blocks_false_positives(label):
    a = resolve_sample_expression_anchor(label)
    assert a.expression_match_tier == 6, f"{label!r} should not match any anchor"


@pytest.mark.parametrize(
    "label,expected_tier,expected_key",
    [
        ("JY", 3, "GM12878"),  # tier-3 via EBV-LCL class anchor
        ("JY cells", 3, "GM12878"),
        ("HAP1", 1, "HAP1"),  # packaged measured reference
        ("HAP1 cells", 1, "HAP1"),
        ("HeLa", 1, "HeLa"),
        ("hela cells", 1, "HeLa"),  # case-insensitive
        ("C1R", 1, "C1R"),  # packaged parental RNA-seq (SRP142649)
        ("HHC (EBV-LCL)", 3, "GM12878"),
        ("T2 cells", 3, "K562"),
    ],
)
def test_word_boundary_allows_true_positives(label, expected_tier, expected_key, installed_depmap):
    a = resolve_sample_expression_anchor(label)
    assert a.expression_match_tier == expected_tier
    assert a.expression_key == expected_key


def test_alias_starting_with_punctuation_matches_mid_string(installed_depmap):
    # ``.221`` alias must match inside ``721.221-...`` even though the
    # character before ``.`` is alphanumeric.  The left-boundary check is
    # skipped for punctuation-initial aliases.
    a = resolve_sample_expression_anchor("721.221-B*51:01 ERAP1 KO")
    assert a.expression_match_tier == 2  # .221 → 721.221 → 721.221-Cas9-sgNT engineered control
    assert a.expression_key == "721.221-Cas9-sgNT"
    assert a.expression_parent_key == "721.221-Cas9-sgNT"


def test_longest_alias_wins_over_shorter_substring(tmp_path, monkeypatch):
    from hitlist import downloads

    # Only packaged data: a stale index in the real data dir must not decide.
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    # "HAP1 TAP1 KO" contains both the HAP1 alias (4 chars) and
    # HAP1-KO's "hap1 tap1 ko" alias (12 chars).  The longer one wins.
    # The engineered sample uses parental RNA with tier-2 provenance.
    a = resolve_sample_expression_anchor("HAP1 TAP1 KO")
    assert a.expression_match_tier == 2
    assert a.expression_key == "HAP1"
    assert a.expression_parent_key == "HAP1"
    assert a.matched_alias == "hap1 tap1 ko"


def test_derivative_keeps_alias_match_without_parent_rna(tmp_path, monkeypatch):
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    a = resolve_sample_expression_anchor("HeLa.ABC-KO cells")
    assert a.expression_match_tier == 6
    assert a.expression_backend == "none"
    assert a.expression_key == ""
    assert a.matched_alias == "hela.abc-ko"


# ── resolve_line_key (builder harmonization) ───────────────────────────────


def test_resolve_line_key_exact_alias():
    from hitlist.line_expression import resolve_line_key

    assert resolve_line_key("hela") == "HeLa"
    assert resolve_line_key("HELA") == "HeLa"
    assert resolve_line_key("a375") == "A375"


def test_resolve_line_key_canonical_name():
    from hitlist.line_expression import resolve_line_key

    # Canonical registry names (even though they're not in the aliases list).
    assert resolve_line_key("HeLa") == "HeLa"
    assert resolve_line_key("GM12878") == "GM12878"


def test_resolve_line_key_punctuation_stripped():
    from hitlist.line_expression import resolve_line_key

    # DepMap's StrippedCellLineName drops punctuation: "SaOS-2" → "SAOS2",
    # "THP-1" → "THP1".  The resolver matches both forms.
    assert resolve_line_key("SAOS2") == "SAOS2"
    assert resolve_line_key("saos2") == "SAOS2"
    assert resolve_line_key("THP1") == "THP1"
    assert resolve_line_key("thp1") == "THP1"


def test_resolve_line_key_missing_returns_none():
    from hitlist.line_expression import resolve_line_key

    assert resolve_line_key("completely-unknown-line") is None
    assert resolve_line_key("") is None


def test_resolve_line_key_skips_none_backend_entries():
    from hitlist.line_expression import resolve_line_key

    # "HeLa.ABC-KO" has expression_backend == "none" — it shouldn't be a
    # harmonization target (the DepMap builder would end up stamping
    # line_key="HeLa.ABC-KO" on rows that should be routed to HeLa).
    assert resolve_line_key("HeLa.ABC-KO") != "HeLa.ABC-KO"


# ── SampleExpressionAnchor — provenance fidelity ───────────────────────────


def test_tier1_carries_entry_source_ids(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa cells")
    assert "DepMap_24Q4_gene" in a.source_ids
    assert a.matched_alias == "hela"


def test_tier2_carries_parent_source_ids(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa.ABC-KO-HLA-B*51:01 (ERAP1 shRNA)")
    assert a.expression_match_tier == 2
    assert a.expression_parent_key == "HeLa"
    assert "DepMap_24Q4_gene" in a.source_ids


def test_tier3_carries_class_anchor_source_ids():
    a = resolve_sample_expression_anchor("JY (EBV-LCL)")
    assert a.expression_match_tier == 3
    assert a.source_ids == ("ENCODE_GM12878_polyA_rnaseq",)


def test_tier5_carries_hpa_source_id():
    from hitlist.line_expression import HPA_V24_TISSUE_SOURCE_ID

    a = resolve_sample_expression_anchor(
        "unknown line",
        lineage_tissue="liver",
        available_profiles=frozenset({("HPA:liver", "hpa_tissue")}),
    )
    assert a.expression_match_tier == 5
    assert a.source_ids == (HPA_V24_TISSUE_SOURCE_ID,)


def test_tier6_has_empty_source_ids():
    a = resolve_sample_expression_anchor("completely unknown widget line")
    assert a.source_ids == ()
    assert a.expression_parent_key is None


# ── compute_peptide_origin — more edge cases ───────────────────────────────


def test_peptide_origin_gene_only_no_genes_in_backend_returns_no_anchor():
    # All candidate genes absent from the expression table → no_anchor
    # (distinct from "empty candidate list").
    df = _gene_only_fixture()
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=["NOT_X", "NOT_Y"],
        line_expression_df=df,
    )
    assert result["peptide_origin_resolution"] == "no_anchor"


def test_peptide_origin_deterministic_tie_break():
    # Two candidate genes with identical TPM → alphabetical winner.
    df = pd.DataFrame(
        {
            "line_key": ["TEST"] * 2,
            "source_id": ["test"] * 2,
            "granularity": ["gene"] * 2,
            "gene_id": ["ENSG1", "ENSG2"],
            "gene_name": ["BETA", "ALPHA"],
            "transcript_id": ["", ""],
            "tpm": [100.0, 100.0],
            "log2_tpm": [6.66, 6.66],
        }
    )
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=["BETA", "ALPHA"],
        line_expression_df=df,
    )
    assert result["peptide_origin_gene"] == "ALPHA"


def test_peptide_origin_dict_input_preserves_gene_id():
    df = _gene_only_fixture()
    result = compute_peptide_origin(
        peptide="ABCDEFGHIJK",
        candidate_genes=[
            {"gene_name": "CCC", "gene_id": "ENSG_CCC"},
            {"gene_name": "AAA", "gene_id": ""},
        ],
        line_expression_df=df,
    )
    assert result["peptide_origin_gene"] == "CCC"
    assert result["peptide_origin_gene_id"] == "ENSG_CCC"


def test_peptide_origin_transcript_no_encoding_isoforms_returns_no_anchor():
    """When transcript rows exist but no isoform encodes the peptide,
    the transcript path yields nothing — fall through to gene-only which
    also has no gene rows (this fixture is transcript-only) → no_anchor.
    """
    df = _transcript_fixture()

    def lookup(gene_name):
        # No transcript's translation contains "NOTPEP".
        if gene_name == "GENE_X":
            return [("ENST-x1", "MONLY"), ("ENST-x2", "MELSE")]
        if gene_name == "GENE_Y":
            return [("ENST-y1", "MSOMETHING")]
        return []

    result = compute_peptide_origin(
        peptide="NOTPEP",
        candidate_genes=["GENE_X", "GENE_Y"],
        line_expression_df=df,
        transcript_lookup=lookup,
    )
    assert result["peptide_origin_resolution"] == "no_anchor"


def test_peptide_origin_transcript_counts_each_transcript_once():
    """A transcript that encodes the peptide at multiple positions is
    counted *once* — the transcript's TPM is the abundance of that
    molecule, not copies of the peptide per molecule.
    """
    df = _transcript_fixture()

    def lookup(gene_name):
        # GENE_X transcript x1 encodes PEPPY at TWO positions.
        if gene_name == "GENE_X":
            return [
                ("ENST-x1", "MPEPPYPEPPYEND"),  # two PEPPY sites
                ("ENST-x2", "MEMPTY"),
            ]
        return []

    result = compute_peptide_origin(
        peptide="PEPPY",
        candidate_genes=["GENE_X"],
        line_expression_df=df,
        transcript_lookup=lookup,
    )
    # Despite two sites in ENST-x1 (tpm 100), contribute only 100, not 200.
    assert result["peptide_origin_tpm"] == pytest.approx(100.0)
    assert result["peptide_origin_n_supporting_transcripts"] == 1


def test_peptide_origin_transcript_strips_version_before_lookup():
    """Proteome transcript IDs are usually versioned (ENST0000...2); parquet
    IDs are unversioned.  The compute kernel strips version before matching.
    """
    df = pd.DataFrame(
        [
            {
                "line_key": "TEST",
                "source_id": "test",
                "granularity": "transcript",
                "gene_id": "",
                "gene_name": "GENE_X",
                "transcript_id": "ENST1",
                "tpm": 100.0,
                "log2_tpm": 6.66,
            },
        ]
    )

    def lookup(gene_name):
        # Simulate pyensembl returning a versioned ID.
        return [("ENST1.12", "MPEPPY")] if gene_name == "GENE_X" else []

    result = compute_peptide_origin(
        peptide="PEPPY",
        candidate_genes=["GENE_X"],
        line_expression_df=df,
        transcript_lookup=lookup,
    )
    assert result["peptide_origin_gene"] == "GENE_X"
    assert result["peptide_origin_dominant_transcript"] == "ENST1"
    assert result["peptide_origin_tpm"] == pytest.approx(100.0)


# ── Corrupted-parquet fallback ─────────────────────────────────────────────


def test_corrupted_parquet_falls_back_to_packaged_csv(tmp_path, monkeypatch):
    """If line_expression.parquet is unreadable, the loader warns and
    returns the packaged CSV union.
    """
    from hitlist import downloads
    from hitlist import line_expression as le

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)
    # Write a garbage file where the parquet is expected.
    p = tmp_path / "line_expression.parquet"
    p.write_bytes(b"NOT A PARQUET FILE")

    # The loader cache from earlier tests may remember a good parquet —
    # invalidate it.
    le._load_packaged_csv.cache_clear()

    with pytest.warns(RuntimeWarning, match="Failed to read"):
        df = le.load_line_expression(line_key="GM12878")

    assert not df.empty
    assert set(df["line_key"].unique()) == {"GM12878"}


# ── generate_sample_expression_table ───────────────────────────────────────


def test_generate_sample_expression_table_shape():
    from hitlist.export import generate_sample_expression_table

    df = generate_sample_expression_table(mhc_class="I")
    assert len(df) > 0
    for col in (
        "sample_label",
        "pmid",
        "study_label",
        "mhc_class",
        "expression_backend",
        "expression_key",
        "expression_match_tier",
        "expression_parent_key",
        "expression_source_ids",
        "expression_reason",
        "expression_matched_alias",
    ):
        assert col in df.columns, f"missing column: {col}"
    # Every row must carry a tier in 1..6.
    tiers = set(df["expression_match_tier"].dropna().astype(int).unique())
    assert tiers.issubset({1, 2, 3, 4, 5, 6})
    # The packaged GM12878 entry means at least one tier-1 or tier-3 row
    # fires for EBV-LCL samples in the curated overrides.
    assert (df["expression_backend"] != "none").any()


def test_generate_sample_expression_table_semicolon_joined_source_ids():
    from hitlist.export import generate_sample_expression_table

    df = generate_sample_expression_table(mhc_class="I")
    non_empty = df[df["expression_source_ids"] != ""]
    assert not non_empty.empty
    # Source IDs are semicolon-joined strings, never Python tuples/lists.
    for val in non_empty["expression_source_ids"]:
        assert isinstance(val, str)
        assert "," not in val  # separator should be ";"


# ── _attach_peptide_origin end-to-end ──────────────────────────────────────


def _mini_observations_df() -> pd.DataFrame:
    """Three MS rows: two JY samples (same peptide, one with a candidate gene
    that has transcript rows) and one HeLa sample.
    """
    return pd.DataFrame(
        {
            "peptide": ["ABCDEFGHIJK", "ABCDEFGHIJK", "LMNOPQRSTUV"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "HLA-A*02:01"],
            "pmid": [12345, 12345, 67890],
            "study_label": ["JY-study", "JY-study", "HeLa-study"],
            "sample_label": ["JY (EBV-LCL)", "JY (EBV-LCL)", "HeLa cells"],
            "evidence_kind": ["ms", "ms", "ms"],
        }
    )


def test_attach_peptide_origin_populates_provenance_columns(monkeypatch, installed_depmap):
    from hitlist import line_expression as le
    from hitlist.export import _attach_peptide_origin

    # Stub load_peptide_mappings so no real parquet is required.
    def fake_mappings(peptide=None, columns=None, **_):
        peps = list(peptide or [])
        rows = []
        for p in peps:
            if p == "ABCDEFGHIJK":
                rows.append(
                    {"peptide": p, "gene_name": "TP53", "gene_id": "ENSG_TP53", "protein_id": ""}
                )
            elif p == "LMNOPQRSTUV":
                rows.append(
                    {"peptide": p, "gene_name": "MYC", "gene_id": "ENSG_MYC", "protein_id": ""}
                )
        return pd.DataFrame(
            rows,
            columns=["peptide", "gene_name", "gene_id", "protein_id"],
        )

    monkeypatch.setattr("hitlist.mappings.load_peptide_mappings", fake_mappings)

    # Capture the un-patched loader before monkeypatching, otherwise the
    # fallback branch would recurse into the stub.
    original_load = le.load_line_expression

    def fake_load(line_key=None, **_):
        if line_key == "HeLa":
            return pd.DataFrame(
                {
                    "line_key": ["HeLa"],
                    "source_id": ["mock"],
                    "granularity": ["gene"],
                    "gene_id": ["ENSG_MYC"],
                    "gene_name": ["MYC"],
                    "transcript_id": [""],
                    "tpm": [123.4],
                    "log2_tpm": [7.0],
                }
            )
        # JY resolves to GM12878 at tier 3; load packaged union for it.
        return original_load(line_key=line_key)

    monkeypatch.setattr("hitlist.line_expression.load_line_expression", fake_load)

    df = _attach_peptide_origin(_mini_observations_df())

    # Every row has the four provenance columns populated.
    for col in (
        "expression_backend",
        "expression_key",
        "expression_match_tier",
        "expression_parent_key",
        "peptide_origin_gene",
        "peptide_origin_tpm",
        "peptide_origin_resolution",
    ):
        assert col in df.columns

    # JY samples get tier-3 GM12878.
    jy_rows = df[df["sample_label"] == "JY (EBV-LCL)"]
    assert set(jy_rows["expression_match_tier"]) == {3}
    assert set(jy_rows["expression_key"]) == {"GM12878"}
    assert set(jy_rows["expression_parent_key"]) == {"GM12878"}

    # HeLa row gets tier-1 HeLa with the stubbed MYC TPM.
    hela_rows = df[df["sample_label"] == "HeLa cells"]
    assert set(hela_rows["expression_match_tier"]) == {1}
    assert set(hela_rows["expression_key"]) == {"HeLa"}
    assert set(hela_rows["peptide_origin_gene"]) == {"MYC"}
    assert hela_rows["peptide_origin_tpm"].iloc[0] == pytest.approx(123.4)
    assert set(hela_rows["peptide_origin_resolution"]) == {"gene_only"}


def test_attach_peptide_origin_empty_frame_is_a_noop():
    from hitlist.export import _attach_peptide_origin

    empty = pd.DataFrame(columns=["peptide", "sample_label", "pmid"])
    out = _attach_peptide_origin(empty)
    # All provenance columns present, even when df is empty.
    for col in (
        "expression_backend",
        "expression_key",
        "expression_match_tier",
        "expression_parent_key",
        "peptide_origin_gene",
        "peptide_origin_tpm",
    ):
        assert col in out.columns
    assert len(out) == 0


def test_attach_peptide_origin_deduplicates_on_unique_pairs(monkeypatch):
    """Same (peptide, sample) pair repeated N times must be scored once."""
    from hitlist.export import _attach_peptide_origin

    call_count = {"n": 0}

    def fake_mappings(peptide=None, columns=None, **_):
        peps = list(peptide or [])
        return pd.DataFrame(
            [{"peptide": p, "gene_name": "MYC", "gene_id": "", "protein_id": ""} for p in peps]
        )

    monkeypatch.setattr("hitlist.mappings.load_peptide_mappings", fake_mappings)

    def fake_compute(peptide, **_):
        call_count["n"] += 1
        return {
            "peptide_origin_gene": "MYC",
            "peptide_origin_gene_id": "",
            "peptide_origin_tpm": 1.0,
            "peptide_origin_log2_tpm": 1.0,
            "peptide_origin_dominant_transcript": "",
            "peptide_origin_n_supporting_transcripts": 0,
            "peptide_origin_resolution": "gene_only",
        }

    monkeypatch.setattr("hitlist.line_expression.compute_peptide_origin", fake_compute)

    def fake_load(line_key=None, **_):
        return pd.DataFrame(
            {
                "line_key": [line_key or "HeLa"],
                "source_id": ["mock"],
                "granularity": ["gene"],
                "gene_id": [""],
                "gene_name": ["MYC"],
                "transcript_id": [""],
                "tpm": [1.0],
                "log2_tpm": [1.0],
            }
        )

    monkeypatch.setattr("hitlist.line_expression.load_line_expression", fake_load)

    df = pd.DataFrame(
        {
            "peptide": ["ABCDE"] * 100,
            "sample_label": ["HAP1 wildtype"] * 100,
            "pmid": [1] * 100,
            "study_label": ["S"] * 100,
        }
    )
    _attach_peptide_origin(df)
    assert call_count["n"] == 1, f"scorer should run once, ran {call_count['n']}"


# ── Builder: _read_depmap_csv + harmonization ──────────────────────────────


def test_read_depmap_csv_gene_granularity(tmp_path):
    from hitlist.builder import _read_depmap_csv

    src = tmp_path / "depmap_gene.csv"
    # Wide DepMap-shape: rows = ModelID, columns = "GENE (entrez)"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002"],
            "TP53 (7157)": [6.0, 3.0],
            "MYC (4609)": [4.5, 5.5],
        }
    ).to_csv(src, index=False)

    long = _read_depmap_csv(src, granularity="gene")
    assert set(long["line_key"]) == {"ACH-001", "ACH-002"}
    assert set(long["gene_name"]) == {"TP53", "MYC"}
    assert set(long["granularity"]) == {"gene"}
    # log2(TPM+1) → TPM round-trips.
    tp53_ach001 = long[(long["gene_name"] == "TP53") & (long["line_key"] == "ACH-001")]
    assert tp53_ach001["log2_tpm"].iloc[0] == pytest.approx(6.0)
    assert tp53_ach001["tpm"].iloc[0] == pytest.approx(2.0**6.0 - 1.0)


def test_read_depmap_csv_transcript_granularity(tmp_path):
    from hitlist.builder import _read_depmap_csv

    src = tmp_path / "depmap_tx.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001"],
            "ENST00000269305.9 (TP53)": [5.0],
            "ENST00000377970.9 (MYC)": [3.0],
        }
    ).to_csv(src, index=False)

    long = _read_depmap_csv(src, granularity="transcript")
    assert set(long["transcript_id"]) == {"ENST00000269305", "ENST00000377970"}
    assert set(long["gene_name"]) == {"TP53", "MYC"}
    assert set(long["granularity"]) == {"transcript"}


def test_read_depmap_csv_empty_file_returns_empty_frame(tmp_path):
    from hitlist.builder import _read_depmap_csv

    src = tmp_path / "empty.csv"
    pd.DataFrame(columns=["ModelID"]).to_csv(src, index=False)
    out = _read_depmap_csv(src, granularity="gene")
    assert out.empty


def test_read_depmap_csv_drops_nan_values(tmp_path):
    from hitlist.builder import _read_depmap_csv

    src = tmp_path / "depmap_gene.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002"],
            "TP53 (7157)": [6.0, None],
        }
    ).to_csv(src, index=False)

    long = _read_depmap_csv(src, granularity="gene")
    # The NaN row is dropped.
    assert len(long) == 1
    assert long["line_key"].iloc[0] == "ACH-001"


def test_load_depmap_model_lookup_reads_stripped_cell_line_name(tmp_path):
    from hitlist.builder import _load_depmap_model_lookup

    model = tmp_path / "Model.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002", "ACH-003"],
            "StrippedCellLineName": ["HELA", "A375", ""],
            "CellLineName": ["HeLa", "A-375", "Some Line"],
        }
    ).to_csv(model, index=False)

    lookup = _load_depmap_model_lookup(model)
    assert lookup["ACH-001"] == "HELA"
    assert lookup["ACH-002"] == "A375"
    # Falls back to CellLineName when StrippedCellLineName is empty.
    assert lookup["ACH-003"] == "Some Line"


def test_load_depmap_model_lookup_missing_file_returns_empty():
    from hitlist.builder import _load_depmap_model_lookup

    assert _load_depmap_model_lookup(None) == {}
    assert _load_depmap_model_lookup(Path("/nonexistent/Model.csv")) == {}


def test_harmonize_depmap_line_keys_maps_modelids_via_registry():
    from hitlist.builder import _harmonize_depmap_line_keys

    df = pd.DataFrame(
        {
            "line_key": ["ACH-001", "ACH-002", "ACH-UNKNOWN"],
            "granularity": ["gene"] * 3,
            "gene_name": ["TP53"] * 3,
            "tpm": [1.0] * 3,
            "log2_tpm": [1.0] * 3,
        }
    )
    model_lookup = {
        "ACH-001": "HELA",
        "ACH-002": "SAOS2",
        "ACH-UNKNOWN": "TOTALLY_UNKNOWN_LINE",
    }

    out = _harmonize_depmap_line_keys(df, model_lookup=model_lookup)
    # ACH-001 → HELA → HeLa ; ACH-002 → SAOS2 → SAOS2 ; ACH-UNKNOWN drops.
    assert set(out["line_key"]) == {"HeLa", "SAOS2"}
    assert len(out) == 2


def test_harmonize_depmap_line_keys_empty_lookup_tries_alias_passthrough():
    """Without a Model.csv lookup, the harmonizer still resolves if the
    raw row IDs happen to be display names (e.g. some older DepMap releases).
    """
    from hitlist.builder import _harmonize_depmap_line_keys

    df = pd.DataFrame(
        {
            "line_key": ["HELA", "A375", "bogus-name"],
            "granularity": ["gene"] * 3,
            "gene_name": ["TP53"] * 3,
            "tpm": [1.0] * 3,
            "log2_tpm": [1.0] * 3,
        }
    )
    out = _harmonize_depmap_line_keys(df, model_lookup={})
    assert set(out["line_key"]) == {"HeLa", "A375"}


def test_harmonize_depmap_empty_input_returns_empty():
    from hitlist.builder import _harmonize_depmap_line_keys

    out = _harmonize_depmap_line_keys(pd.DataFrame())
    assert out.empty


# ── Builder: build_line_expression end-to-end ──────────────────────────────


def test_build_line_expression_with_stubbed_depmap(tmp_path, monkeypatch):
    """End-to-end: register synthetic DepMap files + Model.csv, run the
    builder, check the parquet holds registry-harmonized line_keys.
    """
    from hitlist import downloads
    from hitlist.builder import build_line_expression

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)

    # Synthetic DepMap gene TPM + Model.csv.
    gene_csv = tmp_path / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002", "ACH-099"],
            "TP53 (7157)": [6.0, 3.0, 2.0],
            "MYC (4609)": [4.5, 5.5, 1.0],
        }
    ).to_csv(gene_csv, index=False)

    model_csv = tmp_path / "Model.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002", "ACH-099"],
            "StrippedCellLineName": ["HELA", "SAOS2", "UNRELATED_LINE"],
            "CellLineName": ["HeLa", "SaOS-2", "Unrelated"],
        }
    ).to_csv(model_csv, index=False)

    downloads.register("depmap_rna", gene_csv)
    downloads.register("depmap_models", model_csv)

    df = build_line_expression(verbose=False)

    # DepMap rows harmonized: ACH-001→HeLa, ACH-002→SAOS2, ACH-099 dropped.
    depmap_rows = df[df["source_id"] == "DepMap_24Q4_gene"]
    assert set(depmap_rows["line_key"]) == {"HeLa", "SAOS2"}
    assert len(depmap_rows) == 4  # 2 lines x 2 genes

    # Packaged GM12878 rows still present.
    assert (df["source_id"] == "ENCODE_GM12878_polyA_rnaseq").any()
    assert "GM12878" in df["line_key"].unique()

    # parent_line_key stamped from the registry.
    hela_rows = df[df["line_key"] == "HeLa"]
    assert set(hela_rows["parent_line_key"]) == {"HeLa"}


def test_build_line_expression_no_sources_writes_empty_parquet(tmp_path, monkeypatch):
    from hitlist import downloads
    from hitlist.builder import build_line_expression

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)

    # Swap the packaged-union loader to return empty — simulates an
    # environment where neither packaged CSVs nor DepMap are available.
    import hitlist.line_expression as le

    monkeypatch.setattr(le, "_load_packaged_union", lambda: pd.DataFrame())

    df = build_line_expression(verbose=False)
    assert df.empty
    # Empty parquet is still written (so downstream loaders see a built state).
    p = tmp_path / "line_expression.parquet"
    assert p.exists()
    # Schema is preserved.
    read = pd.read_parquet(p)
    assert "line_key" in read.columns
    assert "backend" in read.columns


# ── Resolver: additional edge cases ────────────────────────────────────────


def test_resolver_prefers_cell_name_when_sample_label_empty(installed_depmap):
    a = resolve_sample_expression_anchor("", cell_name="HeLa cells")
    assert a.expression_match_tier == 1
    assert a.expression_key == "HeLa"


def test_resolver_joins_sample_label_and_cell_name(installed_depmap):
    # Both contribute to the search string.
    a = resolve_sample_expression_anchor("donor 42", cell_name="HeLa")
    assert a.expression_match_tier == 1
    assert a.expression_key == "HeLa"


def test_resolver_empty_label_falls_to_tier6():
    a = resolve_sample_expression_anchor("")
    assert a.expression_match_tier == 6


def test_resolver_reason_is_informative(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa cells")
    assert "exact line match" in a.reason
    assert a.matched_alias is not None


def test_resolver_tier2_reason_mentions_parent(installed_depmap):
    a = resolve_sample_expression_anchor("HeLa.ABC-KO-HLA-B*51:01")
    assert "parent-line fallback" in a.reason
    assert "HeLa" in a.reason


def test_resolver_tier3_reason_mentions_class_anchor():
    a = resolve_sample_expression_anchor("JY (EBV-LCL)")
    assert "class anchor" in a.reason
    assert "ebv_lcl" in a.reason


# ── Resolver: cancer-type tier 4 additional cases ──────────────────────────


def test_tier4_backend_returning_empty_result_falls_through():
    """A backend that returns {} must not be counted as a tier-4 hit."""

    def empty_backend(cancer_type):
        return {}

    a = resolve_sample_expression_anchor(
        "random patient sample",
        cancer_type="melanoma",
        cancer_type_backend=empty_backend,
        lineage_tissue="skin",
        available_profiles=frozenset({("HPA:skin", "hpa_tissue")}),
    )
    assert a.expression_match_tier == 5  # falls through to indexed tier 5


def test_tier4_preserves_backend_source_ids():
    def fake(cancer_type):
        return {
            "expression_backend": "pirlygenes",
            "expression_key": "BRCA",
            "source_ids": ["pirlygenes:BRCA", "tcga:BRCA"],
        }

    a = resolve_sample_expression_anchor(
        "unmapped tumor",
        cancer_type="breast",
        cancer_type_backend=fake,
    )
    assert a.expression_match_tier == 4
    assert a.source_ids == ("pirlygenes:BRCA", "tcga:BRCA")


# ── _source_stamp pmid handling ────────────────────────────────────────────


def test_source_stamp_preserves_pmid_zero():
    """pmid==0 is not a real case, but ``int(x) if x else pd.NA`` would lose
    it — this test pins down the ``is not None`` semantics in
    :func:`hitlist.line_expression._source_stamp`.
    """
    from hitlist.line_expression import _source_stamp

    s = _source_stamp({"source_id": "x", "pmid": 0})
    assert s["pmid"] == 0


def test_source_stamp_missing_pmid_is_na():
    from hitlist.line_expression import _source_stamp

    s = _source_stamp({"source_id": "x"})
    assert pd.isna(s["pmid"])


# ── CLI dispatch smoke tests ───────────────────────────────────────────────


def test_cli_export_samples_with_expression_anchors_calls_new_function(
    monkeypatch, tmp_path, capsys
):
    """`hitlist export samples --with-expression-anchors` must route to
    ``generate_sample_expression_table`` (not the default acquisition-metadata
    table).  Stub both candidate functions and assert only the new one fires.
    """
    import argparse

    import hitlist.cli_export as cli_export
    import hitlist.export as export

    called: dict[str, bool] = {"anchor": False, "plain": False}

    def fake_anchor(mhc_class=None, cancer_type_backend=None):
        called["anchor"] = True
        return pd.DataFrame({"sample_label": ["X"], "expression_backend": ["depmap_rna"]})

    def fake_plain(mhc_class=None, apm_only=False):
        called["plain"] = True
        return pd.DataFrame({"sample_label": ["Y"]})

    # Both symbols are re-imported into ``_export``'s local scope from
    # ``hitlist.export`` at call time, so patching the source module is what
    # the dispatcher actually sees.
    monkeypatch.setattr(export, "generate_sample_expression_table", fake_anchor)
    monkeypatch.setattr(export, "generate_ms_samples_table", fake_plain)

    args = argparse.Namespace(
        command="export",
        export_command="samples",
        mhc_class="I",
        with_expression_anchors=True,
        output=str(tmp_path / "out.csv"),
    )
    cli_export._export(args)
    assert called == {"anchor": True, "plain": False}
    assert (tmp_path / "out.csv").exists()


def test_cli_export_samples_default_routes_to_ms_samples_table(monkeypatch, tmp_path):
    """Without --with-expression-anchors, the dispatcher keeps the original
    ``generate_ms_samples_table`` behavior.
    """
    import argparse

    import hitlist.cli_export as cli_export
    import hitlist.export as export

    called: dict[str, bool] = {"anchor": False, "plain": False}

    def fake_anchor(mhc_class=None, cancer_type_backend=None):
        called["anchor"] = True
        return pd.DataFrame({"sample_label": ["X"]})

    def fake_plain(mhc_class=None, apm_only=False):
        called["plain"] = True
        return pd.DataFrame({"sample_label": ["Y"]})

    monkeypatch.setattr(export, "generate_sample_expression_table", fake_anchor)
    monkeypatch.setattr(export, "generate_ms_samples_table", fake_plain)

    args = argparse.Namespace(
        command="export",
        export_command="samples",
        mhc_class=None,
        with_expression_anchors=False,
        output=str(tmp_path / "out.csv"),
    )
    cli_export._export(args)
    assert called == {"anchor": False, "plain": True}


def test_cli_export_line_expression_passes_filters_through(monkeypatch, tmp_path):
    """`hitlist export line-expression` must forward --line-key / --gene-name /
    --granularity / --source-id to :func:`load_line_expression`.
    """
    import argparse

    import hitlist.cli_export as cli_export
    import hitlist.line_expression as le

    captured: dict = {}

    def fake_load(
        line_key=None,
        gene_name=None,
        gene_id=None,
        granularity=None,
        source_id=None,
        columns=None,
        transcript_id=None,
    ):
        captured.update(
            line_key=line_key,
            gene_name=gene_name,
            gene_id=gene_id,
            granularity=granularity,
            source_id=source_id,
        )
        return pd.DataFrame({"line_key": ["HeLa"], "gene_name": ["TP53"], "tpm": [10.0]})

    monkeypatch.setattr(le, "load_line_expression", fake_load)

    args = argparse.Namespace(
        command="export",
        export_command="line-expression",
        line_key=["HeLa"],
        gene_name=["TP53"],
        gene_id=None,
        granularity="gene",
        source_id=None,
        output=str(tmp_path / "out.csv"),
    )
    cli_export._export(args)
    assert captured == {
        "line_key": ["HeLa"],
        "gene_name": ["TP53"],
        "gene_id": None,
        "granularity": "gene",
        "source_id": None,
    }
    assert (tmp_path / "out.csv").exists()


def test_cli_export_training_with_peptide_origin_flag_threads_through(monkeypatch):
    """`hitlist export training --with-peptide-origin --proteome-release N`
    must forward both flags to :func:`generate_training_table`.
    """
    import argparse

    from hitlist.cli_export import _export_training

    captured: dict = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"evidence_kind": ["ms"], "peptide": ["AAAAAAAAA"]})

    monkeypatch.setattr("hitlist.export.generate_training_table", fake)

    args = argparse.Namespace(
        include_evidence="ms",
        mhc_class="I",
        species=None,
        source=None,
        instrument_type=None,
        acquisition_mode=None,
        mono_allelic=None,
        min_allele_resolution=None,
        mhc_allele=None,
        gene=None,
        gene_name=None,
        gene_id=None,
        peptide=None,
        serotype=None,
        length_min=None,
        length_max=None,
        map_source_proteins=False,
        with_peptide_origin=True,
        proteome_release=114,
    )
    _export_training(args)
    assert captured["with_peptide_origin"] is True
    assert captured["proteome_release"] == 114


# ── Index staleness against the packaged inputs (#577) ─────────────────────


def _index(path: Path, pairs, *, stamp=None, profiled: bool = True) -> None:
    """An index holding ``pairs``, written as some earlier release would have.

    ``stamp=None`` omits the stamp (every index before #577).  ``profiled``
    shapes it like a post-#357 build — a ``profile_id`` column, ``PR-...`` on
    transcript rows and empty on gene rows — and ``profiled=False`` like a
    pre-#357 build, which had no such column at all.
    """
    import json

    from hitlist.line_expression import INDEX_STAMP_METADATA_KEY
    from hitlist.parquet_io import atomic_write_parquet

    frame = pd.DataFrame(pairs, columns=["line_key", "source_id"])
    frame["granularity"] = [
        "transcript" if "transcript" in source else "gene" for source in frame.source_id
    ]
    frame["gene_name"] = "TP53"
    frame["tpm"] = 1.0
    if profiled:
        frame["profile_id"] = [
            "PR-1" if granularity == "transcript" else "" for granularity in frame.granularity
        ]
    metadata = None if stamp is None else {INDEX_STAMP_METADATA_KEY: json.dumps(stamp).encode()}
    atomic_write_parquet(frame, path, metadata=metadata)


def _stale_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "Line expression index at" in str(w.message)]


def _packaged_count(line_key: str) -> int:
    from hitlist.line_expression import _load_packaged_union

    return int(_load_packaged_union().line_key.eq(line_key).sum())


@pytest.fixture
def isolated_index(tmp_path, monkeypatch):
    from hitlist import downloads

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    return tmp_path / "line_expression.parquet"


def test_packaged_rows_are_enriched_without_an_index(isolated_index):
    """No index: readers get the rows a build writes, not raw CSV rows.

    Without a built index, ``load_line_expression`` enriches packaged CSV rows
    with source metadata (``backend``, ``parent_line_key``) and fills any blank
    ``gene_name`` values from the packaged ENSG -> HGNC map.
    """
    from hitlist.line_expression import (
        _gene_name_map,
        _load_packaged_union,
        enrich_line_expression_rows,
    )

    raw = _load_packaged_union()
    raw = raw[raw.line_key.eq("GM12878")]
    rows = load_line_expression(line_key="GM12878")
    assert len(rows) == len(raw)
    assert set(rows.backend) == {"encode_rnaseq"}
    assert set(rows.parent_line_key) == {"GM12878"}
    assert rows.gene_name.fillna("").ne("").sum() > 40_000

    # Verify the packaged ENSG -> HGNC backfill populates blank gene_name rows.
    blanked = raw.copy()
    blanked["gene_name"] = ""
    mapped = blanked.gene_id.fillna("").str.split(".").str[0].map(_gene_name_map()).fillna("")
    covered = mapped.ne("")
    assert covered.sum() > 9000
    enriched = enrich_line_expression_rows(blanked)
    by_id = dict(zip(enriched.gene_id, enriched.gene_name))
    assert all(by_id[gid] == name for gid, name in zip(blanked.gene_id[covered], mapped[covered]))
    symbol = mapped[covered].iloc[0]
    assert not load_line_expression(line_key="GM12878", gene_name=symbol).empty


def test_legacy_index_with_only_packaged_rows_says_nothing_is_lost(isolated_index):
    """A 1.62.x index kept HAP1 at tier 5 in a release that packages its RNA."""
    _index(isolated_index, [("GM12878", "ENCODE_GM12878_polyA_rnaseq")])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        anchor = resolve_sample_expression_anchor("HAP1 wildtype")
    assert anchor.expression_match_tier == 1
    (message,) = _stale_warnings(caught)
    assert "predates index stamping" in message
    assert "which hold everything it contained" in message
    assert "depmap" not in message.lower()
    assert "build_line_expression()" in message


def test_legacy_index_after_default_profiles_carries_its_downloads(isolated_index):
    """Every pre-#577 index is unstamped; a DepMap user must not lose HeLa or K562.

    A post-#357 index records DepMap's default profile on transcript rows, so
    its downloads meet the current builder's invariants and are carried —
    except rows the registry no longer lists (HAP1 under the gene matrix) and
    a transcript row with no profile.
    """
    _index(
        isolated_index,
        [
            ("HeLa", "DepMap_24Q4_gene"),
            ("K562", "DepMap_24Q4_transcript"),
            ("HAP1", "DepMap_24Q4_gene"),
            ("GM12878", "ENCODE_GM12878_polyA_rnaseq"),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hela = resolve_sample_expression_anchor("HeLa cells")
        k562 = load_line_expression(line_key="K562", source_id="DepMap_24Q4_transcript")
        hap1 = load_line_expression(line_key="HAP1")
        gm12878 = load_line_expression(line_key="GM12878")
    assert hela.expression_match_tier == 1
    assert hela.source_ids == ("DepMap_24Q4_gene",)
    assert k562.profile_id.tolist() == ["PR-1"]
    assert k562.backend.tolist() == ["depmap_rna"]  # re-enriched from sources.yaml
    assert set(hap1.source_id) == {"DepMap_24Q4_HAP1_gene"}
    assert len(gm12878) == _packaged_count("GM12878")  # packaged rows come from this release
    (message,) = _stale_warnings(caught)
    assert "plus its downloaded rows for HeLa, K562" in message
    assert "HAP1 (DepMap_24Q4_gene), which the registry no longer lists" in message
    assert "#357" not in message


def test_legacy_transcript_rows_without_a_profile_are_dropped(isolated_index):
    """A post-#357 builder always records the transcript profile it chose."""
    from hitlist.parquet_io import atomic_write_parquet

    atomic_write_parquet(
        pd.DataFrame(
            {
                "line_key": ["K562", "K562"],
                "source_id": ["DepMap_24Q4_transcript"] * 2,
                "granularity": ["transcript"] * 2,
                "transcript_id": ["ENST1", "ENST2"],
                "tpm": [1.0, 2.0],
                "profile_id": ["PR-1", ""],
            }
        ),
        isolated_index,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = load_line_expression(line_key="K562")
    assert rows.transcript_id.tolist() == ["ENST1"]


@pytest.mark.parametrize(
    ("missing", "hint"),
    [
        ([], "rebuilds it locally from the registered DepMap files, downloading nothing"),
        (
            ["OmicsProfiles.csv"],
            "would first download only the missing OmicsProfiles.csv",
        ),
    ],
)
def test_legacy_index_from_before_default_profiles_is_dropped(
    isolated_index, monkeypatch, missing, hint
):
    """A pre-#357 index has no profile provenance: its downloads may pool profiles."""
    from hitlist import downloads

    monkeypatch.setattr(downloads, "unregistered_depmap_files", lambda: missing)
    _index(
        isolated_index,
        [("HeLa", "DepMap_24Q4_gene"), ("K562", "DepMap_24Q4_transcript")],
        profiled=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_sample_expression_anchor("HeLa cells").expression_match_tier == 6
        assert load_line_expression(line_key="K562", source_id="DepMap_24Q4_transcript").empty
    (message,) = _stale_warnings(caught)
    assert "built before DepMap default-profile selection (#357)" in message
    assert hint in message


def test_changed_inputs_keep_registered_downloads_and_drop_the_rest(isolated_index):
    """Same build version, other packaged inputs: keep what the registry still lists."""
    from hitlist.line_expression import LINE_EXPRESSION_BUILD_VERSION

    _index(
        isolated_index,
        [
            ("HAP1", "DepMap_24Q4_gene"),
            ("HeLa", "DepMap_24Q4_gene"),
            ("K562", "DepMap_24Q4_transcript"),
            ("GM12878", "ENCODE_GM12878_polyA_rnaseq"),
        ],
        stamp={
            "packaged_inputs": "an-earlier-release",
            "build_version": LINE_EXPRESSION_BUILD_VERSION,
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", FutureWarning)  # the carry concat must be quiet
        hap1 = load_line_expression(line_key="HAP1")
        hela = resolve_sample_expression_anchor("HeLa cells")
        gm12878 = load_line_expression(line_key="GM12878")
        k562 = load_line_expression(line_key="K562", source_id="DepMap_24Q4_transcript")
    assert set(hap1.source_id) == {"DepMap_24Q4_HAP1_gene"}
    assert hela.expression_match_tier == 1
    assert len(k562) == 1 and k562.backend.iloc[0] == "depmap_rna"
    assert len(gm12878) == _packaged_count("GM12878")
    (message,) = _stale_warnings(caught)
    assert "was built from other packaged line-expression inputs" in message
    assert "plus its downloaded rows for HeLa, K562" in message


@pytest.mark.parametrize("state", ["current", "legacy", "inputs_changed"])
def test_projected_expression_reads_filter_at_the_index(isolated_index, monkeypatch, state):
    """A projected lookup must never materialize or cache a whole index (#1886)."""
    import json

    import pyarrow.parquet as pq

    from hitlist import line_expression as le
    from hitlist.parquet_io import atomic_write_parquet

    stamp = le.line_expression_index_stamp()
    if state == "inputs_changed":
        stamp["packaged_inputs"] = "stale"
    metadata = (
        None if state == "legacy" else {le.INDEX_STAMP_METADATA_KEY: json.dumps(stamp).encode()}
    )
    frame = pd.DataFrame(
        {
            "line_key": ["K562"] * 3 + ["HeLa"],
            "source_id": ["DepMap_24Q4_transcript"] * 4,
            "profile_id": ["PR-1"] * 4,
            "granularity": ["transcript"] * 4,
            "gene_id": ["ENSG1", "ENSG2", "ENSG1", "ENSG1"],
            "gene_name": ["TP53", "MYC", "TP53", "TP53"],
            "transcript_id": ["ENST1", "ENST2", "ENST3", "ENST1"],
            "tpm": [1.0, 2.0, 3.0, 4.0],
            "reference": ["irrelevant"] * 4,
        }
    )
    atomic_write_parquet(frame, isolated_index, metadata=metadata)
    read = pq.read_table
    scans = []

    def counting(path, **kwargs):
        result = read(path, **kwargs)
        if Path(path) == isolated_index:
            scans.append((kwargs["columns"], str(kwargs["filters"]), result.num_rows))
        return result

    monkeypatch.setattr(pq, "read_table", counting)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert ("K562", "DepMap_24Q4_transcript") in le._available_expression_sources()
        for _ in range(2):
            result = le.load_line_expression(
                line_key=iter(["K562"]),
                gene_id="ENSG1",
                gene_name=["TP53", "MYC"],
                source_id="DepMap_24Q4_transcript",
                granularity="transcript",
                transcript_id="ENST3",
                columns=["tpm", "missing"],
            )
            assert result.to_dict("list") == {"tpm": [3.0]}
    assert len(scans) == 2
    for names, predicate, n_rows in scans:
        assert n_rows == 1
        assert "reference" not in names
        assert "transcript_id" not in names
        for field in [
            "line_key",
            "gene_id",
            "gene_name",
            "source_id",
            "granularity",
            "transcript_id",
        ]:
            assert field in predicate
        if state == "current":
            assert names == ["tpm"]


def test_legacy_expression_filter_matches_enriched_names_and_exact_pairs(isolated_index):
    from hitlist.parquet_io import atomic_write_parquet

    atomic_write_parquet(
        pd.DataFrame(
            {
                "line_key": ["HeLa", "K562", "HAP1", "K562"],
                "source_id": ["DepMap_24Q4_gene"] * 4,
                "profile_id": [""] * 4,
                "granularity": ["gene"] * 4,
                "gene_id": ["ENSG00000006327"] * 3 + ["ENSG00000136997"],
                "gene_name": ["", "TNFRSF12A", "TNFRSF12A", "  "],
                "tpm": [1.0, 2.0, 3.0, 4.0],
            }
        ),
        isolated_index,
    )
    with pytest.warns(RuntimeWarning, match="predates index stamping"):
        rows = load_line_expression(
            line_key=["HeLa", "K562", "HAP1"],
            gene_name="TNFRSF12A",
            source_id="DepMap_24Q4_gene",
            columns=["tpm", "line_key"],
        )
    assert rows.to_dict("list") == {"tpm": [1.0, 2.0], "line_key": ["HeLa", "K562"]}
    projected = load_line_expression(line_key=["HeLa", "K562", "HAP1"], columns=["line_key", "tpm"])
    assert projected.columns.tolist() == ["line_key", "tpm"]
    assert len(projected) == _packaged_count("HAP1") + 3
    assert projected.tail(3).tpm.tolist() == [1.0, 2.0, 4.0]
    assert load_line_expression(line_key=[], columns=["tpm"]).empty


def test_current_index_empty_filter_and_unknown_projection(isolated_index):
    from hitlist.line_expression import line_expression_index_stamp

    _index(isolated_index, [("HeLa", "DepMap_24Q4_gene")], stamp=line_expression_index_stamp())
    assert load_line_expression(line_key=[], columns=["tpm"]).shape == (0, 1)
    assert load_line_expression(line_key="HeLa", columns=["unknown"]).shape == (1, 0)
    assert load_line_expression(line_key="HeLa", columns=[]).shape[1] > 0


def test_other_build_version_uses_packaged_rows_only(isolated_index):
    from hitlist.line_expression import (
        LINE_EXPRESSION_BUILD_VERSION,
        packaged_line_expression_fingerprint,
    )

    _index(
        isolated_index,
        [("HeLa", "DepMap_24Q4_gene")],
        stamp={
            "packaged_inputs": packaged_line_expression_fingerprint(),
            "build_version": LINE_EXPRESSION_BUILD_VERSION + 1,
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_sample_expression_anchor("HeLa cells").expression_match_tier == 6
    (message,) = _stale_warnings(caught)
    assert f"index format {LINE_EXPRESSION_BUILD_VERSION + 1}" in message


@pytest.mark.parametrize("stamp", [[1, 2], "a string", 7])
def test_a_stamp_that_is_not_an_object_reads_as_unreadable(isolated_index, stamp):
    _index(isolated_index, [("HeLa", "DepMap_24Q4_gene")], stamp=stamp)
    with pytest.warns(RuntimeWarning, match="not a JSON object"):
        assert resolve_sample_expression_anchor("HeLa cells").expression_match_tier == 6


def test_stale_index_warns_once_and_is_left_on_disk(isolated_index):
    """A read path warns, falls back, and writes nothing."""
    _index(isolated_index, [("HeLa", "DepMap_24Q4_gene")])
    before = isolated_index.read_bytes()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_line_expression(line_key="GM12878")
        resolve_sample_expression_anchor("HeLa cells")
        load_line_expression(line_key="HAP1")
    assert len(_stale_warnings(caught)) == 1
    assert isolated_index.read_bytes() == before


def test_currency_check_is_silent_and_leaves_the_warning_for_reads(isolated_index):
    from hitlist.line_expression import line_expression_index_is_current

    _index(isolated_index, [("HeLa", "DepMap_24Q4_gene")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not line_expression_index_is_current()
        assert not caught
        load_line_expression(line_key="HeLa")
    assert len(_stale_warnings(caught)) == 1


def test_stamped_index_is_trusted_without_warning(isolated_index):
    from hitlist import line_expression as le

    le.write_line_expression_index(
        pd.DataFrame({"line_key": ["HeLa"], "source_id": ["DepMap_24Q4_gene"]})
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert resolve_sample_expression_anchor("HeLa cells").expression_match_tier == 1
    assert le.line_expression_index_is_current()


def test_the_writer_only_stamps_real_index_rows(isolated_index):
    """Whatever carries this release's stamp is in the canonical row shape."""
    from hitlist.line_expression import LINE_EXPRESSION_COLUMNS, write_line_expression_index

    write_line_expression_index(
        pd.DataFrame({"line_key": ["HeLa"], "source_id": ["DepMap_24Q4_gene"], "stray": [1]})
    )
    written = pd.read_parquet(isolated_index)
    assert tuple(written.columns) == LINE_EXPRESSION_COLUMNS
    assert written.backend.tolist() == ["depmap_rna"]
    assert written.parent_line_key.tolist() == ["HeLa"]


def test_builder_stamps_the_index_it_writes(isolated_index):
    from hitlist import line_expression as le
    from hitlist.builder import build_line_expression

    build_line_expression()
    assert le.line_expression_index_is_current()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert resolve_sample_expression_anchor("HAP1 wildtype").expression_match_tier == 1


def test_fingerprint_covers_every_packaged_build_input(tmp_path):
    """Every packaged file whose bytes change a build moves the fingerprint (#582)."""
    import shutil

    from hitlist import line_expression as le

    paths = le._packaged_input_paths()
    assert {
        "line_expression_anchors.yaml",
        "sources.yaml",
        "ensembl_gene_id_symbol.csv",
    } | {
        str(source["file"])
        for source in load_line_expression_sources()
        if source.get("build_status") == "packaged"
    } <= set(paths)
    current = le.packaged_line_expression_fingerprint()
    assert le._fingerprint_of(paths) == current
    for name, path in sorted(paths.items()):
        edited = tmp_path / name
        shutil.copyfile(path, edited)
        with open(edited, "ab") as stream:
            stream.write(b"\n")
        assert le._fingerprint_of({**paths, name: edited}) != current, name


def test_fingerprint_follows_an_in_process_edit(tmp_path, monkeypatch):
    """Cached per file identity, not per process: an edit re-hashes (#577 review)."""
    import shutil

    from hitlist import line_expression as le

    copies = {}
    for name, path in le._packaged_input_paths().items():
        copies[name] = tmp_path / name
        shutil.copyfile(path, copies[name])
    monkeypatch.setattr(le, "_packaged_input_paths", lambda: dict(copies))
    before = le.packaged_line_expression_fingerprint()
    assert le.packaged_line_expression_fingerprint() == before
    with open(copies["line_expression_anchors.yaml"], "ab") as stream:
        stream.write(b"# edited in process\n")
    assert le.packaged_line_expression_fingerprint() != before


# ── Corpus DepMap 24Q4 expansion + GTEx v8 54-tissue median TPM (#56) ────────


def test_gtex_v8_tissue_key_resolution_and_gct_parser(tmp_path):
    import gzip

    from hitlist.builder import _read_gtex_median_tpm_gct
    from hitlist.line_expression import resolve_gtex_tissue_key

    assert resolve_gtex_tissue_key("blood") == "GTEx:Whole Blood"
    assert resolve_gtex_tissue_key("central nervous system (CNS)") == "GTEx:Brain - Cortex"
    assert resolve_gtex_tissue_key("Liver") == "GTEx:Liver"
    assert resolve_gtex_tissue_key("GTEx:Spleen") == "GTEx:Spleen"
    assert resolve_gtex_tissue_key("nonexistent organ xyz") is None

    gct_gz = tmp_path / "gtex_v8.gct.gz"
    with gzip.open(gct_gz, "wt", encoding="utf-8") as fh:
        fh.write("#1.2\n2\t2\n")
        fh.write("Name\tDescription\tLiver\tWhole Blood\n")
        fh.write("ENSG00000141510.16\tTP53\t15.0\t31.0\n")
        fh.write("ENSG00000136997.14\tMYC\t3.0\t7.0\n")

    parsed = _read_gtex_median_tpm_gct(gct_gz)
    assert len(parsed) == 4
    assert set(parsed["line_key"]) == {"GTEx:Liver", "GTEx:Whole Blood"}
    assert set(parsed["gene_id"]) == {"ENSG00000141510", "ENSG00000136997"}
    tp53_liver = parsed[(parsed["gene_name"] == "TP53") & (parsed["line_key"] == "GTEx:Liver")]
    assert tp53_liver["tpm"].iloc[0] == pytest.approx(15.0)
    assert tp53_liver["log2_tpm"].iloc[0] == pytest.approx(4.0)


def test_build_line_expression_with_gtex_v8_and_include_all_depmap_lines(tmp_path, monkeypatch):
    import gzip

    from hitlist import downloads
    from hitlist.builder import build_line_expression
    from hitlist.line_expression import GTEX_V8_SOURCE_ID, resolve_line_key

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)

    # Corpus-expanded DepMap anchors resolve cleanly via resolve_line_key.
    for label, expected in (
        ("MDA-MB-231", "MDAMB231"),
        ("HCT 116", "HCT116"),
        ("A549", "A549"),
        ("Raji", "RAJI"),
        ("Jurkat", "JURKAT"),
        ("MCF-7", "MCF7"),
    ):
        assert resolve_line_key(label) == expected

    # Synthetic DepMap + GTEx v8 files.
    gene_csv = tmp_path / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002", "ACH-099"],
            "TP53 (7157)": [6.0, 5.0, 2.0],
        }
    ).to_csv(gene_csv, index=False)

    model_csv = tmp_path / "Model.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-001", "ACH-002", "ACH-099"],
            "StrippedCellLineName": ["MDAMB231", "RAJI", "UNRELATED_EXTRA"],
            "CellLineName": ["MDA-MB-231", "Raji", "UnrelatedExtra"],
        }
    ).to_csv(model_csv, index=False)

    gct_gz = tmp_path / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
    with gzip.open(gct_gz, "wt", encoding="utf-8") as fh:
        fh.write("#1.2\n1\t2\n")
        fh.write("Name\tDescription\tLiver\tWhole Blood\n")
        fh.write("ENSG00000141510.16\tTP53\t15.0\t31.0\n")

    downloads.register("depmap_rna", gene_csv)
    downloads.register("depmap_models", model_csv)
    downloads.register("gtex_v8_tissue_median_tpm", gct_gz)

    # Default build keeps registered DepMap lines + GTEx v8 tissues.
    df = build_line_expression(verbose=False)
    assert set(df[df["source_id"] == "DepMap_24Q4_gene"]["line_key"]) == {"MDAMB231", "RAJI"}
    gtex_rows = df[df["source_id"] == GTEX_V8_SOURCE_ID]
    assert set(gtex_rows["line_key"]) == {"GTEx:Liver", "GTEx:Whole Blood"}
    assert set(gtex_rows["backend"]) == {"gtex_rnaseq"}

    # Tier-5 tissue resolution automatically prefers indexed GTEx v8 over HPA fallback.
    anchor = resolve_sample_expression_anchor("Primary human biopsy", lineage_tissue="liver")
    assert anchor.expression_match_tier == 5
    assert anchor.expression_backend == "gtex_rnaseq"
    assert anchor.expression_key == "GTEx:Liver"
    assert anchor.source_ids == (GTEX_V8_SOURCE_ID,)

    # Corpus cell lines resolve at Tier 1 against indexed DepMap 24Q4.
    mda = resolve_sample_expression_anchor("MDA-MB-231 cells")
    assert mda.expression_match_tier == 1
    assert mda.expression_backend == "depmap_rna"
    assert mda.expression_key == "MDAMB231"

    # Opt-in include_all_depmap_lines=True retains every DepMap model.
    df_all = build_line_expression(verbose=False, include_all_depmap_lines=True)
    assert "UNRELATED_EXTRA" in set(df_all[df_all["source_id"] == "DepMap_24Q4_gene"]["line_key"])


def test_hpa_v24_tissue_packaged_hek293_and_anchors(tmp_path, monkeypatch):
    import zipfile

    from hitlist import downloads
    from hitlist.builder import _read_hpa_tissue_tpm_zip, build_line_expression
    from hitlist.line_expression import (
        HPA_V24_TISSUE_SOURCE_ID,
        resolve_gtex_tissue_key,
        resolve_hpa_tissue_key,
    )

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)

    # New GTEx v8 aliases + HPA tissue key resolution
    assert resolve_gtex_tissue_key("spinal cord") == "GTEx:Brain - Spinal cord (cervical c-1)"
    assert resolve_gtex_tissue_key("Peripheral Nervous System") == "GTEx:Nerve - Tibial"
    assert resolve_gtex_tissue_key("umbilical cord blood") == "GTEx:Whole Blood"
    assert resolve_hpa_tissue_key("lymph node") == "HPA:lymph node"
    assert resolve_hpa_tissue_key("lymphoid") == "HPA:lymph node"
    assert resolve_hpa_tissue_key("thymus") == "HPA:thymus"
    assert resolve_hpa_tissue_key("bone marrow") == "HPA:bone marrow"
    assert resolve_hpa_tissue_key("nonexistent organ xyz") is None

    # Packaged HEK293 -> Tier 1; Expi293F -> Tier 2 via HEK293; CM467/PD42 -> Tier 3 GM12878
    hek = resolve_sample_expression_anchor("HEK293 MAPP")
    assert hek.expression_match_tier == 1
    assert hek.expression_backend == "packaged_rnaseq"
    assert hek.expression_key == "HEK293"
    assert hek.source_ids == ("HPA_v24_HEK293_gene",)

    expi = resolve_sample_expression_anchor("Expi293F HLA-DRB1*11:01")
    assert expi.expression_match_tier == 2
    assert expi.expression_backend == "packaged_rnaseq"
    assert expi.expression_key == "HEK293"
    assert expi.expression_parent_key == "HEK293"

    for lcl in ("CM467", "CM647", "PD42"):
        a = resolve_sample_expression_anchor(lcl)
        assert a.expression_match_tier == 3
        assert a.expression_key == "GM12878"

    # Build HPA v24 tissue RNA-seq zip into line_expression.parquet
    hpa_zip = tmp_path / "rna_tissue_hpa.tsv.zip"
    tsv_body = (
        "Gene\tGene name\tTissue\tTPM\tpTPM\tnTPM\n"
        "ENSG00000141510\tTP53\tlymph node\t24.5\t26.0\t22.1\n"
        "ENSG00000141510\tTP53\tthymus\t41.0\t43.0\t39.2\n"
        "ENSG00000141510\tTP53\tbone marrow\t18.2\t19.0\t17.5\n"
    )
    with zipfile.ZipFile(hpa_zip, "w") as zf:
        zf.writestr("rna_tissue_hpa.tsv", tsv_body)

    parsed = _read_hpa_tissue_tpm_zip(hpa_zip)
    assert set(parsed["line_key"]) == {"HPA:lymph node", "HPA:thymus", "HPA:bone marrow"}
    downloads.register("hpa_v24_tissue_rna", hpa_zip)

    df = build_line_expression(verbose=False)
    hpa_rows = df[df["source_id"] == HPA_V24_TISSUE_SOURCE_ID]
    assert set(hpa_rows["line_key"]) == {"HPA:lymph node", "HPA:thymus", "HPA:bone marrow"}
    assert set(hpa_rows["backend"]) == {"hpa_tissue"}
    assert "HEK293" in set(df[df["source_id"] == "HPA_v24_HEK293_gene"]["line_key"])

    # Tier-5 resolution hits indexed HPA v24 for GTEx-absent lymphoid/thymus/bone marrow tissues
    ln = resolve_sample_expression_anchor("Primary biopsy", lineage_tissue="lymph node")
    assert ln.expression_match_tier == 5
    assert ln.expression_backend == "hpa_tissue"
    assert ln.expression_key == "HPA:lymph node"
    assert ln.source_ids == (HPA_V24_TISSUE_SOURCE_ID,)

    lym = resolve_sample_expression_anchor("Primary biopsy", lineage_tissue="lymphoid")
    assert lym.expression_key == "HPA:lymph node"
    assert lym.source_ids == (HPA_V24_TISSUE_SOURCE_ID,)


def test_query_sample_gene_tpm_accepts_one_shot_iterables_on_links_and_samples_fallback(tmp_path):
    """#1758: one-shot iterables for sample_ids/gene_ids/gene_names must match list outputs."""
    from hitlist.line_expression import SAMPLE_GENE_TPM_COLUMNS, query_sample_gene_tpm

    expr_df = pd.DataFrame(
        {
            "line_key": ["L1", "L1", "L2"],
            "backend": ["X", "X", "Y"],
            "granularity": ["gene", "gene", "gene"],
            "gene_id": ["ENSG000001.1", "ENSG000002.2", "ENSG000001.1"],
            "gene_name": ["TP53", "MYC", "TP53"],
            "tpm": [5.0, 12.0, 8.0],
            "log2_tpm": [2.58, 3.70, 3.17],
            "source_id": ["src_a", "src_a", "src_b"],
        }
    )
    links_df = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "line_key": ["L1", "L2", "L1"],
            "expression_backend": ["X", "Y", "X"],
            "expression_match_tier": [1, 2, 1],
        }
    )

    links_dir = tmp_path / "with_links"
    links_dir.mkdir()
    links_df.to_parquet(links_dir / "sample_expression_links.parquet", index=False)
    expr_df.to_parquet(links_dir / "line_expression.parquet", index=False)

    samples_dir = tmp_path / "samples_fallback"
    samples_dir.mkdir()
    links_df.to_parquet(samples_dir / "samples.parquet", index=False)
    expr_df.to_parquet(samples_dir / "line_expression.parquet", index=False)

    for root in (links_dir, samples_dir):
        expected_two = query_sample_gene_tpm(root, sample_ids=["s1", "s2"])
        assert len(expected_two) == 3
        for candidate in (
            ("s1", "s2"),
            iter(["s1", "s2"]),
            (sid for sid in ["s1", "s2"]),
        ):
            actual = query_sample_gene_tpm(root, sample_ids=candidate)
            pd.testing.assert_frame_equal(actual, expected_two)

        expected_one = query_sample_gene_tpm(root, sample_ids="s1")
        assert len(expected_one) == 2
        for candidate in (["s1"], iter(["s1"]), (sid for sid in ["s1"])):
            actual = query_sample_gene_tpm(root, sample_ids=candidate)
            pd.testing.assert_frame_equal(actual, expected_one)

        # One-shot iterables on gene_ids and gene_names also match lists.
        expected_gene = query_sample_gene_tpm(
            root, sample_ids=["s1", "s2"], gene_ids=["ENSG000001"], gene_names=["TP53"]
        )
        actual_gene = query_sample_gene_tpm(
            root,
            sample_ids=(s for s in ["s1", "s2"]),
            gene_ids=(g for g in ["ENSG000001"]),
            gene_names=(n for n in ["TP53"]),
        )
        pd.testing.assert_frame_equal(actual_gene, expected_gene)
        assert len(actual_gene) == 2

        # Empty iterators and blank string return schema-preserving empty frames.
        for empty_ids in ([], iter(()), (x for x in ()), "", "   "):
            empty_out = query_sample_gene_tpm(root, sample_ids=empty_ids)
            assert empty_out.empty
            assert list(empty_out.columns) == list(SAMPLE_GENE_TPM_COLUMNS)


# ── #1778 Phase 2: Mouse RNA-seq, Tier-0 GEO RNA-seq & Fast DepMap Parser ────


def test_mouse_tissue_resolution_and_cross_species_isolation():
    from hitlist.curation import normalize_species
    from hitlist.line_expression import (
        load_expression_source_metadata,
        resolve_mouse_tissue_key,
        resolve_sample_expression_anchor,
        resolve_species_tissue_key,
    )

    assert normalize_species("B6.ERAAP null") == "Mus musculus"
    assert resolve_mouse_tissue_key("blood_immune") == "Mus musculus:spleen"
    assert resolve_mouse_tissue_key("Mesenteric lymph node") == "Mus musculus:lymph_node"
    assert resolve_mouse_tissue_key("Melanoma") == "Mus musculus:skin"
    assert resolve_mouse_tissue_key("Colon") == "Mus musculus:colon"
    assert resolve_mouse_tissue_key("Mouse:thymus") == "Mus musculus:thymus"
    assert resolve_mouse_tissue_key("nonexistent organ xyz") is None

    # Generalized multi-species vertebrate tissue keys
    assert resolve_species_tissue_key("Bos taurus", "Lymph node") == "Bos taurus:lymph_node"
    assert resolve_species_tissue_key("Gallus gallus", "Bursa of Fabricius") == (
        "Gallus gallus:spleen"
    )
    assert resolve_species_tissue_key("Sus scrofa", "PBMC") == "Sus scrofa:spleen"
    assert resolve_species_tissue_key("Rattus norvegicus", "Liver") == "Rattus norvegicus:liver"

    avail = {
        ("K562", "depmap_rna"),
        ("GTEx:Whole Blood", "gtex_rnaseq"),
        ("Mouse:spleen", "mouse_rnaseq"),
        ("Mouse:colon", "mouse_rnaseq"),
        ("Bos taurus:spleen", "reference_rnaseq"),
    }
    # Legacy Mouse:* / mouse_rnaseq profiles stay backward-compatible when canonical keys absent.
    m_hit = resolve_sample_expression_anchor(
        "K562-like mouse splenocyte",
        lineage_tissue="blood_immune",
        species="Mus musculus",
        available_profiles=avail,
    )
    assert m_hit.expression_backend == "mouse_rnaseq"
    assert m_hit.expression_key == "Mouse:spleen"
    assert m_hit.expression_match_tier == 5

    # Mouse tumor line with tissue falls back to mouse organ, never human cell line.
    mc38 = resolve_sample_expression_anchor(
        "MC38",
        cell_name="MC38",
        lineage_tissue="Colon",
        species="Mus musculus",
        available_profiles=avail,
    )
    assert mc38.expression_backend == "mouse_rnaseq"
    assert mc38.expression_key == "Mouse:colon"

    # Cattle resolves cleanly to reference_rnaseq when Bos taurus:* is present, and never leaks human.
    cow = resolve_sample_expression_anchor(
        "BoLA PBMC",
        lineage_tissue="blood",
        species="Bos taurus",
        available_profiles=avail,
    )
    assert cow.expression_backend == "reference_rnaseq"
    assert cow.expression_key == "Bos taurus:spleen"
    assert cow.expression_match_tier == 5

    # Unsupported species with no reference_rnaseq profile returns Tier-6 none.
    horse = resolve_sample_expression_anchor(
        "ELA PBMC",
        lineage_tissue="blood",
        species="Equus caballus",
        available_profiles=avail,
    )
    assert horse.expression_backend == "none"
    assert horse.expression_key == ""
    assert horse.expression_match_tier == 6

    # Expression source metadata dictionary covers all registered human & non-human atlases.
    meta = load_expression_source_metadata()
    assert meta["DepMap_24Q4_gene"]["quantity_type"] == "tpm"
    assert meta["DepMap_24Q4_gene"]["denominator_scope"] == "protein_coding_subset_of_full_tpm"
    assert meta["DepMap_24Q4_gene"]["reference_annotation"] == "GENCODE_v29"
    assert meta["DepMap_24Q4_transcript"]["quantity_type"] == "tpm"
    assert meta["EBI_Cattle_EMTAB2798_gene"]["species"] == "Bos taurus"
    assert meta["EBI_Pig_EMTAB5895_gene"]["species"] == "Sus scrofa"


def test_study_rnaseq_yaml_matching_and_parsers(tmp_path):
    import gzip
    import io
    import tarfile

    from hitlist.builder import (
        _read_depmap_csv,
        _read_ebi_atlas_gene_tpm,
        _read_ebi_atlas_transcript_tpm,
        _read_study_rnaseq_entry,
    )
    from hitlist.line_expression import (
        load_study_rnaseq_studies,
        resolve_study_rnaseq_anchor,
    )

    studies = {s["source_id"]: s for s in load_study_rnaseq_studies()}
    assert {
        "GEO_GSE144373_Stopfer2020_gene",
        "GEO_GSE131267_Sarkizova2020_gene",
        "GEO_GSE93315_Abelin2017_gene",
    } <= set(studies)

    avail = {
        ("study:32488085:SKMEL5_DMSO", "study_rnaseq"),
        ("study:32488085:SKMEL5_Palbociclib_100nM", "study_rnaseq"),
        ("study:31844290:721_221_C0401", "study_rnaseq"),
        ("study:31844290:721_221", "study_rnaseq"),
        ("study:28228285:721_221_A2902", "study_rnaseq"),
    }

    # Stopfer 2020 SK-MEL-5 DMSO (Tier 0), 100 nM Palbociclib (Tier 0), 10 uM Palbociclib
    # (Tier 2 same-drug different dose), and IFNg (excluded from palbo/DMSO).
    dmso = resolve_study_rnaseq_anchor(
        pmid=32488085,
        species="Homo sapiens",
        cell_line_name="SK-MEL-5",
        perturbation="DMSO",
        available_profiles=avail,
    )
    assert dmso is not None
    assert dmso.expression_key == "study:32488085:SKMEL5_DMSO"
    assert dmso.expression_match_tier == 0

    palbo_exact = resolve_study_rnaseq_anchor(
        pmid=32488085,
        species="Homo sapiens",
        cell_line_name="SK-MEL-5",
        perturbation="palbociclib 100 nM, 72 h",
        available_profiles=avail,
    )
    assert palbo_exact is not None
    assert palbo_exact.expression_key == "study:32488085:SKMEL5_Palbociclib_100nM"
    assert palbo_exact.expression_match_tier == 0

    palbo_10um = resolve_study_rnaseq_anchor(
        pmid=32488085,
        species="Homo sapiens",
        cell_line_name="SK-MEL-5",
        perturbation="palbociclib (CDK4/6i), 10 uM, 72 h",
        available_profiles=avail,
    )
    assert palbo_10um is not None
    assert palbo_10um.expression_key == "study:32488085:SKMEL5_Palbociclib_100nM"
    assert palbo_10um.expression_match_tier == 2

    ifng = resolve_study_rnaseq_anchor(
        pmid=32488085,
        species="Homo sapiens",
        cell_line_name="SK-MEL-5",
        perturbation="ifn_gamma",
        cytokines="IFNG",
        available_profiles=avail,
    )
    assert ifng is None

    # Sarkizova 2020 exact C*04:01 (Tier 0) vs sibling 721.221 allele (Tier 2) vs non-721.221 tissue
    s_c04 = resolve_study_rnaseq_anchor(
        pmid=31844290,
        species="Homo sapiens",
        cell_line_name="721.221",
        mhc_alleles=["HLA-C*04:01"],
        available_profiles=avail,
    )
    assert s_c04 is not None
    assert (s_c04.expression_key, s_c04.expression_match_tier) == (
        "study:31844290:721_221_C0401",
        0,
    )
    s_sib = resolve_study_rnaseq_anchor(
        pmid=31844290,
        species="Homo sapiens",
        cell_line_name="B cell",
        mhc_alleles=["HLA-A*02:01"],
        available_profiles=avail,
    )
    assert s_sib is not None
    assert (s_sib.expression_key, s_sib.expression_match_tier) == ("study:31844290:721_221", 2)
    assert (
        resolve_study_rnaseq_anchor(
            pmid=31844290,
            species="Homo sapiens",
            cell_line_name="glial cell",
            mhc_alleles=["HLA-C*04:01"],
            available_profiles=avail,
        )
        is None
    )

    # Abelin 2017 (ribo-depleted total RNA): exact A*29:02 -> Tier 0; unsequenced sibling
    # returns None so it stays on clean polyA 721.221-Cas9-sgNT.
    assert studies["GEO_GSE93315_Abelin2017_gene"]["library_prep"] == "ribo_depleted_total_rna"
    ab_exact = resolve_study_rnaseq_anchor(
        pmid=28228285,
        species="Homo sapiens",
        cell_line_name="B cell",
        mhc_alleles=["HLA-A*29:02"],
        available_profiles=avail,
    )
    assert ab_exact is not None
    assert (ab_exact.expression_key, ab_exact.expression_match_tier) == (
        "study:28228285:721_221_A2902",
        0,
    )
    assert (
        resolve_study_rnaseq_anchor(
            pmid=28228285,
            species="Homo sapiens",
            cell_line_name="B cell",
            mhc_alleles=["HLA-A*02:01"],
            available_profiles=avail,
        )
        is None
    )

    # Test EBI multi-column gene (averaging duplicate line_keys in linear TPM) & transcript parsers
    ebi_gene = tmp_path / "E-GEOD-74747-tpms.tsv"
    ebi_gene.write_text(
        "GeneID\tGene Name\tg7\tg8\tg9\n"
        "ENSMUSG00000000001\tGnai3\t10,20,30,40,50\t20,40,50,60,80\t5,5,5,5,5\n",
        encoding="utf-8",
    )
    mg = _read_ebi_atlas_gene_tpm(
        ebi_gene,
        {
            "g7": "Mus musculus:spleen",
            "g8": "Mus musculus:spleen",
            "g9": "Mus musculus:thymus",
        },
    )
    assert set(mg["line_key"]) == {"Mus musculus:spleen", "Mus musculus:thymus"}
    # Linear mean of medians (30.0 and 50.0) = 40.0
    assert mg.loc[mg["line_key"] == "Mus musculus:spleen", "tpm"].iloc[0] == pytest.approx(40.0)

    ebi_tx = tmp_path / "E-GEOD-74747-transcripts-tpms.tsv"
    ebi_tx.write_text(
        "Gene ID\tGene Name\tGeneID\tSRR2927741\n"
        "ENSMUSG00000000001\tGnai3\tENSMUST00000000001\t15.0\n",
        encoding="utf-8",
    )
    mt = _read_ebi_atlas_transcript_tpm(ebi_tx, {"SRR2927741": "Mouse:spleen"})
    assert mt["transcript_id"].tolist() == ["ENSMUST00000000001"]
    assert mt["tpm"].iloc[0] == pytest.approx(15.0)
    assert mt["granularity"].tolist() == ["transcript"]

    # Test GSE144373 log2(TPM+1) parser
    gse144 = tmp_path / "GSE144373_lstopfer_l2tpm.txt.gz"
    with gzip.open(gse144, "wt", encoding="utf-8") as fh:
        fh.write("gene_id\td1.d6951\td2.d6952\td3.d6953\tP1.d6960\tP2.d6961\tP3.d6962\n")
        # log2(7+1)=3.0, log2(15+1)=4.0
        fh.write("ENSG00000141510\t3.0\t3.0\t3.0\t4.0\t4.0\t4.0\n")
    df144 = _read_study_rnaseq_entry(studies["GEO_GSE144373_Stopfer2020_gene"], gse144)
    assert df144.loc[df144["line_key"] == "study:32488085:SKMEL5_DMSO", "tpm"].iloc[0] == (
        pytest.approx(7.0)
    )
    assert df144.loc[df144["line_key"] == "study:32488085:SKMEL5_Palbociclib_100nM", "tpm"].iloc[
        0
    ] == pytest.approx(15.0)

    # Test GSE131267 UCSC kgXrefOld6 RSEM tar parser
    xref = tmp_path / "kgXrefOld6.txt.gz"
    with gzip.open(xref, "wt", encoding="utf-8") as fh:
        fh.write("uc001aaa.3\tNM_1\t\t\tTP53\t\t\t\n")
        fh.write("uc001bbb.1\tNM_2\t\t\tTP53\t\t\t\n")
    tar_path = tmp_path / "GSE131267_RAW.tar"
    with tarfile.open(tar_path, "w") as tf:
        payload = gzip.compress(
            b"transcript_id\tgene_id\tlength\teffective_length\texpected_count\tTPM\tFPKM\tIsoPct\n"
            b"uc001aaa.3\t1\t1000\t900\t50\t12.5\t10\t50\n"
            b"uc001bbb.2\t1\t1000\t900\t50\t7.5\t6\t50\n"
        )
        ti = tarfile.TarInfo("GSM3768244_C0401_A01.isoforms.results.txt.gz")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    df131 = _read_study_rnaseq_entry(
        studies["GEO_GSE131267_Sarkizova2020_gene"], tar_path, xref_path=xref
    )
    # Isoforms summed per symbol (12.5 + 7.5 = 20.0) across both exact and base uc fallback.
    c04_row = df131[df131["line_key"] == "study:31844290:721_221_C0401"]
    assert c04_row["gene_name"].tolist() == ["TP53"]
    assert c04_row["tpm"].iloc[0] == pytest.approx(20.0)

    # Fast header-once DepMap transcript parser check
    dm_tx = tmp_path / "depmap_tx.csv"
    dm_tx.write_text(
        ",TP53 (ENST00000269305.9),MYC (ENST00000377970)\nPR-1,3.0,4.0\n",
        encoding="utf-8",
    )
    tx_df = _read_depmap_csv(
        dm_tx,
        granularity="transcript",
        line_keys={"ACH-1": "HeLa"},
        profiles={"PR-1": "ACH-1"},
    )
    assert set(tx_df["transcript_id"]) == {"ENST00000269305", "ENST00000377970"}
    assert tx_df.loc[tx_df["transcript_id"] == "ENST00000269305", "tpm"].iloc[0] == pytest.approx(
        7.0
    )


def test_gtex_par_y_ncbi_aliases_dedup_and_no_cage_in_bulk_sources_1778(tmp_path) -> None:
    """Regression tests for GTEx _PAR_Y dedup, NCBI aliases, CAGE removal & mouse lymph node fallback."""
    import gzip

    import pandas as pd
    import pytest

    from hitlist.builder import (
        _deduplicate_line_expression_rows,
        _fill_gene_ids_via_ensembl,
        _read_gtex_median_tpm_gct,
    )
    from hitlist.line_expression import (
        load_line_expression_sources,
        resolve_sample_expression_anchor,
    )

    # 1. FANTOM5 CAGE E-MTAB-3579 must never appear in bulk RNA-seq sources; E-MTAB-6798 replaces ovary.
    source_ids = {s["source_id"] for s in load_line_expression_sources()}
    assert "EBI_Mouse_EMTAB3579_gene" not in source_ids
    assert "EBI_Mouse_EMTAB6798_gene" in source_ids

    # 2. Mouse lymph node falls back cleanly to Mouse:spleen when Mouse:lymph node is absent.
    ln = resolve_sample_expression_anchor(
        "lymph node sample",
        lineage_tissue="Mesenteric lymph node",
        species="Mus musculus",
        available_profiles={("Mouse:spleen", "mouse_rnaseq")},
    )
    assert (ln.expression_key, ln.expression_match_tier, ln.expression_backend) == (
        "Mouse:spleen",
        5,
        "mouse_rnaseq",
    )

    # 3. GTEx _PAR_Y zero-masked chrY rows are dropped before stripping version suffixes.
    gct = tmp_path / "gtex_par_y.gct"
    gct.write_text(
        "#1.2\n2\t1\n"
        "Name\tDescription\tWhole Blood\n"
        "ENSG00000002586.17\tCD99\t65.8\n"
        "ENSG00000002586.17_PAR_Y\tCD99\t0.0\n",
        encoding="utf-8",
    )
    gtex_df = _read_gtex_median_tpm_gct(gct)
    assert len(gtex_df) == 1
    assert gtex_df["gene_id"].tolist() == ["ENSG00000002586"]
    assert gtex_df["tpm"].iloc[0] == pytest.approx(65.8)

    # 4. NCBI gene_info retired HGNC synonyms + MT aliases backfill ENSG, and dedup sums TPMs.
    gi_path = tmp_path / "Homo_sapiens.gene_info.gz"
    with gzip.open(gi_path, "wt", encoding="utf-8") as fh:
        fh.write("#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms\tdbXrefs\n")
        fh.write("9606\t5315\tPKM\t-\tPKM2|OIP3\tHGNC:9021|Ensembl:ENSG00000067225\n")
        fh.write("9606\t4519\tMT-CYB\t-\tCYTB\tHGNC:7427|Ensembl:ENSG00000198727\n")
    raw_df = pd.DataFrame(
        [
            {
                "line_key": "study:31844290:721_221",
                "source_id": "GEO_GSE131267_Sarkizova2020_gene",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "PKM",
                "transcript_id": "",
                "species": "Homo sapiens",
                "tpm": 100.0,
                "log2_tpm": 6.658,
            },
            {
                "line_key": "study:31844290:721_221",
                "source_id": "GEO_GSE131267_Sarkizova2020_gene",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "PKM2",
                "transcript_id": "",
                "species": "Homo sapiens",
                "tpm": 50.0,
                "log2_tpm": 5.672,
            },
            {
                "line_key": "study:31844290:721_221",
                "source_id": "GEO_GSE131267_Sarkizova2020_gene",
                "granularity": "gene",
                "gene_id": "",
                "gene_name": "cytochrome b",
                "transcript_id": "",
                "species": "Homo sapiens",
                "tpm": 8000.0,
                "log2_tpm": 12.966,
            },
        ]
    )
    filled = _fill_gene_ids_via_ensembl(raw_df, releases=(), gene_info_path=gi_path)
    assert filled["gene_id"].tolist() == [
        "ENSG00000067225",
        "ENSG00000067225",
        "ENSG00000198727",
    ]
    deduped = _deduplicate_line_expression_rows(filled)
    assert len(deduped) == 2
    pkm_row = deduped[deduped["gene_id"] == "ENSG00000067225"]
    assert pkm_row["tpm"].iloc[0] == pytest.approx(150.0)
    assert pkm_row["log2_tpm"].iloc[0] == pytest.approx(float(__import__("math").log2(151.0)))


def test_ms_only_bundle_omits_line_expression_and_upgrades_via_streaming_1805(
    tmp_path, monkeypatch
):
    """#1805: --no-line-expression / include_line_expression=False publishes a complete,
    hash-verifiable MS-only bundle without materializing line_expression, and streaming
    build_line_expression() cleanly upgrades it without rescanning IEDB."""
    import json

    from hitlist import builder, downloads, line_expression, supplement
    from hitlist.dataset import latest_bundle
    from hitlist.observations import observations_cache_is_current
    from tests.test_build_smoke import _write_synthetic_iedb

    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    monkeypatch.setenv("HITLIST_PARALLEL_AUX_BUILDS", "0")
    monkeypatch.setattr(supplement, "scan_supplementary", lambda **kw: pd.DataFrame())

    iedb_csv = tmp_path / "iedb_mini.csv"
    _write_synthetic_iedb(iedb_csv)
    downloads.register("iedb", iedb_csv)

    # Guard: an MS-only build must NEVER invoke _build_line_expression_streaming or DepMap I/O.
    def _forbid_stream(*_a, **_kw):
        raise AssertionError("MS-only build must not run line-expression builder")

    orig_stream = builder._build_line_expression_streaming
    monkeypatch.setattr(builder, "_build_line_expression_streaming", _forbid_stream)

    # Stub bulk_proteomics cleanly so the test stays fast and hermetic.
    def _empty_bulk(verbose=False):
        df = pd.DataFrame(
            columns=["granularity", "line_key", "cell_line", "gene_name", "protein_accession"]
        )
        builder._bulk_proteomics_path().parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(builder._bulk_proteomics_path(), index=False)
        return df

    monkeypatch.setattr(builder, "build_bulk_proteomics", _empty_bulk)

    ms_path = builder.build_observations(
        with_flanking=False,
        build_mappings=False,
        include_line_expression=False,
    )
    assert ms_path.is_file()
    bundle_dir = latest_bundle(root=tmp_path, verify=True)
    assert bundle_dir == ms_path.parent

    # Omitted line_expression.parquet is 0-row schema-valid and explicitly stamped omitted.
    le_path = bundle_dir / "line_expression.parquet"
    assert le_path.is_file()
    n_rows, n_lines, summary_df = line_expression.summarize_line_expression_index(le_path)
    assert (n_rows, n_lines, len(summary_df)) == (0, 0, 0)
    assert line_expression.line_expression_index_is_current(le_path) is False
    meta = json.loads((bundle_dir / "observations_meta.json").read_text())
    assert meta["include_line_expression"] is False
    assert "line_expression_index" not in meta["sources"]

    # MS-only cache checks pass cleanly, while require_line_expression=True reports False.
    assert observations_cache_is_current() is True
    assert observations_cache_is_current(require_line_expression=True) is False

    # Reading line_expression from an omitted bundle warns once and falls back to packaged rows.
    with pytest.warns(RuntimeWarning, match="--no-line-expression"):
        fallback = line_expression.load_line_expression(line_key="HAP1")
    assert not fallback.empty

    # Upgrading via streaming build_line_expression() publishes a new verified generation
    # without rescanning IEDB, and now require_line_expression=True is True!
    monkeypatch.setattr(builder, "_build_line_expression_streaming", orig_stream)
    monkeypatch.setattr(
        line_expression,
        "_load_packaged_union",
        lambda: pd.DataFrame(
            [
                {
                    "line_key": "K562",
                    "source_id": "DepMap_24Q4_gene",
                    "granularity": "gene",
                    "gene_id": "ENSG00000141510",
                    "gene_name": "TP53",
                    "transcript_id": "",
                    "profile_id": "",
                    "tpm": 15.0,
                    "log2_tpm": 4.0,
                }
            ]
        ),
    )
    out_path, n_rows2, n_lines2, summary2 = builder._build_line_expression_streaming(verbose=False)
    assert (n_rows2, n_lines2) == (1, 1)
    assert summary2.to_dict(orient="records") == [{"line_key": "K562", "backend": "depmap_rna"}]
    upgraded_bundle = latest_bundle(root=tmp_path, verify=True)
    assert upgraded_bundle != bundle_dir
    assert out_path == upgraded_bundle / "line_expression.parquet"
    assert line_expression.line_expression_index_is_current(out_path) is True
    assert observations_cache_is_current(require_line_expression=True) is True


def test_iter_depmap_csv_batches_streams_cleanly_1805(tmp_path):
    """#1805: _iter_depmap_csv_batches yields bounded cell-line batches matching _read_depmap_csv."""
    from hitlist.builder import _iter_depmap_csv_batches, _read_depmap_csv

    csv_p = tmp_path / "depmap_tx.csv"
    csv_p.write_text(
        ",TP53 (ENST00000269305.9),B2M (ENST00000558401.6)\n"
        "ACH-1,3.0,5.0\n"
        "ACH-2,1.0,4.0\n"
        "ACH-3,2.0,6.0\n",
        encoding="utf-8",
    )
    lkeys = {"ACH-1": "HELA", "ACH-2": "K562", "ACH-3": "JURKAT"}
    batches = list(_iter_depmap_csv_batches(csv_p, "transcript", line_keys=lkeys, batch_lines=2))
    assert len(batches) == 2
    assert set(batches[0]["line_key"]) == {"HELA", "K562"}
    assert set(batches[1]["line_key"]) == {"JURKAT"}
    full = _read_depmap_csv(csv_p, "transcript", line_keys=lkeys)
    combined = pd.concat(batches, ignore_index=True)
    pd.testing.assert_frame_equal(combined, full)
