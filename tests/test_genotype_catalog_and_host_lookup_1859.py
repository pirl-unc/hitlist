"""Regression tests for genotype catalog additions, Class II pairing flags, and host lookup (#1859)."""

from __future__ import annotations

import pytest

from hitlist.cell_name_parser import parse_cell_name
from hitlist.line_expression import resolve_sample_expression_anchor
from hitlist.mhc_genotypes import (
    is_unpaired_class_ii_beta,
    list_host_monoallelic_panel,
    load_reference_mhc_genotypes,
    lookup_cell_line_genotype,
    normalize_mhc_token,
    parse_engineered_cell_line,
    split_paired_and_unpaired_alleles,
)


def test_gr_genotype_cell_name_and_ebv_lcl_expression_anchor_1859() -> None:
    """#1859.1: GR (CVCL_C5VZ) resolves cleanly for HLA-I, cell name, and EBV-LCL expression."""
    for alias in ("GR", "GR-LCL", "GR [Human LCL]"):
        match = lookup_cell_line_genotype(alias, mhc_class="I")
        assert match is not None
        assert match.name == "GR"
        assert match.cvcl == "CVCL_C5VZ"
        assert match.alleles == (
            "HLA-A*01:01",
            "HLA-A*03:01",
            "HLA-B*07:02",
            "HLA-B*27:05",
            "HLA-C*02:02",
            "HLA-C*07:02",
        )
    parsed = parse_cell_name("GR")
    assert parsed.is_cell_line is True
    assert parsed.cell_line_name == "GR"

    anchor = resolve_sample_expression_anchor("GR")
    assert anchor.expression_key == "GM12878"
    assert anchor.expression_match_tier == 3


def test_cd165_ra957_cm467_pd42_gd149_class_ii_backfill_1859() -> None:
    """#1859.2: EBV-LCL lines have complete paired Class II genotypes from Racle 2019 (PMID 31611696)."""
    expected_subsets = {
        "CD165": {
            "HLA-DRB1*11:01",
            "HLA-DRB3*02:02",
            "HLA-DQA1*05:05/DQB1*03:01",
            "HLA-DPA1*01:03/DPB1*04:01",
            "HLA-DPA1*01:03/DPB1*04:02",
        },
        "RA957": {
            "HLA-DRB1*04:01",
            "HLA-DRB1*08:01",
            "HLA-DRB4*01:03",
            "HLA-DQA1*03:03/DQB1*03:01",
            "HLA-DQA1*04:01/DQB1*04:02",
            "HLA-DPA1*01:03/DPB1*04:01",
            "HLA-DPA1*01:03/DPB1*04:02",
        },
        "CM467": {
            "HLA-DRB1*07:01",
            "HLA-DRB1*16:01",
            "HLA-DRB4*01:03",
            "HLA-DRB5*02:02",
            "HLA-DQA1*01:02/DQB1*05:02",
            "HLA-DQA1*02:01/DQB1*02:02",
            "HLA-DPA1*01:03/DPB1*02:01",
            "HLA-DPA1*01:03/DPB1*23:01",
        },
        "PD42": {
            "HLA-DRB1*01:02",
            "HLA-DRB1*15:01",
            "HLA-DRB5*01:01",
            "HLA-DQA1*01:01/DQB1*05:01",
            "HLA-DQA1*01:02/DQB1*06:02",
            "HLA-DPA1*01:03/DPB1*04:01",
            "HLA-DPA1*02:02/DPB1*05:01",
        },
        "GD149": {
            "HLA-DRB1*07:01",
            "HLA-DRB1*13:01",
            "HLA-DRB3*01:01",
            "HLA-DRB4*01:01",
            "HLA-DQA1*02:01/DQB1*02:02",
            "HLA-DPA1*01:03/DPB1*04:01",
        },
    }
    for line, expected in expected_subsets.items():
        match = lookup_cell_line_genotype(line, mhc_class="II", require_paired_class_ii=True)
        assert match is not None, f"{line} missing Class II"
        assert expected <= set(match.alleles), f"{line}: missing {expected - set(match.alleles)}"
        assert match.unpaired_class_ii_alleles == (), f"{line} has unpaired beta alleles"


def test_unpaired_class_ii_beta_detection_and_filtering_1859() -> None:
    """#1859.2: Unpaired DQB1/DPB1 beta-only alleles are flagged and filtered cleanly."""
    assert is_unpaired_class_ii_beta("HLA-DPB1*04:01") is True
    assert is_unpaired_class_ii_beta("HLA-DQB1*06:03") is True
    assert is_unpaired_class_ii_beta("HLA-DPA1*01:03/DPB1*04:01") is False
    assert is_unpaired_class_ii_beta("HLA-DQA1*01:03/DQB1*06:03") is False
    assert is_unpaired_class_ii_beta("HLA-DRB1*07:01") is False
    assert is_unpaired_class_ii_beta("HLA-A*02:01") is False
    assert is_unpaired_class_ii_beta("H2-IAb") is False

    complete, unpaired = split_paired_and_unpaired_alleles(
        ("HLA-DRB1*07:01", "HLA-DQA1*02:01/DQB1*02:02", "HLA-DQB1*03:01", "HLA-DPB1*02:01")
    )
    assert complete == ("HLA-DRB1*07:01", "HLA-DQA1*02:01/DQB1*02:02")
    assert unpaired == ("HLA-DQB1*03:01", "HLA-DPB1*02:01")

    # MDA-MB-231 now has verified cis DQA1*02:01/DQB1*02:02 paired, and untyped DPB1/DQB1 flagged.
    mda_all = lookup_cell_line_genotype("MDA-MB-231", mhc_class="II")
    assert mda_all is not None
    assert "HLA-DQA1*02:01/DQB1*02:02" in mda_all.alleles
    assert set(mda_all.unpaired_class_ii_alleles) == {
        "HLA-DPB1*02:01",
        "HLA-DPB1*17:01",
        "HLA-DQB1*03:01",
    }
    mda_paired = lookup_cell_line_genotype(
        "MDA-MB-231", mhc_class="II", require_paired_class_ii=True
    )
    assert mda_paired is not None
    assert set(mda_paired.alleles) == {
        "HLA-DQA1*02:01/DQB1*02:02",
        "HLA-DRB1*07:01",
        "HLA-DRB1*13:05",
    }
    assert set(mda_paired.unpaired_class_ii_alleles) == {
        "HLA-DPB1*02:01",
        "HLA-DPB1*17:01",
        "HLA-DQB1*03:01",
    }

    # SK-MEL-5 includes verified cis DQA1*01:03/DQB1*06:03 alongside DQA1*03:02 pairs.
    sk5 = lookup_cell_line_genotype("SK-MEL-5", mhc_class="II", require_paired_class_ii=True)
    assert sk5 is not None
    assert "HLA-DQA1*01:03/DQB1*06:03" in sk5.alleles
    assert all(not is_unpaired_class_ii_beta(a) for a in sk5.alleles)
    assert set(sk5.unpaired_class_ii_alleles) == {"HLA-DPB1*03:01", "HLA-DPB1*16:01"}

    # Jurkat Class II has only beta-only DQB1*06:03: require_paired_class_ii + include_null_hosts
    # returns empty alleles while exposing the unpaired allele explicitly.
    assert lookup_cell_line_genotype("Jurkat", mhc_class="II", require_paired_class_ii=True) is None
    jurkat = lookup_cell_line_genotype(
        "Jurkat", mhc_class="II", require_paired_class_ii=True, include_null_hosts=True
    )
    assert jurkat is not None
    assert jurkat.alleles == ()
    assert jurkat.unpaired_class_ii_alleles == ("HLA-DQB1*06:03",)


def test_null_and_low_endogenous_host_lookup_and_monoallelic_panels_1859() -> None:
    """#1859.3: Distinguish known null/low-endogenous hosts from unknown lines and expose panels."""
    # Default safety preserved (no accidental endogenous imputation).
    assert lookup_cell_line_genotype("K562", mhc_class="I") is None
    assert lookup_cell_line_genotype("K562", mhc_class="II") is None
    assert lookup_cell_line_genotype("721.221", mhc_class="I") is None
    assert lookup_cell_line_genotype("C1R", mhc_class="I") is None
    assert lookup_cell_line_genotype("Expi293F", mhc_class="II") is None

    # Opt-in host inspection returns structured GenotypeMatch (never confused with unknown).
    k562 = lookup_cell_line_genotype("K562", mhc_class="I", include_null_hosts=True)
    assert k562 is not None
    assert k562.name == "K562"
    assert k562.mhc_null_class_i is True
    assert k562.mhc_null_class_ii is True
    assert k562.alleles == ()
    assert "I" in k562.monoallelic_host_classes and "II" in k562.monoallelic_host_classes

    c1r_safe = lookup_cell_line_genotype("C1R", mhc_class="I", include_null_hosts=True)
    assert c1r_safe is not None
    assert c1r_safe.low_endogenous_class_i is True
    assert c1r_safe.alleles == ()
    c1r_endog = lookup_cell_line_genotype("C1R", mhc_class="I", allow_low_endogenous=True)
    assert c1r_endog is not None
    assert c1r_endog.alleles == ("HLA-B*35:03", "HLA-C*04:01")

    expi_c1 = lookup_cell_line_genotype("Expi293F", mhc_class="I")
    assert expi_c1 is not None
    assert expi_c1.name == "Expi293F"
    assert expi_c1.cvcl == "CVCL_D615"
    assert expi_c1.alleles == ("HLA-A*03:01", "HLA-B*07:02", "HLA-C*07:02")
    expi_c2 = lookup_cell_line_genotype("Expi293F", mhc_class="II", include_null_hosts=True)
    assert expi_c2 is not None
    assert expi_c2.mhc_null_class_ii is True
    assert expi_c2.alleles == ()

    # Unknown lines still return None even with include_null_hosts=True.
    assert lookup_cell_line_genotype("NOT_A_REAL_CELL_LINE_XYZ", include_null_hosts=True) is None

    # Curated published monoallelic panels are cleanly separated from endogenous haplotypes.
    assert len(list_host_monoallelic_panel("721.221", mhc_class="I")) >= 90
    assert len(list_host_monoallelic_panel("Expi293F", mhc_class="II")) == 42
    assert len(list_host_monoallelic_panel("Raji", mhc_class="II")) == 15
    assert len(list_host_monoallelic_panel("K562", mhc_class="II")) == 14
    assert len(list_host_monoallelic_panel("C1R", mhc_class="I")) >= 50


@pytest.mark.parametrize(
    ("label", "mhc_class", "expected_host", "expected_intro", "expected_eff"),
    [
        ("C1R.A*02:01", "I", "C1R", ("HLA-A*02:01",), ("HLA-A*02:01",)),
        ("C1R-HLA-B*57:01", "I", "C1R", ("HLA-B*57:01",), ("HLA-B*57:01",)),
        ("721.221.B*27:05", "I", "721.221", ("HLA-B*27:05",), ("HLA-B*27:05",)),
        ("721.221-HLA-C*07:02", "I", "721.221", ("HLA-C*07:02",), ("HLA-C*07:02",)),
        ("K562.HLA-A*02:01", "I", "K562", ("HLA-A*02:01",), ("HLA-A*02:01",)),
        (
            "Expi293F.DPA1*01:03/DPB1*04:01",
            "II",
            "Expi293F",
            ("HLA-DPA1*01:03/DPB1*04:01",),
            ("HLA-DPA1*01:03/DPB1*04:01",),
        ),
        (
            "Expi293F-DRB1*04:06",
            "II",
            "Expi293F",
            ("HLA-DRB1*04:06",),
            ("HLA-DRB1*04:06",),
        ),
    ],
)
def test_parse_engineered_cell_line_1859(
    label: str,
    mhc_class: str,
    expected_host: str,
    expected_intro: tuple[str, ...],
    expected_eff: tuple[str, ...],
) -> None:
    """#1859.3: parse_engineered_cell_line cleanly splits host + introduced allele suffixes."""
    parsed = parse_engineered_cell_line(label, mhc_class=mhc_class)
    assert parsed is not None
    assert parsed.is_engineered is True
    assert parsed.host_name == expected_host
    assert parsed.introduced_alleles == expected_intro
    assert parsed.effective_alleles == expected_eff


def test_parse_engineered_cell_line_unengineered_and_endogenous_low_1859() -> None:
    """#1859.3: Native/host lines and include_endogenous_low work predictably."""
    c1r_a2_with_low = parse_engineered_cell_line(
        "C1R.A*02:01", mhc_class="I", include_endogenous_low=True
    )
    assert c1r_a2_with_low is not None
    assert c1r_a2_with_low.endogenous_alleles == ("HLA-B*35:03", "HLA-C*04:01")
    assert c1r_a2_with_low.effective_alleles == ("HLA-A*02:01", "HLA-B*35:03", "HLA-C*04:01")

    plain_721 = parse_engineered_cell_line("721.221", mhc_class="I")
    assert plain_721 is not None
    assert plain_721.is_engineered is False
    assert plain_721.host_name == "721.221"
    assert plain_721.host_match.mhc_null_class_i is True
    assert plain_721.effective_alleles == ()

    plain_gr = parse_engineered_cell_line("GR", mhc_class="I")
    assert plain_gr is not None
    assert plain_gr.is_engineered is False
    assert "HLA-B*27:05" in plain_gr.effective_alleles

    assert parse_engineered_cell_line("UnknownLine.A*02:01", mhc_class="I") is None


def test_all_monoallelic_panel_alleles_parse_as_canonical_exact_1859() -> None:
    """Every allele listed in monoallelic_panel_alleles must be canonical mhcgnomes exact."""
    doc = load_reference_mhc_genotypes()
    for name, entry in doc["cell_lines"].items():
        for allele in entry.get("monoallelic_panel_alleles") or ():
            norm = normalize_mhc_token(allele)
            assert norm.is_exact_molecule and norm.canonical == allele, (
                f"{name}.monoallelic_panel_alleles: {allele!r} != {norm.canonical!r}"
            )
