"""Unit tests for Kim et al. 2014 public MHC-I binding ingestion (#1167)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hitlist.kim2014 import (
    BENCHMARK_PARTITION,
    KIM2014_PROVENANCE_COLUMNS,
    deduplicate_kim2014_against_binding,
    kim2014_source_contract,
    reconcile_kim2014_with_binding,
    scan_kim2014_binding,
)
from hitlist.model_training import prepare_affinity_training_data
from hitlist.provenance import ContributorCollector


def _write_synthetic_kim2014(path: Path) -> Path:
    rows = [
        "species\tmhc\tpeptide_length\tcv\tsequence\tinequality\tmeas",
        # 1. Exact '=' match against IEDB (to be verified-deduplicated with contributor redirect)
        "human\tHLA-A*02:01\t9\tTBD\tGILGFVFTL\t=\t12.5",
        # 2. Rounded '>' match against IEDB (within 1e-4 relative tol -> verified duplicate)
        "human\tHLA-A*02:01\t9\tTBD\tAAAAAAAAA\t>\t20000.0",
        # 3. Conflicting value on same (allele, peptide) -> RETAINED as distinct measurement
        "human\tHLA-A*02:01\t9\tTBD\tNLVPMVATV\t=\t45.0",
        # 4. Conflicting operator ('<' vs '=') on same (allele, peptide) -> RETAINED
        "human\tHLA-B*07:02\t9\tTBD\tTPRVTGGGAM\t<\t1.0",
        # 5. Novel pMHC with '>' right-censoring -> RETAINED
        "human\tHLA-A*01:01\t9\tTBD\tVTEHDTLLY\t>\t50000.0",
        # 6. Non-classical HLA-E*01:03 -> RETAINED with non-classical class
        "human\tHLA-E*01:03\t9\tTBD\tVMAPRTLIL\t=\t15.0",
        # 7. Non-human mouse H-2-Kb -> H2-K*b
        "mouse\tH-2-Kb\t8\tTBD\tSIINFEKL\t=\t2.1",
        # 8. Non-human cow BoLA-HD6
        "cow\tBoLA-HD6\t9\tTBD\tALFYKDGKL\t=\t1.0",
        # 9. Non-human macaque Mamu-A*01 -> Mamu-A1*001:01
        "macaque\tMamu-A*01\t9\tTBD\tCTPYDINQM\t<\t0.5",
        # 10. Non-human species='None' rat Class II RT1-Bl -> RT1-Ba*l/Bb*l
        "None\tRT1-Bl\t9\tTBD\tKPVSKMRMA\t=\t120.0",
        # 11. Non-human species='None' horse ELA-A1
        "None\tELA-A1\t9\tTBD\tYLLEMLWRL\t=\t80.0",
        # 12. Unresolved construct HLA-A3/11
        "human\tHLA-A3/11\t9\tTBD\tKLGGALQAK\t=\t33.0",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_kim2014_contract_validates() -> None:
    contract = kim2014_source_contract()
    assert contract["source"]["pmid"] == 25017736
    assert contract["expected_reconciliation"]["n_observations"] == 179692
    assert contract["expected_reconciliation"]["n_raw_mhc_strings"] == 161
    assert contract["expected_reconciliation"]["unresolved_mhc_strings"] == ["HLA-A3/11"]


def test_kim2014_scan_reconcile_dedup_and_benchmark_exclusion(tmp_path: Path) -> None:
    src = _write_synthetic_kim2014(tmp_path / "kim2014.txt")
    prov = ContributorCollector()

    # Register synthetic IEDB binding table with provenance IDs
    iedb_df = pd.DataFrame(
        [
            {
                "provenance_id": "iedb:1",
                "source": "iedb",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "GILGFVFTL",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 12.5,
                "assay_iri": "http://www.iedb.org/assay/1",
                "reference_iri": "http://www.iedb.org/reference/1",
            },
            {
                "provenance_id": "iedb:2",
                "source": "iedb",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "AAAAAAAAA",
                "measurement_units": "uM",  # 20.001 uM = 20001 nM (5e-5 rel diff -> rounded match)
                "measurement_inequality": ">",
                "quantitative_value": 20.001,
                "assay_iri": "http://www.iedb.org/assay/2",
                "reference_iri": "http://www.iedb.org/reference/2",
            },
            {
                "provenance_id": "iedb:3",
                "source": "iedb",
                "mhc_restriction": "HLA-A*02:01",
                "peptide": "NLVPMVATV",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 250.0,  # different value -> distinct measurement
                "assay_iri": "http://www.iedb.org/assay/3",
                "reference_iri": "http://www.iedb.org/reference/3",
            },
            {
                "provenance_id": "iedb:4",
                "source": "iedb",
                "mhc_restriction": "HLA-B*07:02",
                "peptide": "TPRVTGGGAM",
                "measurement_units": "nM",
                "measurement_inequality": "=",  # different operator vs '<'
                "quantitative_value": 1.0,
                "assay_iri": "http://www.iedb.org/assay/4",
                "reference_iri": "http://www.iedb.org/reference/4",
            },
        ]
    )

    scanned = scan_kim2014_binding(src, provenance=prov, verify_pinned_digest=False)
    assert len(scanned) == 12
    assert set(KIM2014_PROVENANCE_COLUMNS).issubset(scanned.columns)
    # Qualitative measurement must not be fabricated from quantitative bounds
    assert (scanned["qualitative_measurement"] == "").all()
    assert (scanned["benchmark_partition"] == BENCHMARK_PARTITION).all()
    assert scanned["measurement_inequality"].value_counts().to_dict() == {"=": 8, ">": 2, "<": 2}

    by_pep = scanned.set_index("peptide")
    assert by_pep.loc["VMAPRTLIL", "mhc_class"] == "non-classical"
    assert by_pep.loc["SIINFEKL", "mhc_restriction"] == "H2-K*b"
    assert by_pep.loc["SIINFEKL", "mhc_species"] == "Mus musculus"
    assert by_pep.loc["KPVSKMRMA", "mhc_restriction"] == "RT1-Ba*l/Bb*l"
    assert by_pep.loc["KPVSKMRMA", "mhc_class"] == "II"
    assert by_pep.loc["KLGGALQAK", "construct_resolution_status"] == "unresolved_construct"

    # Reconciliation preserves distinct values & operators while classifying verified duplicates
    reconciled = reconcile_kim2014_with_binding(scanned, iedb_df)
    rec_by_pep = reconciled.set_index("peptide")
    assert rec_by_pep.loc["GILGFVFTL", "iedb_overlap_status"] == "confirmed_iedb_exact_match"
    assert rec_by_pep.loc["AAAAAAAAA", "iedb_overlap_status"] == "confirmed_iedb_rounded_match"
    assert (
        rec_by_pep.loc["NLVPMVATV", "iedb_overlap_status"]
        == "iedb_pmhc_different_value_or_operator"
    )
    assert (
        rec_by_pep.loc["TPRVTGGGAM", "iedb_overlap_status"]
        == "iedb_pmhc_different_value_or_operator"
    )
    assert rec_by_pep.loc["VTEHDTLLY", "iedb_overlap_status"] == "no_iedb_nm_overlap"
    assert rec_by_pep.loc["KLGGALQAK", "iedb_overlap_status"] == "unresolved_construct_not_matched"

    # Deduplication drops only the 2 verified duplicates and redirects contributor provenance
    retained, summary = deduplicate_kim2014_against_binding(scanned, iedb_df, provenance=prov)
    assert summary["n_input_rows"] == 12
    assert summary["n_dropped_verified_duplicates"] == 2
    assert summary["n_retained_rows"] == 10
    assert summary["n_unresolved_rows"] == 1
    assert summary["n_provenance_redirect_links"] == 2
    assert set(retained["peptide"]) >= {"NLVPMVATV", "TPRVTGGGAM", "VTEHDTLLY", "SIINFEKL"}
    assert "GILGFVFTL" not in set(retained["peptide"])
    assert "AAAAAAAAA" not in set(retained["peptide"])

    # Training preparation preserves operators, mixed endpoint family, and supports partition exclusion
    sel_all = prepare_affinity_training_data(retained, species="all")
    acc = sel_all.accepted.set_index("peptide")
    assert acc.loc["NLVPMVATV", "measurement_kind"] == "mixed_molar_affinity"
    assert acc.loc["NLVPMVATV", "measurement_inequality"] == "="
    assert acc.loc["TPRVTGGGAM", "measurement_inequality"] == "<"
    assert acc.loc["VTEHDTLLY", "measurement_inequality"] == ">"
    assert acc.loc["SIINFEKL", "allele"] == "H2-K*b"
    assert "KLGGALQAK" in set(sel_all.excluded["peptide"])

    sel_excl = prepare_affinity_training_data(
        retained, species="all", exclude_benchmark_partitions=(BENCHMARK_PARTITION,)
    )
    assert len(sel_excl.accepted) == 0
    assert (
        sel_excl.excluded["exclusion_reason"]
        == f"benchmark_partition_excluded:{BENCHMARK_PARTITION}"
    ).all()


def _measurement(sign, value=500.0, **overrides):
    return {
        "source": "iedb",
        "peptide": "SIINFEKL",
        "mhc_restriction": "HLA-A*02:01",
        "quantitative_value": value,
        "measurement_units": "nM",
        "measurement_inequality": sign,
        "response_measured": "dissociation constant KD (~IC50)",
        "provenance_id": "target",
        **overrides,
    }


def test_operators_remain_distinct_for_both_tolerances_and_missing_columns():
    signs = ["<", "<=", "=", ">=", ">", "", None, "?", "≤", "≥"]
    aliases = {"≤": "<=", "≥": ">="}
    for value, suffix in [(500, "exact"), (500.01, "rounded")]:
        left, right, expected = [], [], []
        for i, a in enumerate(signs):
            for j, b in enumerate(signs):
                # Different keys prevent alternate matches from masking the comparison.
                key = f"test-{i}-{j}"
                left.append(_measurement(a, peptide=key))
                right.append(_measurement(b, value, peptide=key))
                if a in ("", None, "?") or b in ("", None, "?"):
                    expected.append("iedb_operator_unresolved")
                elif aliases.get(a, a) == aliases.get(b, b):
                    expected.append(f"confirmed_iedb_{suffix}_match")
                else:
                    expected.append("iedb_pmhc_different_value_or_operator")
        q = reconcile_kim2014_with_binding(pd.DataFrame(left), pd.DataFrame(right))
        assert q.iedb_overlap_status.tolist() == expected
        assert q.measurement_inequality.fillna("").tolist() == [
            r["measurement_inequality"] or "" for r in left
        ]
    raw = pd.DataFrame([_measurement("=")])
    absent = raw.drop(columns="measurement_inequality")
    for a, b in [(raw, absent), (absent, raw), (absent, absent)]:
        r = reconcile_kim2014_with_binding(a, b)
        assert r.iedb_overlap_status.item() == "iedb_operator_unresolved"


def test_reviewed_operator_identity_and_competing_targets():
    from unittest.mock import Mock

    left = pd.DataFrame([_measurement("<", provenance_id="kim", source_line_number=7)] * 2)
    left.loc[1, "provenance_id"] = "kim2"
    left.loc[1, "source_line_number"] = 9
    reviewed = _measurement("", assay_iri="http://www.iedb.org/assay/1270319", pmid=16210659)
    candidates = pd.DataFrame(
        [
            reviewed,
            reviewed,
            _measurement("<", 500.002, provenance_id="rounded"),
            _measurement("=", provenance_id="point"),
            _measurement("", provenance_id="unknown"),
            _measurement("<", provenance_id="modified", has_ptm=True),
            _measurement("<", provenance_id="unrelated", source="another"),
        ]
    )
    original = candidates.copy()
    prov = Mock()
    retained, summary = deduplicate_kim2014_against_binding(
        left, candidates, provenance=prov, annotate_binding=True
    )
    assert retained.empty
    assert summary["n_provenance_redirect_links"] == 2
    assert [c.args for c in prov.redirect.call_args_list] == [
        ("kim", "target", "supplementary_overlap"),
        ("kim2", "target", "supplementary_overlap"),
    ]
    pd.testing.assert_frame_equal(candidates[original.columns], original)
    assert candidates.kim2014_overlap_status.tolist() == [
        "confirmed_iedb_exact_match",
        "confirmed_iedb_exact_match",
        "rounded_alternative",
        "",
        "iedb_operator_unresolved",
        "",
        "",
    ]
    assert candidates.kim2014_source_lines.tolist() == ["7;9", "7;9", "7;9", "", "7;9", "", ""]
    selection = prepare_affinity_training_data(
        candidates.iloc[:5], species=None, exclude_benchmark_partitions=[BENCHMARK_PARTITION]
    )
    assert selection.accepted.provenance_id.tolist() == ["point"]
    assert len(selection.excluded) == 4

    drift = pd.DataFrame([{**reviewed, "pmid": 1}])
    out = reconcile_kim2014_with_binding(left, drift)
    assert out.iedb_overlap_basis.eq("comparison_mismatch").all()
    assert out.iedb_overlap_status.eq("iedb_operator_unresolved").all()


def test_missing_provenance_never_drops_a_contributor():
    from unittest.mock import Mock

    for source, target in [("kim", ""), ("", "iedb"), ("self", "self")]:
        prov = Mock()
        retained, summary = deduplicate_kim2014_against_binding(
            pd.DataFrame([_measurement("=", provenance_id=source)]),
            pd.DataFrame([_measurement("=", provenance_id=target)]),
            provenance=prov,
        )
        assert summary["n_dropped_verified_duplicates"] == 0
        assert retained.iedb_overlap_status.item() == "iedb_provenance_unresolved"
        prov.redirect.assert_not_called()


def test_compilation_context_and_explicit_limits_survive_selection(tmp_path):
    from hitlist.training_corpus import _harmonize_binding_like_frame

    raw = scan_kim2014_binding(
        _write_synthetic_kim2014(tmp_path / "input.tsv"), verify_pinned_digest=False
    )
    assert raw.assay_comments.str.contains("PMC4111843").all()
    assert raw.host.eq("").all() and raw.assay_method.eq("").all()
    kim = prepare_affinity_training_data(raw, species=None).accepted
    assert kim.assay_preparation.eq("unknown").all()
    assert kim.measurement_origin_status.eq("compiled_binding_benchmark").all()
    assert kim.source.eq("kim2014").all()
    assert kim.raw_measurement_inequality.eq(kim.kim2014_raw_inequality).all()
    supplied = _measurement(
        "<=",
        assay_method="cellular MHC/direct/fluorescence",
        condition_id="c1",
        culture_condition="reported",
        lod_value=500.0,
        lod_unit="nM",
        limit_scope="assay",
    )
    selected = prepare_affinity_training_data(
        pd.DataFrame([supplied, _measurement("<")]), species=None
    )
    out = _harmonize_binding_like_frame(selected.accepted, "cellular_mhc_binding")
    assert out.loc[0, "condition_id"] == "c1" and out.loc[0, "culture_condition"] == "reported"
    assert out.loc[0, "limit_scope"] == "assay" and out.loc[0, "lod_unit"] == "nM"
    assert out.loc[0, "lod_basis"] == "reported_lod"
    assert out.loc[1, "lod_basis"] != "reported_lod"
    excluded = prepare_affinity_training_data(
        pd.DataFrame([supplied]), species=None, allow_censored=False
    ).excluded
    assert excluded.assay_method.item() == supplied["assay_method"]
    assert excluded.condition_id.item() == "c1" and excluded.lod_value.item() == 500
    assert excluded.normalized_inequality.item() == "<="


def test_unit_conversion_and_incompatible_endpoints():
    kim = pd.DataFrame([_measurement("<=", 0.5, measurement_units="µM")])
    target = pd.DataFrame([_measurement("≤")])
    result = reconcile_kim2014_with_binding(kim, target)
    assert result.iedb_overlap_status.item() == "confirmed_iedb_exact_match"
    assert result.quantitative_value.item() == 0.5
    for unit in ("", "min", "log10(IC50)"):
        candidate = pd.DataFrame([_measurement("<=", measurement_units=unit)])
        assert len(deduplicate_kim2014_against_binding(candidate, target)[0]) == 1
        assert len(deduplicate_kim2014_against_binding(kim, candidate)[0]) == 1
    target["response_measured"] = "half life"
    assert len(deduplicate_kim2014_against_binding(kim, target)[0]) == 1


@pytest.mark.parametrize("value,kind", [(500, "exact"), (500.01, "rounded")])
def test_equal_best_assays_remain_separate_and_excludable(value, kind):
    from unittest.mock import Mock

    left = pd.DataFrame([_measurement("=", provenance_id="kim", source_line_number=8)])
    right = pd.DataFrame(
        [_measurement("=", value, provenance_id=pid, assay_iri=pid) for pid in ("a", "b")]
    )
    prov = Mock()
    retained, summary = deduplicate_kim2014_against_binding(
        left, right, provenance=prov, annotate_binding=True
    )
    prov.redirect.assert_not_called()
    assert summary["n_ambiguous_rows"] == 1 and summary["n_provenance_redirect_links"] == 0
    assert retained.provenance_id.item() == "kim"
    assert retained.iedb_overlap_basis.item() == f"multiple_{kind}_targets"
    assert right.kim2014_source_lines.eq("8").all()
    assert right.kim2014_overlap_status.eq("iedb_multiple_candidates").all()
    excluded = prepare_affinity_training_data(
        right, species=None, exclude_benchmark_partitions=[BENCHMARK_PARTITION]
    )
    assert excluded.accepted.empty
    assert excluded.excluded.provenance_id.tolist() == ["a", "b"]


def test_1732_sigfig_rounding_truncation_and_legacy_allele_reconciliation():
    """#1732: 3-sig-fig IEDB rounding/truncation & legacy Mamu/BoLA-HD6/ELA-A1 aliases."""
    from unittest.mock import Mock

    kim_rows = pd.DataFrame(
        [
            # 1. Exact 3-sig-fig rounding match with same '=' operator -> verified duplicate
            _measurement(
                "=",
                value=18834.028301,
                peptide="AAHSARPPPY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="kim:round3",
                source_line_number=10,
            ),
            # 2. Exact 3-sig-fig truncation match (>0.5% delta: 0.83%) with same '=' operator
            _measurement(
                "=",
                value=1089.004152,
                peptide="ATSIFKLTY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="kim:trunc3",
                source_line_number=11,
            ),
            # 3. 3-sig-fig truncation match where IEDB dropped the operator (blank '') ->
            #    operator_unresolved AND reverse-linked on IEDB row for benchmark exclusion
            _measurement(
                ">",
                value=87719.298246,
                peptide="ADAGFMKQY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="kim:blank_op",
                source_line_number=12,
            ),
            # 4. Legacy 1-field Mamu-A*01 matching modern IEDB Mamu-A1*001:01 (3-sig-fig rounded)
            _measurement(
                "=",
                value=5263.157895,
                peptide="AAPAPSSST",
                mhc_restriction="Mamu-A*01",
                provenance_id="kim:mamu_a01",
                source_line_number=13,
            ),
            # 5. Legacy Mamu-B*17 matching modern IEDB Mamu-B*017:04
            _measurement(
                "=",
                value=114.942529,
                peptide="AAPGAATAF",
                mhc_restriction="Mamu-B*17",
                provenance_id="kim:mamu_b17",
                source_line_number=14,
            ),
            # 6. Legacy BoLA-HD6 matching canonical IEDB BoLA-6*013:01
            _measurement(
                "=",
                value=24.5,
                peptide="ALFYKDGKL",
                mhc_restriction="BoLA-HD6",
                provenance_id="kim:bola_hd6",
                source_line_number=15,
            ),
            # 7. Legacy ELA-A1 matching IEDB ELA-A1 class I
            _measurement(
                "=",
                value=80.0,
                peptide="YLLEMLWRL",
                mhc_restriction="ELA-A1",
                provenance_id="kim:ela_a1",
                source_line_number=16,
            ),
            # 8. Genuinely distinct value (>5% away) on same (allele, peptide) -> stays retained
            _measurement(
                "=",
                value=500.0,
                peptide="DISTINCTV",
                mhc_restriction="HLA-A*01:01",
                provenance_id="kim:distinct",
                source_line_number=17,
            ),
            # 9. Competing 2-field children under 1-field allele -> ambiguous, never collapses
            _measurement(
                "=",
                value=100.0,
                peptide="AMBIGUOUS",
                mhc_restriction="Mamu-A*02",
                provenance_id="kim:ambig_2field",
                source_line_number=18,
            ),
        ]
    )
    iedb_rows = pd.DataFrame(
        [
            _measurement(
                "=",
                value=18800.0,
                peptide="AAHSARPPPY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:1",
                assay_iri="http://www.iedb.org/assay/1001",
            ),
            _measurement(
                "=",
                value=1080.0,
                peptide="ATSIFKLTY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:2",
                assay_iri="http://www.iedb.org/assay/1002",
            ),
            _measurement(
                "",
                value=87700.0,
                peptide="ADAGFMKQY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:3",
                assay_iri="http://www.iedb.org/assay/1003",
            ),
            _measurement(
                "=",
                value=5260.0,
                peptide="AAPAPSSST",
                mhc_restriction="Mamu-A1*001:01",
                provenance_id="iedb:4",
                assay_iri="http://www.iedb.org/assay/1004",
            ),
            _measurement(
                "=",
                value=115.0,
                peptide="AAPGAATAF",
                mhc_restriction="Mamu-B*017:04",
                provenance_id="iedb:5",
                assay_iri="http://www.iedb.org/assay/1005",
            ),
            _measurement(
                "=",
                value=24.5,
                peptide="ALFYKDGKL",
                mhc_restriction="BoLA-6*013:01",
                provenance_id="iedb:6",
                assay_iri="http://www.iedb.org/assay/1006",
            ),
            _measurement(
                "=",
                value=80.0,
                peptide="YLLEMLWRL",
                mhc_restriction="ELA-A1 class I",
                provenance_id="iedb:7",
                assay_iri="http://www.iedb.org/assay/1007",
            ),
            _measurement(
                "=",
                value=900.0,
                peptide="DISTINCTV",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:8",
                assay_iri="http://www.iedb.org/assay/1008",
            ),
            _measurement(
                "=",
                value=100.0,
                peptide="AMBIGUOUS",
                mhc_restriction="Mamu-A1*002:01",
                provenance_id="iedb:9a",
                assay_iri="http://www.iedb.org/assay/1009",
            ),
            _measurement(
                "=",
                value=100.0,
                peptide="AMBIGUOUS",
                mhc_restriction="Mamu-A1*002:02",
                provenance_id="iedb:9b",
                assay_iri="http://www.iedb.org/assay/1010",
            ),
        ]
    )

    prov = Mock()
    retained, summary = deduplicate_kim2014_against_binding(
        kim_rows, iedb_rows, provenance=prov, annotate_binding=True
    )
    # 6 verified duplicates dropped: round3, trunc3, mamu_a01, mamu_b17, bola_hd6, ela_a1
    assert summary["n_dropped_verified_duplicates"] == 6
    assert summary["n_provenance_redirect_links"] == 6
    assert set(retained["provenance_id"]) == {"kim:blank_op", "kim:distinct", "kim:ambig_2field"}
    ret_status = retained.set_index("provenance_id")["iedb_overlap_status"].to_dict()
    assert ret_status["kim:blank_op"] == "iedb_operator_unresolved"
    assert ret_status["kim:distinct"] == "iedb_pmhc_different_value_or_operator"
    assert ret_status["kim:ambig_2field"] == "iedb_multiple_candidates"
    # Reverse linkage on IEDB blank-operator row closes benchmark leakage
    iedb_by_pid = iedb_rows.set_index("provenance_id")
    assert iedb_by_pid.loc["iedb:3", "kim2014_overlap_status"] == "iedb_operator_unresolved"
    assert iedb_by_pid.loc["iedb:3", "kim2014_source_lines"] == "12"
    assert iedb_by_pid.loc["iedb:8", "kim2014_overlap_status"] == ""

    # Under blank_inequality_policy in {'preserve', 'treat_as_exact'}, redundant Kim '='
    # overlapping an accepted blank-operator IEDB row is excluded, whereas Kim '>' (preserving
    # lost censoring) is kept!
    kim_eq_blank = pd.DataFrame(
        [
            _measurement(
                "=",
                value=18834.028301,
                peptide="AAHSARPPPY",
                mhc_restriction="HLA-A*01:01",
                source="kim2014",
                provenance_id="kim:eq_blank",
                source_line_number=90,
            ),
            _measurement(
                ">",
                value=87719.298246,
                peptide="ADAGFMKQY",
                mhc_restriction="HLA-A*01:01",
                source="kim2014",
                provenance_id="kim:gt_blank",
                source_line_number=91,
            ),
        ]
    )
    iedb_blank = pd.DataFrame(
        [
            _measurement(
                "",
                value=18800.0,
                peptide="AAHSARPPPY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:b1",
                assay_iri="http://www.iedb.org/assay/2001",
            ),
            _measurement(
                "",
                value=87700.0,
                peptide="ADAGFMKQY",
                mhc_restriction="HLA-A*01:01",
                provenance_id="iedb:b2",
                assay_iri="http://www.iedb.org/assay/2002",
            ),
        ]
    )
    ret_b, _ = deduplicate_kim2014_against_binding(kim_eq_blank, iedb_blank, annotate_binding=True)
    combined = pd.concat([iedb_blank, ret_b], ignore_index=True)
    for policy in ("preserve", "treat_as_exact"):
        sel_pol = prepare_affinity_training_data(
            combined, species=None, blank_inequality_policy=policy
        )
        # kim:eq_blank is excluded as redundant with accepted iedb:b1; kim:gt_blank is retained!
        assert "kim:eq_blank" not in set(sel_pol.accepted["provenance_id"])
        assert "iedb:b1" in set(sel_pol.accepted["provenance_id"])
        assert "kim:gt_blank" in set(sel_pol.accepted["provenance_id"])
        excl_eq = sel_pol.excluded[sel_pol.excluded["provenance_id"] == "kim:eq_blank"]
        assert excl_eq["exclusion_reason"].tolist() == ["kim2014_iedb_blank_operator_duplicate"]

    # Under blank_inequality_policy='exclude', blank IEDB rows are excluded so kim:eq_blank stays!
    sel_excl_blank = prepare_affinity_training_data(
        combined, species=None, blank_inequality_policy="exclude"
    )
    assert set(sel_excl_blank.accepted["provenance_id"]) == {"kim:eq_blank", "kim:gt_blank"}
