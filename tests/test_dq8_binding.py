"""Keep the two Figure 4 arms distinct without inferring numeric assays (#1554)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hitlist.curation_yaml import load_curation_yaml
from hitlist.ml_datasets import load_binding_dataset
from hitlist.model_training import (
    prepare_affinity_training_data,
    prepare_stability_training_data,
    qualify_binding_measurements,
)
from hitlist.scanner import scan_partitioned_tables
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_SOURCE = Path(__file__).parent / "data/iedb_dq8_1554.csv"
_IRI = "http://www.iedb.org/assay/"
_ARM_A = [_IRI + i for i in ("1906491", "1906495", "1906499")]
_ARM_B = [_IRI + i for i in ("1906493", "1906496", "1906500")]
_SHORT = [_IRI + i for i in ("2882363", "2882364")]
_REPORTED = "HLA-DQA1*03:01/DQB1*03:01"
_DQ8 = "HLA-DQA1*03:01/DQB1*03:02"
_TRANS = "HLA-DQA1*05:01/DQB1*03:02"


@pytest.fixture(scope="module")
def binding():
    _, table, _, _, sizes = scan_partitioned_tables("iedb", _SOURCE, chunk_size=2)
    assert sizes == (0, 8, 0)
    frame = table.to_pandas()
    frame["provenance_id"] = "observation:" + frame.assay_iri
    return frame.set_index("assay_iri", drop=False)


@pytest.fixture
def long_pairs(binding):
    return binding.loc[_ARM_A + _ARM_B].reset_index(drop=True)


def test_figure_4_material_links(binding):
    registry = Path(__file__).parents[1] / "hitlist/data/binding_restriction_reviews.yaml"
    review = load_curation_yaml(registry)["reviews"]["iedb_1022556_dq8_lysate"]
    pairs = review["corrections"][0]["assays"]
    assert [_IRI + str(key) for key in pairs] == _ARM_A
    assert [_IRI + str(item["control"]) for item in pairs.values()] == _ARM_B
    assert review["control_restriction"] == _TRANS
    for left, right, item in zip(_ARM_A, _ARM_B, pairs.values(), strict=True):
        both = binding.loc[[left, right]]
        assert both.epitope_iri.eq(f"http://www.iedb.org/epitope/{item['epitope_id']}").all()
        assert both.peptide.eq(item["peptide"]).all()
        assert both.peptide_modifications.eq(item["modifications"]).all()
        printed = list(item["peptide"])
        for residue in filter(None, item["modifications"].split(";")):
            index = int(residue.removeprefix("DEAM:Q")) - 1
            assert printed[index] == "Q"
            printed[index] = "E"
        assert "".join(printed) == item["printed"]
    held = review["held_material"]
    assert [_IRI + str(i) for i in held["assay_ids"]] == _SHORT
    assert binding.loc[_SHORT].peptide.eq(held["printed"][2:11]).all()


def test_both_chains_and_original_deposition_survive_qualification(long_pairs):
    original = long_pairs.copy()
    q = qualify_binding_measurements(long_pairs)
    pd.testing.assert_frame_equal(long_pairs, original)
    assert (
        q.reported_mhc_restriction.tolist()
        == q.reported_mhc_name_raw.tolist()
        == ([_REPORTED] * 3 + [_TRANS] * 3)
    )
    assert q.mhc_restriction.tolist() == q.mhc_allele_set.tolist() == [_DQ8] * 3 + [_TRANS] * 3
    assert q.restriction_review_status.tolist() == ["corrected"] * 3 + [""] * 3
    assert q.mhc_class.eq("II").all() and q.mhc_allele_provenance.eq("exact").all()
    assert q.qualitative_measurement.tolist() == ["Positive"] * 5 + ["Negative"]
    assert q.assay_method.eq("lysate MHC/direct/fluorescence").all()
    assert q.measurement_relation.eq("unavailable").all()
    assert q.measurement_inequality.eq("").all() and q.normalized_inequality.eq("").all()
    assert q.standardized_value.isna().all() and q.standardized_unit.eq("").all()
    again = qualify_binding_measurements(q)
    pd.testing.assert_series_equal(again.mhc_restriction, q.mhc_restriction)
    pd.testing.assert_series_equal(again.restriction_review_status, q.restriction_review_status)
    for missing in range(3):
        partial = qualify_binding_measurements(q.drop(index=missing))
        left = partial[partial.assay_iri.isin(_ARM_A)]
        assert left.restriction_review_status.eq("comparison_mismatch").all()
        assert left.mhc_restriction.eq(_REPORTED).all() and left.mhc_allele_set.eq(_REPORTED).all()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("peptide", "QQPQQSFPQQQRA"),
        ("peptide_modifications", "DEAM:Q11"),
        ("has_ptm", False),
        ("epitope_iri", "http://www.iedb.org/epitope/178159"),
        ("reported_mhc_name_raw", _TRANS),
        ("assay_method", "purified MHC/direct/fluorescence"),
        ("qualitative_measurement", "Negative"),
        ("measurement_inequality", "="),
        ("quantitative_measurement", "1"),
    ],
)
def test_conflicting_copy_holds_whole_group(long_pairs, column, value):
    changed = long_pairs.iloc[[0]].assign(**{column: value})
    q = qualify_binding_measurements(pd.concat([long_pairs, changed]))
    assert q.mhc_restriction.tolist() == [_REPORTED] * 3 + [_TRANS] * 3 + [_REPORTED]
    assert q.restriction_review_status.ne("").sum() == 4
    assert q[q.assay_iri.isin(_ARM_A)].restriction_review_status.eq("comparison_mismatch").all()


def test_upstream_fix_and_repeated_categorical_rows(long_pairs):
    frame = long_pairs.astype({"mhc_restriction": "str", "reported_mhc_name_raw": "str"})
    frame.loc[1, ["mhc_restriction", "reported_mhc_name_raw"]] = _DQ8
    frame = pd.concat([frame, frame.iloc[[0]]]).astype({"mhc_allele_set": "category"})
    q = qualify_binding_measurements(frame)
    assert q.restriction_review_status.tolist() == [
        "corrected",
        "upstream_corrected",
        "corrected",
        "",
        "",
        "",
        "corrected",
    ]
    assert q.mhc_allele_set.tolist() == [_DQ8] * 3 + [_TRANS] * 3 + [_DQ8]


def test_archived_clean_view_reviews_modified_peers_first(long_pairs, tmp_path):
    older = long_pairs.drop(columns=["epitope_iri", "reported_mhc_name_raw"])
    older.to_parquet(tmp_path / "binding.parquet", index=False)
    clean = load_binding_dataset(tmp_path, mhc_class="II", deduplicate=True)
    assert clean.assay_iri.tolist() == [_ARM_A[2], _ARM_B[2]]
    assert clean.allele.tolist() == [_DQ8, _TRANS]
    assert clean.qualitative.tolist() == ["Positive", "Negative"]
    assert clean.value_nm.isna().all()
    assert load_binding_dataset(tmp_path, mhc_class="II", include_qualitative=False).empty


def test_short_pair_and_quantitative_exports(binding, tmp_path):
    frame = binding.reset_index(drop=True)
    q = qualify_binding_measurements(frame)
    short = q[q.is_short_class_ii_binding]
    assert short.assay_iri.tolist() == _SHORT
    assert short.mhc_restriction.tolist() == [_REPORTED, _TRANS]
    assert short.qualitative_measurement.tolist() == ["Negative", "Positive"]
    assert short.restriction_review_status.eq("").all()
    for select in (prepare_affinity_training_data, prepare_stability_training_data):
        selected = select(
            frame,
            allow_modified_peptides=True,
            reviewed_short_class_ii_assay_iris=frame.assay_iri,
            blank_inequality_policy="treat_as_exact",
        )
        assert selected.accepted.empty
        assert (
            selected.excluded.exclusion_reason.tolist()
            == ["endpoint_not_selected:qualitative_binding"] * 8
        )
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    frame.to_parquet(bundle / "binding.parquet", index=False)
    assert len(load_binding_dataset(bundle, mhc_class="II", clean=False)) == 8
    assert len(load_binding_dataset(bundle, mhc_class="II")) == 2
    out = tmp_path / "export"
    export_training_corpus(
        out, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms
    )
    summary = json.loads((out / "exclusion_summary.json").read_text())
    for name in ("binding_affinity", "pmhc_stability"):
        assert pd.read_parquet(out / f"{name}.parquet").empty
        assert summary[name]["by_exclusion_reason"] == {
            "endpoint_not_selected:qualitative_binding": 8
        }
