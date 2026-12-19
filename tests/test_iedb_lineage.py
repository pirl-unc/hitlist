"""Provider identity, cited dispositions and raw historical evidence."""

import pandas as pd
import pytest

from hitlist import iedb_lineage as lineage
from hitlist.mhcflurry_sources import _IEDB_FIELDS, _current_evidence


def records(ids, reference="10", value="25", operator="", **fields):
    rows = pd.DataFrame(
        {
            **dict.fromkeys(_IEDB_FIELDS.values(), ""),
            "assay_iri": [f"http://www.iedb.org/assay/{i}" for i in ids],
            "reference_iri": f"https://iedb.org/reference/{reference}",
            "peptide": "item",
            "original_allele": "HLA-A*02:01",
            "assay_method": "measurement",
            "measurement_units": "nM",
            "measurement_inequality": operator,
            "quantitative_measurement": value,
            "source_row": range(1, len(ids) + 1),
            "release_row": range(1, len(ids) + 1),
            "current_assay_id_present": False,
            **fields,
        }
    )
    lineage.add_provider_ids(rows)
    return rows


def classify(old, new, projected=None, ledger=()):
    if projected is None:
        projected = old.iloc[:0].assign(source="iedb", peptide_matches_2023=True)
    return lineage._classify(
        old,
        projected,
        new,
        [*_IEDB_FIELDS.values(), "iedb_reference_id"],
        {"residual_2_3_0_sette_discrepancies": list(ledger)},
        frozenset([8]),
    )


def test_same_assay_and_mirror_projection_do_not_multiply_labels():
    old = records([1, 2, 3, 4], current_assay_id_present=True, release_row=[1, 1, 2, 3])
    now = records([4, 1, 3], operator=["", ">=", ""], value=["25", "26", "25"])
    projected = pd.DataFrame(
        {
            "iedb_assay_id": ["1", "1", "2", "3", "4"],
            "iedb_reference_id": ["10", "10", "10", "11", "10"],
            "source": ["iedb", "cedar", "cedar", "iedb", "iedb"],
            "peptide_matches_2023": True,
        }
    )
    rows, candidates = classify(old, now, projected)
    assert candidates.empty
    assert rows.n_bundle_observations.tolist() == [2, 1, 1, 1]
    assert rows.disposition.tolist() == [
        "same_id",
        "same_id_cedar_only",
        "reference_conflict",
        "same_id",
    ]
    assert rows.in_current_iedb_export.tolist() == [True, False, True, True]
    assert rows.iloc[0].measurement_inequality_2023 == ""
    assert rows.iloc[0].measurement_inequality_current == ">="
    assert rows.iloc[0].changed_fields == "measurement_inequality;quantitative_measurement"
    assert pd.isna(rows.iloc[1].measurement_inequality_current)
    with pytest.raises(ValueError, match="coverage"):
        classify(old, now, projected.iloc[:-1])

    now.loc[now.iedb_assay_id.eq("4"), "peptide"] = "changed"
    projected.loc[1, "peptide_matches_2023"] = False
    conflicts, _ = classify(old, now, projected)
    assert conflicts.loc[[0, 3], "disposition"].tolist() == ["peptide_conflict"] * 2
    assert conflicts.iloc[3].changed_fields == "peptide"
    assert conflicts.iloc[0].n_bundle_observations == 2


def test_mirrors_keep_original_urls_and_other_namespaces_cannot_claim_an_id(tmp_path):
    old = records([1, 2, 3, 4, 5])
    sources = records([1, 2, 3, 4, 5]).assign(
        source=["cedar", "iedb", "iedb", "other", "cedar"],
        assay_iri=[
            "https://cedar.org/assay/1/",
            "https://iedb.org/reference/2",
            "https://invalid.example/assay/3",
            "http://www.iedb.org/assay/4",
            "http://www.iedb.org/assay/5",
        ],
        provenance_id=["a", "b", "c", "d", "e"],
        quantitative_value=25.0,
    )
    sources.loc[4, "peptide"] = "updated"
    sources.to_parquet(tmp_path / "binding.parquet", index=False)
    sources.iloc[:0].to_parquet(tmp_path / "other_assays.parquet", index=False)
    sources.iloc[:0].assign(
        sample_id="s",
        condition_id="",
        condition_status="",
        mhc_restriction="",
        is_monoallelic=False,
        is_predicted_restriction=False,
    ).to_parquet(tmp_path / "mhc_ligand_ms_observations.parquet", index=False)
    pd.DataFrame({"sample_id": ["s"]}).to_parquet(tmp_path / "samples.parquet")
    pd.DataFrame({"original_pmid": ["1"], "peptide": ["item"]}).to_parquet(
        tmp_path / "presentation_pool.parquet"
    )
    summary = _current_evidence(tmp_path, old, tmp_path)
    assert summary["n_mirror_only_assays"] == 2
    assert summary["n_labels_without_current_id"] == 3
    assert summary["n_pool_rows_without_same_study_peptide"] == 1
    assert pd.read_parquet(tmp_path / "study_candidates.parquet").empty
    projected = pd.read_parquet(tmp_path / "iedb_observations.parquet")
    assert projected.iedb_assay_id.tolist() == ["1", "5"]
    assert projected.assay_iri.tolist() == sources.assay_iri.iloc[[0, 4]].tolist()
    assert projected.source.eq("cedar").all()
    assert projected.peptide_matches_2023.tolist() == [True, False]
    assert projected.reference_matches_2023.all()
    assert projected.provenance_id.tolist() == ["a", "e"]


@pytest.mark.parametrize("arrow", [True, False])
def test_reference_and_candidate_context_are_review_only(arrow):
    old = records(
        [1, 2, 3],
        pmid=["8", "", ""],
        assay_method=["mass spectrometry", "measurement", "measurement"],
        peptide=["x", "item", "other"],
    )
    now = records(
        [1, 4, 5, 6],
        pmid=["8", "", "", ""],
        assay_method=["mass spectrometry", "measurement", "measurement", "measurement"],
        peptide=["x", "item", "item", "other"],
        cell_name=["", "", "b", ""],
        operator=["", "=", "", ""],
    )
    now.loc[3, "iedb_reference_id"] = "11"
    if arrow:
        old = old.convert_dtypes(dtype_backend="numpy_nullable")
        now = now.convert_dtypes(dtype_backend="pyarrow")
    rows, review = classify(old, now)
    assert rows.disposition.tolist() == ["excluded_from_ms", "unresolved", "unresolved"]
    assert rows.n_candidate_assays.tolist() == [0, 2, 0]
    assert rows.documented_assay_id.isna().all()
    assert rows.iedb_assay_id_current.isna().tolist() == [False, True, True]
    assert review.iedb_assay_id_current.tolist() == ["4", "5"]
    assert review.relationship.eq("candidate_only").all()
    assert review.changed_fields.tolist() == ["measurement_inequality", "cell_name"]
    assert rows.iloc[0].evidence.endswith("pmid=8")


def test_validate_cited_pair_without_granting_same_identity():
    old = records([1])
    now = records([2], value="50")
    cited = {
        "retired_2023_assay_id": "1",
        "retained_live_assay_id": "2",
        "iedb_reference_id": 10,
        "pmid": None,
        "peptide": "item",
        "allele": "HLA-A*02:01",
        "retired_2023_value_nm": 25,
        "retained_live_value_nm": 50,
        "disposition": "documented",
    }
    rows, review = classify(old, now, ledger=[cited])
    assert rows.iloc[0].documented_assay_id == "2"
    assert pd.isna(rows.iloc[0].iedb_assay_id_current)
    assert rows.iloc[0].n_bundle_observations == 0
    assert review.iloc[0].relationship == "documented"
    assert review.iloc[0].value_comparison == "revised_magnitude"
    assert review.iloc[0].quantitative_measurement == "25"
    assert review.iloc[0].quantitative_measurement_current == "50"
    for key, value in {
        "quantitative_measurement": "51",
        "measurement_inequality": "=",
        "measurement_units": "other",
        "assay_method": "other",
        "culture_condition": "other",
        "source_tissue": "other",
        "pmid": "7",
    }.items():
        changed = now.assign(**{key: value})
        rows, review = classify(old, changed, ledger=[cited])
        assert rows.iloc[0].disposition == "unresolved"
        assert review.iloc[0].relationship == "candidate_only"


def test_decimal_grid_is_not_a_general_numeric_tolerance():
    before = ["14276600", "100000", "100000", "10", "1.0", "0", "", "25", "bad", "1e-8"]
    after = [
        "14276649.3",
        "100000.5",
        "100000.50001",
        "10.1",
        "1",
        "0.000001",
        "",
        "25",
        "2",
        "1.000001e-8",
    ]
    rows = pd.DataFrame(
        {
            "quantitative_measurement": before,
            "quantitative_measurement_current": after,
            "measurement_units_2023": "nM",
            "measurement_units_current": "nM",
        }
    )
    rows.loc[7, "measurement_units_current"] = "other"
    assert lineage.compare_values(rows).tolist() == [
        "precision_compatible",
        "precision_tie",
        "revised_magnitude",
        "revised_magnitude",
        "same_value",
        "revised_magnitude",
        "no_numeric_value",
        "changed_units",
        "unparseable",
        "precision_compatible",
    ]


def test_source_reader_preserves_logical_rows_and_validates_ids(tmp_path):
    historical = records([1, 2])
    current = records(
        [1, 2], operator=["", "<="], value=["5.100", "2"], assay_comments=["two\nlines", ""]
    )
    header = [""] * 112
    header[:2] = ["Assay ID", "Reference"]
    header[107] = "MHC Restriction"
    names = [""] * 112
    names[94:97] = ["Qualitative Measurement", "Measurement Inequality", "Quantitative measurement"]
    names[-1] = "Class"
    data = [header, names]
    for row in current.to_dict("records"):
        fields = [""] * 112
        for i, k in _IEDB_FIELDS.items():
            fields[111 if i == 110 else i] = row[k]
        fields[110] = "evidence"
        fields[111] = "I"
        data.append(fields)
    path = tmp_path / "source.csv"
    pd.DataFrame(data).to_csv(path, index=False, header=False)
    result = lineage._read_current(path, historical, _IEDB_FIELDS)
    assert result.mhc_class.tolist() == ["I", "I"]
    assert result.measurement_inequality.tolist() == ["", "<="]
    assert result.quantitative_measurement.tolist() == ["5.100", "2"]
    assert result.source_row.tolist() == [1, 2]
    pd.DataFrame([*data, data[-1]]).to_csv(path, index=False, header=False)
    with pytest.raises(ValueError, match="unique"):
        lineage._read_current(path, historical, _IEDB_FIELDS)
