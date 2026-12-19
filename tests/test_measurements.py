"""Source identities count records without inferring experimental independence."""

import pandas as pd
import pytest

from hitlist.measurements import annotate_measurement_duplicates, deduplicate_measurements


def observation(assay="https://www.iedb.org/assay/5", **fields):
    return dict(
        assay_iri=assay,
        measurement_inequality=">",
        quantitative_value=10,
        measurement_units="nM",
        **fields,
    )


def test_verified_copies_with_duplicate_indices_and_unknown_identity():
    df = pd.DataFrame(
        [
            observation(provenance_id="first", source="iedb"),
            observation("http://cedar.org/assay/5/", provenance_id="second", source="cedar"),
            observation("http://www.iedb.org/assay/6"),
            observation("https://www.iedb.org/reference/5"),
            observation("https://www.iedb.org/reference/5"),
            observation(""),
            observation(None),
        ],
        index=[7, 7, 2, 2, 1, 0, 0],
    )
    before = df.copy()
    rows = annotate_measurement_duplicates(df)
    assert rows.measurement_duplicate_status.tolist() == [
        "representative",
        "duplicate",
        "unique",
        *(["unidentified"] * 4),
    ]
    assert rows.measurement_representative_row.tolist() == [1, 1, 3, 4, 5, 6, 7]
    assert rows.n_measurement_rows.tolist() == [2, 2, 1, 1, 1, 1, 1]
    assert rows.verified_measurement_id.iloc[:2].tolist() == ["iedb:assay:5"] * 2
    pd.testing.assert_frame_equal(rows[df.columns], before)
    pd.testing.assert_frame_equal(df, before)
    view = deduplicate_measurements(df)
    pd.testing.assert_frame_equal(view, df.iloc[[0, 2, 3, 4, 5, 6]])
    pd.testing.assert_frame_equal(view, deduplicate_measurements(view))
    # Filtering a previously annotated view must pick a new representative.
    pd.testing.assert_frame_equal(deduplicate_measurements(rows.iloc[1:]), df.iloc[1:])
    pd.testing.assert_frame_equal(deduplicate_measurements(df.iloc[:0]), df.iloc[:0])


@pytest.mark.parametrize(
    "field,change",
    [
        ("measurement_inequality", ">="),
        ("measurement_inequality", ""),
        ("measurement_inequality", "="),
        ("measurement_inequality", "<"),
        ("raw_measurement_inequality", None),
        ("quantitative_value", 10.000000001),
        ("measurement_units", "µM"),
        ("measurement_relation", "interval"),
        ("measurement_kind", "kd"),
        ("measurement_type", "qualitative"),
        ("assay_method", "other"),
        ("condition_id", "other"),
        ("lod_value", 2.0),
        ("lloq_unit", "µM"),
        ("limit_scope", "study"),
        ("culture_condition", "other"),
        ("replicate_id", "different"),
        ("run_id", "different"),
        ("sample_id", "other"),
        ("peptide_modifications", "other"),
        ("split_partition", "test"),
    ],
)
def test_entire_group_withheld_on_any_disagreement(field, change):
    first = observation()
    first.setdefault(field, "original" if not isinstance(change, float) else 1.0)
    df = pd.DataFrame([first, first, {**first, field: change}])
    audit = annotate_measurement_duplicates(df)
    assert audit.measurement_duplicate_status.eq("conflict").all()
    assert audit.verified_measurement_id.isna().all()
    assert audit.measurement_representative_row.tolist() == [1, 2, 3]
    pd.testing.assert_frame_equal(deduplicate_measurements(df), df)


def test_review_requires_evidence_and_cannot_override_facts():
    first = observation(pmid=1)
    second = observation("https://www.iedb.org/assay/6", pmid=2)
    df = pd.DataFrame([first, second])
    assert len(deduplicate_measurements(df)) == 2
    df["reviewed_measurement_id"] = "ledger:one"
    with pytest.raises(ValueError, match="evidence"):
        deduplicate_measurements(df)
    df["reviewed_measurement_evidence"] = ["table link", "reprint link"]
    assert deduplicate_measurements(df).pmid.tolist() == [1]
    df.loc[1, "measurement_inequality"] = ">="
    assert len(deduplicate_measurements(df)) == 2


def test_pinned_rows_and_generated_controls():
    df = pd.DataFrame(
        {
            "source_sha256": ["a" * 64] * 3 + ["b" * 64, "", "", "a" * 64, "a" * 64],
            "source_row": [1, 1, 2, 1, 1, 1, 1, 1],
            "release_row": range(1, 9),
            "source_resolution": ["unique_candidate"] * 6 + ["generated_control", "unresolved"],
        }
    )
    assert deduplicate_measurements(df).release_row.tolist() == [1, 3, 4, 5, 6, 7, 8]
    df["pinned_source_verified"] = False
    assert len(deduplicate_measurements(df)) == len(df)


def test_ambiguous_file_locator_and_uncited_reference_are_not_identity():
    df = pd.DataFrame(
        {
            "source_sha256": ["a" * 64] * 2,
            "source_record_id": ["table", "table"],
            "source_row": [1, 2],
            "provenance_id": ["same", "same"],
        }
    )
    assert annotate_measurement_duplicates(df).measurement_duplicate_status.eq("conflict").all()
    assert len(deduplicate_measurements(df.drop(columns=["source_sha256"]))) == 2
