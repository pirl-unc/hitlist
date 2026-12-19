"""Reconcile legacy labels without lending their encodings to the source."""

import pandas as pd
import pyarrow as pa
import pytest

from hitlist import mhcflurry_sources as audit


def test_historical_matching_preserves_evidence_and_never_rounds(tmp_path):
    rows = []
    for i, (method, unit, sign, value, call) in enumerate(
        [
            ("binding", "nM", "", "25", "Positive"),
            ("binding", "nM", "=", "25", "Positive"),
            ("binding", "nM", ">=", "5000", "Negative"),
            ("binding", "nM", "=", "25.000000001", "Positive"),
            ("binding", "", "", "", "Positive-Low"),
            ("mass spec", "", "", "", "Negative"),
        ]
    ):
        raw = [""] * 111
        raw[0], raw[5], raw[11] = f"http://www.iedb.org/assay/{i + 1}", "A First; B Last", "item"
        raw[90], raw[92], raw[94:97] = method, unit, [call, sign, value]
        raw[106], raw[107], raw[110] = "as supplied", "allele", "I"
        rows.append(raw)
    path = tmp_path / "data.csv"
    pd.DataFrame([["header"] * 111, ["header"] * 111, *rows]).to_csv(
        path, header=False, index=False
    )
    labels = pd.DataFrame(
        {
            "release_row": [1, 2, 3, 4, 5],
            "origin": "iedb",
            "original_allele": "allele",
            "peptide": "item",
            "legacy_sign": ["=", ">", "<", ">", "<"],
            "legacy_kind": ["affinity"] * 3 + ["mass_spec", "affinity"],
            "legacy_source": ["Last - binding"] * 3 + ["Last - mass spec", "Last - binding"],
            "legacy_type": ["quantitative"] * 2 + ["qualitative"] * 2 + ["quantitative"],
            "legacy_value": ["25", "5000", "5000", "100", "25"],
        }
    )
    links = audit._historical_iedb(path, labels)
    assert links.source_row.tolist() == [1, 2, 3, 5, 6]
    assert links.measurement_inequality.tolist() == ["", "=", ">=", "", ""]
    assert links.quantitative_measurement.tolist() == ["25", "25", "5000", "", ""]
    assert links.culture_condition.eq("as supplied").all()
    assert audit._inventory(labels, links).n_source_records.tolist() == [2, 1, 1, 1, 0]
    current = pd.DataFrame(
        {
            "assay_iri": ["https://cedar.org/assay/1/", "https://iedb.org/assay/3"],
            "source": ["cedar", "iedb"],
            "reference_iri": "https://www.iedb.org/reference/1",
            "quantitative_measurement": ["30", "5000"],
            "measurement_inequality": ["", ">="],
            "measurement_units": "nM",
            "quantitative_value": [30, 5000],
            "normalized_inequality": ["<", ">="],
            "operator_review_status": ["reviewed", ""],
        }
    )
    audit.add_provider_ids(links)
    audit.add_provider_ids(current)
    compared = audit._numeric_comparison(links, current)
    assert compared.value_comparison.tolist() == ["revised_magnitude", "same_value"]
    assert compared.value_changed.tolist() == [True, False]
    assert not compared.raw_sign_changed.any()
    assert compared.normalized_inequality.tolist() == ["<", ">="]


def test_processing_controls_replicates_and_ambiguous_origins():
    pool = pd.DataFrame(
        {
            "pool_row": [1, 2, 3, 4],
            "sample_id": ["a", "a", "b", "a"],
            "hla": "allele",
            "peptide": "item",
            "format": ["MONOALLELIC"] * 3 + ["MULTIALLELIC"],
        }
    )
    rows = pd.DataFrame(
        {
            "sample_id": ["a", "a", "a", "c"],
            "peptide": "item",
            "hla": "allele",
            "release_row": [1, 2, 3, 4],
            "hit": ["1", "0", "1", "1"],
        }
    )
    links = audit._processing_links(rows, pool)
    assert links.pool_row.tolist() == [1, 2, 1, 2]
    inventory = audit._inventory(rows, links)
    assert inventory.source_resolution.tolist() == [
        "multiple_candidates",
        "generated_control",
        "multiple_candidates",
        "unresolved",
    ]


def test_dictionary_projection_roundtrip_and_checksum(tmp_path):
    path = tmp_path / "candidate.parquet"
    data = pa.table({"method": pa.array(["test", "test", None]).dictionary_encode()})
    audit._write(data.to_pandas(types_mapper=pd.ArrowDtype), path)
    assert pd.read_parquet(path).method.isna().tolist() == [False, False, True]
    audit._verify(path, audit._digest(path))
    with pytest.raises(ValueError, match="checksum"):
        audit._verify(path, "0" * 64)


def test_measurement_index_counts_source_links_without_collapsing_labels(tmp_path):
    import json

    (tmp_path / "summary.json").write_text(
        json.dumps({"source_manifest_sha256": audit._digest(audit._MANIFEST)})
    )

    def table(name, **data):
        audit._write(pd.DataFrame(data), tmp_path / f"{name}.parquet")

    table(
        "affinity",
        release_row=[1, 2, 3, 4],
        origin=["iedb", "systemhc-atlas", "kim2014", "additional_ms"],
        label_basis=["numeric_source", "ms_encoding", "numeric_source", "ms_encoding"],
        n_source_records=[2, 2, 1, 2],
    )
    table(
        "iedb_2023",
        release_row=[1, 1],
        source_row=[1, 2],
        assay_iri=["A", "B"],
        quantitative_measurement=["10", "10"],
        measurement_inequality=["", "="],
    )
    table("kim2014", release_row=[3], source_row=[1], meas=["1"])
    table(
        "systemhc_atlas",
        release_row=[2, 2],
        source_row=[1, 2],
        SampleID=["a", "b"],
        is_synthetic_library=[False, True],
    )
    table("presentation_pool", pool_row=[1, 2], sample_id=["A", "A"])
    table("additional_ms", release_row=[4, 4], pool_row=[1, 2])
    for variant in ("no_flank", "with_flanks"):
        table(f"processing_{variant}", release_row=[1, 2], n_source_records=[2, 0])
        table(f"processing_{variant}_links", release_row=[1, 1], pool_row=[1, 2])
    out = tmp_path / "index"
    stats = audit.write_measurement_index(tmp_path, out)
    assert stats["n_source_links"] == 11
    assert stats["n_source_records"] == 7
    assert stats["n_repeated_links"] == 4
    assert stats["n_labels_with_identical_recorded_fields"] == 1
    links = pd.read_parquet(out / "measurement_links.parquet")
    assert len(links) == 11 and links.is_synthetic_library.sum() == 1
    assert links.loc[links.source_table.eq("presentation_pool"), "n_measurement_rows"].eq(3).all()
    assert links.measurement_duplicate_status.ne("duplicate").sum() == 7
    for row in links.itertuples():
        first = links.iloc[row.measurement_representative_row - 1]
        assert (first.source_table, first.source_row) == (row.source_table, row.source_row)
    review = pd.read_parquet(out / "candidate_review.parquet").set_index("release_row")
    assert review.differing_fields.to_dict() == {
        1: "measurement_inequality",
        2: "SampleID;is_synthetic_library",
        4: "",
    }
    table("processing_no_flank_links", release_row=[1], pool_row=[1])
    with pytest.raises(ValueError, match="Inconsistent source counts"):
        audit.write_measurement_index(tmp_path, tmp_path / "bad")
