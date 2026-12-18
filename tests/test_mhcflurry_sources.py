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
        raw[0], raw[5], raw[11] = str(i), "A First; B Last", "item"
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
            "assay_iri": ["0", "2"],
            "measurement_inequality": ["", ">="],
            "measurement_units": "nM",
            "quantitative_value": [30, 5000],
            "normalized_inequality": ["<", ">="],
            "operator_review_status": ["reviewed", ""],
        }
    )
    compared = audit._numeric_comparison(links, current)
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
