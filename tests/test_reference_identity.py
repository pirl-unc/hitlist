import pyarrow.parquet as pq
import pytest

from hitlist.v2.proteome_mapper import (
    ProteinRecord,
    ProteomeSourceSpec,
    build_deduplicated_proteins,
)
from tests.test_export_integrity import export


def test_sequence_links_are_stable_across_groups_and_permutations(tmp_path):
    rows = [
        {"substrate_uniprot": " X ", "substrate_sequence": "AAAA", "measurement_value": 1.0},
        {"substrate_uniprot": "X", "substrate_sequence": "BBBB", "measurement_value": 2.0},
        {"substrate_sequence": " CCCC ", "measurement_value": 3.0},
        {"substrate_sequence": "AAAA", "substrate_uniprot": "X", "measurement_value": 4.0},
        {"substrate_id": "other", "substrate_sequence": "DDDD", "measurement_value": 5.0},
        {"substrate_id": "external", "measurement_value": 6.0},
    ]
    expected = {1.0: "AAAA", 2.0: "BBBB", 3.0: "CCCC", 4.0: "AAAA", 5.0: "DDDD"}
    previous = None
    for records, size in [(rows, 1), (rows[::-1], 6)]:
        out = export(tmp_path, "processing_assays", records, group_size=size)
        refs = pq.read_table(out / "proteomes.parquet").to_pylist()
        assert len(refs) == 4
        lookup = {(r["proteome_id"], r["protein_id"]): r["sequence"] for r in refs}
        if previous is not None:
            assert previous == lookup
        previous = lookup
        obs = pq.read_table(out / "observations/antigen_processing.parquet").to_pylist()
        assert len(obs) == 6
        for row in obs:
            key = row["proteome_id"], row["source_protein"]
            if row["value"] == 6:
                assert key == ("", "external")
            else:
                assert lookup[key] == expected[row["value"]]
    with pytest.raises(ValueError, match="Ambiguous substrate"):
        export(tmp_path, "processing_assays", [*rows, {"substrate_uniprot": "X"}])


def test_representative_metadata_stays_together():
    a = ProteinRecord("P1", "AAAAAAA", gene_id="G1", transcript_id="T1")
    b = ProteinRecord(
        "P2",
        "AAAAAAA",
        gene_id="G2",
        gene_name="gene2",
        gene_biotype="type2",
        transcript_id="T2",
        is_canonical_transcript=True,
    )
    sources = [
        ProteomeSourceSpec("first", "sp", "records", records=(a,), is_default_background=False),
        ProteomeSourceSpec("second", "sp", "records", records=(b,), priority=1),
    ]
    for order in (sources, sources[::-1]):
        (row,) = build_deduplicated_proteins(order).to_pylist()
        assert (row["canonical_accession"], row["gene_id"], row["transcript_id"]) == (
            "P1",
            "G1",
            "T1",
        )
        assert row["transcript_ids"] == ["T1", "T2"]
        assert row["gene_name"] == row["gene_biotype"] == ""
        assert row["is_canonical_transcript"] is False
        assert row["source_releases"] == ["first", "second"]
        assert row["is_default_background"]
