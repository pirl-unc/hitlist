"""The material in the source and the restriction are independent (#1403)."""

import csv
import hashlib

import pandas as pd
import pytest

from hitlist import observations
from hitlist.builder import _SCAN_DICTIONARY_COLUMNS, _drop_short_mhc2_rows
from hitlist.export import _apply_training_defaults
from hitlist.provenance import ContributorCollector
from hitlist.related_objects import project_contributor_materials
from hitlist.scanner import scan, scan_partitioned_tables
from tests.test_provenance import _row
from tests.test_scanner import _write_tiny_iedb_csv

LINEAR = "Linear peptide"
CHEMICAL = "Non-peptidic"
MULTICHAIN = "Discontinuous peptide on multi chain"


@pytest.mark.parametrize("epitope_first", [False, True])
def test_epitope_type_by_section_and_contributor(tmp_path, epitope_first):
    path = tmp_path / "iedb.csv"
    _write_tiny_iedb_csv(path, [])
    with path.open(newline="") as fh:
        groups, fields = list(csv.reader(fh))
    sections = ["Epitope", "Related Object"]
    if not epitope_first:
        sections.reverse()
    groups += sections + ["Epitope"] * 3 + ["Assay"]
    fields += ["Object Type"] * 2 + ["IRI", "Reference Name", "Comments", "PDB ID"]
    cases = [
        (LINEAR, "SLYNTVATL", "linear_peptide"),
        (LINEAR, "LQPFPQPQLPY + DEAM(Q8)", "linear_peptide"),
        (CHEMICAL, "SLYNTVATL", "non_peptidic"),
        (CHEMICAL, "ION + OX(M1)", "non_peptidic"),
        (MULTICHAIN, "SLYNTVATL", "discontinuous_peptide"),
        ("New label", "not a sequence!", "unknown"),
        ("", "SLYNTVATL", "unknown"),
    ]
    rows = []
    for restriction in ("HLA-A*02:01", "human-CD1d"):
        for i, (label, name, _) in enumerate(cases):
            row = _row(f"http://iedb.org/assay/{len(rows) + 1}")
            row[5], row[19] = name, restriction
            types = {"Epitope": label, "Related Object": LINEAR if label == CHEMICAL else CHEMICAL}
            row += [types[section] for section in sections]
            # A missing link cannot veto a source type. A link cannot supply one.
            row += ["" if i == 2 else "urn:CHEBI_1", "loaded form", "partial density", "1GZP"]
            rows.append(row)
    with path.open("w", newline="") as fh:
        csv.writer(fh).writerows([groups, fields, *rows])
    dest = tmp_path / "contributors.parquet"
    with ContributorCollector(scratch_dir=tmp_path, min_free_bytes=0) as collector:
        frame = scan(iedb_path=path, mhc_species=None, provenance=collector, classify_source=True)
        collector.write([frame], dest)
    tables = scan_partitioned_tables(
        "iedb", path, dictionary_columns=_SCAN_DICTIONARY_COLUMNS, chunk_size=3
    )
    arrow = tables[0].to_pandas()
    contributors = pd.read_parquet(dest).sort_values("source_row")
    projected = project_contributor_materials(contributors)
    recovered = project_contributor_materials(
        contributors, source_csv=path, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    pd.testing.assert_frame_equal(projected, recovered)
    for data in (frame, arrow, recovered):
        assert (
            data.epitope_object_type_raw.astype("string").fillna("").tolist()
            == [c[0] for c in cases] * 2
        )
        assert data.epitope_name_raw.tolist() == [c[1] for c in cases] * 2
        assert data.ligand_type.tolist() == [c[2] for c in cases] * 2
        assert data.related_object_type.iloc[2] == LINEAR
        assert pd.isna(data.epitope_object_iri.iloc[2])
        assert data.epitope_object_iri.iloc[3] == "urn:CHEBI_1"
        assert data.epitope_reference_name.eq("loaded form").all()
        assert data.epitope_comments.eq("partial density").all()
        assert data.pdb_id.eq("1GZP").all()
    for data in (frame, arrow):
        assert data.is_non_peptide_restriction.tolist() == [False] * 7 + [True] * 7
        assert (
            data.is_non_peptide_ligand.tolist()
            == [False, False, True, True, False, False, False] + [True] * 7
        )
        assert data.has_ptm.tolist() == [False, True, False, False, False, False, False] * 2
        assert data.peptide.iloc[1] == "LQPFPQPQLPY"
        assert data.peptide.iloc[3] == cases[3][1]
    assert scan(iedb_path=path, mhc_species=None, peptides={"ION"}).empty


@pytest.mark.parametrize(
    "name,method",
    [
        ("observations", "mass spectrometry"),
        ("binding", "cellular MHC/direct/fluorescence"),
        ("other_assays", "x-ray crystallography"),
    ],
)
def test_ligand_filters_and_stale_flags(tmp_path, monkeypatch, name, method):
    path = tmp_path / (name + ".parquet")
    monkeypatch.setattr(observations, name + "_path", lambda: path)
    load = getattr(observations, "load_" + name)
    data = pd.DataFrame(
        {
            "assay_iri": list("abcdef"),
            "peptide": "SLYNTVATL",
            "assay_method": method,
            "qualitative_measurement": "Positive",
            "mhc_restriction": ["HLA-A*02:01"] * 5 + ["human-MR1"],
            "epitope_object_type_raw": [LINEAR, CHEMICAL, MULTICHAIN, None, "future type", LINEAR],
            "ligand_type": "linear_peptide",
            "is_non_peptide_ligand": [True, False, False, False, False, False],
            "is_non_peptide_restriction": False,
        }
    )
    data.to_parquet(path, index=False)
    assert load(columns=["assay_iri"]).assay_iri.tolist() == list("acde")
    assert load(
        columns=["assay_iri"], ligand_type=["unknown", "linear_peptide"]
    ).assay_iri.tolist() == list("ade")
    assert load(columns=["assay_iri"], ligand_type="non_peptidic").empty
    assert load(
        columns=["assay_iri", "peptide"], length_min=7, exclude_non_peptide_ligand=False
    ).assay_iri.tolist() == list("adef")
    flags = ["ligand_type", "is_non_peptide_restriction", "is_non_peptide_ligand"]
    actual = load(columns=flags, exclude_non_peptide_ligand=False)
    assert list(actual.columns) == flags
    assert actual.is_non_peptide_restriction.tolist() == [False] * 5 + [True]
    assert actual.is_non_peptide_ligand.tolist() == [False, True, False, False, False, True]
    assert actual.ligand_type.tolist() == [
        "linear_peptide",
        "non_peptidic",
        "discontinuous_peptide",
        "unknown",
        "unknown",
        "linear_peptide",
    ]
    assert (
        _apply_training_defaults(data).is_non_peptide_ligand.tolist()
        == actual.is_non_peptide_ligand.tolist()
    )
    with pytest.raises(ValueError, match="ligand_type"):
        load(ligand_type="peptide-ish")
    data.drop(columns=["epitope_object_type_raw", "mhc_restriction"]).assign(
        ligand_type=actual.ligand_type, is_non_peptide_ligand=actual.is_non_peptide_ligand
    ).to_parquet(path, index=False)
    assert load(columns=["assay_iri"]).assay_iri.tolist() == list("acde")
    data.drop(columns=["epitope_object_type_raw", *flags]).to_parquet(path, index=False)
    assert (
        load(columns=["ligand_type"], exclude_non_peptide_ligand=False).ligand_type.tolist()
        == ["unknown"] * 6
    )
    assert load(columns=["ligand_type"], peptide="ABSENT", exclude_non_peptide_ligand=False).empty
    assert load(ligand_type="unknown", columns=["assay_iri"]).assay_iri.tolist() == list("abcde")


def test_short_class_ii_rule_applies_only_to_possible_sequences(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "mhc_class": "II",
            "peptide": "SHORT",
            "epitope_object_type_raw": [LINEAR, CHEMICAL, MULTICHAIN, None],
        }
    )
    # Legacy binding index without the new field, including a flag-only projection.
    path = tmp_path / "binding.parquet"
    frame.assign(
        assay_method="cellular MHC/direct/fluorescence", qualitative_measurement="Positive"
    ).to_parquet(path, index=False)
    monkeypatch.setattr(observations, "binding_path", lambda: path)
    flag = "is_short_class_ii_binding"
    projected = observations.load_binding(columns=[flag], exclude_non_peptide_ligand=False)
    assert projected[flag].tolist() == [True, False, False, True]
    assert _drop_short_mhc2_rows(frame, "MS observations").epitope_object_type_raw.tolist() == [
        CHEMICAL,
        MULTICHAIN,
    ]
