"""Distinct material and peptide counts in source and training dimensions (#1544)."""

import pandas as pd
import pytest

from hitlist.bundle_tables import AlleleStatsAccumulator, build_alleles_table, load_alleles
from hitlist.parquet_io import atomic_write_parquet

LINEAR = "Linear peptide"
CHEMICAL = "Non-peptidic"
DISCONTINUOUS = "Discontinuous peptide on multi chain"
A11 = "HLA-A*11:01"


def _frame(rows):
    frame = pd.DataFrame(rows, columns=["mhc_restriction", "peptide", "epitope_object_type_raw"])
    frame["epitope_object_type_raw"] = frame.epitope_object_type_raw.astype("category")
    frame["pmid"] = range(1, len(rows) + 1)
    return frame


def test_counts_by_type_preserve_the_union_and_chemical_only_alleles(tmp_path):
    binding = _frame(
        [
            ("human-MR1", "SLYNTVATL", CHEMICAL),
            ("human-MR1", "SLYNTVATL", CHEMICAL),
            (A11, "SAME", CHEMICAL),
            (A11, "SAME", LINEAR),
            (A11, " SAME ", None),
            (A11, "SAME", DISCONTINUOUS),
            (A11, "SPLIT", DISCONTINUOUS),
            (A11, "MODIFIED", LINEAR),
            (A11, "OTHER", "unrecognized type"),
            (A11, " ", LINEAR),
        ]
    )
    binding["is_non_peptide_ligand"] = False
    binding["has_ptm"] = binding.peptide.eq("MODIFIED")
    other = _frame(
        [
            ("mouse-CD1d", "compound", CHEMICAL),
            ("mouse-CD1d", "peptide one", LINEAR),
            ("mouse-CD1d", "peptide two", LINEAR),
        ]
    )
    other["is_non_peptide_ligand"] = True
    alleles = build_alleles_table(binding=binding, other=other)
    atomic_write_parquet(alleles, tmp_path / "alleles.parquet")
    loaded = load_alleles(bundle=tmp_path).set_index("allele")
    assert loaded.loc["human-MR1", "n_binding_peptides"] == 0
    assert loaded.loc["human-MR1", "n_binding_non_peptidic_materials"] == 1
    assert loaded.loc["human-MR1", "n_studies"] == 2
    assert loaded.loc["mouse-CD1d", "n_other_assay_materials"] == 3
    assert loaded.loc["mouse-CD1d", "n_other_assay_peptides"] == 2
    assert loaded.loc["mouse-CD1d", "n_other_assay_linear_peptides"] == 2
    counts = loaded.loc[A11]
    assert counts.n_binding_materials == 4
    assert counts.n_binding_peptides == 3
    assert counts.n_binding_linear_peptides == 2
    assert counts.n_binding_unknown_materials == 2
    assert counts.n_binding_discontinuous_peptides == 2
    assert counts.n_binding_non_peptidic_materials == 1
    assert counts.n_studies == 7

    # Distinct names are a union across chunks, affinity and stability.
    acc = AlleleStatsAccumulator()
    for mode, frame in (
        ("binding", binding.iloc[::2]),
        ("stability", binding.iloc[1::2]),
        ("other", other),
    ):
        acc.update(frame, mode=mode)
    streamed = acc.to_dataframe().set_index("allele")
    columns = [k for k in loaded if k.startswith("n_") and k != "n_studies"]
    pd.testing.assert_frame_equal(streamed[columns], loaded[columns])


def test_each_ms_pool_contributes_once_per_allele_and_mode():
    ms = pd.DataFrame(
        {
            "mhc_allele_set": [
                A11,
                A11,
                f"{A11};HLA-B*07:02",
                f"{A11};HLA-A*01:01",
                "A*11:01",
                "",
                "",
            ],
            "mhc_restriction": [""] * 5 + ["human-MR1", "HLA-A*11"],
            "peptide": ["X", "X", "X", "X", "Y", "X", "Z"],
            "ligand_type": [
                "linear_peptide",
                "non_peptidic",
                "non_peptidic",
                "unknown",
                "discontinuous_peptide",
                "non_peptidic",
                "unknown",
            ],
            "is_monoallelic": [False, True, False, False, True, True, True],
        }
    )
    indexed = build_alleles_table(ms).set_index("allele")
    a = indexed.loc[A11]
    assert a.n_ms_monoallelic_materials == 2
    assert a.n_ms_monoallelic_peptides == 1
    assert a.n_ms_monoallelic_discontinuous_peptides == 1
    assert a.n_ms_monoallelic_non_peptidic_materials == 1
    assert a.n_ms_multiallelic_materials == a.n_ms_multiallelic_peptides == 1
    assert a.n_ms_multiallelic_non_peptidic_materials == a.n_ms_multiallelic_unknown_materials == 1
    assert indexed.loc["HLA-A*11", "n_ms_monoallelic_unknown_materials"] == 1
    assert indexed.loc["HLA-B*07:02", "n_ms_multiallelic_peptides"] == 0
    assert indexed.loc["human-MR1", "n_ms_multiallelic_non_peptidic_materials"] == 1
    acc = AlleleStatsAccumulator()
    for i in (1, 0):
        acc.update(ms.iloc[i::2], mode="ms")
    pd.testing.assert_frame_equal(acc.to_dataframe().set_index("allele")[indexed.columns], indexed)


def test_training_inheritance_preserves_types_and_zero_counts():
    base = build_alleles_table(
        other=_frame(
            [
                ("human-MR1", "lipid", CHEMICAL),
                (A11, "linear", LINEAR),
                (A11, "another", LINEAR),
                ("mouse-CD1d", "unknown", None),
            ]
        )
    )
    acc = AlleleStatsAccumulator()
    acc.update(_frame([("human-MR1", "x", LINEAR)]), mode="binding")
    # Explicit other-assay input takes precedence even when its peptide count is zero.
    acc.update(_frame([(A11, "not contiguous", DISCONTINUOUS)]), mode="other")
    filtered = acc.to_dataframe(base).set_index("allele")
    assert set(filtered.index) == {"human-MR1", A11}
    assert filtered.loc[A11, "n_other_assay_peptides"] == 0
    assert filtered.loc[A11, "n_other_assay_materials"] == 1
    assert filtered.loc[A11, "n_other_assay_discontinuous_peptides"] == 1
    assert filtered.loc["human-MR1", "n_other_assay_non_peptidic_materials"] == 1
    assert filtered.loc["human-MR1", "n_other_assay_peptides"] == 0
    full = acc.to_dataframe(base, preserve_unseen_base=True).set_index("allele")
    assert full.loc["mouse-CD1d", "n_other_assay_unknown_materials"] == 1
    legacy = base[["allele", "n_other_assay_peptides", "n_studies"]]
    older = (
        AlleleStatsAccumulator().to_dataframe(legacy, preserve_unseen_base=True).set_index("allele")
    )
    assert older.loc[A11, "n_other_assay_unknown_materials"] == 2
    assert older.loc[A11, "n_other_assay_materials"] == 2
    assert older.loc[A11, "n_other_assay_linear_peptides"] == 0


@pytest.mark.parametrize("training", [False, True])
def test_empty_allele_dimensions_keep_numeric_count_columns(training):
    df = AlleleStatsAccumulator().to_dataframe() if training else build_alleles_table()
    assert df.empty
    assert "n_binding_unknown_materials" in df
    assert all(dtype == "int64" for dtype in df.filter(regex="^n_").dtypes)
