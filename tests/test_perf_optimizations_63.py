"""Equivalence and regression tests for #63 build & export performance optimizations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hitlist.export import (
    _observation_eligible_samples,
    _run_curated_sample_attribution,
    _run_curated_sample_attribution_via_patterns,
    generate_ms_samples_table,
)
from hitlist.mhc_genotypes import annotate_allele_set_quality, recover_bundle_allele_sets
from hitlist.proteome import ProteomeIndex, _PackedIndex, _resolve_ensembl_gtf_path


def test_resolve_ensembl_gtf_path_handles_lazy_db_population(tmp_path: Path):
    gtf = tmp_path / "Homo_sapiens.GRCh38.112.gtf.gz"
    gtf.write_bytes(b"fake-gtf")

    class _FakeDB:
        def __init__(self, path: Path) -> None:
            self.gtf_path = str(path)
            self.local_db_path = str(path.with_suffix(".db"))

    class _LazyEnsembl:
        def __init__(self) -> None:
            self._gtf_path = None
            self._db_obj: _FakeDB | None = None

        @property
        def gtf_path(self):
            return self._gtf_path

        @property
        def db(self):
            if self._db_obj is None:
                self._db_obj = _FakeDB(gtf)
                self._gtf_path = str(gtf)
            return self._db_obj

    lazy = _LazyEnsembl()
    assert lazy.gtf_path is None
    assert _resolve_ensembl_gtf_path(lazy) == gtf


def test_resolve_ensembl_gtf_path_returns_none_for_synthetic_fakes():
    class _MinimalFake:
        pass

    assert _resolve_ensembl_gtf_path(_MinimalFake()) is None


def test_packed_batch_map_peptides_matches_legacy_dict_index():
    proteins = {
        "ENSP0001": "MAAAAGILGFVFTLKKKKKSLYNTVATLGGGGG",
        "ENSP0002": "QQQQQGILGFVFTLRRRRRSLYNTVATLEEEEE",
        "ENSP0003": "MVVVVVVVV",
    }
    meta = {
        "ENSP0001": {
            "gene_name": "G1",
            "gene_id": "ENSG1",
            "gene_biotype": "protein_coding",
            "transcript_id": "ENST1",
            "is_canonical_transcript": True,
        },
        "ENSP0002": {
            "gene_name": "G2",
            "gene_id": "ENSG2",
            "gene_biotype": "protein_coding",
            "transcript_id": "ENST2",
            "is_canonical_transcript": False,
        },
        "ENSP0003": {
            "gene_name": "G3",
            "gene_id": "ENSG3",
            "gene_biotype": "protein_coding",
            "transcript_id": "ENST3",
            "is_canonical_transcript": True,
        },
    }
    packed_idx = ProteomeIndex._build(proteins, meta, lengths=(7,), verbose=False)
    assert isinstance(packed_idx.index, _PackedIndex)

    # Build an equivalent legacy dict index to compare against the batch path.
    prot_ids = list(proteins.keys())
    prot_to_idx = {pid: i for i, pid in enumerate(prot_ids)}
    legacy_idx = ProteomeIndex._build_legacy(
        proteins, meta, lengths=(7,), verbose=False, protein_ids=prot_ids, prot_to_idx=prot_to_idx
    )

    queries = [
        "GILGFVFTL",
        "SLYNTVATL",
        "GILGFVFTLKKKKK",  # longer than seed (class II style)
        "VVVVVVV",
        "SHORT",  # below seed length
        "ZZZZZZZ",  # out-of-alphabet
        "GILGFVF\u00e9",  # non-ASCII
        "AAAAAAA",  # absent
    ]
    df_packed = (
        packed_idx.map_peptides(queries, flank=5, verbose=False)
        .sort_values(["peptide", "protein_id", "position"])
        .reset_index(drop=True)
    )
    df_legacy = (
        legacy_idx.map_peptides(queries, flank=5, verbose=False)
        .sort_values(["peptide", "protein_id", "position"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(df_packed, df_legacy)


def test_pattern_attribution_matches_direct_attribution():
    samples = _observation_eligible_samples(generate_ms_samples_table())
    # Pick a mix of curated studies: single-arm, multi-arm, and uncurated PMIDs.
    rows = pd.DataFrame(
        {
            "peptide": [
                "SLYNTVATL",
                "GILGFVFTL",
                "NLVPMVATV",
                "KLVVVGAVGV",
                "YLDWLGVPL",
                "ALWGPDPAAA",
            ],
            "pmid": pd.array(
                [31844290, 31844290, 27412690, 27412690, 99999999, pd.NA], dtype="Int64"
            ),
            "submission_id": pd.Categorical(["", "", "", "", "", ""]),
            "mhc_class": pd.Categorical(["I", "I", "I", "I", "I", "II"]),
            "mhc_restriction": pd.Categorical(
                [
                    "HLA-A*02:01",
                    "HLA-A*02:01",
                    "HLA-A*02:01",
                    "HLA-B*07:02",
                    "HLA-A*02:01",
                    "HLA-DRB1*04:01",
                ]
            ),
            "restriction_evidence": pd.Categorical(["monoallelic", "monoallelic", "", "", "", ""]),
            "cell_name": pd.Categorical(["B721.221", "B721.221", "U87", "U87", "HeLa", ""]),
            "source_tissue": pd.Categorical(["", "", "brain", "brain", "", ""]),
            "antigen_processing_comments": pd.Categorical(["", "", "", "", "", ""]),
            "assay_comments": pd.Categorical(
                [
                    "",
                    "",
                    "The epitope was eluted from untreated cells.",
                    "The epitope was eluted from untreated cells. The epitope was eluted from Decitabine-treated cells.",
                    "",
                    "",
                ]
            ),
            "attributed_sample_label": pd.Categorical(["", "", "", "", "", ""]),
        }
    )
    present_pmids = pd.to_numeric(rows["pmid"], errors="coerce").dropna().unique()
    sub_samples = samples[samples["pmid"].isin(present_pmids)]

    direct = rows.copy()
    a1, s1, cp1, v1 = _run_curated_sample_attribution(direct, samples=sub_samples)
    via_pat, a2, s2, cp2, v2 = _run_curated_sample_attribution_via_patterns(
        rows.copy(), samples=sub_samples
    )

    assert cp1 == cp2
    assert len(a1) == len(a2)
    assert len(s1) == len(s2)
    pd.testing.assert_series_equal(v1, v2)
    assert list(direct.columns) == list(via_pat.columns)
    for col in direct.columns:
        pd.testing.assert_series_equal(
            direct[col].astype("string").fillna(""),
            via_pat[col].astype("string").fillna(""),
            check_names=True,
        )


def test_genotype_recovery_and_quality_categorical_matches_string():
    base = pd.DataFrame(
        {
            "mhc_class": ["I", "I", "II", "I"],
            "mhc_species": ["Homo sapiens", "Homo sapiens", "Mus musculus", "Homo sapiens"],
            "mhc_restriction": ["HLA class I", "HLA-A*02:01", "H2-AA*b/AB*b", "HLA-A*02:01"],
            "mhc_allele_set": ["", "HLA-A*02:01", "H2-AA*b/AB*b", "HLA-A*02:01"],
            "mhc_allele_provenance": ["unmatched", "exact", "exact", "exact"],
            "mhc_allele_set_size": [0, 1, 1, 1],
            "host_mhc_types": ["HLA-A*02:01;HLA-B*07:02", "", "", ""],
            "cell_line_name": ["", "K562", "", ""],
            "cell_name": ["", "", "", ""],
            "host": ["Homo sapiens", "Homo sapiens", "C57BL/6", "Homo sapiens"],
            "attributed_sample_label": ["", "", "", ""],
            "restriction_evidence": ["", "experimental", "experimental", "predicted"],
            "mhc_restriction_evidence_code": ["", "", "", ""],
            "is_monoallelic": [False, False, False, False],
            "serotypes": ["", "HLA-A2", "", "HLA-A2"],
        }
    )
    cat_df = base.copy()
    for col in base.columns:
        if base[col].dtype == object or str(base[col].dtype) == "string":
            cat_df[col] = pd.Categorical(base[col])

    res_str = annotate_allele_set_quality(recover_bundle_allele_sets(base))
    res_cat = annotate_allele_set_quality(recover_bundle_allele_sets(cat_df))

    for col in (
        "mhc_allele_set",
        "mhc_allele_provenance",
        "mhc_allele_set_size",
        "mhc_locus_set",
        "mhc_typing_resolution",
        "mhc_allele_set_completeness",
        "allele_pairing_status",
        "is_predicted_restriction",
    ):
        pd.testing.assert_series_equal(
            res_str[col].astype("string").fillna(""),
            res_cat[col].astype("string").fillna(""),
            check_names=True,
        )
