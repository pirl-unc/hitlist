"""Regression tests for the v24 data-type audit (#1892, #1893)."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.binding_assay_context import review_binding_units
from hitlist.line_expression import load_expression_source_metadata
from hitlist.mhc_genotypes import lookup_cell_line_genotype
from hitlist.release import FORMAT_NAME, HitlistRelease, exclude_training_pairs
from hitlist.release.collate import _write_expression_table


def test_independently_reported_chains_are_never_paired():
    counts = {
        "HCT 116": 2,
        "HEK293T": 1,
        "Jurkat": 1,
        "MCF-7": 3,
        "MDA-MB-231": 3,
        "PANC-1": 1,
        "RPMI-8226": 2,
        "SK-MEL-2": 4,
        "SK-MEL-28": 1,
        "SW620": 4,
    }
    observed = {}
    for name, count in counts.items():
        match = lookup_cell_line_genotype(name, mhc_class="II", include_null_hosts=True)
        strict = lookup_cell_line_genotype(
            name, mhc_class="II", include_null_hosts=True, require_paired_class_ii=True
        )
        assert match and strict
        assert match.class_ii_pairing_gaps == strict.class_ii_pairing_gaps
        assert len(match.class_ii_pairing_gaps) == count
        assert match.paired_alleles == strict.alleles
        assert set(match.alleles) == set(strict.alleles) | set(match.unpaired_class_ii_alleles)
        for gap in match.class_ii_pairing_gaps:
            assert gap.beta_chain in match.unpaired_class_ii_alleles
            assert gap.evidence_reference
            assert not any(gap.beta_chain.removeprefix("HLA-") in a for a in strict.alleles)
            if gap.unphased_alpha_chains:
                assert all(
                    a.startswith(gap.required_alpha_locus + "*") for a in gap.unphased_alpha_chains
                )
                observed[name] = observed.get(name, 0) + 1
    assert observed == {"MCF-7": 1, "MDA-MB-231": 3, "RPMI-8226": 2, "SW620": 2}


def _reader(root: Path, **tables: pa.Table) -> HitlistRelease:
    files = {}
    for key, table in tables.items():
        name = key + ".parquet"
        files[name] = {}
        pq.write_table(table, root / name)
    (root / "manifest.json").write_text(json.dumps({"format": FORMAT_NAME, "files": files}))
    return HitlistRelease(root)


def test_strict_monoallelic_observations_and_exact_endpoints(tmp_path):
    sample = {
        "sample_id": 7,
        "mhc_ids": [1],
        "mhc_class": "I",
        "mhc_resolution_status": "resolved",
        "is_monoallelic": True,
        "ms_scope": "mhc_elution",
        "split": "train",
        "has_predicted_restriction": False,
        "mhc_allele_set_completeness": "complete",
    }
    samples = pa.Table.from_pylist(
        [
            sample,
            dict(sample, sample_id=9, mhc_ids=[]),
            dict(sample, sample_id=11, mhc_ids=[1, 2]),
            dict(sample, sample_id=12, mhc_ids=[3]),
            dict(sample, sample_id=13, split="validation"),
        ]
    )
    mhc = pa.table({"mhc_id": [1, 2, 3], "mhc_class": ["I"] * 3, "is_mutant": [False, False, True]})
    common = {
        "sample_id": 7,
        "mhc_ids": None,
        "peptide": "PEPTIDEK",
        "peptide_proforma": "PEPTIDEK",
        "source_record_id": "row",
        "is_below_lod": False,
    }
    ms = dict(
        common,
        ms_id_evidence="msms_direct",
        ms_confidence_tier="strict_le_1pct",
        is_primary_precursor=True,
        detected=True,
        is_potential_contaminant=False,
        is_predicted_restriction=False,
        eligibility_status="admitted",
    )
    variants = [
        {},
        {"eligibility_status": "excluded_batch_per_author_legend"},
        {"eligibility_status": "differential_summary"},
        {"is_potential_contaminant": True},
        {"detected": False},
        {"is_predicted_restriction": True},
        {"is_below_lod": True},
        {"is_primary_precursor": False},
        {"mhc_ids": [2]},
        {"sample_id": 9},
        {"sample_id": 11},
        {"sample_id": 12},
        {"sample_id": 13},
        {"peptide": "PEPTIDEX"},
    ]
    elution = pa.Table.from_pylist([dict(ms, obs_id=i, **v) for i, v in enumerate(variants)])
    measurement = dict(
        common,
        endpoint="ic50",
        unit="nM",
        value=10.0,
        unit_review_status="verified",
        measurement_relation="exact",
    )
    changes = [
        {},
        {"measurement_relation": "lower_bound"},
        {"measurement_relation": "unreported"},
        {"unit": "uM"},
        {"mhc_ids": [1, 2]},
        {"unit_review_status": "unit_prefix_unverified"},
        {"value": float("inf")},
        {"endpoint": "t_half", "unit": "hours", "value": 0.0},
        {"endpoint": "t_half", "unit": "hours"},
        {"endpoint": "tm", "unit": "celsius"},
        {"sample_id": 9},
        {"sample_id": 11, "mhc_ids": [2]},
        {"sample_id": 12},
        {"value": None},
        {
            "endpoint": "t_half",
            "unit": "hours",
            "unit_review_status": "unit_suspect_hours_as_minutes",
        },
    ]
    assays = pa.Table.from_pylist([dict(measurement, obs_id=i, **v) for i, v in enumerate(changes)])
    rel = _reader(tmp_path, samples=samples, mhc=mhc, mhc_ms_peptides=elution, pmhc_assays=assays)
    assert rel.strict_monoallelic_ms()["obs_id"].to_pylist() == [0]
    assert rel.strict_monoallelic_ms(splits=["validation"])["obs_id"].to_pylist() == [12]
    assert rel.strict_monoallelic_ms(mhc_classes=["II"]).num_rows == 0
    assert rel.exact_pmhc_assays("ic50")["mhc_id"].to_pylist() == [1, 2]
    assert rel.exact_pmhc_assays("t_half")["obs_id"].to_pylist() == [8]
    assert rel.exact_pmhc_assays("tm")["obs_id"].to_pylist() == [9]
    assert rel.exact_pmhc_assays("kd").num_rows == 0
    with pytest.raises(ValueError, match="Expected"):
        rel.exact_pmhc_assays("t_half_association")


def test_percentages_are_filtered_without_clipping_or_changing_other_scales(tmp_path):
    rows = pa.table(
        {
            "unit": [
                "percent_trimmed",
                "percent_cd69_positive",
                "percent",
                "peak_area",
                "percent",
                "percent",
            ],
            "value": [101.0, -0.5, 0.0, 195.0, 100.0, None],
        }
    )
    rel = _reader(tmp_path, processing_assays=rows, receptor_assays=rows)
    for read in (rel.processing_assays, rel.receptor_assays):
        assert read().num_rows == 6
        kept = read(columns=["value"], finite_in_range_only=True)
        assert kept.to_pydict() == {"value": [0.0, 195.0, 100.0]}


def test_normalized_abundance_keeps_scale_and_value(tmp_path):
    raw = {
        "granularity": "protein",
        "source": "CCLE_Nusinow_2020",
        "cell_line_name": "A549",
        "uniprot_acc": "P001",
        "gene_symbol": "GENE",
        "log2_intensity": None,
        "abundance_log2_normalized": -1.25,
    }
    pq.write_table(
        pa.Table.from_pylist(
            [
                raw,
                dict(raw, uniprot_acc="P002", abundance_log2_normalized=0.0),
                dict(
                    raw,
                    source="Bekker-Jensen_2017",
                    log2_intensity=22.0,
                    abundance_log2_normalized=None,
                ),
            ]
        ),
        tmp_path / "bulk_proteomics.parquet",
    )
    path = tmp_path / "out.parquet"
    _write_expression_table(tmp_path, path)
    expr = pq.read_table(path)
    assert expr["value"].to_pylist() == [-1.25, 0.0, 22.0]
    assert expr["protein_log2_intensity"].to_pylist() == [None, None, 22.0]
    samples = pa.table(
        {
            "sample_id": [0],
            "expression_profile_id": [""],
            "bulk_protein_profile_id": [expr["expression_profile_id"][0].as_py()],
        }
    )
    assert (
        load_expression_source_metadata()["CCLE_Nusinow_2020"]["quantity_type"]
        == expr["quantity_type"][0].as_py()
    )
    proteins = pa.table(
        {
            "protein_id": [0],
            "canonical_accession": ["P001"],
            "gene_id": [""],
            "gene_name": ["GENE"],
            "transcript_id": [""],
        }
    )
    mappings = pa.table({"peptide": ["PEPTIDEK"], "protein_id": [0]})
    rel = _reader(
        tmp_path, expression=expr, samples=samples, proteins=proteins, peptide_mappings=mappings
    )
    features = rel.peptide_expression_features(
        sample_ids=[0], peptides=["PEPTIDEK"], bulk_protein_source_id="CCLE_Nusinow_2020"
    )
    assert features["protein_abundance_log2_normalized"].to_pylist() == [-1.25]
    assert features["protein_log2_intensity"].null_count == 1
    result = rel.sample_protein_abundance()
    assert result["protein_abundance_log2_normalized"].to_pylist() == [-1.25, 0.0, None]
    assert result["protein_abundance"].null_count == 3
    assert result["protein_log2_intensity"].to_pylist() == [None, None, 22.0]


def test_scale_review_is_scoped_to_five_assays():
    ids = [16072613, 16072614, 16072615, 16072637, 16072658, 16072616]
    rows = pd.DataFrame(
        {
            "source": "iedb",
            "reference_iri": "http://www.iedb.org/reference/1039348",
            "assay_iri": [f"http://www.iedb.org/assay/{i}" for i in ids],
            "response_measured": "dissociation constant KD (~IC50)",
            "measurement_units": "nM",
            "quantitative_value": [8e8, 6e9, 9e8, 1e9, 2e9, 30.0],
        }
    )
    review = review_binding_units(rows)
    assert review.unit_qc_flag.tolist() == ["unit_prefix_unverified"] * 5 + [""]
    assert review.quantitative_value.tolist() == rows.quantitative_value.tolist()


def test_exclude_training_pairs_retains_other_molecules_and_order():
    train = pa.table({"mhc_id": [4, 4], "peptide": ["PEPTIDEK", "PEPTIDEK"]})
    validation = pa.table(
        {
            "mhc_id": [4, 3, 4],
            "peptide": ["PEPTIDEK", "PEPTIDEK", "PEPTIDEL"],
            "peptide_proforma": ["PEPTIDEK[Acetyl]", "PEPTIDEK", "PEPTIDEL"],
        }
    )
    assert exclude_training_pairs(validation, train).equals(validation.slice(1))
    assert exclude_training_pairs(validation, train.slice(0, 0)).equals(validation)
    with pytest.raises(ValueError, match="integer mhc_id"):
        exclude_training_pairs(validation, pa.table({"mhc_id": [None], "peptide": ["PEPTIDEK"]}))
