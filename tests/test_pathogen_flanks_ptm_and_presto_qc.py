# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for pathogen protein sequences, flank_status, PTM/contaminant provenance,
and the zero-drop Presto-readiness QC audit."""

from __future__ import annotations

import json
import types

import pandas as pd
import pytest

from hitlist import bundle_tables, host_flanks, qc
from hitlist.cli import main as cli_main
from hitlist.mhc_genotypes import annotate_allele_bag_quality
from hitlist.peptide_modifications import (
    CONTAMINANT_BASIS_VALUES,
    PTM_CATEGORY_VALUES,
    annotate_ptm_and_contaminant_provenance,
    classify_contaminant_basis,
    classify_ptm_category,
)


def test_mapped_host_sequences_includes_pathogen_proteomes_by_default():
    index = types.SimpleNamespace(proteins={"P0DTC2": "MFVFLVLLPLVSSQCVNLT"})
    rows = pd.DataFrame(
        [{"peptide": "MFVFLVLLP", "proteome": "SARS-CoV-2", "protein_id": "P0DTC2", "position": 0}]
    )

    records = host_flanks.mapped_host_sequences(
        "Severe acute respiratory syndrome coronavirus 2", rows, index
    )
    assert len(records) == 1
    assert records[0][0] == "Severe acute respiratory syndrome coronavirus 2"
    assert records[0][1] == "P0DTC2"
    assert records[0][2] == "MFVFLVLLPLVSSQCVNLT"
    assert len(records[0][3]) == 64

    # Opt-out retains vertebrate-host-only filtering.
    assert (
        host_flanks.mapped_host_sequences(
            "Severe acute respiratory syndrome coronavirus 2",
            rows,
            index,
            include_non_host=False,
        )
        == []
    )


def test_load_host_protein_context_supports_pathogen_and_emits_flank_status(tmp_path):
    seq = "MABCDEFGHIK"
    short_seq = "FULLPEP"
    index = types.SimpleNamespace(proteins={"VP1": seq, "VP2": short_seq})
    proteome_name = "Influenza A virus"
    rows = pd.DataFrame(
        [
            {
                "peptide": "MABC",
                "proteome": proteome_name,
                "protein_id": "VP1",
                "position": 0,
                "n_flank": "",
                "c_flank": "DEFGH",
            },
            {
                "peptide": "CDEF",
                "proteome": proteome_name,
                "protein_id": "VP1",
                "position": 3,
                "n_flank": "MAB",
                "c_flank": "GHIK",
            },
            {
                "peptide": "GHIK",
                "proteome": proteome_name,
                "protein_id": "VP1",
                "position": 7,
                "n_flank": "BCDEF",
                "c_flank": "",
            },
            {
                "peptide": "FULLPEP",
                "proteome": proteome_name,
                "protein_id": "VP2",
                "position": 0,
                "n_flank": "",
                "c_flank": "",
            },
            {
                "peptide": "ABCD",
                "proteome": proteome_name,
                "protein_id": "VP1",
                "position": 0,
                "n_flank": "",
                "c_flank": "",
            },
        ]
    )
    primary = host_flanks.build_primary_flanks_table(rows)
    primary.to_parquet(tmp_path / "primary_flanks.parquet")
    proteins = pd.DataFrame(
        host_flanks.mapped_host_sequences(proteome_name, rows, index),
        columns=host_flanks.HOST_PROTEIN_COLUMNS,
    )
    proteins.to_parquet(tmp_path / host_flanks.HOST_PROTEIN_FILE)
    pd.DataFrame({"proteome_id": [proteome_name]}).to_parquet(tmp_path / "proteomes.parquet")

    ctx = host_flanks.load_host_protein_context(
        ["MABC", "CDEF", "GHIK", "FULLPEP", "ABCD", "UNMAPPED"],
        proteome_id=proteome_name,
        bundle=tmp_path,
    ).set_index("peptide")

    assert ctx.loc["MABC", "flank_status"] == "mapped_n_terminus"
    assert ctx.loc["CDEF", "flank_status"] == "mapped_internal"
    assert ctx.loc["GHIK", "flank_status"] == "mapped_c_terminus"
    assert ctx.loc["FULLPEP", "flank_status"] == "mapped_both_termini"
    assert ctx.loc["ABCD", "flank_status"] == "coordinate_mismatch"
    assert ctx.loc["UNMAPPED", "flank_status"] == "unmapped_proteome_available"

    # Querying a proteome absent from proteomes.parquet marks unmapped_proteome_unavailable.
    missing_ctx = host_flanks.load_host_protein_context(
        ["UNMAPPED"], proteome_id="Ebola virus", bundle=tmp_path
    ).set_index("peptide")
    assert missing_ctx.loc["UNMAPPED", "flank_status"] == "unmapped_proteome_unavailable"

    with pytest.raises(ValueError, match="non-empty"):
        host_flanks.load_host_protein_context(["MABC"], proteome_id="", bundle=tmp_path)


def test_attach_host_flanks_emits_explicit_flank_status_and_is_idempotent():
    obs = pd.DataFrame(
        {
            "peptide": ["INTERNAA", "NTERMAA", "CTERMAA", "BOTHTERM", "MISSAVAIL", "MISSUNAVAIL"],
            "source_organism": [
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Unregistered phage",
            ],
            "mhc_species": ["Homo sapiens"] * 6,
        }
    )
    pf = pd.DataFrame(
        {
            "peptide": ["INTERNAA", "NTERMAA", "CTERMAA", "BOTHTERM"],
            "proteome_id": ["Homo sapiens"] * 4,
            "protein_id": ["ENSP1", "ENSP2", "ENSP3", "ENSP4"],
            "gene_name": ["G1", "G2", "G3", "G4"],
            "n_flank": ["AAAAA", "", "CCCCC", ""],
            "c_flank": ["BBBBB", "DDDDD", "", ""],
            "n_mappings": [1, 1, 1, 1],
        }
    )

    attached = host_flanks.attach_host_flanks(obs, primary_flanks=pf)
    assert list(attached["flank_status"]) == [
        "mapped_internal",
        "mapped_n_terminus",
        "mapped_c_terminus",
        "mapped_both_termini",
        "unmapped_proteome_available",
        "unmapped_proteome_unavailable",
    ]
    assert list(attached["flank_mapped"]) == [True, True, True, True, False, False]
    assert list(attached["has_flank"]) == [True, True, True, False, False, False]

    # Calling attach_host_flanks twice preserves exact columns and values.
    attached_again = host_flanks.attach_host_flanks(attached, primary_flanks=pf)
    assert list(attached_again["flank_status"]) == list(attached["flank_status"])

    # Empty input retains flank_status column.
    empty_out = host_flanks.attach_host_flanks(obs.iloc[:0], primary_flanks=pf)
    assert "flank_status" in empty_out.columns
    assert len(empty_out) == 0


def test_ptm_category_and_contaminant_basis_classification():
    assert classify_ptm_category(False) == "none"
    assert classify_ptm_category(pd.NA) == "unknown"
    assert classify_ptm_category(None) == "unknown"
    assert classify_ptm_category(True, "OX:M3") == "oxidation"
    assert classify_ptm_category(True, "DEAM:Q8") == "deamidation"
    assert classify_ptm_category(True, "PHOS:S4") == "phosphorylation"
    assert classify_ptm_category(True, "OX:M3;DEAM:Q8") == "multiple"
    assert classify_ptm_category(True, "HYL:K5") == "other_ptm"
    assert classify_ptm_category(True, "", "Phosphorylation(S2)") == "phosphorylation"
    assert classify_ptm_category(pd.NA, "CITR:R1") == "citrullination"

    assert classify_contaminant_basis(False) == "none"
    assert classify_contaminant_basis(pd.NA) == "none"
    assert (
        classify_contaminant_basis(
            True, source="supplement", supplementary_file="gomez_zepeda_2024_jy.csv"
        )
        == "predictor_unassigned_supplementary"
    )
    assert (
        classify_contaminant_basis(True, source="iedb", supplementary_file="")
        == "other_flagged_contaminant"
    )

    obs = pd.DataFrame(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL", "NLVPMVATV", "ELAGIGILTV", "KLQCVDLHV"],
            "has_ptm": pd.Series([False, pd.NA, True, True, False], dtype="boolean"),
            "peptide_modifications": ["", "", "OX:M5", "OX:M1;PHOS:S2", ""],
            "peptide_modifications_raw": ["", "", "", "", ""],
            "is_potential_contaminant": [False, False, False, True, True],
            "source": ["iedb", "iedb", "cedar", "supplement", "iedb"],
            "supplementary_file": ["", "", "", "gomez_zepeda_2024_jy.csv", ""],
        }
    )
    annotated = annotate_ptm_and_contaminant_provenance(obs)
    assert set(annotated["ptm_category"].cat.categories) == set(PTM_CATEGORY_VALUES)
    assert set(annotated["contaminant_basis"].cat.categories) == set(CONTAMINANT_BASIS_VALUES)
    assert list(annotated["ptm_category"]) == [
        "none",
        "unknown",
        "oxidation",
        "multiple",
        "none",
    ]
    assert list(annotated["contaminant_basis"]) == [
        "none",
        "none",
        "none",
        "predictor_unassigned_supplementary",
        "other_flagged_contaminant",
    ]


def test_samples_table_summarizes_ptm_and_contaminant_counts():
    obs = pd.DataFrame(
        {
            "pmid": pd.Series([12345678] * 4, dtype="Int64"),
            "source": ["supplement"] * 4,
            "mhc_class": ["I"] * 4,
            "mhc_species": ["Homo sapiens"] * 4,
            "mhc_allele_set": ["HLA-A*02:01"] * 4,
            "cell_line_name": ["JY"] * 4,
            "cell_type": [""] * 4,
            "source_tissue": ["Blood"] * 4,
            "disease": ["healthy"] * 4,
            "attributed_sample_label": [""] * 4,
            "peptide": ["GILGFVFTL", "NLVPMVATV", "ELAGIGILTV", "KLQCVDLHV"],
            "has_ptm": pd.Series([False, pd.NA, True, False], dtype="boolean"),
            "peptide_modifications": ["", "", "OX:M5", ""],
            "is_potential_contaminant": [False, False, True, True],
            "supplementary_file": ["gomez_zepeda_2024_jy.csv"] * 4,
        }
    )
    obs = annotate_ptm_and_contaminant_provenance(obs)
    samples = bundle_tables.build_samples_table(obs)
    assert len(samples) == 1
    assert int(samples.loc[0, "n_rows"]) == 4
    assert int(samples.loc[0, "n_ptm_rows"]) == 1
    assert int(samples.loc[0, "n_ptm_unknown_rows"]) == 1
    assert int(samples.loc[0, "n_contaminant_flagged_rows"]) == 2


def test_presto_readiness_audit_and_cli(tmp_path, capsys, monkeypatch):
    obs = pd.DataFrame(
        {
            "pmid": pd.Series([11111111, 11111111, 22222222], dtype="Int64"),
            "source": ["iedb", "supplement", "cedar"],
            "mhc_class": ["I", "I", "II"],
            "mhc_species": ["Homo sapiens"] * 3,
            "mhc_allele_set": ["HLA-A*02:01", "HLA-A*02:01;HLA-B*07:02", ""],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "HLA class II"],
            "mhc_allele_provenance": ["assay_restriction", "curated_sample_typing", ""],
            "restriction_evidence": ["Direct", "Predicted", ""],
            "cell_line_name": ["JY", "JY", ""],
            "cell_type": ["", "", ""],
            "source_tissue": ["Blood", "Blood", "Lung"],
            "disease": ["healthy", "healthy", "cancer"],
            "attributed_sample_label": ["", "", ""],
            "peptide": ["GILGFVFTL", "NLVPMVATV", "PKYVKQNTLKLAT"],
            "has_ptm": pd.Series([False, pd.NA, True], dtype="boolean"),
            "peptide_modifications": ["", "", "DEAM:Q6"],
            "is_potential_contaminant": [False, True, False],
            "supplementary_file": ["", "gomez_zepeda_2024_jy.csv", ""],
        }
    )
    obs = annotate_allele_bag_quality(obs)
    obs = annotate_ptm_and_contaminant_provenance(obs)
    obs["sample_id"] = bundle_tables.compute_sample_ids(obs)
    samples = bundle_tables.build_samples_table(obs)

    other = pd.DataFrame(
        {
            "peptide": ["NEGPEPTID", "XRAYPEPAA"],
            "is_ms_observation": [False, False],
            "ms_outcome_status": ["negative", ""],
            "qualitative_measurement": ["Negative", "Positive"],
            "assay_group": ["ligand presentation", "x-ray crystallography"],
        }
    )
    proteomes = pd.DataFrame(
        {"proteome_id": ["Homo sapiens", "Severe acute respiratory syndrome coronavirus 2"]}
    )
    host_proteins = pd.DataFrame(
        {
            "proteome_id": ["Homo sapiens", "Severe acute respiratory syndrome coronavirus 2"],
            "protein_id": ["ENSP1", "P0DTC2"],
            "sequence": ["MGILGFVFTL", "MPKYVKQNTLKLAT"],
            "sequence_sha256": ["a" * 64, "b" * 64],
        }
    )
    primary_flanks = pd.DataFrame(
        {
            "peptide": ["GILGFVFTL", "PKYVKQNTLKLAT"],
            "proteome_id": ["Homo sapiens", "Severe acute respiratory syndrome coronavirus 2"],
            "n_flank": ["M", "M"],
            "c_flank": ["", ""],
            "protein_id": ["ENSP1", "P0DTC2"],
            "gene_name": ["M1", "S"],
            "gene_id": ["", ""],
            "transcript_id": ["", ""],
            "is_canonical_transcript": [True, False],
            "position": [1, 1],
            "n_mappings": [1, 1],
        }
    )

    from hitlist.dataset import MS_LIGAND_FILE

    obs.to_parquet(tmp_path / MS_LIGAND_FILE, index=False)
    samples.to_parquet(tmp_path / "samples.parquet", index=False)
    other.to_parquet(tmp_path / "other_assays.parquet", index=False)
    proteomes.to_parquet(tmp_path / "proteomes.parquet", index=False)
    host_proteins.to_parquet(tmp_path / host_flanks.HOST_PROTEIN_FILE, index=False)
    primary_flanks.to_parquet(tmp_path / "primary_flanks.parquet", index=False)

    audit = qc.presto_readiness_audit(bundle=tmp_path)
    assert audit["invariants"]["all_passed"] is True
    assert audit["n_ms_rows"] == 3
    assert audit["by_ptm_category"] == {"none": 1, "unknown": 1, "deamidation": 1}
    assert audit["by_contaminant_basis"] == {
        "none": 2,
        "predictor_unassigned_supplementary": 1,
    }
    assert audit["other_assays"]["n_measured_negative_ms_rows"] == 1
    assert audit["other_assays"]["n_positive_non_ms_rows"] == 1
    assert audit["other_assays"]["n_leaked_positive_ms_rows"] == 0
    assert audit["proteomes"]["n_vertebrate_host_reference_proteins"] == 1
    assert audit["proteomes"]["n_non_host_reference_proteins"] == 1

    import sys

    # CLI JSON mode
    monkeypatch.setattr(
        sys, "argv", ["hitlist", "qc", "presto-readiness", "--bundle", str(tmp_path), "--json"]
    )
    cli_main()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["invariants"]["all_passed"] is True
    assert parsed["n_ms_rows"] == 3

    # CLI CSV mode
    monkeypatch.setattr(
        sys, "argv", ["hitlist", "qc", "presto-readiness", "--bundle", str(tmp_path)]
    )
    cli_main()
    csv_out = capsys.readouterr().out
    assert "section,metric,value,fraction_of_ms_rows" in csv_out
    assert "invariants,all_passed,True" in csv_out

    # Leaked positive MS row in other_assays.parquet must fail invariants.
    leaked_other = pd.concat(
        [
            other,
            pd.DataFrame(
                {
                    "peptide": ["LEAKEDPEP"],
                    "is_ms_observation": [True],
                    "ms_outcome_status": ["positive"],
                    "qualitative_measurement": ["Positive"],
                    "assay_group": ["ligand presentation"],
                }
            ),
        ],
        ignore_index=True,
    )
    leaked_other.to_parquet(tmp_path / "other_assays.parquet", index=False)
    bad_audit = qc.presto_readiness_audit(bundle=tmp_path)
    assert bad_audit["invariants"]["all_passed"] is False
    assert bad_audit["invariants"]["checks"]["zero_leaked_positive_ms_in_other_assays"] is False
