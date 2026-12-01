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

"""Tests for #1029 (find_mutant_ligands I/L, package=, mhc_class=, vital organs),
#1030 (verify_package, clear_package_cache, attach_genes, modalities), and
#1031 (epitope_mutation_raw, species axes, missing organ column guards)."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from hitlist import mutant_ligands as ml
from hitlist.aggregate import attribute_peptides, summarize_peptide_attribution
from hitlist.mhc_evidence import NATIVE_FIELDS, write_mhc_evidence_package
from hitlist.observations import (
    _verified_package,
    clear_package_cache,
    load_all_evidence,
    load_binding,
    load_observations,
    verify_package,
)
from hitlist.proteome import ProteomeIndex
from hitlist.provenance import CONTRIBUTOR_COLUMNS, file_digest


def _native_row(row_id, **updates):
    row = dict.fromkeys(NATIVE_FIELDS, "")
    row.update(
        {
            "provenance_id": row_id,
            "source": "iedb",
            "assay_iri": f"http://www.iedb.org/assay/{row_id}",
            "pmid": 1001,
            "peptide": "ACDEYGHIK",
            "mhc_class": "I",
            "mhc_species": "Homo sapiens",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_allele_provenance": "exact",
            "mhc_allele_set": "HLA-A*02:01",
            "restriction_evidence": "experimental",
            "has_ptm": False,
            "is_monoallelic": True,
            "is_non_peptide_ligand": False,
            "is_potential_contaminant": False,
            "is_ms_observation": True,
            "is_binding_assay": False,
            "assay_modality": "ms",
            "assay_modality_source": "assay_method",
            "ms_outcome_status": "positive_result",
            "assay_method": "cellular MHC/mass spectrometry",
            "response_measured": "ligand presentation",
            "qualitative_measurement": "Positive",
            "quantitative_value": None,
            "src_cancer": False,
            "src_ex_vivo": False,
            "src_cell_line": False,
            "src_healthy_tissue": False,
            "src_healthy_thymus": False,
            "src_healthy_reproductive": False,
            "src_healthy_reproductive_female": False,
            "src_healthy_reproductive_male": False,
        }
    )
    row.update(updates)
    return row


def _make_verified_package(tmp_path):
    """Build a real verified v2 MHC evidence package with MS, binding, other, mappings, and proteomes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src_dir = tmp_path / "src_bundle"
    src_dir.mkdir()
    fasta = src_dir / "human.fasta"
    fasta.write_text(">ENSP00001 GN=PRAME\nMACDEFGHIKLM\n", encoding="utf-8")
    fasta_sha = hashlib.sha256(fasta.read_bytes()).hexdigest()

    ms_rows = [
        _native_row(
            "ms-1",
            peptide="ACDEYGHIK",
            pmid=1001,
            src_cancer=True,
            src_ex_vivo=True,
            source_tissue="Melanoma",
        ),
        _native_row(
            "ms-2",
            peptide="ACDEYGHIK",
            pmid=1002,
            source="cedar",
            is_monoallelic=False,
            src_cancer=True,
            src_cell_line=True,
            source_tissue="Melanoma",
        ),
        _native_row(
            "ms-3",
            peptide="ACDEFGHIK",
            pmid=1003,
            src_ex_vivo=True,
            src_healthy_tissue=True,
            source_tissue="Heart",
        ),
    ]
    binding_rows = [
        _native_row(
            "bind-1",
            peptide="ACDEYGHIK",
            pmid=2001,
            is_ms_observation=False,
            is_binding_assay=True,
            assay_modality="binding",
            ms_outcome_status="negative",
            assay_method="purified MHC/competitive/radioactivity",
            response_measured="half maximal inhibitory concentration (IC50)",
            quantitative_measurement="120",
            quantitative_value=120.0,
            measurement_units="nM",
        )
    ]
    other_rows = [
        _native_row(
            "other-1",
            peptide="ACDEFGHIK",
            pmid=3001,
            is_ms_observation=False,
            is_binding_assay=False,
            assay_modality="ms",
            ms_outcome_status="negative",
            qualitative_measurement="Negative",
        )
    ]
    for name, rows in (
        ("observations.parquet", ms_rows),
        ("binding.parquet", binding_rows),
        ("other_assays.parquet", other_rows),
    ):
        pq.write_table(pa.Table.from_pylist(rows), src_dir / name)

    contributors = []
    for idx, row in enumerate(ms_rows + binding_rows + other_rows):
        c = dict.fromkeys(CONTRIBUTOR_COLUMNS, "")
        c.update(
            {
                "provenance_id": row["provenance_id"],
                "source_record_id": f"rec-{idx}",
                "source_dataset": row["source"],
                "source_row": idx + 1,
                "original_fields": json.dumps({"peptide": row["peptide"]}),
                "source_row_values": json.dumps([row["peptide"]]),
                "relationships": '["retained"]',
                "relationship_status": "source_record",
            }
        )
        contributors.append(c)
    pq.write_table(pa.Table.from_pylist(contributors), src_dir / "observation_contributors.parquet")

    mappings = pd.DataFrame(
        {
            "peptide": ["ACDEYGHIK", "ACDEFGHIK"],
            "protein_id": ["ENSP00001", "ENSP00001"],
            "gene_name": ["PRAME", "PRAME"],
            "gene_id": ["ENSG00001", "ENSG00001"],
            "gene_biotype": ["protein_coding", "protein_coding"],
            "transcript_id": ["ENST00001", "ENST00001"],
            "is_canonical_transcript": [True, True],
            "position": [1, 1],
            "n_flank": ["M", "M"],
            "c_flank": ["LM", "LM"],
            "proteome": ["Homo sapiens", "Homo sapiens"],
            "proteome_source": ["fasta", "fasta"],
        }
    )
    proteomes = pd.DataFrame(
        {
            "proteome_id": ["Homo sapiens"],
            "species": ["Homo sapiens"],
            "taxon_id": pd.Series([9606], dtype="Int64"),
            "source": ["fasta"],
            "fasta_path": [str(fasta)],
            "sha256": [fasta_sha],
            "n_proteins": [1],
            "n_peptides_mapped": [2],
        }
    )
    mappings.to_parquet(src_dir / "peptide_mappings.parquet", index=False)
    proteomes.to_parquet(src_dir / "proteomes.parquet", index=False)

    file_names = (
        "observations.parquet",
        "binding.parquet",
        "other_assays.parquet",
        "observation_contributors.parquet",
        "peptide_mappings.parquet",
        "proteomes.parquet",
    )
    (src_dir / "observations_meta.json").write_text(
        json.dumps(
            {
                "ci_corpus_manifest_version": 2,
                "artifact_version": 11,
                "files": {name: file_digest(src_dir / name) for name in file_names},
                "provenance": {
                    "sources": {
                        name: {"sha256": "source-snapshot", "locator_basis": "logical_row"}
                        for name in ("iedb", "cedar")
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    pkg_dir = tmp_path / "verified_pkg"
    write_mhc_evidence_package(src_dir, pkg_dir)
    return pkg_dir


def test_1031_attribute_peptides_carries_mutation_and_species_and_guards_missing_organs():
    obs = pd.DataFrame(
        {
            "peptide": ["ACDEYGHIK", "ACDEYGHIK", "ACDEFGHIK"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01", "HLA-A*02:01"],
            "mhc_allele_provenance": ["exact", "exact", "exact"],
            "mhc_species": ["Homo sapiens"] * 3,
            "source_species": ["Homo sapiens", "Homo sapiens", "Mus musculus"],
            "host_organism": ["Homo sapiens", "Mus musculus", "Mus musculus"],
            "is_ms_observation": [True, True, True],
            "is_monoallelic": [True, False, True],
            "source_tissue": ["Lung", "Heart", "Heart"],
            "src_cancer": [True, False, False],
            "src_healthy_tissue": [False, True, True],
            "src_healthy_thymus": [False, False, False],
            "src_healthy_reproductive": [False, False, False],
            "src_cell_line": [False, False, False],
            "src_ex_vivo": [True, True, True],
            "pmid": [101, 102, 103],
            "epitope_mutation_raw": ["F6Y", "p.F6Y", ""],
        }
    )

    attr = attribute_peptides(
        ["ACDEYGHIK", "ACDEFGHIK", "UNOBSERVED"],
        obs,
        requested_alleles=["HLA-A*02:01"],
    )
    assert "epitope_mutation_raw" in attr.columns
    assert "source_species" in attr.columns
    assert "host_organism" in attr.columns
    assert list(attr.loc[attr["peptide"] == "ACDEYGHIK", "epitope_mutation_raw"]) == [
        "F6Y",
        "p.F6Y",
    ]
    assert attr.loc[attr["peptide"] == "UNOBSERVED", "epitope_mutation_raw"].iloc[0] == ""
    assert attr.loc[attr["peptide"] == "UNOBSERVED", "source_species"].iloc[0] == ""

    summary = summarize_peptide_attribution(attr).set_index("peptide")
    assert bool(summary.loc["ACDEYGHIK", "is_cedar_mutant"]) is True
    assert summary.loc["ACDEYGHIK", "cedar_mutation_raw"] == "F6Y;p.F6Y"
    assert int(summary.loc["ACDEYGHIK", "n_healthy_vital_organ_observations"]) == 1
    assert summary.loc["ACDEYGHIK", "ms_vital_organs"] == "heart"
    assert bool(summary.loc["ACDEFGHIK", "is_cedar_mutant"]) is False
    assert summary.loc["ACDEFGHIK", "cedar_mutation_raw"] == ""
    assert bool(summary.loc["UNOBSERVED", "is_cedar_mutant"]) is False
    assert int(summary.loc["UNOBSERVED", "n_healthy_vital_organ_observations"]) == 0

    # Trimmed attributed frame missing is_vital_organ & canonical_organ must not raise KeyError.
    trimmed = attr.drop(columns=["is_vital_organ", "canonical_organ"])
    trimmed_summary = summarize_peptide_attribution(trimmed).set_index("peptide")
    assert bool(trimmed_summary.loc["ACDEYGHIK", "ms_in_vital_organ"]) is False
    assert int(trimmed_summary.loc["ACDEYGHIK", "n_healthy_vital_organ_observations"]) == 0
    assert trimmed_summary.loc["ACDEYGHIK", "ms_vital_organs"] == ""

    # Without source_species/host_organism on input observations, those columns stay absent.
    no_species_attr = attribute_peptides(
        ["ACDEYGHIK"],
        obs.drop(columns=["source_species", "host_organism"]),
    )
    assert "source_species" not in no_species_attr.columns
    assert "host_organism" not in no_species_attr.columns


def test_1030_verify_package_cache_attach_genes_and_modalities(tmp_path):
    pkg_dir = _make_verified_package(tmp_path)
    clear_package_cache()
    assert _verified_package.cache_info().currsize == 0

    info = verify_package(pkg_dir)
    assert info["evidence_package_path"] == str(pkg_dir.resolve())
    assert len(info["evidence_package_manifest_sha256"]) == 64
    assert info["modality_rows"]["ms"] == 3
    assert info["modality_rows"]["binding"] == 1
    assert info["modality_rows"]["other"] == 1
    assert info["modality_rows"]["peptide_mappings"] == 2
    assert _verified_package.cache_info().currsize == 1

    clear_package_cache()
    assert _verified_package.cache_info().currsize == 0

    # Opt-in attach_genes=True on load_observations / load_binding / load_all_evidence
    obs_no_genes = load_observations(gene_name="PRAME", package=pkg_dir)
    assert "gene_names" not in obs_no_genes.columns

    obs_with_genes = load_observations(gene_name="PRAME", package=pkg_dir, attach_genes=True)
    assert len(obs_with_genes) == 3
    assert set(obs_with_genes["gene_names"]) == {"PRAME"}
    assert set(obs_with_genes["gene_ids"]) == {"ENSG00001"}
    assert set(obs_with_genes["protein_ids"]) == {"ENSP00001"}

    # Explicit columns projection + attach_genes=True keeps both requested columns and gene columns.
    proj_genes = load_observations(
        peptide="ACDEYGHIK", columns=["peptide"], package=pkg_dir, attach_genes=True
    )
    assert list(proj_genes.columns[:4]) == ["peptide", "gene_names", "gene_ids", "protein_ids"]
    assert proj_genes["gene_names"].iloc[0] == "PRAME"

    # Empty result + attach_genes=True retains gene columns cleanly.
    empty_genes = load_observations(peptide="NOTFOUNDAA", package=pkg_dir, attach_genes=True)
    assert empty_genes.empty
    assert {"gene_names", "gene_ids", "protein_ids"} <= set(empty_genes.columns)

    bind_genes = load_binding(gene_name="PRAME", package=pkg_dir, attach_genes=True)
    assert len(bind_genes) == 1
    assert bind_genes["gene_names"].iloc[0] == "PRAME"

    # modalities= subset filtering on load_all_evidence
    ms_and_binding = load_all_evidence(
        package=pkg_dir, modalities=("ms", "binding"), attach_genes=True
    )
    assert set(ms_and_binding["evidence_kind"]) == {"ms", "binding"}
    assert len(ms_and_binding) == 4
    assert set(ms_and_binding["gene_names"]) == {"PRAME"}

    only_ms = load_all_evidence(package=pkg_dir, modalities="ms")
    assert set(only_ms["evidence_kind"]) == {"ms"}
    assert len(only_ms) == 3

    with pytest.raises(ValueError, match="Unknown evidence modality"):
        load_all_evidence(package=pkg_dir, modalities=("ms", "bogus"))


def test_1029_find_mutant_ligands_isobaric_il_mhc_class_vital_organs_and_package(
    tmp_path, monkeypatch
):
    fasta = tmp_path / "human.fasta"
    fasta.write_text(">ENSP1 GN=TEST\nMACDEFGHIKLM\n", encoding="utf-8")
    index = ProteomeIndex.from_fasta(fasta, verbose=False)
    monkeypatch.setattr(ml, "_reference", lambda *_: index)

    wt = "ACDEFGHIK"
    true_mut = "ACDEYGHIK"  # F6Y (mass-shifted)
    il_mut = "ACDEFGHLK"  # I9L (isobaric I <-> L)
    frame = pd.DataFrame(
        {
            "peptide": [true_mut, true_mut, il_mut, il_mut, wt],
            "pmid": [1, 2, 3, 4, 5],
            "mhc_class": ["I", "I", "I", "I", "I"],
            "src_cancer": [True, True, True, True, False],
            "src_ex_vivo": [True, False, True, True, True],
            "src_cell_line": [False, True, False, False, False],
            "src_healthy_tissue": [False, False, False, False, True],
            "source_tissue": ["Melanoma", "Melanoma", "Melanoma", "Melanoma", "Heart"],
            "mhc_restriction": ["HLA-A*02:01"] * 5,
            "mhc_allele_provenance": ["exact"] * 5,
            "is_ms_observation": [True] * 5,
            "antigen_expression_mode": [
                "endogenous",
                "minigene",
                "endogenous",
                "endogenous",
                "endogenous",
            ],
            "epitope_mutation_raw": ["", "F6Y", "", "", ""],
        }
    )

    seen_queries = []

    def fake_load(*, columns, peptide=None, mhc_class=None, **kwargs):
        seen_queries.append({"mhc_class": mhc_class, "peptide": peptide})
        rows = frame if mhc_class is None else frame[frame["mhc_class"] == mhc_class]
        if peptide is not None:
            rows = rows[rows["peptide"].isin(peptide)]
        return rows[[c for c in columns if c in rows]]

    monkeypatch.setattr(ml, "load_observations", fake_load)

    # Discovery mode excludes isobaric I <-> L by default and surfaces WT vital-organ safety counts.
    disc = ml.find_mutant_ligands(mhc_class="I", requested_alleles=["HLA-A*02:01"])
    assert disc["peptide"].tolist() == [true_mut]
    assert bool(disc.loc[0, "is_isobaric_il"]) is False
    assert int(disc.loc[0, "n_healthy_vital_organ_observations"]) == 0
    assert disc.loc[0, "ms_vital_organs"] == ""
    assert int(disc.loc[0, "wt_n_healthy_vital_organ_observations"]) == 1
    assert disc.loc[0, "wt_ms_vital_organs"] == "heart"
    assert disc.loc[0, "ms_attribution_tier"] == "exact_requested_mhc"
    assert int(disc.loc[0, "n_exact_mhc_observations"]) == 2
    assert all(q["mhc_class"] == "I" for q in seen_queries)

    # Opt-in include isobaric I <-> L in discovery mode.
    disc_with_il = ml.find_mutant_ligands(exclude_isobaric_il=False).set_index("peptide")
    assert set(disc_with_il.index) == {true_mut, il_mut}
    assert bool(disc_with_il.loc[il_mut, "is_isobaric_il"]) is True
    assert bool(disc_with_il.loc[true_mut, "is_isobaric_il"]) is False

    # Targeted mode keeps I <-> L by default (flagged is_isobaric_il=True).
    targeted_il = ml.find_mutant_ligands("TEST:I9L")
    assert targeted_il["peptide"].tolist() == [il_mut]
    assert bool(targeted_il.loc[0, "is_isobaric_il"]) is True

    # mhc_class="II" filters out Class I rows cleanly.
    assert ml.find_mutant_ligands(mhc_class="II").empty

    # endogenous_only=True excludes engineered-only candidates, keeps unreviewed
    # src_ex_vivo candidates without engineered observations, and drops
    # unreviewed cell-line-only candidates.
    frame_eng = frame.copy()
    frame_eng.loc[frame_eng["peptide"] == true_mut, "antigen_expression_mode"] = "minigene"
    monkeypatch.setattr(
        ml,
        "load_observations",
        lambda *, columns, peptide=None, **kw: (
            frame_eng[frame_eng["peptide"].isin(peptide)] if peptide is not None else frame_eng
        )[[c for c in columns if c in frame_eng]],
    )
    assert ml.find_mutant_ligands(endogenous_only=True).empty

    frame_ex_vivo_unknown = frame.copy()
    frame_ex_vivo_unknown.loc[
        frame_ex_vivo_unknown["peptide"] == true_mut, "antigen_expression_mode"
    ] = "unknown"
    monkeypatch.setattr(
        ml,
        "load_observations",
        lambda *, columns, peptide=None, **kw: (
            frame_ex_vivo_unknown[frame_ex_vivo_unknown["peptide"].isin(peptide)]
            if peptide is not None
            else frame_ex_vivo_unknown
        )[[c for c in columns if c in frame_ex_vivo_unknown]],
    )
    ex_vivo_res = ml.find_mutant_ligands(endogenous_only=True)
    assert ex_vivo_res["peptide"].tolist() == [true_mut]

    frame_cell_line_unknown = frame_ex_vivo_unknown.copy()
    frame_cell_line_unknown.loc[frame_cell_line_unknown["peptide"] == true_mut, "src_ex_vivo"] = (
        False
    )
    monkeypatch.setattr(
        ml,
        "load_observations",
        lambda *, columns, peptide=None, **kw: (
            frame_cell_line_unknown[frame_cell_line_unknown["peptide"].isin(peptide)]
            if peptide is not None
            else frame_cell_line_unknown
        )[[c for c in columns if c in frame_cell_line_unknown]],
    )
    assert ml.find_mutant_ligands(endogenous_only=True).empty


def test_1029_isobaric_il_paralog_loophole_closed(tmp_path, monkeypatch):
    """An I/L twin of a WT reference peptide must not emit a 1-aa paralog as a mutation."""
    fasta = tmp_path / "human.fasta"
    fasta.write_text(
        ">ENSP1 GN=WTGENE\nMACDEFGHIKLM\n>ENSP2 GN=PARALOG\nMACDEVGHLKLM\n",
        encoding="utf-8",
    )
    index = ProteomeIndex.from_fasta(fasta, verbose=False)
    monkeypatch.setattr(ml, "_reference", lambda *_: index)

    # ACDEFGHLK is an I/L twin of WTGENE's ACDEFGHIK, and 1-aa (V->F) away from PARALOG's ACDEVGHLK.
    il_twin = "ACDEFGHLK"
    frame = pd.DataFrame(
        {
            "peptide": [il_twin, il_twin],
            "pmid": [10, 20],
            "mhc_class": ["I", "I"],
            "src_cancer": [True, True],
            "src_ex_vivo": [True, True],
            "src_cell_line": [False, False],
            "src_healthy_tissue": [False, False],
            "source_tissue": ["Melanoma", "Melanoma"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01"],
            "mhc_allele_provenance": ["exact", "exact"],
            "is_ms_observation": [True, True],
            "antigen_expression_mode": ["endogenous", "endogenous"],
            "epitope_mutation_raw": ["", ""],
        }
    )
    monkeypatch.setattr(
        ml,
        "load_observations",
        lambda *, columns, peptide=None, **kw: (
            frame[frame["peptide"].isin(peptide)] if peptide is not None else frame
        )[[c for c in columns if c in frame]],
    )

    # Default discovery excludes il_twin completely (no spurious PARALOG:V6F hit).
    assert ml.find_mutant_ligands().empty

    # With exclude_isobaric_il=False, both WTGENE:I9L and PARALOG:V6F carry is_isobaric_il=True.
    with_il = ml.find_mutant_ligands(exclude_isobaric_il=False)
    assert set(with_il["gene"]) == {"WTGENE", "PARALOG"}
    assert with_il["is_isobaric_il"].all()


def test_1029_find_mutant_ligands_with_verified_package(tmp_path):
    pkg_dir = _make_verified_package(tmp_path)
    clear_package_cache()
    result = ml.find_mutant_ligands(package=pkg_dir)
    assert result["peptide"].tolist() == ["ACDEYGHIK"]
    assert result.loc[0, "gene"] == "PRAME"
    assert result.loc[0, "mutation"] == "F6Y"
    assert bool(result.loc[0, "is_isobaric_il"]) is False
    assert int(result.loc[0, "wt_n_healthy_vital_organ_observations"]) == 1
    assert result.loc[0, "wt_ms_vital_organs"] == "heart"
    assert result.attrs["evidence_package_path"] == str(pkg_dir.resolve())
    assert len(result.attrs["evidence_package_manifest_sha256"]) == 64
