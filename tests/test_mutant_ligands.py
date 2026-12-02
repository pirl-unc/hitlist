import pandas as pd

from hitlist import mutant_ligands as ml
from hitlist.bundle_tables import build_samples_table
from hitlist.curation import classify_ms_row
from hitlist.proteome import ProteomeIndex


def test_arm_specific_antigen_modes_and_flags():
    def classify(tissue, cell):
        return classify_ms_row("", "", "Direct Ex Vivo", tissue, cell, 41528883)

    engineered = classify("pleural effusion", "K-562 cell (myeloid cell)")
    assert engineered["antigen_expression_mode"] == "minigene"
    assert engineered["src_cell_line"] and engineered["src_cancer"]
    assert not engineered["src_healthy_tissue"] and not engineered["src_ex_vivo"]
    native = classify("pancreas", "cell found in tissue")
    assert native["src_ex_vivo"] and native["antigen_expression_mode"] == "endogenous"
    assert classify("spleen", "other")["antigen_expression_mode"] == "unknown"
    samples = build_samples_table(pd.DataFrame([dict(engineered, peptide="HMTEVVRHC")]))
    assert samples.antigen_expression_mode.tolist() == ["minigene"]


def test_recurrent_candidate_and_wild_type_evidence(tmp_path, monkeypatch):
    fasta = tmp_path / "human.fasta"
    fasta.write_text(">protein GN=TEST\nMACDEFGHIKLM\n")
    index = ProteomeIndex.from_fasta(fasta, verbose=False)
    monkeypatch.setattr(ml, "_reference", lambda *_: index)
    wt, mutant = "ACDEFGHIK", "ACDEYGHIK"
    frame = pd.DataFrame(
        {
            "peptide": [mutant, mutant, wt],
            "pmid": [1, 2, 3],
            "src_cancer": [True, True, False],
            "src_ex_vivo": [True, False, True],
            "src_cell_line": [False, True, False],
            "src_healthy_tissue": [False, False, True],
            "mhc_restriction": "HLA-A*02:01",
            "is_ms_observation": True,
            "antigen_expression_mode": ["endogenous", "minigene", "endogenous"],
            "epitope_mutation_raw": ["", "F6Y", ""],
        }
    )

    def load(*, columns, peptide=None, **kwargs):
        rows = frame if peptide is None else frame[frame.peptide.isin(peptide)]
        return rows[[c for c in columns if c in rows]]

    monkeypatch.setattr(ml, "load_observations", load)
    result = ml.find_mutant_ligands().iloc[0]
    assert (result.peptide, result.wt_peptide, result.gene, result.mutation) == (
        mutant,
        wt,
        "TEST",
        "F6Y",
    )
    assert (result.protein_position, result.mutation_offset, result.n_flank, result.c_flank) == (
        6,
        4,
        "M",
        "LM",
    )
    assert (result.n_pmids, result.wt_n_rows, result.wt_n_healthy_observations) == (2, 1, 1)
    assert (result.n_endogenous_observations, result.n_engineered_antigen_observations) == (1, 1)
    assert result.cedar_mutation_raw == "F6Y" and result.wt_alleles == "HLA-A*02:01"
    assert ml.find_mutant_ligands("TEST:F6Y").peptide.tolist() == [mutant]
    frame.loc[0, "src_healthy_tissue"] = True
    assert ml.find_mutant_ligands().empty
    assert ml.find_mutant_ligands(exclude_healthy=False, exclude_peptides=[mutant]).empty


def test_sample_modes_respect_profiled_arms():
    from hitlist.export import generate_ms_samples_table

    samples = generate_ms_samples_table()
    pulsed = samples[samples.pmid.eq(38920720)]
    assert set(pulsed.loc[pulsed.profiled.ne("false"), "antigen_expression_mode"]) == {
        "exogenous_pulsed"
    }
    assert (
        classify_ms_row("", "", "", pmid=38920720)["antigen_expression_mode"] == "exogenous_pulsed"
    )
    assert (
        classify_ms_row("", "", "", pmid=36656713)["antigen_expression_mode"]
        == "overexpressed_transgene"
    )


def test_serotype_projection_is_lossless(tmp_path):
    from hitlist import load_mhc_elution as load_observations
    from hitlist.bundle_tables import narrow_modality_frame
    from hitlist.dataset import dataset_snapshot

    values = pd.DataFrame(
        {
            "peptide": ["SAMPLEPEP"],
            "serotype": ["HLA-A2"],
            "serotypes": ["HLA-A2;HLA-A2.1"],
            "source": "supplement",
            "assay_method": "",
            "response_measured": "",
            "qualitative_measurement": "",
        }
    )
    assert "serotype" in narrow_modality_frame(values.assign(serotype="independent"), "ms")
    compact = narrow_modality_frame(values, "ms")
    assert "serotype" not in compact
    compact.to_parquet(tmp_path / "observations.parquet")
    with dataset_snapshot(directory=tmp_path):
        for peptide in ["SAMPLEPEP", "MISSING"]:
            result = load_observations(peptide=peptide, columns=["serotype"])
            assert list(result) == ["serotype"]
            assert result.serotype.tolist() == (["HLA-A2"] if peptide == "SAMPLEPEP" else [])
