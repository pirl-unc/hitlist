"""Chain presence, pairing, and sample completeness are independent (#1533)."""

import pandas as pd
import pytest

from hitlist import mhc_genotypes as genotypes
from hitlist.bundle_tables import build_samples_table, load_samples_index
from hitlist.observations import _load_peptide_index
from hitlist.training_corpus import export_training_corpus
from tests.test_training_corpus import _write_synthetic_bundle

_CASES = {
    3797138: ("HLA-DQA1*03:01", "alpha_only_ambiguous_beta"),
    3797144: (
        "HLA-DQA1*01:03;HLA-DQA1*05:01;HLA-DQB1*02:01;HLA-DQB1*06:03",
        "unpaired_alpha_beta",
    ),
    11114999: (
        "HLA-DPA1*01:03;HLA-DPA1*02:01;HLA-DPB1*04:01;HLA-DPB1*10:01",
        "unpaired_alpha_beta",
    ),
    3928960: (
        "HLA-DQA1*01:01;HLA-DQA1*01:02;HLA-DQA1*02:01;HLA-DQA1*03:01;HLA-DQA1*05:01;"
        "HLA-DQB1*02:01;HLA-DQB1*02:02;HLA-DQB1*03:01;HLA-DQB1*03:02;HLA-DQB1*03:03;"
        "HLA-DQB1*04:02;HLA-DQB1*05:01;HLA-DQB1*05:03;HLA-DQB1*06:02;HLA-DQB1*06:03",
        "unpaired_alpha_beta",
    ),
}


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        *_CASES.values(),
        ("HLA-DPA1*01:03", "alpha_only_ambiguous_beta"),
        ("HLA-DQB1*03:01", "beta_only_ambiguous_alpha"),
        ("HLA-DRB1*04:01", "beta_only_inferred_monomorphic_alpha"),
        ("HLA-DQA1*05:01;HLA-DQB1*02:01", "unpaired_alpha_beta"),
        ("HLA-DQA1*05:01/DQB1*02:01", "paired_alpha_beta"),
        ("HLA-DQA1*05:01/DQB1*02:01;HLA-DQA1*01:03", "mixed_pairing"),
        ("H2-AA*b;H2-AB*b;H2-EB*b", "unpaired_alpha_beta"),
        ("HLA-DQ", "mixed_pairing"),
    ],
)
def test_classify_chain_evidence(tokens, expected):
    assert expected in genotypes.ALLELE_PAIRING_STATUS_VALUES
    for value in (tokens, ";".join(reversed(tokens.split(";")))):
        _, completeness, pairing = genotypes._classify_allele_set_quality(
            value, "sample_allele_match", "", "", mhc_class="II"
        )
        assert pairing == expected
        if tokens in (case[0] for case in _CASES.values()):
            assert completeness == (
                "pooled_or_over_diploid" if tokens == _CASES[3928960][0] else "complete"
            )


def test_sample_and_presentation_round_trip(tmp_path):
    bundle, pa, qms = _write_synthetic_bundle(tmp_path)
    src = bundle / "mhc_ligand_ms_observations.parquet"
    template = pd.read_parquet(src)
    obs = pd.concat([template[template.mhc_class.eq("II")].iloc[:1]] * 4, ignore_index=True)
    obs["assay_iri"] = [f"http://www.iedb.org/assay/{key}" for key in _CASES]
    obs["provenance_id"] = obs.assay_iri
    obs["mhc_restriction"] = "HLA class II"
    obs["mhc_allele_set"] = [case[0] for case in _CASES.values()]
    obs["mhc_allele_set_size"] = obs.mhc_allele_set.str.split(";").str.len()
    obs["mhc_allele_provenance"] = "sample_allele_match"
    obs["is_monoallelic"] = False
    obs["assay_method"] = "cellular MHC/mass spectrometry"
    obs["response_measured"] = "ligand presentation"
    obs["qualitative_measurement"] = "Positive"
    obs["mhc_species"] = "Homo sapiens"
    obs["source_organism"] = "Homo sapiens"
    obs["pmid"] = [29025906, 29025906, 32350084, 29567779]
    obs = genotypes.annotate_allele_set_quality(obs)
    samples = build_samples_table(obs, include_curated_conditions=False)
    expected = dict(_CASES.values())
    completeness = dict(zip(obs.mhc_allele_set, obs.mhc_allele_set_completeness))
    assert len(samples) == len(completeness) == 4

    def check(frame):
        assert len(frame) == 4
        assert dict(zip(frame.mhc_allele_set, frame.allele_pairing_status)) == expected
        assert dict(zip(frame.mhc_allele_set, frame.mhc_allele_set_completeness)) == completeness

    check(obs)
    check(samples)
    obs["sample_id"] = obs.mhc_allele_set.map(samples.set_index("mhc_allele_set").sample_id)
    for frame, path in [(samples, bundle / "samples.parquet"), (obs, src)]:
        frame["allele_pairing_status"] = pd.Categorical(["beta_only_ambiguous_alpha"] * 4)
        frame.to_parquet(path, index=False)

    check(load_samples_index(bundle=bundle))
    projected = _load_peptide_index(
        src, index_name="Observations", columns=["allele_pairing_status"]
    )
    assert list(projected) == ["allele_pairing_status"]
    assert projected.allele_pairing_status.tolist() == list(expected.values())
    dest = tmp_path / "training"
    export_training_corpus(
        dest, bundle_dir=bundle, processing_assays_file=pa, quantitative_ms_file=qms, mhc_class="II"
    )
    for filename in ("samples.parquet", "ms_presentation.parquet"):
        check(pd.read_parquet(dest / filename))
    assert pd.read_parquet(src).allele_pairing_status.eq("beta_only_ambiguous_alpha").all()
