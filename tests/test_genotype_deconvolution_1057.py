"""Unit tests for exploratory sample-level HLA genotype deconvolution (#1057)."""

from __future__ import annotations

import random

import pandas as pd

from hitlist.deconvolution import (
    AMINO_ACIDS,
    INFERRED_GENOTYPE_COMPLETENESS,
    INFERRED_GENOTYPE_PROVENANCE,
    benchmark_sample_genotype_deconvolution,
    build_monoallelic_motif_models,
    infer_sample_hla_genotype,
)


def _synth_peptides(
    rng: random.Random,
    *,
    p2: str,
    p9: str,
    n_peptides: int,
    p1: str | None = None,
) -> list[str]:
    out: set[str] = set()
    while len(out) < n_peptides:
        chars = [rng.choice(AMINO_ACIDS) for _ in range(9)]
        if p1 is not None:
            chars[0] = rng.choice(p1)
        chars[1] = rng.choice(p2)
        chars[8] = rng.choice(p9)
        out.add("".join(chars))
    return sorted(out)


def _build_synthetic_panel(seed: int = 42):
    rng = random.Random(seed)
    motifs = {
        "HLA-A*02:01": ("LM", "VL"),
        "HLA-A*01:01": ("ST", "Y"),
        "HLA-A*24:02": ("YF", "FL"),
        "HLA-B*07:02": ("P", "LM"),
        "HLA-B*44:02": ("E", "FYW"),
        "HLA-B*27:05": ("R", "KRF"),
        "HLA-C*07:02": ("RY", "YLF"),
        "HLA-C*04:01": ("YF", "F"),
        "HLA-A*03:01": ("LV", "KR"),
        "HLA-B*08:01": ("IV", "LM"),
    }
    rows = []
    for allele, (p2, p9) in motifs.items():
        for pep in _synth_peptides(rng, p2=p2, p9=p9, n_peptides=250):
            rows.append({"mhc_restriction": allele, "peptide": pep})
    models = build_monoallelic_motif_models(
        pd.DataFrame(rows), lengths=(9,), min_peptides=50, pseudocount=0.5
    )
    return models, motifs


def test_infer_sample_hla_genotype_recovers_diploid_genotype_and_preserves_guardrails():
    models, motifs = _build_synthetic_panel(seed=101)
    rng = random.Random(202)
    true_alleles = ["HLA-A*02:01", "HLA-A*01:01", "HLA-B*07:02", "HLA-B*44:02"]
    sample_peps: list[str] = []
    for allele in true_alleles:
        p2, p9 = motifs[allele]
        sample_peps.extend(_synth_peptides(rng, p2=p2, p9=p9, n_peptides=120))
    # Add 40 uniform background noise peptides
    for _ in range(40):
        sample_peps.append("".join(rng.choice(AMINO_ACIDS) for _ in range(9)))

    res = infer_sample_hla_genotype(sample_peps, models, min_peptides=100)
    assert res["inference_status"] == "inferred"
    assert res["inferred_mhc_provenance"] == INFERRED_GENOTYPE_PROVENANCE
    assert res["inferred_mhc_completeness"] == INFERRED_GENOTYPE_COMPLETENESS
    assert res["is_predicted_restriction"] is True
    assert res["training_eligible"] is False
    assert res["sample_ploidy_flag"] == "diploid_compatible"
    inferred = set(res["inferred_mhc_allele_set"].split(";"))
    assert inferred == set(true_alleles)


def test_infer_sample_hla_genotype_abstains_on_small_or_uninformative_samples():
    models, _ = _build_synthetic_panel(seed=303)
    rng = random.Random(404)

    too_small = ["".join(rng.choice(AMINO_ACIDS) for _ in range(9)) for _ in range(30)]
    res_small = infer_sample_hla_genotype(too_small, models, min_peptides=100)
    assert res_small["inference_status"] == "insufficient_peptides"
    assert res_small["inferred_mhc_allele_set"] == ""
    assert res_small["training_eligible"] is False

    pure_noise = ["".join(rng.choice(AMINO_ACIDS) for _ in range(9)) for _ in range(300)]
    res_noise = infer_sample_hla_genotype(pure_noise, models, min_peptides=100)
    assert res_noise["inference_status"] == "no_enriched_motif"
    assert res_noise["inferred_mhc_allele_set"] == ""
    assert res_noise["training_eligible"] is False


def test_infer_sample_hla_genotype_flags_multi_donor_pool_and_benchmark_metrics():
    models, motifs = _build_synthetic_panel(seed=505)
    rng = random.Random(606)

    # Mix 8 distinct alleles (>6 diploid cap) -> should flag multi_donor_or_pooled.
    pool_alleles = [
        "HLA-A*02:01",
        "HLA-A*01:01",
        "HLA-A*03:01",
        "HLA-B*07:02",
        "HLA-B*44:02",
        "HLA-B*27:05",
        "HLA-C*07:02",
        "HLA-C*04:01",
    ]
    pooled_peps: list[str] = []
    for allele in pool_alleles:
        p2, p9 = motifs[allele]
        pooled_peps.extend(_synth_peptides(rng, p2=p2, p9=p9, n_peptides=120))

    res_pool = infer_sample_hla_genotype(pooled_peps, models, min_peptides=100, max_alleles=6)
    assert res_pool["inference_status"] == "inferred"
    assert res_pool["n_alleles_inferred"] <= 6
    assert res_pool["sample_ploidy_flag"] == "multi_donor_or_pooled"

    # Benchmark on 2 clean diploid samples
    s1_alleles = ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:02"]
    s2_alleles = ["HLA-A*01:01", "HLA-B*44:02", "HLA-B*27:05"]
    samples = [
        {
            "sample_id": "diploid_1",
            "true_alleles": ";".join(s1_alleles),
            "peptides": [
                pep
                for a in s1_alleles
                for pep in _synth_peptides(rng, p2=motifs[a][0], p9=motifs[a][1], n_peptides=150)
            ],
        },
        {
            "sample_id": "diploid_2",
            "true_alleles": ";".join(s2_alleles),
            "peptides": [
                pep
                for a in s2_alleles
                for pep in _synth_peptides(rng, p2=motifs[a][0], p9=motifs[a][1], n_peptides=150)
            ],
        },
    ]
    per_sample, summary = benchmark_sample_genotype_deconvolution(samples, models, min_peptides=100)
    assert len(per_sample) == 2
    assert summary["n_samples"] == 2
    assert summary["n_inferred_samples"] == 2
    assert summary["four_digit"]["f1"] == 1.0
    assert summary["two_digit"]["f1"] == 1.0
    assert summary["training_eligible"] is False
