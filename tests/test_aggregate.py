import pandas as pd

from hitlist.aggregate import (
    aggregate_per_peptide,
    aggregate_per_pmhc,
    aggregate_per_pmhc_with_refs,
)


def test_aggregate_per_peptide_empty():
    df = aggregate_per_peptide(pd.DataFrame())
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0


def test_aggregate_per_pmhc_empty():
    df = aggregate_per_pmhc(pd.DataFrame())
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0


# ── Mono-allelic aggregation ───────────────────────────────────────────


def _make_hits_with_mono():
    return pd.DataFrame(
        {
            "peptide": ["AAA", "AAA", "BBB", "BBB", "CCC"],
            "mhc_restriction": [
                "HLA-A*02:01",
                "HLA-A*02:01",
                "HLA-A*02:01",
                "HLA-B*07:02",
                "HLA-A*02:01",
            ],
            "reference_iri": ["r1", "r2", "r3", "r4", "r5"],
            "pmid": [111, 222, 333, 444, 555],
            "is_monoallelic": [True, False, True, False, True],
            "src_cancer": [True, True, True, True, False],
            "src_healthy_tissue": [False, False, False, False, False],
            "cell_line_name": ["B721.221", "", "K562", "", "B721.221"],
        }
    )


def test_aggregate_per_peptide_mono():
    df = _make_hits_with_mono()
    result = aggregate_per_peptide(df)
    aaa = result[result["peptide"] == "AAA"].iloc[0]
    assert aaa["has_mono_allelic_evidence"] == True  # noqa: E712
    assert aaa["mono_allelic_hit_count"] == 1
    bbb = result[result["peptide"] == "BBB"].iloc[0]
    assert bbb["has_mono_allelic_evidence"] == True  # noqa: E712
    assert bbb["mono_allelic_hit_count"] == 1


def test_aggregate_per_pmhc_mono():
    df = _make_hits_with_mono()
    result = aggregate_per_pmhc(df)
    aaa_a02 = result[
        (result["peptide"] == "AAA") & (result["mhc_restriction"] == "HLA-A*02:01")
    ].iloc[0]
    assert aaa_a02["ms_pmhc_has_mono_evidence"] == True  # noqa: E712
    assert aaa_a02["ms_pmhc_mono_hit_count"] == 1
    bbb_b07 = result[
        (result["peptide"] == "BBB") & (result["mhc_restriction"] == "HLA-B*07:02")
    ].iloc[0]
    assert bbb_b07["ms_pmhc_has_mono_evidence"] == False  # noqa: E712
    assert bbb_b07["ms_pmhc_mono_hit_count"] == 0


# ── aggregate_per_pmhc_with_refs ───────────────────────────────────────


def _make_hits_with_provenance() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "peptide": ["QYIAQFTSQF", "QYIAQFTSQF", "LYVDSLFFL"],
            "mhc_restriction": ["HLA-A*24:02", "HLA-A*24:02", "HLA-A*24:02"],
            "pmid": [27869121, 38000001, 33858848],
            "source_tissue": ["Lymph Node", "Skin", "Thymus"],
            "disease": ["skin melanoma", "skin melanoma", ""],
            "cell_line_name": ["", "", ""],
            "src_cancer": [True, True, False],
            "src_healthy_tissue": [False, False, False],
            "is_monoallelic": [False, True, False],
        }
    )


def test_aggregate_per_pmhc_with_refs_empty():
    result = aggregate_per_pmhc_with_refs(pd.DataFrame())
    assert isinstance(result, pd.DataFrame)
    assert result.empty
    # Canonical column list is returned so downstream shape is stable
    assert "ms_pmhc_tissues" in result.columns
    assert "ms_pmhc_in_cancer" in result.columns


def test_aggregate_per_pmhc_with_refs_basic():
    result = aggregate_per_pmhc_with_refs(_make_hits_with_provenance())
    assert len(result) == 2

    q = result[result["peptide"] == "QYIAQFTSQF"].iloc[0]
    assert int(q["length"]) == 10
    assert int(q["ms_pmhc_hit_count"]) == 2
    assert int(q["ms_pmhc_ref_count"]) == 2
    assert q["ms_pmhc_pmids"] == "27869121;38000001"
    assert q["ms_pmhc_tissues"] == "Lymph Node;Skin"
    assert q["ms_pmhc_diseases"] == "skin melanoma"
    assert bool(q["ms_pmhc_in_cancer"]) is True
    assert bool(q["ms_pmhc_in_healthy_tissue"]) is False
    assert int(q["ms_pmhc_mono_hit_count"]) == 1

    ly_row = result[result["peptide"] == "LYVDSLFFL"].iloc[0]
    assert int(ly_row["length"]) == 9
    assert ly_row["ms_pmhc_pmids"] == "33858848"
    assert ly_row["ms_pmhc_tissues"] == "Thymus"
    assert bool(ly_row["ms_pmhc_in_cancer"]) is False


def test_aggregate_per_pmhc_with_refs_numeric_pmid_sort():
    """PMIDs must sort numerically — lexicographic order would place
    ``"1000000000"`` before ``"999999999"``."""
    hits = pd.DataFrame(
        {
            "peptide": ["SAME9PEP"] * 3,
            "mhc_restriction": ["HLA-A*02:01"] * 3,
            "pmid": [999999999, 38000001, 1000000000],
        }
    )
    result = aggregate_per_pmhc_with_refs(hits)
    assert result.loc[0, "ms_pmhc_pmids"] == "38000001;999999999;1000000000"
    assert int(result.loc[0, "ms_pmhc_ref_count"]) == 3


def test_aggregate_per_pmhc_with_refs_in_healthy_tissue_true():
    hits = pd.DataFrame(
        {
            "peptide": ["RISKY9PEP", "RISKY9PEP"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01"],
            "src_cancer": [True, False],
            "src_healthy_tissue": [False, True],
        }
    )
    result = aggregate_per_pmhc_with_refs(hits)
    assert bool(result.loc[0, "ms_pmhc_in_cancer"]) is True
    assert bool(result.loc[0, "ms_pmhc_in_healthy_tissue"]) is True


def test_aggregate_per_pmhc_with_refs_missing_optional_columns():
    """Skinny input (no pmid / tissue / src_*) must produce valid output
    with those columns absent — matches cached-observations fast path."""
    skinny = pd.DataFrame(
        {
            "peptide": ["ABCDEFGHI", "ABCDEFGHI"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-A*02:01"],
        }
    )
    result = aggregate_per_pmhc_with_refs(skinny)
    assert len(result) == 1
    assert int(result.iloc[0]["ms_pmhc_hit_count"]) == 2
    assert "ms_pmhc_pmids" not in result.columns
    assert "ms_pmhc_tissues" not in result.columns
    assert "ms_pmhc_in_cancer" not in result.columns


def test_aggregate_per_pmhc_with_refs_preserves_non_hla():
    """Non-HLA rows (e.g. murine H2) pass through unchanged.

    Species filtering is the caller's responsibility at the scan /
    load_observations layer via ``mhc_species=``; the aggregator does
    not enforce an HLA-only policy.
    """
    hits = pd.DataFrame(
        {
            "peptide": ["HUMAN9PEP", "MOUSE9PEP"],
            "mhc_restriction": ["HLA-A*02:01", "H2-Db"],
        }
    )
    result = aggregate_per_pmhc_with_refs(hits)
    assert len(result) == 2
    assert set(result["mhc_restriction"]) == {"HLA-A*02:01", "H2-Db"}


def test_aggregate_per_peptide_deduplicates_semicolon_donor_sets():
    """#957: ms_alleles deduplicates individual alleles across semicolon-delimited donor sets."""
    hits = pd.DataFrame(
        {
            "peptide": ["SLLQHLIGL", "SLLQHLIGL", "SLLQHLIGL"],
            "mhc_restriction": [
                "HLA-A*02:01",
                "HLA-A*02:01;HLA-B*15:11;HLA-C*03:03",
                "HLA-A*02:01;HLA-B*15:11;HLA-C*03:03",
            ],
            "pmid": [1001, 1002, 1003],
            "is_monoallelic": [True, False, False],
        }
    )
    result = aggregate_per_peptide(hits)
    row = result.iloc[0]
    assert row["ms_alleles"] == "HLA-A*02:01;HLA-B*15:11;HLA-C*03:03"
    assert int(row["ms_allele_count"]) == 3
    assert row["ms_exact_alleles"] == "HLA-A*02:01"
    assert row["ms_restriction_sets"] == "HLA-A*02:01|HLA-A*02:01;HLA-B*15:11;HLA-C*03:03"


def test_aggregate_per_pmhc_sorts_exact_and_strong_evidence_ahead_of_donor_sets():
    """#957: exact single-allele and higher-evidence pMHC hits lead multi-allelic donor sets."""
    rows = [
        {
            "peptide": "SLLQHLIGL",
            "mhc_restriction": "HLA-A*01:01;HLA-A*02:01;HLA-B*18:01",
            "pmid": 2001,
            "is_monoallelic": False,
        },
        {
            "peptide": "SLLQHLIGL",
            "mhc_restriction": "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03",
            "pmid": 2002,
            "is_monoallelic": False,
        },
        {
            "peptide": "SLLQHLIGL",
            "mhc_restriction": "HLA-A*01:01",
            "pmid": 2003,
            "is_monoallelic": False,
        },
    ]
    for i in range(5):
        rows.append(
            {
                "peptide": "SLLQHLIGL",
                "mhc_restriction": "HLA-A*02:01",
                "pmid": 3000 + i,
                "is_monoallelic": i < 2,
            }
        )
    hits = pd.DataFrame(rows)

    pmhc = aggregate_per_pmhc(hits)
    assert list(pmhc["mhc_restriction"]) == [
        "HLA-A*02:01",
        "HLA-A*01:01",
        "HLA-A*01:01;HLA-A*02:01;HLA-B*18:01",
        "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03",
    ]

    pmhc_refs = aggregate_per_pmhc_with_refs(hits)
    assert list(pmhc_refs["mhc_restriction"]) == [
        "HLA-A*02:01",
        "HLA-A*01:01",
        "HLA-A*01:01;HLA-A*02:01;HLA-B*18:01",
        "HLA-A*01:01;HLA-A*02:01;HLA-B*44:03",
    ]


# ── Restriction-aware MS attribution (#1015) ───────────────────────────


def test_attribute_peptides_tiers_exact_donor_predicted_coarse_and_safety():
    from hitlist.aggregate import (
        ANY_MHC_PEPTIDE,
        CLASS_OR_SEROTYPE_ONLY,
        DONOR_SET_AMBIGUOUS,
        EXACT_REQUESTED_MHC,
        NO_MS_MATCH,
        PREDICTED_RESTRICTION,
        attribute_peptides,
        summarize_peptide_attribution,
    )

    candidates = pd.DataFrame(
        {
            "gene": ["KRAS", "KRAS", "TP53", "PRAME", "MAGEA1", "NOVEL"],
            "peptide": [
                "VVVGAVGVGK",
                "VVGADGVGK",
                "HMTEVVRHC",
                "SLLQHLIGL",
                "EADPTGHSY",
                "ZZZZZZZZZ",
            ],
        }
    )
    observations = pd.DataFrame(
        [
            # Exact mono-allelic match to requested HLA-A*11:01
            {
                "peptide": "VVVGAVGVGK",
                "mhc_restriction": "HLA-A*11:01",
                "mhc_allele_provenance": "exact",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "source_tissue": "lung",
                "src_cancer": True,
                "src_healthy_tissue": False,
                "src_ex_vivo": True,
                "src_cell_line": False,
                "pmid": 31000001.0,
            },
            # Donor-set ambiguous match containing HLA-A*03:01
            {
                "peptide": "VVGADGVGK",
                "mhc_restriction": "HLA-A*03:01;HLA-B*07:02",
                "mhc_allele_set": "HLA-A*03:01;HLA-B*07:02",
                "mhc_allele_provenance": "sample_allele_match",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "source_tissue": "pancreas",
                "src_cancer": True,
                "src_healthy_tissue": False,
                "src_ex_vivo": True,
                "src_cell_line": False,
                "pmid": 32000002,
            },
            # Healthy vital-organ (Liver) class-only hit + predicted restriction
            {
                "peptide": "HMTEVVRHC",
                "mhc_restriction": "HLA class I",
                "mhc_allele_provenance": "unmatched",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "source_tissue": "Liver",
                "src_cancer": False,
                "src_healthy_tissue": True,
                "src_ex_vivo": True,
                "src_cell_line": False,
                "pmid": 33000003,
            },
            # Class-only hit without prediction
            {
                "peptide": "SLLQHLIGL",
                "mhc_restriction": "HLA class I",
                "is_ms_observation": True,
                "source_tissue": "testis",
                "src_cancer": True,
                "src_healthy_tissue": False,
                "src_healthy_reproductive": True,
                "pmid": 34000004,
            },
            # Positive MS on a different allele (not requested) -> any_mhc_peptide
            {
                "peptide": "EADPTGHSY",
                "mhc_restriction": "HLA-A*01:01",
                "is_monoallelic": True,
                "is_ms_observation": True,
                "source_tissue": "skin",
                "src_cancer": True,
                "src_healthy_tissue": False,
                "pmid": 35000005,
            },
            # Binding assay row (must be dropped by positive-MS admission)
            {
                "peptide": "ZZZZZZZZZ",
                "mhc_restriction": "HLA-A*02:01",
                "is_ms_observation": False,
                "is_binding_assay": True,
                "pmid": 36000006,
            },
            # Longer nested ligand containing ZZZZZZZZZ (must NOT leak to ZZZZZZZZZ)
            {
                "peptide": "AAZZZZZZZZZAA",
                "mhc_restriction": "HLA-A*02:01",
                "is_ms_observation": True,
                "pmid": 37000007,
            },
        ]
    )
    predicted = pd.DataFrame({"peptide": ["HMTEVVRHC"], "allele": ["HLA-A*02:01"]})

    attr = attribute_peptides(
        candidates,
        observations,
        requested_alleles=["HLA-A*11:01", "HLA-A*03:01", "HLA-A*02:01"],
        predicted_assignments=predicted,
        evidence_scope="all",
    )
    by_pep = attr.set_index("peptide")
    assert by_pep.loc["VVVGAVGVGK", "ms_attribution_tier"] == EXACT_REQUESTED_MHC
    assert by_pep.loc["VVVGAVGVGK", "pmid"] == "31000001"
    assert by_pep.loc["VVVGAVGVGK", "canonical_organ"] == "lung"
    assert bool(by_pep.loc["VVVGAVGVGK", "is_vital_organ"]) is True

    assert by_pep.loc["VVGADGVGK", "ms_attribution_tier"] == DONOR_SET_AMBIGUOUS
    assert by_pep.loc["VVGADGVGK", "matched_requested_alleles"] == "HLA-A*03:01"

    assert by_pep.loc["HMTEVVRHC", "ms_attribution_tier"] == PREDICTED_RESTRICTION
    assert by_pep.loc["HMTEVVRHC", "canonical_organ"] == "liver"
    assert bool(by_pep.loc["HMTEVVRHC", "is_vital_organ"]) is True

    assert by_pep.loc["SLLQHLIGL", "ms_attribution_tier"] == CLASS_OR_SEROTYPE_ONLY
    assert by_pep.loc["EADPTGHSY", "ms_attribution_tier"] == ANY_MHC_PEPTIDE
    assert by_pep.loc["ZZZZZZZZZ", "ms_attribution_tier"] == NO_MS_MATCH
    assert by_pep.loc["ZZZZZZZZZ", "ms_evidence_status"] == "no_match"

    # Summary preserves vital-organ safety only on healthy somatic hits, not cancer lung hits
    summary = summarize_peptide_attribution(attr, group_cols=("gene", "peptide")).set_index(
        "peptide"
    )
    assert summary.loc["VVVGAVGVGK", "n_ms_observations"] == 1
    assert summary.loc["VVVGAVGVGK", "n_exact_mhc_observations"] == 1
    assert summary.loc["VVVGAVGVGK", "n_monoallelic_observations"] == 1
    assert bool(summary.loc["VVVGAVGVGK", "ms_in_vital_organ"]) is False  # cancer-only lung hit
    assert bool(summary.loc["HMTEVVRHC", "ms_in_vital_organ"]) is True  # healthy liver hit
    assert summary.loc["HMTEVVRHC", "ms_vital_organs"] == "liver"
    assert summary.loc["ZZZZZZZZZ", "n_ms_observations"] == 0

    # requested_mhc scope keeps only exact / donor_set / predicted tiers
    req_only = attribute_peptides(
        candidates,
        observations,
        requested_alleles=["HLA-A*11:01", "HLA-A*03:01", "HLA-A*02:01"],
        predicted_assignments=predicted,
        evidence_scope="requested_mhc",
        summarize=True,
    )
    assert set(req_only["peptide"]) == {"VVVGAVGVGK", "VVGADGVGK", "HMTEVVRHC"}


def test_attribute_peptides_not_loaded_and_autoload(monkeypatch):
    from hitlist import observations as obs_mod
    from hitlist.aggregate import EVIDENCE_UNAVAILABLE, EXACT_REQUESTED_MHC, attribute_peptides

    unavail = attribute_peptides(["SIINFEKL"], observations=None, evidence_loaded=False)
    assert len(unavail) == 1
    assert unavail.loc[0, "ms_evidence_status"] == "not_loaded"
    assert unavail.loc[0, "ms_attribution_tier"] == EVIDENCE_UNAVAILABLE

    called: dict[str, object] = {}

    def fake_load_observations(**kwargs):
        called.update(kwargs)
        return pd.DataFrame(
            [
                {
                    "peptide": "SIINFEKL",
                    "mhc_restriction": "H2-K*b",
                    "is_monoallelic": True,
                    "is_ms_observation": True,
                    "source_tissue": "spleen",
                    "src_cancer": False,
                    "src_healthy_tissue": True,
                    "pmid": 99999,
                }
            ]
        )

    monkeypatch.setattr(obs_mod, "load_observations", fake_load_observations)
    summary = attribute_peptides(
        ["SIINFEKL"],
        requested_alleles=["H2-Kb"],
        mhc_species="Mus musculus",
        summarize=True,
    )
    assert called["peptide"] == ["SIINFEKL"]
    assert called["species"] == "Mus musculus"
    assert summary.loc[0, "ms_attribution_tier"] == EXACT_REQUESTED_MHC
    assert summary.loc[0, "n_pmids"] == 1
    assert summary.loc[0, "ms_pmids"] == "99999"


# ── Completeness, predicted-restriction, and provenance tripwire (#1062) ────


def test_multiallelic_provenances_stay_synchronized_with_vocabulary():
    from hitlist.aggregate import _MULTIALLELIC_PROVENANCES
    from hitlist.curation import MHC_ALLELE_PROVENANCE_VALUES

    expected = set(MHC_ALLELE_PROVENANCE_VALUES) - {"exact", "unmatched"}
    missing = expected - set(_MULTIALLELIC_PROVENANCES)
    assert not missing, (
        f"MHC_ALLELE_PROVENANCE_VALUES drifted from _MULTIALLELIC_PROVENANCES: {missing}"
    )


def test_attribute_peptides_excludes_pooled_over_diploid_from_donor_set():
    from hitlist.aggregate import (
        ANY_MHC_PEPTIDE,
        CLASS_OR_SEROTYPE_ONLY,
        DONOR_SET_AMBIGUOUS,
        attribute_peptides,
        summarize_peptide_attribution,
    )

    obs = pd.DataFrame(
        [
            # Cohort pool with class-only restriction -> CLASS_OR_SEROTYPE_ONLY (not DONOR_SET_AMBIGUOUS)
            {
                "peptide": "POOLCLASS",
                "mhc_restriction": "HLA class I",
                "mhc_allele_set": "HLA-A*02:01;HLA-A*01:01;HLA-B*07:02;HLA-B*44:02;HLA-C*05:01;HLA-C*07:02;HLA-A*24:02",
                "mhc_allele_provenance": "pmid_class_pool",
                "mhc_allele_set_completeness": "pooled_or_over_diploid",
                "mhc_typing_resolution": "class_only",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "pmid": 41000001,
            },
            # Legacy mhc_bag_completeness="study_pool_over_diploid" alias -> normalized + excluded
            {
                "peptide": "LEGACYPOOL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01;HLA-A*01:01;HLA-B*07:02;HLA-B*44:02;HLA-C*05:01;HLA-C*07:02;HLA-A*24:02",
                "mhc_allele_provenance": "pmid_locus_pool",
                "mhc_bag_completeness": "study_pool_over_diploid",
                "mhc_allele_cardinality": "multi_allele",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "pmid": 41000002,
            },
            # Single typed donor (complete) with newer provenance -> DONOR_SET_AMBIGUOUS
            {
                "peptide": "TYPEDDONOR",
                "mhc_restriction": "HLA class I",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02",
                "mhc_allele_provenance": "peptide_attribution",
                "mhc_allele_set_completeness": "complete",
                "mhc_typing_resolution": "multi_allele",
                "is_monoallelic": False,
                "is_ms_observation": True,
                "pmid": 41000003,
            },
        ]
    )

    attr = attribute_peptides(
        ["POOLCLASS", "LEGACYPOOL", "TYPEDDONOR"],
        obs,
        requested_alleles=["HLA-A*02:01"],
    ).set_index("peptide")

    assert attr.loc["POOLCLASS", "ms_attribution_tier"] == CLASS_OR_SEROTYPE_ONLY
    assert attr.loc["POOLCLASS", "donor_set_alleles"] == ""
    assert attr.loc["POOLCLASS", "mhc_allele_set_completeness"] == "pooled_or_over_diploid"
    assert attr.loc["POOLCLASS", "mhc_typing_resolution"] == "class_only"

    assert attr.loc["LEGACYPOOL", "ms_attribution_tier"] == ANY_MHC_PEPTIDE
    assert attr.loc["LEGACYPOOL", "donor_set_alleles"] == ""
    assert attr.loc["LEGACYPOOL", "mhc_allele_set_completeness"] == "pooled_or_over_diploid"
    assert attr.loc["LEGACYPOOL", "mhc_typing_resolution"] == "multi_allele"

    assert attr.loc["TYPEDDONOR", "ms_attribution_tier"] == DONOR_SET_AMBIGUOUS
    assert attr.loc["TYPEDDONOR", "matched_requested_alleles"] == "HLA-A*02:01"
    assert attr.loc["TYPEDDONOR", "mhc_allele_set_completeness"] == "complete"

    summary = summarize_peptide_attribution(attr.reset_index()).set_index("peptide")
    assert (
        summary.loc["POOLCLASS", "mhc_allele_set_completeness_values"] == "pooled_or_over_diploid"
    )
    assert summary.loc["POOLCLASS", "mhc_typing_resolution_values"] == "class_only"
    assert summary.loc["TYPEDDONOR", "mhc_allele_set_completeness_values"] == "complete"
    assert summary.loc["TYPEDDONOR", "mhc_typing_resolution_values"] == "multi_allele"


def test_attribute_peptides_demotes_predicted_restriction_and_propagates_provenance():
    from hitlist.aggregate import (
        ANY_MHC_PEPTIDE,
        DONOR_SET_AMBIGUOUS,
        EXACT_REQUESTED_MHC,
        PREDICTED_RESTRICTION,
        attribute_peptides,
        summarize_peptide_attribution,
    )

    obs = pd.DataFrame(
        [
            # 1. Predicted single-allele with NO donor set -> must NOT enter EXACT_REQUESTED_MHC
            {
                "peptide": "PREDONLY",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_completeness": "untyped",
                "mhc_typing_resolution": "single_allele",
                "is_monoallelic": False,
                "is_predicted_restriction": True,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
                "is_ms_observation": True,
                "pmid": 42000001,
            },
            # 2. Predicted single-allele WITH complete single-donor genotype -> DONOR_SET_AMBIGUOUS
            {
                "peptide": "PREDDONOR",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02",
                "mhc_allele_provenance": "sample_allele_match",
                "mhc_allele_set_completeness": "complete",
                "mhc_typing_resolution": "multi_allele",
                "is_monoallelic": False,
                "is_predicted_restriction": True,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
                "is_ms_observation": True,
                "pmid": 42000002,
            },
            # 3. Uncurated row carrying raw IEDB evidence code (even if bool col absent/False)
            {
                "peptide": "RAWCODE",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_completeness": "untyped",
                "mhc_typing_resolution": "single_allele",
                "is_monoallelic": False,
                "is_predicted_restriction": False,
                "restriction_evidence": "unknown",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
                "is_ms_observation": True,
                "pmid": 42000003,
            },
            # 4. Curated monoallelic study with IEDB "Statistically inferred" code -> still EXACT!
            {
                "peptide": "MONOCUR",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_completeness": "complete",
                "mhc_typing_resolution": "single_allele",
                "is_monoallelic": True,
                "is_predicted_restriction": False,
                "restriction_evidence": "monoallelic",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
                "is_ms_observation": True,
                "pmid": 42000004,
            },
        ]
    )

    attr = attribute_peptides(
        ["PREDONLY", "PREDDONOR", "RAWCODE", "MONOCUR"],
        obs,
        requested_alleles=["HLA-A*02:01", "HLA-B*07:02"],
    ).set_index("peptide")

    assert attr.loc["PREDONLY", "ms_attribution_tier"] == ANY_MHC_PEPTIDE
    assert bool(attr.loc["PREDONLY", "is_predicted_restriction"]) is True
    assert attr.loc["PREDONLY", "restriction_evidence"] == "predicted"
    assert (
        attr.loc["PREDONLY", "mhc_restriction_evidence_code"]
        == "Statistically inferred by motif or alleles present"
    )

    assert attr.loc["PREDDONOR", "ms_attribution_tier"] == DONOR_SET_AMBIGUOUS
    assert attr.loc["PREDDONOR", "matched_requested_alleles"] == "HLA-A*02:01;HLA-B*07:02"
    assert bool(attr.loc["PREDDONOR", "is_predicted_restriction"]) is True

    assert attr.loc["RAWCODE", "ms_attribution_tier"] == ANY_MHC_PEPTIDE
    assert bool(attr.loc["RAWCODE", "is_predicted_restriction"]) is True

    assert attr.loc["MONOCUR", "ms_attribution_tier"] == EXACT_REQUESTED_MHC
    assert bool(attr.loc["MONOCUR", "is_predicted_restriction"]) is False
    assert attr.loc["MONOCUR", "restriction_evidence"] == "monoallelic"

    # Caller's own predicted_assignments can still promote PREDONLY to PREDICTED_RESTRICTION
    pred_attr = attribute_peptides(
        ["PREDONLY"],
        obs,
        requested_alleles=["HLA-A*02:01"],
        predicted_assignments=pd.DataFrame({"peptide": ["PREDONLY"], "allele": ["HLA-A*02:01"]}),
    )
    assert pred_attr.loc[0, "ms_attribution_tier"] == PREDICTED_RESTRICTION

    summary = summarize_peptide_attribution(attr.reset_index()).set_index("peptide")
    assert summary.loc["PREDONLY", "n_predicted_restriction_observations"] == 1
    assert bool(summary.loc["PREDONLY", "has_predicted_restriction"]) is True
    assert summary.loc["PREDONLY", "restriction_evidence_values"] == "predicted"
    assert summary.loc["MONOCUR", "n_predicted_restriction_observations"] == 0
    assert bool(summary.loc["MONOCUR", "has_predicted_restriction"]) is False
    assert summary.loc["MONOCUR", "restriction_evidence_values"] == "monoallelic"


def test_aggregate_handles_nullable_missing_values_and_preserves_unassigned_pmhc():
    """#1764: nullable pd.NA/None/NaN values are excluded from counts/lists, unassigned pMHC kept."""
    df_nullable = pd.DataFrame(
        {
            "peptide": pd.array(["ABC", "ABC"], dtype="string"),
            "mhc_restriction": pd.array(["A", pd.NA], dtype="string"),
            "pmid": pd.array([123, pd.NA], dtype="Int64"),
            "reference_iri": pd.array(["ref1", pd.NA], dtype="string"),
            "source_tissue": pd.array(["Liver", pd.NA], dtype="string"),
            "disease": pd.array(["healthy", pd.NA], dtype="string"),
            "cell_line_name": pd.array(["K562", pd.NA], dtype="string"),
            "is_monoallelic": pd.array([True, pd.NA], dtype="boolean"),
        }
    )
    pep = aggregate_per_peptide(df_nullable).iloc[0]
    assert int(pep["ms_hit_count"]) == 2
    assert pep["ms_exact_alleles"] == "A"
    assert pep["ms_alleles"] == "A"
    assert int(pep["ms_allele_count"]) == 1
    assert pep["ms_restriction_sets"] == "A"
    assert pep["ms_pmids"] == "123"
    assert int(pep["ms_pmid_count"]) == 1
    assert int(pep["ms_ref_count"]) == 1
    assert pep["ms_tissues"] == "Liver"
    assert pep["ms_diseases"] == "healthy"
    assert pep["ms_cell_lines"] == "K562"

    for fn in (aggregate_per_pmhc, aggregate_per_pmhc_with_refs):
        pmhc = fn(df_nullable)
        assert int(pmhc["ms_pmhc_hit_count"].sum()) == 2
        assert pmhc["mhc_restriction"].tolist() == ["A", ""]
        assert pmhc["ms_pmhc_hit_count"].tolist() == [1, 1]
        assert pmhc["ms_pmhc_ref_count"].tolist() == [1, 0]
        assert pmhc["ms_pmhc_pmid_count"].tolist() == [1, 0]
        assert pmhc["ms_pmhc_pmids"].tolist() == ["123", ""]

    # Mixed None, NaN, pd.NA, blank, and literal stringified "<NA>"/"nan" sentinels.
    df_mixed = pd.DataFrame(
        {
            "peptide": ["XYZ"] * 5,
            "mhc_restriction": ["HLA-A*02:01", None, float("nan"), "", "<NA>"],
            "pmid": [456.0, None, float("nan"), "", "<NA>"],
            "cell_line_name": ["HeLa", None, float("nan"), "nan", "<NA>"],
        }
    )
    pep_mixed = aggregate_per_peptide(df_mixed).iloc[0]
    assert int(pep_mixed["ms_hit_count"]) == 5
    assert pep_mixed["ms_exact_alleles"] == "HLA-A*02:01"
    assert pep_mixed["ms_alleles"] == "HLA-A*02:01"
    assert int(pep_mixed["ms_allele_count"]) == 1
    assert pep_mixed["ms_pmids"] == "456"
    assert int(pep_mixed["ms_pmid_count"]) == 1
    assert pep_mixed["ms_cell_lines"] == "HeLa"

    pmhc_mixed = aggregate_per_pmhc(df_mixed)
    assert pmhc_mixed["mhc_restriction"].tolist() == ["HLA-A*02:01", ""]
    assert pmhc_mixed["ms_pmhc_hit_count"].tolist() == [1, 4]


def test_aggregate_per_pmhc_ref_count_parity_and_pmid_fallback():
    """#1765: ms_pmhc_ref_count agrees across both pMHC aggregators when reference_iri exists."""
    # 1. Two reference IRIs with one missing PMID -> ref_count=2, pmid_count=1 in both.
    df_missing_pmid = pd.DataFrame(
        {
            "peptide": ["ABC", "ABC"],
            "mhc_restriction": ["A", "A"],
            "reference_iri": ["ref1", "ref2"],
            "pmid": ["123", ""],
        }
    )
    for fn in (aggregate_per_pmhc, aggregate_per_pmhc_with_refs):
        out = fn(df_missing_pmid)
        assert out["ms_pmhc_ref_count"].tolist() == [2]
        assert out["ms_pmhc_pmid_count"].tolist() == [1]
        assert out["ms_pmhc_pmids"].tolist() == ["123"]

    # 2. Two distinct reference IRIs sharing one PMID -> ref_count=2, pmid_count=1.
    df_shared_pmid = pd.DataFrame(
        {
            "peptide": ["ABC", "ABC"],
            "mhc_restriction": ["A", "A"],
            "reference_iri": ["ref1", "ref2"],
            "pmid": [123, 123],
        }
    )
    for fn in (aggregate_per_pmhc, aggregate_per_pmhc_with_refs):
        out = fn(df_shared_pmid)
        assert out["ms_pmhc_ref_count"].tolist() == [2]
        assert out["ms_pmhc_pmid_count"].tolist() == [1]

    # 3. Repeated rows for the same reference -> ref_count=1, pmid_count=1, hit_count=2.
    df_repeated = pd.DataFrame(
        {
            "peptide": ["ABC", "ABC"],
            "mhc_restriction": ["A", "A"],
            "reference_iri": ["ref1", "ref1"],
            "pmid": [123, 123],
        }
    )
    for fn in (aggregate_per_pmhc, aggregate_per_pmhc_with_refs):
        out = fn(df_repeated)
        assert out["ms_pmhc_ref_count"].tolist() == [1]
        assert out["ms_pmhc_pmid_count"].tolist() == [1]
        assert out["ms_pmhc_hit_count"].tolist() == [2]

    # 4. Evidence ordering agrees when reference_iri breaks a PMID tie.
    df_order = pd.DataFrame(
        {
            "peptide": ["ABC"] * 4,
            "mhc_restriction": ["HLA-A*01:01", "HLA-A*01:01", "HLA-A*02:01", "HLA-A*02:01"],
            "reference_iri": ["ref1", "ref1", "ref2", "ref3"],
            "pmid": [100, 100, 200, ""],
        }
    )
    for fn in (aggregate_per_pmhc, aggregate_per_pmhc_with_refs):
        out = fn(df_order)
        assert out["mhc_restriction"].tolist() == ["HLA-A*02:01", "HLA-A*01:01"]
        assert out["ms_pmhc_ref_count"].tolist() == [2, 1]
        assert out["ms_pmhc_pmid_count"].tolist() == [1, 1]

    # 5. Documented PMID-only fallback when reference_iri column is absent.
    df_pmid_only = pd.DataFrame(
        {
            "peptide": ["ABC", "ABC"],
            "mhc_restriction": ["A", "A"],
            "pmid": [100, 200],
        }
    )
    out_with_refs = aggregate_per_pmhc_with_refs(df_pmid_only)
    assert out_with_refs["ms_pmhc_ref_count"].tolist() == [2]
    assert out_with_refs["ms_pmhc_pmid_count"].tolist() == [2]
