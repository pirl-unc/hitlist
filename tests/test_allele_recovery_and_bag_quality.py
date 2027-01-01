"""Tests for bundle allele recovery, locus preservation, and bag-quality provenance (PR 2)."""

from __future__ import annotations

import pandas as pd

from hitlist import bundle_tables, curation, export, mhc_genotypes


def test_lookup_cell_line_genotype_strips_parenthetical_cell_type():
    a549 = mhc_genotypes.lookup_cell_line_genotype("A-549 cell (epithelial cell)", mhc_class="I")
    assert a549 is not None
    assert a549.name == "A549"
    assert "HLA-A*25:01" in a549.alleles

    jy = mhc_genotypes.lookup_cell_line_genotype("JY cell (B cell)", mhc_class="I")
    assert jy is not None
    assert jy.name == "JY"
    assert set(jy.alleles) == {"HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:02"}

    hek = mhc_genotypes.lookup_cell_line_genotype("HEK293 cell (epithelial cell)", mhc_class="I")
    assert hek is not None
    assert hek.name == "HEK293T"

    mcf7 = mhc_genotypes.lookup_cell_line_genotype(
        "MCF-7/LY2 cell (epithelial cell)", mhc_class="I"
    )
    assert mcf7 is not None
    assert mcf7.name == "MCF-7"

    # HLA-null and low-endogenous hosts remain strictly blocked even with parenthetical suffixes.
    assert (
        mhc_genotypes.lookup_cell_line_genotype("K-562 cell (lymphoblast)", mhc_class="I") is None
    )
    assert mhc_genotypes.lookup_cell_line_genotype("HMy2.C1R cell (B cell)", mhc_class="I") is None


def test_mhc_allele_provenance_vocabulary_includes_recovery_tiers():
    assert {
        "curated_sample_typing",
        "reference_cell_line_genotype",
        "reference_strain_genotype",
    } <= set(curation.MHC_ALLELE_PROVENANCE_VALUES)
    # None of the recovery tiers may trigger historical restriction promotion.
    assert not (
        {
            "curated_sample_typing",
            "reference_cell_line_genotype",
            "reference_strain_genotype",
        }
        & curation.CLASS_ONLY_CANDIDATE_PROVENANCES
    )


def test_recover_bundle_allele_sets_tiers_and_biological_guardrails():
    obs = pd.DataFrame(
        {
            "peptide": [
                "GILGFVFTL",  # 0: already typed -> untouched
                "NLVPMVATV",  # 1: blank restriction + host_mhc_types -> sample_allele_match
                "SLYNTVATL",  # 2: curated sample typing -> curated_sample_typing
                "KLQCVDLHV",  # 3: B2M KO arm -> MUST stay empty!
                "FMYSDFHFI",  # 4: A-549 cell (epithelial cell) -> reference_cell_line_genotype
                "YLEPGPVTA",  # 5: HeLa with engineered transfectant context -> MUST stay empty!
                "SIINFEKLA",  # 6: C57BL/6 mouse strain -> reference_strain_genotype
                "KAVYNFATM",  # 7: HeLa with incompatible reported HLA-A2 -> MUST stay empty!
                "AAAFKPVPL",  # 8: K562 null host -> MUST stay empty!
                "LQPFPQPQLPY",  # 9: CIITA KO Class II -> MUST stay empty!
            ],
            "mhc_class": ["I", "I", "I", "I", "I", "I", "I", "I", "I", "II"],
            "mhc_species": [
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Mus musculus",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
            ],
            "mhc_restriction": [
                "HLA-A*02:01",
                "",
                "",
                "",
                "HLA class I",
                "HLA class I",
                "H2 class I",
                "HLA-A2",
                "HLA class I",
                "HLA class II",
            ],
            "host_mhc_types": [
                "",
                "HLA-A*02:01;HLA-B*07:02",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            "mhc_allele_set": ["HLA-A*02:01"] + [""] * 9,
            "mhc_allele_provenance": ["exact"] + ["unmatched"] * 9,
            "mhc_allele_set_size": [1] + [0] * 9,
            "cell_line_name": [
                "",
                "",
                "HAP1",
                "HAP1",
                "A-549 cell (epithelial cell)",
                "HeLa",
                "",
                "HeLa",
                "K562",
                "JY",
            ],
            "cell_name": [""] * 10,
            "host": [
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
                "Mus musculus C57BL/6",
                "Homo sapiens",
                "Homo sapiens",
                "Homo sapiens",
            ],
            "attributed_sample_label": ["", "", "WT", "B2M_KO", "", "", "", "", "", ""],
        }
    )

    patterns_df = pd.DataFrame(
        {
            "mhc": [
                "",
                "",
                "HLA-A*02:01 HLA-B*40:01 HLA-C*03:04",
                "HLA-A*02:01 HLA-B*40:01 HLA-C*03:04",
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            "condition_knockout_genes": [
                "",
                "",
                "none",
                "B2M",
                "",
                "",
                "",
                "",
                "",
                "CIITA",
            ],
            "condition_mhc_context": [
                "",
                "",
                "",
                "",
                "",
                "monoallelic_transfectant",
                "",
                "",
                "",
                "",
            ],
            "sample_label": [
                "",
                "",
                "HAP1 WT",
                "HAP1 B2M KO",
                "",
                "HeLa transfectant",
                "",
                "",
                "",
                "JY CIITA KO",
            ],
        }
    )
    pattern_codes = pd.RangeIndex(len(obs)).to_numpy(dtype="int32")

    recovered = mhc_genotypes.recover_bundle_allele_sets(
        obs,
        patterns_df=patterns_df,
        pattern_codes=pattern_codes,
    )

    # 0: untouched
    assert recovered.loc[0, "mhc_allele_set"] == "HLA-A*02:01"
    assert recovered.loc[0, "mhc_allele_provenance"] == "exact"

    # 1: blank restriction + host_mhc_types -> sample_allele_match; mhc_restriction stays blank!
    assert recovered.loc[1, "mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02"
    assert recovered.loc[1, "mhc_allele_provenance"] == "sample_allele_match"
    assert recovered.loc[1, "mhc_restriction"] == ""

    # 2: curated sample typing
    assert recovered.loc[2, "mhc_allele_set"] == "HLA-A*02:01;HLA-B*40:01;HLA-C*03:04"
    assert recovered.loc[2, "mhc_allele_provenance"] == "curated_sample_typing"
    assert int(recovered.loc[2, "mhc_allele_set_size"]) == 3

    # 3: B2M KO blocked
    assert recovered.loc[3, "mhc_allele_set"] == ""
    assert recovered.loc[3, "mhc_allele_provenance"] == "unmatched"

    # 4: A-549 cell (epithelial cell) recovered from reference_mhc_genotypes.yaml
    assert "HLA-A*25:01" in recovered.loc[4, "mhc_allele_set"]
    assert recovered.loc[4, "mhc_allele_provenance"] == "reference_cell_line_genotype"

    # 5: engineered MHC transfectant blocked from endogenous HeLa backfill
    assert recovered.loc[5, "mhc_allele_set"] == ""

    # 6: C57BL/6 strain recovered
    assert set(recovered.loc[6, "mhc_allele_set"].split(";")) >= {"H2-D*b", "H2-K*b"}
    assert recovered.loc[6, "mhc_allele_provenance"] == "reference_strain_genotype"

    # 7: incompatible reported serotype HLA-A2 blocks endogenous HeLa (A*68:02)
    assert recovered.loc[7, "mhc_allele_set"] == ""

    # 8: K562 null host stays empty
    assert recovered.loc[8, "mhc_allele_set"] == ""

    # 9: CIITA KO blocks Class II JY backfill
    assert recovered.loc[9, "mhc_allele_set"] == ""


def test_annotate_allele_bag_quality_locus_pairing_completeness_and_predicted():
    obs = pd.DataFrame(
        {
            "peptide": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
            "mhc_class": ["I", "II", "II", "II", "I", "I", "I"],
            "mhc_allele_set": [
                "HLA-A*02:01",  # monoallelic Class I, complete, predicted!
                "HLA-DPA1*01:03/DPB1*04:01",  # paired alpha/beta Class II
                "HLA-DRB1*04:01",  # beta-only with monomorphic DRA
                "HLA-DQB1*03:01",  # beta-only with ambiguous DQA1
                ";".join(f"HLA-A*0{i}:01" for i in range(1, 5)),  # >2 HLA-A in pmid_class_pool
                "",  # Saha locus-only!
                "",  # totally untyped class-only
            ],
            "mhc_allele_provenance": [
                "exact",
                "exact",
                "exact",
                "exact",
                "pmid_class_pool",
                "unmatched",
                "unmatched",
            ],
            "mhc_restriction": [
                "HLA-A*02:01",
                "HLA-DPA1*01:03/DPB1*04:01",
                "HLA-DRB1*04:01",
                "HLA-DQB1*03:01",
                "HLA class I",
                "Saha class I",
                "HLA class I",
            ],
            "host_mhc_types": ["", "", "", "", "", "", ""],
            "restriction_evidence": [
                "predicted",
                "experimental",
                "monoallelic",
                "experimental",
                "unknown",
                "unknown",
                "unknown",
            ],
        }
    )
    patterns_df = pd.DataFrame({"mhc": ["", "", "", "", "", "Saha-UA Saha-UB Saha-UC Saha-UD", ""]})
    pattern_codes = pd.RangeIndex(len(obs)).to_numpy(dtype="int32")

    ann = mhc_genotypes.annotate_allele_set_quality(
        obs,
        patterns_df=patterns_df,
        pattern_codes=pattern_codes,
    )

    assert ann["mhc_typing_resolution"].astype(str).tolist() == [
        "single_allele",
        "single_allele",
        "single_allele",
        "single_allele",
        "multi_allele",
        "locus_only",
        "class_only",
    ]
    assert ann["allele_pairing_status"].astype(str).tolist() == [
        "single_chain_class_i",
        "paired_alpha_beta",
        "beta_only_inferred_monomorphic_alpha",
        "beta_only_ambiguous_alpha",
        "single_chain_class_i",
        "untyped",
        "untyped",
    ]
    assert ann["mhc_allele_set_completeness"].astype(str).tolist() == [
        "complete",
        "complete",
        "complete",
        "complete",
        "pooled_or_over_diploid",
        "untyped",
        "untyped",
    ]
    assert ann["mhc_locus_set"].astype(str).tolist()[5] == "Saha-UA;Saha-UB;Saha-UC;Saha-UD"
    assert ann["is_predicted_restriction"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]

    # Sample summary table carries allele-set quality columns too.
    samples = bundle_tables.build_samples_table(ann, include_curated_conditions=False)
    for col in (
        "mhc_locus_set",
        "mhc_typing_resolution",
        "mhc_allele_set_completeness",
        "allele_pairing_status",
        "has_predicted_restriction",
    ):
        assert col in samples.columns
    assert (
        bool(
            samples.loc[
                samples["mhc_allele_set"] == "HLA-A*02:01", "has_predicted_restriction"
            ].iloc[0]
        )
        is True
    )


def test_export_attribute_patterns_then_recover_on_minimal_frame(_isolated_curation_root):
    (_isolated_curation_root / "pmid_overrides.yaml").write_text("[]\n", encoding="utf-8")
    obs = pd.DataFrame(
        {
            "pmid": [999999],
            "peptide": ["GILGFVFTL"],
            "mhc_class": ["I"],
            "mhc_species": ["Homo sapiens"],
            "mhc_restriction": ["HLA class I"],
            "mhc_allele_set": [""],
            "mhc_allele_provenance": ["unmatched"],
            "mhc_allele_set_size": [0],
            "cell_line_name": ["JY cell (B cell)"],
        }
    )
    pats, codes = export.attribute_observation_condition_patterns(obs)
    rec = mhc_genotypes.recover_bundle_allele_sets(obs, patterns_df=pats, pattern_codes=codes)
    assert rec.loc[0, "mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"
    assert rec.loc[0, "mhc_allele_provenance"] == "reference_cell_line_genotype"


def test_allele_set_completeness_terminology_and_compat_aliases_1053():
    assert mhc_genotypes.MHC_TYPING_RESOLUTION_VALUES == (
        "single_allele",
        "multi_allele",
        "serotype_only",
        "locus_only",
        "class_only",
        "unknown",
    )
    assert mhc_genotypes.MHC_ALLELE_CARDINALITY_VALUES == mhc_genotypes.MHC_TYPING_RESOLUTION_VALUES
    assert "mhc_typing_resolution" in mhc_genotypes.ALLELE_SET_QUALITY_COLUMNS
    assert "mhc_allele_cardinality" not in mhc_genotypes.ALLELE_SET_QUALITY_COLUMNS
    assert "mhc_allele_set_completeness" in mhc_genotypes.ALLELE_SET_QUALITY_COLUMNS
    assert "mhc_bag_completeness" not in mhc_genotypes.ALLELE_SET_QUALITY_COLUMNS
    assert mhc_genotypes.ALLELE_BAG_QUALITY_COLUMNS == mhc_genotypes.ALLELE_SET_QUALITY_COLUMNS
    assert (
        mhc_genotypes.MHC_BAG_COMPLETENESS_VALUES
        == mhc_genotypes.MHC_ALLELE_SET_COMPLETENESS_VALUES
    )
    assert mhc_genotypes.annotate_allele_bag_quality is mhc_genotypes.annotate_allele_set_quality
    assert mhc_genotypes._classify_bag_quality is mhc_genotypes._classify_allele_set_quality


def test_typing_resolution_and_completeness_fixes_1055():
    """Verify #1055 typing resolution ladder, partial_subset, non-IPD alleles, and host scoping."""
    # 1. Serotype-only, locus-only, class-only, and unknown typing resolutions
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "", "unmatched", "", "", mhc_class="I", mhc_restriction="HLA-A24"
    )
    assert (res, comp) == ("serotype_only", "untyped")

    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "", "unmatched", "", "", mhc_class="I", mhc_restriction="HLA class I", serotypes="HLA-B7"
    )
    assert (res, comp) == ("serotype_only", "untyped")

    # Serotypes carried in host_mhc_types (e.g. PMID 29557506 Tübingen biobank) -> serotype_only
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "",
        "unmatched",
        "HLA-A1;HLA-A11;HLA-B15;HLA-B35",
        "",
        mhc_class="I",
        mhc_restriction="HLA class I",
    )
    assert (res, comp) == ("serotype_only", "untyped")

    # Cross-class serotype in host_mhc_types does not promote Class II row to serotype_only
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "",
        "unmatched",
        "HLA-A1;HLA-B35",
        "",
        mhc_class="II",
        mhc_restriction="HLA class II",
    )
    assert (res, comp) == ("class_only", "untyped")

    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "", "unmatched", "", "", mhc_class="II", mhc_restriction="HLA-DR"
    )
    assert (res, comp) == ("locus_only", "untyped")

    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "", "unmatched", "", "", mhc_class="I", mhc_restriction="HLA class I"
    )
    assert (res, comp) == ("class_only", "untyped")

    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "", "unmatched", "", "", mhc_class="", mhc_restriction=""
    )
    assert (res, comp) == ("unknown", "untyped")

    # 2. partial_subset completeness via mhc_basis="partial_subset"
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-DRB1*01:02",
        "sample_allele_match",
        "",
        "",
        mhc_class="II",
        mhc_basis="partial_subset",
    )
    assert (res, comp) == ("single_allele", "partial_subset")

    # Exact single-allele attribution stays complete even if host typing was partial_subset
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-A*02:01",
        "exact",
        "",
        "",
        mhc_class="I",
        mhc_basis="partial_subset",
    )
    assert (res, comp) == ("single_allele", "complete")

    # Complete reference cell-line genotype on another class stays complete even on a I+II
    # partial_subset arm (e.g. HeLa-CIITA Class I complete vs Class II DRB1-only partial_subset)
    res, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-A*68:02;HLA-B*15:03;HLA-C*12:03",
        "reference_cell_line_genotype",
        "",
        "",
        mhc_class="I",
        mhc_basis="partial_subset",
    )
    assert (res, comp) == ("multi_allele", "complete")

    # 3. Valid non-IPD-accessioned mouse, chicken, and engineered mutant alleles are NOT partial!
    for allele_set, mhc_class, expected_pair in (
        ("H2-AA*b/AB*b", "II", "paired_alpha_beta"),
        ("Gaga-BF1*21:01;Gaga-BF2*21:01", "I", "single_chain_class_i"),
        ("HLA-B*27:05 C67S mutant", "I", "single_chain_class_i"),
    ):
        res, comp, pair = mhc_genotypes._classify_allele_set_quality(
            allele_set,
            "exact" if ";" not in allele_set else "sample_allele_match",
            "",
            "",
            mhc_class=mhc_class,
        )
        assert comp == "complete", f"Expected complete for {allele_set}, got {comp}"
        assert pair == expected_pair

    # 4. host_mhc_types dropped-token check is class-scoped and skipped on single-allele rows
    # Exact HLA-A*02:01 with unresolved B47 or cross-class DR1 in host_mhc_types -> complete
    _, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-A*02:01",
        "exact",
        "HLA-A*02:01;HLA-B47;HLA-DR1",
        "",
        mhc_class="I",
    )
    assert comp == "complete"

    # Class I sample_allele_match with Class II serotype HLA-DR1 in host_mhc_types -> complete
    _, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-A*02:01;HLA-B*07:02",
        "sample_allele_match",
        "HLA-A*02:01;HLA-B*07:02;HLA-DR1",
        "",
        mhc_class="I",
    )
    assert comp == "complete"

    # Class I sample_allele_match with unresolved same-class serotype HLA-B47 -> partial_unresolved_tokens
    _, comp, _ = mhc_genotypes._classify_allele_set_quality(
        "HLA-A*02:01;HLA-B*07:02",
        "sample_allele_match",
        "HLA-A*02:01;HLA-B*07:02;HLA-B47",
        "",
        mhc_class="I",
    )
    assert comp == "partial_unresolved_tokens"

    # Authoritative curated_sample_typing / peptide_attribution supersedes noisy IEDB host_mhc_types
    for prov in ("curated_sample_typing", "peptide_attribution"):
        _, comp, _ = mhc_genotypes._classify_allele_set_quality(
            "HLA-A*01:01;HLA-A*02:01;HLA-B*07:02;HLA-B*08:01;HLA-C*07:01;HLA-C*07:02",
            prov,
            "HLA-A*01:01;HLA-B51;HLA-A*02:01",
            "",
            mhc_class="I",
        )
        assert comp == "complete"

    # 5. Curated PMID overrides for 35623660 (HCT-15) and 36215666 (HeLa-CIITA)
    from hitlist import curation

    overrides = curation.load_pmid_overrides()
    ov_35623660 = overrides[35623660]
    hct_sample = ov_35623660["ms_samples"][0]
    assert hct_sample["mhc_basis"] == "sample_typing"
    assert set(hct_sample["mhc"].split()) == {
        "HLA-A*02:01",
        "HLA-A*24:02",
        "HLA-B*08:01",
        "HLA-B*35:01",
        "HLA-C*04:01",
        "HLA-C*07:06",
    }

    ov_36215666 = overrides[36215666]
    assert all(s.get("mhc_basis") == "partial_subset" for s in ov_36215666["ms_samples"])


def test_predicted_restriction_does_not_collapse_allele_set_1067():
    """#1067: predicted non-monoallelic MS rows recover full host/cell-line genotypes
    instead of collapsing mhc_allele_set to size 1 (exact)."""
    from hitlist.curation import expand_allele_set

    hla_atlas_host = (
        "HLA-A*01:01; HLA-A*24:02; HLA-B*08:01; HLA-B*41:01; HLA-C*07:01; HLA-C*17:01; "
        "HLA-DRB1*03:01; HLA-DRB1*04:05"
    )
    # 1. expand_allele_set preserves class-filtered multi-allele host_mhc_types
    aset_c1, prov_c1, sz_c1 = expand_allele_set(
        "HLA-A*01:01",
        hla_atlas_host,
        pmid=33858848,
        mhc_class="I",
        predicted_restriction=True,
    )
    assert prov_c1 == "sample_allele_match"
    assert sz_c1 == 6
    assert aset_c1 == "HLA-A*01:01;HLA-A*24:02;HLA-B*08:01;HLA-B*41:01;HLA-C*07:01;HLA-C*17:01"

    aset_c2, prov_c2, sz_c2 = expand_allele_set(
        "HLA-DRB1*03:01",
        hla_atlas_host,
        pmid=33858848,
        mhc_class="II",
        predicted_restriction=True,
    )
    assert prov_c2 == "sample_allele_match"
    assert sz_c2 == 2
    assert aset_c2 == "HLA-DRB1*03:01;HLA-DRB1*04:05"

    # Without host_mhc_types, predicted_restriction=True stays unmatched (no exact collapse)
    assert expand_allele_set(
        "HLA-A*02:01", "", pmid=32897882, mhc_class="I", predicted_restriction=True
    ) == ("", "unmatched", 0)
    # Non-predicted exact restriction still resolves to ("exact", 1)
    assert expand_allele_set(
        "HLA-A*02:01", hla_atlas_host, pmid=999999, mhc_class="I", predicted_restriction=False
    ) == ("HLA-A*02:01", "exact", 1)

    # 2. recover_bundle_allele_sets + annotate_allele_set_quality uncollapse legacy rows
    obs = pd.DataFrame(
        [
            # Collapsed predicted row WITH host_mhc_types -> recover full 6-allele donor set
            {
                "pmid": 33858848,
                "peptide": "ATESTPEPK",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*01:01",
                "serotypes": "HLA-A1",
                "host_mhc_types": hla_atlas_host,
                "mhc_allele_set": "HLA-A*01:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "cell_line_name": "",
                "cell_name": "",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": False,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
            },
            # Collapsed predicted row WITHOUT host_mhc_types, WITH known cell line (JY)
            {
                "pmid": 32897882,
                "peptide": "GILGFVFTL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "serotypes": "HLA-A2",
                "host_mhc_types": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "cell_line_name": "JY cell (B cell)",
                "cell_name": "JY",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": False,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
            },
            # Collapsed predicted row with NO host_mhc_types and NO known cell line -> untyped/class_only
            {
                "pmid": 32897882,
                "peptide": "NLLQHLIGL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "serotypes": "HLA-A2",
                "host_mhc_types": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "cell_line_name": "epithelial cell",
                "cell_name": "epithelial cell",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": False,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
            },
            # Curated monoallelic row stays exact + complete untouched
            {
                "pmid": 31844290,
                "peptide": "SLLQHLIGL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "serotypes": "HLA-A2",
                "host_mhc_types": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "cell_line_name": "B721.221",
                "cell_name": "B721.221",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": True,
                "restriction_evidence": "monoallelic",
                "mhc_restriction_evidence_code": "Statistically inferred by motif or alleles present",
            },
        ]
    )
    rec = mhc_genotypes.recover_bundle_allele_sets(obs)
    ann = mhc_genotypes.annotate_allele_set_quality(rec)

    # Row 0: recovered 6-allele host genotype, predicted mhc_restriction preserved
    assert ann.loc[0, "mhc_restriction"] == "HLA-A*01:01"
    assert ann.loc[0, "mhc_allele_set_size"] == 6
    assert ann.loc[0, "mhc_allele_provenance"] == "sample_allele_match"
    assert ann.loc[0, "mhc_allele_set_completeness"] == "complete"
    assert ann.loc[0, "mhc_typing_resolution"] == "multi_allele"
    assert bool(ann.loc[0, "is_predicted_restriction"]) is True

    # Row 1: recovered JY cell-line genotype
    assert ann.loc[1, "mhc_restriction"] == "HLA-A*02:01"
    assert ann.loc[1, "mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"
    assert ann.loc[1, "mhc_allele_provenance"] == "reference_cell_line_genotype"
    assert ann.loc[1, "mhc_allele_set_completeness"] == "complete"
    assert ann.loc[1, "mhc_typing_resolution"] == "multi_allele"

    # Row 2: no genotype available -> cleared to unmatched / untyped / class_only
    assert ann.loc[2, "mhc_restriction"] == "HLA-A*02:01"
    assert ann.loc[2, "mhc_allele_set"] == ""
    assert ann.loc[2, "mhc_allele_provenance"] == "unmatched"
    assert ann.loc[2, "mhc_allele_set_size"] == 0
    assert ann.loc[2, "mhc_allele_set_completeness"] == "untyped"
    assert ann.loc[2, "mhc_typing_resolution"] == "class_only"
    assert bool(ann.loc[2, "is_predicted_restriction"]) is True

    # Row 3: curated monoallelic stays untouched
    assert ann.loc[3, "mhc_allele_set"] == "HLA-A*02:01"
    assert ann.loc[3, "mhc_allele_provenance"] == "exact"
    assert ann.loc[3, "mhc_allele_set_size"] == 1
    assert ann.loc[3, "mhc_allele_set_completeness"] == "complete"
    assert bool(ann.loc[3, "is_predicted_restriction"]) is False


def test_predicted_restriction_review_edge_cases_1068():
    """PR #1068 review follow-ups: shared mask consistency, predicted serotype not narrowing
    recovered genotypes, and expand_allele_set class-filter fallback to host_mhc_types."""
    from hitlist.curation import expand_allele_set

    # 1. expand_allele_set falls back from wrong-class attributed_alleles to host_mhc_types
    aset, prov, sz = expand_allele_set(
        "HLA-DRB1*03:01",
        "HLA-DRB1*03:01;HLA-DRB1*04:05",
        pmid=33858848,
        mhc_class="II",
        attributed_alleles=frozenset({"HLA-A*02:01", "HLA-B*07:02"}),
        predicted_restriction=True,
    )
    assert (aset, prov, sz) == ("HLA-DRB1*03:01;HLA-DRB1*04:05", "sample_allele_match", 2)

    # 2. Predicted serotype/gene restriction does NOT narrow recovered cell-line genotype,
    #    and shared _predicted_restriction_mask respects is_monoallelic & pre-existing bool flag
    obs = pd.DataFrame(
        [
            # Predicted serotype HLA-A2 on JY -> must recover full JY genotype (A*02:01;B*07:02;C*07:02)
            {
                "pmid": 999999,
                "peptide": "GILGFVFTL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A2",
                "serotypes": "HLA-A2",
                "host_mhc_types": "",
                "mhc_allele_set": "",
                "mhc_allele_provenance": "unmatched",
                "mhc_allele_set_size": 0,
                "cell_line_name": "JY cell (B cell)",
                "cell_name": "JY",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": False,
                "is_predicted_restriction": True,
                "restriction_evidence": "unknown",
                "mhc_restriction_evidence_code": "",
            },
            # Monoallelic row with restriction_evidence="predicted" still never flagged predicted
            {
                "pmid": 999999,
                "peptide": "SLLQHLIGL",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_restriction": "HLA-A*02:01",
                "serotypes": "HLA-A2",
                "host_mhc_types": "",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_allele_provenance": "exact",
                "mhc_allele_set_size": 1,
                "cell_line_name": "B721.221",
                "cell_name": "B721.221",
                "host": "Homo sapiens",
                "attributed_sample_label": "",
                "is_monoallelic": True,
                "is_predicted_restriction": True,
                "restriction_evidence": "predicted",
                "mhc_restriction_evidence_code": "",
            },
        ]
    )
    rec = mhc_genotypes.recover_bundle_allele_sets(obs)
    ann = mhc_genotypes.annotate_allele_set_quality(rec)

    assert ann.loc[0, "mhc_allele_set"] == "HLA-A*02:01;HLA-B*07:02;HLA-C*07:02"
    assert ann.loc[0, "mhc_allele_provenance"] == "reference_cell_line_genotype"
    assert bool(ann.loc[0, "is_predicted_restriction"]) is True

    assert ann.loc[1, "mhc_allele_set"] == "HLA-A*02:01"
    assert ann.loc[1, "mhc_allele_provenance"] == "exact"
    assert bool(ann.loc[1, "is_predicted_restriction"]) is False


def test_bundle_recovery_excludes_unresolved_c07_only_when_relevant():
    obs = pd.DataFrame(
        {
            "cell_line_name": ["HCT-15"] * 4,
            "mhc_class": ["I"] * 4,
            "mhc_restriction": ["", "HLA-C", "HLA-A", ""],
            "host_mhc_types": ["", "", "", "HLA-C*07:06"],
            "mhc_allele_set": [""] * 4,
        }
    )
    out = mhc_genotypes.recover_bundle_allele_sets(obs)
    assert list(out["mhc_allele_set"]) == ["", "", "HLA-A*02:01;HLA-A*24:02", "HLA-C*07:06"]
