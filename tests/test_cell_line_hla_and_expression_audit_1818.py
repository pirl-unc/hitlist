"""Comprehensive post-addition audit tests for cell-line HLA genotypes and expression sources (#1818, #1821)."""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict

import pytest

from hitlist import downloads
from hitlist.builder import _iter_hpa_cell_line_tpm_batches, build_line_expression
from hitlist.line_expression import (
    HPA_V24_CELL_LINE_SOURCE_ID,
    load_cell_line_expression_catalog,
    load_expression_source_metadata,
    load_line_expression,
    load_line_expression_sources,
    resolve_line_key,
    resolve_sample_expression_anchor,
)
from hitlist.mhc_genotypes import (
    load_reference_mhc_genotypes,
    lookup_cell_line_genotype,
    normalize_mhc_token,
)

# ── 1. Cell-line HLA Genotype Audit (#1818) ─────────────────────────────────


def test_reference_mhc_genotypes_coverage_schema_and_zero_collisions():
    doc = load_reference_mhc_genotypes()
    cell_lines = doc["cell_lines"]
    strains = doc["strains"]

    assert len(cell_lines) >= 1500
    assert len(strains) >= 17

    allowed_methods = {
        "gold_reference_panel",
        "molecular_sbt",
        "rnaseq_hla_typing_multi_study",
        "rnaseq_hla_typing",
        "literature_curated",
        "inbred_strain_derived",
    }
    allowed_confidences = {"high", "medium"}

    syn_owners: dict[str, set[str]] = defaultdict(set)
    n_murine = 0
    for name, entry in cell_lines.items():
        assert isinstance(name, str) and name.strip()
        sp = entry.get("species")
        assert sp in {"Homo sapiens", "Mus musculus"}, f"{name}: unexpected species {sp!r}"
        if sp == "Mus musculus":
            n_murine += 1
        cvcl = entry.get("cvcl")
        assert cvcl and re.fullmatch(r"CVCL_[A-Z0-9]+", str(cvcl)), f"{name}: bad cvcl {cvcl!r}"
        method = entry.get("typing_method")
        assert method in allowed_methods, f"{name}: invalid typing_method {method!r}"
        conf = entry.get("typing_confidence")
        assert conf in allowed_confidences, f"{name}: invalid typing_confidence {conf!r}"
        assert entry.get("evidence_reference"), f"{name}: missing evidence_reference"
        syns = entry.get("synonyms") or []
        assert syns, f"{name}: missing synonyms"
        for s in syns:
            syn_owners[str(s).strip().casefold()].add(name)

        # Single-study RNA-seq must NEVER populate Class II alleles (#1818 audit rule).
        if method == "rnaseq_hla_typing":
            assert not (entry.get("class_ii_alleles") or []), (
                f"{name}: single-study RNA-seq must not populate class_ii_alleles"
            )
        # MHC-I-null lines must NEVER carry Class I alleles.
        if entry.get("mhc_null_class_i"):
            assert not (entry.get("class_i_alleles") or []), (
                f"{name}: mhc_null_class_i=true must have empty class_i_alleles"
            )

    assert n_murine >= 23
    collisions = {s: sorted(owners) for s, owners in syn_owners.items() if len(owners) > 1}
    assert not collisions, (
        f"Cell-line synonym collisions in reference_mhc_genotypes.yaml: {collisions}"
    )


@pytest.mark.integration
def test_all_human_hla_alleles_exist_in_mhcseqs():
    """Every curated human HLA allele (including both chains of Class II pairs)
    must parse as an exact mhcgnomes molecule AND exist in mhcseqs."""
    import mhcseqs

    df = mhcseqs.load_sequences_dataframe()
    valid_two_field = set(df["two_field_allele"].dropna().astype(str).str.strip())
    for a in list(valid_two_field):
        if a.startswith("HLA-"):
            norm = normalize_mhc_token(a)
            if norm.is_exact_molecule and norm.canonical:
                valid_two_field.add(norm.canonical)

    doc = load_reference_mhc_genotypes()
    missing: list[tuple[str, str]] = []
    for name, entry in doc["cell_lines"].items():
        if entry.get("species") != "Homo sapiens":
            continue
        for field in ("class_i_alleles", "class_ii_alleles"):
            for allele in entry.get(field) or ():
                norm = normalize_mhc_token(allele)
                assert norm.is_exact_molecule and norm.canonical == allele, (
                    f"{name}.{field}: {allele!r} not canonical exact"
                )
                if "/" in allele:
                    alpha, beta = allele.split("/", 1)
                    if not beta.startswith("HLA-"):
                        beta = f"HLA-{beta}"
                    for chain in (alpha, beta):
                        if chain not in valid_two_field:
                            missing.append((name, chain))
                elif allele not in valid_two_field:
                    missing.append((name, allele))
    assert not missing, f"Curated HLA alleles absent from mhcseqs: {missing[:20]}"


def test_issue_1818_benchmark_lines_upgrades_b2m_null_and_murine():
    # All 7 #1818 lines
    expected_ci = {
        "COLO829": ("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01"),
        "SKMEL30": (
            "HLA-A*01:01",
            "HLA-A*02:01",
            "HLA-B*08:01",
            "HLA-B*44:02",
            "HLA-C*05:01",
            "HLA-C*07:01",
        ),
        "COLO 829": ("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01"),
        "HCC1395": ("HLA-A*29:02", "HLA-B*08:01", "HLA-B*45:01", "HLA-C*06:02", "HLA-C*07:01"),
        "HepG2": (
            "HLA-A*02:01",
            "HLA-A*24:02",
            "HLA-B*35:14",
            "HLA-B*51:01",
            "HLA-C*04:01",
            "HLA-C*16:02",
        ),
        "TC-797": ("HLA-A*02:01", "HLA-B*07:06", "HLA-B*18:01", "HLA-C*05:01", "HLA-C*07:02"),
        "PER403": (
            "HLA-A*02:01",
            "HLA-A*24:02",
            "HLA-B*08:01",
            "HLA-B*35:01",
            "HLA-C*04:01",
            "HLA-C*07:01",
        ),
        "10-15": (
            "HLA-A*02:01",
            "HLA-A*03:01",
            "HLA-B*27:02",
            "HLA-B*35:01",
            "HLA-C*02:02",
            "HLA-C*03:03",
        ),
        "14169": (
            "HLA-A*02:01",
            "HLA-A*29:02",
            "HLA-B*07:02",
            "HLA-B*44:02",
            "HLA-C*05:01",
            "HLA-C*07:02",
        ),
    }
    for query, alleles in expected_ci.items():
        m = lookup_cell_line_genotype(query, mhc_class="I")
        assert m is not None, f"{query} did not resolve"
        assert m.alleles == alleles, f"{query}: {m.alleles} != {alleles}"
        assert m.cvcl.startswith("CVCL_")
        assert m.typing_method
        assert m.typing_confidence in {"high", "medium"}

    # Hep-G2 & HCC1395 Class II
    hep_ii = lookup_cell_line_genotype("Hep-G2", mhc_class="II")
    assert hep_ii is not None
    assert set(hep_ii.alleles) == {
        "HLA-DRB1*13:02",
        "HLA-DRB1*16:02",
        "HLA-DQA1*01:02/DQB1*05:02",
        "HLA-DQA1*01:02/DQB1*06:04",
    }
    hcc_ii = lookup_cell_line_genotype("HCC1395", mhc_class="II")
    assert hcc_ii is not None and set(hcc_ii.alleles) == {"HLA-DRB1*03:01", "HLA-DRB1*04:05"}

    # 4 IPD-IMGT/DSMZ upgrades
    bv_ii = lookup_cell_line_genotype("BV-173", mhc_class="II")
    assert bv_ii is not None and "HLA-DRB1*13:02" in bv_ii.alleles
    aw_ii = lookup_cell_line_genotype("AWELLS", mhc_class="II")
    assert aw_ii is not None and "HLA-DPA1*01:03/DPB1*14:01" in aw_ii.alleles
    ber_ii = lookup_cell_line_genotype("BER", mhc_class="II")
    assert ber_ii is not None and "HLA-DPA1*01:03/DPB1*02:01" in ber_ii.alleles
    abo_ii = lookup_cell_line_genotype("31227ABO", mhc_class="II")
    assert abo_ii is not None and {"HLA-DRB1*14:54", "HLA-DQA1*01:04/DQB1*05:03"} <= set(
        abo_ii.alleles
    )

    # B2M-null safety
    for null_line in ("K562", "721.221", "Daudi", "NCI-H2347"):
        assert lookup_cell_line_genotype(null_line, mhc_class="I") is None
    daudi_ii = lookup_cell_line_genotype("Daudi", mhc_class="II")
    assert daudi_ii is not None and "HLA-DRB1*13:01" in daudi_ii.alleles

    # CLS tainted-locus recovery: bogus CLS alleles rejected, clean partner source wins
    mv411 = lookup_cell_line_genotype("MV4-11", mhc_class="I")
    assert mv411 is not None and {"HLA-A*03:01", "HLA-A*68:01"} <= set(mv411.alleles)
    namalwa = lookup_cell_line_genotype("Namalwa", mhc_class="I")
    assert namalwa is not None and {
        "HLA-A*03:01",
        "HLA-A*68:02",
        "HLA-B*07:02",
        "HLA-B*49:01",
    } <= set(namalwa.alleles)
    plc = lookup_cell_line_genotype("PLC/PRF/5", mhc_class="I")
    assert plc is not None and {"HLA-A*03:01", "HLA-A*33:03"} <= set(plc.alleles)

    # Contaminated/misidentified lines must be excluded
    reg_cvcls = {str(v.get("cvcl")) for v in load_reference_mhc_genotypes()["cell_lines"].values()}
    for bad_cvcl in ("CVCL_1906", "CVCL_0372", "CVCL_1909", "CVCL_1907"):  # HEp-2, KB, WISH, Int407
        assert bad_cvcl not in reg_cvcls

    # GM12878 / NA12878 (ENCODE Tier-1 EBV-LCL, 1000 Genomes PMID 30364758)
    gm_i = lookup_cell_line_genotype("GM12878", mhc_class="I")
    assert gm_i is not None and gm_i.alleles == (
        "HLA-A*01:01",
        "HLA-A*11:01",
        "HLA-B*08:01",
        "HLA-B*56:01",
        "HLA-C*01:02",
        "HLA-C*07:01",
    )
    gm_ii = lookup_cell_line_genotype("NA12878", mhc_class="II")
    assert gm_ii is not None and {"HLA-DRB1*01:01", "HLA-DRB1*03:01", "HLA-DQB1*02:01"} <= set(
        gm_ii.alleles
    )

    # Murine inbred-strain lines including recombinant H2-a (YAC-1) and H2-k (L-929)
    assert lookup_cell_line_genotype("MC38", mhc_class="I").alleles == ("H2-Db", "H2-Kb")  # type: ignore[union-attr]
    assert lookup_cell_line_genotype("CT26", mhc_class="I").alleles == ("H2-Dd", "H2-Kd", "H2-Ld")  # type: ignore[union-attr]
    assert lookup_cell_line_genotype("L-929", mhc_class="I").alleles == ("H2-Dk", "H2-Kk")  # type: ignore[union-attr]
    assert lookup_cell_line_genotype("YAC-1", mhc_class="I").alleles == ("H2-Dd", "H2-Kk", "H2-Ld")  # type: ignore[union-attr]
    assert lookup_cell_line_genotype("YAC-1", mhc_class="II").alleles == ("H2-IAk", "H2-IEk")  # type: ignore[union-attr]


# ── 2. Expression Sources & Methods Metadata Audit (#1821) ──────────────────


def test_expression_sources_declarative_methods_metadata_audit_1821():
    sources = load_line_expression_sources()
    meta = load_expression_source_metadata()

    required_fields = (
        "species",
        "backend",
        "modality",
        "quantity_type",
        "denominator_scope",
        "quantifier",
        "quantifier_version",
        "library_prep",
        "strandedness",
        "genome_build",
        "reference_annotation",
        "aggregation",
        "license",
    )
    for src in sources:
        sid = src["source_id"]
        assert sid in meta, f"missing metadata for {sid}"
        m = meta[sid]
        for fld in required_fields:
            assert m.get(fld), f"{sid}: empty metadata field {fld!r}"
            if src.get("build_status") != "placeholder":
                assert m[fld] != "unknown", f"{sid}: active source has unknown {fld!r}"

    # Verify all 7 #1821 metadata fixes explicitly
    assert meta["DepMap_24Q4_gene"]["quantity_type"] == "tpm"
    assert meta["DepMap_24Q4_gene"]["denominator_scope"] == "protein_coding_subset_of_full_tpm"
    assert meta["DepMap_24Q4_gene"]["reference_annotation"] == "GENCODE_v29"
    assert meta["DepMap_24Q4_gene"]["strandedness"] == "mixed_library_unstranded_quant"
    assert meta["DepMap_24Q4_HAP1_gene"]["quantity_type"] == "tpm"
    assert meta["DepMap_24Q4_HAP1_gene"]["reference_annotation"] == "GENCODE_v29"

    assert meta["ENCODE_GM12878_polyA_rnaseq"]["genome_build"] == "GRCh38"
    assert meta["ENCODE_GM12878_polyA_rnaseq"]["reference_annotation"] == "GENCODE_v29"
    assert meta["ENCODE_GM12878_polyA_rnaseq"]["strandedness"] == "reverse_stranded"
    assert meta["ENCODE_GM12878_polyA_rnaseq"]["denominator_scope"] == "full_transcriptome"

    assert meta["SRP142649_C1R_parental_gene"]["pmid"] is None
    assert meta["GSE228188_721_221_Cas9_sgNT_gene"]["pmid"] == 38619967

    assert meta["EBI_Mouse_EGEOD74747_gene"]["pmid"] == 26768488
    assert meta["EBI_Mouse_EGEOD74747_gene"]["reference_annotation"] == "Ensembl_97"
    assert meta["EBI_Mouse_EMTAB2801_gene"]["pmid"] == 23258891
    assert meta["EBI_Mouse_EMTAB2801_gene"]["strandedness"] == "stranded"
    assert meta["EBI_Cattle_EMTAB2798_gene"]["pmid"] == 23258891
    assert meta["EBI_Cattle_EMTAB2798_gene"]["reference_annotation"] == "Ensembl_95"
    assert meta["EBI_Cattle_EMTAB2798_gene"]["strandedness"] == "stranded"
    assert meta["EBI_Chicken_EMTAB2797_gene"]["pmid"] == 23258891
    assert meta["EBI_Chicken_EMTAB2797_gene"]["quantifier"] == "htseq_irap"
    assert meta["EBI_Chicken_EMTAB2797_gene"]["reference_annotation"] == "Ensembl_95"
    assert meta["EBI_Chicken_EMTAB2797_gene"]["strandedness"] == "stranded"
    assert meta["EBI_Rat_EGEOD53960_gene"]["pmid"] == 24510058
    assert meta["EBI_Rat_EGEOD53960_gene"]["genome_build"] == "mRatBN7.2"
    assert meta["EBI_Rat_EGEOD53960_gene"]["reference_annotation"] == "Ensembl_105"
    assert meta["EBI_Pig_EMTAB5895_gene"]["pmid"] == 32117413
    assert meta["EBI_Pig_EMTAB5895_gene"]["reference_annotation"] == "Ensembl_98"
    assert meta["EBI_Pig_EMTAB5895_gene"]["strandedness"] == "stranded"

    assert meta["HPA_v24_cell_line_gene"]["pmid"] == 25613900
    assert meta["HPA_v24_cell_line_gene"]["backend"] == "hpa_cell_line"
    assert meta["HPA_v24_cell_line_gene"]["quantity_type"] == "tpm"
    assert meta["HPA_v24_cell_line_gene"]["reference_annotation"] == "Ensembl_109"

    assert meta["Bekker-Jensen_2017"]["pmid"] == 28601559
    assert meta["CCLE_Nusinow_2020"]["pmid"] == 31978347


def test_gm12878_whole_cell_encsr000aef_biological_sanity(tmp_path, monkeypatch):
    """Verify packaged GM12878 is whole-cell poly(A)+ ENCSR000AEF, not nucleolus ENCSR000CVT (#1821)."""
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)
    df = load_line_expression(line_key="GM12878")
    assert len(df) >= 50_000
    assert int((df["tpm"] == 0.0).sum()) > 20_000
    total_tpm = float(df["tpm"].sum())
    assert 900_000.0 <= total_tpm <= 1_050_000.0

    by_gene = df.groupby("gene_name")["tpm"].sum().to_dict()
    assert by_gene["ACTB"] > 5000.0
    assert by_gene["B2M"] > 5000.0
    assert by_gene["HLA-DRA"] > 1000.0
    # Old broken nucleolus file had RN7SL3 = 96,149 TPM; whole-cell poly(A)+ has < 50 TPM.
    assert by_gene.get("RN7SL3", 0.0) < 100.0


# ── 3. Cell-Line Expression Catalog & HPA Streaming Audit (#1818, #1821) ────


def test_cell_line_expression_catalog_coverage_o1_exact_and_no_prose_false_matches():
    catalog = load_cell_line_expression_catalog()
    depmap_entries = [e for e in catalog if e.get("expression_backend") == "depmap_rna"]
    hpa_entries = [e for e in catalog if e.get("expression_backend") == "hpa_cell_line"]
    assert len(depmap_entries) == 1673
    assert len(hpa_entries) >= 160

    # Unique expression keys across entire catalog
    keys = [e["expression_key"] for e in catalog]
    assert len(keys) == len(set(keys))

    # O(1) resolve_line_key works for catalog-only DepMap + HPA lines and #1818 benchmark lines
    assert resolve_line_key("COLO 829") == "COLO829"
    assert resolve_line_key("COLO829") == "COLO829"
    assert resolve_line_key("NCI-H460") == "NCIH460"
    assert resolve_line_key("BT-474") == "BT474"
    assert resolve_line_key("624-mel") == "HPA_CELL:624-mel"
    assert resolve_line_key("888-mel") == "HPA_CELL:888-mel"
    assert resolve_line_key("537-mel") == "HPA_CELL:537-mel"
    assert resolve_line_key("HBEC3-KT") == "HPA_CELL:HBEC3-KT"

    avail = frozenset(
        {
            ("COLO829", "depmap_rna"),
            ("NCIH460", "depmap_rna"),
            ("BT474", "depmap_rna"),
            ("HPA_CELL:624-mel", "hpa_cell_line"),
            ("HPA_CELL:HBEC3-KT", "hpa_cell_line"),
            ("GTEx:Whole Blood", "gtex_rnaseq"),
        }
    )
    # Exact matches resolve cleanly at Tier 1
    for label, exp_key, exp_be in (
        ("NCI-H460", "NCIH460", "depmap_rna"),
        ("BT-474 cells", "BT474", "depmap_rna"),
        ("COLO 829", "COLO829", "depmap_rna"),
        ("624-mel", "HPA_CELL:624-mel", "hpa_cell_line"),
        ("HBEC3-KT", "HPA_CELL:HBEC3-KT", "hpa_cell_line"),
    ):
        a = resolve_sample_expression_anchor(label, available_profiles=avail)
        assert a.expression_match_tier == 1, label
        assert a.expression_key == exp_key, label
        assert a.expression_backend == exp_be, label

    # Free-text prose containing short tokens (M1, 10-15, C32, TE-1) must NEVER false-match catalog lines!
    for prose in (
        "Primary biopsy Day 10-15 from patient M1",
        "Cohort C32 donor PBMC sample",
        "Patient TE-1 tumor biopsy",
    ):
        a = resolve_sample_expression_anchor(prose, available_profiles=avail)
        assert a.expression_match_tier == 6, f"false match on prose {prose!r}: {a}"
        assert a.expression_key == ""


def test_hpa_cell_line_streaming_reads_raw_tpm_only_and_skips_hek293(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path, raising=False)

    tsv_content = (
        "Gene\tGene name\tCell line\tTPM\tpTPM\tnTPM\n"
        "ENSG00000141510\tTP53\t624-mel\t31.0\t40.0\t50.0\n"
        "ENSG00000000003\tTSPAN6\t624-mel\t0.0\t0.0\t0.0\n"
        "ENSG00000141510\tTP53\tHEK293\t99.0\t120.0\t150.0\n"
        "ENSG00000141510\tTP53\tHeLa\t77.0\t90.0\t110.0\n"
    )
    zip_path = tmp_path / "rna_celline.tsv.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rna_celline.tsv", tsv_content)

    # Low-level iterator reads raw TPM column strictly and retains zeros
    batches = list(
        _iter_hpa_cell_line_tpm_batches(
            zip_path, eligible_hpa_names={"624-mel": "HPA_CELL:624-mel"}
        )
    )
    assert len(batches) == 1
    b = batches[0]
    assert set(b["line_key"]) == {"HPA_CELL:624-mel"}
    by_sym = dict(zip(b["gene_name"], b["tpm"]))
    assert by_sym["TP53"] == pytest.approx(31.0)  # raw TPM, NOT pTPM=40 or nTPM=50
    assert by_sym["TSPAN6"] == pytest.approx(0.0)  # zero retained

    # End-to-end build_line_expression skips HEK293 & HeLa (already packaged/DepMap) and indexes 624-mel
    downloads.register("hpa_v24_cell_line_rna", zip_path)
    df = build_line_expression(verbose=False)
    hpa_cell_rows = df[df["source_id"] == HPA_V24_CELL_LINE_SOURCE_ID]
    assert set(hpa_cell_rows["line_key"]) == {"HPA_CELL:624-mel"}
    assert set(hpa_cell_rows["backend"]) == {"hpa_cell_line"}
    assert len(hpa_cell_rows) == 2

    a = resolve_sample_expression_anchor("624-mel melanoma cells")
    assert a.expression_match_tier == 1
    assert a.expression_backend == "hpa_cell_line"
    assert a.expression_key == "HPA_CELL:624-mel"
    assert a.source_ids == (HPA_V24_CELL_LINE_SOURCE_ID,)


def test_disputed_c07_calls_are_scoped_to_reported_reference_genotypes():
    """Preserve the reported subtype and expose uncertainty on the affected class only."""
    doc = load_reference_mhc_genotypes()
    disputed = "HLA-C*07:06"
    reviewed = {
        name
        for name, row in doc["cell_lines"].items()
        if disputed in row.get("class_i_alleles", ())
    }
    assert len(reviewed) == 26
    for name in reviewed:
        match = lookup_cell_line_genotype(name, mhc_class="I")
        assert match is not None, name
        assert disputed not in match.alleles
        assert set(match.reported_alleles) == set(doc["cell_lines"][name]["class_i_alleles"])
        assert match.unresolved_alleles == (disputed,), name
        assert set(match.alleles) == set(match.reported_alleles) - {disputed}
        assert match.typing_confidence == "medium"
        assert "22548719" in match.evidence_reference

    hct = lookup_cell_line_genotype("HCT 15 cell (epithelial cell)")
    assert hct is not None and hct.unresolved_alleles == (disputed,)
    assert "TRON" in hct.evidence_reference
    hct_ii = lookup_cell_line_genotype("HCT15", mhc_class="II")
    assert hct_ii is not None and not hct_ii.unresolved_alleles
    assert hct_ii.reported_alleles == hct_ii.alleles
    for name in ("COLO829", "SKMEL30"):
        supported = lookup_cell_line_genotype(name, mhc_class="I")
        assert supported is not None and not supported.unresolved_alleles
        assert "HLA-C*07:01" in supported.alleles


@pytest.mark.parametrize("invalid", ["HLA-C*07:06", ["HLA-C*07:01"], ["HLA-C*07:06"] * 2])
def test_disputed_calls_must_be_unique_members_of_the_record(tmp_path, invalid):
    import json

    path = tmp_path / "catalog.yaml"
    entry = {"class_i_alleles": ["HLA-C*07:06"], "unresolved_alleles": invalid}
    path.write_text(json.dumps({"cell_lines": {"Example": entry}, "strains": {}}))
    with pytest.raises(ValueError, match=r"Example.*unresolved_alleles"):
        load_reference_mhc_genotypes(path)


def test_disputed_genotype_does_not_override_direct_evidence_or_fill_a_complete_set():
    from hitlist.mhc_genotypes import parse_engineered_cell_line, resolve_condition_mhc_genotype
    from hitlist.release.collate import _fallback_cell_line_mhc_alleles

    assert not _fallback_cell_line_mhc_alleles("HCT15", "I", "")
    assert not _fallback_cell_line_mhc_alleles("BL-41", "I", "HLA-C*07")
    assert not _fallback_cell_line_mhc_alleles("HCT15", "I", "HLA-A*02;HLA-C*07")
    assert _fallback_cell_line_mhc_alleles("HCT15", "I", "HLA-A*02") == "HLA-A*02:01"
    assert _fallback_cell_line_mhc_alleles("BL-41", "II", "HLA-DQB1*05:03")
    inferred = resolve_condition_mhc_genotype(cell_name="HCT-15", reported_mhc_class="I")
    assert not inferred.mhc_allele_set
    preferred = resolve_condition_mhc_genotype(
        apc_name="HCT-15", cell_name="HeLa", reported_mhc_class="I"
    )
    assert not preferred.mhc_allele_set
    direct = resolve_condition_mhc_genotype(
        cell_name="HCT-15",
        reported_mhc_name="HLA-C*07:06",
        restriction_evidence_code="MHC binding assay",
    )
    assert direct.experimental_mhc_allele == "HLA-C*07:06"
    host = resolve_condition_mhc_genotype(
        cell_name="HCT-15", reported_mhc_class="I", host_mhc_types="HLA-C*07:06"
    )
    assert host.mhc_allele_set == "HLA-C*07:06"
    for name in ("HCT-15", "HCT-15.C*07:06", "HEK293.C*07:06"):
        match = parse_engineered_cell_line(name, mhc_class="I")
        assert match is not None, name
        assert "HLA-C*07:06" not in match.endogenous_alleles
        assert ("HLA-C*07:06" in match.effective_alleles) == ("." in name)
