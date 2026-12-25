"""Tests for #1711 (CD8+ negative-controlled screens, antigen_origin, WT-mutant linkage)
and #1722 (write_tcell_immunogenicity_bundle parity with iter_tcell_immunogenicity_assays).
"""

from __future__ import annotations

import zipfile

import openpyxl
import pandas as pd
import pyarrow.parquet as pq
import pytest

from hitlist.downloads import FETCHABLE_DATASETS, available_dataset_catalog
from hitlist.tcell_immunogenicity import (
    ANTIGEN_ORIGIN_VALUES,
    IMMUNOGENICITY_SCHEMA,
    MUTATION_TYPE_VALUES,
    SCHEMA_VERSION,
    classify_antigen_origin,
    compute_wt_mutant_diff,
    iter_tcell_immunogenicity_assays,
    verify_tcell_immunogenicity_bundle,
    write_tcell_immunogenicity_bundle,
)
from hitlist.tcell_sources import (
    iter_gartner_2021_rows,
    iter_improve_2024_rows,
    iter_jci_2024_mcc_rows,
    load_tcell_sources_registry,
)
from hitlist.training_corpus import (
    UNIFIED_FACT_COLUMNS,
    export_training_corpus,
    verify_training_corpus,
)
from tests.test_tcell_immunogenicity_and_genotypes import _make_sources


def _write_mini_improve_zip(path):
    header = (
        "Sample\tPatient\tHLA_allele\tNorm_peptide\tMut_peptide\tMut_MHCrank_EL\t"
        "Mut_MHCrank_BA\tNorm_MHCrank_EL\tGene_ID\tTranscript_ID\tGenomic_Position\t"
        "Protein_position\tMutation_Consequence\tAllele_Frequency\tAmino_Acid_Change\t"
        "Gene_Symbol\tCancer_Driver_Gene\tExpression_Level\tpriority_Score\t"
        "cellular_prevalence\tcohort\tidentity\tresponse\tvalidation\n"
    )
    rows = [
        # 1: Positive missense matching IEDB PMID 38633261 (should enrich IEDB in-place & deduplicate)
        "1849\tBC-1849\tHLA-A01:01\tYRDQISKYA\tYTDQISKYA\t0.21\t0.26\t7.4\tG1\tT1\t1\t10\tM\t0.2\tR/T\tWDPCP\t0\t1.0\t1\t0.5\tbladder\tid1\tyes\tSufficient\n",
        # 2: Negative missense for same peptide in a different patient (must NOT be deduplicated!)
        "2389\tBC-2389\tHLA-A01:01\tYRDQISKYA\tYTDQISKYA\t0.21\t0.26\t7.4\tG1\tT1\t1\t10\tM\t0.2\tR/T\tWDPCP\t0\t1.0\t1\t0.5\tmelanoma\tid2\tno\tSufficient\n",
        # 3: Negative frameshift with MuPeXI nearest-self Norm_peptide (3 mismatches)
        "1849\tBC-1849\tHLA-B07:02\tYFRPGHLLA\tHQRPGHLLA\t0.5\t0.6\t1.2\tG2\tT2\t2\t20\tF\t0.1\t-/LX\tGENE2\t0\t2.0\t1\t0.5\tBasket\tid3\t0\tSufficient\n",
        # 4: Negative indel where Norm_peptide == Mut_peptide (wt_peptide must stay empty!)
        "1849\tBC-1849\tHLA-C03:04\tHPHPHPHAF\tHPHPHPHAF\t0.3\t0.4\t0.3\tG3\tT3\t3\t30\tI\t0.1\t-/PH\tGENE3\t0\t1.0\t1\t0.5\tbladder\tid4\tno\tSufficient\n",
        # 5: Negative missense with Norm_peptide == NA
        "2389\tBC-2389\tHLA-A02:01\tNA\tFYRALMSNTY\t0.1\t0.2\tNA\tG4\tT4\t4\t40\tM\t0.1\tS/Y\tGENE4\t0\t1.0\t1\t0.5\tBasket\tid5\t0\tSufficient\n",
        # 6: Insufficient validation -> must be skipped
        "2389\tBC-2389\tHLA-A02:01\tGILGFVFTL\tGILGFVFTM\t0.1\t0.2\t0.2\tG5\tT5\t5\t50\tM\t0.1\tL/M\tGENE5\t0\t1.0\t1\t0.5\tbladder\tid6\tno\tInsufficient\n",
    ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/01_data/01_Validated_neoepitopes.txt", header + "".join(rows))


def _write_mini_jci_xlsx(path, *, invalid_pos_on_excluded=False):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Table S1"
    ws.append(
        [
            "HLA haplotype",
            "Protein origin",
            "Amino acid sequence",
            "Position",
            "Length",
            "Affinity nM (netMHCpan 4.0)",
            "EL %Rank (netMHCpan 4.0)",
            "Thalf (h) (netMHCstabpan 1.0)",
            "%Rank (netMHCstabpan 1.0)",
            "T cell recognition with DNA barcoded multimers",
        ]
    )
    ws.append(["A*01:01", "CT", "KLLEIAPNCY", 15, 10, 3018.5, 1.04, 0.6, 1.2, None])
    ws.append(["A*01:01", "LTA", "AAFKRSCLK", 10, 9, 120.0, 0.2, 1.4, 0.5, 2])
    ws.append(
        [
            "C*07:02",
            "VP1",
            "RRRRLLLLK",
            1,
            9,
            500.0,
            1.0,
            None,
            None,
            1 if invalid_pos_on_excluded else None,
        ]
    )
    ws.append(["B*40:01", "STA", "KEEEELLLV", 5, 9, 400.0, 0.8, None, None, None])
    ws.append(
        ["Supplementary Table S1: legend row", None, None, None, None, None, None, None, None, None]
    )
    wb.save(path)


def _write_mini_gartner(train_path, test_path):
    train_hdr = (
        "Variant key\tID\ttumor type\tGene Name\tMutation type\tAA change\t"
        "Wt Epitope\tMut Epitope\tScreening Status\tComments\n"
    )
    train_rows = [
        # 1: Novel screened CD8+ positive
        "v1\t3713\tMELANOMA\tKRAS\tnonsynonymous SNV\tp.G12D\t"
        "MTEYKLVVVGAGGVGKSALTIQLI\tMTEYKLVVVGADGVGKSALTIQLI\tCD8\t-\n",
        # 2: Overlapping Parkhurst/IEDB screened negative (enriches IEDB WT & deduplicates)
        "v2\t3713\tCOLON\tTP53\tnonsynonymous SNV\tp.A359D\t"
        "TGLFGQTNTGFGAVGSTLFGNNKLT\tTGLFGQTNTGFGDVGSTLFGNNKLT\t-\t-\n",
        # 3: Unscreened row -> MUST be excluded
        "v3\t1913\tMELANOMA\tTTN\tnonsynonymous SNV\tp.E1K\t"
        "EEEEEEEEEEEEEEEEEEEEEEEEE\tKEEEEEEEEEEEEEEEEEEEEEEEE\tunscreened\t-\n",
    ]
    train_path.write_text(train_hdr + "".join(train_rows))

    test_hdr = train_hdr
    test_rows = [
        # 4: Novel screened testing-set negative (frameshift length change)
        "v4\t4253\tLUNG\tEGFR\tframeshift deletion\tp.L10fs\t"
        "ACDEFGHIKLMNPQRSTVWYACDEF\tACDEFGHIKLQRSTVWYAC\t0\t-\n",
        # 5: Ambiguous CD4 epitope? row -> MUST be excluded
        "v5\t4338\tCOLON\tC1QTNF6\tnonsynonymous SNV\tp.S10F\t"
        "FVNLDGCFDMATSSFAAPLRGIYFF\tFVNLDGCFDMATSQFAAPLRGIYFF\t0\tCD4 epitope?\n",
        # 6: Novel screened testing-set positive
        "v6\t4253\tCOLON\tBRAF\tnonsynonymous SNV\tp.V600E\t"
        "LTVKIGDFGLATVKSRWSGSHQFEQ\tLTVKIGDFGLATEKSRWSGSHQFEQ\t1\t-\n",
    ]
    test_path.write_text(test_hdr + "".join(test_rows))


def test_tcell_sources_registry_and_downloads_catalog():
    reg = load_tcell_sources_registry()
    assert reg["schema_version"] == 1
    assert set(reg["sources"]) == {
        "improve_2024_neoepitope_multimer",
        "jci_2024_mcc_barcoded_multimer",
        "gartner_2021_nci_neoantigen",
    }
    for name, spec in reg["sources"].items():
        assert spec["license"] == "CC-BY-4.0", name
        assert spec["bundled"] is False, name
    assert "tenx_2019_4donor_dcode_multimer" in reg["reviewed_not_ingested"]

    cat = available_dataset_catalog(category="tcell_and_atlas")
    for key in (
        "improve_2024_neoepitope_multimer",
        "jci_2024_mcc_barcoded_multimer",
        "gartner_2021_nci_training",
        "gartner_2021_nci_testing",
    ):
        assert key in FETCHABLE_DATASETS
        assert key in cat
        assert cat[key]["group"] == "tcell_negative_screens"


@pytest.mark.parametrize(
    ("kwargs", "expected_origin", "expected_basis_prefix"),
    [
        (
            {"cedar_mutation": "G12D", "host_species": "Homo sapiens"},
            "somatic_neoantigen",
            "somatic_mutation_reported",
        ),
        (
            {
                "epitope_source_organism": "Homo sapiens",
                "epitope_source_organism_iri": "http://purl.obolibrary.org/obo/NCBITaxon_9606",
                "host_species": "Homo sapiens",
            },
            "host_self",
            "same_species_as_host",
        ),
        (
            {
                "epitope_source_organism": "Mus musculus",
                "epitope_source_organism_iri": "http://purl.obolibrary.org/obo/NCBITaxon_10090",
                "host_species": "Mus musculus",
            },
            "host_self",
            "same_species_as_host",
        ),
        # Human tumor antigen tested in HLA-A2 transgenic mouse is xenogeneic, NOT host_self!
        (
            {
                "epitope_source_organism": "Homo sapiens",
                "epitope_source_organism_iri": "http://purl.obolibrary.org/obo/NCBITaxon_9606",
                "host_species": "Mus musculus",
            },
            "other_foreign",
            "xenogeneic_vertebrate_vs_host",
        ),
        # ZIKV isolate string containing "H. sapiens" must classify as viral!
        (
            {
                "epitope_source_organism": "ZIKV/H. sapiens/PRI/PRVABC59/2015",
                "host_species": "Homo sapiens",
            },
            "viral",
            "organism_taxonomy_viral",
        ),
        (
            {"epitope_source_organism": "H1N1 subtype", "host_species": "Homo sapiens"},
            "viral",
            "organism_taxonomy_viral",
        ),
        (
            {"epitope_source_organism": "Mycolicibacter sinensis", "host_species": "Homo sapiens"},
            "bacterial",
            "organism_taxonomy_bacterial",
        ),
        (
            {"epitope_source_organism": "Aspergillus fumigatus", "host_species": "Homo sapiens"},
            "fungal",
            "organism_taxonomy_fungal",
        ),
        (
            {"epitope_source_organism": "Plasmodium falciparum", "host_species": "Homo sapiens"},
            "parasitic_or_protozoan",
            "organism_taxonomy_parasitic",
        ),
        (
            {
                "epitope_source_organism": "synthetic construct",
                "epitope_source_organism_iri": "http://purl.obolibrary.org/obo/NCBITaxon_32630",
                "host_species": "Homo sapiens",
            },
            "synthetic",
            "organism_taxonomy_synthetic",
        ),
        (
            {"epitope_source_organism": "Blattella germanica", "host_species": "Homo sapiens"},
            "other_foreign",
            "organism_taxonomy_other_foreign",
        ),
        (
            {
                "epitope_source_organism": "unidentified",
                "epitope_source_organism_iri": "http://purl.obolibrary.org/obo/NCBITaxon_32644",
                "host_species": "Homo sapiens",
            },
            "unknown",
            "unreported",
        ),
        # Fallback to Assay Antigen | Source Organism when Epitope | Source Organism is blank
        (
            {
                "epitope_source_organism": "",
                "assay_antigen_source_organism": "Homo sapiens",
                "host_species": "Homo sapiens",
            },
            "host_self",
            "assay_antigen_organism_fallback:same_species_as_host",
        ),
    ],
)
def test_classify_antigen_origin_species_generalizing(
    kwargs, expected_origin, expected_basis_prefix
):
    origin, basis = classify_antigen_origin(**kwargs)
    assert origin == expected_origin
    assert origin in ANTIGEN_ORIGIN_VALUES
    assert basis.startswith(expected_basis_prefix)


def test_compute_wt_mutant_diff():
    assert compute_wt_mutant_diff("KLVVVGADGV", "KLVVVGAGGV", is_mutated=True) == (
        8,
        "snv_missense",
        1,
    )
    assert compute_wt_mutant_diff("QLEQLMQLY", "YLEQLHQLY", is_mutated=True) == (
        None,
        "multi_aa_substitution",
        2,
    )
    assert compute_wt_mutant_diff(
        "HQRPGHLLA", "YFRPGHLLA", raw_mutation_type="frameshift", is_mutated=True
    ) == (
        None,
        "indel_or_frameshift",
        2,
    )
    assert compute_wt_mutant_diff("ACDEFGHIK", "ACDEFGHIKLM", is_mutated=True) == (
        None,
        "indel_or_frameshift",
        2,
    )
    assert compute_wt_mutant_diff("GILGFVFTL", "", is_mutated=False) == (None, "unmutated", None)


def test_bug_1722_write_bundle_matches_iter_including_1616_covariates(tmp_path):
    """#1722: write_tcell_immunogenicity_bundle must populate all #1616 and #1711 fields identically."""
    iedb = [
        (
            "101",
            {
                "Epitope | Name": "GILGFVFTL",
                "Assay Antigen | Name": "GILGFVFTL",
                "Epitope | Source Organism": "Influenza A virus",
                "Epitope | Source Organism IRI": "http://purl.obolibrary.org/obo/NCBITaxon_11320",
                "Assay | Method": "ELISPOT",
                "Assay | Response measured": "IFNg release",
                "Assay | Qualitative Measurement": "Positive-High",
                "1st in vivo Process | Process Type": "Infectious disease",
                "In vitro Process | Process Type": "Restimulation in vitro",
                "Effector Cell | Name": "CD8+ T cell",
                "Antigen Presenting Cell | Name": "autologous moDC",
                "Host | MHC Present": "HLA-A*02:01;HLA-B*07:02",
            },
        ),
        (
            "102",
            {
                "Epitope | Name": "NLVPMVATV",
                "Assay Antigen | Name": "NLVPMVATV",
                "Epitope | Source Organism": "Human betaherpesvirus 5",
                "Epitope | Source Organism IRI": "http://purl.obolibrary.org/obo/NCBITaxon_10359",
                "Assay | Method": "multimer/tetramer",
                "Assay | Response measured": "qualitative binding",
                "Assay | Qualitative Measurement": "Negative",
                "Assay | Number of Subjects Positive": "0",
                "1st in vivo Process | Process Type": "No immunization",
                "Effector Cell | Name": "CD8+ T cell",
                "Effector Cell | Culture Condition": "Direct ex vivo",
                "Antigen Presenting Cell | Name": "",
            },
        ),
    ]
    paths = _make_sources(tmp_path, iedb, [])
    iter_rows = {r["source_assay_id"]: r for r in iter_tcell_immunogenicity_assays(**paths)}
    out = tmp_path / "bundle"
    manifest = write_tcell_immunogenicity_bundle(out, **paths)
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert verify_tcell_immunogenicity_bundle(out, catalog_path=paths["catalog_path"]) == manifest

    table = pq.read_table(out / "training.parquet")
    assert table.schema == IMMUNOGENICITY_SCHEMA
    written_rows = {r["source_assay_id"]: r for r in table.to_pylist()}
    assert written_rows == iter_rows

    # Verify all 6 #1616 covariates are NON-NULL in training.parquet (not silently dropped!)
    r101 = written_rows["101"]
    assert r101["coreceptor"] == "CD8"
    assert r101["receptor_gene"] == "CD8A;CD8B"
    assert r101["antigen_delivery"] == "exogenous_peptide"
    assert r101["culture_protocol"] == "in_vitro_restimulated"
    assert r101["in_vivo_exposure"] == "infection"
    assert r101["apc_context"] == "modc"
    assert r101["antigen_origin"] == "viral"
    assert r101["host_mhc_genotype"] == "HLA-A*02:01;HLA-B*07:02"
    assert r101["host_mhc_genotype_provenance"] == "iedb_host_mhc_present"

    r102 = written_rows["102"]
    assert r102["antigen_delivery"] == "preformed_pmhc_multimer"
    assert r102["culture_protocol"] == "direct_ex_vivo"
    assert r102["in_vivo_exposure"] == "healthy_naive"
    assert r102["apc_context"] == "none_multimer"


def test_external_loaders_pin_and_curated_filtering(tmp_path):
    imp_zip = tmp_path / "improve-2024-data.zip"
    _write_mini_improve_zip(imp_zip)
    with pytest.raises(ValueError, match=r"Source size differs|SHA-256 differs"):
        list(iter_improve_2024_rows(imp_zip, verify_pin=True))

    imp_rows = list(iter_improve_2024_rows(imp_zip, verify_pin=False))
    assert len(imp_rows) == 5  # row 6 (Insufficient) skipped
    by_pep = {(r["peptide"], r["target_value"]): r for r in imp_rows}
    assert by_pep[("YTDQISKYA", True)]["wt_peptide"] == "YRDQISKYA"
    assert by_pep[("YTDQISKYA", True)]["wt_peptide_provenance"] == "author_reported_wt_counterpart"
    assert by_pep[("YTDQISKYA", True)]["mutation_position"] == 2
    assert by_pep[("YTDQISKYA", True)]["mutation_type"] == "snv_missense"
    assert by_pep[("YTDQISKYA", True)]["host_mhc_genotype"] == "HLA-A*01:01;HLA-B*07:02;HLA-C*03:04"
    assert by_pep[("YTDQISKYA", True)]["pmhc_binding_confirmed"] is None
    assert (
        by_pep[("HQRPGHLLA", False)]["wt_peptide_provenance"]
        == "author_nearest_self_peptide_mupexi"
    )
    assert by_pep[("HQRPGHLLA", False)]["mutation_type"] == "indel_or_frameshift"
    assert by_pep[("HPHPHPHAF", False)]["wt_peptide"] == ""
    assert by_pep[("HPHPHPHAF", False)]["wt_peptide_provenance"] == "identical_to_self_proteome"
    assert by_pep[("FYRALMSNTY", False)]["wt_peptide"] == ""

    jci_xlsx = tmp_path / "jci-2024-mcc-JCI177082.sdt1.xlsx"
    _write_mini_jci_xlsx(jci_xlsx)
    jci_rows = list(iter_jci_2024_mcc_rows(jci_xlsx, verify_pin=False))
    assert len(jci_rows) == 2  # C*07:02, B*40:01, and legend row excluded
    assert {r["peptide"] for r in jci_rows} == {"KLLEIAPNCY", "AAFKRSCLK"}
    pos_jci = next(r for r in jci_rows if r["target_value"])
    assert pos_jci["n_subjects_positive"] == 2
    assert pos_jci["antigen_origin"] == "viral"
    assert pos_jci["culture_protocol"] == "direct_ex_vivo"

    bad_jci = tmp_path / "bad_jci.xlsx"
    _write_mini_jci_xlsx(bad_jci, invalid_pos_on_excluded=True)
    with pytest.raises(ValueError, match="unscreened allele"):
        list(iter_jci_2024_mcc_rows(bad_jci, verify_pin=False))

    g_tr = tmp_path / "gartner-2021-NmersTrainingSet.txt"
    g_te = tmp_path / "gartner-2021-NmersTestingSet.txt"
    _write_mini_gartner(g_tr, g_te)
    g_rows = list(iter_gartner_2021_rows(training_path=g_tr, testing_path=g_te, verify_pin=False))
    assert len(g_rows) == 4  # unscreened + CD4 epitope? excluded
    assert all(r["wt_peptide"] for r in g_rows)
    assert all(r["antigen_origin"] == "somatic_neoantigen" for r in g_rows)
    assert all(r["antigen_delivery"] == "endogenous" for r in g_rows)
    assert all(r["coreceptor"] == "CD8" for r in g_rows)


def test_combined_bundle_enriches_and_deduplicates_without_double_counting(tmp_path):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    _write_mini_improve_zip(ext_dir / "improve-2024-data.zip")
    _write_mini_jci_xlsx(ext_dir / "jci-2024-mcc-JCI177082.sdt1.xlsx")
    _write_mini_gartner(
        ext_dir / "gartner-2021-NmersTrainingSet.txt",
        ext_dir / "gartner-2021-NmersTestingSet.txt",
    )

    # IEDB/CEDAR contains stripped PMID 38633261 positive + Parkhurst PMID 31164343 negative without WT
    iedb = [
        (
            "3861",
            {
                "Reference | PMID": "38633261",
                "Epitope | Name": "YTDQISKYA",
                "Assay Antigen | Name": "YTDQISKYA",
                "Epitope | Source Organism": "",
                "Epitope | Source Organism IRI": "",
                "Assay Antigen | Source Organism": "",
                "Assay Antigen | Source Organism IRI": "",
                "MHC Restriction | Name": "HLA-A*01:01",
                "Assay | Method": "multimer/tetramer",
                "Assay | Response measured": "qualitative binding",
                "Assay | Qualitative Measurement": "Positive",
                "Assay | Number of Subjects Tested": "",
                "Assay | Number of Subjects Positive": "",
            },
        ),
        (
            "3116",
            {
                "Reference | PMID": "31164343",
                "Epitope | Name": "TGLFGQTNTGFGDVGSTLFGNNKLT",
                "Assay Antigen | Name": "TGLFGQTNTGFGDVGSTLFGNNKLT",
                "Epitope | Source Organism": "",
                "Epitope | Source Organism IRI": "",
                "MHC Restriction | Name": "HLA class I",
                "MHC Restriction | Evidence Code": "",
                "Assay | Method": "ELISPOT",
                "Assay | Response measured": "IFNg release",
                "Assay | Qualitative Measurement": "Negative",
                "Assay | Number of Subjects Tested": "1",
                "Assay | Number of Subjects Positive": "0",
            },
        ),
    ]
    cedar = [
        ("3861", {**iedb[0][1], "Epitope | Mutation": ""}),
        ("3116", {**iedb[1][1], "Epitope | Mutation": "A359D"}),
    ]
    paths = _make_sources(tmp_path, iedb, cedar)
    out = tmp_path / "combined_v3"
    manifest = write_tcell_immunogenicity_bundle(
        out,
        **paths,
        external_sources_dir=ext_dir,
        verify_external_pins=False,
    )
    assert manifest["n_iedb_training_examples"] == 2
    assert manifest["n_external_source_rows_loaded"] == 11  # 5 IMPROVE + 2 JCI + 4 Gartner
    assert manifest["n_external_deduplicated_against_iedb"] == 2  # 1 IMPROVE pos + 1 Gartner neg
    assert manifest["n_external_training_examples"] == 9
    assert manifest["n_training_examples"] == 11
    assert verify_tcell_immunogenicity_bundle(out, catalog_path=paths["catalog_path"]) == manifest

    df = pq.read_table(out / "training.parquet").to_pandas()
    # IEDB PMID 38633261 positive was enriched in-place from IMPROVE without duplication!
    iedb_imp = df[df["source_assay_id"] == "3861"].iloc[0]
    assert iedb_imp["wt_peptide"] == "YRDQISKYA"
    assert iedb_imp["mutation_position"] == 2
    assert iedb_imp["antigen_origin"] == "somatic_neoantigen"
    assert iedb_imp["donor_id"] == "improve:BC-1849"
    assert iedb_imp["host_mhc_genotype"] == "HLA-A*01:01;HLA-B*07:02;HLA-C*03:04"
    # Same peptide negative in a second IMPROVE patient WAS retained!
    assert len(df[(df["peptide"] == "YTDQISKYA") & (~df["target_value"])]) == 1
    assert len(df[(df["peptide"] == "YTDQISKYA") & (df["target_value"])]) == 1

    # IEDB Parkhurst PMID 31164343 negative was enriched in-place with Gartner WT pair!
    iedb_park = df[df["source_assay_id"] == "3116"].iloc[0]
    assert iedb_park["wt_peptide"] == "TGLFGQTNTGFGAVGSTLFGNNKLT"
    assert iedb_park["mutation_position"] == 13
    assert iedb_park["mutation_type"] == "snv_missense"
    assert len(df[df["peptide"] == "TGLFGQTNTGFGDVGSTLFGNNKLT"]) == 1

    # Export into training_corpus and verify end-to-end schema + split integrity!
    bundle_dir = tmp_path / "mini_bundle"
    bundle_dir.mkdir()
    pd.DataFrame(
        [
            {
                "provenance_id": "ms:1",
                "sample_id": "s:1",
                "attributed_sample_label": "",
                "pmid": 12345678,
                "source": "IEDB",
                "assay_iri": "https://example.org/a/1",
                "reference_iri": "https://example.org/r/1",
                "assay_method": "mass spectrometry",
                "response_measured": "ligand presentation",
                "qualitative_measurement": "Positive",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "is_monoallelic": True,
                "is_potential_contaminant": False,
                "has_ptm": False,
            }
        ]
    ).to_parquet(bundle_dir / "observations.parquet", index=False)
    pd.DataFrame(
        [
            {
                "sample_id": "s:1",
                "condition_id": "",
                "n_rows": 1,
                "pmid": 12345678,
                "source": "IEDB",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "mhc_allele_set": "HLA-A*02:01",
                "cell_line_name": "K562",
                "host_species": "Homo sapiens",
                "is_chimeric_mhc_host": False,
                "proteome_id": "human",
            }
        ]
    ).to_parquet(bundle_dir / "samples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "evidence_kind": "binding",
                "assay_id": "b:1",
                "pmid": 12345678,
                "source": "IEDB",
                "peptide": "GILGFVFTL",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "qualitative_measurement": "Positive",
                "quantitative_value": 50.0,
                "quantitative_measurement": "50",
                "measurement_inequality": "=",
                "measurement_units": "nM",
            }
        ]
    ).to_parquet(bundle_dir / "binding.parquet", index=False)

    corpus_dir = tmp_path / "corpus_v14_smoke"
    export_training_corpus(
        corpus_dir,
        bundle_dir=bundle_dir,
        tcell_immunogenicity_file=out / "training.parquet",
        include_processing_assays=False,
        include_quantitative_ms=False,
        include_mappings=False,
        include_host_proteins=False,
        include_expression=False,
        include_bulk_proteomics=False,
    )
    receipt = verify_training_corpus(corpus_dir)
    assert receipt["verified"] is True
    assert receipt["n_tcell_immunogenicity_rows"] == 11
    assert receipt["n_cross_partition_reuse"] == 0
    tc_exported = pd.read_parquet(corpus_dir / "tcell_immunogenicity.parquet")
    assert set(UNIFIED_FACT_COLUMNS).issubset(tc_exported.columns)
    assert set(tc_exported["antigen_origin"]).issubset(ANTIGEN_ORIGIN_VALUES)
    assert set(tc_exported["mutation_type"]).issubset(MUTATION_TYPE_VALUES)
    assert set(
        tc_exported.loc[tc_exported["assay_family"] == "pmhc_multimer", "processing_pathway"]
    ) == {"purified_mhc_binding"}
    assert set(
        tc_exported.loc[tc_exported["source_dataset"] == "GARTNER_2021_NCI", "processing_pathway"]
    ) == {"endogenous_whole_cell"}
