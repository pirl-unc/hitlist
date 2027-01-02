"""Regression tests for v23 release integrity bugs (#1883)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.peptide_modifications import normalize_peptide_ptms, parse_peptide_modifications
from hitlist.release import (
    RECEPTOR_FAMILY_VALUES,
    SPECIMEN_CONTEXT_VALUES,
    build_release,
    verify_release_dir,
    write_release,
)
from hitlist.release.collate import (
    _fallback_cell_line_mhc_alleles,
    _is_excluded_ligand_type,
    _strip_raw_iedb_peptide,
    _vdjdb_specimen_context,
)
from hitlist.release.schema import (
    MHC_SCHEMA,
    MS_PEPTIDES_SCHEMA,
    RECEPTOR_ASSAYS_SCHEMA,
    SAMPLES_SCHEMA,
)


@dataclass
class _OfflineChainEntry:
    gene: str


@dataclass
class _OfflineEctodomain:
    allele: str
    mhc_class: str
    species: str
    species_category: str
    groove1: str
    groove2: str
    stalk1: str = "STALK1"
    stalk2: str = ""
    alpha_entry: _OfflineChainEntry | None = None
    beta_entry: _OfflineChainEntry | None = None
    mutations: tuple[str, ...] = ()


class _OfflineMhcCatalog:
    """Fast deterministic offline mhcseqs catalog for unit tests."""

    def resolve_ectodomain(
        self, token: str, *, stalk_fallback: bool = True, allow_default_dra: bool = True
    ) -> _OfflineEctodomain | None:
        tok = token.strip()
        if not tok or ":" not in tok:
            return None
        gene = tok.split("*", 1)[0].removeprefix("HLA-")
        return _OfflineEctodomain(
            allele=tok,
            mhc_class="II" if gene.startswith(("DR", "DQ", "DP")) else "I",
            species="Homo sapiens",
            species_category="human",
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQF",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDY",
            alpha_entry=_OfflineChainEntry(gene=gene),
        )


@pytest.mark.parametrize(
    ("raw", "expected_bare", "expected_mod", "expected_ext"),
    [
        (
            "HQIYPVTQPLAPVHNPISV + NAc(S18)",
            "HQIYPVTQPLAPVHNPISV",
            "NAC:S18",
            "HQIYPVTQPLAPVHNPIS[NAC]V",
        ),
        (
            "ASDKETYELRY + NAC(A1)",
            "ASDKETYELRY",
            "NAC:A1",
            "A[NAC]SDKETYELRY",
        ),
        (
            "IVDQCCTSI + D-AA(C6)",
            "IVDQCCTSI",
            "D-AA:C6",
            "IVDQCC[D-AA]TSI",
        ),
        (
            "GIAGFKGEQGPKGET + HYL-GAL(K6)",
            "GIAGFKGEQGPKGET",
            "HYL-GAL:K6",
            "GIAGFK[Hex-Hydroxyl]GEQGPKGET",
        ),
        (
            "GEPGIAGFKGEQGPK + HYL-GLYC(K9)",
            "GEPGIAGFKGEQGPK",
            "HYL-GLYC:K9",
            "GEPGIAGFK[Glycosyl-Hydroxyl]GEQGPK",
        ),
        (
            "ILDQVPFSV + NLEU(L2)",
            "ILDQVPFSV",
            "NLEU:L2",
            "IL[NLEU]DQVPFSV",
        ),
        (
            "APRAFXPXPV + INDIST(X6, X8)",
            "APRAFXPXPV",
            "INDIST:X6;INDIST:X8",
            "APRAFX[Indistinguishable]PX[Indistinguishable]PV",
        ),
        (
            "XVASMRLAY + UNK(X1, M5)",
            "XVASMRLAY",
            "UNK:X1;UNK:M5",
            "X[Unknown]VASM[Unknown]RLAY",
        ),
    ],
)
def test_parse_and_normalize_mixed_case_hyphenated_and_x_iedb_ptms(
    raw: str, expected_bare: str, expected_mod: str, expected_ext: str
):
    bare, mod, has_ptm, ext = parse_peptide_modifications(raw)
    assert bare == expected_bare
    assert mod == expected_mod
    assert has_ptm is True
    assert ext == expected_ext

    _, norm_pf, norm_has_ptm = normalize_peptide_ptms(bare, mod)
    assert norm_has_ptm is True
    assert norm_pf == expected_ext

    stripped_pep, stripped_mod = _strip_raw_iedb_peptide(raw, "")
    assert stripped_pep == expected_bare
    assert stripped_mod == expected_mod


def test_excluded_ligand_type_helper():
    assert _is_excluded_ligand_type("non_peptidic") is True
    assert _is_excluded_ligand_type("discontinuous_peptide") is True
    assert _is_excluded_ligand_type("", "Non-peptidic") is True
    assert _is_excluded_ligand_type("", "Discontinuous peptide on multi chain") is True
    assert _is_excluded_ligand_type("linear_peptide", "", True) is True
    assert _is_excluded_ligand_type("linear_peptide", "Linear peptide", False) is False
    assert _is_excluded_ligand_type("unknown", "", False) is False


def test_vdjdb_specimen_context_always_canonical():
    raw_tissues = [
        "PBMC",
        "PBMCs",
        "TIL",
        "TILs",
        "tumor",
        "fibrolamellar carcinoma",
        "TCL",
        "TCL culture",
        "CTL culture",
        "clone",
        "cultured T-cells",
        "sinovial_fluid",
        "pancrease",
        "spleen and lymph nodes",
        "PBMC,TCL",
        "stem-cell-graft,TCL",
        "",
    ]
    for raw in raw_tissues:
        tags = _vdjdb_specimen_context(raw)
        assert set(tags) <= SPECIMEN_CONTEXT_VALUES
        assert not any(t.startswith("tissue:") for t in tags)

    assert _vdjdb_specimen_context("PBMC") == ["ex_vivo"]
    assert _vdjdb_specimen_context("TIL") == ["ex_vivo", "cancer"]
    assert _vdjdb_specimen_context("TCL culture") == ["cell_line"]
    assert set(_vdjdb_specimen_context("PBMC,TCL")) == {"ex_vivo", "cell_line"}


def test_fallback_cell_line_mhc_alleles_recovery_and_safety_guards():
    # GR 2-digit alleles upgrade cleanly to verified 4-digit genotype.
    gr_2d = "HLA-A*01;HLA-A*03;HLA-B*07;HLA-B*27;HLA-C*02;HLA-C*07"
    gr_4d = _fallback_cell_line_mhc_alleles("GR", "I", gr_2d)
    assert set(gr_4d.split(";")) == {
        "HLA-A*01:01",
        "HLA-A*03:01",
        "HLA-B*07:02",
        "HLA-B*27:05",
        "HLA-C*02:02",
        "HLA-C*07:02",
    }
    # GR untyped Class I also resolves cleanly.
    assert _fallback_cell_line_mhc_alleles("GR", "I", "") == gr_4d
    # Conflicting 2-digit allele refuses to overwrite.
    assert _fallback_cell_line_mhc_alleles("GR", "I", "HLA-A*02") == ""

    # Class II EBV-LCLs from #1859 resolve to paired 4-digit Class II alleles.
    cd165 = _fallback_cell_line_mhc_alleles("CD165", "II", "")
    assert "HLA-DRB1*11:01" in cd165
    assert "HLA-DQA1*05:05/DQB1*03:01" in cd165

    # Beta-only C1R DQ/DP IPs pair ONLY the matching reported locus.
    c1r_dq = _fallback_cell_line_mhc_alleles("C1R", "II", "HLA-DQB1*03:01")
    assert c1r_dq == "HLA-DQA1*05:05/DQB1*03:01"
    c1r_dp = _fallback_cell_line_mhc_alleles("C1R", "II", "HLA-DPB1*04:01;HLA-DPB1*04:02")
    assert set(c1r_dp.split(";")) == {
        "HLA-DPA1*02:01/DPB1*04:01",
        "HLA-DPA1*02:01/DPB1*04:02",
    }

    # Safety guards: never backfill B2M KO, blank IP, mono-allelic, null/engineered hosts.
    assert (
        _fallback_cell_line_mhc_alleles(
            "HAP1", "I", "", perturbation_target="B2M", perturbation_mode="knockout"
        )
        == ""
    )
    assert (
        _fallback_cell_line_mhc_alleles(
            "A-375", "I", "", perturbation_target="B2M", perturbation_mode="knockout"
        )
        == ""
    )
    assert _fallback_cell_line_mhc_alleles("721.221", "I", "", sample_key="blank_ip") == ""
    assert _fallback_cell_line_mhc_alleles("GR", "I", "", is_monoallelic=True) == ""
    assert _fallback_cell_line_mhc_alleles("C1R", "I", "") == ""
    assert _fallback_cell_line_mhc_alleles("HEK293", "II", "") == ""


def test_reviewed_peptide_requires_exact_deposit_1885():
    from hitlist.binding_assay_context import reviewed_binding_peptide

    iri = "https://www.iedb.org/assay/1898975"
    raw = "TEGVEALYLVC KGGS"
    assert reviewed_binding_peptide("iedb", 22065673, iri, raw) == (
        "TEGVEALYLVCKGGS",
        "iedb:1898975:table_s2:v1",
    )
    assert reviewed_binding_peptide("iedb", 22065673, iri, "TEG VEALYLVCKGGS") is None
    assert reviewed_binding_peptide("iedb", 22065674, iri, raw) is None
    assert reviewed_binding_peptide("other", 22065673, iri, raw) is None
    assert reviewed_binding_peptide("iedb", 22065673, iri + "0", raw) is None


def test_build_release_filters_non_peptidic_strips_ptms_and_fixes_hygiene(tmp_path: Path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()

    # 1. samples.parquet with an untyped GR Class I sample (rescued via reference_mhc_genotypes).
    pd.DataFrame(
        [
            {
                "sample_id": "s_gr",
                "study_id": "pmid:24616531",
                "source": "iedb",
                "pmid": 24616531,
                "mhc_allele_set": "",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "host_species": "Homo sapiens",
                "cell_line_name": "GR",
                "is_monoallelic": False,
                "src_ebv_lcl": True,
            },
        ]
    ).to_parquet(bundle_dir / "samples.parquet", index=False)

    # 2. mhc_ligand_ms_observations.parquet: 1 unstripped NAc peptide + 1 CD1 non-peptidic lipid.
    pd.DataFrame(
        [
            {
                "sample_id": "s_gr",
                "peptide": "ASDKETYELRY + NAc(A1)",
                "peptide_modifications": "",
                "ligand_type": "linear_peptide",
                "epitope_object_type_raw": "Linear peptide",
                "mhc_allele_set": "",
                "mhc_restriction": "",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 24616531,
                "source": "iedb",
                "qualitative_measurement": "Positive",
            },
            {
                "sample_id": "s_gr",
                "peptide": "1,2-DIOLEOYL-3-PALMITOYLGLYCEROL",
                "peptide_modifications": "",
                "ligand_type": "non_peptidic",
                "epitope_object_type_raw": "Non-peptidic",
                "mhc_allele_set": "",
                "mhc_restriction": "",
                "mhc_class": "nonclassical",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 24362891,
                "source": "iedb",
                "qualitative_measurement": "Positive",
            },
        ]
    ).to_parquet(bundle_dir / "mhc_ligand_ms_observations.parquet", index=False)

    # 3. binding.parquet: 1 valid D-AA modified peptide (unknown method -> delivery_mode="unknown"),
    #    1 20-AA-lookalike non-peptidic drug ("apigenin"), and 1 discontinuous multi-chain epitope.
    pd.DataFrame(
        [
            {
                "peptide": "IVDQCCTSI + D-AA(C6)",
                "peptide_modifications": "",
                "ligand_type": "linear_peptide",
                "epitope_object_type_raw": "Linear peptide",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 34526989,
                "source": "kim2014",
                "assay_method": "",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 120.0,
                "qualitative_measurement": "Positive",
            },
            {
                "peptide": "apigenin",
                "peptide_modifications": "",
                "ligand_type": "non_peptidic",
                "epitope_object_type_raw": "Non-peptidic",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "",
                "pmid": 29438107,
                "source": "iedb",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "qualitative binding",
                "measurement_units": "",
                "measurement_inequality": "",
                "quantitative_value": None,
                "qualitative_measurement": "Positive",
            },
            {
                "peptide": "C: S208, S209, C210; D: L215, S216",
                "peptide_modifications": "",
                "ligand_type": "discontinuous_peptide",
                "epitope_object_type_raw": "Discontinuous peptide on multi chain",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 12345678,
                "source": "iedb",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "qualitative binding",
                "measurement_units": "",
                "measurement_inequality": "",
                "quantitative_value": None,
                "qualitative_measurement": "Positive",
            },
            {
                "peptide": "TEGVEALYLVC KGGS",
                "assay_iri": "http://www.iedb.org/assay/1898975",
                "peptide_modifications": "",
                "ligand_type": "linear_peptide",
                "epitope_object_type_raw": "Linear peptide",
                "mhc_allele_set": "H2-AA*d/AB*g7",
                "mhc_class": "II",
                "mhc_species": "Mus musculus",
                "pmid": 22065673,
                "source": "iedb",
                "assay_method": "purified MHC/competitive/radioactivity",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 1600.0,
                "qualitative_measurement": "Positive",
            },
            {
                # Same malformed string without the reviewed assay identifier.
                "peptide": "TEGVEALYLVC KGGS",
                "peptide_modifications": "",
                "ligand_type": "linear_peptide",
                "epitope_object_type_raw": "Linear peptide",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "pmid": 22065673,
                "source": "iedb",
                "assay_method": "purified MHC/direct/fluorescence",
                "response_measured": "half maximal inhibitory concentration (IC50)",
                "measurement_units": "nM",
                "measurement_inequality": "=",
                "quantitative_value": 1600.0,
                "qualitative_measurement": "Positive",
            },
        ]
    ).to_parquet(bundle_dir / "binding.parquet", index=False)

    # 4. other_assays.parquet: 1 migrated T-cell recognition row -> must be tcr_cd8 + non-empty antigen_origin.
    pd.DataFrame(
        [
            {
                "source": "iedb",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "ligand_type": "linear_peptide",
                "epitope_object_type_raw": "Linear peptide",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_restriction": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_species": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "pmid": 23709680,
                "assay_modality": "non_ms_ligand",
                "assay_method": "cellular MHC/mass spectrometry - T cell recognition",
                "qualitative_measurement": "Positive",
                "ms_outcome_status": "",
            },
        ]
    ).to_parquet(bundle_dir / "other_assays.parquet", index=False)

    out_dir = tmp_path / "release"
    manifest = build_release(
        out_dir,
        bundle_dir=bundle_dir,
        proteome_sources=[],
        mhc_catalog=_OfflineMhcCatalog(),
        structural_registers_path="",
        verify=True,
        verbose=False,
    )
    assert manifest["sources"]["non_peptidic_filtered"] == {
        "mhc_ms": 1,
        "pmhc": 2,
        "other_assays": 0,
        "malformed_peptide": 1,
    }

    samples_df = pq.read_table(out_dir / "samples.parquet").to_pandas()
    assert not (samples_df["delivery_mode"] == "").any()
    gr_sample = samples_df[samples_df["cell_line_name"] == "GR"].iloc[0]
    assert len(gr_sample["mhc_ids"]) == 6
    assert gr_sample["mhc_resolution_status"] == "resolved"

    ms_df = pq.read_table(out_dir / "mhc_ms_peptides.parquet").to_pandas()
    assert ms_df["peptide"].tolist() == ["ASDKETYELRY"]
    assert ms_df["peptide_proforma"].tolist() == ["A[NAC]SDKETYELRY"]

    pmhc_df = pq.read_table(out_dir / "pmhc_assays.parquet").to_pandas()
    assert pmhc_df["peptide"].tolist() == ["IVDQCCTSI", "TEGVEALYLVCKGGS"]
    assert pmhc_df["peptide_proforma"].iloc[0] == "IVDQCC[D-AA]TSI"
    assert pmhc_df["source_record_id"].iloc[1] == "http://www.iedb.org/assay/1898975"
    assert pmhc_df["value"].iloc[1] == 1600.0
    assert manifest["pmhc_reference_provenance"]["n_rows_by_peptide_review"] == {
        "iedb:1898975:table_s2:v1": 1
    }

    rec_df = pq.read_table(out_dir / "receptor_assays.parquet").to_pandas()
    assert rec_df["receptor_family"].tolist() == ["tcr_cd8"]
    assert rec_df["coreceptor"].tolist() == ["CD8"]
    assert rec_df["antigen_origin"].tolist() == ["viral"]
    assert set(rec_df["receptor_family"]) <= RECEPTOR_FAMILY_VALUES


def test_verify_release_dir_rejects_unstripped_ptms_bad_receptor_family_and_raw_tissue(
    tmp_path: Path,
):
    mhc_tbl = pa.Table.from_pylist(
        [
            {
                "mhc_id": 0,
                "canonical_allele": "HLA-A*02:01",
                "mhc_class": "I",
                "gene": "A",
                "species": "Homo sapiens",
                "species_category": "human",
                "is_mutant": False,
                "groove1": "GSHSM",
                "groove2": "DGETR",
                "stalk1": "PPKTH",
                "stalk2": "",
                "binding_groove": "GSHSMDGETR",
                "groove_surface": "GSHSM",
                "aliases": "",
            }
        ],
        schema=MHC_SCHEMA,
    )

    def _base_sample(spec_ctx: list[str]) -> pa.Table:
        return pa.Table.from_pylist(
            [
                {
                    "sample_id": 0,
                    "sample_key": "s0",
                    "study_id": "pmid:1",
                    "dataset_id": "iedb",
                    "pmid": 1,
                    "reference_year": 2024,
                    "benchmark_partition": "",
                    "split": "train",
                    "unseen_study_val": False,
                    "species_apc": "Homo sapiens",
                    "species_mhc": "Homo sapiens",
                    "species_antigen": "Homo sapiens",
                    "cell_line_name": "",
                    "source_tissue": "pbmc",
                    "organ_system": "hematopoietic_immune",
                    "disease": "",
                    "disease_category": "",
                    "expression_profile_id": "",
                    "expression_match_tier": 6,
                    "expression_backend": "none",
                    "bulk_protein_profile_id": "",
                    "mhc_ids": [0],
                    "mhc_class": "I",
                    "mhc_resolution_status": "resolved",
                    "is_monoallelic": True,
                    "has_predicted_restriction": False,
                    "mhc_allele_set_completeness": "complete",
                    "mhc_typing_resolution": "single_allele",
                    "allele_pairing_status": "single_chain_class_i",
                    "mhc_capture_locus": "HLA-I",
                    "capture_clone": "W6/32",
                    "fdr_tier": "strict_le_1pct",
                    "fdr_level": "psm",
                    "specimen_context": spec_ctx,
                    "processing_pathway": "endogenous_mhc_presentation",
                    "active_machinery": "",
                    "absent_machinery": "",
                    "cytokines": "",
                    "perturbation_target": "",
                    "perturbation_mode": "",
                    "ms_scope": "mhc_elution",
                    "ms_acquisition_scheme": "dda",
                    "ms_acquisition_paradigm": "dda",
                    "ms_analyzer_family": "orbitrap",
                    "ms_ion_mobility": "none",
                    "ms_fragmentation_mode": "hcd",
                    "ms_alkylation_state": "alkylated",
                    "ms_reduction_reagent": "dtt",
                    "ms_alkylation_timing": "post_elution",
                    "ms_labeling_chemistry": "label_free",
                    "ms_prep_protocol": "acid_elution_ip",
                    "ms_search_mode": "database_search",
                    "ms_rescoring_method": "none",
                    "ms_id_evidence": "msms_direct",
                    "ms_quant_ion_source": "ms1_precursor",
                    "ms_dia_window_tier": "not_applicable",
                    "ms_dia_window_width_th": None,
                    "ms_library_provenance": "not_applicable",
                    "ms_binding_post_filter": "none",
                    "digestion_enzyme": "",
                    "assay_preparation": "cellular",
                    "assay_mechanism": "mass_spectrometry",
                    "assay_detector": "lc_ms_ms",
                    "delivery_mode": "endogenous",
                    "temperature_c": None,
                    "ph": None,
                    "incubation_time_min": None,
                }
            ],
            schema=SAMPLES_SCHEMA,
        )

    # 1. Raw VDJdb tissue:* tag in specimen_context must fail verify_release_dir().
    rel1 = tmp_path / "bad_ctx"
    write_release(
        rel1,
        {"mhc.parquet": mhc_tbl, "samples.parquet": _base_sample(["tissue:pbmc"])},
        verify=False,
    )
    with pytest.raises(ValueError, match=r"samples\.specimen_context"):
        verify_release_dir(rel1, check_hashes=False, check_foreign_keys=True)

    # 2. Unstripped IEDB PTM suffix in mhc_ms_peptides.peptide must fail verify_release_dir().
    rel2 = tmp_path / "bad_pep"
    bad_ms = pa.Table.from_pylist(
        [
            {
                "obs_id": 0,
                "sample_id": 0,
                "peptide": "ASDKETYELRY + NAC(A1)",
                "peptide_proforma": "ASDKETYELRY + NAC(A1)",
                "wt_peptide": "",
                "mhc_ids": [0],
                "source_record_id": "r0",
                "training_set_overlap": [],
                "is_primary_precursor": True,
                "detected": True,
                "is_predicted_restriction": False,
                "is_potential_contaminant": False,
                "ms_id_evidence": "msms_direct",
                "ms_confidence_tier": "",
                "n_psms": None,
                "qvalue": None,
                "pep": None,
                "n_replicates_detected": None,
                "n_replicates_total": None,
                "intensity": None,
                "intensity_unit": "",
                "is_below_lod": False,
                "lod_value": None,
                "lod_basis": "",
                "precursor_charge": None,
                "retention_time_min": None,
                "irt": None,
                "irt_predicted": None,
                "ion_mobility_inv_k0": None,
                "ccs_a2": None,
                "source_measurement_id": "",
                "measured_pool": "mhc_elution",
                "eligibility_status": "admitted",
                "quant_evidence_type": "",
                "quantity_kind": "",
                "protein_group_id": "",
            }
        ],
        schema=MS_PEPTIDES_SCHEMA,
    )
    write_release(
        rel2,
        {
            "mhc.parquet": mhc_tbl,
            "samples.parquet": _base_sample(["ex_vivo"]),
            "mhc_ms_peptides.parquet": bad_ms,
        },
        verify=False,
    )
    with pytest.raises(ValueError, match="unstripped PTM suffix"):
        verify_release_dir(rel2, check_hashes=False, check_foreign_keys=True)

    # 3. Uppercase "TCR" in receptor_assays.receptor_family must fail verify_release_dir().
    rel3 = tmp_path / "bad_rec"
    bad_rec = pa.Table.from_pylist(
        [
            {
                "obs_id": 0,
                "sample_id": 0,
                "peptide": "GILGFVFTL",
                "peptide_proforma": "GILGFVFTL",
                "wt_peptide": "",
                "mhc_ids": [0],
                "source_record_id": "r0",
                "training_set_overlap": [],
                "receptor_family": "TCR",
                "coreceptor": "CD8",
                "receptor_gene": "",
                "assay_family": "tcell_recognition",
                "in_vivo_exposure": "",
                "apc_context": "",
                "antigen_origin": "viral",
                "effector_tcr_name": "",
                "tcr_alpha": "",
                "tcr_beta": "",
                "tcr_cdr3_alpha": "",
                "tcr_cdr3_beta": "",
                "tcr_sequence_provenance": "missing",
                "receptor_origin": "polyclonal_repertoire",
                "pmhc_presentation_format": "endogenous_cellular_pmhc",
                "verification_assay": "none",
                "curation_confidence_tier": "",
                "evidence_criteria": [],
                "clonal_frequency": None,
                "host_mhc_genotype": "",
                "endpoint": "other_cellular_tcell",
                "value": 1.0,
                "qualifier": "=",
                "unit": "binary",
                "n_subjects_tested": None,
                "n_subjects_responded": None,
            }
        ],
        schema=RECEPTOR_ASSAYS_SCHEMA,
    )
    write_release(
        rel3,
        {
            "mhc.parquet": mhc_tbl,
            "samples.parquet": _base_sample(["ex_vivo"]),
            "receptor_assays.parquet": bad_rec,
        },
        verify=False,
    )
    with pytest.raises(ValueError, match=r"receptor_assays\.receptor_family"):
        verify_release_dir(rel3, check_hashes=False, check_foreign_keys=True)


def test_build_release_auto_discovers_prospect_ptms_dir_and_allows_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_data = tmp_path / "hitlist_data"
    pdir = fake_data / "peptide_properties" / "prospect_ptms_irt"
    pdir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "modified_sequence": "GILGFVFTL",
                "indexed_retention_time": 42.5,
                "pool_name": "pool_1",
            },
            {
                "modified_sequence": "GILGFVFT[UNIMOD:21]L",
                "indexed_retention_time": 38.0,
                "pool_name": "pool_1",
            },
        ]
    ).to_parquet(pdir / "train.parquet", index=False)

    from hitlist import dataset as _dataset
    from hitlist import downloads as _downloads

    monkeypatch.setattr(_downloads, "data_dir", lambda: fake_data)
    monkeypatch.setattr(_downloads, "load_manifest", lambda: {"datasets": {}})
    monkeypatch.setattr(_dataset, "latest_bundle", lambda: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    out_auto = tmp_path / "rel_auto"
    manifest_auto = build_release(
        out_auto,
        proteome_sources=[],
        mhc_catalog=_OfflineMhcCatalog(),
        structural_registers_path="",
        verify=True,
        verbose=False,
    )
    assert manifest_auto["sources"]["prospect_ptms_dir"] == str(pdir)
    assert (out_auto / "peptide_properties.parquet").is_file()
    assert (out_auto / "monomer_chemistry.parquet").is_file()
    assert manifest_auto["files"]["peptide_properties.parquet"]["n_rows"] == 2

    out_optout = tmp_path / "rel_optout"
    manifest_optout = build_release(
        out_optout,
        prospect_ptms_dir="",
        proteome_sources=[],
        mhc_catalog=_OfflineMhcCatalog(),
        structural_registers_path="",
        verify=True,
        verbose=False,
    )
    assert manifest_optout["sources"]["prospect_ptms_dir"] is None
    assert not (out_optout / "peptide_properties.parquet").exists()


def test_mixed_sample_restrictions_and_unknown_coordinates_1893(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    meta = {
        "source": "iedb",
        "pmid": 26154972,
        "mhc_class": "I",
        "mhc_species": "Homo sapiens",
        "is_monoallelic": True,
    }
    samples = [
        dict(meta, sample_id="serotypes", mhc_allele_set=""),
        dict(meta, sample_id="direct", mhc_allele_set="HLA-A*02:01"),
        dict(meta, sample_id="predicted", mhc_allele_set="HLA-A*02:01"),
    ]
    pd.DataFrame(samples).to_parquet(bundle / "samples.parquet", index=False)
    rows = [
        dict(
            meta,
            peptide="PEPTIDEK",
            sample_id=sid,
            mhc_restriction=allele,
            is_predicted_restriction=sid == "predicted",
            qualitative_measurement="Positive",
        )
        for sid, allele in [
            ("serotypes", "HLA-B27"),
            ("serotypes", "HLA-B39"),
            ("direct", "HLA-A*03:01"),
            ("predicted", "HLA-A*03:01"),
        ]
    ]
    pq.write_table(
        pa.Table.from_pylist(rows), bundle / "mhc_ligand_ms_observations.parquet", row_group_size=1
    )
    # Undetected observations use a separate migration path, also grouped by sample.
    negatives = [
        dict(
            meta,
            peptide="PEPTIDEK",
            cell_line_name="untreated",
            assay_modality="ms",
            ms_outcome_status="negative",
            mhc_restriction=target,
        )
        for target in ("HLA-A*02:01", "HLA-A*03:01")
    ]
    pq.write_table(
        pa.Table.from_pylist(negatives), bundle / "other_assays.parquet", row_group_size=1
    )
    qms = tmp_path / "qms.parquet"
    targets = ["HLA-A*03:01", "HLA-A*02:01"]
    injections = [
        {
            "dataset_id": "test_panel",
            "sample_id": "injection1",
            "mhc_class": "I",
            "measurement_id": str(i),
            "mhc_allele_set": target,
            "measured_pool": "hla_class_i_elution",
            "mhc_species": "Homo sapiens",
            "mhc_construct": "native_endogenous",
            "value_status": "observed",
            "peptide": ["PEPTIDEK", "PEPTIDEL"][i],
            "quantitative_value": 12.0,
            "quantity_kind": "intensity",
        }
        for i, target in enumerate(targets)
    ]
    pq.write_table(pa.Table.from_pylist(injections), qms, row_group_size=1)
    processing = tmp_path / "processing.parquet"
    pd.DataFrame(
        [
            {
                "dataset_id": "test_coords",
                "assay_record_id": str(i),
                "processing_pathway": "cell_free_proteasome_digest",
                "endpoint": "proteasome_cleavage",
                "quant_value": 4.0,
                "quant_unit": "peak_area",
                "value_status": "observed",
                "peptide": "PEPTIDEK",
                "start_pos": i,
            }
            for i in [-1, 1]
        ]
    ).to_parquet(processing, index=False)
    out = tmp_path / "release"
    build_release(
        out,
        bundle_dir=bundle,
        quantitative_ms_path=qms,
        processing_assays_path=processing,
        proteome_sources=[],
        mhc_catalog=_OfflineMhcCatalog(),
        structural_registers_path="",
        verify=True,
        verbose=False,
    )
    by_key = {r["sample_key"]: r for r in pq.read_table(out / "samples.parquet").to_pylist()}
    (migrated,) = [row for key, row in by_key.items() if key.startswith("other_ms_neg:")]
    assert migrated["mhc_allele_set_completeness"] == "partial_subset"
    assert not by_key["ms:serotypes"]["is_monoallelic"]
    assert by_key["ms:direct"]["mhc_allele_set_completeness"] == "partial_subset"
    assert by_key["ms:predicted"]["mhc_allele_set_completeness"] == "complete"
    assert by_key["ms:predicted"]["mhc_ids"] == by_key["ms:direct"]["mhc_ids"]
    (injection,) = [r for k, r in by_key.items() if k.startswith("qms:")]
    assert injection["mhc_typing_resolution"] == "multi_allele"
    assert len(injection["mhc_ids"]) == 2
    alleles = {
        r["mhc_id"]: r["canonical_allele"] for r in pq.read_table(out / "mhc.parquet").to_pylist()
    }
    obs = pq.read_table(out / "mhc_ms_peptides.parquet").to_pylist()
    assert [
        alleles[r["mhc_ids"][0]] for r in obs if r["sample_id"] == injection["sample_id"]
    ] == targets
    assert pq.read_table(out / "processing_assays.parquet")["cleavage_site"].to_pylist() == [
        None,
        1,
    ]
