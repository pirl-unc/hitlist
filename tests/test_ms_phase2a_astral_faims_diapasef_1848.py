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

"""Tests for #1848 Phase 2a: Astral nDIA, FAIMS-DIA, HeLa dia-PASEF, and PTM fixes."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from hitlist.curation import load_ms_acquisition
from hitlist.peptide_modifications import normalize_peptide_ptms
from hitlist.quantitative_ms import (
    ingest_quantitative_ms_dataset,
    load_quantitative_ms_registry,
    validate_quantitative_ms_frame,
)
from hitlist.release.vocab import normalize_perturbation_mode
from hitlist.training_export import (
    normalize_ms_acquisition_scheme,
    normalize_ms_analyzer_family,
    normalize_ms_ion_mobility,
    normalize_ms_prep_protocol,
    normalize_ms_rescoring_method,
    normalize_ms_search_mode,
)


def test_phase2a_registry_and_ms_acquisition_entries() -> None:
    reg = load_quantitative_ms_registry()
    acq = load_ms_acquisition()
    acq_pmids = acq["pmids"] if isinstance(acq, dict) and "pmids" in acq else acq[0]

    expected = {
        "mhc1_tip_2026_astral_mae": 41571884,
        "melanoma_2026_astral_shla": 42901311,
        "uorf_2025_faims_dia": 40866359,
        "torres_fernandez_2026_h1048_faims_dia": 42711693,
        "willems_2025_diapasef_hela": 41166551,
    }
    for ds_id, pmid in expected.items():
        assert ds_id in reg
        assert reg[ds_id]["ingestion_status"] == "ingestible"
        assert int(reg[ds_id]["pmid"]) == pmid
        assert pmid in acq_pmids
        for asset in reg[ds_id]["source_assets"]:
            assert len(str(asset["sha256"])) == 64
            assert int(asset["size_bytes"]) > 0


def test_multi_unimod_and_peaks_nterm_acetyl_ptm_normalization() -> None:
    # Multi-UniMod DIA-NN strings must never be split on the colon inside (UniMod:28)
    ptms, pf, has_ptm = normalize_peptide_ptms("QCVTESTK", "Q(UniMod:28)C(UniMod:4)VTESTK")
    assert ptms == "cys_carbamidomethyl;pyro_glu"
    assert pf == "Q[Gln->pyro-Glu]C[Carbamidomethyl]VTESTK"
    assert has_ptm is True

    ptms2, pf2, has_ptm2 = normalize_peptide_ptms("ECVTESTK", "E(UniMod:27)C(UniMod:312)VTESTK")
    assert ptms2 == "cys_cysteinylation;pyro_glu"
    assert pf2 == "E[Glu->pyro-Glu]C[Cysteinyl]VTESTK"
    assert has_ptm2 is True

    # PEAKS 12.5 puts N-terminal acetylation after residue 1 as "A(+42.01)..."
    ptms3, pf3, has_ptm3 = normalize_peptide_ptms(
        "AAAAAAGAGPEMVRGQVFDVGPR",
        "Acetylation (N-term);Oxidation (M) | A(+42.01)AAAAAGAGPEM(+15.99)VRGQVFDVGPR",
    )
    assert ptms3 == "met_ox;nterm_acetylation"
    assert pf3 == "[Acetyl]-AAAAAAGAGPEM[Oxidation]VRGQVFDVGPR"
    assert has_ptm3 is True

    # Spectronaut inline N-term acetyl and carbamidomethyl
    ptms4, pf4, _ = normalize_peptide_ptms(
        "MMGHRPVLV", "_[Acetyl (Protein N-term)]M[Oxidation (M)]MGHRPVLV_"
    )
    assert ptms4 == "met_ox;nterm_acetylation"
    assert pf4 == "[Acetyl]-M[Oxidation]MGHRPVLV"


def test_parse_mhc1_tip_2026_astral_mae_fixture(tmp_path: Path) -> None:
    # 1. Astral narrow-window DIA IP vs MAE (MB_41)
    mb41 = pd.DataFrame(
        {
            "Protein.Group": ["P12345", "Q99999"],
            "Protein.Ids": ["P12345", "Q99999"],
            "Genes": ["GENE1", "GENE2"],
            "Stripped.Sequence": ["SIINFEKLK", "QCVTESTKL"],
            "Modified.Sequence": ["SIINFEKLK", "Q(UniMod:28)C(UniMod:312)VTESTKL"],
            "Precursor.Charge": [2, 2],
            r"D:\Mayukha\mhc1tip_vs_ip\20250321_Astral_DIA_MB_41_mhc1IP_1M_1.raw": [12000.0, None],
            r"D:\Mayukha\mhc1tip_vs_ip\20250321_Astral_DIA_MB_41_mhc1tip_1M_1.raw": [
                15000.0,
                8400.0,
            ],
        }
    )
    mb41.to_csv(tmp_path / "MB_41_IP_vs_MHC1-TIP_DIANN_report.pr_matrix.tsv", sep="\t", index=False)

    # 2. Exploris DDA WT vs B2M-KO (MB_30)
    mb30 = pd.DataFrame(
        {
            "Peptide Sequence": ["GILGFVFTL", "CONTAMPEP"],
            "Charges": ["2", "1,2"],
            "Protein": ["sp|P11111|G1_HUMAN", "sp|P22222|G2_HUMAN"],
            "Protein ID": ["P11111", "P22222"],
            "Gene": ["G1", "G2"],
            "WT Spectral Count": [5, 0],
            "B2M_KO Spectral Count": [0, 2],
            "WT Intensity": [50000.0, 0.0],
            "B2M_KO Intensity": [0.0, 1200.0],
            "WT Match Type": ["MS/MS", "unmatched"],
            "B2M_KO Match Type": ["unmatched", "MBR"],
        }
    )
    mb30.to_csv(
        tmp_path / "MB_30_A375_WT_and_B2M-KO_MHC1-TIP_fragpipe_combined_peptide.tsv",
        sep="\t",
        index=False,
    )

    # 3. Astral directDIA PDTF (MB_46)
    mb46 = pd.DataFrame(
        {
            "Protein.Ids": ["P55263"],
            "Genes": ["ADK"],
            "Stripped.Sequence": ["AAAEEEPKPK"],
            "Modified.Sequence": ["(UniMod:1)AAAEEEPKPK"],
            "Precursor.Charge": [2],
            r"D:\Mayukha\MB_46\20250403_Astral_DIA_MB_46_PDTF1.raw": [4572.5],
        }
    )
    mb46.to_csv(
        tmp_path / "MB_46_TumourFragments_immunopeptidomes_directDIA_report.pr_matrix.tsv",
        sep="\t",
        index=False,
    )

    df = ingest_quantitative_ms_dataset("mhc1_tip_2026_astral_mae", tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 6
    assert df["measurement_id"].is_unique

    ip_row = df.loc[df["condition_id"] == "mhc1_tip_mb41_a375_ip_1m"].iloc[0]
    assert ip_row["prep_protocol"] == "acid_elution_ip"
    assert ip_row["ip_antibody"] == "W6/32"
    assert normalize_ms_analyzer_family(str(ip_row["instrument"])) == "orbitrap_astral"
    assert normalize_ms_acquisition_scheme(str(ip_row["acquisition_mode"])) == "narrow_window_dia"

    mae_rows = df.loc[df["condition_id"] == "mhc1_tip_mb41_a375_mae_1m"]
    assert set(mae_rows["prep_protocol"]) == {"mild_acid_surface"}
    assert normalize_ms_prep_protocol("mild_acid_surface") == "mild_acid_elution"
    assert set(mae_rows["ip_antibody"]) == {"none"}
    ptm_row = mae_rows.loc[mae_rows["peptide"] == "QCVTESTKL"].iloc[0]
    assert ptm_row["peptide_modifications"] == "cys_cysteinylation;pyro_glu"

    ko_row = df.loc[df["condition_id"] == "mhc1_tip_mb30_a375_b2m_ko"].iloc[0]
    assert ko_row["mhc_allele_set"] == ""
    assert ko_row["mhc_construct"] == "none"
    assert ko_row["absent_machinery"] == "B2M"
    assert bool(ko_row["is_match_between_runs"]) is True
    assert ko_row["ms_id_evidence"] == "match_between_runs"

    pdtf_row = df.loc[df["condition_id"] == "mhc1_tip_mb46_pdtf_direct_dia"].iloc[0]
    assert pdtf_row["mhc_allele_set"] == ""
    assert pdtf_row["peptide_modifications"] == "nterm_acetylation"
    assert normalize_ms_rescoring_method(str(pdtf_row["search_engine"])) == "msbooster"


def test_parse_melanoma_2026_astral_shla_fixture(tmp_path: Path) -> None:
    wb = tmp_path / "Melanoma_plasma_Tissue_complete.xlsx"
    tissue = pd.DataFrame(
        {
            "Peptide": ["AAAAAAGAGPEMVRGQVFDVGPR", "DENOVOPEPTIDE"],
            "z": [3, 2],
            "RT": [17.59, 12.10],
            "Area Sample 8": [2170.0, 900.0],
            "Source File": [
                "27704_Frozen_tissue_HLA_I_Surgery.raw",
                "27704_Frozen_tissue_HLA_I_Surgery.raw",
            ],
            "Accession": ["P28482", "Q00001"],
            "Gene": ["MAPK1", "UNK"],
            "Database": ["TARGET", "TARGET"],
            "PTM": ["Acetylation (N-term);Oxidation (M)", ""],
            "tag(>=0.0%)": ["A(+42.01)AAAAAGAGPEM(+15.99)VRGQVFDVGPR", "DENOVOPEPTIDE"],
            "Found By": ["DB Search", "DeepNovo"],
        }
    )
    plasma = pd.DataFrame(
        {
            "Peptide": ["AEEEIDEIRK"],
            "z": [2],
            "RT": [12.04],
            "Area Sample 12": [2530.0],
            "Source File": ["27704_Plasma_HLA_I_pre-surgery.raw"],
            "Accession": ["Q5T1M5"],
            "Gene": ["FKBP15"],
            "Database": ["TARGET"],
            "PTM": ["Acetylation (N-term)"],
            "tag(>=0.0%)": ["A(+42.01)EEEIDEIRK"],
            "Found By": ["DB Search"],
        }
    )
    cryptic = pd.DataFrame(
        {
            "Peptide": ["CRYPTICPEP"],
            "z": [2],
            "RT": [10.0],
            "Area 27704_Tissue_HLA-I": [500.0],
            "Database": ["CONTAMINANT"],
            "Found By": ["DB Search"],
        }
    )
    with pd.ExcelWriter(wb) as writer:
        tissue.to_excel(writer, sheet_name="Patient1_tissue", index=False)
        plasma.to_excel(writer, sheet_name="Patient1_Plasma", index=False)
        cryptic.to_excel(writer, sheet_name="Patient 1 cryptic", index=False)

    df = ingest_quantitative_ms_dataset("melanoma_2026_astral_shla", tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 2
    t_row = df.loc[df["measured_pool"] == "hla_class_i_elution"].iloc[0]
    p_row = df.loc[df["measured_pool"] == "plasma_shla_class_i_elution"].iloc[0]
    assert t_row["prep_protocol"] == "acid_elution_ip"
    assert p_row["prep_protocol"] == "secreted_mhc_ip"
    assert p_row["extraction_method"] == "biofluid_native"
    assert p_row["control_condition_id"] == t_row["condition_id"]
    assert "HLA-A*30:04" in str(t_row["mhc_allele_set"])
    assert t_row["peptide_modifications"] == "met_ox;nterm_acetylation"
    assert p_row["peptide_proforma"] == "[Acetyl]-AEEEIDEIRK"


def test_parse_spectronaut_faims_dia_uorf_and_h1048_fixtures(tmp_path: Path) -> None:
    # uORF 2025 MDA-MB-231 fixture
    uorf_dir = tmp_path / "uorf"
    uorf_dir.mkdir()
    uorf_df = pd.DataFrame(
        {
            "PG.ProteinGroups": ["O75152", "P62937"],
            "PG.Genes": ["ZC3H11A", "PPIA"],
            "EG.IntModifiedPeptide": ["_AEKPVLTAV_", "_FIC[+57]TAKTEW_"],
            "EG.PrecursorId": ["_AEKPVLTAV_.2", "_FIC[Carbamidomethyl (C)]TAKTEW_.2"],
            "[1] 231_ctrl_CV_-50_bio1.EG.TotalQuantity (Settings)": ["12345.6", "Filtered"],
            "[2] 231_PTX_CV_-65_bio1.EG.TotalQuantity (Settings)": ["Filtered", "9876.5"],
            "[1] 231_ctrl_CV_-50_bio1.EG.Qvalue": [0.0005, "Filtered"],
            "[2] 231_PTX_CV_-65_bio1.EG.Qvalue": ["Filtered", 0.0012],
            "[1] 231_ctrl_CV_-50_bio1.EG.MeanApexRT": [42.1, "Filtered"],
            "[2] 231_PTX_CV_-65_bio1.EG.MeanApexRT": ["Filtered", 55.4],
        }
    )
    uorf_df.to_csv(
        uorf_dir
        / "231_uORFs_PTX_all-reps_directDIA_generic-uORF-DB_Report_immunopeptidomics_v2_Pivot.xls",
        sep="\t",
        index=False,
    )
    out_u = ingest_quantitative_ms_dataset("uorf_2025_faims_dia", uorf_dir)
    validate_quantitative_ms_frame(out_u)
    assert len(out_u) == 2
    assert set(out_u["faims_cv_voltages"]) == {"-50", "-65"}
    assert set(out_u["ion_mobility_mode"]) == {"FAIMS"}
    assert normalize_ms_ion_mobility("FAIMS", "Orbitrap Exploris 480", "DIA") == "faims"
    assert normalize_ms_search_mode("direct_dia", "Spectronaut 17.6", "dia") == "direct_dia"
    ptx_row = out_u.loc[out_u["perturbation_mode"] == "drug"].iloc[0]
    assert ptx_row["peptide"] == "FICTAKTEW"
    assert ptx_row["peptide_modifications"] == "cys_carbamidomethyl"
    assert ptx_row["control_condition_id"] == "uorf_2025_faims_dia_mdamb231_ctrl_cvneg65"

    # Torres-Fernandez 2026 NCI-H1048 fixture
    h_dir = tmp_path / "h1048"
    h_dir.mkdir()
    h_df = pd.DataFrame(
        {
            "PG.ProteinGroups": ["P07919"],
            "PG.Genes": ["UQCRH"],
            "EG.IntModifiedPeptide": ["_TVREQC[+57]EQL_"],
            "EG.PrecursorId": ["_TVREQC[Carbamidomethyl (C)]EQL_.2"],
            "[1] H1048_ctrl_CV_-50_bio1.EG.TotalQuantity (Settings)": ["4100.0"],
            "[2] H1048_SMG1i_CV_-50_bio1.EG.TotalQuantity (Settings)": ["8200.0"],
            "[1] H1048_ctrl_CV_-50_bio1.EG.Qvalue": [0.0001],
            "[2] H1048_SMG1i_CV_-50_bio1.EG.Qvalue": [0.0002],
            "[1] H1048_ctrl_CV_-50_bio1.EG.MeanApexRT": [28.3],
            "[2] H1048_SMG1i_CV_-50_bio1.EG.MeanApexRT": [28.4],
        }
    )
    h_df.to_csv(
        h_dir / "H1048_SMG1i_directDIA_CV_-50_no-rep3_Report_immunopeptidomics_v2_Pivot.xls",
        sep="\t",
        index=False,
    )
    out_h = ingest_quantitative_ms_dataset("torres_fernandez_2026_h1048_faims_dia", h_dir)
    validate_quantitative_ms_frame(out_h)
    assert len(out_h) == 2
    assert set(out_h["cell_line_name"]) == {"NCI-H1048"}
    assert "HLA-A*23:01" in str(out_h["mhc_allele_set"].iloc[0])
    smg_row = out_h.loc[out_h["perturbation_target"] == "SMG1"].iloc[0]
    assert smg_row["inhibitor_compound"] == "SMG1i"
    assert float(smg_row["inhibitor_concentration_um"]) == 0.5


def test_parse_willems_2025_diapasef_hela_fixture(tmp_path: Path) -> None:
    report = pd.DataFrame(
        {
            "Run": [
                "T064145_AurEl8_PM8_DIAIMP_CMB-1719_hela_1_RD6_1_11084",
                "T064137_AurEl8_PM8_DIAIMP_CMB-1719_helalis_1_RD2_1_11076",
                "T064137_AurEl8_PM8_DIAIMP_CMB-1719_helalis_1_RD2_1_11076",
            ],
            "Stripped.Sequence": ["AAAAAAAAAAGAAGGRG", "LISTERIAPEP", "DECOYPEPTIDE"],
            "Modified.Sequence": [
                "(UniMod:1)AAAAAAAAAAGAAGGRG",
                "LISTERIAPEP",
                "DECOYPEPTIDE",
            ],
            "Precursor.Charge": [2, 2, 2],
            "Decoy": [0, 0, 1],
            "Protein.Ids": [
                "sp|Q86U42|PABP2_HUMAN",
                "tr|A0A3Q0NGG1|A0A3Q0NGG1_LISMG",
                "sp|Q00000|DEC_HUMAN",
            ],
            "RT": [34.36, 22.15, 19.0],
            "IM": [1.055, 0.912, 0.850],
            "Precursor.Quantity": [12945.9, 3400.0, 500.0],
            "Q.Value": [1.9e-6, 0.004, 0.001],
        }
    )
    pq_path = tmp_path / "report.parquet"
    report.to_parquet(pq_path, index=False)
    zp = tmp_path / "multiengine_pipeline_diaTracer.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.write(pq_path, arcname="report.parquet")
    pq_path.unlink()

    df = ingest_quantitative_ms_dataset("willems_2025_diapasef_hela", tmp_path)
    validate_quantitative_ms_frame(df)
    assert len(df) == 2
    assert set(df["cell_line_name"]) == {"HeLa"}
    assert set(df["acquisition_mode"]) == {"DIA-PASEF"}
    assert normalize_ms_rescoring_method(str(df["search_engine"].iloc[0])) == "tims2rescore"
    lismo_row = df.loc[df["peptide"] == "LISTERIAPEP"].iloc[0]
    assert lismo_row["source_organism"] == "Listeria monocytogenes"
    assert lismo_row["perturbation_mode"] == "infection"
    assert normalize_perturbation_mode(str(lismo_row["perturbation_mode"])) == (
        "infection_or_antigen_pulse"
    )
    assert float(lismo_row["ion_mobility_inv_k0"]) == 0.912


def test_all_seven_dia_schemes_emit_paired_dia_vs_dda_comparisons_1850() -> None:
    """#1850: every DIA scheme in _DIA_ACQ_SCHEMES pairs with dda & dda_pasef; mixed/targeted do not."""
    from hitlist.release.collate import _build_v2_paired_comparisons, _QmsContrastRow
    from hitlist.training_export import _DIA_ACQ_SCHEMES, _acquisition_contrasts

    def _row(obs_id: int, sample_id: int, scheme: str, val: float) -> _QmsContrastRow:
        return _QmsContrastRow(
            dataset_id="study_1850",
            obs_id=obs_id,
            sample_id=sample_id,
            measured_pool="hla_class_i_elution",
            acquisition_mode=scheme,
            ms_acquisition_scheme=scheme,
            sample_label="A375_ctrl",
            biological_replicate="rep1",
            condition_id=f"cond_{scheme}",
            control_condition_id="",
            contrast_group_id="cg_1",
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale="raw",
            unit="arbitrary_intensity",
            peptide="SIINFEKL",
            peptide_proforma="SIINFEKL",
            mhc_ids=[1],
            value=val,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
        )

    assert len(_DIA_ACQ_SCHEMES) == 7
    for dia_scheme in sorted(_DIA_ACQ_SCHEMES):
        for dda_scheme in ("dda", "dda_pasef"):
            tbl = _build_v2_paired_comparisons(
                [_row(1, 10, dia_scheme, 200.0), _row(2, 20, dda_scheme, 100.0)]
            )
            assert tbl.num_rows == 1, f"Expected 1 pair for {dia_scheme} vs {dda_scheme}"
            assert tbl.column("comparison_type").to_pylist() == ["dia_vs_dda"]

            # Legacy training_export._acquisition_contrasts uses the exact same DIA scheme set
            legacy_pairs = list(
                _acquisition_contrasts(
                    {
                        "study_id": ["pmid:12345", "pmid:12345"],
                        "split": ["train", "train"],
                        "contrast_group_id": ["cg_1", "cg_1"],
                        "dataset_id": ["study_1850", "study_1850"],
                        "pmid": [12345, 12345],
                        "reference_year": [2026, 2026],
                        "measured_pool": ["hla_class_i_elution", "hla_class_i_elution"],
                        "sample_label": ["A375_ctrl", "A375_ctrl"],
                        "biological_replicate": ["rep1", "rep1"],
                        "peptide": ["SIINFEKL", "SIINFEKL"],
                        "ms_acquisition_scheme": [dia_scheme, dda_scheme],
                        "ms_analyzer_family": ["orbitrap_astral", "orbitrap"],
                        "ms_ion_mobility": ["none", "none"],
                        "ms_fragmentation_mode": ["hcd", "hcd"],
                        "ms_alkylation_state": ["alkylated", "alkylated"],
                        "ms_labeling_chemistry": ["label_free", "label_free"],
                        "ms_prep_protocol": ["acid_elution_ip", "acid_elution_ip"],
                        "ms_search_mode": ["direct_dia", "database_search"],
                        "ms_rescoring_method": ["msbooster", "none"],
                        "ms_id_evidence": ["msms", "msms"],
                        "quantity_scale": ["raw", "raw"],
                        "unit": ["arbitrary_intensity", "arbitrary_intensity"],
                        "measurement_kind": ["intensity", "intensity"],
                        "value": [200.0, 100.0],
                        "value_status": ["observed", "observed"],
                        "lod_value": [None, None],
                        "observation_id": ["o1", "o2"],
                        "condition_id": ["c1", "c2"],
                        "mhc_ids": [[1], [1]],
                    }
                )
            )
            assert len(legacy_pairs) == 1

    # Negative controls: mixed and targeted schemes must never emit dia_vs_dda pairs
    for non_dia in ("mixed", "surequant", "prm", "mrm", "tomahaq"):
        tbl = _build_v2_paired_comparisons([_row(1, 10, non_dia, 200.0), _row(2, 20, "dda", 100.0)])
        assert tbl.num_rows == 0, f"Unexpected dia_vs_dda pair for {non_dia}"


def test_explicit_sample_search_and_rescoring_survive_study_defaults_1851(
    tmp_path: Path, monkeypatch
) -> None:
    """#1851: explicit overrides survive on both bundle & qMS paths; missing inherits defaults; bulk stays separate."""
    import hitlist.release.collate as collate_mod
    from hitlist.release.collate import (
        MhcCatalogBuilder,
        SampleRegistry,
        _FactParquetWriter,
        _overlay_curated_ms_protocol,
        _stream_quantitative_ms,
        _TrainingSetOverlapIndex,
    )

    # 1. Direct _overlay_curated_ms_protocol: explicit sample values survive by default
    sample = {
        "ms_acquisition_scheme": "dia",
        "ms_search_mode": "spectral_library",
        "ms_rescoring_method": "none",
    }
    study = {"ms_search_mode": "direct_dia", "ms_rescoring_method": "msbooster"}
    preserved = _overlay_curated_ms_protocol(sample, study)
    assert preserved["ms_search_mode"] == "spectral_library"
    assert preserved["ms_rescoring_method"] == "none"

    # When fields were omitted on the sample row and inferred from search_engine, study defaults apply
    upgraded = _overlay_curated_ms_protocol(
        sample, study, inferred_axes={"ms_search_mode", "ms_rescoring_method"}
    )
    assert upgraded["ms_search_mode"] == "direct_dia"
    assert upgraded["ms_rescoring_method"] == "msbooster"

    # 2. Bundle path: explicit rescoring_method="none" survives on PMID 42228098, while blank inherits msbooster
    bundle_pq = tmp_path / "samples.parquet"
    pd.DataFrame(
        [
            {
                "sample_id": "s_explicit_none",
                "pmid": 42228098,
                "study_id": "pmid:42228098",
                "sample_label": "sample_none",
                "species": "Homo sapiens",
                "mhc_class": "I",
                "instrument": "ZenoTOF 7600+",
                "search_engine": "FragPipe",
                "search_mode": "database_search",
                "rescoring_method": "none",
            },
            {
                "sample_id": "s_omitted",
                "pmid": 42228098,
                "study_id": "pmid:42228098",
                "sample_label": "sample_omitted",
                "species": "Homo sapiens",
                "mhc_class": "I",
                "instrument": "ZenoTOF 7600+",
                "search_engine": "FragPipe",
                "search_mode": "",
                "rescoring_method": "",
            },
        ]
    ).to_parquet(bundle_pq, index=False)
    reg_samps = SampleRegistry()
    mhc_bundle = MhcCatalogBuilder(catalog=object())
    mhc_bundle.finalize_table()
    reg_samps.load_bundle_ms_samples(bundle_pq, mhc_bundle, {})
    assert reg_samps.ms_proto_by_sid["s_explicit_none"]["ms_rescoring_method"] == "none"
    assert reg_samps.ms_proto_by_sid["s_omitted"]["ms_rescoring_method"] == "msbooster"

    # 3. Quantitative MS path: mixed empirical library arm, direct_dia arm, explicit rescoring="none" arm,
    # unannotated FragPipe arm inheriting curated study msbooster, and separate bulk proteome arm.
    qms_pq = tmp_path / "quantitative_ms.parquet"
    base_row = {
        "dataset_id": "ds_mixed_1851",
        "pmid": 999851,
        "study_label": "Mixed DIA & Rescoring Study",
        "source_accession": "PXD999851",
        "source_file": "f.tsv",
        "source_locator": "row=1",
        "control_condition_id": "",
        "contrast_group_id": "",
        "biological_replicate": "1",
        "technical_replicate": "",
        "run_id": "r1",
        "organism_name": "Homo sapiens",
        "source_organism": "Homo sapiens",
        "mhc_species": "Homo sapiens",
        "cell_line_name": "A-375",
        "source_tissue": "Melanoma",
        "mhc_class": "I",
        "mhc_allele_set": "HLA-A*02:01",
        "mhc_construct": "native_endogenous",
        "extraction_method": "whole_cell_ip",
        "quantification_method": "DIA_LFQ",
        "peptide": "SIINFEKL",
        "peptide_modifications_raw": "",
        "peptide_proforma": "SIINFEKL",
        "parent_protein_raw": "P12345",
        "precursor_charge": "2",
        "quantity_kind": "intensity",
        "quantitative_value": 1000.0,
        "value_status": "observed",
        "measurement_unit": "arbitrary_intensity",
        "quantity_scale": "raw",
        "lod_value": None,
        "lloq_value": None,
        "lod_basis": "",
        "eligibility_status": "admitted",
        "instrument": "Orbitrap Astral",
        "fragmentation": "HCD",
        "ion_mobility_mode": "none",
        "alkylation_state": "unalkylated",
        "fdr_tier": "strict_le_1pct",
        "prep_protocol": "acid_elution_ip",
        "ip_antibody": "W6/32",
        "ms_id_evidence": "msms",
        "ms_sample_id": "",
        "quantification_level": "precursor",
        "n_supporting_psms": 2,
        "identification_qvalue": 0.001,
        "retention_time_min": 20.0,
        "ion_mobility_inv_k0": None,
        "active_machinery": "",
        "absent_machinery": "",
        "perturbation_target": "",
        "perturbation_mode": "none",
        "log2_fc_vs_control": None,
        "adj_pvalue": None,
    }
    qms_rows = [
        {
            **base_row,
            "measurement_id": "m1",
            "source_record_id": "sr1",
            "sample_id": "s_lib",
            "sample_label": "lib_arm",
            "condition_id": "arm_spectral_lib",
            "measured_pool": "hla_class_i_elution",
            "processing_pathway": "endogenous_whole_cell",
            "acquisition_mode": "narrow-window DIA",
            "search_engine": "DIA-NN 2.0",
        },
        {
            **base_row,
            "measurement_id": "m2",
            "source_record_id": "sr2",
            "sample_id": "s_direct",
            "sample_label": "direct_arm",
            "condition_id": "arm_direct_dia",
            "measured_pool": "hla_class_i_elution",
            "processing_pathway": "endogenous_whole_cell",
            "acquisition_mode": "narrow-window DIA",
            "search_engine": "DIA-NN 1.8.2",
        },
        {
            **base_row,
            "measurement_id": "m3",
            "source_record_id": "sr3",
            "sample_id": "s_fp_default",
            "sample_label": "fp_default",
            "condition_id": "arm_fp_default",
            "measured_pool": "hla_class_i_elution",
            "processing_pathway": "endogenous_whole_cell",
            "acquisition_mode": "DDA",
            "search_engine": "FragPipe 22.0",
        },
        {
            **base_row,
            "measurement_id": "m4",
            "source_record_id": "sr4",
            "sample_id": "s_fp_none",
            "sample_label": "fp_none",
            "condition_id": "arm_fp_explicit_none",
            "measured_pool": "hla_class_i_elution",
            "processing_pathway": "endogenous_whole_cell",
            "acquisition_mode": "DDA",
            "search_engine": "FragPipe 22.0",
        },
        {
            **base_row,
            "measurement_id": "m5",
            "source_record_id": "sr5",
            "sample_id": "s_bulk",
            "sample_label": "bulk_arm",
            "condition_id": "arm_bulk",
            "measured_pool": "matched_bulk_proteomics",
            "processing_pathway": "bulk_proteome",
            "acquisition_mode": "DIA",
            "search_engine": "FragPipe 22.0",
        },
    ]
    pd.DataFrame(qms_rows).to_parquet(qms_pq, index=False)

    monkeypatch.setattr(
        collate_mod,
        "load_quantitative_ms_registry",
        lambda: {
            "ds_mixed_1851": {
                "arm_metadata": {
                    "arm_spectral_lib": {"search_mode": "spectral_library"},
                    "arm_direct_dia": {"search_mode": "direct_dia"},
                    "arm_fp_explicit_none": {"rescoring_method": "none"},
                }
            }
        },
    )
    monkeypatch.setattr(
        collate_mod,
        "_load_ms_acq_protocol_by_pmid",
        lambda: {
            999851: {
                "ms_acquisition_scheme": "narrow_window_dia",
                "ms_analyzer_family": "orbitrap_astral",
                "ms_ion_mobility": "unknown",
                "ms_fragmentation_mode": "hcd",
                "ms_labeling_chemistry": "unknown",
                "ms_prep_protocol": "acid_elution_ip",
                "ms_search_mode": "direct_dia",
                "ms_rescoring_method": "msbooster",
            }
        },
    )

    samples = SampleRegistry()
    mhc_b = MhcCatalogBuilder(catalog=object())
    mhc_b.finalize_table()
    import itertools
    from collections import defaultdict

    mw = _FactParquetWriter(tmp_path / "mhc.parquet", "mhc_ms_peptides.parquet")
    bw = _FactParquetWriter(tmp_path / "bulk.parquet", "bulk_ms_peptides.parquet")
    try:
        _stream_quantitative_ms(
            qms_path=qms_pq,
            mhc_writer=mw,
            bulk_writer=bw,
            samples=samples,
            mhc_builder=mhc_b,
            pmid_to_year={},
            overlap_index=_TrainingSetOverlapIndex(None, registry={}),
            obs_counter=itertools.count(1),
            peptides_by_species=defaultdict(set),
            ptm_cache={},
            contrast_records=[],
        )
    finally:
        mw.close()
        bw.close()

    def _row_for(sample_token: str) -> dict:
        matches = [
            samples._rows[sid]
            for skey, sid in samples._key_to_id.items()
            if f":{sample_token}:" in skey
        ]
        assert len(matches) == 1, f"Expected 1 sample for {sample_token}, got {len(matches)}"
        return matches[0]

    # Explicit spectral_library arm survives study-wide direct_dia default
    assert _row_for("s_lib")["ms_search_mode"] == "spectral_library"
    # Direct DIA arm gets direct_dia
    assert _row_for("s_direct")["ms_search_mode"] == "direct_dia"
    # Unannotated FragPipe arm recovers curated study msbooster despite inferred "none"
    assert _row_for("s_fp_default")["ms_rescoring_method"] == "msbooster"
    # Explicit arm rescoring_method="none" survives curated study msbooster
    assert _row_for("s_fp_none")["ms_rescoring_method"] == "none"
    # Matched bulk arm stays strictly isolated from mhc_elution study defaults
    assert _row_for("s_bulk")["ms_search_mode"] == "spectral_library"
    assert _row_for("s_bulk")["ms_rescoring_method"] == "none"


def test_paired_comparisons_acquisition_and_cross_pool_with_negative_controls_1852() -> None:
    """#1852: matched acquisition & cross-pool pairs emit cleanly; mismatched dose/donor/scale/bulk do not."""
    from hitlist.release.collate import _build_v2_paired_comparisons, _QmsContrastRow

    def _r(
        *,
        ds: str,
        oid: int,
        sid: int,
        pool: str,
        acq: str,
        sch: str,
        slbl: str,
        rep: str,
        cid: str,
        ccid: str,
        cg: str,
        pep: str,
        pf: str | None = None,
        val: float,
        scale: str = "raw",
        unit: str = "arbitrary_intensity",
    ) -> _QmsContrastRow:
        return _QmsContrastRow(
            dataset_id=ds,
            obs_id=oid,
            sample_id=sid,
            measured_pool=pool,
            acquisition_mode=acq,
            ms_acquisition_scheme=sch,
            sample_label=slbl,
            biological_replicate=rep,
            condition_id=cid,
            control_condition_id=ccid,
            contrast_group_id=cg,
            perturbation_target="",
            processing_pathway="endogenous_whole_cell",
            quantity_scale=scale,
            unit=unit,
            peptide=pep,
            peptide_proforma=pf or pep,
            mhc_ids=[1],
            value=val,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
        )

    rows = [
        # 1. Supported MB_43 acquisition pair (25ng narrow_window_dia vs dda), plus multi-precursor disambiguation
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=1,
            sid=101,
            pool="hla_class_i_mild_acid_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 MHC1-TIP IFNg 25ng",
            rep="",
            cid="mhc1_tip_mb43_a375_ndia_ifng_25ng",
            ccid="",
            cg="mhc1_tip_mb43_a375_ifng_25ng_ndia_vs_dda",
            pep="SIINFEKL",
            pf="SIINFEKL[Oxidation]",
            val=99999.0,
        ),
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=2,
            sid=101,
            pool="hla_class_i_mild_acid_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 MHC1-TIP IFNg 25ng",
            rep="",
            cid="mhc1_tip_mb43_a375_ndia_ifng_25ng",
            ccid="",
            cg="mhc1_tip_mb43_a375_ifng_25ng_ndia_vs_dda",
            pep="SIINFEKL",
            pf="SIINFEKL",
            val=400.0,
        ),
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=3,
            sid=102,
            pool="hla_class_i_mild_acid_elution",
            acq="DDA",
            sch="dda",
            slbl="A-375 MHC1-TIP IFNg 25ng",
            rep="",
            cid="mhc1_tip_mb43_a375_dda_ifng_25ng",
            ccid="",
            cg="mhc1_tip_mb43_a375_ifng_25ng_ndia_vs_dda",
            pep="SIINFEKL",
            val=200.0,
        ),
        # Negative control: mismatched dose (100ng DDA only) must NOT pair with 25ng DIA
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=4,
            sid=103,
            pool="hla_class_i_mild_acid_elution",
            acq="DDA",
            sch="dda",
            slbl="A-375 MHC1-TIP IFNg 100ng",
            rep="",
            cid="mhc1_tip_mb43_a375_dda_ifng_100ng",
            ccid="",
            cg="mhc1_tip_mb43_a375_ifng_100ng_ndia_vs_dda",
            pep="DOSEMISMATCH",
            val=500.0,
        ),
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=5,
            sid=101,
            pool="hla_class_i_mild_acid_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 MHC1-TIP IFNg 25ng",
            rep="",
            cid="mhc1_tip_mb43_a375_ndia_ifng_25ng",
            ccid="",
            cg="mhc1_tip_mb43_a375_ifng_25ng_ndia_vs_dda",
            pep="DOSEMISMATCH",
            val=500.0,
        ),
        # 2. Supported cross-pool preparation pair (MB_41 MAE vs W6/32 IP, matched cell count & rep)
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=10,
            sid=201,
            pool="hla_class_i_mild_acid_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 MHC1-TIP MAE 1M rep 1 (Astral nDIA)",
            rep="1",
            cid="mhc1_tip_mb41_a375_mae_1m",
            ccid="mhc1_tip_mb41_a375_ip_1m",
            cg="mhc1_tip_mb41_ip_vs_mae_1m",
            pep="MAEVSIPPEP",
            val=800.0,
        ),
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=11,
            sid=202,
            pool="hla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 W6/32 IP 1M rep 1 (Astral nDIA)",
            rep="1",
            cid="mhc1_tip_mb41_a375_ip_1m",
            ccid="",
            cg="mhc1_tip_mb41_ip_vs_mae_1m",
            pep="MAEVSIPPEP",
            val=200.0,
        ),
        # Negative control: mismatched replicate/donor on cross-pool MAE vs IP must NOT pair
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=12,
            sid=203,
            pool="hla_class_i_mild_acid_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 MHC1-TIP MAE 1M rep 2 (Astral nDIA)",
            rep="2",
            cid="mhc1_tip_mb41_a375_mae_1m",
            ccid="mhc1_tip_mb41_a375_ip_1m",
            cg="mhc1_tip_mb41_ip_vs_mae_1m",
            pep="REPMISMATCH",
            val=800.0,
        ),
        _r(
            ds="mhc1_tip_2026_astral_mae",
            oid=13,
            sid=202,
            pool="hla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="A-375 W6/32 IP 1M rep 1 (Astral nDIA)",
            rep="1",
            cid="mhc1_tip_mb41_a375_ip_1m",
            ccid="",
            cg="mhc1_tip_mb41_ip_vs_mae_1m",
            pep="REPMISMATCH",
            val=200.0,
        ),
        # 3. Supported cross-pool tissue vs plasma sHLA pair (matched patient 1) + negative controls
        _r(
            ds="melanoma_2026_astral_shla",
            oid=20,
            sid=301,
            pool="plasma_shla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="Melanoma patient 1 plasma",
            rep="patient_1_27704",
            cid="melanoma_2026_p1_plasma",
            ccid="melanoma_2026_p1_tissue",
            cg="melanoma_2026_p1_tissue_vs_shla",
            pep="SHLAPEPTIDE",
            val=400.0,
            unit="peak_area",
        ),
        _r(
            ds="melanoma_2026_astral_shla",
            oid=21,
            sid=302,
            pool="hla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="Melanoma patient 1 tissue",
            rep="patient_1_27704",
            cid="melanoma_2026_p1_tissue",
            ccid="",
            cg="melanoma_2026_p1_tissue_vs_shla",
            pep="SHLAPEPTIDE",
            val=100.0,
            unit="peak_area",
        ),
        # Negative control: mismatched unit (arbitrary_intensity vs peak_area) must NOT cross-pair
        _r(
            ds="melanoma_2026_astral_shla",
            oid=22,
            sid=303,
            pool="plasma_shla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="Melanoma patient 2 plasma",
            rep="patient_2_47429",
            cid="melanoma_2026_p2_plasma",
            ccid="melanoma_2026_p2_tissue",
            cg="melanoma_2026_p2_tissue_vs_shla",
            pep="SCALEMISMATCH",
            val=400.0,
            unit="arbitrary_intensity",
        ),
        _r(
            ds="melanoma_2026_astral_shla",
            oid=23,
            sid=304,
            pool="hla_class_i_elution",
            acq="narrow-window DIA",
            sch="narrow_window_dia",
            slbl="Melanoma patient 2 tissue",
            rep="patient_2_47429",
            cid="melanoma_2026_p2_tissue",
            ccid="",
            cg="melanoma_2026_p2_tissue_vs_shla",
            pep="SCALEMISMATCH",
            val=100.0,
            unit="peak_area",
        ),
    ]

    tbl = _build_v2_paired_comparisons(rows)
    out = tbl.to_pylist()
    assert len(out) == 3

    by_pep = {r["peptide"]: r for r in out}
    assert set(by_pep) == {"SIINFEKL", "MAEVSIPPEP", "SHLAPEPTIDE"}

    # Unmodified precursor (obs_id=2, val=400) wins over modified precursor (obs_id=1)
    assert by_pep["SIINFEKL"]["comparison_type"] == "dia_vs_dda"
    assert by_pep["SIINFEKL"]["obs_id_a"] == 2
    assert by_pep["SIINFEKL"]["obs_id_b"] == 3
    assert by_pep["SIINFEKL"]["sample_id_a"] != by_pep["SIINFEKL"]["sample_id_b"]

    # Cross-pool MAE vs IP and plasma sHLA vs tissue mHLA carry explicit descriptive type & median-centered delta
    assert by_pep["MAEVSIPPEP"]["comparison_type"] == "elution_or_compartment"
    assert by_pep["MAEVSIPPEP"]["delta_unit"] == "median_centered_log2_delta"
    assert by_pep["MAEVSIPPEP"]["perturbation_target"] == (
        "cross_pool:hla_class_i_mild_acid_elution_vs_hla_class_i_elution"
    )
    assert by_pep["SHLAPEPTIDE"]["comparison_type"] == "elution_or_compartment"
    assert by_pep["SHLAPEPTIDE"]["delta_unit"] == "median_centered_log2_delta"
    assert by_pep["SHLAPEPTIDE"]["perturbation_target"] == (
        "cross_pool:plasma_shla_class_i_elution_vs_hla_class_i_elution"
    )
