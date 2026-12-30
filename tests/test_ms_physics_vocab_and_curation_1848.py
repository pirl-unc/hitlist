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

"""Tests for #1848 Phase 1: expanded MS physics vocabularies, overlays & free-win repairs."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hitlist.curation import (
    INSTRUMENT_FAMILY_VALUES,
    PREP_PROTOCOL_VALUES,
    RESCORING_METHOD_VALUES,
    SEARCH_MODE_VALUES,
    classify_instrument_family,
    classify_ion_mobility_mode,
    load_ms_acquisition,
)
from hitlist.export import _classify_instrument
from hitlist.quantitative_ms import (
    load_quantitative_ms_registry,
    parse_stopfer_2021_quantitative_tables,
    parse_tsao_2024_erap_hlae_tables,
)
from hitlist.release.collate import (
    SampleRegistry,
    _load_ms_acq_protocol_by_pmid,
    _overlay_curated_ms_protocol,
    _stream_quantitative_ms,
)
from hitlist.training_export import (
    MhcCatalogBuilder,
    normalize_ms_acquisition_scheme,
    normalize_ms_analyzer_family,
    normalize_ms_fragmentation_mode,
    normalize_ms_ion_mobility,
    normalize_ms_labeling_chemistry,
    normalize_ms_prep_protocol,
    normalize_ms_rescoring_method,
    normalize_ms_search_mode,
)


def test_1848_expanded_ms_physics_vocabularies_and_normalizers() -> None:
    assert "orbitrap_astral" in INSTRUMENT_FAMILY_VALUES
    assert "zenotof" in INSTRUMENT_FAMILY_VALUES
    assert {
        "acid_elution_ip_brp_fractionated",
        "acid_elution_ip_scx_fractionated",
        "sequential_ip",
        "low_input_micro_ip",
        "secreted_mhc_ip",
    } <= set(PREP_PROTOCOL_VALUES)
    assert {"direct_dia", "spectral_library", "targeted"} <= set(SEARCH_MODE_VALUES)
    assert {
        "tims2rescore",
        "oktoberfest",
        "msbooster",
        "inspire",
        "inferys",
        "iprophet",
    } <= set(RESCORING_METHOD_VALUES)

    # Instrument family classification
    assert classify_instrument_family("Orbitrap Astral") == "orbitrap_astral"
    assert _classify_instrument("Orbitrap Astral") == "Orbitrap Astral"
    assert classify_instrument_family("Orbitrap Astral FAIMS Pro") == "orbitrap_astral"
    assert classify_instrument_family("ZenoTOF 7600+") == "zenotof"
    assert _classify_instrument("ZenoTOF 7600+") == "ZenoTOF"
    assert classify_instrument_family("Orbitrap Astral; timsTOF Ultra") == "mixed"
    assert normalize_ms_analyzer_family("Orbitrap Astral", "orbitrap") == "orbitrap_astral"
    assert normalize_ms_analyzer_family("ZenoTOF 7600+", "tof") == "zenotof"

    # Acquisition schemes
    assert normalize_ms_acquisition_scheme("narrow-window DIA") == "narrow_window_dia"
    assert normalize_ms_acquisition_scheme("nDIA") == "narrow_window_dia"
    assert normalize_ms_acquisition_scheme("synchro-PASEF") == "synchro_pasef"
    assert normalize_ms_acquisition_scheme("slice-PASEF") == "slice_pasef"
    assert normalize_ms_acquisition_scheme("thunder-DDA-PASEF") == "dda_pasef"
    assert normalize_ms_acquisition_scheme("GPF-DIA") == "gpf_dia"
    assert normalize_ms_acquisition_scheme("BoxCar") == "boxcar"
    assert normalize_ms_acquisition_scheme("plexDIA") == "plexdia"
    assert normalize_ms_acquisition_scheme("MRMhr") == "prm"
    assert normalize_ms_acquisition_scheme("SureQuant;DDA") == "mixed"
    assert normalize_ms_acquisition_scheme("DDA-PASEF;DIA-PASEF") == "mixed"

    # Ion mobility modes
    assert classify_ion_mobility_mode("timsTOF HT", "synchro-PASEF") == "TIMS"
    assert classify_ion_mobility_mode("timsTOF SCP", "slice-PASEF") == "TIMS"
    assert normalize_ms_ion_mobility("", "Orbitrap Astral FAIMS Pro", "nDIA") == "faims"
    assert normalize_ms_ion_mobility("DTIMS", "", "") == "dtims"

    # Fragmentation modes
    assert normalize_ms_fragmentation_mode("EThcD") == "ethcd"
    assert normalize_ms_fragmentation_mode("ETciD") == "etcid"
    assert normalize_ms_fragmentation_mode("UVPD") == "uvpd"
    assert normalize_ms_fragmentation_mode("EAD") == "ead"
    assert normalize_ms_fragmentation_mode("ExCID") == "excid"
    assert normalize_ms_fragmentation_mode("ECD") == "ecd"
    assert normalize_ms_fragmentation_mode("ExCID;CID;EAD") == "mixed"

    # Charge-boosting / chemical derivatization labeling chemistries
    assert normalize_ms_labeling_chemistry("TMTpro 18-plex") == "tmtpro"
    assert normalize_ms_labeling_chemistry("TMT6plex") == "tmt"
    assert normalize_ms_labeling_chemistry("mTRAQ") == "mtraq"
    assert normalize_ms_labeling_chemistry("", "plexDIA_mTRAQ_ms1") == "mtraq"
    assert normalize_ms_labeling_chemistry("dimethyl") == "dimethyl"
    assert normalize_ms_labeling_chemistry("TMPP") == "tmpp"
    assert normalize_ms_labeling_chemistry("sulfo-NHS-acetate") == "sulfo_nhs_acetate"

    # Sample prep protocols
    assert (
        normalize_ms_prep_protocol("acid_elution_ip_brp_fractionated")
        == "acid_elution_ip_brp_fractionated"
    )
    assert (
        normalize_ms_prep_protocol("acid_elution_ip_scx_fractionated")
        == "acid_elution_ip_scx_fractionated"
    )
    assert normalize_ms_prep_protocol("sequential_ip") == "sequential_ip"
    assert normalize_ms_prep_protocol("low_input_micro_ip") == "low_input_micro_ip"
    assert normalize_ms_prep_protocol("soluble_hla_ip") == "secreted_mhc_ip"

    # Search modes & DL rescoring
    assert normalize_ms_search_mode("direct_dia", "Spectronaut 19", "dia") == "direct_dia"
    assert normalize_ms_search_mode("", "Spectronaut directDIA", "dia") == "direct_dia"
    assert normalize_ms_search_mode("", "diaTracer + MSFragger-DIA", "dia_pasef") == "direct_dia"
    assert normalize_ms_search_mode("", "DIA-NN 1.8.1", "narrow_window_dia") == "spectral_library"
    assert normalize_ms_rescoring_method("MSFragger", "", "msbooster") == "msbooster"
    assert normalize_ms_rescoring_method("FragPipe + TIMS2Rescore") == "tims2rescore"
    assert normalize_ms_rescoring_method("Oktoberfest (Prosit)") == "oktoberfest"
    assert normalize_ms_rescoring_method("inSPIRE") == "inspire"
    assert normalize_ms_rescoring_method("INFERYS") == "inferys"


def test_1848_curated_ms_acquisition_and_registry_free_win_repairs() -> None:
    acq = load_ms_acquisition()["pmids"]
    reg = load_quantitative_ms_registry()

    # Wahle 2023: plasma sHLA on timsTOF Ultra with AlphaPeptDeep spectral library
    assert acq[38043703]["instrument"] == "timsTOF Ultra"
    assert acq[38043703]["prep_protocol"] == "secreted_mhc_ip"
    assert acq[38043703]["search_mode"] == "spectral_library"
    assert reg["wahle_2023_imbas_diapasef"]["extraction_method"] == "biofluid_native"
    assert reg["wahle_2023_imbas_diapasef"]["prep_protocol"] == "secreted_mhc_ip"

    # A-375 2025: library-free Spectronaut direct_dia
    assert acq[40189142]["search_mode"] == "direct_dia"
    assert reg["a375_2025_erap1_ko_inh"]["search_mode"] == "direct_dia"

    # ExCID / ZenoTOF 7600+ / MSBooster
    assert acq[42228098]["instrument"] == "ZenoTOF 7600+"
    assert acq[42228098]["rescoring_method"] == "msbooster"
    proto_by_pmid = _load_ms_acq_protocol_by_pmid()
    assert proto_by_pmid[42228098]["ms_analyzer_family"] == "zenotof"
    assert proto_by_pmid[42228098]["ms_rescoring_method"] == "msbooster"

    # Tsao 2024: PXD052031-verified Orbitrap Eclipse + FAIMS (-40;-55;-70) + DDA + HCD + nonclassical
    assert acq[39561763]["instrument"] == "Orbitrap Eclipse"
    assert acq[39561763]["acquisition_mode"] == "DDA"
    assert acq[39561763]["ion_mobility_mode"] == "FAIMS"
    assert acq[39561763]["faims_cv_voltages"] == "-40;-55;-70"
    assert reg["tsao_2024_erap_hlae"]["mhc_class"] == "nonclassical"
    assert reg["tsao_2024_erap_hlae"]["acquisition_mode"] == "DDA"
    assert reg["tsao_2024_erap_hlae"]["instrument"] == "Orbitrap Eclipse"

    # Klaeger 2021 & high-volume DDA backfills
    assert acq[34391888]["prep_protocol"] == "acid_elution_ip_brp_fractionated"
    assert acq[34391888]["ion_mobility_mode"] == "FAIMS"
    assert acq[33789985]["acquisition_mode"] == "DDA"
    assert acq[33789985]["prep_protocol"] == "sequential_ip"
    assert acq[29115832]["acquisition_mode"] == "DDA"
    assert acq[33460454]["acquisition_mode"] == "DDA"

    # Overlay helper upgrades generic older bundle axes without clobbering explicit sample values (#1851)
    upgraded = _overlay_curated_ms_protocol(
        {
            "ms_acquisition_scheme": "unknown",
            "ms_analyzer_family": "tof",
            "ms_ion_mobility": "unknown",
            "ms_fragmentation_mode": "unknown",
            "ms_labeling_chemistry": "unknown",
            "ms_prep_protocol": "acid_elution_ip",
            "ms_search_mode": "unknown",
            "ms_rescoring_method": "none",
        },
        {
            "ms_acquisition_scheme": "dia",
            "ms_analyzer_family": "zenotof",
            "ms_ion_mobility": "faims",
            "ms_fragmentation_mode": "excid",
            "ms_labeling_chemistry": "tmtpro",
            "ms_prep_protocol": "sequential_ip",
            "ms_search_mode": "direct_dia",
            "ms_rescoring_method": "msbooster",
        },
        inferred_axes={"ms_rescoring_method"},
    )
    assert upgraded == {
        "ms_acquisition_scheme": "dia",
        "ms_analyzer_family": "zenotof",
        "ms_ion_mobility": "faims",
        "ms_fragmentation_mode": "excid",
        "ms_labeling_chemistry": "tmtpro",
        "ms_prep_protocol": "sequential_ip",
        "ms_search_mode": "direct_dia",
        "ms_rescoring_method": "msbooster",
    }


def test_1848_stopfer_2021_skmel5_alleles_and_dda_vs_surequant(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_a = wb.active
    assert ws_a is not None
    ws_a.title = "DatasetS2A"
    ws_a.append(["Header"] * 10)
    ws_a.append(["Peptide", "Mod", "Gene", "Prot", "D1", "D2", "D3", "B1", "B2", "B3"])
    ws_a.append(["GILGFVFTL", "", "M1", "P03485", 100.0, 110.0, 120.0, 200.0, 210.0, 220.0])
    ws_b = wb.create_sheet("DatasetS2B")
    ws_b.append(["Title"] * 9)
    ws_b.append(["Sub"] * 9)
    ws_b.append(["Peptide", "Mod", "Prot", "Gene", "R1", "R2", "R3", "R4", "R5"])
    ws_b.append(["NLVPMVATV", "", "P06725", "PP65", 1e5, 2e5, 3e5, 4e5, 5e5])
    wb.save(tmp_path / "pnas.2111173118.sd02.xlsx")

    wb4 = openpyxl.Workbook()
    ws4 = wb4.active
    assert ws4 is not None
    ws4.title = "T1"
    ws4.append(["Title"] * 10)
    ws4.append(["Col"] * 10)
    ws4.append(["", "", "", "", "", "VSDRVTVLY", "P12345", 5000.0, "", "GENE1"])
    wb4.save(tmp_path / "pnas.2111173118.sd04.xlsx")

    df = parse_stopfer_2021_quantitative_tables(tmp_path)
    skmel5_rows = df[df["measured_pool"] == "hla_class_i_elution"]
    t1_rows = df[df["measured_pool"] == "primary_tumor_hla_class_i_elution"]
    assert len(skmel5_rows) == 11
    assert set(skmel5_rows["mhc_allele_set"]) == {
        "HLA-A*02:01;HLA-A*11:01;HLA-B*07:02;HLA-B*40:01;HLA-C*03:04;HLA-C*07:02"
    }
    assert set(skmel5_rows["acquisition_mode"]) == {"DDA"}
    assert set(skmel5_rows["search_engine"]) == {"Proteome Discoverer"}
    assert len(t1_rows) == 1
    assert t1_rows["mhc_allele_set"].iloc[0] == ""
    assert t1_rows["acquisition_mode"].iloc[0] == "DDA"


def test_1848_tsao_2024_nonclassical_and_faims_dda(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "ID": [1],
            "Protein": ["PEPT12"],
            "Peptide Modified Sequence": ["VMAPRTLLL"],
            "Peptide_ID": ["PEPT12"],
            "Peptide_mod_Sequence": ["VMAPRTLLL"],
            "fmol_light": [12.5],
            "Peptide_comment": ["ok"],
            "Rep": [1],
            "Group": ["NTC"],
            "light Precursor": ["507.31++"],
            "Raw_file": ["r1.raw"],
        }
    ).to_csv(tmp_path / "HCT_AQUA.csv", index=False)

    df = parse_tsao_2024_erap_hlae_tables(tmp_path)
    assert len(df) == 1
    assert df["mhc_class"].iloc[0] == "nonclassical"
    assert df["instrument"].iloc[0] == "Orbitrap Eclipse"
    assert df["acquisition_mode"].iloc[0] == "DDA"
    assert df["ion_mobility_mode"].iloc[0] == "FAIMS"
    assert df["faims_cv_voltages"].iloc[0] == "-40;-55;-70"
    assert df["fragmentation"].iloc[0] == "HCD"
    assert df["alkylation_state"].iloc[0] == "unalkylated"


def test_1848_collate_qms_propagates_partial_subset_direct_dia_and_nonbulk_overlay(
    tmp_path: Path,
) -> None:
    from tests.test_training_export_1723_1725 import _MockMhcCatalog

    qms_path = tmp_path / "qms.parquet"
    df = pd.DataFrame(
        [
            {
                "measurement_id": "m1",
                "dataset_id": "phulphagar_2023_timstof_pasef",
                "pmid": 37142057,
                "study_label": "Phulphagar 2023",
                "source_record_id": "r1",
                "sample_id": "s_phul_hla2",
                "sample_label": "A375_HLA2_rep1",
                "condition_id": "phulphagar_2023_s6_a375_hla2_bulk",
                "control_condition_id": "",
                "biological_replicate": "1",
                "technical_replicate": "",
                "run_id": "run1",
                "ms_sample_id": "",
                "ip_antibody": "pan-HLA-II",
                "measured_pool": "hla_class_ii_elution",
                "mhc_allele_set": "HLA-DRB1*01:01",
                "mhc_class": "II",
                "mhc_construct": "native_endogenous",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_proforma": "PKYVKQNTLKLAT",
                "peptide_modifications_raw": "",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "A-375",
                "source_tissue": "Melanoma",
                "processing_pathway": "endogenous_whole_cell",
                "active_machinery": "",
                "absent_machinery": "",
                "contrast_group_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "quantification_method": "DDA_PASEF_SpectrumMill_MS1_intensity",
                "quantity_scale": "raw",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "lod_basis": "",
                "instrument": "timsTOF SCP",
                "acquisition_mode": "DDA-PASEF",
                "ion_mobility_mode": "TIMS",
                "fragmentation": "CID",
                "alkylation_state": "mixed",
                "prep_protocol": "sequential_ip",
                "search_engine": "Spectrum Mill 8.01",
                "ms_id_evidence": "msms",
                "quant_evidence_type": "msms_direct",
                "fdr_tier": "strict_le_1pct",
                "is_match_between_runs": False,
                "is_imputed": False,
                "quantitative_value": 1000.0,
                "lod_value": float("nan"),
                "lloq_value": float("nan"),
                "precursor_charge": "2",
                "n_supporting_psms": 2,
                "identification_qvalue": 0.001,
                "retention_time_min": 25.0,
                "ion_mobility_inv_k0": 0.92,
                "log2_fc_vs_control": float("nan"),
                "adj_pvalue": float("nan"),
            },
            {
                "measurement_id": "m2",
                "dataset_id": "a375_2025_erap1_ko_inh",
                "pmid": 40189142,
                "study_label": "A-375 2025",
                "source_record_id": "r2",
                "sample_id": "s_a375_dia",
                "sample_label": "A375_WT_DIA",
                "condition_id": "a375_wt",
                "control_condition_id": "",
                "biological_replicate": "1",
                "technical_replicate": "",
                "run_id": "run2",
                "ms_sample_id": "",
                "ip_antibody": "W6/32",
                "measured_pool": "hla_class_i_elution",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "mhc_construct": "native_endogenous",
                "peptide": "GILGFVFTL",
                "peptide_proforma": "GILGFVFTL",
                "peptide_modifications_raw": "",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "A-375",
                "source_tissue": "Melanoma",
                "processing_pathway": "endogenous_whole_cell",
                "active_machinery": "",
                "absent_machinery": "",
                "contrast_group_id": "a375_2025_erap1_ko_inh",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "quantification_method": "DIA_Spectronaut_MS2_intensity",
                "quantity_scale": "raw",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "lod_basis": "",
                "instrument": "Q Exactive HF-X",
                "acquisition_mode": "DIA",
                "ion_mobility_mode": "unknown",
                "fragmentation": "HCD",
                "alkylation_state": "unknown",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "Spectronaut 19",
                "ms_id_evidence": "msms",
                "quant_evidence_type": "dia_library_match",
                "fdr_tier": "moderate_le_5pct",
                "is_match_between_runs": False,
                "is_imputed": False,
                "quantitative_value": 5000.0,
                "lod_value": float("nan"),
                "lloq_value": float("nan"),
                "precursor_charge": "2",
                "n_supporting_psms": 1,
                "identification_qvalue": 0.01,
                "retention_time_min": 31.0,
                "ion_mobility_inv_k0": float("nan"),
                "log2_fc_vs_control": float("nan"),
                "adj_pvalue": float("nan"),
            },
            {
                "measurement_id": "m3",
                "dataset_id": "a375_2025_erap1_ko_inh",
                "pmid": 40189142,
                "study_label": "A-375 2025",
                "source_record_id": "r3",
                "sample_id": "s_a375_bulk",
                "sample_label": "A375_WT_bulk",
                "condition_id": "a375_wt",
                "control_condition_id": "",
                "biological_replicate": "1",
                "technical_replicate": "",
                "run_id": "run3",
                "ms_sample_id": "",
                "ip_antibody": "none",
                "measured_pool": "matched_bulk_proteomics",
                "mhc_allele_set": "",
                "mhc_class": "",
                "mhc_construct": "none",
                "peptide": "ELAGIGILTV",
                "peptide_proforma": "ELAGIGILTV",
                "peptide_modifications_raw": "",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "A-375",
                "source_tissue": "Melanoma",
                "processing_pathway": "bulk_proteome",
                "active_machinery": "",
                "absent_machinery": "",
                "contrast_group_id": "a375_2025_erap1_ko_inh_bulk",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "quantification_method": "DIA_DIANN_intensity",
                "quantity_scale": "raw",
                "measurement_unit": "arbitrary_intensity",
                "value_status": "observed",
                "lod_basis": "",
                "instrument": "Q Exactive HF-X",
                "acquisition_mode": "DIA",
                "ion_mobility_mode": "unknown",
                "fragmentation": "HCD",
                "alkylation_state": "alkylated",
                "prep_protocol": "enzymatic_digest",
                "search_engine": "DIA-NN",
                "ms_id_evidence": "msms_and_mbr",
                "quant_evidence_type": "dia_library_match",
                "fdr_tier": "strict_le_1pct",
                "is_match_between_runs": True,
                "is_imputed": False,
                "quantitative_value": 2000.0,
                "lod_value": float("nan"),
                "lloq_value": float("nan"),
                "precursor_charge": "2",
                "n_supporting_psms": 1,
                "identification_qvalue": 0.005,
                "retention_time_min": 40.0,
                "ion_mobility_inv_k0": float("nan"),
                "log2_fc_vs_control": float("nan"),
                "adj_pvalue": float("nan"),
            },
        ]
    )
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), qms_path)

    import itertools
    from collections import defaultdict

    from hitlist.release.collate import (
        _FactParquetWriter,
        _TrainingSetOverlapIndex,
    )

    mhc_builder = MhcCatalogBuilder(_MockMhcCatalog())
    mhc_builder.register_allele_sets(["HLA-DRB1*01:01", "HLA-A*02:01"])
    mhc_builder.finalize_table()
    samples = SampleRegistry()
    mhc_writer = _FactParquetWriter(tmp_path / "mhc_ms.parquet", "mhc_ms_peptides.parquet")
    bulk_writer = _FactParquetWriter(tmp_path / "bulk_ms.parquet", "bulk_ms_peptides.parquet")
    contrast_records: list = []
    peptides_by_species: dict[str, set[str]] = defaultdict(set)
    _stream_quantitative_ms(
        qms_path=qms_path,
        mhc_builder=mhc_builder,
        samples=samples,
        pmid_to_year={37142057: 2023, 40189142: 2025},
        overlap_index=_TrainingSetOverlapIndex(None),
        obs_counter=itertools.count(1),
        mhc_writer=mhc_writer,
        bulk_writer=bulk_writer,
        contrast_records=contrast_records,
        peptides_by_species=peptides_by_species,
        ptm_cache={},
    )
    mhc_writer.close()
    bulk_writer.close()

    phul = next(r for r in samples._rows if "s_phul_hla2" in r["sample_key"])
    a375_dia = next(r for r in samples._rows if "s_a375_dia" in r["sample_key"])
    a375_bulk = next(r for r in samples._rows if "s_a375_bulk" in r["sample_key"])
    assert phul["mhc_allele_set_completeness"] == "partial_subset"
    assert phul["ms_prep_protocol"] == "sequential_ip"
    assert a375_dia["ms_search_mode"] == "direct_dia"
    # Bulk proteomics arm must NOT inherit HLA-IP direct_dia search mode from dataset-level HLA-I
    assert a375_bulk["ms_search_mode"] == "spectral_library"
    assert a375_bulk["ms_prep_protocol"] == "enzymatic_digest"
