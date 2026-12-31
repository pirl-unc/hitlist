"""Regression tests for MS data integrity fixes (#1853, #1854, #1855, #1856, #1857, #1858, #1196, #1228)."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from pathlib import Path

import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.curation import load_ms_acquisition
from hitlist.processing_assays import normalize_processing_assay_table
from hitlist.quantitative_ms import (
    parse_a375_2025_erap1_workbook,
    parse_bassani_sternberg_2016_melanoma_workbook,
    parse_meurer_2021_dp_dm_supplements,
)
from hitlist.release.collate import (
    MhcCatalogBuilder,
    SampleRegistry,
    _aggregate_sample_ms_id_evidence,
    _build_v2_paired_comparisons,
    _FactParquetWriter,
    _QmsContrastRow,
    _stream_processing_assays,
    _stream_quantitative_ms,
    _TrainingSetOverlapIndex,
)
from hitlist.release.schema import NON_TRAINING_MS_ELIGIBILITY_STATUSES, SCHEMA_VERSION


def _qms_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "measurement_id": "m1",
        "dataset_id": "ds_test",
        "pmid": 40189142,
        "study_label": "Synthetic MS integrity test",
        "source_accession": "PXD000001",
        "source_record_id": "sr1",
        "source_file": "f.tsv",
        "source_locator": "row=1",
        "sample_id": "s1",
        "sample_label": "A375_WT",
        "condition_id": "cond_a",
        "control_condition_id": "",
        "contrast_group_id": "cg1",
        "biological_replicate": "rep1",
        "technical_replicate": "tech1",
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
        "measured_pool": "hla_class_i_elution",
        "processing_pathway": "endogenous_whole_cell",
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
        "instrument": "Q Exactive HF-X",
        "acquisition_mode": "DIA",
        "fragmentation": "HCD",
        "ion_mobility_mode": "none",
        "alkylation_state": "alkylated",
        "fdr_tier": "strict_le_1pct",
        "prep_protocol": "acid_elution_ip",
        "ip_antibody": "W6/32",
        "search_engine": "Spectronaut 19",
        "ms_id_evidence": "msms",
        "quant_evidence_type": "dia_direct_fragment",
        "ms_sample_id": "",
        "quantification_level": "precursor",
        "is_imputed": False,
        "is_match_between_runs": False,
        "n_supporting_psms": 2,
        "identification_qvalue": 0.001,
        "identification_pep": None,
        "retention_time_min": 20.0,
        "irt": 10.5,
        "irt_predicted": 10.8,
        "ion_mobility_inv_k0": None,
        "active_machinery": "",
        "absent_machinery": "",
        "perturbation_target": "",
        "perturbation_mode": "none",
        "log2_fc_vs_control": None,
        "adj_pvalue": None,
    }
    base.update(overrides)
    return base


def test_protein_group_comparisons_never_pair_distinct_proteins_or_units_1853() -> None:
    """#1853: blank-peptide protein groups pair strictly on identical protein_group_id + kind/unit/scale."""

    def _pg(
        *,
        oid: int,
        sid: int,
        cond: str,
        ctrl: str,
        pg: str,
        val: float,
        rep: str = "rep1",
        qkind: str = "lfq_intensity",
        scale: str = "normalized",
        unit: str = "arbitrary_intensity",
        stable_key: str = "",
    ) -> _QmsContrastRow:
        return _QmsContrastRow(
            dataset_id="a375_2025_erap1_ko_inh",
            obs_id=oid,
            sample_id=sid,
            measured_pool="matched_bulk_proteomics",
            acquisition_mode="DIA",
            ms_acquisition_scheme="dia",
            sample_label="bulk",
            biological_replicate=rep,
            condition_id=cond,
            control_condition_id=ctrl,
            contrast_group_id="bulk_cg",
            perturbation_target="ERAP1" if ctrl else "",
            processing_pathway="bulk_proteome",
            quantity_scale=scale,
            unit=unit,
            peptide="",
            peptide_proforma="",
            mhc_ids=[],
            value=val,
            lod_value=None,
            value_status="observed",
            log2_fc_vs_control=None,
            q_value=None,
            protein_group_id=pg,
            quantity_kind=qkind,
            stable_key=stable_key or f"mid_{oid}",
        )

    rows = [
        # Two distinct proteins in WT vs ERAP1_KO (reproduces Q16666 IFI16 vs Q8N9N2 ASCC1 bug!)
        _pg(oid=1, sid=10, cond="wt", ctrl="", pg="Q16666", val=100.0),
        _pg(oid=2, sid=10, cond="wt", ctrl="", pg="Q8N9N2", val=50.0),
        _pg(oid=3, sid=20, cond="erap1_ko", ctrl="wt", pg="Q16666", val=400.0),
        _pg(oid=4, sid=20, cond="erap1_ko", ctrl="wt", pg="Q8N9N2", val=25.0),
        # Protein present only in KO must NOT pair with Q16666/Q8N9N2 in WT
        _pg(oid=5, sid=20, cond="erap1_ko", ctrl="wt", pg="P99999_ONLY_KO", val=999.0),
        # Blank peptide AND blank protein_group_id must NEVER pair
        _pg(oid=6, sid=10, cond="wt", ctrl="", pg="", val=10.0),
        _pg(oid=7, sid=20, cond="erap1_ko", ctrl="wt", pg="", val=20.0),
        # Different measurement kind/unit/scale (Shapiro abundance vs lfq_intensity) must NOT cross-pair
        _pg(
            oid=8,
            sid=10,
            cond="wt",
            ctrl="",
            pg="P11111",
            val=10.0,
            qkind="abundance",
            scale="relative",
            unit="relative_abundance",
        ),
        _pg(
            oid=9,
            sid=20,
            cond="erap1_ko",
            ctrl="wt",
            pg="P11111",
            val=40.0,
            qkind="lfq_intensity",
            scale="normalized",
            unit="arbitrary_intensity",
        ),
        # Ambiguous duplicate protein-group controls in the same replicate must be refused
        _pg(oid=10, sid=10, cond="wt", ctrl="", pg="P_AMBIG", val=100.0, rep="rep2"),
        _pg(oid=11, sid=10, cond="wt", ctrl="", pg="P_AMBIG", val=200.0, rep="rep2"),
        _pg(oid=12, sid=20, cond="erap1_ko", ctrl="wt", pg="P_AMBIG", val=300.0, rep="rep2"),
    ]

    fwd = _build_v2_paired_comparisons(rows).to_pandas()
    rev = _build_v2_paired_comparisons(list(reversed(rows))).to_pandas()

    assert len(fwd) == 2
    assert set(fwd["protein_group_id"]) == {"Q16666", "Q8N9N2"}
    by_pg = fwd.set_index("protein_group_id")
    # Q16666: log2(400/100) = +2.0; Q8N9N2: log2(25/50) = -1.0
    assert by_pg.loc["Q16666", "delta_value"] == pytest.approx(2.0)
    assert by_pg.loc["Q8N9N2", "delta_value"] == pytest.approx(-1.0)
    assert by_pg.loc["Q16666", "quantity_kind"] == "lfq_intensity"

    # Reversed row order must produce identical protein-group deltas
    by_pg_rev = rev.set_index("protein_group_id")
    assert set(rev["protein_group_id"]) == {"Q16666", "Q8N9N2"}
    assert by_pg_rev.loc["Q16666", "delta_value"] == pytest.approx(2.0)
    assert by_pg_rev.loc["Q8N9N2", "delta_value"] == pytest.approx(-1.0)


def test_qms_preserves_eligibility_contaminants_irt_and_non_training_roles_1854(
    tmp_path: Path,
) -> None:
    """#1854: decoys, contaminants, Biognosys iRT, excluded batches, and differential summaries survive export."""
    assert SCHEMA_VERSION == 13
    assert {
        "reverse_decoy_flagged",
        "contaminant_flagged",
        "technical_standard_irt",
        "excluded_batch_per_author_legend",
        "differential_summary",
    } <= NON_TRAINING_MS_ELIGIBILITY_STATUSES

    qms_pq = tmp_path / "qms_1854.parquet"
    rows = [
        _qms_row(
            measurement_id="m_admitted",
            source_record_id="sr_admitted",
            peptide="GILGFVFTL",
            peptide_proforma="GILGFVFTL",
            parent_protein_raw="sp|42780-REF|SIRT1-REF",  # SIRT1 must NOT match iRT!
            eligibility_status="admitted",
        ),
        _qms_row(
            measurement_id="m_decoy",
            source_record_id="sr_decoy",
            peptide="DECOYPEPT",
            peptide_proforma="DECOYPEPT",
            measured_pool="proteasome_associated_peptides",
            eligibility_status="reverse_decoy_flagged",
        ),
        _qms_row(
            measurement_id="m_contam",
            source_record_id="sr_contam",
            peptide="KERATINPEP",
            peptide_proforma="KERATINPEP",
            measured_pool="proteasome_associated_peptides",
            eligibility_status="contaminant_flagged",
        ),
        _qms_row(
            measurement_id="m_irt",
            source_record_id="sr_irt",
            peptide="LGGNEQVTR",
            peptide_proforma="LGGNEQVTR",
            parent_protein_raw="Biognosys|iRT-Kit_WR_fusion",
            eligibility_status="deferred_endpoint_recipe",
        ),
        _qms_row(
            measurement_id="m_excluded_batch",
            source_record_id="sr_excl",
            peptide="BATCHEXCL",
            peptide_proforma="BATCHEXCL",
            eligibility_status="excluded_batch_per_author_legend",
        ),
        _qms_row(
            measurement_id="m_diff",
            source_record_id="sr_diff",
            peptide="DIFFSUMMARY",
            peptide_proforma="DIFFSUMMARY",
            measured_pool="hla_class_i_elution_differential_contrast",
            quantity_kind="log2_fold_change",
            measurement_unit="log2_fold_change",
            eligibility_status="admitted",
        ),
    ]
    pd.DataFrame(rows).to_parquet(qms_pq, index=False)

    samples = SampleRegistry()
    mhc_b = MhcCatalogBuilder(catalog=object())
    mhc_b.finalize_table()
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

    mhc_df = pd.read_parquet(tmp_path / "mhc.parquet").set_index("source_measurement_id")
    bulk_df = pd.read_parquet(tmp_path / "bulk.parquet").set_index("source_measurement_id")
    all_df = pd.concat([mhc_df, bulk_df])

    # SIRT1 is a real human protein, NOT Biognosys iRT
    assert all_df.loc["m_admitted", "eligibility_status"] == "admitted"
    assert not bool(all_df.loc["m_admitted", "is_potential_contaminant"])
    # Decoys, contaminants, and Biognosys iRT carry explicit statuses & is_potential_contaminant=True
    assert all_df.loc["m_decoy", "eligibility_status"] == "reverse_decoy_flagged"
    assert bool(all_df.loc["m_decoy", "is_potential_contaminant"])
    assert all_df.loc["m_contam", "eligibility_status"] == "contaminant_flagged"
    assert bool(all_df.loc["m_contam", "is_potential_contaminant"])
    assert all_df.loc["m_irt", "eligibility_status"] == "technical_standard_irt"
    assert bool(all_df.loc["m_irt", "is_potential_contaminant"])
    # Excluded batch and differential summaries preserve exact roles & pools
    assert (
        all_df.loc["m_excluded_batch", "eligibility_status"] == "excluded_batch_per_author_legend"
    )
    assert all_df.loc["m_diff", "eligibility_status"] == "differential_summary"
    assert all_df.loc["m_diff", "measured_pool"] == "hla_class_i_elution_differential_contrast"


def test_primary_precursor_and_sample_evidence_are_row_order_and_row_group_invariant_1855(
    tmp_path: Path,
) -> None:
    """#1855: identical single primary winner & sample ms_id_evidence across split row groups & reversed order."""
    rows = [
        # Missing row comes FIRST in order A, observed comes SECOND (straddling row-group boundary!)
        _qms_row(
            measurement_id="m_missing_first",
            source_record_id="sr_miss",
            sample_id="s_order",
            peptide="NLVPMVATV",
            peptide_proforma="NLVPMVATV",
            precursor_charge="2",
            quantitative_value=None,
            value_status="missing",
            quant_evidence_type="unobserved",
        ),
        _qms_row(
            measurement_id="m_obs_high",
            source_record_id="sr_high",
            sample_id="s_order",
            peptide="NLVPMVATV",
            peptide_proforma="NLVPMVATV",
            precursor_charge="2",
            quantitative_value=5000.0,
            value_status="observed",
            quant_evidence_type="dia_direct_fragment",
        ),
        _qms_row(
            measurement_id="m_obs_low",
            source_record_id="sr_low",
            sample_id="s_order",
            peptide="NLVPMVATV",
            peptide_proforma="NLVPMVATV",
            precursor_charge="3",
            quantitative_value=1200.0,
            value_status="observed",
            quant_evidence_type="dia_direct_fragment",
        ),
        # Mixed-evidence sample (msms_direct + mbr_transfer) -> sample-level "mixed" regardless of order
        _qms_row(
            measurement_id="m_mix_mbr",
            source_record_id="sr_mix1",
            sample_id="s_mixed",
            peptide="YLQPRTFLL",
            peptide_proforma="YLQPRTFLL",
            is_match_between_runs=True,
            quant_evidence_type="mbr_transfer",
        ),
        _qms_row(
            measurement_id="m_mix_msms",
            source_record_id="sr_mix2",
            sample_id="s_mixed",
            peptide="GILGFVFTL",
            peptide_proforma="GILGFVFTL",
            is_match_between_runs=False,
            quant_evidence_type="msms_direct",
        ),
    ]

    def _run_stream(
        ordered_rows: list[dict[str, object]], rg_size: int, tag: str
    ) -> tuple[pd.DataFrame, dict[str, str]]:
        pq_path = tmp_path / f"qms_{tag}.parquet"
        tbl = pa.Table.from_pandas(pd.DataFrame(ordered_rows), preserve_index=False)
        pq.write_table(tbl, pq_path, row_group_size=rg_size)
        sreg = SampleRegistry()
        mb = MhcCatalogBuilder(catalog=object())
        mb.finalize_table()
        mw = _FactParquetWriter(tmp_path / f"mhc_{tag}.parquet", "mhc_ms_peptides.parquet")
        bw = _FactParquetWriter(tmp_path / f"bulk_{tag}.parquet", "bulk_ms_peptides.parquet")
        try:
            _stream_quantitative_ms(
                qms_path=pq_path,
                mhc_writer=mw,
                bulk_writer=bw,
                samples=sreg,
                mhc_builder=mb,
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
        out_df = pd.read_parquet(tmp_path / f"mhc_{tag}.parquet")
        ev_by_sid_tok = {}
        for skey, sid in sreg._key_to_id.items():
            for tok in ("s_order", "s_mixed", "s_unrep"):
                if f":{tok}:" in skey:
                    ev_by_sid_tok[tok] = str(sreg.row(sid)["ms_id_evidence"])
        return out_df, ev_by_sid_tok

    df_split, ev_split = _run_stream(rows, rg_size=1, tag="split1")
    df_rev, ev_rev = _run_stream(list(reversed(rows)), rg_size=2, tag="rev2")

    # Exactly ONE primary precursor per (sample_id, peptide_proforma) across row groups
    for df in (df_split, df_rev):
        prim = df.loc[df["peptide_proforma"] == "NLVPMVATV"]
        assert int(prim["is_primary_precursor"].sum()) == 1
        winner = prim.loc[prim["is_primary_precursor"], "source_measurement_id"].tolist()
        assert winner == ["m_obs_high"]

    # Sample-level ms_id_evidence is invariant to missing-first vs observed-first row order
    assert ev_split["s_order"] == "dia_direct_fragment"
    assert ev_rev["s_order"] == "dia_direct_fragment"
    assert ev_split["s_mixed"] == "mixed"
    assert ev_rev["s_mixed"] == "mixed"

    # Regression (#1855): detected rows with unreported ('unknown') per-row evidence mixed with
    # missing ('unobserved') rows must NEVER collapse the sample to 'unobserved'.
    assert (
        _aggregate_sample_ms_id_evidence({"unobserved", "unknown"}, has_detected=True) == "unknown"
    )
    assert (
        _aggregate_sample_ms_id_evidence({"unobserved", "unknown"}, has_detected=False)
        == "unobserved"
    )
    assert _aggregate_sample_ms_id_evidence({"unobserved", "msms"}, has_detected=True) == "msms"

    # End-to-end stream check: observed row with unreported evidence + missing row in same sample
    unrep_rows = [
        _qms_row(
            sample_id="s_unrep",
            measurement_id="m_miss",
            peptide="NLVPMVATV",
            value_status="missing",
            quantitative_value=math.nan,
            ms_id_evidence="unobserved",
            quant_evidence_type="",
        ),
        _qms_row(
            sample_id="s_unrep",
            measurement_id="m_det",
            peptide="NLVPMVATV",
            value_status="observed",
            quantitative_value=500.0,
            ms_id_evidence="unreported",
            quant_evidence_type="",
        ),
    ]
    _, ev_unrep = _run_stream(unrep_rows, rg_size=1, tag="unrep")
    assert ev_unrep["s_unrep"] == "unknown"


def test_a375_mmc2_recovers_qvalue_rt_irt_and_true_biological_vs_technical_replicates_1856_1228(
    tmp_path: Path,
) -> None:
    """#1856 & #1228: recover EG.Qvalue (including 0.0), EG.ApexRT, empirical vs predicted iRT & bio/tech stems."""
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Report 1 blanks removed"
    ws.append(
        [
            "E.LFQMethod",
            "R.Condition",
            "R.FileName",
            "R.Replicate",
            "PG.ProteinGroups",
            "PEP.StrippedSequence",
            "EG.IntModifiedPeptide",
            "EG.IsDecoy",
            "EG.Qvalue",
            "EG.ApexRT",
            "EG.iRTEmpirical",
            "EG.iRTPredicted",
            "EG.IsImputed",
            "FG.Charge",
            "FG.Quantity",
        ]
    )
    ws.append(
        [
            "MaxLFQ",
            "WT",
            "15467_1",
            1,
            "GN=ABCB4 Canonical",
            "FSDKELAAY",
            "_FSDKELAAY_",
            False,
            0.0,  # explicit zero must survive as 0.0, never NaN!
            18.42,
            -5.1,
            -5.4,
            False,
            2,
            250.5,
        ]
    )
    ws.append(
        [
            "MaxLFQ",
            "WT",
            "15468_3",
            6,
            "GN=ABHD17B Canonical",
            "LSERADWQY",
            "_LSERADWQY_",
            False,
            0.0042,
            22.15,
            12.3,
            11.9,
            True,
            2,
            44.7,
        ]
    )
    ws_diff = wb.create_sheet("candidates merged ko_wt")
    ws_diff.append(["Run", "Peptide Sequence", "ProteinGroups", "AVG Log2 Ratio", "Qvalue"])
    ws_diff.append([1, "AAADPKVAF", "GN=NUP50 Canonical", 5.24, 0.0022])
    wb_path = tmp_path / "mmc2.xlsx"
    wb.save(wb_path)

    df = parse_a375_2025_erap1_workbook(wb_path)
    prec = df[df["measured_pool"] == "hla_class_i_elution"].reset_index(drop=True)
    diff = df[df["measured_pool"] == "hla_class_i_elution_differential_contrast"].reset_index(
        drop=True
    )

    assert len(prec) == 2
    assert prec.loc[0, "identification_qvalue"] == pytest.approx(0.0)
    assert prec.loc[1, "identification_qvalue"] == pytest.approx(0.0042)
    assert prec.loc[0, "retention_time_min"] == pytest.approx(18.42)
    assert prec.loc[0, "irt"] == pytest.approx(-5.1)
    assert prec.loc[0, "irt_predicted"] == pytest.approx(-5.4)
    assert prec.loc[0, "quant_evidence_type"] == "dia_direct_fragment"
    assert prec.loc[1, "quant_evidence_type"] == "imputed"
    assert bool(prec.loc[1, "is_imputed"]) is True
    # Biological stems (15467 vs 15468) separated from technical injections (_1 vs _3)
    assert prec.loc[0, "biological_replicate"] == "report_1_15467"
    assert prec.loc[0, "technical_replicate"] == "tech_1"
    assert prec.loc[1, "biological_replicate"] == "report_1_15468"
    assert prec.loc[1, "technical_replicate"] == "tech_3"
    # Differential summary sheet is strictly separated as differential_summary
    assert len(diff) == 1
    assert diff.loc[0, "eligibility_status"] == "differential_summary"


def test_pep_and_fixed_cutoffs_are_separated_from_identification_qvalue_1196(
    tmp_path: Path,
) -> None:
    """#1196: MaxQuant PEP lands in identification_pep (not qvalue); fixed cutoffs stay NaN."""
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["Supplementary Data 2: Melanoma HLA-I and HLA-II peptides"])
    ws.append(
        [
            "Sequence",
            "Modifications",
            "Gene Names",
            "Posterior error probability, PEP",
            "Intensity Mel-15_HLA-I (arbitrary units)",
        ]
    )
    ws.append(["SIINFEKL", "Unmodified", "OVA", 0.0031, 22.5])
    bs_path = tmp_path / "ncomms13404-s3.xlsx"
    wb.save(bs_path)
    bs = parse_bassani_sternberg_2016_melanoma_workbook(bs_path)
    assert len(bs) == 1
    assert bs["identification_qvalue"].isna().all()
    assert bs["identification_pep"].iloc[0] == pytest.approx(0.0031)

    meurer_dir = tmp_path / "meurer"
    meurer_dir.mkdir()
    pd.DataFrame(
        [
            {
                "peptide": "AAGIGILTVILGVLL",
                "mhc_class": "II",
                "mhc_restriction": "HLA-DPA1*02:01/HLA-DPB1*10:01",
                "peptide_modifications": "",
                "attributed_sample_label": "DP10_A",
                "native_target_fpr_high": 0.01,
                "n_supporting_psms": 3,
                "source_acquisitions": '["OEI1"]',
                "native_protein_annotations": '[{"ProteinID":1}]',
            }
        ]
    ).to_csv(meurer_dir / "meurer_2021_dp_dm_dp10_a.csv.gz", index=False, compression="gzip")
    meurer = parse_meurer_2021_dp_dm_supplements(meurer_dir)
    assert meurer["identification_qvalue"].isna().all()
    assert meurer["identification_pep"].isna().all()


def test_reconcile_dia_labels_and_721_221_origin_for_1857(tmp_path: Path) -> None:
    """#1857: primary-source DIA/DDA/instrument/search_mode and 721.221 origin overrides."""
    acq = load_ms_acquisition()["pmids"]
    assert acq[40466865]["acquisition_mode"] == "DDA"
    assert acq[40466865]["fragmentation"] == "HCD"
    assert "acquisition_mode" not in acq[28514659]
    assert acq[40498839]["acquisition_mode"] == "DIA"
    assert acq[40498839]["instrument"] == "Orbitrap Eclipse"
    assert acq[40498839]["search_mode"] == "spectral_library"
    assert acq[29493099]["acquisition_mode"] == "DDA"

    # Stale bundle samples.parquet reconciliation for all four #1857 PMIDs
    bundle_pq = tmp_path / "stale_bundle_samples.parquet"
    pd.DataFrame(
        [
            {
                "sample_id": "s_c1r",
                "pmid": 40466865,
                "study_id": "pmid:40466865",
                "cell_line_name": "C1R",
                "source_tissue": "blood",
                "acquisition_mode": "DIA",
                "instrument": "Q Exactive",
                "search_engine": "MaxQuant;Andromeda",
                "search_mode": "database_search",
            },
            {
                "sample_id": "s_721",
                "pmid": 28514659,
                "study_id": "pmid:28514659",
                "cell_line_name": "",
                "source_tissue": "spleen",
                "acquisition_mode": "DIA",
                "instrument": "TripleTOF 5600",
                "search_engine": "",
                "search_mode": "unknown",
            },
            {
                "sample_id": "s_jurkat",
                "pmid": 40498839,
                "study_id": "pmid:40498839",
                "cell_line_name": "Jurkat",
                "source_tissue": "blood",
                "acquisition_mode": "DIA",
                "instrument": "Q Exactive HF",
                "search_engine": "Spectronaut",
                "search_mode": "database_search",
            },
            {
                "sample_id": "s_tcell",
                "pmid": 29493099,
                "study_id": "pmid:29493099",
                "cell_line_name": "",
                "source_tissue": "blood",
                "acquisition_mode": "DIA",
                "instrument": "Orbitrap Fusion Lumos;LTQ Orbitrap Elite",
                "search_engine": "Proteome Discoverer;SEQUEST",
                "search_mode": "database_search",
            },
        ]
    ).to_parquet(bundle_pq, index=False)

    sreg = SampleRegistry()
    mb = MhcCatalogBuilder(catalog=object())
    mb.finalize_table()
    sreg.load_bundle_ms_samples(bundle_pq, mb, {})

    assert sreg.ms_proto_by_sid["s_c1r"]["ms_acquisition_scheme"] == "dda"
    assert sreg.ms_proto_by_sid["s_721"]["ms_acquisition_scheme"] == "unknown"
    assert sreg.ms_proto_by_sid["s_jurkat"]["ms_acquisition_scheme"] == "dia"
    assert sreg.ms_proto_by_sid["s_jurkat"]["ms_search_mode"] == "spectral_library"
    assert sreg.ms_proto_by_sid["s_tcell"]["ms_acquisition_scheme"] == "dda"
    row_721 = sreg.row(sreg._key_to_id["ms:s_721"])
    assert row_721["cell_line_name"] == "721.221"
    assert row_721["source_tissue"] != "spleen"


def test_processing_assays_do_not_propagate_lcms_to_flow_cytometry_or_maldi_1858(
    tmp_path: Path,
) -> None:
    """#1858: non_ms flow cytometry and MALDI endpoints never inherit lc_ms_ms detector."""
    # 1. Upstream processing_assays normalization must not copy study instrument onto non_ms rows
    norm = normalize_processing_assay_table(
        pd.DataFrame(
            [
                {"peptide": "VMAPRTLFL", "quant_value": 2.0, "arm_id": "rma_s_hla_g1m"},
            ]
        ),
        dataset_id="morales_2025_hlag_hcmv",
        processing_pathway="purified_mhc_binding",
        endpoint="mhc_surface_stabilization",
        assay_method="rma_s_surface_stabilization_flow_cytometry",
        quant_unit="ordinal_rating",
        pmid=40347012,
        acquisition_mode="non_ms",
        mhc_class="non-classical",
    )
    assert norm["instrument"].iloc[0] == ""
    assert norm["search_engine"].iloc[0] == ""

    # 2. Release collation handles both fresh AND legacy rows with leftover study instrument
    pa_pq = tmp_path / "processing_assays.parquet"
    pd.DataFrame(
        [
            {
                "assay_record_id": "pa:1",
                "dataset_id": "morales_2025_hlag_hcmv",
                "pmid": 40347012,
                "study_label": "Morales 2025",
                "processing_pathway": "purified_mhc_binding",
                "active_machinery": "",
                "absent_machinery": "",
                "mhc_construct": "native_endogenous",
                "extraction_method": "whole_cell_surface",
                "organism_name": "Homo sapiens",
                "source_organism": "Human cytomegalovirus",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "RMA-S",
                "source_tissue": "",
                "mhc_class": "non-classical",
                "mhc_allele_set": "HLA-G*01:01",
                "contrast_group_id": "",
                "arm_id": "rma_s_hla_g1m_stabilization",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "peptide": "VMAPRTLFL",
                "peptide_modifications": "",
                "precursor_peptide": "",
                "substrate_uniprot": "",
                "cleavage_site": pd.NA,
                "endpoint": "mhc_surface_stabilization",
                "assay_method": "rma_s_surface_stabilization_flow_cytometry",
                "quant_value": 2.0,
                "qualifier": "=",
                "quant_unit": "ordinal_rating",
                "value_status": "observed",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "lod_basis": "not_applicable",
                "log2_fc_vs_control": math.nan,
                "adj_pvalue": math.nan,
                # Deliberately include legacy leaked study instrument to test collate guard!
                "instrument": "Orbitrap Eclipse",
                "acquisition_mode": "non_ms",
                "prep_protocol": "unknown",
                "search_engine": "MaxQuant",
                "ms_id_evidence": "unreported",
                "temperature_c": math.nan,
                "ph": math.nan,
                "incubation_time_min": math.nan,
                "peptide_covalently_tethered": False,
                "effector_receptor_family": "",
            },
            {
                "assay_record_id": "pa:2",
                "dataset_id": "hartman_2010_cell_free_class2",
                "pmid": 21037588,
                "study_label": "Hartman 2010",
                "processing_pathway": "cell_free_reconstituted_class2",
                "active_machinery": "CTSB;CTSH;CTSS;HLA-DM",
                "absent_machinery": "",
                "mhc_construct": "soluble_recombinant_mhc",
                "extraction_method": "cell_free_capture",
                "organism_name": "Homo sapiens",
                "source_organism": "Influenza A virus",
                "mhc_species": "Homo sapiens",
                "cell_line_name": "",
                "source_tissue": "",
                "mhc_class": "II",
                "mhc_allele_set": "HLA-DRA*01:01/HLA-DRB1*01:01",
                "contrast_group_id": "",
                "arm_id": "hartman2010_rha1",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "peptide": "PKYVKQNTLKLAT",
                "peptide_modifications": "",
                "precursor_peptide": "",
                "substrate_uniprot": "",
                "cleavage_site": pd.NA,
                "endpoint": "class2_cell_free_detection",
                "assay_method": "cell_free_cathepsin_b_h_s_rec_hla_dr1_dm_maldi",
                "quant_value": 1.0,
                "qualifier": "=",
                "quant_unit": "binary_detection",
                "value_status": "observed",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "lod_basis": "not_applicable",
                "log2_fc_vs_control": math.nan,
                "adj_pvalue": math.nan,
                "instrument": "MALDI-TOF/TOF",
                "acquisition_mode": "DDA",
                "prep_protocol": "acid_elution_ip",
                "search_engine": "",
                "ms_id_evidence": "unreported",
                "temperature_c": math.nan,
                "ph": math.nan,
                "incubation_time_min": math.nan,
                "peptide_covalently_tethered": False,
                "effector_receptor_family": "",
            },
        ]
    ).to_parquet(pa_pq, index=False)

    sreg = SampleRegistry()
    mb = MhcCatalogBuilder(catalog=object())
    mb.finalize_table()
    pw_pmhc = _FactParquetWriter(tmp_path / "pmhc.parquet", "pmhc_assays.parquet")
    pw_bulk = _FactParquetWriter(tmp_path / "bulk.parquet", "bulk_ms_peptides.parquet")
    pw_proc = _FactParquetWriter(tmp_path / "proc.parquet", "processing_assays.parquet")
    pw_rec = _FactParquetWriter(tmp_path / "rec.parquet", "receptor_assays.parquet")
    try:
        _stream_processing_assays(
            pa_path=pa_pq,
            pmhc_writer=pw_pmhc,
            bulk_ms_writer=pw_bulk,
            proc_writer=pw_proc,
            receptor_writer=pw_rec,
            samples=sreg,
            mhc_builder=mb,
            pmid_to_year={},
            overlap_index=_TrainingSetOverlapIndex(None, registry={}),
            obs_counter=itertools.count(1),
            peptides_by_species=defaultdict(set),
            ptm_cache={},
            contrast_records=[],
            substrate_sha_to_pid={},
        )
    finally:
        pw_pmhc.close()
        pw_bulk.close()
        pw_proc.close()
        pw_rec.close()

    samples_df = sreg.finalize_table().to_pandas()
    by_ds = {str(r["dataset_id"]): r for _, r in samples_df.iterrows()}
    # Flow cytometry arm is NOT lc_ms_ms and has empty ms_* fields
    assert by_ds["morales_2025_hlag_hcmv"]["assay_detector"] == "flow_cytometry"
    assert by_ds["morales_2025_hlag_hcmv"]["ms_analyzer_family"] == ""
    assert by_ds["morales_2025_hlag_hcmv"]["ms_acquisition_scheme"] == ""
    # MALDI-TOF/TOF arm is maldi_ms, NOT lc_ms_ms
    assert by_ds["hartman_2010_cell_free_class2"]["assay_detector"] == "maldi_ms"


def test_stream_processing_assays_aggregates_ms_id_evidence_across_rows_1855(
    tmp_path: Path,
) -> None:
    """Missing row 0 in a synthetic-MS processing_assays sample must not freeze ms_id_evidence='unobserved'."""
    pa_pq = tmp_path / "pa_synth.parquet"
    pd.DataFrame(
        [
            {
                "assay_record_id": "pa:miss",
                "dataset_id": "proteometools_ms1",
                "pmid": 28238923,
                "study_label": "Zolg 2017",
                "processing_pathway": "synthetic_ms_library",
                "active_machinery": "",
                "absent_machinery": "",
                "mhc_construct": "",
                "extraction_method": "",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "",
                "cell_line_name": "",
                "source_tissue": "",
                "mhc_class": "",
                "mhc_allele_set": "",
                "contrast_group_id": "",
                "arm_id": "pool_1",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "peptide": "SIINFEKL",
                "peptide_modifications": "",
                "precursor_peptide": "",
                "substrate_uniprot": "",
                "cleavage_site": pd.NA,
                "endpoint": "synthetic_ms1_response",
                "assay_method": "lc_ms_ms",
                "quant_value": math.nan,
                "qualifier": "=",
                "quant_unit": "intensity",
                "value_status": "missing",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "lod_basis": "not_applicable",
                "log2_fc_vs_control": math.nan,
                "adj_pvalue": math.nan,
                "instrument": "Orbitrap Fusion Lumos",
                "acquisition_mode": "DDA",
                "prep_protocol": "synthetic_library",
                "search_engine": "MaxQuant",
                "ms_id_evidence": "unreported",
                "temperature_c": math.nan,
                "ph": math.nan,
                "incubation_time_min": math.nan,
                "peptide_covalently_tethered": False,
                "effector_receptor_family": "",
            },
            {
                "assay_record_id": "pa:obs",
                "dataset_id": "proteometools_ms1",
                "pmid": 28238923,
                "study_label": "Zolg 2017",
                "processing_pathway": "synthetic_ms_library",
                "active_machinery": "",
                "absent_machinery": "",
                "mhc_construct": "",
                "extraction_method": "",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "mhc_species": "",
                "cell_line_name": "",
                "source_tissue": "",
                "mhc_class": "",
                "mhc_allele_set": "",
                "contrast_group_id": "",
                "arm_id": "pool_1",
                "control_arm_id": "",
                "perturbation_target": "",
                "perturbation_mode": "none",
                "peptide": "GILGFVFTL",
                "peptide_modifications": "",
                "precursor_peptide": "",
                "substrate_uniprot": "",
                "cleavage_site": pd.NA,
                "endpoint": "synthetic_ms1_response",
                "assay_method": "lc_ms_ms",
                "quant_value": 12345.0,
                "qualifier": "=",
                "quant_unit": "intensity",
                "value_status": "observed",
                "lod_value": math.nan,
                "lloq_value": math.nan,
                "lod_basis": "not_applicable",
                "log2_fc_vs_control": math.nan,
                "adj_pvalue": math.nan,
                "instrument": "Orbitrap Fusion Lumos",
                "acquisition_mode": "DDA",
                "prep_protocol": "synthetic_library",
                "search_engine": "MaxQuant",
                "ms_id_evidence": "msms",
                "temperature_c": math.nan,
                "ph": math.nan,
                "incubation_time_min": math.nan,
                "peptide_covalently_tethered": False,
                "effector_receptor_family": "",
            },
        ]
    ).to_parquet(pa_pq, index=False)

    sreg = SampleRegistry()
    mb = MhcCatalogBuilder(catalog=object())
    mb.finalize_table()
    pw_pmhc = _FactParquetWriter(tmp_path / "pmhc.parquet", "pmhc_assays.parquet")
    pw_bulk = _FactParquetWriter(tmp_path / "bulk.parquet", "bulk_ms_peptides.parquet")
    pw_proc = _FactParquetWriter(tmp_path / "proc.parquet", "processing_assays.parquet")
    pw_rec = _FactParquetWriter(tmp_path / "rec.parquet", "receptor_assays.parquet")
    try:
        _stream_processing_assays(
            pa_path=pa_pq,
            pmhc_writer=pw_pmhc,
            bulk_ms_writer=pw_bulk,
            proc_writer=pw_proc,
            receptor_writer=pw_rec,
            samples=sreg,
            mhc_builder=mb,
            pmid_to_year={},
            overlap_index=_TrainingSetOverlapIndex(None, registry={}),
            obs_counter=itertools.count(1),
            peptides_by_species=defaultdict(set),
            ptm_cache={},
            contrast_records=[],
            substrate_sha_to_pid={},
        )
    finally:
        pw_pmhc.close()
        pw_bulk.close()
        pw_proc.close()
        pw_rec.close()

    samples_df = sreg.finalize_table().to_pandas()
    assert len(samples_df) == 1
    assert samples_df.iloc[0]["ms_id_evidence"] == "msms_direct"
    bulk_df = pd.read_parquet(tmp_path / "bulk.parquet")
    by_pep = {str(r["peptide"]): r for _, r in bulk_df.iterrows()}
    assert bool(by_pep["SIINFEKL"]["detected"]) is False
    assert by_pep["SIINFEKL"]["ms_id_evidence"] == "unobserved"
    assert bool(by_pep["GILGFVFTL"]["detected"]) is True
    assert by_pep["GILGFVFTL"]["ms_id_evidence"] == "msms_direct"
