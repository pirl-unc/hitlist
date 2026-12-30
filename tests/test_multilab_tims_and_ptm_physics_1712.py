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

"""Regression tests for #1712: multi-lab TIMS IM datasets and standardized PTM MS physics."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hitlist.parquet_io import atomic_write_parquet
from hitlist.quantitative_ms import (
    CANONICAL_PTM_VALUES,
    QUANTITATIVE_MS_COLUMNS,
    SCHEMA_VERSION,
    ingest_quantitative_ms_dataset,
    load_quantitative_ms,
    load_quantitative_ms_registry,
    parse_canonical_ptms,
    parse_hofer_2023_tofims_pasef,
    parse_phulphagar_2023_timstof_pasef,
    parse_wahle_2023_imbas_diapasef,
    summarize_quantitative_ms_runs,
    write_quantitative_ms_parquet,
)
from hitlist.schema_conventions import load_parquet_schema_dictionary
from hitlist.training_corpus import _harmonize_quantitative_ms_frame

# ---------------------------------------------------------------------------
# 1. Standardized multi-engine PTM parsing & schema contracts (#1712)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "peptide,raw_mod,exp_ptm,exp_proforma,exp_has",
    [
        # Unmodified peptide vs protein-group empty peptide
        ("GILGFVFTL", "", "", "GILGFVFTL", False),
        ("GILGFVFTL", "Unmodified", "", "GILGFVFTL", False),
        ("", "", "", "", None),
        # FragPipe Assigned Modifications
        (
            "DAHKSEVAMRFK",
            "9M(15.9949), N-term(42.0106)",
            "met_ox;nterm_acetylation",
            "[Acetyl]-DAHKSEVAM[Oxidation]RFK",
            True,
        ),
        ("AALCLRLY", "4C(119.0041)", "cys_cysteinylation", "AALC[Cysteinyl]LRLY", True),
        ("QAAPEEASF", "1Q(-17.0265)", "pyro_glu", "Q[Gln->pyro-Glu]AAPEEASF", True),
        ("RVSPTGVKL", "3S(79.9663)", "phospho_sty", "RVS[Phospho]PTGVKL", True),
        # DIA-NN UniMod and named inline modifications
        ("AFMKGVFTF", "AFM(Oxidation)KGVFTF", "met_ox", "AFM[Oxidation]KGVFTF", True),
        ("AAAGPSCAL", "AAAGPSC(Cysteinyl)AL", "cys_cysteinylation", "AAAGPSC[Cysteinyl]AL", True),
        ("AHVDDMPNAL", "AHVDDM(UniMod:35)PNAL", "met_ox", "AHVDDM[Oxidation]PNAL", True),
        ("AAAAAAAAA", "(UniMod:1)AAAAAAAAA", "nterm_acetylation", "[Acetyl]-AAAAAAAAA", True),
        # Spectrum Mill modifications + case-sensitive sequence + fixed Cys + N-term Acetyl
        (
            "AAAAAAAAAAAM",
            "m:Oxidized methionine | AAAAAAAAAAAm",
            "met_ox",
            "AAAAAAAAAAAM[Oxidation]",
            True,
        ),
        (
            "AALCLLRLY",
            "c:Cysteinylation | AALcLLRLY",
            "cys_cysteinylation",
            "AALC[Cysteinyl]LLRLY",
            True,
        ),
        (
            "AACPDPSLSVW",
            "C:Carbamidomethylation,",
            "cys_carbamidomethyl",
            "AAC[Carbamidomethyl]PDPSLSVW",
            True,
        ),
        (
            "HQHSILACKI",
            "c:Carbamidomethylation | HQHSILAcKI",
            "cys_carbamidomethyl",
            "HQHSILAC[Carbamidomethyl]KI",
            True,
        ),
        (
            "QAAPEEASFP",
            "q:Pyroglutamic acid | qAAPEEASFP",
            "pyro_glu",
            "Q[Gln->pyro-Glu]AAPEEASFP",
            True,
        ),
        (
            "AASGDGNILAL",
            "n:Deamidated NG | AASGDGnILAL",
            "deamidation_nq",
            "AASGDGN[Deamidated]ILAL",
            True,
        ),
        (
            "AAAGVVSGC",
            "C:Carbamidomethylation,; Acetylation (N-term)",
            "cys_carbamidomethyl;nterm_acetylation",
            "[Acetyl]-AAAGVVSGC[Carbamidomethyl]",
            True,
        ),
        # PEAKS summary + site-localized mass shift vs unlocalized summary
        (
            "AAMLDTVVFK",
            "Oxidation (M) | AAM(+15.99)LDTVVFK",
            "met_ox",
            "AAM[Oxidation]LDTVVFK",
            True,
        ),
        ("AAMLDTVVFK", "Oxidation (M)", "met_ox", "[Oxidation]?AAMLDTVVFK", True),
        ("AAMLDTVVFK", "Oxidation(M): AAM*LDTVVFK", "met_ox", "AAM[Oxidation]LDTVVFK", True),
        # MaxQuant @pos and residue-number syntax
        (
            "MALSTYYAL",
            "Acetyl@0;Oxidation@1",
            "met_ox;nterm_acetylation",
            "[Acetyl]-M[Oxidation]ALSTYYAL",
            True,
        ),
        ("ALSTYYALM", "M9(Oxidation)", "met_ox", "ALSTYYALM[Oxidation]", True),
        # Proteome Discoverer multi-site bracket TMT
        (
            "KLAEIAKVK",
            "2xTMT6plex [K1; K9]; 1xTMT6plex [N-Term]",
            "tmt_label",
            "[TMT6plex]-K[TMT6plex]LAEIAKVK[TMT6plex]",
            True,
        ),
        # Stopfer bracketed phosphopeptide & SureQuant heavy-isotope standards
        ("RVASPTSGVK", "RVA[S]PTSGVK", "phospho_sty", "RVAS[Phospho]PTSGVK", True),
        (
            "HVDSTLLQV",
            "HVDSTLL[+7]QV[+6]",
            "silac_heavy",
            "HVDSTLL[Label:Heavy]QV[Label:Heavy]",
            True,
        ),
        # PEAKS flanked modified sequence
        (
            "LKQVHPDTGISSK",
            "V.LKQ(+.98)VHPDTGISSK.A",
            "deamidation_nq",
            "LKQ[Deamidated]VHPDTGISSK",
            True,
        ),
        # Legacy Hitlist 1-based site tokens -> normalized into canonical ProForma 2.0
        (
            "MALSTYYAL",
            "Nterm:acetyl;M1:oxidation_m",
            "met_ox;nterm_acetylation",
            "[Acetyl]-M[Oxidation]ALSTYYAL",
            True,
        ),
        ("ASDFGHJKL", "S2:phospho_sty", "phospho_sty", "AS[Phospho]DFGHJKL", True),
    ],
)
def test_1712_parse_canonical_ptms_across_engines(
    peptide: str,
    raw_mod: str,
    exp_ptm: str,
    exp_proforma: str,
    exp_has: bool | None,
):
    ptm, proforma, has_ptm = parse_canonical_ptms(peptide, raw_mod)
    assert ptm == exp_ptm
    assert proforma == exp_proforma
    assert has_ptm is exp_has
    if ptm:
        assert set(ptm.split(";")) <= CANONICAL_PTM_VALUES
        # Canonical ProForma 2.0 output must be strictly idempotent under re-parsing
        rt_ptm, rt_proforma, rt_has = parse_canonical_ptms(peptide, proforma)
        assert rt_ptm == ptm
        assert rt_proforma == proforma
        assert rt_has is True
    # Guard against naive substring bugs (Carbamidomethyl != methylation; SILAC != peptide letters)
    if "carbamidomethyl" in raw_mod.lower():
        assert "methylation" not in ptm.split(";")
    if "hqhsilacki" in raw_mod.lower():
        assert "silac_heavy" not in ptm.split(";")


def test_1712_schema_v7_dictionary_and_backward_compat_harmonization(tmp_path: Path):
    assert SCHEMA_VERSION == 7
    assert {"peptide_modifications", "peptide_proforma", "has_ptm"} <= set(QUANTITATIVE_MS_COLUMNS)
    assert "peptide_modification_sites" not in QUANTITATIVE_MS_COLUMNS

    dictionary = load_parquet_schema_dictionary()
    fields = dictionary["fields"]
    assert fields["peptide_modifications"]["arrow_type"] == "string"
    assert fields["peptide_proforma"]["arrow_type"] == "string"
    assert fields["has_ptm"]["arrow_type"] == "bool"
    assert fields["has_ptm"]["nullable"] is True

    # Simulate a pre-v6 Parquet file lacking the 3 standardized PTM columns
    pre_v6 = pd.DataFrame(
        [
            {
                "measurement_id": "m1",
                "dataset_id": "gomez_zepeda_2024_pasef",
                "pmid": 38480730,
                "study_label": "Gomez",
                "sample_id": "s1",
                "condition_id": "c1",
                "arm_id": "c1",
                "measured_pool": "hla_class_i_elution",
                "peptide": "AFMKGVFTF",
                "peptide_modifications_raw": "Oxidation (M) | AFM(+15.99)KGVFTF",
                "quantity_kind": "area",
                "quantitative_value": 1000.0,
                "quantitative_raw": "1000",
                "value_status": "observed",
                "measurement_unit": "peak_area",
                "quantity_scale": "raw",
            },
            {
                "measurement_id": "m2",
                "dataset_id": "gomez_zepeda_2024_pasef",
                "pmid": 38480730,
                "study_label": "Gomez",
                "sample_id": "s1",
                "condition_id": "c1",
                "arm_id": "c1",
                "measured_pool": "matched_bulk_proteomics",
                "peptide": "",
                "peptide_modifications_raw": "",
                "quantity_kind": "intensity",
                "quantitative_value": 5000.0,
                "quantitative_raw": "5000",
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
            },
        ]
    )
    pq_path = tmp_path / "pre_v6.parquet"
    atomic_write_parquet(pre_v6, pq_path)

    loaded = load_quantitative_ms(pq_path, verify_sha256=False)
    assert loaded.loc[0, "peptide_modifications"] == "met_ox"
    assert loaded.loc[0, "peptide_proforma"] == "AFM[Oxidation]KGVFTF"
    assert bool(loaded.loc[0, "has_ptm"]) is True
    assert loaded.loc[1, "peptide_proforma"] == ""
    assert pd.isna(loaded.loc[1, "has_ptm"])

    harm = _harmonize_quantitative_ms_frame(pre_v6)
    assert harm.loc[0, "peptide_modifications"] == "met_ox"
    assert harm.loc[0, "peptide_proforma"] == "AFM[Oxidation]KGVFTF"
    assert bool(harm.loc[0, "has_ptm"]) is True
    assert pd.isna(harm.loc[1, "has_ptm"])

    # Legacy v6 Parquet carrying only peptide_modification_sites migrates cleanly to ProForma 2.0
    v6_legacy = pre_v6.copy()
    v6_legacy["peptide_modifications_raw"] = ["", ""]
    v6_legacy["peptide_modification_sites"] = ["Nterm:acetyl;M3:oxidation_m", ""]
    v6_pq = tmp_path / "v6_legacy.parquet"
    atomic_write_parquet(v6_legacy, v6_pq)
    migrated = load_quantitative_ms(v6_pq, verify_sha256=False)
    assert "peptide_modification_sites" not in migrated.columns
    assert migrated.loc[0, "peptide_proforma"] == "[Acetyl]-AFM[Oxidation]KGVFTF"
    assert migrated.loc[0, "peptide_modifications"] == "met_ox;nterm_acetylation"

    # Arrow schema check on written Parquet
    out_pq = tmp_path / "harm.parquet"
    atomic_write_parquet(harm, out_pq)
    schema = pq.read_schema(out_pq)
    assert schema.field("has_ptm").type == pa.bool_()


# ---------------------------------------------------------------------------
# 2. Multi-lab TIMS dataset parsers & registry contracts (#1712)
# ---------------------------------------------------------------------------


def test_1712_multilab_tims_registry_contract():
    reg = load_quantitative_ms_registry()
    expected = {
        "gomez_zepeda_2024_pasef": ("timsTOF Pro 2", 38480730),
        "wahle_2023_imbas_diapasef": ("timsTOF Ultra", 38043703),
        "phulphagar_2023_timstof_pasef": ("timsTOF SCP", 37142057),
        "hofer_2023_tofims_pasef": ("timsTOF Pro", 37978195),
    }
    instruments: set[str] = set()
    for ds_id, (inst, pmid) in expected.items():
        entry = reg[ds_id]
        assert entry["ingestion_status"] == "ingestible"
        assert int(entry["pmid"]) == pmid
        assert entry["instrument"] == inst
        assert entry["license_status"] == "cc_by_4_0"
        assert entry["source_assets"], f"{ds_id} missing pinned source_assets"
        for asset in entry["source_assets"]:
            assert len(str(asset["sha256"])) == 64
            assert int(asset["size_bytes"]) > 0
        instruments.add(inst)
    # Four independent labs spanning all four Bruker TIMS instrument generations
    assert len(instruments) == 4


def test_1712_wahle_2023_parser_dda_dia_dedup_and_donor_hla(tmp_path: Path):
    # Create synthetic Results_Figure3_frac.zip, Results_Figure3and4.zip, Results_Figure5.zip, Results_Figure1_2.zip
    dia_header = "Run\tStripped.Sequence\tModified.Sequence\tPrecursor.Charge\tRT\tIM\tQ.Value\tPrecursor.Quantity\tProtein.Ids\tGenes\n"
    dda_header = "Peptide\tCharge\tRetention\tIon Mobility\tIntensity\tAssigned Modifications\tPeptideProphet Probability\tProtein ID\tGene\n"

    with zipfile.ZipFile(tmp_path / "Results_Figure3_frac.zip", "w") as zf:
        zf.writestr(
            "zip/10_opt/report.tsv",
            dia_header
            + "RUN_D7_FRAC1\tAFMKGVFTF\tAFM(Oxidation)KGVFTF\t2\t18.50\t0.912\t0.002\t4200.5\tP01234\tGENE1\n"
            + "RUN_D7_FRAC1\tBADQVALUE\tBADQVALUE\t2\t19.00\t0.900\t0.050\t100.0\tP01234\tGENE1\n",
        )

    with zipfile.ZipFile(tmp_path / "Results_Figure3and4.zip", "w") as zf:
        zf.writestr(
            "Results_Figure3and4/dia/4optimized/report.tsv",
            dia_header
            + "RUN_D2_OPT1\tAAAGPSCAL\tAAAGPSC(Cysteinyl)AL\t2\t14.20\t0.885\t0.001\t3100.0\tP05678\tGENE2\n",
        )
        zf.writestr(
            "Results_Figure3and4/dia/9optimized/cov/report.tsv",
            dia_header
            + "RUN_D4_COV1\tGILGFVFTL\tGILGFVFTL\t2\t22.10\t0.945\t0.0005\t9900.0\tP09999\tGENE3\n",
        )
        zf.writestr(
            "Results_Figure3and4/dda/p8/RUN_D8_DDA1/psm.tsv",
            dda_header
            + "DAHKSEVAMRFK\t3\t600.0\t0.820\t5000.0\t9M(15.9949)\t0.998\tP02768\tALB\n"
            + "DAHKSEVAMRFK\t3\t612.0\t0.824\t8000.0\t9M(15.9949)\t0.999\tP02768\tALB\n",
        )

    with zipfile.ZipFile(tmp_path / "Results_Figure5.zip", "w") as zf:
        # Duplicate of RUN_D2_OPT1 (must be skipped!)
        zf.writestr(
            "Results_Figure5/4optimized/report.tsv",
            dia_header
            + "RUN_D2_OPT1\tAAAGPSCAL\tAAAGPSC(Cysteinyl)AL\t2\t14.20\t0.885\t0.001\t3100.0\tP05678\tGENE2\n",
        )
        # Aggregate report (must be skipped!)
        zf.writestr(
            "Results_Figure5/all/report.tsv",
            dia_header
            + "RUN_ALL_DUP\tSKIPPEDSEQ\tSKIPPEDSEQ\t2\t15.00\t0.900\t0.001\t1000.0\tP00001\tG0\n",
        )
        # Genuine new Donor 6 run (folder "3" -> Table S1 Donor 6!)
        zf.writestr(
            "Results_Figure5/3/report.tsv",
            dia_header
            + "RUN_D6_NEW\tNLVPMVATV\tNLVPM(UniMod:35)VATV\t2\t24.00\t0.955\t0.003\t6200.0\tP11111\tGENE6\n",
        )

    with zipfile.ZipFile(tmp_path / "Results_Figure1_2.zip", "w") as zf:
        zf.writestr(
            "zip/10ug/50ul/RUN_D1_OPT/psm.tsv",
            dda_header
            + "AALCLRLY\t1\t900.0\t1.310\t2500.0\t4C(119.0041), N-term(42.0106)\t0.995\tP22222\tGENE1\n",
        )

    df = parse_wahle_2023_imbas_diapasef(tmp_path)
    # 4 DIA rows (Q<=0.01, zero dups, aggregate skipped) + 2 DDA precursor rows = 6
    assert len(df) == 6
    assert set(df["acquisition_mode"].unique()) == {"DIA-PASEF", "DDA-PASEF"}
    assert set(df["mhc_class"].unique()) == {"I"}
    assert set(df["ion_mobility_mode"].unique()) == {"TIMS"}

    # Verify DDA seconds -> minutes conversion (600s & 612s -> median 10.1 min; 900s -> 15.0 min)
    dda_d8 = df[df["run_id"] == "RUN_D8_DDA1"].iloc[0]
    assert dda_d8["retention_time_min"] == pytest.approx(10.1)
    assert dda_d8["ion_mobility_inv_k0"] == pytest.approx(0.822)
    assert dda_d8["quantitative_value"] == pytest.approx(8000.0)
    assert int(dda_d8["n_supporting_psms"]) == 2
    assert dda_d8["peptide_modifications"] == "met_ox"
    assert dda_d8["peptide_proforma"] == "DAHKSEVAM[Oxidation]RFK"
    assert "HLA-B*57:01" in dda_d8["mhc_allele_set"]  # Table S1 Donor 8

    # Verify folder->Table S1 HLA donor mapping: 10_opt->Donor 7, 3->Donor 6, 9optimized/cov->Donor 4
    d7 = df[df["run_id"] == "RUN_D7_FRAC1"].iloc[0]
    assert "HLA-B*07:43" in d7["mhc_allele_set"]
    assert d7["peptide_proforma"] == "AFM[Oxidation]KGVFTF"
    d6 = df[df["run_id"] == "RUN_D6_NEW"].iloc[0]
    assert "HLA-A*25:01" in d6["mhc_allele_set"]
    assert d6["peptide_proforma"] == "NLVPM[Oxidation]VATV"
    d4 = df[df["run_id"] == "RUN_D4_COV1"].iloc[0]
    assert "HLA-B*35:03" in d4["mhc_allele_set"]
    assert d4["condition_id"] == "wahle_2023_donor4_timeline_cov"
    d1 = df[df["run_id"] == "RUN_D1_OPT"].iloc[0]
    assert "HLA-A*26:01" in d1["mhc_allele_set"]
    assert d1["retention_time_min"] == pytest.approx(15.0)
    assert d1["peptide_modifications"] == "cys_cysteinylation;nterm_acetylation"


def test_1712_phulphagar_2023_parser_filters_and_precursor_im(tmp_path: Path):
    hdr = (
        "filename;parent_charge;numPSMsObserved;score;deltaForwardReverseScore;"
        "percent_scored_peak_intensity;backbone_cleavage_score;totalIntensity;"
        "nterm;sequence;modifications;retentionTimeMin;IonMobility_1_over_K0;"
        "species;accession_number;geneSymbol\n"
    )
    # Table_S3 (A-375 HLA-I): test charge separation (+1 vs +2 kept distinct!),
    # decoy/dfr<=0 filter, STRSG Protein-G filter, BCS<5 filter, nuORF score<7 filter
    (tmp_path / "Table_S3_peptideExport.CS.1.ssv").write_text(
        hdr
        + "RUN_A375_1.100.10.1;1;2;12.0;5.5;85.0;7;5400.0;Hydrogen;AAAAAAAAAm;m:Oxidized methionine;46.8;1.352;Human;P1;G1\n"
        + "RUN_A375_1.101.11.2;2;3;14.0;6.2;90.0;8;9100.0;Hydrogen;AAAAAAAAAm;m:Oxidized methionine;46.9;0.845;Human;P1;G1\n"
        + "RUN_A375_1.102.12.2;2;1;9.0;-1.2;80.0;7;2000.0;Hydrogen;DECOYSEQQ;;40.0;0.900;Human;P2;G2\n"
        + "RUN_A375_1.103.13.2;2;1;11.0;4.0;80.0;7;2000.0;Hydrogen;AATAEKVFK;;35.0;0.880;STRSG;P19909;SPG\n"
        + "RUN_A375_1.104.14.2;2;1;10.0;3.0;80.0;4;2000.0;Hydrogen;LOWBCSSEQ;;36.0;0.890;Human;P3;G3\n"
        + "RUN_A375_1.105.15.2;2;1;6.0;2.0;80.0;6;2000.0;Hydrogen;NUORFFAIL;;37.0;0.910;nuORFdb_human;N1;NU1\n"
        + "RUN_A375_1.106.16.2;2;1;9.5;4.0;70.0;6;3500.0;Hydrogen;AALcLLRLY;c:Cysteinylation;50.1;0.930;nuORFdb_human;N2;NU2\n",
        encoding="utf-8",
    )
    # Table_S6 (A-375 HLA-II): test length>=12, BCS>=7, N-term Acetyl + fixed Carbamidomethylation
    (tmp_path / "Table_S6_peptideExport.CS.1.ssv").write_text(
        hdr
        + "RUN_C2_1.200.20.3;3;4;16.5;9.1;88.0;11;12400.0;Acetyl;AAAGVVSGKIIYEQEC;C:Carbamidomethylation,;67.6;1.142;Human;P4;G4\n"
        + "RUN_C2_1.201.21.2;2;1;10.0;4.0;80.0;6;3000.0;Hydrogen;TOOFEWBCSPEPTIDE;;60.0;1.050;Human;P5;G5\n",
        encoding="utf-8",
    )
    # Table_S10 (CPTAC melanoma HLA-I): test donor ID extraction
    (tmp_path / "Table_S10_peptideExport.CS.1.ssv").write_text(
        hdr
        + "E_C3L-02656_CPTAC_CM_HLAI_Slot2.300.30.2;2;2;11.2;5.0;82.0;7;4400.0;Hydrogen;qADLINELY;q:Pyroglutamic acid;24.8;0.915;Human;P6;G6\n",
        encoding="utf-8",
    )

    df = parse_phulphagar_2023_timstof_pasef(tmp_path)
    # 3 valid S3 rows (+1, +2, passing nuORF) + 1 valid S6 row + 1 valid S10 row = 5
    assert len(df) == 5
    assert set(df["instrument"].unique()) == {"timsTOF SCP"}
    assert set(df["measured_pool"].unique()) == {"hla_class_i_elution", "hla_class_ii_elution"}

    # Confirm +1 and +2 of AAAAAAAAAm stayed separate with distinct 1/K0!
    s3_m = df[df["peptide"] == "AAAAAAAAAM"].sort_values("precursor_charge")
    assert len(s3_m) == 2
    assert list(s3_m["precursor_charge"]) == ["1", "2"]
    assert s3_m.iloc[0]["ion_mobility_inv_k0"] == pytest.approx(1.352)
    assert s3_m.iloc[1]["ion_mobility_inv_k0"] == pytest.approx(0.845)
    assert "HLA-B*44:03" in s3_m.iloc[0]["mhc_allele_set"]
    assert s3_m.iloc[0]["peptide_proforma"] == "AAAAAAAAAM[Oxidation]"

    # Confirm HLA-II N-term Acetyl + fixed Cys Carbamidomethylation & verified DRB1 partial_subset (#1848)
    s6_row = df[df["measured_pool"] == "hla_class_ii_elution"].iloc[0]
    assert s6_row["mhc_allele_set"] == "HLA-DRB1*04:05;HLA-DRB1*07:01"
    assert s6_row["prep_protocol"] == "sequential_ip"
    assert s6_row["peptide_modifications"] == "cys_carbamidomethyl;nterm_acetylation"
    assert s6_row["peptide_proforma"] == "[Acetyl]-AAAGVVSGKIIYEQEC[Carbamidomethyl]"

    # Confirm CPTAC melanoma donor condition extraction & pyro-Glu
    s10_row = df[df["source_file"] == "Table_S10_peptideExport.CS.1.ssv"].iloc[0]
    assert s10_row["condition_id"] == "phulphagar_2023_c3l-02656_hla1"
    assert s10_row["prep_protocol"] == "low_input_micro_ip"
    assert s10_row["peptide_proforma"] == "Q[Gln->pyro-Glu]ADLINELY"


def test_1712_hofer_2023_parser_charge_im_orbitrap_exclusion(tmp_path: Path):
    hdr = (
        "Peptide,-10lgP,Mass,Length,ppm,m/z,RT,1/k0 Range,"
        "Area Sample 1,Area Sample 2,Area Sample 3,Fraction,Precursor Id,Source File,"
        "#Feature,#Feature Sample 1,#Feature Sample 2,#Feature Sample 3,Accession,PTM,AScore,Found By\n"
    )
    # Valid timsTOF Pro HLA-I CSV (Fraction=3 -> Area Sample 3 = 904.44, z=2 from Mass/mz)
    (tmp_path / "210827_NHG_benign_UDN14_PBMC_W6-32_20_3RepsCoProcessed_peptide.csv").write_text(
        hdr
        + "DTDHYFLRY,46.60,1228.5513,9,1.5,615.2838,21.08,0.9047-0.9188,1007.4,1016.4,904.44,3,5913,run_rep3.d,3,1,1,1,Q969N2|PIGT_HUMAN,,,PEAKS DB\n"
        + "M(+15.99)NSFVNDIF,42.10,1115.4958,9,0.2,1116.5031,34.50,1.3100-1.3300,0.0,550.0,0.0,2,6011,run_rep2.d,1,0,1,0,P62805|H4_HUMAN,Oxidation (M),,PEAKS DB\n",
        encoding="utf-8",
    )
    # Valid timsTOF Pro HLA-II CSV (z=3)
    (
        tmp_path / "210827_NHG_benign_UDN14_PBMC_Tue39L243_20_3RepsCoProcessed_peptide.csv"
    ).write_text(
        hdr
        + "SYVTTSTRTYSLGSALRPSTS,61.32,2234.1179,21,-3.9,745.7103,20.45,0.9011-0.9152,504.74,387.05,315.45,1,5703,run_c2_rep1.d,3,1,1,1,P08670|VIME_HUMAN,,,PEAKS DB\n",
        encoding="utf-8",
    )
    # Orbitrap control CSV MUST be excluded!
    (
        tmp_path / "220329_NHG_benign_UDN31_PBMC_W6-32_17_orbitrap_3RepsCoProcessed_peptide.csv"
    ).write_text(
        hdr
        + "ORBITRAPSEQ,50.0,1000.0,11,0.0,501.0073,20.0,0.90-0.91,100.0,100.0,100.0,1,1,orb.raw,1,1,1,1,P00001,,,PEAKS DB\n",
        encoding="utf-8",
    )

    df = parse_hofer_2023_tofims_pasef(tmp_path)
    assert len(df) == 3
    assert "ORBITRAPSEQ" not in set(df["peptide"])
    assert set(df["instrument"].unique()) == {"timsTOF Pro"}
    assert set(df["measured_pool"].unique()) == {"hla_class_i_elution", "hla_class_ii_elution"}

    r1 = df[df["peptide"] == "DTDHYFLRY"].iloc[0]
    assert r1["precursor_charge"] == "2"
    assert r1["ion_mobility_inv_k0"] == pytest.approx(0.91175)
    assert r1["retention_time_min"] == pytest.approx(21.08)
    assert r1["quantitative_value"] == pytest.approx(904.44)  # Area Sample 3 (Fraction=3)
    assert r1["technical_replicate"] == "3"
    assert r1["ip_antibody"] == "W6/32"

    r2 = df[df["peptide"] == "MNSFVNDIF"].iloc[0]
    assert r2["precursor_charge"] == "1"
    assert r2["ion_mobility_inv_k0"] == pytest.approx(1.32)
    assert r2["quantitative_value"] == pytest.approx(550.0)  # Area Sample 2 (Fraction=2)
    assert r2["peptide_modifications"] == "met_ox"
    assert r2["peptide_proforma"] == "M[Oxidation]NSFVNDIF"
    assert bool(r2["has_ptm"]) is True

    r3 = df[df["measured_pool"] == "hla_class_ii_elution"].iloc[0]
    assert r3["precursor_charge"] == "3"
    assert r3["ip_antibody"] == "Tu39;L243"

    # Full write + reload + runs summary round-trip
    out_pq = tmp_path / "qms.parquet"
    meta = write_quantitative_ms_parquet([df], out_path=out_pq)
    assert meta["schema_version"] == 7
    assert meta["n_ion_mobility_rows"] == 3
    assert meta["n_ptm_rows"] == 1
    assert meta["counts_by_ptm"] == {"met_ox": 1}
    runs = summarize_quantitative_ms_runs(df)
    assert len(runs) == 3
    reloaded = load_quantitative_ms(out_pq)
    assert len(reloaded) == 3
    assert set(ingest_quantitative_ms_dataset("hofer_2023_tofims_pasef", tmp_path)["peptide"]) == {
        "DTDHYFLRY",
        "MNSFVNDIF",
        "SYVTTSTRTYSLGSALRPSTS",
    }
