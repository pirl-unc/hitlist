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

"""Regression tests for v21 integrity, scale, charge, contrast, and split immutability (#1874-#1879)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import hitlist
from hitlist.quantitative_ms import (
    ingest_quantitative_ms_dataset,
    validate_quantitative_ms_frame,
)
from hitlist.release import (
    build_release,
    check_release_split_immutability,
    verify_release_dir,
)
from hitlist.release.collate import _linearize_ms_quantity, _parse_charge_int8
from hitlist.release.schema import file_sha256
from hitlist.training_export import _classify_contrast_type


class _FakeMhcCatalog:
    """Minimal offline MHC catalog stub for release collation tests."""

    def get(self, name: str) -> object | None:
        return None


def _rewrite_table_and_manifest(rel_dir: Path, table_name: str, tbl: pa.Table) -> None:
    """Overwrite one release table and refresh its manifest size/hash/row_count."""
    path = rel_dir / table_name
    pq.write_table(tbl, path)
    mpath = rel_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["files"][table_name]["size_bytes"] = path.stat().st_size
    manifest["files"][table_name]["sha256"] = file_sha256(path)
    manifest["files"][table_name]["n_rows"] = tbl.num_rows
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _empty_bundle(tmp_path: Path, name: str = "bundle") -> Path:
    bundle = tmp_path / name
    bundle.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["sample_id", "pmid", "peptide", "mhc_alleles"]).to_parquet(
        bundle / "mhc_ligand_ms_observations.parquet", index=False
    )
    return bundle


def test_1874_erap1_allotype_contrast_classification_and_release_export(tmp_path: Path) -> None:
    """#1874: Shared ;IFNG background must not hijack ERAP1 allotype contrasts."""
    assert (
        _classify_contrast_type(
            "stratikos_2025_a375_erap1_allotypes_dia",
            "ERAP1_allotype10;IFNG",
            "stratikos2025_a375_erap1_allotype10",
            "endogenous_whole_cell",
            perturbation_target_b="ERAP1_allotype2;IFNG",
            perturbation_mode="allotype_variant",
        )
        == "erap_allotype"
    )
    # Genuine cytokine stimulation (arm A has IFNG, arm B does not) remains cytokine_stimulation.
    assert (
        _classify_contrast_type(
            "some_ifng_study",
            "IFNG",
            "a375_ifng_24h",
            "endogenous_whole_cell",
            perturbation_target_b="",
            perturbation_mode="cytokine",
        )
        == "cytokine_stimulation"
    )

    qms = pd.DataFrame(
        [
            {
                "measurement_id": "st:a2:1",
                "dataset_id": "stratikos_2025_a375_erap1_allotypes_dia",
                "pmid": 41130749,
                "sample_id": "st:a2:r1",
                "sample_label": "A-375 ERAP1 Allotype 2 IFNg DIA b1_t1",
                "condition_id": "stratikos2025_a375_erap1_allotype2",
                "control_condition_id": "",
                "contrast_group_id": "stratikos2025_a375_erap1_allotype10_vs_2",
                "biological_replicate": "b1",
                "measured_pool": "hla_class_i_elution",
                "acquisition_mode": "DIA",
                "mhc_allele_set": "HLA-A*01:01;HLA-A*02:01",
                "mhc_class": "I",
                "organism_name": "Homo sapiens",
                "peptide": "EEIAFLKKL",
                "quantity_kind": "intensity",
                "quantitative_value": 80000.0,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
                "perturbation_target": "ERAP1_allotype2;IFNG",
                "perturbation_mode": "allotype_variant",
            },
            {
                "measurement_id": "st:a10:1",
                "dataset_id": "stratikos_2025_a375_erap1_allotypes_dia",
                "pmid": 41130749,
                "sample_id": "st:a10:r1",
                "sample_label": "A-375 ERAP1 Allotype 10 IFNg DIA b1_t1",
                "condition_id": "stratikos2025_a375_erap1_allotype10",
                "control_condition_id": "stratikos2025_a375_erap1_allotype2",
                "contrast_group_id": "stratikos2025_a375_erap1_allotype10_vs_2",
                "biological_replicate": "b1",
                "measured_pool": "hla_class_i_elution",
                "acquisition_mode": "DIA",
                "mhc_allele_set": "HLA-A*01:01;HLA-A*02:01",
                "mhc_class": "I",
                "organism_name": "Homo sapiens",
                "peptide": "EEIAFLKKL",
                "quantity_kind": "intensity",
                "quantitative_value": 40000.0,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "raw",
                "perturbation_target": "ERAP1_allotype10;IFNG",
                "perturbation_mode": "allotype_variant",
            },
        ]
    )
    qms_path = tmp_path / "qms_1874.parquet"
    qms.to_parquet(qms_path, index=False)
    out_dir = tmp_path / "rel_1874"
    build_release(
        out_dir,
        bundle_dir=_empty_bundle(tmp_path, "b1874"),
        quantitative_ms_path=qms_path,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    pc_df = rel.paired_comparisons().to_pandas()
    assert len(pc_df) == 1
    assert pc_df.iloc[0]["comparison_type"] == "erap_allotype"
    assert pc_df.iloc[0]["delta_value"] == pytest.approx(-1.0)


def test_1875_1876_presence_only_quarantine_and_verify_guards(tmp_path: Path) -> None:
    """#1875 & #1876: Presence-only quarantine + release verifier rejects explosions & constants."""
    # 1. C1R 2023 binary table emits presence-only (NULL intensity, empty intensity_unit).
    d_c1r = tmp_path / "c1r"
    d_c1r.mkdir()
    pd.DataFrame(
        {
            "Spectral Library": ["GILGFVFTL", "NLVPMVATV"],
            "r1-DIA-NN": [1, 1],
        }
    ).to_csv(d_c1r / "ResultsSummary_C1R-A0201_DIA_analysis.csv", index=False)
    df_c1r = ingest_quantitative_ms_dataset("c1r_2023_dia_purcell", d_c1r)
    validate_quantitative_ms_frame(df_c1r)
    assert df_c1r["quantitative_value"].isna().all()
    assert set(df_c1r["measurement_unit"]) == {"unknown"}
    assert set(df_c1r["quantity_scale"]) == {"unknown"}

    # 2. Temponeras 2023 & MoDC 2026 locale-corrupted tables emit presence-only with zero contrasts.
    d_tmp = tmp_path / "temponeras"
    d_tmp.mkdir()
    (d_tmp / "Search_Results.txt").write_text(
        "\tWT\tKO\n"
        '"PEP,StrippedSequence"\t"[1] 15316_1,raw,PEP,MS2Quantity"\t"[2] 15318_1,raw,PEP,MS2Quantity"\n'
        "AEVEPGVHL\t79915300000000000\t268\n",
        encoding="utf-8",
    )
    df_tmp = ingest_quantitative_ms_dataset("temponeras_2023_a375_erap1_dia", d_tmp)
    validate_quantitative_ms_frame(df_tmp)
    assert len(df_tmp) == 2
    assert df_tmp["quantitative_value"].isna().all()
    assert (df_tmp["control_condition_id"] == "").all()

    d_dc = tmp_path / "modc"
    d_dc.mkdir()
    pd.DataFrame(
        {
            "Run": ["DC2303C_R03", "DC2303P_R03", "DC2303P_R03"],
            "Protein.Ids": ["P28482", "P28482", "P28482"],
            "Genes": ["MAPK1", "MAPK1", "MAPK1"],
            "Modified.Sequence": ["AAAAAAGAGPEMVRGQVF", "BBBBBAGPEMVRGQVF", "HIGHQVALPEPTIDE"],
            "Stripped.Sequence": ["AAAAAAGAGPEMVRGQVF", "BBBBBAGPEMVRGQVF", "HIGHQVALPEPTIDE"],
            "Precursor.Charge": [2, 2, 2],
            "Precursor.Quantity": [9.5e9, 4.1e4, 1.0e5],
            "Q.Value": [0.004, 4812345.0, 0.05],  # 4.8e6 is Excel-corrupted; 0.05 is genuine fail
            "PEP": [0.01, 0.005, 0.2],
            "RT": [42.0, 5972093964.0, 30.0],
        }
    ).to_excel(d_dc / "report_original_all.xlsx", index=False)
    df_dc = ingest_quantitative_ms_dataset("modc_2026_hladr_dia", d_dc)
    validate_quantitative_ms_frame(df_dc)
    assert set(df_dc["peptide"]) == {"AAAAAAGAGPEMVRGQVF", "BBBBBAGPEMVRGQVF"}
    assert df_dc["quantitative_value"].isna().all()
    assert (df_dc["control_condition_id"] == "").all()

    qms_all = pd.concat([df_c1r, df_tmp, df_dc], ignore_index=True)
    qms_path = tmp_path / "qms_1875_1876.parquet"
    qms_all.to_parquet(qms_path, index=False)
    out_dir = tmp_path / "rel_1875_1876"
    build_release(
        out_dir,
        bundle_dir=_empty_bundle(tmp_path, "b1875"),
        quantitative_ms_path=qms_path,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    ms_df = rel.mhc_ms_peptides().to_pandas()
    assert ms_df["detected"].all()
    assert ms_df["intensity"].isna().all()
    assert (ms_df["intensity_unit"] == "").all()
    assert rel.paired_comparisons().num_rows == 0

    # 3. Release verifier rejects intensity > 1e14 (#1875).
    ms_tbl = pq.read_table(out_dir / "mhc_ms_peptides.parquet")
    bad_vals = [1e15] + [None] * (ms_tbl.num_rows - 1)
    bad_units = ["arbitrary_intensity"] + [""] * (ms_tbl.num_rows - 1)
    tampered_hi = ms_tbl.set_column(
        ms_tbl.schema.get_field_index("intensity"),
        "intensity",
        pa.array(bad_vals, type=pa.float64()),
    ).set_column(
        ms_tbl.schema.get_field_index("intensity_unit"),
        "intensity_unit",
        pa.array(bad_units, type=pa.string()),
    )
    _rewrite_table_and_manifest(out_dir, "mhc_ms_peptides.parquet", tampered_hi)
    with pytest.raises(ValueError, match="implausible admitted value"):
        verify_release_dir(out_dir)

    # 4. Release verifier rejects zero-variance constant intensity dataset (n >= 50, #1876).
    const_rows = [
        {
            "measurement_id": f"const:{i}",
            "dataset_id": "dummy_const_ds",
            "pmid": 99123456,
            "sample_id": "const:s1",
            "sample_label": "const_sample",
            "condition_id": "wt",
            "measured_pool": "hla_class_i_elution",
            "mhc_allele_set": "HLA-A*02:01",
            "mhc_class": "I",
            "organism_name": "Homo sapiens",
            "peptide": f"GILGFVF{chr(65 + (i // 20))}{chr(65 + (i % 20))}",
            "quantity_kind": "other",
            "quantitative_value": 1.0,
            "value_status": "observed",
            "measurement_unit": "relative_abundance",
            "quantity_scale": "relative",
        }
        for i in range(55)
    ]
    const_path = tmp_path / "qms_const.parquet"
    pd.DataFrame(const_rows).to_parquet(const_path, index=False)
    with pytest.raises(ValueError, match="constant zero-variance"):
        build_release(
            tmp_path / "rel_const",
            bundle_dir=_empty_bundle(tmp_path, "bconst"),
            quantitative_ms_path=const_path,
            proteome_sources=(),
            mhc_catalog=_FakeMhcCatalog(),
            verify=True,
            verbose=False,
        )


def test_1877_linearize_log2_and_log10_ms_intensities_preserve_log2fc(tmp_path: Path) -> None:
    """#1877: Back-transform log2/log10 intensities to linear scale while preserving log2FC."""
    assert _linearize_ms_quantity(
        20.0,
        quantity_scale="log2",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
    ) == pytest.approx(2.0**20)
    assert _linearize_ms_quantity(
        7.0,
        quantity_scale="log10",
        quantity_kind="intensity",
        measurement_unit="arbitrary_intensity",
    ) == pytest.approx(1e7)
    assert (
        _linearize_ms_quantity(
            0.0,
            quantity_scale="log2",
            quantity_kind="intensity",
            measurement_unit="arbitrary_intensity",
            value_status="zero_reported",
        )
        == 0.0
    )
    assert _linearize_ms_quantity(
        -2.5,
        quantity_scale="log2",
        quantity_kind="log2_fold_change",
        measurement_unit="log2_fold_change",
    ) == pytest.approx(-2.5)

    qms = pd.DataFrame(
        [
            # Bassani-Sternberg 2016 log2 MHC intensity -> linear 2**20
            {
                "measurement_id": "bs2016:1",
                "dataset_id": "bassani_sternberg_2016_melanoma",
                "pmid": 27869121,
                "sample_id": "bs2016:mel15_i",
                "sample_label": "Mel-15 HLA-I",
                "condition_id": "mel15",
                "measured_pool": "hla_class_i_elution",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "organism_name": "Homo sapiens",
                "peptide": "SLYNTVATL",
                "quantity_kind": "intensity",
                "quantitative_value": 20.0,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log2",
            },
            # Chong 2018 zero_reported on log2 -> stays 0.0 (never 2**0 = 1.0)
            {
                "measurement_id": "chong:zero",
                "dataset_id": "chong_2018_ht_immunopeptidomics",
                "pmid": 29191904,
                "sample_id": "chong:s1",
                "sample_label": "Chong S1",
                "condition_id": "s1",
                "measured_pool": "hla_class_i_elution",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_class": "I",
                "organism_name": "Homo sapiens",
                "peptide": "NLVPMVATV",
                "quantity_kind": "intensity",
                "quantitative_value": 0.0,
                "value_status": "zero_reported",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log2",
            },
            # Alvaro-Benito 2018 explicit log2_fold_change -> stays -2.5
            {
                "measurement_id": "ab2018:lfc",
                "dataset_id": "alvaro_benito_2018_hla_dm",
                "pmid": 29700222,
                "sample_id": "ab2018:s1",
                "sample_label": "T2.DR3 DMH vs DML",
                "condition_id": "dm_high",
                "measured_pool": "hla_class_ii_elution_differential_contrast",
                "mhc_allele_set": "HLA-DRB1*03:01",
                "mhc_class": "II",
                "organism_name": "Homo sapiens",
                "peptide": "PKYVKQNTLKLAT",
                "quantity_kind": "log2_fold_change",
                "quantitative_value": -2.5,
                "value_status": "observed",
                "measurement_unit": "log2_fold_change",
                "quantity_scale": "log2",
            },
            # Wolf-Levy 2018 MAPP bulk log10 contrast: 7.0 vs 6.0 -> linear 1e7 vs 1e6, delta = log2(10)
            {
                "measurement_id": "wl:ut",
                "dataset_id": "wolf_levy_2018_mapp",
                "pmid": 30346940,
                "sample_id": "wl:ut",
                "sample_label": "HEK293 MAPP UT",
                "condition_id": "hek293_mapp_ut",
                "control_condition_id": "",
                "biological_replicate": "median",
                "measured_pool": "proteasome_associated_peptides",
                "mhc_allele_set": "",
                "mhc_class": "",
                "organism_name": "Homo sapiens",
                "peptide": "GILGFVFTL",
                "quantity_kind": "intensity",
                "quantitative_value": 6.0,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log10",
            },
            {
                "measurement_id": "wl:tnf",
                "dataset_id": "wolf_levy_2018_mapp",
                "pmid": 30346940,
                "sample_id": "wl:tnf",
                "sample_label": "HEK293 MAPP TNF+IFNg",
                "condition_id": "hek293_mapp_tnf_ifng",
                "control_condition_id": "hek293_mapp_ut",
                "biological_replicate": "median",
                "measured_pool": "proteasome_associated_peptides",
                "mhc_allele_set": "",
                "mhc_class": "",
                "organism_name": "Homo sapiens",
                "peptide": "GILGFVFTL",
                "quantity_kind": "intensity",
                "quantitative_value": 7.0,
                "value_status": "observed",
                "measurement_unit": "arbitrary_intensity",
                "quantity_scale": "log10",
            },
        ]
    )
    qms_path = tmp_path / "qms_1877.parquet"
    qms.to_parquet(qms_path, index=False)
    out_dir = tmp_path / "rel_1877"
    build_release(
        out_dir,
        bundle_dir=_empty_bundle(tmp_path, "b1877"),
        quantitative_ms_path=qms_path,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    ms_df = rel.mhc_ms_peptides().to_pandas().set_index("source_measurement_id")
    assert ms_df.loc["bs2016:1", "intensity"] == pytest.approx(2.0**20)
    assert ms_df.loc["chong:zero", "intensity"] == 0.0
    assert ms_df.loc["ab2018:lfc", "intensity"] == pytest.approx(-2.5)

    bulk_df = rel.bulk_ms_peptides().to_pandas().set_index("source_measurement_id")
    assert bulk_df.loc["wl:ut", "intensity"] == pytest.approx(1e6)
    assert bulk_df.loc["wl:tnf", "intensity"] == pytest.approx(1e7)

    pc_df = rel.paired_comparisons().to_pandas()
    assert len(pc_df) == 1
    assert pc_df.iloc[0]["value_a"] == pytest.approx(1e7)
    assert pc_df.iloc[0]["value_b"] == pytest.approx(1e6)
    assert pc_df.iloc[0]["delta_value"] == pytest.approx(math.log2(10.0))


def test_1878_reject_concatenated_fragpipe_charges_and_verify_ceiling(tmp_path: Path) -> None:
    """#1878: Multi-charge FragPipe tokens (12, 23, 123) become NULL; ceiling is 1..10."""
    for valid_z in (1, 2, 3, 10, "2", "4.0"):
        assert _parse_charge_int8(valid_z) == int(float(valid_z))
    for bad_z in (0, -1, 11, 12, 23, 123, "12", "23", "123", "13", "1,2", "2;3"):
        assert _parse_charge_int8(bad_z) is None

    psa_dir = tmp_path / "psa"
    psa_dir.mkdir()
    pd.DataFrame(
        [
            {
                "Peptide Sequence": "GILGFVFTL",
                "Protein ID": "P12345",
                "Gene": "G1",
                "Charges": "12",
                "4330_PsA Spectral Count": 3,
                "4330_PsA Intensity": 120000.0,
                "4330_PsA MaxLFQ Intensity": 115000.0,
                "4330_PsA Match Type": "MS/MS",
            },
            {
                "Peptide Sequence": "NLVPMVATV",
                "Protein ID": "P12346",
                "Gene": "G2",
                "Charges": "2",
                "4330_PsA Spectral Count": 5,
                "4330_PsA Intensity": 220000.0,
                "4330_PsA MaxLFQ Intensity": 210000.0,
                "4330_PsA Match Type": "MS/MS",
            },
        ]
    ).to_csv(psa_dir / "combined_peptides.tsv", sep="\t", index=False)
    df_psa = ingest_quantitative_ms_dataset("psoriatic_arthritis_2026_pasef", psa_dir)
    validate_quantitative_ms_frame(df_psa)
    assert set(df_psa.loc[df_psa["peptide"] == "GILGFVFTL", "precursor_charge"]) == {""}
    assert set(df_psa.loc[df_psa["peptide"] == "NLVPMVATV", "precursor_charge"]) == {"2"}

    qms_path = tmp_path / "qms_1878.parquet"
    df_psa.to_parquet(qms_path, index=False)
    out_dir = tmp_path / "rel_1878"
    build_release(
        out_dir,
        bundle_dir=_empty_bundle(tmp_path, "b1878"),
        quantitative_ms_path=qms_path,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    rel = hitlist.open_release(out_dir, verify_hashes=True)
    ms_df = rel.mhc_ms_peptides().to_pandas()
    assert ms_df.loc[ms_df["peptide"] == "GILGFVFTL", "precursor_charge"].isna().all()
    assert (ms_df.loc[ms_df["peptide"] == "NLVPMVATV", "precursor_charge"] == 2).all()

    # Release verifier rejects out-of-range precursor_charge > 10.
    ms_tbl = pq.read_table(out_dir / "mhc_ms_peptides.parquet")
    bad_chg = [12] + [2] * (ms_tbl.num_rows - 1)
    tampered = ms_tbl.set_column(
        ms_tbl.schema.get_field_index("precursor_charge"),
        "precursor_charge",
        pa.array(bad_chg, type=pa.int8()),
    )
    _rewrite_table_and_manifest(out_dir, "mhc_ms_peptides.parquet", tampered)
    with pytest.raises(ValueError, match="outside \\[1, 10\\]"):
        verify_release_dir(out_dir)


def test_1879_ms_physics_split_immutability_across_added_cohorts(tmp_path: Path) -> None:
    """#1879: Adding new rt_im cohorts must never shift frozen v20 or existing splits."""
    v20_rtim = [
        ("phulphagar_2023_timstof_pasef", 37142057),
        ("willems_2025_diapasef_hela", 41166551),
        ("hofer_2023_tofims_pasef", 37978195),
        ("wahle_2023_imbas_diapasef", 38043703),
        ("gomez_zepeda_2024_pasef", 38480730),
        ("impens_2026_micro_ip_timstof", 42155729),
    ]

    def _make_rtim_rows(cohorts: list[tuple[str, int]]) -> pd.DataFrame:
        rows = []
        for idx, (ds, pmid_val) in enumerate(cohorts):
            rows.append(
                {
                    "measurement_id": f"{ds}:1",
                    "dataset_id": ds,
                    "pmid": pmid_val,
                    "sample_id": f"{ds}:s1",
                    "sample_label": f"{ds} S1",
                    "condition_id": "wt",
                    "measured_pool": "hla_class_i_elution",
                    "mhc_allele_set": "HLA-A*02:01",
                    "mhc_class": "I",
                    "organism_name": "Homo sapiens",
                    "peptide": f"GILGFVF{chr(65 + idx)}L",
                    "quantity_kind": "intensity",
                    "quantitative_value": 10000.0 + idx * 1000.0,
                    "value_status": "observed",
                    "measurement_unit": "arbitrary_intensity",
                    "quantity_scale": "raw",
                    "retention_time_min": 25.0 + idx,
                    "ion_mobility_inv_k0": 0.90 + 0.01 * idx,
                }
            )
        return pd.DataFrame(rows)

    bundle = _empty_bundle(tmp_path, "b1879")

    # Release A: exact v20 6-study rt_im stratum
    q_a = tmp_path / "q_a.parquet"
    _make_rtim_rows(v20_rtim).to_parquet(q_a, index=False)
    rel_a = tmp_path / "rel_a"
    build_release(
        rel_a,
        bundle_dir=bundle,
        quantitative_ms_path=q_a,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    sa = pq.read_table(rel_a / "samples.parquet", columns=["pmid", "split"]).to_pandas()
    sp_a = sa.set_index("pmid")["split"].to_dict()
    assert sp_a[37142057] == "test"
    assert sp_a[41166551] == "validation"
    for tr_pmid in (37978195, 38043703, 38480730, 42155729):
        assert sp_a[tr_pmid] == "train"

    # Release B: add venafra_2026_bv173_diapasef (PMID 42181250) — zero drift!
    q_b = tmp_path / "q_b.parquet"
    _make_rtim_rows([*v20_rtim, ("venafra_2026_bv173_diapasef", 42181250)]).to_parquet(
        q_b, index=False
    )
    rel_b = tmp_path / "rel_b"
    build_release(
        rel_b,
        bundle_dir=bundle,
        quantitative_ms_path=q_b,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    audit_ab = check_release_split_immutability(rel_a, rel_b)
    assert audit_ab["n_common_samples"] == 6
    assert audit_ab["n_drifted_samples"] == 0

    # Release C: add another future unpinned rt_im cohort — still zero drift vs B!
    q_c = tmp_path / "q_c.parquet"
    _make_rtim_rows(
        [
            *v20_rtim,
            ("venafra_2026_bv173_diapasef", 42181250),
            ("future_2027_diapasef_cohort", 99001234),
        ]
    ).to_parquet(q_c, index=False)
    rel_c = tmp_path / "rel_c"
    build_release(
        rel_c,
        bundle_dir=bundle,
        quantitative_ms_path=q_c,
        proteome_sources=(),
        mhc_catalog=_FakeMhcCatalog(),
        verify=True,
        verbose=False,
    )
    audit_bc = check_release_split_immutability(rel_b, rel_c)
    assert audit_bc["n_common_samples"] == 7
    assert audit_bc["n_drifted_samples"] == 0

    # Tamper one split in rel_c and verify check_release_split_immutability catches it!
    sc_tbl = pq.read_table(rel_c / "samples.parquet")
    sc_df = sc_tbl.to_pandas()
    sc_df.loc[sc_df["pmid"] == 37142057, "split"] = "train"
    pq.write_table(
        pa.Table.from_pandas(sc_df, schema=sc_tbl.schema, preserve_index=False),
        rel_c / "samples.parquet",
    )
    with pytest.raises(ValueError, match="Split immutability violation"):
        check_release_split_immutability(rel_b, rel_c)
