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

"""Unit & release round-trip tests for #1841: Østerbye 2020 Class II peptide microarray."""

from __future__ import annotations

import hashlib
import math
import urllib.error
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import hitlist
from hitlist.processing_assays import (
    _download_verified_asset,
    ingest_processing_assay_dataset,
    load_processing_assays_registry,
    parse_osterbye_2020_class2_microarray,
    resolve_processing_assay_mirror_source,
    validate_processing_assays_frame,
    write_processing_assays_parquet,
)
from hitlist.release import build_release
from tests.test_v2_phase2 import _FakeMhcCatalog

_DRB1_0101_FIXTURE = """#Peptide array for HLA II (DRB1:01:01)

#Signal\tCoresequence  \tsector \trow \tcol \t   Group]
00009\tVGNRKLLFEKKSD\t01\t0030\t0138\tRandom_13mers #part 1 of 12]
00007\tVGNRKLLFEKKSD\t01\t0037\t0008\tRandom_13mers #part 1 of 12]
00010\tVGNRKLLFEKKSD\t01\t0083\t0007\tRandom_13mers #part 1 of 12]
-0001\tSRLKKKIAKAAEH\t01\t0052\t0028\tRandom_13mers #part 1 of 12]
00072\tSRLKKKIAKAAEH\t01\t0060\t0011\tRandom_13mers #part 1 of 12]
00076\tSRLKKKIAKAAEH\t01\t0091\t0014\tRandom_13mers #part 1 of 12]
00012\tVIAPTARENGESI\t04\t0010\t0020\tRandom_13mers #part 4 of 12]
00014\tVIAPTARENGESI\t04\t0011\t0021\tRandom_13mers #part 4 of 12]
00015\tVIAPTARENGESI\t04\t0012\t0022\tRandom_13mers #part 4 of 12]
00011\tVIAPTARENGESI\t10\t0030\t0040\tRandom_13mers #part 10 of 12]
00013\tVIAPTARENGESI\t10\t0031\t0041\tRandom_13mers #part 10 of 12]
00016\tVIAPTARENGESI\t10\t0032\t0042\tRandom_13mers #part 10 of 12]
\tLGLGDRHNDNIML\t02\t0005\t0006\tRandom_13mers #part 2 of 12]
"""

_DRB1_0301_FIXTURE = """#Peptide array for HLA II (DRB1:03:01)

#Signal\tCoresequence  \tsector \trow \tcol \t   Group
00028\tVGNRKLLFEKKSD\t01\t0030\t0138\tRandom_13mers #part 1 of 12]
00027\tVGNRKLLFEKKSD\t01\t0037\t0008\tRandom_13mers #part 1 of 12]
00027\tVGNRKLLFEKKSD\t01\t0083\t0007\tRandom_13mers #part 1 of 12]
00001\tGAQGPNAGTQSVS\t01\t0012\t0002\tRandom_13mers #part 1 of 12]
00001\tGAQGPNAGTQSVS\t01\t0015\t0003\tRandom_13mers #part 1 of 12]
00000\tGAQGPNAGTQSVS\t01\t0035\t0001\tRandom_13mers #part 1 of 12]
-0001\tNYGTVLIIIAAAF\t03\t0097\t0077\tRandom_13mers #part 3 of 12]
00025\tNYGTVLIIIAAAF\t03\t0098\t0078\tRandom_13mers #part 3 of 12]
00024\tNYGTVLIIIAAAF\t03\t0099\t0079\tRandom_13mers #part 3 of 12]
"""


def test_osterbye_registry_and_mirror_resolution_1841() -> None:
    """Zenodo 3978922 and Dryad doi:10.5061/dryad.tqjq2bvvv resolve to one canonical dataset."""
    reg = load_processing_assays_registry()
    assert "osterbye_2020_class2_microarray" in reg
    entry = reg["osterbye_2020_class2_microarray"]
    assert entry["pmid"] == 32482711
    assert entry["doi"] == "10.4049/jimmunol.2000224"
    assert entry["license_status"] == "cc0_1_0"
    assert entry["aggregation_rule"] == "spot_level_unaggregated"
    assert set(entry["shared_peptide_library_pmids"]) == {32482711, 32903714}
    assert set(entry["comparability_groups"]) == {
        "array_16439_DRB1_0101",
        "array_16439_DRB1_0301",
    }

    assets = {a["filename"]: a for a in entry["source_assets"]}
    assert set(assets) == {
        "HD_Peptide_array_16439.DRB1_0101.txt",
        "HD-peptide_array_16439.DRB1_0301.txt",
    }
    sha_0101 = assets["HD_Peptide_array_16439.DRB1_0101.txt"]["sha256"]
    sha_0301 = assets["HD-peptide_array_16439.DRB1_0301.txt"]["sha256"]

    # Both mirrors (Zenodo & Dryad accessions, URLs, DOIs, and asset SHA-256s) map to one source.
    for ident in (
        "zenodo:3978922",
        "dryad:10.5061/dryad.tqjq2bvvv",
        "10.5061/dryad.tqjq2bvvv",
        "https://doi.org/10.5061/dryad.tqjq2bvvv",
        assets["HD_Peptide_array_16439.DRB1_0101.txt"]["url"],
        assets["HD_Peptide_array_16439.DRB1_0101.txt"]["mirror_urls"][0],
        assets["HD-peptide_array_16439.DRB1_0301.txt"]["url"],
        assets["HD-peptide_array_16439.DRB1_0301.txt"]["mirror_urls"][0],
        sha_0101,
        sha_0301,
    ):
        assert resolve_processing_assay_mirror_source(ident) == "osterbye_2020_class2_microarray"


def test_osterbye_parser_preserves_repeated_spots_flags_zeros_and_deduplicates_mirrors_1841(
    tmp_path: Path,
) -> None:
    """Repeated 3x/6x spots, -0001 failed_qc, 00000 zero_reported, missing, and mirror dedup."""
    zenodo_dir = tmp_path / "zenodo"
    dryad_dir = tmp_path / "dryad"
    zenodo_dir.mkdir()
    dryad_dir.mkdir()

    z_0101 = zenodo_dir / "HD_Peptide_array_16439.DRB1_0101.txt"
    z_0301 = zenodo_dir / "HD-peptide_array_16439.DRB1_0301.txt"
    # Dryad mirror copy with identical bytes under a different download filename.
    d_0101 = dryad_dir / "dryad_306333_DRB1_0101.txt"
    d_0301 = dryad_dir / "dryad_306334_DRB1_0301.txt"
    z_0101.write_text(_DRB1_0101_FIXTURE, encoding="utf-8")
    z_0301.write_text(_DRB1_0301_FIXTURE, encoding="utf-8")
    d_0101.write_text(_DRB1_0101_FIXTURE, encoding="utf-8")
    d_0301.write_text(_DRB1_0301_FIXTURE, encoding="utf-8")

    df_single = parse_osterbye_2020_class2_microarray(zenodo_dir)
    df_with_mirrors = parse_osterbye_2020_class2_microarray([z_0101, d_0101, z_0301, d_0301])
    df_dryad_only = parse_osterbye_2020_class2_microarray([d_0101, d_0301])

    validate_processing_assays_frame(df_single)
    validate_processing_assays_frame(df_with_mirrors)

    # Identical provenance, IDs, and row counts regardless of mirror host or duplicate mirror pass.
    assert len(df_single) == 13 + 9
    pd.testing.assert_frame_equal(df_single, df_with_mirrors)
    pd.testing.assert_frame_equal(df_single, df_dryad_only)

    # Conflicting bytes for the same allele fail closed.
    bad_mirror = tmp_path / "bad_DRB1_0101.txt"
    bad_mirror.write_text(_DRB1_0101_FIXTURE.replace("00009", "00099"), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting Østerbye 2020 files"):
        parse_osterbye_2020_class2_microarray([z_0101, bad_mirror])

    # Repeated 3x and 6x designs stay unaggregated with distinct physical spot coordinates & reps.
    dr1 = df_single[df_single["arm_id"] == "array_16439_DRB1_0101"]
    six_copy = dr1[dr1["peptide"] == "VIAPTARENGESI"]
    assert len(six_copy) == 6
    assert sorted(six_copy["replicate_id"].tolist()) == [
        f"array_16439_DRB1_0101:rep{k}_of_6" for k in range(1, 7)
    ]
    assert six_copy["assay_record_id"].nunique() == 6
    assert all(
        "design_copies=6;agg=spot_level_unaggregated" in s for s in six_copy["source_locator"]
    )

    # -0001 flagged QC spot -> failed_qc, quant_value=NaN (never negative or log-transformed).
    flagged = dr1[dr1["quant_raw"] == "-0001"]
    assert len(flagged) == 1
    assert flagged["value_status"].iloc[0] == "failed_qc"
    assert math.isnan(flagged["quant_value"].iloc[0])
    assert flagged["qualifier"].iloc[0] == ""
    assert flagged["eligibility_status"].iloc[0] == "retained_non_observed"
    assert "sentinel_minus_1" in flagged["source_conflict_note"].iloc[0]
    # Sibling replicates on the same slide remain valid observed intensities (72 and 76).
    sibs = dr1[(dr1["peptide"] == "SRLKKKIAKAAEH") & (dr1["value_status"] == "observed")]
    assert sorted(sibs["quant_value"].tolist()) == [72.0, 76.0]

    # Blank signal -> missing (distinct from failed_qc and zero_reported).
    missing_row = dr1[dr1["peptide"] == "LGLGDRHNDNIML"]
    assert len(missing_row) == 1
    assert missing_row["value_status"].iloc[0] == "missing"
    assert math.isnan(missing_row["quant_value"].iloc[0])
    assert missing_row["lod_basis"].iloc[0] == "unreported_not_detected"

    # 00000 signal -> zero_reported, quant_value=0.0 (distinct from missing, failed_qc, below_lod).
    dr3 = df_single[df_single["arm_id"] == "array_16439_DRB1_0301"]
    zero_row = dr3[dr3["quant_raw"] == "00000"]
    assert len(zero_row) == 1
    assert zero_row["value_status"].iloc[0] == "zero_reported"
    assert zero_row["quant_value"].iloc[0] == 0.0
    assert zero_row["qualifier"].iloc[0] == "="
    assert zero_row["eligibility_status"].iloc[0] == "admitted"

    # Unchanged provenance & relative fluorescence assay modeling.
    assert set(df_single["endpoint"]) == {"peptide_microarray_fluorescence"}
    assert set(df_single["quant_unit"]) == {"au_8bit_fluorescence"}
    assert set(df_single["assay_method"]) == {"high_density_peptide_microarray_fluorescence"}
    assert set(df_single["source_file"]) == {
        "HD_Peptide_array_16439.DRB1_0101.txt",
        "HD-peptide_array_16439.DRB1_0301.txt",
    }
    assert ingest_processing_assay_dataset("osterbye_2020_class2_microarray", zenodo_dir).equals(
        df_single
    )


def test_download_verified_asset_falls_back_to_mirror_url_1841(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Primary mirror failure falls back to pinned mirror_urls and verifies SHA-256."""
    payload = _DRB1_0101_FIXTURE.encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._offset = 0

        def read(self, n: int = -1) -> bytes:
            if self._offset >= len(self._data):
                return b""
            chunk = (
                self._data[self._offset :] if n < 0 else self._data[self._offset : self._offset + n]
            )
            self._offset += len(chunk)
            return chunk

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 120.0) -> _FakeResp:
        url = getattr(req, "full_url", str(req))
        seen_urls.append(url)
        if "zenodo.org" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        return _FakeResp(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    dest = tmp_path / "HD_Peptide_array_16439.DRB1_0101.txt"
    out = _download_verified_asset(
        "https://zenodo.org/api/records/3978922/files/HD_Peptide_array_16439.DRB1_0101.txt/content",
        dest,
        mirror_urls=["https://datadryad.org/api/v2/files/306333/download"],
        expected_sha256=expected_sha,
        expected_size=len(payload),
        verbose=False,
    )
    assert out == dest
    assert dest.read_bytes() == payload
    assert len(seen_urls) == 2
    assert "zenodo.org" in seen_urls[0]
    assert "datadryad.org" in seen_urls[1]


def test_osterbye_release_roundtrip_split_protection_and_binding_regression_1841(
    tmp_path: Path,
) -> None:
    """Release round-trip preserves relative fluorescence, isolates Wendorff, and keeps nM assays intact."""
    src_dir = tmp_path / "osterbye_src"
    src_dir.mkdir()
    (src_dir / "HD_Peptide_array_16439.DRB1_0101.txt").write_text(
        _DRB1_0101_FIXTURE, encoding="utf-8"
    )
    (src_dir / "HD-peptide_array_16439.DRB1_0301.txt").write_text(
        _DRB1_0301_FIXTURE, encoding="utf-8"
    )
    pa_df = parse_osterbye_2020_class2_microarray(src_dir)
    pa_path = tmp_path / "processing_assays.parquet"
    write_processing_assays_parquet([pa_df], out_path=pa_path)

    # Bundle containing:
    # 1) Wendorff 2020 (PMID 32903714) binary microarray rows sharing both an exact peptide
    #    (VGNRKLLFEKKSD) and an I/L-equivalent peptide (VAPTARENGESL vs VIAPTARENGESI -> wait,
    #    make exact I->L match VLAPTARENGESL) with Østerbye — MUST keep absent quant & same split!
    # 2) An unrelated quantitative IC50 binding assay (regression check that nM affinity is untouched).
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    binding_tbl = pa.table(
        {
            "peptide": ["VGNRKLLFEKKSD", "VLAPTARENGESL", "GILGFVFTL"],
            "mhc_allele": ["HLA-DPB1*04:01", "HLA-DPB1*04:01", "HLA-A*02:01"],
            "mhc_class": ["II", "II", "I"],
            "source": ["iedb", "iedb", "iedb"],
            "pmid": [32903714, 32903714, 19684574],
            "reference_iri": ["ref:wendorff", "ref:wendorff", "ref:ic50"],
            "assay_method": [
                "High throughput multiplexed assay",
                "High throughput multiplexed assay",
                "purified MHC/competitive/fluorescence",
            ],
            "response_measured": [
                "qualitative binding",
                "qualitative binding",
                "half maximal inhibitory concentration (IC50)",
            ],
            "assay_group": ["qualitative binding", "qualitative binding", "IC50"],
            "qualitative_measurement": ["Positive", "Positive", "Positive-High"],
            "quantitative_value": [None, None, 12.5],
            "measurement_inequality": ["", "", "="],
            "units": ["", "", "nM"],
            "source_organism": ["synthetic", "synthetic", "Influenza A virus"],
            "host_organism": ["Homo sapiens", "Homo sapiens", "Homo sapiens"],
            "is_mutant_mhc": [False, False, False],
            "source_record_id": ["iedb:w1", "iedb:w2", "iedb:ic50_1"],
        }
    )
    pq.write_table(binding_tbl, bundle_dir / "binding.parquet")

    out_dir = tmp_path / "release_1841"
    # Use a split_fractions + seed that would separate unrelated PMIDs if not coupled!
    manifest = build_release(
        out_dir,
        bundle_dir=bundle_dir,
        processing_assays_path=pa_path,
        proteome_sources=[],
        mhc_catalog=_FakeMhcCatalog(),
        split_fractions=(0.5, 0.25, 0.25),
        seed="osterbye-wendorff-coupling-seed",
        verify=True,
        verbose=False,
    )

    rel = hitlist.open_release(out_dir, verify_hashes=True)
    samples_by_id = {r["sample_id"]: r for r in rel.samples.to_pylist()}
    pmhc_rows = rel.pmhc_assays().to_pylist()

    # 1. Østerbye lands as two separate slide-level comparable panels in samples.parquet.
    ost_samples = [
        r for r in samples_by_id.values() if r["dataset_id"] == "osterbye_2020_class2_microarray"
    ]
    assert len(ost_samples) == 2
    for s in ost_samples:
        assert s["pmid"] == 32482711
        assert s["mhc_class"] == "II"
        assert s["processing_pathway"] == "cell_free_pmhc_loading"
        assert s["assay_preparation"] == "purified"
        assert s["assay_mechanism"] == "peptide_microarray"
        assert s["assay_detector"] == "fluorescence_or_luminescence"
        assert s["delivery_mode"] == "recombinant_pmhc"

    # 2. Split & peptide-family protection couples PMID 32482711 and PMID 32903714 into ONE split!
    wend_samples = [r for r in samples_by_id.values() if r["pmid"] == 32903714]
    assert len(wend_samples) == 1
    assert {s["split"] for s in ost_samples} == {wend_samples[0]["split"]}
    prot = manifest["peptide_library_split_protections"][
        "schafer_n_buus_random_13mer_peparray_16439"
    ]
    assert prot["pmids_present"] == [32482711, 32903714]
    assert prot["shared_single_split"] is True
    assert prot["n_exact_shared_peptides"] == 1
    assert prot["n_il_equiv_shared_peptides"] == 2
    assert prot["n_cross_split_exact_leaks"] == 0
    assert prot["n_cross_split_il_leaks"] == 0

    # 3. Wendorff rows retain binary labels with raw_value=None (NEVER backfilled with Østerbye AU!).
    wend_rows = [r for r in pmhc_rows if samples_by_id[r["sample_id"]]["pmid"] == 32903714]
    assert len(wend_rows) == 2
    for r in wend_rows:
        assert r["endpoint"] == "qualitative_binding"
        assert r["unit"] == "binary"
        assert r["value"] == 1.0
        assert r["raw_value"] is None

    # 4. Østerbye relative fluorescence rows preserve spot counts, failed_qc, zero_reported, missing.
    ost_rows = [
        r
        for r in pmhc_rows
        if samples_by_id[r["sample_id"]]["dataset_id"] == "osterbye_2020_class2_microarray"
    ]
    assert len(ost_rows) == 22
    assert {r["endpoint"] for r in ost_rows} == {"peptide_microarray_fluorescence"}
    assert {r["unit"] for r in ost_rows} == {"au_8bit_fluorescence"}
    assert {r["source_reference_id"] for r in ost_rows} == {"pmid:32482711"}

    failed_rows = [r for r in ost_rows if r["source_category"] == "failed_qc"]
    assert len(failed_rows) == 2
    for r in failed_rows:
        assert r["value"] is None
        assert r["raw_value"] == -1.0
        assert r["qualifier"] == ""
        assert r["measurement_relation"] == "unavailable"
        assert r["is_below_lod"] is False
        assert "sentinel_minus_1" in r["operator_evidence"]

    zero_rows = [r for r in ost_rows if r["source_category"] == "zero_reported"]
    assert len(zero_rows) == 1
    assert zero_rows[0]["value"] == 0.0
    assert zero_rows[0]["raw_value"] == 0.0
    assert zero_rows[0]["qualifier"] == "="
    assert zero_rows[0]["measurement_relation"] == "exact"

    missing_rows = [r for r in ost_rows if r["source_category"] == "missing"]
    assert len(missing_rows) == 1
    assert missing_rows[0]["value"] is None
    assert missing_rows[0]["raw_value"] is None
    assert missing_rows[0]["qualifier"] == ""
    assert missing_rows[0]["measurement_relation"] == "unavailable"

    # 5. Unrelated quantitative nM IC50 assay stays untouched (regression check).
    ic50_rows = [r for r in pmhc_rows if r["endpoint"] == "ic50"]
    assert len(ic50_rows) == 1
    assert ic50_rows[0]["value"] == 12.5
    assert ic50_rows[0]["unit"] == "nM"
    assert ic50_rows[0]["qualifier"] == "="
    assert ic50_rows[0]["measurement_relation"] == "exact"
