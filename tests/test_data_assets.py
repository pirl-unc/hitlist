# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Tests for the mirrored data-asset registry + datacache fetch (#303)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import requests

from hitlist import downloads
from hitlist.errors import DownloadError, IntegrityError

_EXPECTED_EXCLUDED = {
    "abelin_2019_dr_tissue.csv",
    "abelin_2019_maptac_class1.csv",
    "abelin_2019_maptac_class2.csv.gz",
    "abelin_2019_maptac_class2_dm_arms.csv.gz",
    "b721_221_gse228188_sgnt_gene_tpm.csv.gz",
    "bassani_sternberg_2015_cell_lines.csv.gz",
    "bassani_sternberg_2016_melanoma.csv.gz",
    "bassani_sternberg_2017_pxd005231.csv.gz",
    "bekker_jensen_2017_peptides.csv.gz",
    "bekker_jensen_2017_protein_abundance.csv.gz",
    "c1r_srp142649_gene_tpm.csv.gz",
    "ccle_nusinow_2020.csv.gz",
    "chong_2018_pxd006939.csv.gz",
    "gloger_2016_melanoma_lines.csv.gz",
    "gm12878_encode_encsr000aef_gene_tpm.csv.gz",
    "gomez_zepeda_2024_hela.csv",
    "gomez_zepeda_2024_jy.csv",
    "gomez_zepeda_2024_plasma.csv",
    "gomez_zepeda_2024_raji.csv",
    "gomez_zepeda_2024_skmel37.csv",
    "halabi_2021_chicken_blb_class2.csv.gz",
    "hap1_depmap24q4_gene_tpm.csv.gz",
    "harrison_2026_chicken_bf2_2101_class1.csv.gz",
    "hassan_2013_jy_hhc.csv.gz",
    "hek293_hpa_gene_tpm.csv.gz",
    "marcu_2021_hla_ligand_atlas_iedb_gap.csv.gz",
    "meurer_2021_dp_dm_dp10_a.csv.gz",
    "meurer_2021_dp_dm_dp10_b.csv.gz",
    "meurer_2021_dp_dm_dp10_dm_a.csv.gz",
    "meurer_2021_dp_dm_dp10_dm_b.csv.gz",
    "meurer_2021_dp_dm_dp401_dm_a.csv.gz",
    "meurer_2021_dp_dm_dp401_dm_b.csv.gz",
    "meurer_2021_dp_dm_dp402_a.csv.gz",
    "meurer_2021_dp_dm_dp402_b.csv.gz",
    "meurer_2021_dp_dm_dp402_dm_a.csv.gz",
    "meurer_2021_dp_dm_dp402_dm_b.csv.gz",
    "mommen_2014_gr_ethcd.csv.gz",
    "ms_capture_32387766.csv.gz",
    "ms_prediction_assays_35494241.csv.gz",
    "ms_reanalysis_forms_35494241.csv.gz",
    "nelde_2022_pxd025716.csv.gz",
    "nielsen_2018_bola_class1.csv.gz",
    "pearson_2016_bs2017_s2.csv.gz",
    "sarkizova_2020_patient_cohort.csv.gz",
    "shapiro_2025_hap1_b2m_ko.csv",
    "shapiro_2025_hap1_calr_ko.csv",
    "shapiro_2025_hap1_canx_ko.csv",
    "shapiro_2025_hap1_erap1_ko.csv",
    "shapiro_2025_hap1_ganab_ko.csv",
    "shapiro_2025_hap1_irf2_ko.csv",
    "shapiro_2025_hap1_pdia3_ko.csv",
    "shapiro_2025_hap1_sppl3_ko.csv",
    "shapiro_2025_hap1_tap1_ko.csv",
    "shapiro_2025_hap1_tap2_ko.csv",
    "shapiro_2025_hap1_tapbp_ko.csv",
    "shapiro_2025_hap1_wildtype.csv",
    "shraibman_2019_pxd008127.csv.gz",
    "strazar_2023_hla2.csv.gz",
}
_PKG_DATA = Path(__file__).resolve().parent.parent / "hitlist" / "data"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_registry_well_formed():
    assets = downloads.data_assets()
    assert len(assets) >= 26
    for name, meta in assets.items():
        assert meta["sha256"] and len(meta["sha256"]) == 64
        assert meta["url"].endswith(name)
        assert meta["source"]
    # Large paper-derived data CSVs must be flagged for exclusion from the wheel (#303, #1788)
    excluded = {n for n, m in assets.items() if not m["bundled"]}
    assert excluded == _EXPECTED_EXCLUDED


def test_registry_sha256_matches_packaged_files():
    """Every registry sha256 must match the file currently in the source tree —
    catches registry drift / a forgotten regen after editing a data CSV.

    In a PyPI sdist (which intentionally excludes large #303/#1788 assets),
    every bundled asset must still be present and hash-verified; in a git
    checkout, all registry entries (bundled and non-bundled) are checked (#1720).
    """
    assets = downloads.data_assets()
    checked: set[str] = set()
    for sub in ("bulk_proteomics", "line_expression", "peptide_attributions", "supplementary"):
        for p in (_PKG_DATA / sub).glob("*.csv*"):
            if p.name in assets:
                assert _sha256(p) == assets[p.name]["sha256"], f"sha256 drift for {p.name}"
                checked.add(p.name)

    expected_bundled = {name for name, meta in assets.items() if meta["bundled"]}
    assert expected_bundled <= checked, (
        f"Missing bundled assets: {sorted(expected_bundled - checked)}"
    )
    repo_root = _PKG_DATA.parent.parent
    if (repo_root / ".git").exists():
        assert len(checked) == len(assets)
    else:
        assert len(checked) >= len(expected_bundled)


def test_sdist_manifest_includes_test_fixtures_and_docs_1720():
    """#1720: MANIFEST.in must ship all tests/data fixtures and docs/evidence-store.md in sdists."""
    repo_root = _PKG_DATA.parent.parent
    manifest_in = repo_root / "MANIFEST.in"
    if not manifest_in.is_file():
        pytest.skip("MANIFEST.in not present in wheel-only install")
    text = manifest_in.read_text(encoding="utf-8")
    assert "recursive-include tests/data *" in text
    assert "include docs/evidence-store.md" in text


def test_view_membership():
    assert "strazar_2023_hla2.csv.gz" in downloads.EXTERNAL_DATA_ASSETS
    assert "nope.csv" not in downloads.EXTERNAL_DATA_ASSETS


def test_packaged_or_fetched_prefers_local(tmp_path):
    local = tmp_path / "x.csv"
    local.write_text("hi")
    got = downloads.packaged_or_fetched(local, "strazar_2023_hla2.csv.gz")
    assert got == local  # never fetched — local copy wins


def test_packaged_or_fetched_fetches_when_absent(monkeypatch, tmp_path):
    called = {}

    def fake_fetch(filename, *, force=False, verbose=True):
        called["filename"] = filename
        return tmp_path / "cached.csv"

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)
    got = downloads.packaged_or_fetched(tmp_path / "missing.csv", "ccle_nusinow_2020.csv.gz")
    assert called["filename"] == "ccle_nusinow_2020.csv.gz"
    assert got == tmp_path / "cached.csv"


def test_fetch_data_asset_unknown_raises():
    with pytest.raises(KeyError, match="unknown data asset"):
        downloads.fetch_data_asset("not_a_real_asset.csv")


def test_the_registry_sha256_actually_rejects_a_corrupt_file(tmp_path):
    """#590: the guard hitlist now delegates has teeth.

    ``fetch_data_asset`` no longer hashes anything itself -- it hands
    ``expected_sha256`` to datacache, which validates staged bytes before
    publishing them. Passing a keyword is worth nothing if the keyword does
    not reject bad content, so exercise datacache's validator with a
    registry hash directly rather than trusting the argument.
    """
    import datacache

    bad = tmp_path / "bad.csv"
    bad.write_text("corrupt")
    expected = downloads.data_assets()["ccle_nusinow_2020.csv.gz"]["sha256"]
    with pytest.raises(datacache.FileValidationError):
        datacache.validate_file(bad, expected_sha256=expected)


def test_fetch_data_asset_does_not_swallow_a_validation_failure(monkeypatch, tmp_path):
    """The old code caught a mismatch and re-fetched, publishing the corrupt
    file first. datacache raises instead, and that must reach the caller --
    ``force=True`` is the documented repair, not a silent retry."""
    import datacache

    def raising_fetch_file(url, **kwargs):
        raise datacache.FileValidationError(
            tmp_path / "ccle_nusinow_2020.csv.gz", "sha256 mismatch"
        )

    monkeypatch.setattr(datacache, "fetch_file", raising_fetch_file)
    with pytest.raises(IntegrityError, match="sha256 mismatch") as raised:
        downloads.fetch_data_asset("ccle_nusinow_2020.csv.gz", verbose=False)
    assert isinstance(raised.value.__cause__, datacache.FileValidationError)


def test_fetch_all_iterates_every_asset(monkeypatch, tmp_path):
    fetched = []

    def fake_fetch(filename, *, force=False, verbose=True):
        fetched.append(filename)
        return tmp_path / filename

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)
    # avoid stat() on non-existent files in the summary line
    out = downloads.fetch_all_data_assets(verbose=False)
    assert set(fetched) == set(downloads.data_assets())
    assert set(out) == set(downloads.data_assets())


def test_fetch_all_continues_past_failures_and_raises_summary(monkeypatch, tmp_path, capsys):
    names = sorted(downloads.data_assets())
    bad = names[0]

    def fake_fetch(filename, *, force=False, verbose=True):
        if filename == bad:
            raise DownloadError("boom")
        path = tmp_path / filename
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)
    with pytest.raises(DownloadError, match=f"1 of {len(names)} data assets failed") as raised:
        downloads.fetch_all_data_assets(verbose=False)
    assert bad in str(raised.value)
    assert len(list(tmp_path.iterdir())) == len(names) - 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"FAILED {bad}" in captured.err


def test_download_to_file_maps_cause_types(monkeypatch, tmp_path):
    import datacache

    def raiser(error):
        def fetch_file(url, **kwargs):
            raise error

        return fetch_file

    dest = tmp_path / "f.csv"
    cases = [
        (datacache.FileValidationError(dest, "bad hash"), IntegrityError),
        (requests.ConnectionError("down"), DownloadError),
        (OSError("disk full"), DownloadError),
    ]
    for cause, expected in cases:
        monkeypatch.setattr(datacache, "fetch_file", raiser(cause))
        with pytest.raises(expected) as raised:
            downloads.download_to_file("http://x/f.csv", dest, verbose=False)
        assert raised.value.__cause__ is cause
        assert isinstance(raised.value, RuntimeError)

    monkeypatch.setattr(datacache, "fetch_file", raiser(KeyError("bug")))
    with pytest.raises(KeyError):
        downloads.download_to_file("http://x/f.csv", dest, verbose=False)


# ── Packaging + loader fallback for peptide_attributions (#347, #348) ──


def test_bundled_registry_assets_have_a_package_data_glob():
    """#347: setuptools drops any data subdirectory with no ``package-data``
    glob, so ``peptide_attributions/`` was absent from both the wheel and
    the sdist and a clean install raised FileNotFoundError on PMID
    31844290.  Every bundled registry asset needs a matching glob."""
    from pathlib import Path

    import pytest

    import hitlist

    tomllib = pytest.importorskip(
        "tomllib", reason="stdlib tomllib is 3.11+; the glob is verified on newer runners"
    )

    root = Path(hitlist.__file__).resolve().parent.parent
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():  # installed (non-source) checkout
        pytest.skip("pyproject.toml not present in this install")

    cfg = tomllib.loads(pyproject.read_text())
    globs = cfg["tool"]["setuptools"]["package-data"]["hitlist"]
    excluded = set(cfg["tool"]["setuptools"]["exclude-package-data"]["hitlist"])

    data_dir = Path(hitlist.__file__).resolve().parent / "data"
    for asset in data_dir.rglob("*"):
        if not asset.is_file() or asset.suffix not in (".csv", ".gz", ".yaml"):
            continue
        rel = asset.relative_to(data_dir.parent).as_posix()
        if rel.removeprefix("hitlist/") in excluded or rel in excluded:
            continue
        covered = any(
            Path(rel).match(g) or Path(rel.removeprefix("hitlist/")).match(g) for g in globs
        )
        assert covered, f"{rel} has no package-data glob — it will be dropped from the wheel"


def test_asset_path_falls_back_to_the_mirror(monkeypatch, tmp_path):
    """#348: curation._data_path is a bare join with no fallback, so a
    registry asset missing from the install raised FileNotFoundError out
    of pd.read_csv instead of being fetched, unlike bulk_proteomics."""
    from hitlist import curation

    fetched = tmp_path / "sarkizova_2020_patient_cohort.csv.gz"
    fetched.write_text("peptide,sample_label\n")

    calls = []

    def fake_fetch(filename):
        calls.append(filename)
        return fetched

    monkeypatch.setattr("hitlist.downloads.fetch_data_asset", fake_fetch)
    monkeypatch.setattr(
        "hitlist.curation._data_path", lambda rel: str(tmp_path / "definitely-absent" / rel)
    )

    out = curation._asset_path("peptide_attributions/sarkizova_2020_patient_cohort.csv.gz")
    assert out == str(fetched)
    # The registry is keyed by bare filename, not by the relative path.
    assert calls == ["sarkizova_2020_patient_cohort.csv.gz"]


def test_asset_path_prefers_the_installed_copy(tmp_path):
    """When the file ships with the install, no fetch is attempted."""
    from hitlist import curation

    real = curation._asset_path("peptide_attributions/sarkizova_2020_patient_cohort.csv.gz")
    assert real.endswith("sarkizova_2020_patient_cohort.csv.gz")


# ── #590: every guard is delegated to datacache, not re-implemented ──────────
#
# The omissions these pin were invisible: the call worked, so nothing failed.
# A stalled connection hung with no bound (``timeout`` defaults to None, the
# #255/#402 failure), a corrupt file was published before being noticed, and
# every asset was re-hashed on every call. Assert the arguments reach
# ``fetch_file``, because a missing keyword is exactly what regressed.


def _captured_fetch_file_kwargs(monkeypatch, tmp_path, filename):
    """Call fetch_data_asset with fetch_file stubbed; return its kwargs."""
    import datacache

    seen = {}
    target = tmp_path / filename
    target.write_bytes(b"")

    def fake_fetch_file(url, **kwargs):
        seen["url"] = url
        seen.update(kwargs)
        return str(target)

    monkeypatch.setattr(datacache, "fetch_file", fake_fetch_file)
    downloads.fetch_data_asset(filename, verbose=False)
    return seen


def test_fetch_data_asset_bounds_the_transfer_and_validates_before_publishing(
    monkeypatch, tmp_path
):
    filename = sorted(downloads.data_assets())[0]
    seen = _captured_fetch_file_kwargs(monkeypatch, tmp_path, filename)

    # A stalled connection must fail, not hang: fetch_file's own default is None.
    assert seen["timeout"] == downloads._DOWNLOAD_SOCKET_TIMEOUT
    assert seen["timeout"] is not None

    # datacache validates staged bytes before os.replace, so a corrupt file is
    # never published and a cache hit is revalidated without re-hashing here.
    assert seen["expected_sha256"] == downloads.data_assets()[filename]["sha256"]
    assert seen["expected_size"] == downloads.data_assets()[filename]["size_bytes"]
    assert seen["resume"] is True
    assert seen["raw"] is True
    assert seen["record_provenance"] is True

    assert seen["subdir"] == "hitlist"


def test_fetch_data_asset_shows_progress_only_when_verbose(monkeypatch, tmp_path):
    filename = sorted(downloads.data_assets())[0]
    assert _captured_fetch_file_kwargs(monkeypatch, tmp_path, filename)["show_progress"] is False

    import datacache

    seen = {}
    target = tmp_path / filename
    target.write_bytes(b"")
    monkeypatch.setattr(
        datacache, "fetch_file", lambda url, **kw: (seen.update(kw), str(target))[1]
    )
    downloads.fetch_data_asset(filename, verbose=True)
    assert seen["show_progress"] is True


def test_downloads_no_longer_hand_rolls_asset_hashing():
    """The verify loop and its helper are gone, not merely unused."""
    assert not hasattr(downloads, "_sha256")


# ── #1788: wheel/sdist exclusion sync + on-demand mirror fallbacks ──────────


def test_excluded_assets_match_pyproject_and_manifest_in():
    """#1788: data_assets.yaml bundled:false, pyproject exclude-package-data,
    and MANIFEST.in exclude lines must stay in strict 1:1 sync."""
    import tomllib

    import hitlist

    root = Path(hitlist.__file__).resolve().parent.parent
    pyproject = root / "pyproject.toml"
    manifest_in = root / "MANIFEST.in"
    if not pyproject.is_file() or not manifest_in.is_file():
        pytest.skip("source packaging files not present in this install")

    cfg = tomllib.loads(pyproject.read_text())
    pyproj_excluded = {
        Path(p).name for p in cfg["tool"]["setuptools"]["exclude-package-data"]["hitlist"]
    }
    manifest_excluded = {
        Path(line.removeprefix("exclude ").strip()).name
        for line in manifest_in.read_text().splitlines()
        if line.startswith("exclude hitlist/data/")
    }
    registry_excluded = {n for n, m in downloads.data_assets().items() if not m["bundled"]}

    assert pyproj_excluded == registry_excluded
    assert manifest_excluded == registry_excluded


def test_line_expression_fingerprint_offline_matches_when_csvs_absent(monkeypatch):
    """#1788: wheel installs without packaged *_tpm.csv.gz compute the exact same
    line-expression fingerprint offline via pinned data_assets.yaml SHA-256."""
    from hitlist import line_expression as le

    expected = le.packaged_line_expression_fingerprint()
    full_paths = le._packaged_input_paths()
    # Keep YAML + ensembl symbol map; hide all externalized TPM CSVs.
    wheel_like_paths = {
        name: path
        for name, path in full_paths.items()
        if name not in downloads.EXTERNAL_DATA_ASSETS
    }
    assert len(wheel_like_paths) < len(full_paths)

    def refuse_network(filename, **_kw):
        raise AssertionError(f"unexpected network fetch for {filename}")

    monkeypatch.setattr(le, "_packaged_input_paths", lambda: dict(wheel_like_paths))
    monkeypatch.setattr(downloads, "packaged_or_cached", lambda _p, _n: None)
    monkeypatch.setattr(downloads, "fetch_data_asset", refuse_network)

    assert le.packaged_line_expression_fingerprint() == expected


def test_line_expression_union_fetches_externalized_csvs(monkeypatch, tmp_path):
    """#1788: _load_packaged_union resolves missing TPM CSVs via packaged_or_fetched."""
    from hitlist import line_expression as le

    fetched_csv = tmp_path / "gm12878_encode_encsr000aef_gene_tpm.csv.gz"
    import gzip

    with gzip.open(fetched_csv, "wt", encoding="utf-8") as fh:
        fh.write("line_key,source_id,granularity,gene_id,gene_name,transcript_id,tpm,log2_tpm\n")
        fh.write("GM12878,ENCODE_GM12878_polyA_rnaseq,gene,ENSG000001,GENE1,,15.0,4.0\n")

    calls: list[str] = []

    def fake_fetch(filename, **_kw):
        calls.append(filename)
        return fetched_csv

    monkeypatch.setattr(
        le,
        "_iter_packaged_csvs",
        lambda: [("ENCODE_GM12878_polyA_rnaseq", tmp_path / "absent" / fetched_csv.name)],
    )
    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)

    df = le._load_packaged_union()
    assert calls == ["gm12878_encode_encsr000aef_gene_tpm.csv.gz"]
    assert len(df) == 1
    assert df["gene_name"].tolist() == ["GENE1"]


def test_ms_capture_and_predictions_fallback_to_mirror(monkeypatch, tmp_path):
    """#1788: ms_capture and ms_predictions resolve externalized tables via datacache."""
    import gzip

    from hitlist import ms_capture, ms_predictions

    cap_file = tmp_path / "ms_capture_32387766.csv.gz"
    with gzip.open(cap_file, "wt", encoding="utf-8") as fh:
        fh.write("assay_id,peptide,peptide_modifications,antibody,source_cells\n")
        fh.write("1,SIINFEKL,,W6/32,A1\n")
    cap_sha = _sha256(cap_file)

    pred_file = tmp_path / "ms_prediction_assays_35494241.csv.gz"
    with gzip.open(pred_file, "wt", encoding="utf-8") as fh:
        fh.write("assay_id,val\n1,ok\n")
    pred_sha = _sha256(pred_file)

    fetched: list[str] = []

    def fake_fetch(filename, **_kw):
        fetched.append(filename)
        return cap_file if filename == cap_file.name else pred_file

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)
    monkeypatch.setattr(ms_capture, "__file__", str(tmp_path / "fake_pkg" / "ms_capture.py"))
    monkeypatch.setattr(ms_predictions, "_DATA", tmp_path / "fake_pkg" / "data")
    ms_capture._membership_table.cache_clear()
    try:
        cap_df = ms_capture._membership_table(cap_file.name, cap_sha)
        assert cap_df.loc["1", "peptide"] == "SIINFEKL"

        pred_map = ms_predictions._table({"file": pred_file.name, "sha256": pred_sha}, "assay_id")
        assert pred_map["1"]["val"] == "ok"
        assert fetched == [cap_file.name, pred_file.name]
    finally:
        ms_capture._membership_table.cache_clear()


def test_quantitative_ms_packaged_supplements_fallback_to_mirror(monkeypatch, tmp_path):
    """#1788: quantitative_ms packaged supplementary parsers fetch externalized files."""
    import gzip

    from hitlist import quantitative_ms as qms

    fetched_nielsen = tmp_path / "nielsen_2018_bola_class1.csv.gz"
    with gzip.open(fetched_nielsen, "wt", encoding="utf-8") as fh:
        fh.write(
            "peptide,attributed_sample_label,host_mhc_types,source_file,"
            "n_supporting_psms,max_peaks_score\n"
            "SIINFEKLL,BoLA-A18,BoLA-6*013:01,run1.mzid,5,99.0\n"
        )

    fetched_meurer = tmp_path / "meurer_2021_dp_dm_dp10_a.csv.gz"
    with gzip.open(fetched_meurer, "wt", encoding="utf-8") as fh:
        fh.write(
            "peptide,attributed_sample_label,mhc_restriction,n_supporting_psms,"
            "native_target_fpr_high,source_acquisitions,native_protein_annotations,"
            "peptide_modifications\n"
            "ACDEFGHIKLMN,DP10_A,HLA-DPA1*02:01/HLA-DPB1*10:01,3,0.01,acq1,P12345,\n"
        )

    # Non-packaged empty directory must still raise FileNotFoundError without fetching.
    empty_custom = tmp_path / "custom_empty"
    empty_custom.mkdir()
    with pytest.raises(FileNotFoundError):
        qms.parse_nielsen_2018_bola_supplement(empty_custom)
    with pytest.raises(FileNotFoundError):
        qms.parse_meurer_2021_dp_dm_supplements(empty_custom)

    # Simulate an empty packaged supplementary dir on a wheel install.
    fake_supp = tmp_path / "wheel_supp"
    fake_supp.mkdir()
    fetched: list[str] = []

    def fake_fetch(filename, **_kw):
        fetched.append(filename)
        if filename == "nielsen_2018_bola_class1.csv.gz":
            return fetched_nielsen
        return fetched_meurer

    monkeypatch.setattr(qms, "_is_packaged_supplementary_dir", lambda d: Path(d) == fake_supp)
    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)

    nielsen_df = qms.parse_nielsen_2018_bola_supplement(fake_supp)
    assert len(nielsen_df) == 1
    assert fetched == ["nielsen_2018_bola_class1.csv.gz"]

    fetched.clear()
    monkeypatch.setattr(
        "hitlist.supplement.load_supplementary_manifest",
        lambda: [{"pmid": 33025005, "file": "meurer_2021_dp_dm_dp10_a.csv.gz"}],
    )
    meurer_df = qms.parse_meurer_2021_dp_dm_supplements(fake_supp)
    assert len(meurer_df) == 1
    assert fetched == ["meurer_2021_dp_dm_dp10_a.csv.gz"]
