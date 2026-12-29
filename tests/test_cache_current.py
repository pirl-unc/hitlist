"""Public, quiet cache-validity predicates (#448).

``observations.is_built()`` and ``mappings.is_mappings_built()`` are
existence-only, so a consumer gating on them serves a legacy artifact
forever. These predicates expose the verdict the builders reach before
deciding to skip, with none of their side effects: no output, no writes, no
download of an externalized curation asset.
"""

from __future__ import annotations

import inspect
import json

import pandas as pd
import pytest

import hitlist
from hitlist import builder, downloads
from hitlist.builder import _OBSERVATIONS_ARTIFACT_VERSION, _cache_is_valid, _meta_path
from hitlist.mappings import (
    _mapping_artifact_contract,
    _obs_fingerprint,
    build_peptide_mappings,
    mappings_cache_is_current,
    mappings_meta_path,
)
from hitlist.observations import observations_cache_is_current
from hitlist.parquet_io import atomic_write_parquet

# ── observations ────────────────────────────────────────────────────────────


def _seed_observation_cache(
    tmp_path,
    monkeypatch,
    *,
    artifact_version=None,
    with_mappings=False,
    include_summaries=True,
    include_flank_summaries=True,
):
    """A registered source plus the parquets and metadata that match them."""
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    names = [
        "observations",
        "binding",
        "other_assays",
        "bulk_proteomics",
        "line_expression",
        "observation_contributors",
    ]
    if include_summaries:
        names.extend(("samples", "alleles"))
    if with_mappings and include_flank_summaries:
        names.extend(("proteomes", "primary_flanks", "host_protein_sequences"))
    for name in names:
        atomic_write_parquet(pd.DataFrame({"peptide": ["AAAAAAAAA"]}), tmp_path / f"{name}.parquet")
    source = tmp_path / "iedb.csv"
    source.write_text("source")
    paths = {"iedb": source}
    monkeypatch.setattr(builder, "_source_paths", lambda: paths)
    _meta_path().write_text(
        json.dumps(
            {
                "artifact_version": (
                    _OBSERVATIONS_ARTIFACT_VERSION if artifact_version is None else artifact_version
                ),
                "provenance": {
                    "schema_version": 1,
                    "sources": {},
                    "indexes": {},
                    "contributors": {},
                },
                "sources": builder._source_fingerprints(paths, fetch_missing_assets=False),
                "parquets": builder._parquet_fingerprints(),
                "with_mappings": with_mappings,
            }
        )
    )
    return paths


def _assert_silent(capsys):
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_observations_predicate_is_none_without_registered_sources(tmp_path, monkeypatch, capsys):
    """Validity is unknowable with no source; build_observations would raise here."""
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    monkeypatch.setattr(builder, "_source_paths", lambda: {})

    assert observations_cache_is_current() is None
    _assert_silent(capsys)


def test_observations_predicate_true_on_current_cache(tmp_path, monkeypatch, capsys):
    _seed_observation_cache(tmp_path, monkeypatch)

    assert observations_cache_is_current() is True
    _assert_silent(capsys)


def test_observations_predicate_false_on_legacy_artifact_version(tmp_path, monkeypatch, capsys):
    """The case that motivated #448: a parquet exists but predates the schema."""
    _seed_observation_cache(
        tmp_path, monkeypatch, artifact_version=_OBSERVATIONS_ARTIFACT_VERSION - 1
    )

    assert observations_cache_is_current() is False
    _assert_silent(capsys)


def test_observations_predicate_false_when_a_parquet_is_replaced(tmp_path, monkeypatch):
    _seed_observation_cache(tmp_path, monkeypatch)
    atomic_write_parquet(
        pd.DataFrame({"peptide": ["AAAAAAAAA", "CCCCCCCCC"]}), tmp_path / "observations.parquet"
    )

    assert observations_cache_is_current() is False


@pytest.mark.parametrize("missing_file", ["samples.parquet", "alleles.parquet"])
def test_observations_predicate_false_when_summary_table_missing(
    tmp_path, monkeypatch, missing_file
):
    """#999: pre-2.38.0 caches missing samples.parquet or alleles.parquet must rebuild."""
    _seed_observation_cache(tmp_path, monkeypatch)
    (tmp_path / missing_file).unlink()

    assert observations_cache_is_current() is False


@pytest.mark.parametrize(
    "missing_file",
    ["proteomes.parquet", "primary_flanks.parquet", "host_protein_sequences.parquet"],
)
def test_observations_predicate_false_when_flank_summary_missing_for_mapped_bundle(
    tmp_path, monkeypatch, missing_file
):
    """#999: mapped bundles missing any published host context table must rebuild."""
    _seed_observation_cache(tmp_path, monkeypatch, with_mappings=True)
    assert observations_cache_is_current() is True

    (tmp_path / missing_file).unlink()
    assert observations_cache_is_current() is False


def test_observations_predicate_true_without_flank_summaries_when_unmapped(tmp_path, monkeypatch):
    """#999: unmapped bundles (with_mappings=False) do not require flank summary tables."""
    _seed_observation_cache(
        tmp_path, monkeypatch, with_mappings=False, include_flank_summaries=False
    )
    assert not (tmp_path / "proteomes.parquet").exists()
    assert not (tmp_path / "primary_flanks.parquet").exists()
    assert observations_cache_is_current() is True


def test_observations_predicate_false_when_nothing_is_built(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    source = tmp_path / "iedb.csv"
    source.write_text("source")
    monkeypatch.setattr(builder, "_source_paths", lambda: {"iedb": source})

    assert observations_cache_is_current() is False
    _assert_silent(capsys)


@pytest.fixture
def curation_referencing_uncached_asset(_isolated_curation_root, monkeypatch):
    """Curation whose ``peptide_attributions`` CSV is neither packaged nor cached,
    on top of ``_isolated_curation_root`` (#474) -- this fixture only owns the
    content specific to this test: the unreachable attribution path, and
    refusing the network fetch it would otherwise trigger.
    """
    data_root = _isolated_curation_root
    (data_root / "pmid_overrides.yaml").write_text(
        "- pmid: 99999999\n"
        "  restriction_evidence: experimental\n"
        "  peptide_attributions: peptide_attributions/never_fetched_448.csv\n"
    )

    def refuse_network(filename, **_kw):
        raise AssertionError(f"tried to download {filename}")

    monkeypatch.setattr(downloads, "fetch_data_asset", refuse_network)
    return data_root


def test_observations_predicate_never_downloads(
    curation_referencing_uncached_asset, tmp_path, monkeypatch
):
    """A wheel install with an uncached attribution CSV: stale, not fetched.

    The builder's own validity check fetches the asset because a build needs
    its bytes; the predicate must reach its verdict without touching the
    network, and that verdict is the one a build would reach (fetching
    stamps a fresh mtime, so the stored fingerprint could never match).
    """
    paths = _seed_observation_cache(tmp_path, monkeypatch)
    # A real build fetched the asset and stamped its bytes; emulate that
    # metadata, since the seed helper cannot fetch either.
    asset_key = "curation:peptide_attributions/never_fetched_448.csv"
    meta = json.loads(_meta_path().read_text())
    assert meta["sources"][asset_key] == {"missing": True}
    meta["sources"][asset_key] = {
        "path": "/cache/x.csv",
        "size": 1,
        "mtime": 0.0,
        "sha256": "0" * 64,
    }
    _meta_path().write_text(json.dumps(meta))

    with pytest.raises(AssertionError, match="never_fetched_448"):
        _cache_is_valid(paths)

    assert observations_cache_is_current() is False


def test_packaged_or_cached_finds_only_local_copies(tmp_path, monkeypatch):
    packaged = tmp_path / "packaged.csv"
    packaged.write_text("x")
    assert downloads.packaged_or_cached(packaged, "packaged.csv") == packaged

    def refuse_network(filename, **_kw):
        raise AssertionError(f"tried to download {filename}")

    monkeypatch.setattr(downloads, "fetch_data_asset", refuse_network)
    assert (
        downloads.packaged_or_cached(tmp_path / "absent.csv", "absent_448_never_cached.csv") is None
    )


# ── mappings ────────────────────────────────────────────────────────────────


def _seed_mapping_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)
    for name in ("observations.parquet", "binding.parquet", "peptide_mappings.parquet"):
        (tmp_path / name).write_bytes(name.encode())
    mappings_meta_path().write_text(
        json.dumps(
            {
                "observations": _obs_fingerprint(),
                "contract": _mapping_artifact_contract(
                    release=112, use_uniprot=False, fetch_missing=True, flank=15
                ),
            }
        )
    )


def test_mappings_predicate_true_on_current_sidecar(tmp_path, monkeypatch, capsys):
    _seed_mapping_cache(tmp_path, monkeypatch)

    assert mappings_cache_is_current(flank=15) is True
    _assert_silent(capsys)


def test_mappings_predicate_false_on_contract_change(tmp_path, monkeypatch):
    _seed_mapping_cache(tmp_path, monkeypatch)

    assert mappings_cache_is_current(flank=16) is False
    assert mappings_cache_is_current(release=113, flank=15) is False


def test_mappings_predicate_false_when_observations_move(tmp_path, monkeypatch):
    """A rebuilt observations parquet orphans the sidecar even if it still exists."""
    _seed_mapping_cache(tmp_path, monkeypatch)
    (tmp_path / "observations.parquet").write_bytes(b"rebuilt with more rows")

    assert mappings_cache_is_current(flank=15) is False


def test_mappings_predicate_false_when_nothing_is_built(tmp_path, monkeypatch, capsys):
    """build_peptide_mappings raises FileNotFoundError here; the predicate answers."""
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path)

    assert mappings_cache_is_current() is False
    _assert_silent(capsys)


def test_mappings_predicate_defaults_track_the_builder():
    """The predicate answers for the build a consumer would run with no arguments."""
    predicate = inspect.signature(mappings_cache_is_current).parameters
    build = inspect.signature(build_peptide_mappings).parameters
    for name in ("release", "fetch_missing", "use_uniprot", "flank"):
        assert predicate[name].default == build[name].default, name


# ── wiring ──────────────────────────────────────────────────────────────────


def test_predicates_are_top_level_api():
    from hitlist.observations import mhc_bundle_is_current

    assert hitlist.mhc_bundle_is_current is mhc_bundle_is_current
    assert hitlist.mappings_cache_is_current is mappings_cache_is_current


# ── #1177 cross-venv / published-bundle cache currency ────────────────────────


def test_observations_predicate_true_across_venvs_when_sha256_matches(tmp_path, monkeypatch):
    """#1177: Different absolute path / mtime across venvs or wheels must not report stale."""
    _seed_observation_cache(tmp_path, monkeypatch)
    meta = json.loads(_meta_path().read_text())
    relocated = 0
    for key, val in meta["sources"].items():
        if isinstance(val, dict) and "sha256" in val:
            val["path"] = f"/other-venv/lib/python3.12/site-packages/hitlist/{key}"
            val["mtime"] = float(val.get("mtime", 0.0)) + 86_400.0
            relocated += 1
    assert relocated >= 5
    _meta_path().write_text(json.dumps(meta))

    assert observations_cache_is_current() is True


def test_observations_predicate_false_when_curation_sha256_differs(tmp_path, monkeypatch):
    """#1177: Content change (sha256 mismatch) still invalidates even with same size/mtime."""
    _seed_observation_cache(tmp_path, monkeypatch)
    meta = json.loads(_meta_path().read_text())
    meta["sources"]["curation:cell_lines.yaml"]["sha256"] = "0" * 64
    _meta_path().write_text(json.dumps(meta))

    assert observations_cache_is_current() is False


def test_observations_predicate_legacy_supplementary_csv_fallback(tmp_path, monkeypatch):
    """#1177: Legacy local meta lacking supplementary_csv sha256 falls back to provenance.sources."""
    _seed_observation_cache(tmp_path, monkeypatch)
    meta = json.loads(_meta_path().read_text())
    supp_key = next(k for k in meta["sources"] if k.startswith("supplementary_csv:"))
    supp_file = supp_key.removeprefix("supplementary_csv:")
    real_sha = meta["sources"][supp_key].pop("sha256")
    meta["sources"][supp_key]["path"] = f"/other-venv/hitlist/data/supplementary/{supp_file}"
    meta["sources"][supp_key]["mtime"] = 0.0
    meta["provenance"]["sources"][f"supplement:{supp_file}"] = {"sha256": real_sha}
    _meta_path().write_text(json.dumps(meta))

    assert observations_cache_is_current() is True


def test_observations_predicate_validates_published_ci_corpus_bundle(tmp_path, monkeypatch):
    """#1177: Downloaded release bundle without raw IEDB/CEDAR CSVs validates via curation SHA-256."""
    _seed_observation_cache(tmp_path, monkeypatch)
    # Remove registered raw IEDB/CEDAR source paths (as on a consumer/CI wheel install)
    monkeypatch.setattr(builder, "_source_paths", lambda: {})
    cur = builder._curation_fingerprints(fetch_missing_assets=False)
    curation_inputs = {
        k: {"sha256": v["sha256"], "size": v["size"]}
        for k, v in cur.items()
        if isinstance(v, dict) and "sha256" in v
    }
    files = {
        name: {"sha256": "a" * 64, "size_bytes": (tmp_path / name).stat().st_size}
        for name in (
            "observations.parquet",
            "binding.parquet",
            "other_assays.parquet",
            "bulk_proteomics.parquet",
            "line_expression.parquet",
            "observation_contributors.parquet",
            "samples.parquet",
            "alleles.parquet",
        )
    }
    published_meta = {
        "artifact_version": _OBSERVATIONS_ARTIFACT_VERSION,
        "ci_corpus_manifest_version": 2,
        "provenance": {"schema_version": 1, "contributors": {}, "indexes": {}, "sources": {}},
        "files": files,
        "curation_inputs": curation_inputs,
    }
    _meta_path().write_text(json.dumps(published_meta))

    assert observations_cache_is_current() is True

    # Mutating a curation hash makes the published bundle read as stale
    published_meta["curation_inputs"]["curation:cell_lines.yaml"]["sha256"] = "f" * 64
    _meta_path().write_text(json.dumps(published_meta))
    assert observations_cache_is_current() is False


def test_experiment_level_ms_metadata_complete_for_curated_cohorts():
    """Verify newly ingested & reconciled MS cohorts carry full experiment-level metadata."""
    from hitlist.curation import load_pmid_overrides

    ov = load_pmid_overrides()
    required = (
        "instrument",
        "fragmentation",
        "acquisition_mode",
        "prep_protocol",
        "search_engine",
        "fdr",
        "ip_antibody",
    )
    for pmid in (
        27869121,
        27841757,
        28832583,
        24616531,
        31844290,
        25576301,
        27600516,
        23481700,
        26992070,
        30084848,
        32157095,
        35239002,
    ):
        entry = ov[pmid]
        missing = [f for f in required if not entry.get(f)]
        assert not missing, f"PMID {pmid} missing experiment-level MS metadata: {missing}"


def test_packaged_or_cached_honors_openvax_data_cache_and_cold_wheel_build_1803(
    tmp_path, monkeypatch
):
    """#1803: packaged_or_cached and _source_fingerprints honor OPENVAX_DATA_CACHE
    and keep pre/post fingerprints consistent across cold wheel builds."""
    import datacache

    shared_root = tmp_path / "openvax_shared"
    platform_root = tmp_path / "platform_cache" / "hitlist"
    platform_root.mkdir(parents=True)
    missing_packaged = tmp_path / "wheel_site" / "sarkizova_2020_patient_cohort.csv.gz"
    fname = "sarkizova_2020_patient_cohort.csv.gz"

    # Seed ONLY the platform default cache first and point datacache's default subdir there.
    (platform_root / fname).write_bytes(b"platform-copy")
    real_expected_path = datacache.expected_path

    def fake_expected_path(*, filename, subdir=None, cache_root=None, **kw):
        if cache_root is not None:
            return real_expected_path(filename=filename, cache_root=cache_root, **kw)
        assert subdir == "hitlist"
        return str(platform_root / filename)

    monkeypatch.setattr(datacache, "expected_path", fake_expected_path)

    # Without OPENVAX_DATA_CACHE, platform cache is found.
    monkeypatch.delenv("OPENVAX_DATA_CACHE", raising=False)
    assert downloads.packaged_or_cached(missing_packaged, fname) == platform_root / fname

    # With OPENVAX_DATA_CACHE set, absent shared cache returns None without mkdir or fallback.
    monkeypatch.setenv("OPENVAX_DATA_CACHE", str(shared_root))
    assert downloads.packaged_or_cached(missing_packaged, fname) is None
    assert not shared_root.exists()

    # Once cached under $OPENVAX_DATA_CACHE/hitlist, packaged_or_cached resolves it cleanly.
    shared_hitlist = shared_root / "hitlist"
    shared_hitlist.mkdir(parents=True)
    shared_file = shared_hitlist / fname
    shared_file.write_bytes(b"shared-verified-copy")
    assert downloads.packaged_or_cached(missing_packaged, fname) == shared_file

    # Curation fingerprint & observations_cache_is_current() see the shared-root asset offline.
    data_root = tmp_path / "wheel_data"
    data_root.mkdir()
    (data_root / "pmid_overrides.yaml").write_text(
        "- pmid: 31844290\n"
        "  restriction_evidence: experimental\n"
        f"  peptide_attributions: peptide_attributions/{fname}\n"
    )
    (data_root / "tissue_categories.yaml").write_text("categories: {}\n")
    (data_root / "monoallelic_lines.yaml").write_text("lines: []\n")
    (data_root / "cell_lines.yaml").write_text("lines: []\n")

    from hitlist import cell_name_parser, curation, supplement

    monkeypatch.setattr(curation, "_data_path", lambda rel: str(data_root / rel))
    monkeypatch.setattr(cell_name_parser, "_registry_path", lambda: data_root / "cell_lines.yaml")
    monkeypatch.setattr(
        downloads,
        "fetch_data_asset",
        lambda name, **_kw: (_ for _ in ()).throw(AssertionError(f"unexpected fetch: {name}")),
    )

    cur_fp = builder._curation_fingerprints(fetch_missing_assets=False)
    entry_fp = cur_fp[f"curation:peptide_attributions/{fname}"]
    assert entry_fp != {"missing": True}
    assert entry_fp["path"] == str(shared_file)
    assert "sha256" in entry_fp

    # Cold wheel build: externalized supplementary CSV absent from wheel and cache.
    supp_fname = next(
        name
        for name, meta in downloads.data_assets().items()
        if not meta["bundled"] and name != fname
    )
    supp_manifest = data_root / "supplementary.yaml"
    supp_manifest.write_text(f"- pmid: 12345678\n  file: {supp_fname}\n")
    monkeypatch.setattr(supplement, "manifest_path", lambda: supp_manifest)
    monkeypatch.setattr(
        supplement,
        "load_supplementary_manifest",
        lambda: [{"pmid": 12345678, "file": supp_fname}],
    )
    monkeypatch.setattr(downloads, "_override_data_dir", tmp_path / "obs_store")
    (tmp_path / "obs_store").mkdir()
    src_file = tmp_path / "iedb.csv"
    src_file.write_text("source")
    paths = {"iedb": src_file}

    # Read-only check records missing without touching network.
    fp_ro = builder._source_fingerprints(paths, fetch_missing_assets=False)
    assert fp_ro[f"supplementary_csv:{supp_fname}"] == {"missing": True}

    # Build check (fetch_missing_assets=True) fetches into shared root before scan;
    # post-build fingerprint matches pre-build fingerprint identically.
    fetched: list[str] = []

    def fake_fetch(name, **_kw):
        fetched.append(name)
        dest = shared_hitlist / name
        if not dest.exists():
            dest.write_bytes(b"peptide\nSIINFEKL\n")
        return dest

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_fetch)
    fp_before = builder._source_fingerprints(paths, fetch_missing_assets=True)
    assert supp_fname in fetched
    assert fp_before[f"supplementary_csv:{supp_fname}"]["path"] == str(shared_hitlist / supp_fname)

    # Simulate scan_supplementary reading the cached asset, then verify post-build equality.
    assert (shared_hitlist / supp_fname).is_file()
    fp_after = builder._source_fingerprints(paths, fetch_missing_assets=True)
    assert fp_after == fp_before

    # Also test a cold-wheel build where OPENVAX_DATA_CACHE is unset (platform cache).
    monkeypatch.delenv("OPENVAX_DATA_CACHE", raising=False)
    plat_supp_before = downloads.packaged_or_cached(
        data_root / "supplementary" / supp_fname, supp_fname
    )
    assert plat_supp_before is None
    plat_fetched: list[str] = []

    def fake_platform_fetch(name, **_kw):
        plat_fetched.append(name)
        dest = platform_root / name
        if not dest.exists():
            dest.write_bytes(b"peptide\nSIINFEKL\n")
        return dest

    monkeypatch.setattr(downloads, "fetch_data_asset", fake_platform_fetch)
    plat_fp_before = builder._source_fingerprints(paths, fetch_missing_assets=True)
    assert supp_fname in plat_fetched
    plat_fp_after = builder._source_fingerprints(paths, fetch_missing_assets=True)
    assert plat_fp_after == plat_fp_before

    # Switch back to OPENVAX_DATA_CACHE and verify read-only check resolves offline and matches!
    monkeypatch.setenv("OPENVAX_DATA_CACHE", str(shared_root))
    monkeypatch.setattr(
        downloads,
        "fetch_data_asset",
        lambda name, **_kw: (_ for _ in ()).throw(AssertionError(f"unexpected fetch: {name}")),
    )
    fp_ro_after = builder._source_fingerprints(paths, fetch_missing_assets=False)
    assert fp_ro_after == fp_before
