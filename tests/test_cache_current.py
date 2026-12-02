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
