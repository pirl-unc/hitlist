"""Tests for gene name/ID resolution with HGNC synonym support."""

from __future__ import annotations

import sys
import types

import pytest

from hitlist.genes import (
    _is_ensembl_gene_id,
    list_gene_sets,
    load_gene_set,
    resolve_gene_query,
)


@pytest.fixture
def fake_oncoref(monkeypatch):
    expected = ["PRAME", "MAGEA4", "CAGE1", "BRDT", *[f"CTA{i}" for i in range(201)]]
    package = types.ModuleType("oncoref")
    antigens = types.ModuleType("oncoref.antigens")
    antigens.gene_ids = lambda group, *, species="human": frozenset(expected)
    gene_ids_mod = types.ModuleType("oncoref.gene_ids")
    gene_ids_mod.canonical_gene_symbol = lambda gid: gid
    package.antigens = antigens
    package.gene_ids = gene_ids_mod
    monkeypatch.setitem(sys.modules, "oncoref", package)
    monkeypatch.setitem(sys.modules, "oncoref.antigens", antigens)
    monkeypatch.setitem(sys.modules, "oncoref.gene_ids", gene_ids_mod)
    return expected


def test_load_gene_set_cta_sourced_from_oncoref(fake_oncoref):
    """The CTA set delegates to oncoref.antigens — a single source of truth,
    not a hand-maintained duplicate (#1274)."""
    genes = load_gene_set("CTA")
    assert set(genes) == set(fake_oncoref)
    assert genes == sorted(fake_oncoref)
    for expected in ("PRAME", "MAGEA4", "CAGE1", "BRDT"):
        assert expected in genes
    assert len(genes) == len(set(genes))


def test_load_gene_set_is_case_insensitive(fake_oncoref):
    assert load_gene_set("cta") == load_gene_set("CTA")


def test_load_gene_set_broken_provider_install_is_actionable(monkeypatch):
    from hitlist.genes import _genes_from_provider

    monkeypatch.delitem(sys.modules, "oncoref", raising=False)
    monkeypatch.delitem(sys.modules, "oncoref.antigens", raising=False)
    real_import = __import__

    def import_without_oncoref(name, *args, **kwargs):
        if name == "oncoref":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_oncoref)

    with pytest.raises(
        RuntimeError,
        match=r'pip install --upgrade "hitlist"',
    ):
        _genes_from_provider("oncoref", set_name="CTA")


def test_load_gene_set_missing_antigens_module_raises_clear_error(monkeypatch):
    from hitlist.genes import _genes_from_provider

    package = types.ModuleType("oncoref")
    monkeypatch.setitem(sys.modules, "oncoref", package)
    monkeypatch.delitem(sys.modules, "oncoref.antigens", raising=False)
    with pytest.raises(RuntimeError, match=r"oncoref>=1\.67\.15"):
        _genes_from_provider("oncoref", set_name="CTA")


def test_load_gene_set_unknown_raises():
    with pytest.raises(KeyError, match="unknown gene set"):
        load_gene_set("NOPE")


def test_unknown_provider_raises():
    from hitlist.genes import _genes_from_provider

    with pytest.raises(RuntimeError, match="unknown provider"):
        _genes_from_provider("not_a_real_provider", set_name="X")


def test_list_gene_sets_includes_cta_and_oncoref_subsets():
    sets = dict(list_gene_sets())
    for name in (
        "CTA",
        "CTA-M",
        "CTA-F",
        "CTA-MF",
        "CTA-P",
        "CTA-G",
        "CTA-Pl",
        "CTA-Dev",
        "CA",
        "RA",
    ):
        assert name in sets
    assert "cancer-testis" in sets["CTA"].lower()


def test_ensembl_id_detection():
    assert _is_ensembl_gene_id("ENSG00000120337")
    assert _is_ensembl_gene_id("ENSG00000120337.15")  # versioned
    assert _is_ensembl_gene_id("ENSCAFG00000012345")  # dog
    assert _is_ensembl_gene_id("ENSMUSG00000012345.4")  # mouse
    assert not _is_ensembl_gene_id("PRAME")
    assert not _is_ensembl_gene_id("")
    assert not _is_ensembl_gene_id("ENSG")


def test_resolve_gene_query_symbol():
    """A current symbol should land in the 'names' set."""
    spec = resolve_gene_query("PRAME", use_hgnc=False)
    assert "PRAME" in spec["names"]
    assert not spec["ids"]


def test_resolve_gene_query_ensembl_id():
    """Ensembl IDs go to 'ids', not 'names'."""
    spec = resolve_gene_query("ENSG00000185686", use_hgnc=False)
    assert spec["ids"] == {"ENSG00000185686"}
    assert not spec["names"]


def test_resolve_gene_query_comma_list():
    """Comma-separated input yields multiple resolutions."""
    spec = resolve_gene_query("PRAME,MAGEA1,ENSG00000120337", use_hgnc=False)
    assert "PRAME" in spec["names"]
    assert "MAGEA1" in spec["names"]
    assert "ENSG00000120337" in spec["ids"]


def test_resolve_gene_query_uses_hgnc_synonyms(monkeypatch):
    """HGNC fallback should resolve aliases like 'MART-1' → 'MLANA'."""
    from hitlist import genes

    # Clear the lru_cache from prior tests and force a fresh cache on disk
    genes._resolve_hgnc_symbol_cached.cache_clear()

    def fake_fetch(query, timeout=10):
        return [{"symbol": "MLANA"}] if query == "MART-1" else []

    monkeypatch.setattr(genes, "_fetch_hgnc", fake_fetch)
    monkeypatch.setattr(genes, "_load_cache", lambda path: {})
    monkeypatch.setattr(genes, "_record_resolution", lambda path, q, e: None)

    spec = resolve_gene_query("MART-1")
    assert "MLANA" in spec["names"]


def test_resolve_gene_query_empty():
    assert resolve_gene_query("") == {"names": set(), "ids": set()}
    assert resolve_gene_query("  ") == {"names": set(), "ids": set()}


def test_load_gene_set_cta_prefers_oncoref_antigens_without_deprecation(monkeypatch):
    """#1131: oncoref>=1.66 exposes oncoref.antigens; load_gene_set('CTA') resolves
    symbols from antigens.gene_ids without importing deprecated oncoref.cta."""
    package = types.ModuleType("oncoref")
    antigens = types.ModuleType("oncoref.antigens")
    antigens.gene_ids = lambda group, *, species="human": frozenset(
        {"ENSG00000185686", "ENSG00000147381", "CTAG1B"}
    )
    gene_ids_mod = types.ModuleType("oncoref.gene_ids")
    gene_ids_mod.canonical_gene_symbol = lambda gid: {
        "ENSG00000185686": "PRAME",
        "ENSG00000147381": "MAGEA4",
    }.get(gid)
    package.antigens = antigens
    package.gene_ids = gene_ids_mod
    monkeypatch.setitem(sys.modules, "oncoref", package)
    monkeypatch.setitem(sys.modules, "oncoref.antigens", antigens)
    monkeypatch.setitem(sys.modules, "oncoref.gene_ids", gene_ids_mod)

    assert load_gene_set("CTA") == ["CTAG1B", "MAGEA4", "PRAME"]


def test_cta_provider_matches_real_oncoref_default_panel():
    import warnings

    from oncoref import antigens
    from oncoref.gene_ids import canonical_gene_symbol

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        actual = load_gene_set("CTA")
    oncoref_deprecations = [w for w in caught if "oncoref" in str(w.message)]
    assert not oncoref_deprecations

    expected = sorted(
        {
            sym
            for gid in antigens.gene_ids("CTA", species="human")
            if (sym := canonical_gene_symbol(gid))
        }
    )
    assert expected
    assert actual == expected
    assert {"PRAME", "MAGEA4", "CTAG1B"} <= set(actual)


@pytest.mark.parametrize(
    ("species_input", "canonical_species"),
    [
        ("dog", "dog"),
        ("Canis lupus familiaris", "dog"),
        ("mouse", "mouse"),
        ("Mus musculus", "mouse"),
    ],
)
def test_load_gene_set_multispecies_dog_and_mouse(species_input, canonical_species):
    """#1274: load_gene_set supports dog and mouse screened catalogs via oncoref.antigens."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        genes = load_gene_set("CTA", species=species_input)
        male_genes = load_gene_set("CTA-M", species=species_input)
    oncoref_deprecations = [w for w in caught if "oncoref" in str(w.message)]
    assert not oncoref_deprecations
    assert len(genes) > 0
    assert len(male_genes) > 0
    assert genes == sorted(set(genes))
    if canonical_species == "dog":
        assert len(genes) >= 100
    else:
        assert len(genes) >= 190


@pytest.mark.parametrize(
    "set_name",
    ["CTA", "CTA-M", "CTA-F", "CTA-MF", "CTA-P", "CTA-G", "CTA-Pl", "CTA-Dev", "CA", "RA"],
)
def test_all_oncoref_antigen_gene_sets_resolve_without_deprecation(set_name):
    import warnings

    from oncoref import antigens

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        genes = load_gene_set(set_name, species="human")
    oncoref_deprecations = [w for w in caught if "oncoref" in str(w.message)]
    assert not oncoref_deprecations
    expected_ids = antigens.gene_ids(set_name, species="human")
    assert bool(genes) == bool(expected_ids)
    if set_name == "CTA-Pl":
        assert len(load_gene_set("CTA-Pl", species="mouse")) > 0


def test_pmhc_cli_forwards_species_to_gene_set(monkeypatch):
    """#1274: hitlist pmhc --species dog --gene-set CTA resolves dog CTAs."""
    import argparse

    import pandas as pd

    from hitlist import cli_pmhc, genes, pmhc_query

    captured: dict = {}

    def fake_load_gene_set(name, *, species="human"):
        captured["name"] = name
        captured["species"] = species
        return ["MAGEA4"]

    monkeypatch.setattr(genes, "load_gene_set", fake_load_gene_set)
    monkeypatch.setattr(pmhc_query, "gene_distribution", lambda **kwargs: pd.DataFrame())
    monkeypatch.setattr(pmhc_query, "format_gene_table", lambda df: "")
    args = argparse.Namespace(
        list_gene_sets=False,
        mhc_allele=[],
        sample=[],
        samples=None,
        species="Canis lupus familiaris",
        source_species=None,
        host_species=None,
        source_context=None,
        protein=[],
        gene_set="CTA",
        by_gene=True,
        format="table",
        output=None,
    )
    cli_pmhc._pmhc(args)
    assert captured == {"name": "CTA", "species": "dog"}


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *args):
        return self._payload


def _isolated_cache(monkeypatch):
    from hitlist import genes

    genes._resolve_hgnc_symbol_cached.cache_clear()
    store: dict = {}
    saves: list = []
    monkeypatch.setattr(genes, "_load_cache", lambda path: dict(store))

    def record(path, query, entry):
        saves.append({query: entry})
        store[query] = entry

    monkeypatch.setattr(genes, "_record_resolution", record)
    return genes, store, saves


def test_hgnc_failure_not_cached_and_later_success_resolves(monkeypatch):
    import urllib.error

    genes, store, saves = _isolated_cache(monkeypatch)

    def boom(req, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(genes.urllib.request, "urlopen", boom)
    with pytest.warns(RuntimeWarning, match="HGNC lookup"):
        assert genes.resolve_hgnc_symbol("MART-1") == ()
    assert saves == [] and store == {}

    payload = b'{"response": {"docs": [{"symbol": "MLANA"}]}}'
    monkeypatch.setattr(
        genes.urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse(payload)
    )
    assert genes.resolve_hgnc_symbol("MART-1") == ("MLANA",)
    assert store["MART-1"]["symbols"] == ["MLANA"]


def test_hgnc_bad_json_is_failure_not_cached(monkeypatch):
    genes, _store, saves = _isolated_cache(monkeypatch)
    monkeypatch.setattr(
        genes.urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse(b"<html>")
    )
    with pytest.warns(RuntimeWarning):
        assert genes.resolve_hgnc_symbol("FOO") == ()
    assert saves == []


def test_hgnc_true_empty_result_is_cached(monkeypatch):
    genes, store, _saves = _isolated_cache(monkeypatch)
    monkeypatch.setattr(
        genes.urllib.request,
        "urlopen",
        lambda req, timeout=None: _FakeResponse(b'{"response": {"docs": []}}'),
    )
    assert genes.resolve_hgnc_symbol("NOSUCHGENE") == ()
    assert store["NOSUCHGENE"]["symbols"] == []


@pytest.mark.parametrize("use_env", [False, True])
def test_hgnc_lookup_is_scoped_to_data_dir(tmp_path, monkeypatch, use_env):
    from hitlist import downloads, genes

    monkeypatch.setattr(downloads, "_override_data_dir", None)
    monkeypatch.setattr(genes, "_fetch_hgnc", pytest.fail)
    for root, symbols in [("a", ["FIRST"]), ("b", [])]:
        path = tmp_path / root / "gene_cache" / "hgnc_lookups.json"
        genes._record_resolution(path, "alias", {"symbols": symbols})
    for root, expected in [("a", ("FIRST",)), ("b", ()), ("a", ("FIRST",))]:
        if use_env:
            monkeypatch.setenv("HITLIST_DATA_DIR", str(tmp_path / root))
        else:
            downloads.set_data_dir(tmp_path / root)
        assert genes.resolve_hgnc_symbol("alias") == expected
