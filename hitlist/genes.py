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

"""Gene symbol / Ensembl ID resolution with HGNC synonym support.

Translates user input (a current symbol, an old/alias symbol, or an
Ensembl gene ID) into the set of identifiers that appear in the
observations table's ``gene_name`` and ``gene_id`` columns.

Usage::

    from hitlist.genes import resolve_gene_query

    spec = resolve_gene_query("MART-1")   # → {"names": {"MLANA"}, "ids": set()}
    spec = resolve_gene_query("ENSG00000120337")
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from filelock import FileLock

_HGNC_SEARCH_URL = "https://rest.genenames.org/search"
_HGNC_FETCH_URL = "https://rest.genenames.org/fetch"


def _cache_path() -> Path:
    from .downloads import data_dir

    d = data_dir() / "gene_cache"
    return (d / "hgnc_lookups.json").resolve()


def _load_cache(p: Path) -> dict:
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _record_resolution(p: Path, query: str, entry: dict) -> None:
    """Add one entry to the on-disk gene cache (locked, atomic read-modify-write).

    Same scheme as ``downloads.manifest_transaction`` (#883): an exclusive
    ``FileLock`` on a sidecar file serialises concurrent writers so entries are
    not lost, and ``os.replace`` of a temp file means readers never see a
    half-written cache.
    """
    p.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(p.with_name("." + p.name + ".lock"))):
        cache = _load_cache(p)
        cache[query] = entry
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".hgnc-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(cache, indent=2, default=str) + "\n")
            os.replace(tmp, p)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


class HGNCLookupError(RuntimeError):
    """The HGNC REST service could not be reached or returned unusable data.

    Distinct from a successful query with no matches, which is a real (cacheable) answer.
    """


def _fetch_hgnc(query: str, timeout: int = 10) -> list[dict]:
    """Search HGNC for a symbol / alias / previous symbol match.

    Returns ``[]`` only for a genuine empty result; raises :class:`HGNCLookupError`
    on transport failure (timeout, connection error, HTTP error) or malformed JSON.
    """
    q = urllib.parse.quote(query)
    url = f"{_HGNC_SEARCH_URL}/symbol:{q}+OR+alias_symbol:{q}+OR+prev_symbol:{q}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
    except (OSError, ValueError) as exc:  # URLError/HTTPError/timeout are OSError
        raise HGNCLookupError(f"HGNC lookup for {query!r} failed: {exc}") from exc
    if not isinstance(d, dict):
        raise HGNCLookupError(f"HGNC lookup for {query!r} returned unexpected JSON")
    return d.get("response", {}).get("docs", []) or []


def resolve_hgnc_symbol(query: str) -> tuple[str, ...]:
    """Return the canonical HGNC symbols matching a query (via name/alias/prev).

    Results are cached on disk under ``<data dir>/gene_cache/`` to avoid
    repeated REST calls. If HGNC cannot be reached, a ``RuntimeWarning`` is
    emitted and ``()`` is returned for that call only; failures are never cached
    (neither on disk nor in memory), so a later call retries.
    """
    if not query:
        return ()
    try:
        return _resolve_hgnc_symbol_cached(_cache_path(), query)
    except HGNCLookupError as exc:
        warnings.warn(f"{exc}; not caching, treating as no synonyms", RuntimeWarning, stacklevel=2)
        return ()


@lru_cache(maxsize=1024)
def _resolve_hgnc_symbol_cached(path: Path, query: str) -> tuple[str, ...]:
    # Raises on lookup failure; lru_cache does not memoize exceptions, so failures
    # are retried on the next call rather than remembered.
    cache = _load_cache(path)
    cached = cache.get(query)
    if cached is not None:
        return tuple(cached.get("symbols", []))

    docs = _fetch_hgnc(query)
    symbols = tuple(d["symbol"] for d in docs if d.get("symbol"))
    _record_resolution(
        path,
        query,
        {
            "symbols": list(symbols),
            "resolved_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return symbols


def _gene_sets_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "gene_sets.yaml"


@lru_cache(maxsize=1)
def _load_gene_sets() -> dict[str, dict]:
    from .curation_yaml import load_curation_yaml

    data = load_curation_yaml(_gene_sets_path()) or {}
    return data.get("gene_sets", {}) or {}


def list_gene_sets() -> list[tuple[str, str]]:
    """Available named gene sets as ``(name, description)`` pairs (sorted)."""
    sets = _load_gene_sets()
    return sorted((name, (e.get("description") or "").strip()) for name, e in sets.items())


_ENSEMBL_GENE_ID_RE = re.compile(r"^ENS(?:[A-Z]{3})?G\d+(?:\.\d+)?$")
_ONCOREF_SPECIES_ALIASES: dict[str, str] = {
    "human": "human",
    "homo sapiens": "human",
    "homo_sapiens": "human",
    "hsa": "human",
    "dog": "dog",
    "canine": "dog",
    "canis lupus familiaris": "dog",
    "canis_lupus_familiaris": "dog",
    "canis familiaris": "dog",
    "cfa": "dog",
    "mouse": "mouse",
    "murine": "mouse",
    "mus musculus": "mouse",
    "mus_musculus": "mouse",
    "mmu": "mouse",
}


def _normalize_oncoref_species(species: str) -> str:
    raw = str(species or "human").strip()
    if not raw:
        return "human"
    return _ONCOREF_SPECIES_ALIASES.get(raw.lower(), raw)


def _genes_from_provider(provider: str, *, set_name: str, species: str = "human") -> list[str]:
    """Resolve a gene set whose membership is COMPUTED by another package rather
    than listed statically — keeps a single source of truth for curated sets.

    ``oncoref`` → screened multi-species antigen catalogs from
    ``oncoref.antigens`` (``human``, ``dog``, and ``mouse``; ``CTA`` plus
    sex/origin subsets, ``CA``, and ``RA``; ``oncoref>=1.67.15``, #1274).
    OncoRef is a normal dependency, loaded only for this query; a broken
    install raises a clear, actionable error.
    """
    if provider == "oncoref":
        try:
            import oncoref
        except ImportError as e:
            raise RuntimeError(
                f"gene set {set_name!r} is sourced from the 'oncoref' package, "
                f"which could not be imported. Repair the install with:\n"
                f'    pip install --upgrade "hitlist"'
            ) from e

        antigens = getattr(oncoref, "antigens", None)
        if antigens is None and hasattr(oncoref, "__path__"):
            try:
                from oncoref import antigens as _antigens

                antigens = _antigens
            except ImportError as e:
                raise RuntimeError(
                    f"gene set {set_name!r} requires oncoref>=1.67.15 (oncoref.antigens). "
                    f'Repair the install with:\n    pip install --upgrade "hitlist"'
                ) from e

        if antigens is None or not (hasattr(antigens, "gene_ids") or hasattr(antigens, "table")):
            raise RuntimeError(
                f"gene set {set_name!r} requires oncoref>=1.67.15 (oncoref.antigens). "
                f'Repair the install with:\n    pip install --upgrade "hitlist"'
            )

        resolved_species = _normalize_oncoref_species(species)

        # Non-human species (dog, mouse) carry non-HGNC Ensembl IDs (ENSCAFG / ENSMUSG)
        # that human-only canonical_gene_symbol() does not map; read protein_group_label
        # / member_gene_ids from antigens.table() when available (#1274).
        if resolved_species != "human" and hasattr(antigens, "table"):
            table = antigens.table(set_name, species=resolved_species)
            items: set[str] = set()
            if hasattr(table, "to_dict"):
                for row in table.to_dict(orient="records"):
                    label = str(row.get("protein_group_label") or "").strip()
                    if label and label.lower() != "nan":
                        if "/" in label and not _is_ensembl_gene_id(label):
                            parts = [p.strip() for p in label.split("/") if p.strip()]
                            items.update(parts)
                        else:
                            items.add(label)
                        continue
                    cell = row.get("member_gene_ids")
                    if isinstance(cell, str):
                        text = cell.strip()
                        parsed = json.loads(text) if text.startswith("[") else [text]
                    elif isinstance(cell, (list, tuple, set)):
                        parsed = list(cell)
                    else:
                        parsed = []
                    items.update(str(v).strip() for v in parsed if str(v).strip())
            return sorted(items)

        from oncoref.gene_ids import canonical_gene_symbol

        raw_ids: list[str] = []
        if hasattr(antigens, "gene_ids"):
            raw_ids = sorted(
                str(v).strip()
                for v in antigens.gene_ids(set_name, species=resolved_species)
                if str(v).strip()
            )
        else:
            table = antigens.table(set_name, species=resolved_species)
            for cell in table.get("member_gene_ids", []):
                if isinstance(cell, str):
                    text = cell.strip()
                    parsed = json.loads(text) if text.startswith("[") else [text]
                elif isinstance(cell, (list, tuple, set)):
                    parsed = list(cell)
                else:
                    parsed = []
                raw_ids.extend(str(v).strip() for v in parsed if str(v).strip())

        symbols: set[str] = set()
        for item in raw_ids:
            if _is_ensembl_gene_id(item):
                sym = canonical_gene_symbol(item)
                if sym:
                    symbols.add(sym)
                elif resolved_species != "human":
                    symbols.add(item)
            else:
                symbols.add(item)
        return sorted(symbols)
    raise RuntimeError(f"gene set {set_name!r} has unknown provider {provider!r}")


def load_gene_set(name: str, *, species: str = "human") -> list[str]:
    """Expand a named gene set (e.g. ``"CTA"``) to its list of gene symbols/IDs.

    A set either lists ``genes:`` statically or names a ``provider:`` that
    computes membership (e.g. ``oncoref.antigens`` across ``"human"``,
    ``"dog"``, and ``"mouse"``; #1274). Case-insensitive on the set name.
    Raises ``KeyError`` (with the available names) when the set is unknown,
    so the CLI can report a clear error.
    """
    sets = _load_gene_sets()
    by_lower = {k.lower(): k for k in sets}
    key = by_lower.get(name.strip().lower())
    if key is None:
        raise KeyError(f"unknown gene set {name!r}; available: {sorted(sets)}")
    entry = sets[key]
    provider = entry.get("provider")
    if provider:
        return _genes_from_provider(provider, set_name=key, species=species)
    return list(entry.get("genes", []) or [])


def _is_ensembl_gene_id(s: str) -> bool:
    return bool(_ENSEMBL_GENE_ID_RE.match(s))


def resolve_gene_query(
    query: str,
    use_hgnc: bool = True,
) -> dict[str, set[str]]:
    """Turn a user-supplied gene string into a set of gene_name + gene_id matchers.

    Handles:
    - Ensembl gene IDs (``"ENSG00000120337"``) → added to ``ids``
    - Current HGNC symbols (``"PRAME"``) → added to ``names``
    - Previous / alias symbols (``"MART-1"`` → ``"MLANA"``) via HGNC REST

    Returns
    -------
    dict
        ``{"names": {...}, "ids": {...}}`` — rows match if their
        ``gene_name`` is in ``names`` OR ``gene_id`` is in ``ids``.
    """
    names: set[str] = set()
    ids: set[str] = set()

    if not query:
        return {"names": names, "ids": ids}

    stripped = query.strip()
    if not stripped:
        return {"names": names, "ids": ids}

    # Multiple values — comma-split
    if "," in stripped:
        for piece in stripped.split(","):
            piece = piece.strip()
            if not piece:
                continue
            sub = resolve_gene_query(piece, use_hgnc=use_hgnc)
            names |= sub["names"]
            ids |= sub["ids"]
        return {"names": names, "ids": ids}

    if _is_ensembl_gene_id(stripped):
        ids.add(stripped)
        return {"names": names, "ids": ids}

    # Always treat as a potential symbol (exact match first)
    names.add(stripped)
    names.add(stripped.upper())  # Ensembl symbols are usually uppercase

    if use_hgnc:
        synonyms = resolve_hgnc_symbol(stripped)
        for sym in synonyms:
            names.add(sym)

    return {"names": names, "ids": ids}
