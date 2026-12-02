"""Bulk (non-MHC) proteomics detectability indices.

All data in this module is **shotgun / whole-cell MS**, not MHC-ligand
immunopeptidomics. It lives alongside ``observations.parquet`` (MS
elution) and ``binding.parquet`` (in-vitro binding) as a third,
strictly non-MHC table so downstream consumers can use it as a
detectability prior without ever conflating it with immunopeptidomics
data.

Data flow:

- **Source CSVs + metadata** ship inside the package under
  ``hitlist/data/bulk_proteomics/`` (always readable, no build needed).
- **``bulk_proteomics.parquet``** is written by
  :func:`hitlist.builder.build_bulk_proteomics` into the data directory as
  a long-form table with both protein- and peptide-level rows plus
  per-source acquisition metadata (instrument, digest, fragmentation,
  quantification, …) denormalized onto every row. The acquisition
  column names are harmonized with the per-sample schema used by
  ``observations.parquet`` so the same columns can be extracted from
  either index for joint MS-bias modeling.

Three loaders, each with its own granularity:

- ``load_bulk_proteomics`` — protein-level abundance per cell line.
  Union of CCLE (Nusinow et al. 2020, PMID 31978347; TMT-normalized)
  and Bekker-Jensen (PMID 28601559; label-free sum-of-intensities).
  Use the ``source=`` filter to pick one.

- ``load_bulk_peptides`` — peptide-level detection per cell line
  (Bekker-Jensen et al. 2017). Good for "within this protein, which
  tryptic peptides are ever observable by MS?" (the intra-protein
  detectability bias model).

- ``load_bulk_sources`` — per-source metadata (instrument, digest,
  fractionation, quantification method, cell lines covered). Consult
  before using intensity/abundance values across sources — CCLE is
  TMT-normalized, Bekker-Jensen is label-free; their numbers are not
  directly comparable.

Loaders prefer the built parquet (fast, with full acquisition metadata
columns) and fall back to the packaged CSVs when it has not been built.
"""

from __future__ import annotations

import copy
import csv
import math
import re
import warnings
from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import pandas as pd
from pyarrow.lib import ArrowInvalid

from .curation_yaml import load_curation_yaml
from .dataset import dataset_path, dataset_snapshot

_DATA_MODULE = "hitlist.data.bulk_proteomics"
_NONHUMAN_CATALOG_FILENAME = "nonhuman_sources.yaml"
_SAFE_COMPONENT_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_UNIPROT_ACC_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$"
)
_ENSEMBL_PROT_RE = re.compile(r"^ENS[A-Z]{0,6}P\d+(?:\.\d+)?$")
_CONTAM_OR_DECOY_PREFIXES = ("DECOY_", "CONTAM_", "REV_", "SHUFFLE_", "RAND_")


def bulk_proteomics_path() -> Path:
    """Path to the built ``bulk_proteomics.parquet`` in ``data_dir()``."""
    from .downloads import data_dir

    return dataset_path("bulk_proteomics.parquet", root=data_dir())


def is_bulk_proteomics_built() -> bool:
    """Check whether the bulk proteomics parquet has been built."""
    return bulk_proteomics_path().exists()


def _bulk_data_path(filename: str) -> str:
    """Resolve a bulk-proteomics CSV: the packaged copy if present (source /
    editable install), else fetch the externalized copy via datacache (#303)."""
    from .downloads import packaged_or_fetched

    return str(packaged_or_fetched(files(_DATA_MODULE) / filename, filename))


@lru_cache(maxsize=1)
def _load_ccle() -> pd.DataFrame:
    df = pd.read_csv(_bulk_data_path("ccle_nusinow_2020.csv.gz"), compression="gzip")
    df["source"] = "CCLE_Nusinow_2020"
    if "species" not in df.columns:
        df["species"] = "Homo sapiens"
    return _normalize_bulk_species(df)


@lru_cache(maxsize=1)
def _load_bj_protein() -> pd.DataFrame:
    df = pd.read_csv(
        _bulk_data_path("bekker_jensen_2017_protein_abundance.csv.gz"), compression="gzip"
    )
    if "species" not in df.columns:
        df["species"] = "Homo sapiens"
    return _curate_bj_metadata(df)


@lru_cache(maxsize=1)
def _load_bj() -> pd.DataFrame:
    df = pd.read_csv(_bulk_data_path("bekker_jensen_2017_peptides.csv.gz"), compression="gzip")
    if "species" not in df.columns:
        df["species"] = "Homo sapiens"
    return _curate_bj_metadata(df)


def _correct_bj_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Correct the unrelated historical PMID while preserving its reported value."""
    if "source" not in df or "reference" not in df:
        return df
    selected = df["source"].eq("Bekker-Jensen_2017")
    if not selected.any():
        return df
    df = df.copy()
    if "reported_reference" not in df:
        df["reported_reference"] = df["reference"].astype("string")
    df["reference"] = df["reference"].astype("string")
    df.loc[selected, "reference"] = "PMID:28601559"
    if "pmid" in df:
        df["pmid"] = df["pmid"].astype("Int64")
        df.loc[selected, "pmid"] = 28601559
    return df


def _normalize_bulk_species(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize ``species`` to scientific binomials and attach ``species_taxon_id`` (#1034)."""
    from .curation import canonical_binomial_species, canonical_species_taxon_id

    out = df
    if "species" in out.columns:
        raw_vals = out["species"].astype("string").fillna("")
        unique_raw = raw_vals.unique().tolist()
        canon_map = {v: canonical_binomial_species(v) for v in unique_raw}
        if any(canon_map[v] != v for v in unique_raw) or "species_taxon_id" not in out.columns:
            out = out.copy()
            canon = raw_vals.map(canon_map)
            out["species"] = canon.astype(object)
            tax_map = {v: canonical_species_taxon_id(v) for v in set(canon_map.values())}
            out["species_taxon_id"] = pd.Series(canon.map(tax_map), index=out.index, dtype="Int64")
    return out


def _curate_bj_metadata(df: pd.DataFrame) -> pd.DataFrame:
    from .bulk_fractionation import curate_fractionation_ph

    return _normalize_bulk_species(curate_fractionation_ph(_correct_bj_reference(df)))


@lru_cache(maxsize=1)
def _load_sources_yaml() -> list[dict]:
    from .curation import canonical_binomial_species, canonical_species_taxon_id

    data = load_curation_yaml(files(_DATA_MODULE) / "sources.yaml")
    out = []
    for entry in data.get("sources", []):
        row = dict(entry)
        sp = canonical_binomial_species(row.get("species"))
        row["species"] = sp
        row["species_taxon_id"] = canonical_species_taxon_id(sp)
        out.append(row)
    return out


def _source_defaults(source_id: str) -> dict:
    """Source-level metadata defaults for a given source_id.

    Used by the CSV-fallback path in :func:`load_bulk_proteomics` when
    ``hitlist build observations`` hasn't been run and the CSVs don't carry all
    the axes the parquet would have. Mirrors the stamping the builder
    does in :func:`hitlist.builder.build_bulk_proteomics`.
    """
    for s in _load_sources_yaml():
        if s.get("source_id") == source_id:
            return dict(s)
    return {}


@lru_cache(maxsize=2)
def _read_parquet_cached(path_str: str, mtime_ns: int, size: int) -> pd.DataFrame:
    """Read + memoize a parquet keyed on its file signature.

    Every ``load_bulk_peptides`` / ``load_bulk_proteomics`` call previously
    re-read the full ``bulk_proteomics.parquet`` from disk; a suite that
    calls the loaders dozens of times (and ``deploy.sh --all``) paid that
    I/O each time.  Keying on ``(path, mtime_ns, size)`` makes repeated
    reads within a process free while a rebuild (atomic temp+rename → fresh
    mtime) busts the cache automatically.  The public loaders all ``.copy()``
    the returned frame before filtering, so sharing the cached object is
    safe.
    """
    return _curate_bj_metadata(pd.read_parquet(path_str))


def _load_parquet_or_none() -> pd.DataFrame | None:
    """Return the built parquet if readable, else None.

    The packaged CSV/YAML sources are the canonical fallback, so a stale
    or truncated ``bulk_proteomics.parquet`` should not crash the public
    loaders. Warn and fall back instead.
    """
    p = bulk_proteomics_path()
    if not p.exists():
        return None
    try:
        st = p.stat()
        return _read_parquet_cached(str(p), st.st_mtime_ns, st.st_size)
    except (ArrowInvalid, OSError, ValueError) as exc:
        warnings.warn(
            f"Failed to read built bulk proteomics parquet at {p}; "
            f"falling back to packaged sources. {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _normalize_species_filters(
    species: str | int | Iterable[str | int],
) -> tuple[set[str], set[int]]:
    """Resolve user-supplied species filters (binomials, aliases, or NCBI TaxIDs)."""
    from .curation import canonical_binomial_species, canonical_species_taxon_id

    if isinstance(species, (str, int)):
        items = [species]
    else:
        items = list(species)
    names: set[str] = set()
    taxids: set[int] = set()
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            taxids.add(item)
            continue
        raw = str(item or "").strip()
        if not raw:
            continue
        if raw.isdigit():
            taxids.add(int(raw))
            continue
        canon = canonical_binomial_species(raw)
        if canon:
            names.add(canon.casefold())
            tid = canonical_species_taxon_id(canon)
            if tid is not None:
                taxids.add(int(tid))
        else:
            names.add(raw.casefold())
    return names, taxids


def _apply_species_filter(df: pd.DataFrame, species) -> pd.DataFrame:
    """Filter bulk proteomics rows by canonical species binomial, alias, or NCBI TaxID (#1034)."""
    if species is None:
        return df
    names, taxids = _normalize_species_filters(species)
    if not names and not taxids:
        return df.iloc[:0]
    mask = pd.Series(False, index=df.index, dtype=bool)
    if "species" in df.columns and names:
        mask |= df["species"].astype("string").fillna("").str.casefold().isin(names)
    if "species_taxon_id" in df.columns and taxids:
        mask |= pd.to_numeric(df["species_taxon_id"], errors="coerce").isin(taxids)
    return df[mask]


def _apply_source_filter(df: pd.DataFrame, source) -> pd.DataFrame:
    if source is None or "source" not in df.columns:
        return df
    if isinstance(source, str):
        return df[df["source"] == source]
    return df[df["source"].isin(list(source))]


def _apply_cell_line_filter(df: pd.DataFrame, cell_line) -> pd.DataFrame:
    if cell_line is None:
        return df
    if isinstance(cell_line, str):
        cell_line = [cell_line]
    wanted = {c.casefold() for c in cell_line}
    return df[df["cell_line_name"].str.casefold().isin(wanted)]


def _apply_gene_filter(df: pd.DataFrame, gene_name) -> pd.DataFrame:
    if gene_name is None:
        return df
    if isinstance(gene_name, str):
        gene_name = [gene_name]
    return df[df["gene_symbol"].isin(list(gene_name))]


def _apply_uniprot_filter(df: pd.DataFrame, uniprot_acc) -> pd.DataFrame:
    if uniprot_acc is None:
        return df
    if isinstance(uniprot_acc, str):
        uniprot_acc = [uniprot_acc]
    return df[df["uniprot_acc"].isin(list(uniprot_acc))]


def _apply_enzyme_filter(df: pd.DataFrame, digestion_enzyme) -> pd.DataFrame:
    if digestion_enzyme is None or "digestion_enzyme" not in df.columns:
        return df
    if isinstance(digestion_enzyme, str):
        digestion_enzyme = [digestion_enzyme]
    return df[df["digestion_enzyme"].isin(list(digestion_enzyme))]


def _apply_fractions_filter(df: pd.DataFrame, n_fractions_in_run) -> pd.DataFrame:
    if n_fractions_in_run is None or "n_fractions_in_run" not in df.columns:
        return df
    if isinstance(n_fractions_in_run, int):
        n_fractions_in_run = [n_fractions_in_run]
    return df[df["n_fractions_in_run"].isin(list(n_fractions_in_run))]


def _apply_ph_filter(df: pd.DataFrame, fractionation_ph) -> pd.DataFrame:
    if fractionation_ph is None or "fractionation_ph" not in df.columns:
        return df
    if isinstance(fractionation_ph, (int, float)):
        wanted = [float(fractionation_ph)]
    else:
        wanted = [float(v) for v in fractionation_ph]
    return df[df["fractionation_ph"].isin(wanted)]


def _apply_length_bounds(
    df: pd.DataFrame, length_min: int | None, length_max: int | None
) -> pd.DataFrame:
    """Filter peptide rows by inclusive [length_min, length_max] bounds.

    Silently passes through rows that lack a ``length`` column (protein
    rows — peptide-only axis). The ``length`` column is ``Int64`` nullable
    in the parquet; ``.between`` handles NA cleanly by excluding NaNs.
    """
    if length_min is None and length_max is None:
        return df
    if "length" not in df.columns:
        return df
    lo = length_min if length_min is not None else -1
    hi = length_max if length_max is not None else 10**9
    return df[df["length"].between(lo, hi)]


def _add_n_replicates_possible(df: pd.DataFrame) -> pd.DataFrame:
    """Project reviewed experiment totals and nullable per-peptide counts (#699)."""
    from .bulk_replicates import curate_replicate_counts

    return curate_replicate_counts(df)


def _apply_reproducibility_filter(
    df: pd.DataFrame, min_reproducibility: float | None
) -> pd.DataFrame:
    """Keep only qualified experiment fractions meeting a finite [0, 1] cutoff."""
    import math

    if min_reproducibility is None:
        return df
    if not math.isfinite(min_reproducibility) or not 0 <= min_reproducibility <= 1:
        raise ValueError("min_reproducibility must be finite and between 0 and 1")
    if "reproducibility_fraction" not in df:
        return df.iloc[:0]
    return df[df.reproducibility_fraction.ge(min_reproducibility).fillna(False)]


def _apply_percentile_bounds(
    df: pd.DataFrame,
    percentile_min: float | None,
    percentile_max: float | None,
) -> pd.DataFrame:
    """Filter protein rows by inclusive [percentile_min, percentile_max]."""
    if percentile_min is None and percentile_max is None:
        return df
    if "abundance_percentile" not in df.columns:
        return df
    lo = percentile_min if percentile_min is not None else 0.0
    hi = percentile_max if percentile_max is not None else 1.0
    col = df["abundance_percentile"]
    # Explicit notna guard — peptide-level rows carry NaN here and should
    # be excluded whenever a bound is provided (the question "top 10%
    # abundant" is only meaningful on protein rows).
    return df[col.between(lo, hi) & col.notna()]


# ``enrichment`` filter is slightly special: we accept a sentinel
# "__default__" string so the loader defaults can pass through "match
# only the non-enriched rows" semantics even when the caller explicitly
# passes ``enrichment=None`` to mean "don't filter" (both populations).
_ENRICHMENT_DEFAULT = "__default__"


def _apply_enrichment_filter(df: pd.DataFrame, enrichment) -> pd.DataFrame:
    if enrichment is None or "enrichment" not in df.columns:
        return df
    return df[df["enrichment"] == enrichment]


@dataset_snapshot()
def load_bulk_proteomics(
    cell_line: str | Iterable[str] | None = None,
    gene_name: str | Iterable[str] | None = None,
    source: str | Iterable[str] | None = None,
    digestion_enzyme: str | Iterable[str] | None = None,
    n_fractions_in_run: int | Iterable[int] | None = None,
    enrichment: str | None = _ENRICHMENT_DEFAULT,
    fractionation_ph: float | Iterable[float] | None = None,
    abundance_percentile_min: float | None = None,
    abundance_percentile_max: float | None = None,
    species: str | int | Iterable[str | int] | None = None,
) -> pd.DataFrame:
    """Protein-level bulk proteomics abundance (shotgun MS, NOT MHC ligands).

    Union of CCLE and Bekker-Jensen protein-level abundance. The two
    sources use different quantification schemes — CCLE is TMT log2-
    normalized relative to the CCLE panel median; Bekker-Jensen is
    label-free log2 sum-of-peptide-intensity. **Intensity values are
    not directly comparable across sources.** Use ``abundance_percentile``
    (rank within cell line) for cross-source comparisons, or filter to
    a single source with ``source=``. See ``load_bulk_sources()`` for
    full per-source metadata.

    Parameters
    ----------
    cell_line
        Filter to a single cell line (e.g. ``"MDA-MB-231"``) or iterable
        of cell lines. Matched case-insensitively.
    gene_name
        Filter to one or more HGNC gene symbols (exact match).
    source
        Restrict to one source (``"CCLE_Nusinow_2020"`` or
        ``"Bekker-Jensen_2017"``). ``None`` returns the union.
    digestion_enzyme
        Filter Bekker-Jensen rows to one or more digestion enzymes
        (exact match against ``digestion_enzyme`` column — canonical
        values: ``"Trypsin/P (cleaves K/R except before P)"``,
        ``"Chymotrypsin"``, ``"GluC"``, ``"LysC"``). CCLE rows are
        unaffected (all CCLE is tryptic).
    n_fractions_in_run
        Filter Bekker-Jensen rows to one or more fractionation depths
        (integer in ``{12, 14, 39, 46, 50, 70}`` — authoritative values
        discovered in PXD004452). CCLE rows are unaffected.
    enrichment
        Filter Bekker-Jensen rows by enrichment: ``"none"`` (baseline,
        default), ``"TiO2"`` (phosphopeptide enrichment), or ``None``
        for both. **Defaults to ``"none"``** so baseline detectability
        queries do not mix in phospho-biased TiO2 rows; callers opt
        into TiO2 explicitly. CCLE is not phospho-enriched so the
        filter is a no-op there.
    fractionation_ph
        Filter by reviewed fractionation pH, retaining its source basis.
        Bekker-Jensen ordinary 39/46/70-fraction arms use reported buffer
        pH 8; named phosphopeptide arms retain their label-derived 8/10
        values, and unresolved protocols are null. CCLE's separately
        sourced pH 10 is unchanged. A float or iterable excludes unknowns;
        ``None`` retains all rows. See ``fractionation_ph_basis/reference``
        and the preserved ``legacy_fractionation_ph`` annotations.
    abundance_percentile_min, abundance_percentile_max
        Inclusive bounds (0.0 to 1.0) on within-arm abundance rank. Useful
        for training-set construction: ``abundance_percentile_min=0.9``
        returns only the top decile most-abundant proteins for each
        (cell_line, enzyme, fractions, enrichment, pH) arm. Excludes
        rows with NaN percentile.

    Returns
    -------
    DataFrame with columns: evidence_kind, granularity, cell_line_name,
    gene_symbol, uniprot_acc, abundance_percentile (0-1 within arm for
    Bekker-Jensen; within cell_line for CCLE), acquisition metadata
    (instrument, fragmentation, labeling, ...), and bulk-specific prep
    fields (digestion, digestion_enzyme, fractionation, n_fractions,
    n_fractions_in_run, enrichment, ...). When the parquet is built,
    columns match :func:`hitlist.export.generate_ms_samples_table` for
    the acquisition fields so the same schema works across indexes.
    """
    # Resolve the enrichment default. "__default__" means "filter to
    # non-enriched rows" (the baseline detectability prior); explicit
    # None means "don't filter" (both populations).
    if enrichment == _ENRICHMENT_DEFAULT:
        enrichment = "none"

    parquet = _load_parquet_or_none()
    if parquet is not None:
        df = parquet[parquet["granularity"] == "protein"].copy()
    else:
        ccle = _load_ccle().copy()
        ccle["abundance_percentile"] = ccle.groupby("cell_line")["abundance_log2_normalized"].rank(
            pct=True
        )
        # CCLE CSV doesn't carry the Fig 1b row-level axes — stamp
        # fractionation_ph from the source-level default in sources.yaml
        # so the column is populated even on the CSV-fallback path
        # (no ``hitlist build observations`` required). Mirror the builder's
        # source-level stamping.
        ccle_src = _source_defaults("CCLE_Nusinow_2020")
        if "fractionation_ph" not in ccle.columns:
            ccle["fractionation_ph"] = ccle_src.get("fractionation_ph")
        bj = _load_bj_protein().copy()
        from .parquet_io import concat_non_empty

        # Same deprecation as the line-expression build: an empty or
        # all-NA frame must not drive result dtypes.  Either side can be
        # empty on the CSV-fallback path.
        df = concat_non_empty([ccle, bj], set(ccle.columns) | set(bj.columns))
        df = df.rename(columns={"cell_line": "cell_line_name"})

    df = _apply_source_filter(df, source)
    df = _apply_species_filter(df, species)
    df = _apply_cell_line_filter(df, cell_line)
    df = _apply_gene_filter(df, gene_name)
    df = _apply_enzyme_filter(df, digestion_enzyme)
    df = _apply_fractions_filter(df, n_fractions_in_run)
    df = _apply_ph_filter(df, fractionation_ph)
    df = _apply_percentile_bounds(df, abundance_percentile_min, abundance_percentile_max)
    # For CCLE rows, the `enrichment` column will not be set (or will
    # be empty/NA) — we only apply the enrichment filter to rows that
    # have a populated value, so CCLE passes through untouched.
    if enrichment is not None and "enrichment" in df.columns:
        has_enrich = df["enrichment"].notna() & (df["enrichment"] != "")
        keep_enrich = has_enrich & (df["enrichment"] == enrichment)
        keep_no_enrich = ~has_enrich
        df = df[keep_enrich | keep_no_enrich]
    return df.reset_index(drop=True)


def load_bulk_sources(
    *,
    include_canine: bool = False,
    include_nonhuman: bool = False,
    species: str | int | Iterable[str | int] | None = None,
) -> list[dict]:
    """Per-source metadata for the bulk proteomics indices.

    By default, returns the packaged human cell-line sources (``CCLE_Nusinow_2020``
    and ``Bekker-Jensen_2017``) with keys: ``source_id``, ``reference``,
    ``pmid``, ``study_label``, ``species``, ``species_taxon_id``, ``title``,
    ``granularity``, ``digestion``, ``digestion_enzyme``, ``instrument``,
    ``fragmentation``, ``acquisition_mode``, ``labeling``, ``fractionation``,
    ``n_fractions``, ``quantification``, ``search_engine``, ``fdr``,
    ``cell_lines_covered``, ``note``.

    With ``include_nonhuman=True``, appends the curated non-human vertebrate
    whole-proteome shotgun MS catalog (PeptideAtlas builds and PaxDb 5.0
    integrated proteomes across ``Mus musculus``, ``Rattus norvegicus``,
    ``Bos taurus``, ``Gallus gallus``, ``Canis lupus familiaris``, ``Sus scrofa``,
    and ``Equus caballus`` — see :func:`load_nonhuman_bulk_catalog`).

    With ``include_canine=True``, appends the checked SQLite canine bulk records
    from :func:`hitlist.canine_bulk.canine_bulk_catalog`.

    Optional ``species`` filters the returned source list by canonical binomial,
    common alias (e.g. ``"mouse"``), or NCBI TaxID (e.g. ``10090``).
    """
    sources = [dict(s) for s in _load_sources_yaml()]
    if include_nonhuman:
        sources.extend(load_nonhuman_bulk_catalog())
    if include_canine:
        from .canine_bulk import canine_bulk_catalog

        sources.extend(
            {"source_id": key, **value} for key, value in canine_bulk_catalog()["sources"].items()
        )
    if species is not None:
        names, taxids = _normalize_species_filters(species)
        filtered: list[dict] = []
        for s in sources:
            sp_val = str(s.get("species") or "").strip().casefold()
            tid_val = s.get("species_taxon_id", s.get("source_taxon"))
            matched = bool(sp_val and sp_val in names) or (
                tid_val is not None and int(tid_val) in taxids
            )
            if matched:
                filtered.append(s)
        return filtered
    return sources


def load_bulk_evidence(directory, *, table="peptides", tissue=None, peptide=None, max_rows=250000):
    """Read a checked source bundle with tissue/pool scope and source-native units.

    See :func:`hitlist.canine_bulk.curate_canine_bulk`. Existing cell-line loaders
    retain their original defaults; this explicit source query never loads a
    human dataset or interprets bulk peptides as MHC ligands.
    """
    from .canine_bulk import load_bulk_evidence as read

    return read(directory, table=table, tissue=tissue, peptide=peptide, max_rows=max_rows)


def load_bulk_peptides(
    cell_line: str | Iterable[str] | None = None,
    gene_name: str | Iterable[str] | None = None,
    uniprot_acc: str | Iterable[str] | None = None,
    digestion_enzyme: str | Iterable[str] | None = None,
    n_fractions_in_run: int | Iterable[int] | None = None,
    enrichment: str | None = _ENRICHMENT_DEFAULT,
    fractionation_ph: float | Iterable[float] | None = None,
    length_min: int | None = None,
    length_max: int | None = None,
    min_reproducibility: float | None = None,
    species: str | int | Iterable[str | int] | None = None,
    source: str | Iterable[str] | None = None,
) -> pd.DataFrame:
    """Peptide-level bulk proteomics detections (shotgun MS, NOT MHC ligands).

    Identifies which peptides *within* a protein were ever observed by
    deep shotgun MS on a given cell line — the intra-protein
    detectability prior for MHC-ligandome analyses. Source: Bekker-Jensen
    et al. 2017 (PMID 28601559) across the full Figure 1b design
    matrix: HeLa across four enzymes (Trypsin/P + Chymotrypsin / GluC /
    LysC), four fractionation depths (14, 39, 46, 70), and ± TiO2
    phospho enrichment; plus the 46-fraction tryptic panel for A549,
    HCT116, HEK293, and MCF7. A peptide is included here if detected
    at non-zero intensity in any replicate of that arm.

    Every row carries four per-row axes: ``digestion_enzyme``,
    ``n_fractions_in_run``, ``enrichment``, and ``modifications``. The
    default call applies ``enrichment="none"`` so baseline detectability
    queries are not contaminated by phospho-biased TiO2 rows — pass
    ``enrichment="TiO2"`` (or ``enrichment=None`` to see both) to opt
    into the phospho arms.

    Parameters
    ----------
    cell_line
        Filter to one or more cell lines (case-insensitive match).
    gene_name
        Filter to one or more HGNC gene symbols (exact match).
    uniprot_acc
        Filter to one or more UniProt accessions (exact match).
    digestion_enzyme
        Filter to one or more canonical enzyme strings — e.g.
        ``"Trypsin/P (cleaves K/R except before P)"``, ``"Chymotrypsin"``,
        ``"GluC"``, ``"LysC"``. Non-tryptic arms are HeLa-only.
    n_fractions_in_run
        Filter to one or more fractionation depths (authoritative set
        discovered in PXD004452: ``{12, 14, 39, 46, 50, 70}`` — 14/39/46/
        70 are the Fig 1b tryptic sweep; 12 and 50 are the two TiO2
        phospho arms).
    enrichment
        ``"none"`` (baseline, the **default**), ``"TiO2"`` (phospho
        enrichment), or ``None`` to include both populations.
    fractionation_ph
        Filter by reviewed fractionation pH. Ordinary 39/46/70-fraction
        arms carry the paper's reported buffer pH 8; named 12-fraction
        phosphopeptide arms retain their label-derived 8/10 distinction.
        Reused 14-fraction and unresolved 50-fraction protocols are unknown.
        Numeric filters exclude unknowns; ``None`` retains them. Inspect
        ``fractionation_ph_basis`` and ``fractionation_ph_reference`` before
        comparing protocols. Original CSV annotations remain separately in
        ``legacy_fractionation_ph``.
    length_min, length_max
        Inclusive peptide length bounds. Typical usage:
        ``length_min=8, length_max=11`` for MHC-I-compatible peptides;
        ``length_min=7, length_max=30`` for the detectability-training
        input range. Leave unset for no length filter.
    min_reproducibility
        Keep peptides with a qualified detected-experiment fraction at least this
        value (finite, between 0 and 1). Totals come from the curated deposited
        experiment inventory, never the maximum observed detection count. The
        legacy ``n_replicates_*`` columns are compatibility names for experiment
        counts, not biological replicates. Pooled HeLa 46-fraction per-peptide
        counts and unsupported/invalid counts remain unknown and are excluded by
        every threshold, including zero. ``None`` preserves all observations.
        Inspect ``replicate_count_status``, ``replicate_experiment_ids``, source
        reference/hash and preserved ``reported_n_replicates_*`` fields. Separate
        ``n_acquisition_runs`` and unknown ``n_biological_replicates`` prevent
        interpreting fractions or experiments as independent biological samples.

    Returns
    -------
    DataFrame with columns:
        peptide, cell_line_name, uniprot_acc, gene_symbol, length,
        start_position, end_position, digestion_enzyme,
        n_fractions_in_run, enrichment, fractionation_ph, modifications,
        n_replicates_detected, n_replicates_possible, reproducibility_fraction,
        n_experiments_detected, n_experiments_possible, replicate_count_status, source,
        reference (plus acquisition metadata when the parquet is built).
    """
    if enrichment == _ENRICHMENT_DEFAULT:
        enrichment = "none"

    parquet = _load_parquet_or_none()
    if parquet is not None:
        df = parquet[parquet["granularity"] == "peptide"].copy()
    else:
        df = _load_bj().copy().rename(columns={"cell_line": "cell_line_name"})

    # Source-backed counts are independent of query filters. Reapplication to
    # a current parquet retains the original reported values and is idempotent.
    df = _add_n_replicates_possible(df)
    df = qualify_bekker_jensen_peptide_table(df)

    df = _apply_source_filter(df, source)
    df = _apply_species_filter(df, species)
    df = _apply_cell_line_filter(df, cell_line)
    df = _apply_gene_filter(df, gene_name)
    df = _apply_uniprot_filter(df, uniprot_acc)
    df = _apply_enzyme_filter(df, digestion_enzyme)
    df = _apply_fractions_filter(df, n_fractions_in_run)
    df = _apply_enrichment_filter(df, enrichment)
    df = _apply_ph_filter(df, fractionation_ph)
    df = _apply_length_bounds(df, length_min, length_max)
    df = _apply_reproducibility_filter(df, min_reproducibility)
    return df.reset_index(drop=True)


def available_cell_lines() -> list[str]:
    """Return the union of cell lines across all bulk proteomics indices."""
    protein = set(_load_ccle()["cell_line"].unique())
    peptide = set(_load_bj()["cell_line"].unique())
    return sorted(protein | peptide)


def available_protein_cell_lines() -> list[str]:
    """Cell lines covered by the protein-level index (load_bulk_proteomics)."""
    ccle = set(_load_ccle()["cell_line"].unique())
    bj = set(_load_bj_protein()["cell_line"].unique())
    return sorted(ccle | bj)


def available_peptide_cell_lines() -> list[str]:
    """Cell lines covered by the peptide-level index (load_bulk_peptides)."""
    return sorted(_load_bj()["cell_line"].unique().tolist())


def build_detectability_training_set(**kwargs):
    """Build search-scoped candidates; see :mod:`hitlist.detectability`."""
    from .detectability import build_detectability_training_set as build

    return build(**kwargs)


def iter_detectability_training_set(**kwargs):
    """Stream search-scoped candidate batches; see :mod:`hitlist.detectability`."""
    from .detectability import iter_detectability_training_set as iterate

    return iterate(**kwargs)


def export_detectability_training_set(output_dir, **kwargs):
    """Write a bounded Parquet dataset and provenance manifest atomically."""
    from .detectability import export_detectability_training_set as export

    return export(output_dir, **kwargs)


def qualify_bekker_jensen_peptide_table(df: pd.DataFrame) -> pd.DataFrame:
    """Stamp explicit intensity-scale and modification-scope provenance onto a Bekker-Jensen frame.

    Ensures callers can distinguish legacy deposit-aggregate ``peptides.txt`` rows from
    per-arm ``modificationSpecificPeptides.txt`` rows and never confuse missing peptide-level
    LFQ with raw MS1 intensity or zero. Non-Bekker-Jensen sources (e.g. non-human
    PeptideAtlas compendia) are never mislabeled as Bekker-Jensen legacy exports.
    """
    out = df.copy()
    is_bj = (
        out["source"].astype("string").eq("Bekker-Jensen_2017").fillna(False)
        if "source" in out.columns
        else pd.Series(True, index=out.index, dtype=bool)
    )
    if "modifications_scope" not in out.columns:
        out["modifications_scope"] = pd.Series(
            "compendium_unmodified_sequence", index=out.index, dtype="object"
        )
        out.loc[is_bj, "modifications_scope"] = "deposit_aggregate_peptides_txt"
    if "log2_raw_intensity" not in out.columns:
        out["log2_raw_intensity"] = (
            out["log2_intensity"] if "log2_intensity" in out.columns else float("nan")
        )
    if "log2_raw_intensity_std" not in out.columns:
        out["log2_raw_intensity_std"] = (
            out["log2_intensity_std"] if "log2_intensity_std" in out.columns else float("nan")
        )
    if "log2_lfq_intensity" not in out.columns:
        out["log2_lfq_intensity"] = float("nan")
    if "log2_lfq_intensity_std" not in out.columns:
        out["log2_lfq_intensity_std"] = float("nan")
    if "intensity_scale" not in out.columns:
        has_raw_row = out["log2_raw_intensity"].notna()
        has_bj_raw = bool(has_raw_row[is_bj].any()) if is_bj.any() else False
        out["intensity_scale"] = "unquantified_presence_only"
        if has_bj_raw:
            out.loc[is_bj, "intensity_scale"] = "raw_ms1_intensity"
        if (~is_bj & has_raw_row).any():
            out.loc[~is_bj & has_raw_row, "intensity_scale"] = "raw_ms1_intensity"
    if "experiment_scope_provenance" not in out.columns:
        bj_scope = (
            "per_experiment_preserved"
            if "experiment_ids_detected" in out.columns
            else "pooled_legacy_csv"
        )
        out["experiment_scope_provenance"] = "compendium_aggregate"
        out.loc[is_bj, "experiment_scope_provenance"] = bj_scope
    return out


# ── Non-human whole-proteome bulk MS catalog & adapters (#1034, #666) ──────


@lru_cache(maxsize=1)
def _load_nonhuman_catalog_raw() -> list[dict]:
    from .curation import canonical_binomial_species, canonical_species_taxon_id

    data = load_curation_yaml(files(_DATA_MODULE) / _NONHUMAN_CATALOG_FILENAME)
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported non-human bulk proteomics catalog schema_version")
    out: list[dict] = []
    seen_ids: set[str] = set()
    for entry in data.get("sources", []):
        row = copy.deepcopy(dict(entry))
        source_id = str(row.get("source_id") or "")
        version = str(row.get("version") or "")
        if (
            not _SAFE_COMPONENT_RE.fullmatch(source_id)
            or not _SAFE_COMPONENT_RE.fullmatch(version)
            or source_id in seen_ids
        ):
            raise ValueError(f"Invalid or duplicate non-human bulk source_id: {source_id!r}")
        seen_ids.add(source_id)
        if row.get("adapter") not in {"peptideatlas_apd", "paxdb_v5"}:
            raise ValueError(f"Unsupported adapter for {source_id!r}: {row.get('adapter')!r}")
        if row.get("granularity") not in {"peptide", "protein"}:
            raise ValueError(f"Invalid granularity for {source_id!r}: {row.get('granularity')!r}")
        sp = canonical_binomial_species(row.get("species"))
        if not sp:
            raise ValueError(f"Missing canonical species for {source_id!r}")
        row["species"] = sp
        tid = row.get("species_taxon_id")
        resolved_tid = canonical_species_taxon_id(sp)
        if tid is None:
            tid = resolved_tid
        if type(tid) is not int or tid < 1:
            raise ValueError(f"Invalid species_taxon_id for {source_id!r}: {tid!r}")
        if resolved_tid is not None and tid != resolved_tid:
            raise ValueError(
                f"Mismatched species_taxon_id for {source_id!r}: {tid} vs {resolved_tid}"
            )
        row["species_taxon_id"] = tid
        assets = row.get("assets") or {}
        if not isinstance(assets, dict) or not assets:
            raise ValueError(f"Missing assets for {source_id!r}")
        for asset_name, spec in assets.items():
            fn = str(spec.get("filename") or "")
            url = str(spec.get("url") or "")
            sz = spec.get("size_bytes")
            sha = spec.get("sha256")
            if (
                Path(fn).name != fn
                or not _SAFE_COMPONENT_RE.fullmatch(fn)
                or not url.startswith("https://")
                or type(sz) is not int
                or sz < 1
            ):
                raise ValueError(f"Invalid asset {asset_name!r} for {source_id!r}")
            if sha is not None and not _SHA256_RE.fullmatch(str(sha)):
                raise ValueError(f"Invalid sha256 on asset {asset_name!r} for {source_id!r}")
        out.append(row)
    return out


def load_nonhuman_bulk_catalog(
    *,
    species: str | int | Iterable[str | int] | None = None,
    granularity: str | None = None,
) -> list[dict]:
    """Return validated catalog entries for non-human whole-proteome bulk MS sources (#1034).

    Never performs network I/O. Covers PeptideAtlas peptide-level compendia and
    PaxDb 5.0 whole-organism protein abundance tables across ``Mus musculus``,
    ``Rattus norvegicus``, ``Bos taurus``, ``Gallus gallus``,
    ``Canis lupus familiaris``, ``Sus scrofa``, and ``Equus caballus``.
    """
    entries = [copy.deepcopy(s) for s in _load_nonhuman_catalog_raw()]
    if granularity is not None:
        entries = [e for e in entries if e.get("granularity") == granularity]
    if species is not None:
        names, taxids = _normalize_species_filters(species)
        entries = [
            e
            for e in entries
            if str(e.get("species") or "").casefold() in names
            or (e.get("species_taxon_id") is not None and int(e["species_taxon_id"]) in taxids)
        ]
    return entries


def _nonhuman_source_spec(source_id: str) -> dict:
    for entry in _load_nonhuman_catalog_raw():
        if entry["source_id"] == source_id:
            return copy.deepcopy(entry)
    avail = sorted(e["source_id"] for e in _load_nonhuman_catalog_raw())
    raise ValueError(f"Unknown non-human bulk source {source_id!r}; available: {avail}")


def _nonhuman_asset_paths(source: dict) -> dict[str, Path]:
    from .downloads import data_dir
    from .managed_assets import check_cache_path

    root = data_dir() / "nonhuman_bulk"
    out: dict[str, Path] = {}
    for asset_name, spec in source["assets"].items():
        path = root / source["source_id"] / source["version"] / spec["filename"]
        check_cache_path(root, path)
        out[asset_name] = path
    return out


def _verify_asset_file(path: Path, spec: dict) -> None:
    from .provenance import file_digest

    if not path.is_file():
        raise FileNotFoundError(f"Missing cached bulk asset: {path}")
    digest = file_digest(path)
    if digest["size_bytes"] != spec["size_bytes"]:
        raise ValueError(
            f"Asset size mismatch for {path}: got {digest['size_bytes']}, "
            f"expected {spec['size_bytes']}"
        )
    if spec.get("sha256") and digest["sha256"] != spec["sha256"]:
        raise ValueError(
            f"Asset SHA-256 mismatch for {path}: got {digest['sha256']}, expected {spec['sha256']}"
        )


def fetch_nonhuman_bulk_source(
    source_id: str,
    *,
    max_cache_bytes: int = 2 * 2**30,
    max_asset_bytes: int = 1024 * 2**20,
) -> dict[str, Path]:
    """Explicitly download and verify assets for one non-human bulk proteomics source (#1034).

    Uses ``datacache.fetch_file`` with size/SHA-256 checks under a file lock in
    ``data_dir() / "nonhuman_bulk"``. Never evicts existing cached assets.
    """
    import datacache
    from filelock import FileLock

    from .downloads import data_dir
    from .managed_assets import cache_bytes, check_cache_path

    if type(max_cache_bytes) is not int or max_cache_bytes < 1:
        raise ValueError("max_cache_bytes must be a positive integer")
    if type(max_asset_bytes) is not int or max_asset_bytes < 1:
        raise ValueError("max_asset_bytes must be a positive integer")

    source = _nonhuman_source_spec(source_id)
    root = data_dir() / "nonhuman_bulk"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".assets.lock"
    check_cache_path(root, lock)

    paths = _nonhuman_asset_paths(source)
    with FileLock(str(lock)):
        for asset_name, spec in source["assets"].items():
            path = paths[asset_name]
            check_cache_path(root, path)
            if spec["size_bytes"] > max_asset_bytes:
                raise ValueError(
                    f"Asset {asset_name!r} for {source_id!r} ({spec['size_bytes']} B) "
                    f"exceeds max_asset_bytes ({max_asset_bytes} B)"
                )
            if path.exists():
                _verify_asset_file(path, spec)
                continue
            if cache_bytes(root) + spec["size_bytes"] + 2 * 2**20 > max_cache_bytes:
                raise ValueError(
                    "Managed non-human bulk assets exceed max_cache_bytes; no files were evicted"
                )
            path.parent.mkdir(parents=True, exist_ok=True)

            def _progress(done: int, _total: int, limit: int = spec["size_bytes"]) -> None:
                if done > limit:
                    raise ValueError("Transfer exceeds expected size_bytes")

            datacache.fetch_file(
                spec["url"],
                destination=path,
                expected_sha256=spec.get("sha256"),
                expected_size=spec["size_bytes"],
                raw=True,
                resume=True,
                record_provenance=True,
                progress_callback=_progress,
                chunk_size=2**20,
                timeout=120,
            )
            _verify_asset_file(path, spec)
    return paths


def _is_contaminant_or_decoy_protein(protein_id: str, *, species: str) -> bool:
    up = protein_id.upper()
    if up.startswith(_CONTAM_OR_DECOY_PREFIXES):
        return True
    # Older non-human PeptideAtlas builds include human keratin/trypsin contaminants
    # tagged *_HUMAN (e.g. K2C1_HUMAN in bovine/rat builds).
    return species != "Homo sapiens" and up.endswith("_HUMAN")


def _split_protein_accession(protein_id: str) -> tuple[str, str]:
    """Return ``(uniprot_acc, ensembl_protein_id)`` when ``protein_id`` matches either."""
    tok = protein_id.strip()
    if _UNIPROT_ACC_RE.fullmatch(tok):
        return tok, ""
    if _ENSEMBL_PROT_RE.fullmatch(tok):
        return "", tok
    return "", ""


def _read_peptideatlas_fasta(fasta_path: Path) -> dict[str, str]:
    """Read ``APD_*_all.fasta`` mapping PeptideAtlas accession -> uppercase peptide sequence."""
    seqs: dict[str, str] = {}
    cur_acc: str | None = None
    chunks: list[str] = []
    with Path(fasta_path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_acc is not None and chunks:
                    seqs[cur_acc] = "".join(chunks).upper()
                cur_acc = line[1:].split()[0]
                chunks = []
            elif cur_acc is not None:
                chunks.append(line)
        if cur_acc is not None and chunks:
            seqs[cur_acc] = "".join(chunks).upper()
    return seqs


def _nonhuman_common_metadata(source_meta: dict) -> dict:
    from .curation import (
        canonical_binomial_species,
        canonical_species_taxon_id,
        classify_ms1_resolution_tier,
    )
    from .export import _classify_instrument

    species = canonical_binomial_species(source_meta.get("species"))
    taxon_id = source_meta.get("species_taxon_id") or canonical_species_taxon_id(species)
    instrument = str(source_meta.get("instrument") or "")
    pmid = source_meta.get("pmid")
    sample_scope = str(source_meta.get("sample_scope") or "multi_study_compendium")
    return {
        "evidence_kind": "bulk_proteomics",
        "source": str(source_meta["source_id"]),
        "reference": str(source_meta.get("reference") or ""),
        "pmid": int(pmid) if pmid else pd.NA,
        "study_label": str(source_meta.get("study_label") or source_meta["source_id"]),
        "species": species,
        "species_taxon_id": int(taxon_id) if taxon_id is not None else pd.NA,
        "cell_line_name": "",
        "sample_label": sample_scope,
        "sample_scope": sample_scope,
        "perturbation": "",
        "instrument": instrument,
        "instrument_type": _classify_instrument(instrument),
        "ms1_resolution_tier": classify_ms1_resolution_tier(instrument),
        "fragmentation": str(source_meta.get("fragmentation") or ""),
        "acquisition_mode": str(source_meta.get("acquisition_mode") or ""),
        "labeling": str(source_meta.get("labeling") or ""),
        "search_engine": str(source_meta.get("search_engine") or ""),
        "fdr": str(source_meta.get("fdr") or ""),
        "digestion": str(source_meta.get("digestion") or ""),
        "digestion_enzyme": str(source_meta.get("digestion_enzyme") or ""),
        "fractionation": "",
        "n_fractions": pd.NA,
        "n_fractions_in_run": pd.NA,
        "fractionation_ph": float("nan"),
        "enrichment": "none",
        "modifications": "",
        "quantification": str(source_meta.get("quantification") or ""),
    }


def parse_peptideatlas_apd(
    fasta_path: Path,
    hits_path: Path,
    source_meta: dict,
    *,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Parse PeptideAtlas ``APD_*_all.fasta`` + ``APD_ensembl_hits.tsv`` into bulk schema (#1034).

    Supports both legacy 8-column and current 10-column (with flanking ``prev_aa``/``next_aa``)
    ``APD_ensembl_hits.tsv`` files. Retains only 100%-identity, 0-mismatch mappings to non-decoy,
    non-contaminant target proteins. Never emits MHC presentation assertions.
    """
    seqs = _read_peptideatlas_fasta(Path(fasta_path))
    common = _nonhuman_common_metadata(source_meta)
    species = common["species"]

    records: list[tuple[str, int, str, str, str, int, int, str, str]] = []
    seen: set[tuple[str, str, int, int]] = set()
    with Path(hits_path).open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or len(row) < 8:
                continue
            pep_acc = row[0].strip()
            seq = seqs.get(pep_acc)
            if not seq:
                continue
            prot_id = row[2].strip()
            if not prot_id or _is_contaminant_or_decoy_protein(prot_id, species=species):
                continue
            try:
                pct_id = float(row[4])
                start_pos = int(row[5])
                end_pos = int(row[6])
                if len(row) >= 10:
                    prev_aa = row[7].strip()
                    next_aa = row[8].strip()
                    n_mismatches = int(row[9])
                else:
                    prev_aa = ""
                    next_aa = ""
                    n_mismatches = int(row[7])
            except ValueError:
                continue
            if pct_id < 100.0 or n_mismatches != 0:
                continue
            dedup_key = (seq, prot_id, start_pos, end_pos)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            uniprot_acc, ensembl_id = _split_protein_accession(prot_id)
            records.append(
                (
                    seq,
                    len(seq),
                    prot_id,
                    uniprot_acc,
                    ensembl_id,
                    start_pos,
                    end_pos,
                    prev_aa,
                    next_aa,
                )
            )
            if max_rows is not None and len(records) >= max_rows:
                break

    df = pd.DataFrame(
        records,
        columns=[
            "peptide",
            "length",
            "protein_id",
            "uniprot_acc",
            "ensembl_protein_id",
            "start_position",
            "end_position",
            "prev_aa",
            "next_aa",
        ],
    )
    df["granularity"] = "peptide"
    df["gene_symbol"] = ""
    df["log2_intensity"] = float("nan")
    df["abundance_log2_normalized"] = float("nan")
    df["abundance_ppm"] = float("nan")
    df["abundance_percentile"] = float("nan")
    df["n_peptides"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["length"] = pd.to_numeric(df["length"], errors="coerce").astype("Int64")
    df["start_position"] = pd.to_numeric(df["start_position"], errors="coerce").astype("Int64")
    df["end_position"] = pd.to_numeric(df["end_position"], errors="coerce").astype("Int64")
    for k, v in common.items():
        df[k] = v
    df["species_taxon_id"] = pd.Series(df["species_taxon_id"], index=df.index, dtype="Int64")
    df["pmid"] = pd.Series(df["pmid"], index=df.index, dtype="Int64")
    return df


def parse_paxdb_abundance(table_path: Path, source_meta: dict) -> pd.DataFrame:
    """Parse a PaxDb 5.0 whole-organism integrated protein abundance TSV (#1034).

    Preserves raw ``abundance_ppm`` (parts per million) and derives within-species
    ``abundance_percentile`` (0-1 rank) and ``abundance_log2_normalized`` (``log2(ppm)``
    for positive abundances). Never emits MHC presentation assertions.
    """
    common = _nonhuman_common_metadata(source_meta)
    taxon_prefix = f"{common['species_taxon_id']}." if pd.notna(common["species_taxon_id"]) else ""

    rows: list[tuple[str, str, str, float]] = []
    with Path(table_path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            ext_id = parts[0].strip()
            if taxon_prefix and ext_id.startswith(taxon_prefix):
                prot_id = ext_id[len(taxon_prefix) :]
            elif "." in ext_id and ext_id.split(".", 1)[0].isdigit():
                prot_id = ext_id.split(".", 1)[1]
            else:
                prot_id = ext_id
            if not prot_id:
                continue
            try:
                ppm = float(parts[1])
            except ValueError:
                continue
            if not math.isfinite(ppm) or ppm < 0:
                continue
            uniprot_acc, ensembl_id = _split_protein_accession(prot_id)
            rows.append((prot_id, uniprot_acc, ensembl_id, ppm))

    df = pd.DataFrame(
        rows, columns=["protein_id", "uniprot_acc", "ensembl_protein_id", "abundance_ppm"]
    )
    if len(df):
        df["abundance_percentile"] = df["abundance_ppm"].rank(pct=True)
        df["abundance_log2_normalized"] = df["abundance_ppm"].apply(
            lambda v: math.log2(v) if v > 0 else float("nan")
        )
    else:
        df["abundance_percentile"] = pd.Series(dtype="float64")
        df["abundance_log2_normalized"] = pd.Series(dtype="float64")
    df["granularity"] = "protein"
    df["gene_symbol"] = ""
    df["peptide"] = ""
    df["length"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["start_position"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["end_position"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["prev_aa"] = ""
    df["next_aa"] = ""
    df["log2_intensity"] = float("nan")
    df["n_peptides"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    for k, v in common.items():
        df[k] = v
    df["species_taxon_id"] = pd.Series(df["species_taxon_id"], index=df.index, dtype="Int64")
    df["pmid"] = pd.Series(df["pmid"], index=df.index, dtype="Int64")
    return df


def load_nonhuman_bulk_source(
    source_id: str,
    *,
    fetch: bool = False,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load one curated non-human bulk proteomics source from cache (or fetch if opted in).

    Offline-safe by default (``fetch=False``): raises ``FileNotFoundError`` if the
    source's assets have not been acquired yet via :func:`fetch_nonhuman_bulk_source`.
    """
    source = _nonhuman_source_spec(source_id)
    if fetch:
        paths = fetch_nonhuman_bulk_source(source_id)
    else:
        paths = _nonhuman_asset_paths(source)
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Non-human bulk source {source_id!r} is not cached locally ({missing[0]}). "
                f"Call fetch_nonhuman_bulk_source({source_id!r}) or pass fetch=True to acquire it."
            )
        for asset_name, spec in source["assets"].items():
            _verify_asset_file(paths[asset_name], spec)

    adapter = source["adapter"]
    if adapter == "peptideatlas_apd":
        return parse_peptideatlas_apd(paths["fasta"], paths["hits"], source, max_rows=max_rows)
    if adapter == "paxdb_v5":
        df = parse_paxdb_abundance(paths["table"], source)
        return df.head(max_rows).reset_index(drop=True) if max_rows is not None else df
    raise ValueError(f"Unsupported non-human bulk adapter: {adapter!r}")
