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

"""Build the unified peptide indexes from IEDB + CEDAR.

Runs the full scanner (with source classification from YAML overrides)
on each registered data source, deduplicates by assay IRI, partitions
rows by assay type, maps peptides to source proteins with flanking
context, and writes TWO parquet indexes to the data directory
(:func:`hitlist.downloads.data_dir`):

- ``observations.parquet`` — MS-eluted immunopeptidome rows (plus
  manually-curated supplementary data).
- ``binding.parquet`` — binding-assay rows (peptide microarray,
  refolding, MEDi, and quantitative-tier measurements).

- ``other_assays.parquet`` — structural, non-MS ligand, unknown/conflicting
  assays and explicit negative MS results, retained with source contributors.

Modality is independent of result polarity. Curated supplements are MS-only.
All three indexes use the same peptide-mappings sidecar.

Usage::

    from hitlist.builder import build_observations

    path = build_observations()                     # IEDB + CEDAR
    path = build_observations(with_flanking=True)   # + proteome mapping

CLI::

    hitlist build observations
    hitlist build observations --with-flanking
    hitlist build observations --force
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import multiprocessing
import os
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .assays import ASSAY_TYPE_COLUMNS
from .dataset import (
    FLANK_SUMMARY_FILES,
    SUMMARY_FILES,
    dataset_cache_check,
    dataset_path,
    dataset_snapshot,
)
from .downloads import data_dir
from .ligand_types import annotate_ligands, short_class_ii_mask
from .parquet_io import atomic_write_parquet, concat_non_empty

#: Schema/semantic contract for observations + binding artifacts. Metadata
#: without this exact value is legacy and must rebuild once on upgrade.
#:
#: 3: ``serotype_source`` names whether a serotype is reported or computed
#:    (#458), and the serotype reverse map reaches the six C-locus
#:    specificities it used to drop (#455), so stored serotypes change.
#: 4: Serotypes retain their MHC species and include non-human catalog
#:    memberships, avoiding collisions with human alleles (#463).
#: 5: The MS index honors the curated ``exclude_from_ms`` flag, so 11
#:    non-MS studies no longer contribute rows (#444).  A cache built
#:    before this still holds them, which is why it must rebuild.
#: 6: Peptide-to-patient maps respect source-cohort restrictions (#534),
#:    preventing false labels and donor copies of monoallelic observations.
#: 7: Every retained observation links to all contributors before deduplication.
#: 9: Positive MS modality, separate other-assay retention and provenance (#644).
#: 10: Established positive outcomes; unknown MS results remain other evidence (#665).
#: 11: CEDAR mutation claims, antigen expression provenance and derived primary serotype.
#: 12: Short class II binding measurements retained with a review flag (#1470).
_OBSERVATIONS_ARTIFACT_VERSION = 12


def _source_paths(*, include_systemhc_atlas: bool = False) -> dict[str, Path]:
    """Resolve registered IEDB, CEDAR, NetMHCstabpan, Kim 2014, NetMHCIIpan-4.3 BA, and optional SysteMHC Atlas paths.

    Legacy ``systemhc_atlas`` full-archive scanning is opt-in (``include_systemhc_atlas=False`` by
    default, #1827) because curated non-IEDB cohorts with verified full HLA haplotypes are promoted
    directly during release collation and the remaining re-searched cohorts duplicate IEDB.
    """
    from .downloads import FETCHABLE_DATASETS, data_dir, get_path

    sources: dict[str, Path] = {}
    names: tuple[str, ...] = (
        "iedb",
        "cedar",
        "netmhcstabpan",
        "kim2014",
        "netmhciipan43_ba",
        "jappe_2020_thermostability",
        *(("systemhc_atlas",) if include_systemhc_atlas else ()),
    )
    for name in names:
        with contextlib.suppress(KeyError, FileNotFoundError):
            p = get_path(name)
            if p.exists():
                sources[name] = p
                continue
        # Discover checksum-verified optional binding archives already present in data_dir()
        # even if manifest.json wasn't updated (#1782).
        if name in {"netmhciipan43_ba", "jappe_2020_thermostability"}:
            spec = FETCHABLE_DATASETS.get(name)
            fname = spec.get("filename") if isinstance(spec, dict) else None
            if fname:
                cand = data_dir() / str(fname)
                if cand.is_file():
                    sources[name] = cand
    return sources


_VERIFY_PINNED_NETMHCSTABPAN: bool = True
_VERIFY_PINNED_KIM2014: bool = True
_VERIFY_PINNED_NETMHCIIPAN43_BA: bool = True
_VERIFY_PINNED_JAPPE_2020: bool = True
_VERIFY_PINNED_SYSTEMHC_ATLAS: bool = True


def _scan_netmhcstabpan(path: Path, provenance) -> pd.DataFrame:
    from .netmhcstabpan import scan_netmhcstabpan_stability

    print(f"Scanning netmhcstabpan ({path.name})...")
    return scan_netmhcstabpan_stability(
        path,
        provenance=provenance,
        verify_pinned_digest=_VERIFY_PINNED_NETMHCSTABPAN,
        classify_source=True,
    )


def _scan_kim2014(path: Path, provenance) -> pd.DataFrame:
    from .kim2014 import scan_kim2014_binding

    print(f"Scanning kim2014 ({path.name})...")
    return scan_kim2014_binding(
        path,
        provenance=provenance,
        verify_pinned_digest=_VERIFY_PINNED_KIM2014,
        classify_source=True,
    )


def _scan_netmhciipan43_ba(path: Path, provenance) -> pd.DataFrame:
    from .binding_sources import scan_netmhciipan43_ba_binding

    print(f"Scanning netmhciipan43_ba ({path.name})...")
    return scan_netmhciipan43_ba_binding(
        path,
        provenance=provenance,
        verify_pinned_digest=_VERIFY_PINNED_NETMHCIIPAN43_BA,
        classify_source=True,
    )


def _scan_jappe_2020(path: Path, provenance) -> pd.DataFrame:
    from .binding_sources import scan_jappe_2020_thermostability

    print(f"Scanning jappe_2020_thermostability ({path.name})...")
    return scan_jappe_2020_thermostability(
        path,
        provenance=provenance,
        verify_pinned_digest=_VERIFY_PINNED_JAPPE_2020,
        classify_source=True,
    )


def _scan_systemhc_atlas(path: Path, provenance) -> pd.DataFrame:
    from .systemhc_atlas import scan_systemhc_atlas

    print(f"Scanning systemhc_atlas ({path.name})...")
    return scan_systemhc_atlas(
        path,
        provenance=provenance,
        verify_pinned_digest=_VERIFY_PINNED_SYSTEMHC_ATLAS,
    )


def _stat_fingerprint(path: Path) -> dict:
    """Standard size + mtime + path fingerprint."""
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


def _mhcgnomes_version() -> str:
    """Version of the library that computed the derived MHC columns."""
    try:
        import mhcgnomes

        return str(getattr(mhcgnomes, "__version__", "") or "unknown")
    except ImportError:  # pragma: no cover - mhcgnomes is a hard dependency
        return "unavailable"


def _file_sha256(path: Path) -> str:
    """Streaming SHA-256 hex digest for small-to-medium packaged metadata/CSVs (#1177)."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _content_fingerprint(path: Path) -> dict:
    """Stat fingerprint augmented with content SHA-256 for cross-venv validity (#1177)."""
    return {
        **_stat_fingerprint(path),
        "sha256": _file_sha256(path),
    }


def _source_entry_matches(
    key: str,
    stored_entry: object,
    current_entry: object,
    stored_provenance_sources: dict,
) -> bool:
    """Compare one ``sources`` entry, preferring content identity over path/mtime (#1177).

    Packaged curation and supplementary files live inside the installed
    ``hitlist`` package directory, so their absolute ``path`` and ``mtime``
    differ across venvs, editable checkouts, and wheel installs even when the
    bytes are identical. Whenever both sides expose a SHA-256 digest (or a
    legacy local build recorded the supplementary CSV digest in
    ``provenance.sources``), compare by ``sha256`` (and ``size`` when present)
    rather than absolute path or mtime.
    """
    if isinstance(stored_entry, dict) and isinstance(current_entry, dict):
        cur_sha = current_entry.get("sha256")
        if cur_sha:
            stored_sha = stored_entry.get("sha256")
            if not stored_sha and key.startswith("supplementary_csv:"):
                supp_name = key.removeprefix("supplementary_csv:")
                prov_rec = stored_provenance_sources.get(f"supplement:{supp_name}")
                if isinstance(prov_rec, dict):
                    stored_sha = prov_rec.get("sha256")
            if stored_sha:
                if stored_sha != cur_sha:
                    return False
                stored_size = stored_entry.get("size")
                cur_size = current_entry.get("size")
                return stored_size is None or cur_size is None or stored_size == cur_size
    return stored_entry == current_entry


def _sources_match(
    stored_sources: object,
    current_sources: dict,
    stored_provenance_sources: object = None,
) -> bool:
    """Return True iff every source input matches stored build metadata (#1177)."""
    if not isinstance(stored_sources, dict):
        return False
    if set(stored_sources.keys()) != set(current_sources.keys()):
        return False
    prov_sources = stored_provenance_sources if isinstance(stored_provenance_sources, dict) else {}
    return all(
        _source_entry_matches(key, stored_sources[key], current_sources[key], prov_sources)
        for key in current_sources
    )


def _line_expression_source_fingerprints() -> dict:
    """Line-expression input fingerprints included in ``observations_meta.json`` (#150, #577, #1805)."""
    from .downloads import load_manifest
    from .line_expression import line_expression_index_stamp

    fp: dict = {"line_expression_index": line_expression_index_stamp()}
    manifest = load_manifest()
    registered = manifest.get("datasets", {}) or {}
    for key in (
        "depmap_rna",
        "depmap_rna_transcript",
        "depmap_models",
        "gtex_v8_tissue_median_tpm",
        "hpa_v24_tissue_rna",
        "hpa_v24_cell_line_rna",
    ):
        entry = registered.get(key)
        if not entry:
            continue
        path_str = entry.get("path")
        if not path_str:
            continue
        p = Path(path_str)
        if p.exists():
            fp[f"line_expression_input:{key}"] = _stat_fingerprint(p)
    return fp


def _source_fingerprints(
    paths: dict[str, Path],
    *,
    fetch_missing_assets: bool = True,
    include_line_expression: bool = True,
) -> dict:
    """File identity for cache invalidation.

    ``fetch_missing_assets=False`` keeps this free of network side effects
    for the cache-validity predicate (#448); see :func:`_curation_fingerprints`.
    ``include_line_expression=False`` omits line-expression fingerprints for
    MS-only bundle builds (#1805).
    """
    fp = {name: _stat_fingerprint(p) for name, p in paths.items()}
    fp.update(_curation_fingerprints(fetch_missing_assets=fetch_missing_assets))
    # Include supplementary manifest so adding a new supplement invalidates cache
    from .supplement import load_supplementary_manifest, manifest_path

    mp = manifest_path()
    if mp.exists():
        fp["supplementary_manifest"] = _content_fingerprint(mp)
        # Also fingerprint each referenced CSV so edits invalidate cache.
        # On a cold wheel build (fetch_missing_assets=True), ensure externalized
        # supplementary CSVs are fetched before the pre-build fingerprint so
        # scan_supplementary() does not materialize new files mid-build and
        # trigger a pre/post fingerprint mismatch (#1803).
        from .downloads import EXTERNAL_DATA_ASSETS, fetch_data_asset, packaged_or_cached

        supp_dir = mp.parent / "supplementary"
        for entry in load_supplementary_manifest():
            for asset in (entry, entry.get("source_memberships")):
                if not asset:
                    continue
                fname = asset["file"]
                local_path = supp_dir / fname
                csv_path = packaged_or_cached(local_path, fname)
                if csv_path is None and fetch_missing_assets and fname in EXTERNAL_DATA_ASSETS:
                    csv_path = fetch_data_asset(fname)
                if csv_path is not None:
                    fp[f"supplementary_csv:{fname}"] = _content_fingerprint(csv_path)
                elif fname in EXTERNAL_DATA_ASSETS:
                    fp[f"supplementary_csv:{fname}"] = {"missing": True}

    from .binding_sources import CONTRACT_PATH as binding_sources_contract

    if binding_sources_contract.exists():
        fp["binding_sources_contract"] = _content_fingerprint(binding_sources_contract)

    # ── Line-expression cache fingerprints (issue #150, #577, #1805) ────
    if include_line_expression:
        fp.update(_line_expression_source_fingerprints())

    return fp


def _curation_fingerprints(*, fetch_missing_assets: bool = True) -> dict:
    """Content identity of inputs used to annotate persisted evidence (#424).

    Externalized ``peptide_attributions`` CSVs are fetched when a wheel
    install has not cached them yet, because a build needs their bytes.
    With ``fetch_missing_assets=False`` an absent asset is recorded as
    ``{"missing": True}`` instead. That never equals a stored fingerprint, so
    the cache reads as stale — the verdict a build would reach anyway, since
    fetching stamps a fresh mtime — and no network is touched (#448).
    """
    from .cell_name_parser import _registry_path
    from .curation import _asset_path, _data_path
    from .curation_yaml import load_curation_yaml
    from .downloads import packaged_or_cached

    pmid_overrides_path = Path(_data_path("pmid_overrides.yaml"))
    paths: dict[str, Path | None] = {
        "pmid_overrides.yaml": pmid_overrides_path,
        "tissue_categories.yaml": Path(_data_path("tissue_categories.yaml")),
        "monoallelic_lines.yaml": Path(_data_path("monoallelic_lines.yaml")),
    }
    paths["cell_lines.yaml"] = _registry_path()
    # Read the on-disk YAML, not the cached curation loader: an edit may add
    # or remove a dependency while this interpreter still has the old map.
    entries = load_curation_yaml(pmid_overrides_path) or []
    for entry in entries:
        rel_path = entry.get("peptide_attributions")
        if not rel_path:
            continue
        if fetch_missing_assets:
            paths[rel_path] = Path(_asset_path(rel_path))
        else:
            paths[rel_path] = packaged_or_cached(_data_path(rel_path), Path(rel_path).name)
    return {
        f"curation:{name}": (
            {"missing": True}
            if path is None
            else {
                **_stat_fingerprint(path),
                # These inputs are small. Hashing detects same-size edits even
                # when a checkout or copy preserves the file's timestamp.
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        for name, path in sorted(paths.items())
    }


def _observations_path() -> Path:
    return dataset_path("observations.parquet", root=data_dir())


def _binding_path() -> Path:
    return dataset_path("binding.parquet", root=data_dir())


def _other_assays_path() -> Path:
    return dataset_path("other_assays.parquet", root=data_dir())


def _bulk_proteomics_path() -> Path:
    return dataset_path("bulk_proteomics.parquet", root=data_dir())


def _meta_path() -> Path:
    return dataset_path("observations_meta.json", root=data_dir())


@dataset_snapshot()
def _parquet_fingerprints() -> dict:
    """Size + mtime of the four index parquets, for cache validation.

    Pairs with ``_source_fingerprints`` to detect either (a) source CSV
    changes or (b) a parquet file being manually edited / replaced
    between builds.  Issue #150: ``line_expression`` joined the
    fingerprint set so a manually-rewritten ``line_expression.parquet``
    (or a registered DepMap input replaced after the last build) forces
    the next ``hitlist build observations`` to rebuild the line-expression
    index instead of trusting the stale parquet.
    """
    fp: dict = {}
    for label, p in (
        ("observations", _observations_path()),
        ("binding", _binding_path()),
        ("other_assays", _other_assays_path()),
        ("bulk_proteomics", _bulk_proteomics_path()),
        ("line_expression", _line_expression_path()),
        ("contributors", dataset_path("observation_contributors.parquet", root=data_dir())),
    ):
        if p.exists():
            stat = p.stat()
            fp[label] = {"size": stat.st_size, "mtime": stat.st_mtime}
    return fp


@dataset_cache_check
def _cache_is_valid(
    paths: dict[str, Path],
    with_flanking: bool = False,
    *,
    fetch_missing_assets: bool = True,
    include_line_expression: bool | None = None,
) -> bool:
    """Check if the cached indexes are still valid for the requested build.

    All four parquets (``observations``, ``binding``, ``bulk_proteomics``,
    ``line_expression``) must be present AND their fingerprints must
    match the stored metadata.  Binding was added in 1.7.0,
    bulk_proteomics in 1.11.2, and line_expression in 1.16.0, so older
    installs rebuild once on upgrade.

    ``fetch_missing_assets=False`` is the read-only mode the public
    :func:`hitlist.observations.observations_cache_is_current` uses (#448).
    """
    meta = _meta_path()
    if not meta.exists():
        return False
    if not _observations_path().exists():
        return False
    if not _binding_path().exists():
        return False
    if not _other_assays_path().exists():
        return False
    if not _bulk_proteomics_path().exists():
        return False
    if not _line_expression_path().exists():
        return False
    if not (dataset_path("observation_contributors.parquet", root=data_dir())).exists():
        return False
    for name in SUMMARY_FILES:
        if not dataset_path(name, root=data_dir()).exists():
            return False
    stored = json.loads(meta.read_text())
    if stored.get("with_mappings"):
        for name in FLANK_SUMMARY_FILES:
            if not dataset_path(name, root=data_dir()).exists():
                return False
    if stored.get("artifact_version") != _OBSERVATIONS_ARTIFACT_VERSION:
        return False
    from .provenance import SCHEMA_VERSION

    contract = stored.get("provenance", {})
    if contract.get("schema_version") != SCHEMA_VERSION:
        return False
    if not {"contributors", "indexes", "sources"} <= contract.keys():
        return False
    stored_include_le = bool(stored.get("include_line_expression", True))
    if include_line_expression is not None and stored_include_le != bool(include_line_expression):
        return False
    effective_include_le = (
        stored_include_le if include_line_expression is None else bool(include_line_expression)
    )
    if not _sources_match(
        stored.get("sources"),
        _source_fingerprints(
            paths,
            fetch_missing_assets=fetch_missing_assets,
            include_line_expression=effective_include_le,
        ),
        contract.get("sources"),
    ):
        return False
    stored_parquets = stored.get("parquets")
    return not (stored_parquets is not None and stored_parquets != _parquet_fingerprints())


@dataset_cache_check
def _published_bundle_is_valid(*, fetch_missing_assets: bool = False) -> bool:
    """Validate a downloaded/published release bundle without local raw IEDB/CEDAR CSVs (#1177).

    Published CI/release bundles carry ``ci_corpus_manifest_version``,
    ``files`` (filename -> ``{sha256, size_bytes}``), and ``curation_inputs``
    (curation key -> ``{sha256, size}``) in ``observations_meta.json``.
    """
    meta = _meta_path()
    if not meta.exists():
        return False
    try:
        stored = json.loads(meta.read_text())
    except json.JSONDecodeError:
        return False
    if "ci_corpus_manifest_version" not in stored:
        return False
    if stored.get("artifact_version") != _OBSERVATIONS_ARTIFACT_VERSION:
        return False
    from .provenance import SCHEMA_VERSION

    contract = stored.get("provenance", {})
    if contract.get("schema_version") != SCHEMA_VERSION:
        return False
    if not {"contributors", "indexes", "sources"} <= contract.keys():
        return False

    for required in (
        _observations_path(),
        _binding_path(),
        _other_assays_path(),
        _bulk_proteomics_path(),
        _line_expression_path(),
        dataset_path("observation_contributors.parquet", root=data_dir()),
        *(dataset_path(name, root=data_dir()) for name in SUMMARY_FILES),
    ):
        if not required.exists():
            return False

    files = stored.get("files")
    if not isinstance(files, dict) or not files:
        return False
    for filename, info in files.items():
        if not isinstance(info, dict):
            return False
        target = dataset_path(filename, root=data_dir())
        if not target.exists():
            return False
        expected_size = info.get("size_bytes")
        if expected_size is not None and target.stat().st_size != expected_size:
            return False

    stored_curation = stored.get("curation_inputs")
    if not isinstance(stored_curation, dict):
        return False
    current_curation = _curation_fingerprints(fetch_missing_assets=fetch_missing_assets)
    return _sources_match(stored_curation, current_curation, contract.get("sources"))


@dataset_snapshot()
def _cache_meta() -> dict:
    """Load the observations_meta.json for user-facing info."""
    meta = _meta_path()
    if meta.exists():
        return json.loads(meta.read_text())
    return {}


# Compress repeated labels before concatenating large frames. Pandas preserves
# categorical dtypes through Parquet, so readers may need to expand a column
# before assigning new labels. Keep free-form and multi-value fields as strings.
_CATEGORICAL_BUILD_COLUMNS: tuple[str, ...] = (
    "source",
    "mhc_class",
    "mhc_class_reported",
    "mhc_class_source",
    "mhc_species",
    "mhc_species_source",
    "mhc_restriction",
    "mhc_allele_provenance",
    "restriction_evidence",
    "mhc_restriction_evidence_code",
    "allele_resolution",
    "serotype",
    "serotype_source",
    "host",
    "host_sex",
    "host_age",
    "host_geolocation",
    "iedb_modifications",
    "reference_journal",
    "process_type",
    "in_vitro_process_type",
    "disease",
    "disease_stage",
    "source_tissue",
    "cell_name",
    "cell_line_name",
    "cell_type",
    "culture_condition",
    "assay_method",
    "assay_modality",
    "assay_modality_source",
    "ms_outcome_status",
    "ms_confidence_tier",
    "ms_id_evidence",
    "response_measured",
    "measurement_units",
    "measurement_inequality",
    "qualitative_measurement",
    "species",
    "source_organism",
)

# High-repetition read-only metadata columns kept dictionary-encoded in RAM
# during the build (-2.8 GB live RAM on 6M+ rows) and cast back to plain Arrow
# string per row-group batch on Parquet write so on-disk schemas stay unchanged (#1222).
_BUILD_TEMP_DICTIONARY_COLUMNS: tuple[str, ...] = (
    *ASSAY_TYPE_COLUMNS,
    "mhc_restriction_evidence_iri",
    "epitope_object_type_raw",
    "epitope_comments",
    "ligand_type",
    "reference_authors",
    "reference_title",
    "antigen_processing_comments",
    "assay_location_in_reference",
)
_SCAN_DICTIONARY_COLUMNS: frozenset[str] = frozenset(
    (*_CATEGORICAL_BUILD_COLUMNS, *_BUILD_TEMP_DICTIONARY_COLUMNS)
)

#: ``promote_options`` for the cross-source ``pa.concat_tables`` calls below.
#:
#: Each of the 28 columns above is compressed to a pandas ``category`` — and
#: therefore an Arrow ``dictionary`` — independently per source partition
#: (IEDB, CEDAR), so pyarrow's dictionary-index width is chosen from *that
#: partition's own* distinct-value count: <=127 categories fits ``int8``,
#: more needs ``int16``.  ``"default"`` promotes null-typed/missing columns
#: but does not reconcile two dictionaries of the same value type at
#: different index widths, and raises ``ArrowTypeError`` the moment one
#: source's cardinality crosses the ``int8`` boundary and another's doesn't
#: (#478).  ``"permissive"`` does the same null/missing promotion *and*
#: widens mismatched-but-compatible types (dictionary index width, integer
#: width, string vs large_string, ...) to a common denominator — it still
#: rejects a genuine mismatch like ``int64`` vs ``string``, so this is not a
#: relaxation of the schema check, only of the width it insists on.
_CONCAT_PROMOTE_OPTIONS = "permissive"


def _compress_categoricals(df: pd.DataFrame, *, strict: bool = False) -> None:
    """In-place ``object → category`` for low-cardinality string columns.

    No-op for columns not present (unless ``strict=True``) or already
    non-object.  Mutates the frame.

    Parameters
    ----------
    strict
        Raise ``KeyError`` if any column listed in
        :data:`_CATEGORICAL_BUILD_COLUMNS` is missing from ``df``.  Use
        on the full post-concat observations frame so a typo in the
        allowlist (e.g. ``"mhc_clas"``) fails loudly instead of silently
        no-op'ing.  Default ``False`` to keep the helper safe to call on
        per-source partitions where some columns may be absent.
    """
    if df.empty:
        return
    if strict:
        missing = [c for c in _CATEGORICAL_BUILD_COLUMNS if c not in df.columns]
        if missing:
            raise KeyError(
                f"_compress_categoricals(strict=True): missing columns {missing}; "
                "either fix the typo in _CATEGORICAL_BUILD_COLUMNS or call with strict=False."
            )
    for col in _CATEGORICAL_BUILD_COLUMNS:
        if col not in df.columns:
            continue
        # ``is_string_dtype`` covers ``object``, pandas ``StringDtype``,
        # and Arrow-backed string dtypes — newer pandas versions infer
        # ``str`` dtype by default for plain string columns, so an
        # ``== "object"`` check would silently skip them.  Already-
        # categorical columns return False (they're a separate dtype),
        # which is what we want for idempotence.
        if pd.api.types.is_string_dtype(df[col]) and df[col].dtype.name != "category":
            series = df[col].astype("category")
            # Pre-add ``""`` to the category set so downstream ``fillna("")``
            # idioms (export.py, supplement.py, scanner.py) don't raise the
            # categorical out-of-category ``TypeError`` when the column had
            # no empty strings in source data.  Same bug class as v1.30.41 /
            # v1.30.43; fixing systemically here avoids the whack-a-mole of
            # patching every individual fillna site.
            if "" not in series.cat.categories:
                series = series.cat.add_categories([""])
            df[col] = series
        elif isinstance(df[col].dtype, pd.CategoricalDtype) and "" not in df[col].cat.categories:
            df[col] = df[col].cat.add_categories([""])


def _concat_preserving_categoricals(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Concatenate ``right`` onto ``left`` without expanding categorical columns to strings (#1222)."""
    if right.empty:
        return left
    if left.empty:
        return right.reset_index(drop=True)
    import numpy as np

    right_aligned = right.copy()
    for col in left.columns:
        if not isinstance(left[col].dtype, pd.CategoricalDtype):
            continue
        left_cats = left[col].cat.categories
        if col not in right_aligned.columns:
            right_aligned[col] = pd.Categorical.from_codes(
                np.full(len(right_aligned), -1, dtype=np.int32),
                categories=left_cats,
            )
            continue
        right_col = right_aligned[col]
        if isinstance(right_col.dtype, pd.CategoricalDtype):
            if right_col.cat.categories.equals(left_cats):
                continue
            r_vals = right_col.astype("string")
        elif pd.api.types.is_string_dtype(right_col) or right_col.dtype == object:
            r_vals = right_col.astype("string")
        else:
            continue
        r_non_null = r_vals.dropna().unique().tolist()
        existing_set = set(left_cats.tolist())
        extras = [v for v in r_non_null if v not in existing_set]
        if extras:
            left[col] = left[col].cat.add_categories(extras)
            left_cats = left[col].cat.categories
        right_aligned[col] = pd.Categorical(r_vals, categories=left_cats)
    return pd.concat([left, right_aligned], ignore_index=True)


#: Scheme + host of an IRI.  Stripped before the dedup comparison so the
#: same assay matches whichever database served it.
_IRI_ORIGIN_RE = r"^https?://[^/]+"


def _union_columns(frames) -> list[str]:
    """Ordered union of the columns across ``frames``."""
    out: list[str] = []
    for frame in frames:
        for col in frame.columns:
            if col not in out:
                out.append(col)
    return out


#: Unified IEDB/CEDAR columns audited for cross-source consistency and
#: non-empty backfill when an assay appears in multiple exports (#1064).
_CROSS_SOURCE_CONSISTENCY_COLUMNS: tuple[str, ...] = (
    # The ECO IRI is provider-specific. Never infer or backfill a missing IRI.
    "mhc_restriction_evidence_code",
    "host_sex",
    "host_geolocation",
    "n_subjects_tested",
    "n_subjects_responded",
    "response_frequency_pct",
    "pdb_id",
    "reference_year",
    "epitope_start_pos",
    "epitope_end_pos",
    "iedb_modifications",
    "iedb_modified_residues",
    "source_molecule",
    "molecule_parent",
)


def audit_and_reconcile_cross_source_duplicates(
    df: pd.DataFrame,
    key: pd.Series,
    identified_mask: pd.Series,
) -> dict[str, int]:
    """Audit cross-source consistency across duplicate assay IRIs and backfill
    blank winner fields from secondary sources (#1064).

    Modifies ``df`` in place only to fill empty/NA cells on the winning
    (first-seen) row when a duplicate source row provides a non-empty value.
    Returns ``{column: n_conflicting_keys}`` for keys where two sources supply
    distinct non-empty values for the same assay.
    """
    conflicts: dict[str, int] = {}
    dup_mask = identified_mask & key.duplicated(keep=False)
    if not dup_mask.any():
        return conflicts

    winners = identified_mask & ~key.duplicated(keep="first")
    dup_keys = key.loc[dup_mask]

    for col in _CROSS_SOURCE_CONSISTENCY_COLUMNS:
        if col not in df.columns:
            continue
        series = df.loc[dup_mask, col]
        if pd.api.types.is_numeric_dtype(series):
            non_empty = series.notna()
            if not non_empty.any():
                continue
            vals = series.loc[non_empty]
            k_ne = dup_keys.loc[non_empty]
            # Count keys with >1 distinct non-empty value across sources.
            n_uniq = vals.groupby(k_ne, sort=False).nunique()
            n_conf = int((n_uniq > 1).sum())
            if n_conf:
                conflicts[col] = n_conf
            # Backfill NA winner cells from first non-empty duplicate value.
            winner_na = winners & df[col].isna()
            if winner_na.any():
                first_vals = vals.groupby(k_ne, sort=False).first()
                targets = winner_na & key.isin(first_vals.index)
                if targets.any():
                    df.loc[targets, col] = key.loc[targets].map(first_vals)
        else:
            as_str = series.astype("string").fillna("").str.strip()
            non_empty = as_str.ne("")
            if not non_empty.any():
                continue
            vals = as_str.loc[non_empty]
            k_ne = dup_keys.loc[non_empty]
            n_uniq = vals.groupby(k_ne, sort=False).nunique()
            n_conf = int((n_uniq > 1).sum())
            if n_conf:
                conflicts[col] = n_conf
            winner_str = df[col].astype("string").fillna("").str.strip()
            winner_blank = winners & winner_str.eq("")
            if winner_blank.any():
                first_vals = vals.groupby(k_ne, sort=False).first()
                targets = winner_blank & key.isin(first_vals.index)
                if targets.any():
                    mapped = key.loc[targets].map(first_vals)
                    if isinstance(df[col].dtype, pd.CategoricalDtype):
                        df[col] = df[col].astype("object")
                    df.loc[targets, col] = mapped
    return conflicts


def _drop_duplicate_iris(df: pd.DataFrame, label: str, *, provenance=None) -> pd.DataFrame:
    """Drop cross-source duplicates by ``assay_iri`` (#146).

    Replaces the prior per-source-loop ``ms_seen_iris: set[str]`` Python
    set, which held all ~4 M IRIs as ``str`` objects (~300 MB).  Doing
    the dedup post-concat with ``drop_duplicates(keep="first")`` is
    pandas-vectorized and uses an ephemeral hash table; the concat
    order (IEDB before CEDAR) preserves the prior "IEDB wins" tie-break.

    Falls back to ``reference_iri`` for rows missing ``assay_iri``,
    which is unusual but possible during partial rebuilds from older
    intermediates.

    IRIs are compared by path, not raw string.  IEDB and CEDAR publish
    the same assay under different scheme *and* host —
    ``http://www.iedb.org/assay/25034276`` vs
    ``https://cedar.iedb.org/assay/25034276`` — so the raw strings never
    collided and every shared assay was counted twice (#351).  Stripping
    the origin is a no-op when both sources already agree on a host.
    """
    if df.empty:
        return df
    if "assay_iri" in df.columns:
        primary = df["assay_iri"].fillna("").astype(str)
        if "reference_iri" in df.columns:
            ref = df["reference_iri"].fillna("").astype(str)
            primary = primary.where(primary.ne(""), ref)
    elif "reference_iri" in df.columns:
        primary = df["reference_iri"].fillna("").astype(str)
    else:
        return df
    # Compare by path so the same assay matches across IEDB / CEDAR
    # hosts (#351).  Non-IRI values are left untouched.
    primary = primary.str.strip().str.replace(_IRI_ORIGIN_RE, "", regex=True)
    # Per-donor split rows (#236) share assay_iri but differ in
    # ``attributed_sample_label`` — fold the label into the dedup key so
    # the split survives.  Empty label (non-attributed rows) preserves
    # the original behavior.
    if "attributed_sample_label" in df.columns:
        sample_label = df["attributed_sample_label"].fillna("").astype(str)
        key = primary.str.cat(sample_label, sep="\x1f")
    else:
        key = primary
    # Keep CEDAR annotations on the IEDB winner of the same assay and donor arm.
    # A reference IRI identifies a publication and cannot establish shared claims.
    if "epitope_mutation_raw" in df and "assay_iri" in df:
        claimed = df["epitope_mutation_raw"].fillna("").ne("") & df["assay_iri"].fillna("").ne("")
        if claimed.any():
            winners = ~key.duplicated() & df["assay_iri"].fillna("").ne("")
            for col in ("epitope_mutation_raw", "cedar_parent_raw", "cedar_source_molecule_raw"):
                if col not in df:
                    continue
                values = df.loc[claimed, col].groupby(key[claimed], sort=False).first()
                targets = winners & key.isin(values.index)
                df.loc[targets, col] = key[targets].map(values)
    before = len(df)
    identified = primary.ne("")
    cross_conflicts = audit_and_reconcile_cross_source_duplicates(df, key, identified)
    if cross_conflicts:
        print(f"  Cross-source field conflicts on shared {label} IRIs: {cross_conflicts}")
    if provenance is not None and "provenance_id" in df:
        missing_assay = (
            df["assay_iri"].astype("string").fillna("").str.strip().eq("")
            if "assay_iri" in df
            else pd.Series(True, index=df.index)
        )
        provenance.retain_duplicates(
            df.loc[identified, ["provenance_id"]],
            key.loc[identified],
            "database_copy",
            uncertain_keys=set(key.loc[identified & missing_assay]),
        )
    # ``Series.duplicated`` is the boolean-mask analog of ``drop_duplicates``;
    # avoids round-tripping through a temporary ``_iri_key`` column.
    keep_mask = primary.eq("") | ~key.duplicated(keep="first")
    if not keep_mask.all():
        df = df[keep_mask].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        for col in _BUILD_TEMP_DICTIONARY_COLUMNS:
            if col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype):
                df[col] = df[col].cat.remove_unused_categories()
        print(f"  Deduplicated {dropped:,} {label} rows by assay_iri (cross-source overlap)")
    return df


def _drop_supplementary_duplicates(
    supp: pd.DataFrame, obs: pd.DataFrame, *, provenance=None
) -> pd.DataFrame:
    """Anti-join supplementary rows against IEDB/CEDAR rows on
    ``(peptide, mhc_restriction, pmid, peptidoform)`` — IEDB/CEDAR wins when the
    identity is shared (#45 supplements are intentionally redundant
    when the paper is also in IEDB).

    Replaces an earlier ``set(zip(...))`` Python set that held ~4 M
    tuples (~800 MB).  ``pandas.merge(indicator=True)`` runs the same
    hash-join in C without materializing a Python set.

    Three correctness guards baked in:

    1. Empty ``obs`` (no IEDB/CEDAR rows scanned) → synthesize an
       empty key frame so ``.merge`` returns ``supp`` unchanged
       instead of raising ``KeyError`` on missing columns.
    2. ``peptide`` / ``mhc_restriction`` may be categorical on obs and
       object on supp → cast both to ``str`` so the join keys share
       dtype.
    3. ``pmid`` may be ``Int64`` on one side and Python ``int`` /
       object on the other → normalize to ``Int64`` on both sides
       so ``1`` (int) doesn't silently miss ``1`` (Int64).  The
       full-frame ``pmid → Int64`` cast in :func:`build_observations`
       happens AFTER this dedup, so we align dtypes locally here.

    Returns
    -------
    pd.DataFrame
        Filtered ``supp`` with the merge indicator column dropped and
        the index reset.
    """
    if supp.empty:
        return supp
    from .supplement_peptidoforms import peptidoform_keys

    supp = supp.assign(_peptidoform_key=peptidoform_keys(supp))
    if not obs.empty:
        obs = obs.assign(_peptidoform_key=peptidoform_keys(obs))
    join_cols = ["peptide", "mhc_restriction", "pmid", "_peptidoform_key"]
    if obs.empty:
        obs_keys = pd.DataFrame({c: pd.Series(dtype="object") for c in join_cols})
    else:
        obs_keys = (
            obs[join_cols]
            .drop_duplicates()
            .assign(
                peptide=lambda d: d["peptide"].astype(str),
                mhc_restriction=lambda d: d["mhc_restriction"].astype("string").fillna(""),
                pmid=lambda d: pd.to_numeric(d["pmid"], errors="coerce").astype("Int64"),
            )
        )
    supp = supp.astype({"peptide": str, "mhc_restriction": str})
    supp["pmid"] = pd.to_numeric(supp["pmid"], errors="coerce").astype("Int64")
    if provenance is not None and not obs.empty and "provenance_id" in obs:
        candidates = obs[[*join_cols, "provenance_id"]].assign(
            peptide=lambda d: d["peptide"].astype(str),
            mhc_restriction=lambda d: d["mhc_restriction"].astype("string").fillna(""),
            pmid=lambda d: pd.to_numeric(d["pmid"], errors="coerce").astype("Int64"),
        )
        matches = supp[[*join_cols, "provenance_id"]].merge(candidates, on=join_cols)
        for source, target in matches[["provenance_id_x", "provenance_id_y"]].itertuples(
            index=False, name=None
        ):
            provenance.redirect(source, target, "supplementary_overlap")
    return (
        supp.merge(obs_keys, on=join_cols, how="left", indicator=True)
        .query("_merge == 'left_only'")
        .drop(columns=["_merge", "_peptidoform_key"])
        .reset_index(drop=True)
    )


def _drop_masked_rows(
    df: pd.DataFrame, mask: pd.Series, label: str, what: str, reason: str, *, top_n: int = 5
) -> pd.DataFrame:
    """Shared skeleton for a "drop these rows and print an audit trail" filter.

    Prints the drop count and the top-``top_n`` PMIDs affected, matching the
    other per-PMID print loops in this module. Factored out of
    :func:`_drop_short_mhc2_rows` and :func:`_drop_excluded_from_ms` (#471),
    which had drifted to duplicate the print-and-filter shape while only one
    of the two capped its per-PMID breakdown.
    """
    n_drop = int(mask.sum())
    if n_drop == 0:
        return df
    print(f"  Dropped {n_drop:,} {what} from {label} ({reason})")
    if "pmid" in df.columns:
        for pmid, n in df.loc[mask, "pmid"].value_counts().head(top_n).items():
            print(f"    PMID {pmid}: {n:,} rows")
    return df[~mask].reset_index(drop=True)


def _drop_short_mhc2_rows(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Apply the short elution QC rule to MS observations only (#122)."""
    mask = short_class_ii_mask(df)
    return _drop_masked_rows(df, mask, label, "short MHC-II rows", "peptide < 12 aa, #122")


def _drop_excluded_from_ms(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Drop rows from studies curated as *not* MS elution experiments.

    A curator who reads a paper and concludes it is a yeast-display
    selection, a peptide microarray, a computational prediction, or a
    refolding / crystallography experiment sets ``exclude_from_ms`` on
    the study.  IEDB does not always flag those rows as binding assays,
    so they land on the MS side of the ``is_binding_assay`` fork and sit
    in a corpus whose premise is MS-observed eluted ligands.  The flag
    was documented and curated on 11 studies for a long time with no
    reader at all (#444).

    Call this on the MS frame ONLY.  The exclusion says "this is not an
    elution experiment", not "distrust this publication": these studies
    measure real peptide-MHC binding, and their ``binding.parquet`` rows
    are deliberately kept.  Prints the drop count and the top-5 per-PMID
    breakdown so the corpus change is auditable in the build log.
    """
    if df.empty or "pmid" not in df.columns:
        return df
    from .curation import ms_excluded_pmids

    excluded = ms_excluded_pmids()
    if not excluded:
        return df
    mask = df["pmid"].isin(excluded)
    return _drop_masked_rows(df, mask, label, "rows", "curated exclude_from_ms, #444")


def _report_mhc_identity_summary(df: pd.DataFrame, label: str) -> None:
    """Print high-signal MHC corrections made by the shared resolver."""
    if df.empty:
        return
    corrected = (
        int(df["mhc_class_corrected"].fillna(False).astype(bool).sum())
        if "mhc_class_corrected" in df.columns
        else 0
    )
    conflicts = (
        int(df["mhc_species_context_disagrees"].fillna(False).astype(bool).sum())
        if "mhc_species_context_disagrees" in df.columns
        else 0
    )
    print(
        f"  {label} MHC identity: {corrected:,} class corrections; {conflicts:,} context conflicts"
    )
    if corrected:
        corrected_rows = df[df["mhc_class_corrected"].fillna(False).astype(bool)]
        for restriction, n_records in (
            corrected_rows["mhc_restriction"].value_counts().head(5).items()
        ):
            print(f"    class corrected {restriction}: {n_records:,} rows")
    if conflicts:
        conflict_rows = df[df["mhc_species_context_disagrees"].fillna(False).astype(bool)]
        for restriction, n_records in (
            conflict_rows["mhc_restriction"].value_counts().head(5).items()
        ):
            print(f"    context conflict {restriction}: {n_records:,} rows")


def _validate_mhc_tokens(obs: pd.DataFrame, binding: pd.DataFrame, other=None) -> pd.DataFrame:
    """Audit all MHC token surfaces and reject newly unrecognized values."""
    from .qc import mhc_token_audit

    frames = {"ms": obs, "binding": binding}
    if other is not None:
        frames["other"] = other
    audit = mhc_token_audit(evidence_frames=frames)
    if audit.empty:
        print("  MHC token audit: no findings")
        return audit
    status_counts = audit.groupby("status", observed=True)["n_records"].sum().sort_index()
    summary = "; ".join(f"{status}={int(count):,}" for status, count in status_counts.items())
    print(f"  MHC token audit: {summary}")
    unknown = audit[audit["status"] == "unrecognized"]
    if not unknown.empty:
        tokens = ", ".join(sorted(unknown["token"].astype(str).unique()))
        raise RuntimeError(
            "Unrecognized MHC tokens found across evidence and curation: "
            f"{tokens}. Run 'hitlist qc mhc-tokens' for provenance and either fix the source "
            "or add a reviewed, documented classification."
        )
    return audit


def build_observations(
    with_flanking: bool = True,
    proteome_release: int = 112,
    force: bool = False,
    fetch_missing_proteomes: bool = True,
    use_uniprot_search: bool = False,
    build_mappings: bool = True,
    include_line_expression: bool = True,
    include_systemhc_atlas: bool = False,
) -> Path:
    """Build the unified observations table from IEDB + CEDAR.

    Scans each registered source CSV through the full classification
    pipeline (YAML overrides, tissue categories, mono-allelic detection),
    deduplicates by assay IRI, and writes ``observations.parquet``.

    By default also builds the peptide→protein mappings sidecar
    (``peptide_mappings.parquet``) which preserves multi-mapping so that
    paralog attribution (MAGEA1/A4/A10/A12), repeat regions, and
    cross-proteome hits are not collapsed.

    Parameters
    ----------
    with_flanking
        Deprecated.  Retained for backward compat — the mapping sidecar
        now always includes flanking sequences.  Only disables mapping
        entirely when set to False AND ``build_mappings`` is False.
    proteome_release
        Ensembl release for Ensembl-supported species (default 112).
    force
        Rebuild even if cache is valid.
    fetch_missing_proteomes
        Auto-download reference proteomes for any species present in
        the observations.  Default True.
    build_mappings
        Build ``peptide_mappings.parquet`` sidecar (default True).  Adds
        ~5-10 min to the build on the first run (cached after that).

    Returns
    -------
    Path
        Path to the positive MHC ligand MS parquet.  The binding
        index is written alongside at ``binding.parquet``.
    """
    from .curation import _clear_curation_caches
    from .dataset import (
        FLANK_SUMMARY_FILES,
        INDEX_FILES,
        MAPPING_FILES,
        MS_LIGAND_FILE,
        SUMMARY_FILES,
        publish_dataset,
    )
    from .provenance import ContributorCollector, file_digest

    # A rebuild in a long-lived Python process must use the same current
    # curation whose fingerprints will be written into its metadata.
    _clear_curation_caches()
    paths = (
        _source_paths(include_systemhc_atlas=True) if include_systemhc_atlas else _source_paths()
    )
    if not paths:
        raise FileNotFoundError(
            "No IEDB/CEDAR data registered. Use: hitlist data register iedb /path/to/file.csv"
        )

    if not force and _cache_is_valid(
        paths,
        with_flanking=with_flanking,
        include_line_expression=include_line_expression,
    ):
        out_path = _observations_path()
        binding_out = _binding_path()
        if build_mappings:
            # The observations and mappings artifacts have independent cache
            # contracts. A package upgrade can change mapping semantics while
            # the source parquets remain byte-for-byte current (#404), so the
            # observations fast path must still validate/rebuild the sidecar.
            from .mappings import build_peptide_mappings

            build_peptide_mappings(
                release=proteome_release,
                fetch_missing=fetch_missing_proteomes,
                use_uniprot=use_uniprot_search,
                force=False,
            )
        meta = _cache_meta()
        size_mb = out_path.stat().st_size / 1e6 if out_path.exists() else 0
        print(f"Observations already built ({meta.get('n_rows', '?'):,} rows, {size_mb:.1f} MB)")
        print(f"  Path:          {out_path}")
        print(f"  With flanking: {meta.get('with_flanking', False)}")
        print(f"  Peptides:      {meta.get('n_peptides', '?'):,}")
        print(f"  Alleles:       {meta.get('n_alleles', '?'):,}")
        print(f"  Species:       {meta.get('n_species', '?')}")
        if binding_out.exists():
            b_size = binding_out.stat().st_size / 1e6
            print(
                f"  Binding index: {meta.get('n_binding_rows', '?'):,} rows, "
                f"{b_size:.1f} MB → {binding_out}"
            )
        print("\nUse --force to rebuild.")
        return _observations_path()

    # Resolve symlinks upfront before hashing multi-GB inputs so broken or non-regular
    # targets fail immediately and datacache.materialize() (O_NOFOLLOW) receives regular
    # file paths (#954). Keep original registered paths for freshness fingerprints/metadata.
    resolved_paths: dict[str, Path] = {}
    for name, path in paths.items():
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(
                f"Registered source {name!r} at {path} resolved to {resolved}, "
                "which is not a regular file"
            )
        resolved_paths[name] = resolved

    fingerprints = _source_fingerprints(paths, include_line_expression=include_line_expression)
    sources = {
        name: {
            "path": str(resolved),
            "sha256": (digest := file_digest(resolved))["sha256"],
            "size": digest["size_bytes"],
        }
        for name, resolved in resolved_paths.items()
    }

    def build(copied_paths):
        with ContributorCollector() as provenance:
            _build_observations(
                copied_paths,
                _observations_path(),
                _binding_path(),
                with_flanking,
                proteome_release,
                force,
                fetch_missing_proteomes,
                use_uniprot_search,
                build_mappings,
                provenance,
                include_line_expression=include_line_expression,
            )
        if (
            _source_fingerprints(paths, include_line_expression=include_line_expression)
            != fingerprints
        ):
            raise RuntimeError("Dataset inputs changed during the build; retry with stable sources")
        # The scanner reads datacache-owned copies. Freshness and source locators
        # refer to the registered originals, never deleted staging paths.
        metadata = json.loads(_meta_path().read_text())
        metadata["sources"] = fingerprints
        for name, path in paths.items():
            metadata["provenance"]["sources"][name]["path"] = str(path)
        _meta_path().write_text(json.dumps(metadata, indent=2, default=str) + "\n")

    files = (
        *INDEX_FILES,
        *SUMMARY_FILES,
        *(MAPPING_FILES + FLANK_SUMMARY_FILES if build_mappings else ()),
    )
    published = publish_dataset(
        sources,
        files,
        build,
        root=data_dir(),
        options={
            "artifact_version": _OBSERVATIONS_ARTIFACT_VERSION,
            "proteome_release": proteome_release,
            "build_mappings": build_mappings,
            "fetch_missing_proteomes": fetch_missing_proteomes,
            "use_uniprot_search": use_uniprot_search,
            "include_line_expression": include_line_expression,
            "include_systemhc_atlas": include_systemhc_atlas,
        },
    )
    print(f"Published complete dataset: {published[MS_LIGAND_FILE].parent}")
    return published[MS_LIGAND_FILE]


def build_mhc_bundle(
    with_flanking: bool = True,
    proteome_release: int = 112,
    force: bool = False,
    fetch_missing_proteomes: bool = True,
    use_uniprot_search: bool = False,
    build_mappings: bool = True,
    include_line_expression: bool = True,
    include_systemhc_atlas: bool = False,
) -> Path:
    """Build the multi-table MHC evidence bundle (MS elution, binding, other, samples, mappings) (#1035).

    Canonical explicit name for :func:`build_observations`.
    """
    return build_observations(
        with_flanking=with_flanking,
        proteome_release=proteome_release,
        force=force,
        fetch_missing_proteomes=fetch_missing_proteomes,
        use_uniprot_search=use_uniprot_search,
        build_mappings=build_mappings,
        include_line_expression=include_line_expression,
        include_systemhc_atlas=include_systemhc_atlas,
    )


def _scan_source_tables(
    name,
    path,
    provenance,
    *,
    known_assays=None,
    byte_range: tuple[int, int] | None = None,
    start_row_number: int = 1,
    source_digest: dict[str, str | int] | None = None,
):
    """Stream-scan one source directly into partitioned Arrow Tables (#1222)."""
    from .scanner import scan_partitioned_tables

    if byte_range is None:
        print(f"Scanning {name} ({path.name})...")
    ms_table, binding_table, other_table, empty_schema, (n_ms, n_binding, n_other) = (
        scan_partitioned_tables(
            name,
            path,
            provenance=provenance,
            known_assays=known_assays,
            dictionary_columns=_SCAN_DICTIONARY_COLUMNS,
            byte_range=byte_range,
            start_row_number=start_row_number,
            source_digest=source_digest,
        )
    )
    if byte_range is None:
        skipped = getattr(known_assays, "skipped_count", 0) if known_assays is not None else 0
        if skipped:
            print(
                f"  {n_ms:,} MS + {n_binding:,} binding + {n_other:,} other assay rows from {name} "
                f"(redirected {skipped:,} cross-source duplicates early)"
            )
        else:
            print(
                f"  {n_ms:,} MS + {n_binding:,} binding + {n_other:,} other assay rows from {name}"
            )
    return (ms_table, binding_table, other_table, empty_schema)


def _build_aux_table_worker(kind: str, data_directory: str, staging_directory: str) -> None:
    """Build an independent bundle table inside the active staging directory (#1737)."""
    from .dataset import _stage
    from .downloads import set_data_dir

    root = Path(data_directory).absolute()
    set_data_dir(root)
    with _stage(Path(staging_directory), root):
        if kind == "bulk_proteomics":
            build_bulk_proteomics(verbose=False)
        elif kind == "line_expression":
            if build_line_expression is _ORIG_BUILD_LINE_EXPRESSION:
                _build_line_expression_streaming(verbose=False)
            else:
                build_line_expression(verbose=False)
        else:
            raise ValueError(f"Unknown auxiliary build target: {kind!r}")


def _should_parallel_aux_builds(paths: dict[str, Path]) -> bool:
    """Run bulk_proteomics + line_expression concurrently during large staged builds (#1737)."""
    from ._source_scan import _available_cpus, _min_chunk_bytes
    from .dataset import is_staging

    mode = os.environ.get("HITLIST_PARALLEL_AUX_BUILDS", "auto").strip().lower()
    if mode in {"0", "false", "no", "off"}:
        return False
    if not is_staging(root=data_dir()):
        return False
    # Preserve in-process monkeypatches used by unit tests.
    if (
        build_bulk_proteomics is not _ORIG_BUILD_BULK_PROTEOMICS
        or build_line_expression is not _ORIG_BUILD_LINE_EXPRESSION
    ):
        return False
    if mode == "force":
        return True
    if _available_cpus() < 2:
        return False
    total_bytes = 0
    for p in paths.values():
        with contextlib.suppress(OSError):
            total_bytes += Path(p).stat().st_size
    return total_bytes >= _min_chunk_bytes()


def _build_observations(
    paths,
    out_path,
    binding_out,
    with_flanking,
    proteome_release,
    force,
    fetch_missing_proteomes,
    use_uniprot_search,
    build_mappings,
    provenance,
    *,
    include_line_expression: bool = True,
):
    import pyarrow as pa

    # Buffer per-source partitions as pyarrow Tables, not pandas frames.
    # Two reasons:
    #
    # 1. Arrow's string array uses an offset+char-buffer layout (~10 bytes /
    #    cell) instead of pandas' object dtype (~50-100 bytes / cell with
    #    full Python ``str`` overhead).  Holding 4 partitions as Arrow
    #    saves ~5-10x vs holding them as pandas DataFrames.
    # 2. ``pa.concat_tables`` is zero-copy when schemas match — it just
    #    chains the input chunk arrays.  Replaces the ``pd.concat`` 2x
    #    transient peak that allocated a fresh union frame.
    #
    # We only convert back to pandas at the very end of the merge phase
    # (post-supplementary, before the gene-annotation merge), since
    # downstream pandas consumers (mappings build, supplement dedup) need
    # a DataFrame.  Categorical compression is applied at that boundary.
    ms_tables: list[pa.Table] = []
    binding_tables: list[pa.Table] = []
    other_tables: list[pa.Table] = []
    empty_schema = pd.DataFrame()

    from ._source_scan import scan_sources

    if any(k in paths for k in ("iedb", "cedar")):
        for _, (ms_table, binding_table, other_table, source_schema) in scan_sources(
            paths, provenance
        ):
            if len(source_schema.columns) >= len(empty_schema.columns):
                empty_schema = source_schema
            if ms_table is not None:
                ms_tables.append(ms_table)
            if binding_table is not None:
                binding_tables.append(binding_table)
            if other_table is not None:
                other_tables.append(other_table)

    # Start independent bulk_proteomics + line_expression builds right after
    # multi-core CSV scanning so they overlap with single-threaded dedup,
    # proteome mapping, and parquet writes without competing with scan workers (#1737).
    aux_executor: ProcessPoolExecutor | None = None
    aux_futures: dict[str, Future[None]] = {}
    if _should_parallel_aux_builds(paths):
        if include_line_expression:
            print(
                "\nStarting background builds for bulk_proteomics.parquet and "
                "line_expression.parquet..."
            )
        else:
            print("\nStarting background build for bulk_proteomics.parquet...")
        aux_executor = ProcessPoolExecutor(
            max_workers=2 if include_line_expression else 1,
            mp_context=multiprocessing.get_context("spawn"),
        )
        root_str = str(data_dir())
        stage_str = str(out_path.parent)
        aux_futures["bulk_proteomics"] = aux_executor.submit(
            _build_aux_table_worker, "bulk_proteomics", root_str, stage_str
        )
        if include_line_expression:
            aux_futures["line_expression"] = aux_executor.submit(
                _build_aux_table_worker, "line_expression", root_str, stage_str
            )

    try:
        return _finish_build_observations(
            paths=paths,
            out_path=out_path,
            binding_out=binding_out,
            with_flanking=with_flanking,
            proteome_release=proteome_release,
            force=force,
            fetch_missing_proteomes=fetch_missing_proteomes,
            use_uniprot_search=use_uniprot_search,
            build_mappings=build_mappings,
            provenance=provenance,
            ms_tables=ms_tables,
            binding_tables=binding_tables,
            other_tables=other_tables,
            empty_schema=empty_schema,
            aux_futures=aux_futures,
            include_line_expression=include_line_expression,
        )
    finally:
        if aux_executor is not None:
            aux_executor.shutdown(wait=True, cancel_futures=True)


def _finish_build_observations(
    *,
    paths,
    out_path,
    binding_out,
    with_flanking,
    proteome_release,
    force,
    fetch_missing_proteomes,
    use_uniprot_search,
    build_mappings,
    provenance,
    ms_tables,
    binding_tables,
    other_tables,
    empty_schema,
    aux_futures,
    include_line_expression: bool = True,
):
    import pyarrow as pa

    from .assays import ANNOTATION_COLUMNS, annotate_assays
    from .provenance import contributors_path, file_digest

    stab_df = pd.DataFrame()
    if "netmhcstabpan" in paths:
        stab_df = _scan_netmhcstabpan(paths["netmhcstabpan"], provenance)
        if empty_schema.empty and not len(empty_schema.columns) and not stab_df.empty:
            from .netmhcstabpan import NETMHCSTABPAN_PROVENANCE_COLUMNS

            empty_schema = (
                stab_df.drop(
                    columns=[c for c in NETMHCSTABPAN_PROVENANCE_COLUMNS if c in stab_df.columns]
                )
                .iloc[:0]
                .copy()
            )

    kim_df = pd.DataFrame()
    if "kim2014" in paths:
        kim_df = _scan_kim2014(paths["kim2014"], provenance)
        if empty_schema.empty and not len(empty_schema.columns) and not kim_df.empty:
            from .kim2014 import KIM2014_PROVENANCE_COLUMNS

            empty_schema = (
                kim_df.drop(columns=[c for c in KIM2014_PROVENANCE_COLUMNS if c in kim_df.columns])
                .iloc[:0]
                .copy()
            )

    n43_ba_df = pd.DataFrame()
    if "netmhciipan43_ba" in paths:
        n43_ba_df = _scan_netmhciipan43_ba(paths["netmhciipan43_ba"], provenance)
        if empty_schema.empty and not len(empty_schema.columns) and not n43_ba_df.empty:
            from .binding_sources import NETMHCIIPAN43_BA_PROVENANCE_COLUMNS

            empty_schema = (
                n43_ba_df.drop(
                    columns=[
                        c for c in NETMHCIIPAN43_BA_PROVENANCE_COLUMNS if c in n43_ba_df.columns
                    ]
                )
                .iloc[:0]
                .copy()
            )

    jappe_df = pd.DataFrame()
    if "jappe_2020_thermostability" in paths:
        jappe_df = _scan_jappe_2020(paths["jappe_2020_thermostability"], provenance)

    sysmhc_df = pd.DataFrame()
    if "systemhc_atlas" in paths:
        sysmhc_df = _scan_systemhc_atlas(paths["systemhc_atlas"], provenance)
        if empty_schema.empty and not len(empty_schema.columns) and not sysmhc_df.empty:
            from .systemhc_atlas import SYSTEMHC_PROVENANCE_COLUMNS

            empty_schema = (
                sysmhc_df.drop(
                    columns=[c for c in SYSTEMHC_PROVENANCE_COLUMNS if c in sysmhc_df.columns]
                )
                .iloc[:0]
                .copy()
            )

    if (
        not ms_tables
        and not binding_tables
        and not other_tables
        and stab_df.empty
        and kim_df.empty
        and n43_ba_df.empty
        and jappe_df.empty
        and sysmhc_df.empty
    ):
        raise RuntimeError("No data scanned.")

    # ``pa.concat_tables`` is zero-copy when schemas match (which they do,
    # since both sources came through the same scanner).  ``_CONCAT_PROMOTE_OPTIONS``
    # widens to a common type if any column dtype diverged across sources —
    # see its own docstring; a plain "default" raises on this exact pair of
    # per-source-compressed partitions (#478).
    if ms_tables:
        ms_table = pa.concat_tables(ms_tables, promote_options=_CONCAT_PROMOTE_OPTIONS)
        ms_tables.clear()
        # Cross-source dedup by assay IRI (#146): pyarrow doesn't expose a
        # direct ``drop_duplicates`` so we materialize as pandas here, then
        # compress.  This is the FIRST pandas allocation — peak memory is
        # bounded by the post-dedup obs frame size.
        obs = ms_table.to_pandas()
        del ms_table
        pa.default_memory_pool().release_unused()
        obs = _drop_duplicate_iris(obs, label="MS", provenance=provenance)
        _compress_categoricals(obs, strict=True)
    else:
        obs = empty_schema.copy()

    if binding_tables:
        binding_table = pa.concat_tables(binding_tables, promote_options=_CONCAT_PROMOTE_OPTIONS)
        binding_tables.clear()
        binding = binding_table.to_pandas()
        del binding_table
        pa.default_memory_pool().release_unused()
        binding = _drop_duplicate_iris(binding, label="binding", provenance=provenance)
        _compress_categoricals(binding, strict=True)
    else:
        binding = empty_schema.copy()

    if not stab_df.empty:
        from .netmhcstabpan import deduplicate_netmhcstabpan_against_binding

        retained_stab, stab_summary = deduplicate_netmhcstabpan_against_binding(
            stab_df, binding, provenance=provenance
        )
        del stab_df
        n_stab_dups = stab_summary["n_dropped_confirmed_dtu_duplicates"]
        if n_stab_dups:
            print(
                f"  Deduplicated {n_stab_dups:,} netmhcstabpan rows "
                "(confirmed DTU IEDB stability submission overlap)"
            )
        print(f"  {len(retained_stab):,} rows from netmhcstabpan (binding stability)")
        binding = _concat_preserving_categoricals(binding, retained_stab)
        del retained_stab
        _compress_categoricals(binding)

    if not kim_df.empty:
        from .kim2014 import deduplicate_kim2014_against_binding

        retained_kim, kim_summary = deduplicate_kim2014_against_binding(
            kim_df, binding, provenance=provenance, annotate_binding=True
        )
        del kim_df
        n_kim_dups = kim_summary["n_dropped_verified_duplicates"]
        if n_kim_dups:
            print(
                f"  Deduplicated {n_kim_dups:,} kim2014 rows "
                "(verified exact/rounded IEDB nM overlap)"
            )
        print(f"  {len(retained_kim):,} rows from kim2014 (public class I binding benchmark)")
        binding = _concat_preserving_categoricals(binding, retained_kim)
        del retained_kim
        _compress_categoricals(binding)

    if not n43_ba_df.empty:
        from .binding_sources import deduplicate_netmhciipan43_ba_against_binding

        retained_n43, n43_summary = deduplicate_netmhciipan43_ba_against_binding(
            n43_ba_df, binding, provenance=provenance, annotate_binding=True
        )
        del n43_ba_df
        n_n43_dups = n43_summary["n_dropped_verified_duplicates"]
        if n_n43_dups:
            print(
                f"  Deduplicated {n_n43_dups:,} netmhciipan43_ba rows "
                "(primary IEDB/CEDAR Class II nM overlap)"
            )
        print(
            f"  {len(retained_n43):,} rows from netmhciipan43_ba (public class II binding archive)"
        )
        binding = _concat_preserving_categoricals(binding, retained_n43)
        del retained_n43
        _compress_categoricals(binding)

    if not jappe_df.empty:
        print(
            f"  {len(jappe_df):,} rows from jappe_2020_thermostability (CC-BY 4.0 Tm & paired t1/2)"
        )
        binding = _concat_preserving_categoricals(binding, jappe_df)
        del jappe_df
        _compress_categoricals(binding)

    if not binding.empty:
        from .binding_sources import (
            expand_stability_comparator_arms,
            load_pmc_open_stability_tables,
        )

        before_arms = len(binding)
        binding = expand_stability_comparator_arms(binding)
        added_arms = len(binding) - before_arms
        if added_arms:
            print(f"  Expanded {added_arms:,} paired stability comparator arms (#1242, #1783)")
        pmc_open_df = load_pmc_open_stability_tables(provenance=provenance)
        if not pmc_open_df.empty:
            existing_eids = (
                set(binding["evidence_row_id"].astype("string").fillna("").tolist())
                if "evidence_row_id" in binding.columns
                else set()
            )
            if "source_record_id" in binding.columns:
                existing_eids.update(
                    binding["source_record_id"].astype("string").fillna("").tolist()
                )
            existing_eids.discard("")
            pmc_new = pmc_open_df[~pmc_open_df["evidence_row_id"].isin(existing_eids)]
            if not pmc_new.empty:
                print(
                    f"  {len(pmc_new):,} rows from pmc_open_stability (CC-BY 4.0 Class II & HLA-E stability)"
                )
                binding = _concat_preserving_categoricals(binding, pmc_new)
        _compress_categoricals(binding)

    if other_tables:
        other_table = pa.concat_tables(other_tables, promote_options=_CONCAT_PROMOTE_OPTIONS)
        other_tables.clear()
        other = other_table.to_pandas()
        del other_table
        pa.default_memory_pool().release_unused()
        other = _drop_duplicate_iris(other, label="other assays", provenance=provenance)
        _compress_categoricals(other, strict=True)
    else:
        other = empty_schema.copy()

    # --- Supplementary data (MS only — manually curated from papers) ---
    from .supplement import scan_supplementary

    supp = scan_supplementary(classify_source=True, provenance=provenance)
    if not supp.empty:
        supp["source"] = "supplement"
        if not set(ANNOTATION_COLUMNS) <= set(supp):
            annotate_assays(supp)
        # Keep explicit conflicting/negative supplementary records auditable.
        binding = _concat_preserving_categoricals(binding, supp[supp.is_binding_assay])
        other = _concat_preserving_categoricals(
            other, supp[~(supp.is_ms_observation | supp.is_binding_assay)]
        )
        supp = supp[supp.is_ms_observation].copy()
        before = len(supp)
        supp = _drop_supplementary_duplicates(supp, obs, provenance=provenance)
        dupes = before - len(supp)
        if dupes:
            print(f"  Deduplicated {dupes:,} supplementary rows (already in IEDB/CEDAR)")
        n_supp_added = len(supp)
        obs = _concat_preserving_categoricals(obs, supp)
        del supp
        _compress_categoricals(obs)
        print(f"  {n_supp_added:,} rows from supplementary data (MS)")

    if not sysmhc_df.empty:
        from .systemhc_atlas import (
            SYSTEMHC_PROVENANCE_COLUMNS,
            reconcile_systemhc_against_observations,
        )

        retained_sys, sys_summary = reconcile_systemhc_against_observations(
            sysmhc_df,
            obs,
            min_probability=0.99,
            min_mhc2_length=12,
            provenance=provenance,
        )
        del sysmhc_df
        n_sys_dups = sys_summary["n_matched_same_study"]
        if n_sys_dups:
            print(
                f"  Deduplicated {n_sys_dups:,} systemhc_atlas rows "
                "(already present in IEDB/CEDAR/supplements for same study)"
            )
        n_sys_ms = 0
        n_sys_other = 0
        if not retained_sys.empty:
            drop_prov = [c for c in SYSTEMHC_PROVENANCE_COLUMNS if c in retained_sys.columns]
            retained_sys = retained_sys.drop(columns=drop_prov)
            if not set(ANNOTATION_COLUMNS) <= set(retained_sys):
                annotate_assays(retained_sys)
            # Apply the same positive-MS admission boundary as IEDB/CEDAR and
            # supplements (#665, #1665): keep missing-outcome SysteMHC reanalyses
            # in other_assays.parquet with original outcome, material, and
            # contributor evidence intact rather than promoting them to obs.
            sys_binding = retained_sys[retained_sys.is_binding_assay]
            if not sys_binding.empty:
                binding = _concat_preserving_categoricals(binding, sys_binding)
                _compress_categoricals(binding)
            sys_other = retained_sys[
                ~(retained_sys.is_ms_observation | retained_sys.is_binding_assay)
            ]
            n_sys_other = len(sys_other)
            if not sys_other.empty:
                other = _concat_preserving_categoricals(other, sys_other)
                _compress_categoricals(other)
            sys_ms = retained_sys[retained_sys.is_ms_observation]
            n_sys_ms = len(sys_ms)
            if not sys_ms.empty:
                obs = _concat_preserving_categoricals(obs, sys_ms)
                _compress_categoricals(obs)
        print(
            f"  {len(retained_sys):,} rows from systemhc_atlas "
            f"(prob>=0.99, ms={n_sys_ms:,}, other_assays={n_sys_other:,}, "
            f"within_dup={sys_summary['n_within_systemhc_duplicate']:,}, "
            f"short_mhc2={sys_summary['n_excluded_short_mhc2']:,}, "
            f"synthetic_excluded={sys_summary['n_excluded_synthetic']:,}, "
            f"residual={sys_summary['n_unaccounted_residual']:,})"
        )
        del retained_sys

    # Short class II elutions fail MS QC (#122). Keep binding panel cells,
    # including negatives and modified materials, for separate review (#1470).
    obs = _drop_short_mhc2_rows(obs, "MS observations")
    binding["is_short_class_ii_binding"] = short_class_ii_mask(binding)

    # Honor the curated exclude_from_ms flag (#444).  Applied to the MS
    # frame only and deliberately not to ``binding`` — ``binding`` is the
    # independently classified binding partition of the same scan.
    obs = _drop_excluded_from_ms(obs, "MS observations")

    _report_mhc_identity_summary(obs, "MS")
    _report_mhc_identity_summary(binding, "binding")
    _report_mhc_identity_summary(other, "other assays")
    _validate_mhc_tokens(obs, binding, other)

    print(f"\nMS observations: {len(obs):,} rows")
    if len(obs):
        print(f"  Unique peptides: {obs['peptide'].nunique():,}")
        print(f"  Unique alleles:  {obs['mhc_restriction'].nunique():,}")
        print(f"  Species:         {obs['mhc_species'].nunique()}")
    print(f"Other assay rows: {len(other):,}")
    print(f"Binding rows:    {len(binding):,}")
    if len(binding):
        print(f"  Unique peptides: {binding['peptide'].nunique():,}")
        print(f"  Unique alleles:  {binding['mhc_restriction'].nunique():,}")

    # Fix mixed types for parquet compatibility
    from .related_objects import POSITION_COLUMNS

    for frame in (obs, binding, other):
        # Mixed builds include supplements without a source object field.
        annotate_ligands(frame)
        for int_col in (
            "pmid",
            "n_subjects_tested",
            "n_subjects_responded",
            "reference_year",
            "epitope_start_pos",
            "epitope_end_pos",
            *POSITION_COLUMNS,
            "ms_psm_count",
        ):
            if int_col in frame.columns:
                frame[int_col] = pd.to_numeric(frame[int_col], errors="coerce").astype("Int64")
        for float_col in ("response_frequency_pct", "ms_qvalue", "ms_pep"):
            if float_col in frame.columns:
                frame[float_col] = pd.to_numeric(frame[float_col], errors="coerce").astype(
                    "float64"
                )

    # Build the long-form peptide → protein mappings sidecar, then
    # annotate BOTH parquets with semicolon-joined gene/protein columns.
    # Hold obs/binding in memory so the canonical parquets aren't briefly
    # missing their ``gene_names`` column mid-rebuild (#105).  The
    # mappings build consumes the frames directly via ``obs_override`` /
    # ``binding_override`` instead of re-reading the canonical files.
    if build_mappings:
        from .mappings import (
            _obs_fingerprint,
            build_peptide_mappings,
            mappings_meta_path,
        )

        build_peptide_mappings(
            release=proteome_release,
            fetch_missing=fetch_missing_proteomes,
            use_uniprot=use_uniprot_search,
            force=force,
            obs_override=obs,
            binding_override=binding,
            other_override=other,
        )

        # Issue #238: gene/protein columns are NO LONGER attached to
        # observations.parquet / binding.parquet at build time.  The same
        # information is the authoritative content of peptide_mappings.parquet
        # (one row per peptide x protein); duplicating it onto every obs row
        # cost ~71 MB on the parquet (38.8% of total bytes pre-v1.30.46) and
        # forced a full-frame merge during build that pinned ~1-2 GB of
        # transient memory.
        #
        # Consumers that need ``gene_names`` / ``gene_ids`` / ``protein_ids`` /
        # ``n_source_proteins`` / ``n_source_genes`` columns now get them via a
        # query-time join:
        # ``load_observations`` auto-attaches them when requested in
        # ``columns=`` but absent from the parquet (post-v1.30.46), routing
        # through ``annotate_observations_with_genes`` against the matched-
        # peptides slice of peptide_mappings.parquet.
        print("\nGene/protein columns elided from observations + binding parquets (#238).")
        print("  Source-of-truth: peptide_mappings.parquet")
        print("  Consumers that need gene_names/etc get them via on-demand join at load time.")

    # Atomic rename write (#105): write to a sibling .partial, then rename
    # over the canonical path.  This keeps any prior index in place — and
    # queryable — throughout the rebuild; readers never see a half-written
    # or not-yet-annotated parquet.
    from .bundle_tables import (
        MODALITY_ROW_GROUP_SIZE,
        MODALITY_SORT_COLUMNS,
        _compute_sample_ids_with_patterns,
        narrow_modality_frame,
        write_bundle_summary_tables,
    )
    from .export import attribute_observation_condition_patterns
    from .mhc_genotypes import annotate_allele_set_quality, recover_bundle_allele_sets
    from .peptide_modifications import annotate_ptm_and_contaminant_provenance
    from .perturbation_schema import attach_observation_arm_linkage_from_patterns

    provenance_meta = provenance.write((obs, binding, other), contributors_path())
    precomputed_patterns = attribute_observation_condition_patterns(obs)
    obs = recover_bundle_allele_sets(
        obs,
        patterns_df=precomputed_patterns[0],
        pattern_codes=precomputed_patterns[1],
    )
    obs = annotate_allele_set_quality(
        obs,
        patterns_df=precomputed_patterns[0],
        pattern_codes=precomputed_patterns[1],
    )
    obs = annotate_ptm_and_contaminant_provenance(obs)
    precomputed_attribution = _compute_sample_ids_with_patterns(
        obs,
        include_curated_conditions=True,
        _precomputed_patterns=precomputed_patterns,
    )
    del precomputed_patterns
    temp_string_casts = {col: pa.string() for col in _BUILD_TEMP_DICTIONARY_COLUMNS}
    obs_out = narrow_modality_frame(obs, "ms")
    if obs_out is obs:
        obs_out = obs.copy()
    from .ms_capture import attach_ms_captures
    from .ms_predictions import attach_ms_confidence

    obs_out["sample_id"] = pd.Categorical(precomputed_attribution[0].astype("string"))
    attach_ms_confidence(obs_out)
    attach_ms_captures(obs_out)
    attach_observation_arm_linkage_from_patterns(
        obs_out,
        precomputed_attribution[2],
        precomputed_attribution[3],
    )
    atomic_write_parquet(
        obs_out,
        out_path,
        sort_by=MODALITY_SORT_COLUMNS,
        row_group_size=MODALITY_ROW_GROUP_SIZE,
        column_types=temp_string_casts,
    )
    del obs_out
    pa.default_memory_pool().release_unused()
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    binding_out_df = narrow_modality_frame(binding, "binding")
    atomic_write_parquet(
        binding_out_df,
        binding_out,
        sort_by=MODALITY_SORT_COLUMNS,
        row_group_size=MODALITY_ROW_GROUP_SIZE,
        column_types=temp_string_casts,
    )
    del binding_out_df
    pa.default_memory_pool().release_unused()
    print(f"Wrote {binding_out} ({binding_out.stat().st_size / 1e6:.1f} MB)")
    other_out = _other_assays_path()
    atomic_write_parquet(
        other,
        other_out,
        sort_by=MODALITY_SORT_COLUMNS,
        row_group_size=MODALITY_ROW_GROUP_SIZE,
        column_types=temp_string_casts,
    )
    pa.default_memory_pool().release_unused()
    print(f"Wrote {other_out} ({other_out.stat().st_size / 1e6:.1f} MB)")
    primary_flanks_df = None
    if build_mappings:
        from .host_flanks import HOST_PROTEIN_COLUMNS, HOST_PROTEIN_FILE, write_host_flank_tables
        from .mappings import mappings_meta_path, mappings_path

        protein_path = dataset_path(HOST_PROTEIN_FILE, root=data_dir())
        if not protein_path.exists():
            atomic_write_parquet(
                pd.DataFrame(columns=HOST_PROTEIN_COLUMNS, dtype="string"), protein_path
            )
        proteomes_out = dataset_path("proteomes.parquet", root=data_dir())
        primary_flanks_out = dataset_path("primary_flanks.parquet", root=data_dir())
        if primary_flanks_out.exists() and proteomes_out.exists():
            primary_flanks_df = pd.read_parquet(primary_flanks_out)
        else:
            mp = mappings_path()
            mm = mappings_meta_path()
            mappings_df = pd.read_parquet(mp) if mp.exists() else pd.DataFrame()
            m_meta = json.loads(mm.read_text(encoding="utf-8")) if mm.exists() else {}
            _, primary_flanks_df = write_host_flank_tables(
                mappings_df,
                proteomes_out=proteomes_out,
                primary_flanks_out=primary_flanks_out,
                mappings_meta=m_meta,
                root=data_dir(),
            )

    provenance_meta["indexes"] = {
        "observations": file_digest(out_path),
        "binding": file_digest(binding_out),
        "other_assays": file_digest(other_out),
    }

    if build_mappings:
        # Rewrite mappings cache fingerprint to reflect the just-renamed
        # canonical parquets — it was stamped from whatever was on disk
        # before the atomic rename (empty on a fresh build, stale otherwise).
        meta_p = mappings_meta_path()
        if meta_p.exists():
            stored = json.loads(meta_p.read_text())
            stored["observations"] = _obs_fingerprint()
            meta_p.write_text(json.dumps(stored, indent=2, default=str) + "\n")

    # --- Bulk proteomics + line-expression indexes (#1805: stream & avoid 14 GB reload) ---
    from .line_expression import (
        summarize_line_expression_index,
        write_line_expression_index_streaming,
    )

    if aux_futures:
        if "line_expression" in aux_futures:
            print(
                "\nAwaiting background bulk_proteomics.parquet and line_expression.parquet builds..."
            )
        else:
            print("\nAwaiting background bulk_proteomics.parquet build...")
        aux_futures["bulk_proteomics"].result()
        bulk_path = _bulk_proteomics_path()
        bulk_df = pd.read_parquet(bulk_path)
        print(
            f"  bulk_proteomics: {len(bulk_df):,} rows "
            f"({bulk_path.stat().st_size / 1e6:.1f} MB) → {bulk_path}"
        )
        if "line_expression" in aux_futures:
            aux_futures["line_expression"].result()
            line_expr_path = _line_expression_path()
            n_le_rows, n_le_lines, line_expr_summary_df = summarize_line_expression_index(
                line_expr_path
            )
            print(
                f"  line_expression: {n_le_rows:,} rows across {n_le_lines} lines "
                f"({line_expr_path.stat().st_size / 1e6:.1f} MB) → {line_expr_path}"
            )
        else:
            print("\nSkipping line_expression.parquet (--no-line-expression MS-only bundle; #1805)")
            _, n_le_rows, n_le_lines, line_expr_summary_df = write_line_expression_index_streaming(
                (), omitted=True
            )
    else:
        print("\nBuilding bulk_proteomics.parquet ...")
        bulk_df = build_bulk_proteomics(verbose=True)

        if not include_line_expression:
            print("\nSkipping line_expression.parquet (--no-line-expression MS-only bundle; #1805)")
            _, n_le_rows, n_le_lines, line_expr_summary_df = write_line_expression_index_streaming(
                (), omitted=True
            )
        elif build_line_expression is _ORIG_BUILD_LINE_EXPRESSION:
            print("\nBuilding line_expression.parquet (streaming) ...")
            _, n_le_rows, n_le_lines, line_expr_summary_df = _build_line_expression_streaming(
                verbose=True
            )
        else:
            print("\nBuilding line_expression.parquet ...")
            line_expr_df = build_line_expression(verbose=True)
            n_le_rows = len(line_expr_df)
            n_le_lines = int(line_expr_df["line_key"].nunique()) if n_le_rows else 0
            line_expr_summary_df = line_expr_df

    summary_paths = write_bundle_summary_tables(
        obs,
        binding=binding,
        other=other,
        samples_out=dataset_path("samples.parquet", root=data_dir()),
        alleles_out=dataset_path("alleles.parquet", root=data_dir()),
        primary_flanks=primary_flanks_df,
        bulk_proteomics=bulk_df,
        line_expression=line_expr_summary_df,
        _precomputed_attribution=precomputed_attribution,
    )
    print(
        f"Wrote {summary_paths['samples'].name} "
        f"({summary_paths['samples'].stat().st_size / 1e3:.1f} KB) and "
        f"{summary_paths['alleles'].name} "
        f"({summary_paths['alleles'].stat().st_size / 1e3:.1f} KB)"
    )

    # Save metadata
    meta = {
        "artifact_version": _OBSERVATIONS_ARTIFACT_VERSION,
        "provenance": provenance_meta,
        # Serotype and class projections are only as current as the library
        # that computed them, which is a property of the build rather than of
        # the observation. Recording it makes a rebuild that silently changes
        # 1.6M serotype values attributable (#458).
        "mhcgnomes_version": _mhcgnomes_version(),
        "sources": _source_fingerprints(paths, include_line_expression=include_line_expression),
        "parquets": _parquet_fingerprints(),
        "n_rows": len(obs),
        "n_peptides": int(obs["peptide"].nunique()) if len(obs) else 0,
        "n_alleles": int(obs["mhc_restriction"].nunique()) if len(obs) else 0,
        "n_species": int(obs["mhc_species"].nunique()) if len(obs) else 0,
        "n_binding_rows": len(binding),
        "n_other_assay_rows": len(other),
        "n_binding_peptides": int(binding["peptide"].nunique()) if len(binding) else 0,
        "n_bulk_rows": len(bulk_df),
        "n_bulk_protein_rows": int((bulk_df["granularity"] == "protein").sum())
        if len(bulk_df)
        else 0,
        "n_bulk_peptide_rows": int((bulk_df["granularity"] == "peptide").sum())
        if len(bulk_df)
        else 0,
        "n_line_expression_rows": n_le_rows,
        "n_line_expression_lines": n_le_lines,
        "include_line_expression": include_line_expression,
        "with_flanking": with_flanking,
        "with_mappings": build_mappings,
    }
    # No mkdir here: the observations/binding parquets were written into this
    # very directory a few dozen lines up, so it exists by now.
    _meta_path().write_text(json.dumps(meta, indent=2, default=str) + "\n")

    return out_path


def build_bulk_proteomics(
    verbose: bool = False,
    *,
    include_nonhuman: bool = False,
    nonhuman_sources: Iterable[str] | None = None,
    fetch_nonhuman: bool = False,
    max_rows_per_nonhuman_source: int | None = None,
) -> pd.DataFrame:
    """Build ``bulk_proteomics.parquet`` — long-form bulk MS index.

    Emits a single parquet in ``data_dir()`` with protein- and peptide-level
    rows (distinguished by ``granularity``), denormalizing per-source
    acquisition metadata (instrument, digest, fragmentation, labeling,
    fractionation, search engine, FDR) onto every row so the file is
    self-contained for MS-bias modeling.

    Acquisition column names (``instrument``, ``instrument_type``,
    ``ms1_resolution_tier``, ``fragmentation``, ``acquisition_mode``,
    ``labeling``, ``search_engine``, ``fdr``) are harmonized with the
    per-sample schema used by :mod:`hitlist.export` so the same columns can
    be extracted from ``mhc_ligand_ms_observations.parquet`` and
    ``bulk_proteomics.parquet`` for joint MS-bias analysis.

    Packaged human cell-line data ships under ``hitlist/data/bulk_proteomics/``.
    Pass ``include_nonhuman=True`` (or explicit ``nonhuman_sources=[...]``) to
    also ingest curated non-human vertebrate whole-proteome shotgun MS sources
    (PeptideAtlas builds and PaxDb 5.0 integrated proteomes across
    ``Mus musculus``, ``Rattus norvegicus``, ``Bos taurus``, ``Gallus gallus``,
    ``Canis lupus familiaris``, ``Sus scrofa``, and ``Equus caballus``; #1034).
    By default (``fetch_nonhuman=False``), only already-cached non-human assets
    are read; pass ``fetch_nonhuman=True`` to explicitly acquire missing assets.

    Returns
    -------
    pd.DataFrame
        The concatenated long-form table that was written. Empty frame
        if no source data is present.
    """
    from .bulk_proteomics import (
        _load_bj,
        _load_bj_protein,
        _load_ccle,
        _load_sources_yaml,
        _nonhuman_asset_paths,
        load_nonhuman_bulk_catalog,
        load_nonhuman_bulk_source,
    )
    from .curation import (
        canonical_binomial_species,
        canonical_species_taxon_id,
        classify_ms1_resolution_tier,
    )
    from .export import _classify_instrument

    sources_yaml = {s["source_id"]: s for s in _load_sources_yaml()}

    def _study_meta(source_id: str) -> dict:
        """Extract the harmonized acquisition/study metadata for a source."""
        s = sources_yaml.get(source_id, {})
        pmid = s.get("pmid")
        instrument = s.get("instrument", "") or ""
        ph = s.get("fractionation_ph")
        canon_species = canonical_binomial_species(s.get("species", "") or "")
        taxon_id = canonical_species_taxon_id(canon_species)
        return {
            "pmid": int(pmid) if pmid else pd.NA,
            "reference": s.get("reference", "") or "",
            "study_label": s.get("study_label", "") or "",
            "species": canon_species,
            "species_taxon_id": int(taxon_id) if taxon_id is not None else pd.NA,
            "instrument": instrument,
            "instrument_type": _classify_instrument(instrument),
            "ms1_resolution_tier": classify_ms1_resolution_tier(instrument),
            "fragmentation": s.get("fragmentation", "") or "",
            "acquisition_mode": s.get("acquisition_mode", "") or "",
            "labeling": s.get("labeling", "") or "",
            "search_engine": s.get("search_engine", "") or "",
            "fdr": s.get("fdr", "") or "",
            "digestion": s.get("digestion", "") or "",
            "digestion_enzyme": s.get("digestion_enzyme", "") or "",
            "fractionation": s.get("fractionation", "") or "",
            "n_fractions": int(s["n_fractions"]) if s.get("n_fractions") else pd.NA,
            # Source-level pH applies only where reviewed per-row metadata
            # is absent. Bekker-Jensen has no blanket numeric default.
            "fractionation_ph": float(ph) if ph is not None else pd.NA,
            "quantification": s.get("quantification", "") or "",
        }

    import numpy as np

    frames: list[pd.DataFrame] = []

    def _stamp_bj_per_row(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
        """Merge source-level meta into a Bekker-Jensen frame.

        Five columns are authoritative at the ROW level (set by the
        ingest script from the MaxQuant experiment name):
        ``digestion_enzyme``, ``n_fractions_in_run``, ``enrichment``,
        ``fractionation_ph``, ``modifications``. When any of them is
        present on the source CSV we:
          - skip overwriting it with the source-level default
          - for ``digestion``: derive a coarse 'tryptic' / 'non-tryptic'
            label from the per-row enzyme so ``df.query("digestion == 'tryptic'")``
            still works after the ancillary arms were added
          - for ``n_fractions``: derive from ``n_fractions_in_run`` so
            the coarse source-level ``n_fractions`` matches the arm
            actually indexed in each row (14/39/46/50/70/12 per the
            Fig 1b design matrix).
        """
        has_per_row_enzyme = "digestion_enzyme" in df.columns
        has_per_row_fracs = "n_fractions_in_run" in df.columns
        has_per_row_ph = "fractionation_ph" in df.columns
        for k, v in meta.items():
            if k == "digestion_enzyme" and has_per_row_enzyme:
                continue
            if k == "fractionation_ph" and has_per_row_ph:
                # Preserve reviewed pH and explicit unknowns.
                continue
            if k == "digestion" and has_per_row_enzyme:
                df["digestion"] = df["digestion_enzyme"].apply(
                    lambda e: "tryptic" if str(e).startswith("Trypsin") else "non-tryptic"
                )
                continue
            if k == "n_fractions" and has_per_row_fracs:
                # Keep the coarse source-level ``n_fractions`` in sync
                # with the authoritative per-row value. Callers filtering
                # ``df["n_fractions"] == 46`` then get the 46-frac arm
                # rows; callers filtering on ``n_fractions_in_run`` get
                # the same thing explicitly.
                df["n_fractions"] = df["n_fractions_in_run"]
                continue
            df[k] = v
        return df

    # --- CCLE protein-level ---
    ccle = _load_ccle().copy()
    if len(ccle):
        ccle = ccle.drop(columns=["protein_id"], errors="ignore")
        ccle["abundance_percentile"] = ccle.groupby("cell_line")["abundance_log2_normalized"].rank(
            pct=True
        )
        ccle["granularity"] = "protein"
        ccle["peptide"] = ""
        ccle["length"] = np.nan
        ccle["start_position"] = np.nan
        ccle["end_position"] = np.nan
        ccle["log2_intensity"] = np.nan
        ccle["n_peptides"] = np.nan
        ccle = ccle.rename(columns={"cell_line": "cell_line_name"})
        ccle["sample_label"] = ccle["cell_line_name"]
        ccle["sample_scope"] = "cell_line"
        meta = _study_meta("CCLE_Nusinow_2020")
        for k, v in meta.items():
            ccle[k] = v
        frames.append(ccle)

    # --- Bekker-Jensen protein-level ---
    bj_protein = _load_bj_protein().copy()
    if len(bj_protein):
        bj_protein["granularity"] = "protein"
        bj_protein["peptide"] = ""
        bj_protein["length"] = np.nan
        bj_protein["start_position"] = np.nan
        bj_protein["end_position"] = np.nan
        bj_protein["abundance_log2_normalized"] = np.nan
        bj_protein = bj_protein.rename(columns={"cell_line": "cell_line_name"})
        bj_protein["sample_label"] = bj_protein["cell_line_name"]
        bj_protein["sample_scope"] = "cell_line"
        meta = _study_meta("Bekker-Jensen_2017")
        bj_protein = _stamp_bj_per_row(bj_protein, meta)
        frames.append(bj_protein)

    # --- Bekker-Jensen peptide-level ---
    from .bulk_replicates import (
        INTEGER_REPLICATE_COLUMNS,
        REPLICATE_COLUMNS,
        curate_replicate_counts,
    )

    bj_peptide = curate_replicate_counts(_load_bj())
    if len(bj_peptide):
        bj_peptide["granularity"] = "peptide"
        bj_peptide["log2_intensity"] = np.nan
        bj_peptide["abundance_log2_normalized"] = np.nan
        bj_peptide["abundance_percentile"] = np.nan
        bj_peptide["n_peptides"] = np.nan
        bj_peptide = bj_peptide.rename(columns={"cell_line": "cell_line_name"})
        bj_peptide["sample_label"] = bj_peptide["cell_line_name"]
        bj_peptide["sample_scope"] = "cell_line"
        meta = _study_meta("Bekker-Jensen_2017")
        bj_peptide = _stamp_bj_per_row(bj_peptide, meta)
        frames.append(bj_peptide)

    # --- Optional non-human whole-proteome bulk MS sources (#1034, #666) ---
    if nonhuman_sources is not None:
        selected_nh_ids = list(nonhuman_sources)
    elif include_nonhuman:
        selected_nh_ids = []
        for entry in load_nonhuman_bulk_catalog():
            if fetch_nonhuman or all(p.is_file() for p in _nonhuman_asset_paths(entry).values()):
                selected_nh_ids.append(entry["source_id"])
    else:
        selected_nh_ids = []

    for nh_id in selected_nh_ids:
        nh_df = load_nonhuman_bulk_source(
            nh_id,
            fetch=fetch_nonhuman,
            max_rows=max_rows_per_nonhuman_source,
        )
        if len(nh_df):
            if verbose:
                print(
                    f"  Non-human bulk {nh_id}: {len(nh_df):,} {nh_df['granularity'].iloc[0]} rows "
                    f"({nh_df['species'].iloc[0]})"
                )
            frames.append(nh_df)

    if not frames:
        empty = pd.DataFrame()
        _write_bulk_index(empty)
        return empty

    df = concat_non_empty(frames, _union_columns(frames), sort=False)

    df["evidence_kind"] = "bulk_proteomics"
    # perturbation is empty for all currently-indexed sources (untreated
    # baseline cell-line / whole-organism proteomes); column exists so joins
    # with observations/export stay schema-stable.
    df["perturbation"] = ""

    # Integer columns with nullable dtype so parquet round-trips cleanly.
    int_cols = (
        "species_taxon_id",
        "length",
        "start_position",
        "end_position",
        "n_peptides",
        "n_fractions",
        "n_fractions_in_run",
        "n_replicates_detected",
        *INTEGER_REPLICATE_COLUMNS,
        "pmid",
    )
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Continuous numeric columns cast cleanly.
    for float_col in ("fractionation_ph", "abundance_ppm"):
        if float_col in df.columns:
            df[float_col] = pd.to_numeric(df[float_col], errors="coerce")

    # Fill string columns where only a subset of sources populate them.
    if "enrichment" in df.columns:
        df["enrichment"] = (
            df["enrichment"].astype("string").fillna("none").replace("", "none").astype(object)
        )
    else:
        df["enrichment"] = "none"
    if "modifications" not in df.columns:
        df["modifications"] = ""
    else:
        df["modifications"] = df["modifications"].astype("string").fillna("").astype(object)
    for str_col in (
        "cell_line_name",
        "sample_label",
        "sample_scope",
        "gene_symbol",
        "uniprot_acc",
        "ensembl_protein_id",
        "protein_id",
        "peptide",
        "prev_aa",
        "next_aa",
    ):
        if str_col in df.columns:
            df[str_col] = df[str_col].astype("string").fillna("").astype(object)

    ordered_cols = [
        # evidence + granularity
        "evidence_kind",
        "granularity",
        # study identity (harmonized with observations.parquet / ms_samples)
        "source",
        "reference",
        "pmid",
        "study_label",
        "species",
        "species_taxon_id",
        # sample identity (harmonized with observations.parquet)
        "cell_line_name",
        "sample_label",
        "sample_scope",
        "perturbation",
        # biological target
        "gene_symbol",
        "uniprot_acc",
        "ensembl_protein_id",
        "protein_id",
        "peptide",
        "length",
        "start_position",
        "end_position",
        "prev_aa",
        "next_aa",
        # quant
        "log2_intensity",
        "abundance_log2_normalized",
        "abundance_ppm",
        "abundance_percentile",
        "n_peptides",
        "n_replicates_detected",
        *REPLICATE_COLUMNS,
        # acquisition metadata (harmonized with ms_samples schema)
        "instrument",
        "instrument_type",
        "ms1_resolution_tier",
        "fragmentation",
        "acquisition_mode",
        "labeling",
        "search_engine",
        "fdr",
        # bulk-specific prep/digest info — per-row Fig 1b axes for
        # Bekker-Jensen (authoritative) and source-level defaults for
        # CCLE / non-human compendia.
        "digestion",
        "digestion_enzyme",
        "fractionation",
        "n_fractions",
        "n_fractions_in_run",
        "fractionation_ph",
        "legacy_fractionation_ph",
        "fractionation_protocol_id",
        "fractionation_ph_basis",
        "fractionation_ph_reference",
        "fractionation_ph_evidence_id",
        "enrichment",
        "modifications",
        "quantification",
    ]
    df = df[[c for c in ordered_cols if c in df.columns]]

    out = _write_bulk_index(df)
    if verbose:
        n_prot = int((df["granularity"] == "protein").sum())
        n_pep = int((df["granularity"] == "peptide").sum())
        size_mb = out.stat().st_size / 1e6
        print(f"  {len(df):,} rows ({n_prot:,} protein + {n_pep:,} peptide) → {size_mb:.1f} MB")
        print(f"  Wrote {out}")
    return df


def _write_bulk_index(df):
    from .dataset import update_dataset

    granularity = df.get("granularity", pd.Series(dtype=str))
    species_vals = (
        sorted({str(v) for v in df["species"].dropna().unique() if str(v)})
        if "species" in df.columns
        else []
    )
    return update_dataset(
        ("bulk_proteomics.parquet",),
        lambda: atomic_write_parquet(df, _bulk_proteomics_path()),
        root=data_dir(),
        metadata_updates={
            "n_bulk_rows": len(df),
            "n_bulk_protein_rows": int(granularity.eq("protein").sum()),
            "n_bulk_peptide_rows": int(granularity.eq("peptide").sum()),
            "n_bulk_species": len(species_vals),
            "bulk_species": species_vals,
        },
    )


# ── Line-expression index ──────────────────────────────────────────────────


def _line_expression_path() -> Path:
    from .downloads import data_dir

    return dataset_path("line_expression.parquet", root=data_dir())


def _iter_depmap_csv_batches(
    path: Path,
    granularity: str,
    *,
    line_keys: dict[str, str] | None = None,
    profiles: dict[str, str] | None = None,
    batch_lines: int = 16,
) -> Iterable[pd.DataFrame]:
    """Stream a DepMap log2(TPM+1) matrix in small cell-line batches (#1805).

    Keeps any duplicate ``line_key`` targets in one final deferred batch so
    per-batch deduplication matches global deduplication identically while
    bounding peak RAM on the 4 GB transcript matrix to a few hundred MB.
    """
    import numpy as np

    dup_target_keys: set[str] = set()
    if line_keys is not None:
        key_counts: dict[str, int] = {}
        for target in line_keys.values():
            key_counts[target] = key_counts.get(target, 0) + 1
        dup_target_keys = {k for k, cnt in key_counts.items() if cnt > 1}

    batch_frames: list[pd.DataFrame] = []
    deferred_frames: list[pd.DataFrame] = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if len(header) < 2:
            return
        raw_cols = pd.Series(header[1:], dtype="string")
        if granularity == "gene":
            parsed = raw_cols.str.extract(r"^(?P<gene_name>[^(]+?)\s*(?:\([^)]+\))?\s*$")
            feat_gene = parsed["gene_name"].fillna("").str.strip().to_numpy(dtype=object)
            feat_tx = np.full(len(feat_gene), "", dtype=object)
            valid_idx = np.flatnonzero(feat_gene != "")
        else:
            parsed = raw_cols.str.extract(
                r"^(?P<gene_name>.+?)\s*\((?P<transcript_id>ENST\d+)(?:\.\d+)?\)\s*$"
            )
            legacy = raw_cols.str.extract(
                r"^(?P<transcript_id>ENST\d+)"
                r"(?:\.\d+)?"
                r"\s*\((?P<gene_name>[^)]+)\)\s*$"
            )
            parsed = parsed.combine_first(legacy)
            feat_tx = parsed["transcript_id"].fillna("").to_numpy(dtype=object)
            feat_gene = parsed["gene_name"].fillna("").str.strip().to_numpy(dtype=object)
            valid_idx = np.flatnonzero(feat_tx != "")

        if len(valid_idx) == 0:
            return
        valid_genes = feat_gene[valid_idx]
        valid_txs = feat_tx[valid_idx]
        idx_list = valid_idx.tolist()

        for row in reader:
            if not row:
                continue
            raw_id = row[0]
            model_id = raw_id
            if model_id.startswith("PR-") and line_keys is not None:
                if profiles is None:
                    raise ValueError(
                        "DepMap ProfileID rows require depmap_profiles and "
                        "depmap_default_profiles; fetch the depmap bundle or register both."
                    )
                model_id = profiles.get(model_id, "")
            if line_keys is not None:
                if model_id not in line_keys:
                    model_id = model_id.casefold()
                if model_id not in line_keys:
                    continue
            row_vals = row[1:]
            n_row = len(row_vals)
            vals = np.fromiter(
                (float(row_vals[j]) if (j < n_row and row_vals[j]) else np.nan for j in idx_list),
                dtype=np.float64,
                count=len(idx_list),
            )
            ok = np.isfinite(vals)
            if not ok.any():
                continue
            l2 = vals[ok]
            tpm = np.maximum(np.power(2.0, l2) - 1.0, 0.0)
            n_ok = len(l2)
            lkey = line_keys[model_id] if line_keys is not None else model_id
            prof_val = raw_id if raw_id.startswith("PR-") else ""
            frame = pd.DataFrame(
                {
                    "line_key": [lkey] * n_ok,
                    "profile_id": [prof_val] * n_ok,
                    "gene_id": [""] * n_ok,
                    "gene_name": valid_genes[ok],
                    "transcript_id": valid_txs[ok],
                    "log2_tpm": l2,
                    "tpm": tpm,
                    "granularity": [granularity] * n_ok,
                }
            )
            if lkey in dup_target_keys:
                deferred_frames.append(frame)
            else:
                batch_frames.append(frame)
                if len(batch_frames) >= batch_lines:
                    yield pd.concat(batch_frames, ignore_index=True)
                    batch_frames.clear()
    if batch_frames:
        yield pd.concat(batch_frames, ignore_index=True)
    if deferred_frames:
        yield pd.concat(deferred_frames, ignore_index=True)


def _read_depmap_csv(
    path: Path,
    granularity: str,
    *,
    line_keys: dict[str, str] | None = None,
    profiles: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Parse a DepMap log2(TPM+1) matrix into long-form.

    Gene rows use ``ModelID`` (ACH-...), whereas the official transcript
    matrix uses ``ProfileID`` (PR-...). ``profiles`` selects the release's
    default RNA profile per model, and ``line_keys`` maps models
    to registered systems before expansion. Omitting both mappings retains
    input identifiers for standalone parsing.

    Feature headers are ``TP53 (7157)`` or ``TP53 (ENST00000269305)``.
    Previously supported ``ENST00000269305.9 (TP53)`` headers remain valid.

    DepMap normalization is log2(TPM+1); raw TPM is reconstituted via
    ``tpm = 2**log2_tpm - 1`` so downstream joins can compare across
    sources that ship raw TPM.
    """
    frames = list(
        _iter_depmap_csv_batches(
            path,
            granularity,
            line_keys=line_keys,
            profiles=profiles,
            batch_lines=64,
        )
    )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_depmap_model_lookup(model_csv_path: Path | None) -> dict[str, str]:
    """Return ``{ModelID: display_name}`` from a DepMap ``Model.csv``.

    Empty dict when the file is missing or unreadable.  ``display_name``
    prefers ``StrippedCellLineName`` (e.g. ``"HELA"``, ``"SAOS2"``) and
    falls back to ``CellLineName``.
    """
    if not model_csv_path or not Path(model_csv_path).exists():
        return {}
    try:
        df = pd.read_csv(model_csv_path)
    except Exception as exc:
        print(f"  warning: failed to read DepMap Model.csv ({exc}); skipping harmonization")
        return {}
    if "ModelID" not in df.columns:
        return {}

    # Walk the columns as Python lists rather than pandas rows so the
    # ``isinstance(v, str)`` checks on the display-name candidates stay
    # cheap and we don't invoke ``iterrows()``.  ``str(m) if m else ""``
    # matches the original ``str(row.get("ModelID") or "").strip()``
    # — including the quirk that a NaN ModelID is coerced to the string
    # ``"nan"`` (harmless: ``resolve_line_key("nan")`` returns None so the
    # row is later dropped by ``_harmonize_depmap_line_keys``).
    mids = [(str(m) if m else "").strip() for m in df["ModelID"].tolist()]
    stripped_list = (
        df["StrippedCellLineName"].tolist()
        if "StrippedCellLineName" in df.columns
        else [None] * len(df)
    )
    fallback_list = (
        df["CellLineName"].tolist() if "CellLineName" in df.columns else [None] * len(df)
    )

    out: dict[str, str] = {}
    for mid, s, f in zip(mids, stripped_list, fallback_list):
        if not mid:
            continue
        name = ""
        if isinstance(s, str) and s.strip():
            name = s.strip()
        elif isinstance(f, str) and f.strip():
            name = f.strip()
        if name:
            out[mid] = name
    return out


def _harmonize_depmap_line_keys(
    df: pd.DataFrame,
    model_lookup: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Harmonize DepMap ``ModelID`` (and display names) onto registry keys.

    Two lookups are applied in order, then unmatched rows are dropped:

    1. ``ModelID → StrippedCellLineName`` via the caller-supplied
       ``model_lookup`` built from DepMap's ``Model.csv``.
    2. ``StrippedCellLineName / display name → expression_key`` via
       :func:`hitlist.line_expression.resolve_line_key` (which consults
       the anchor YAML's aliases, canonical names, and punctuation-
       stripped canonical names — so DepMap's ``"SAOS2"`` / ``"HELA"``
       / ``"THP1"`` match the registry's ``"SaOS-2"`` / ``"HeLa"`` /
       ``"THP-1"``).

    Rows whose ``line_key`` doesn't resolve are dropped so the parquet
    never carries raw DepMap IDs that the resolver can't join against.
    A warning is printed with the number of dropped rows.
    """
    from .line_expression import resolve_line_key

    if df.empty:
        return df
    model_lookup = model_lookup or {}

    def _map(raw: str) -> str | None:
        raw = str(raw)
        # Step 1: ModelID → display name (if the caller gave us a table).
        display = model_lookup.get(raw, raw)
        # Step 2: display name → expression_key via registry aliases.
        return resolve_line_key(display)

    resolved = df["line_key"].astype(str).map(_map)
    mask = resolved.notna()
    n_dropped = int((~mask).sum())
    if n_dropped:
        unresolved_sample = df.loc[~mask, "line_key"].astype(str).drop_duplicates().head(5).tolist()
        print(
            f"  warning: dropped {n_dropped:,} DepMap rows whose line_key "
            f"did not resolve to a registry entry "
            f"(sample: {unresolved_sample}). Register depmap_models to map "
            f"ModelIDs → display names."
        )
    out = df.loc[mask].copy()
    out["line_key"] = resolved[mask].astype(str)
    return out.reset_index(drop=True)


#: Ensembl releases to consult (in order) when filling gene_name from gene_id.
#: The packaged line-expression union is GRCh37/Ensembl-75-based (release 75
#: resolves ~81% of the blanks); 112 (GRCh38, the proteome release) backfills a
#: few hundred recently-added IDs that 75 predates.  Together ~85%.
_GENE_NAME_FILL_RELEASES: tuple[int, ...] = (75, 112)


def _map_unique_strings(
    series: pd.Series,
    lookup: dict[str, str],
    *,
    strip_version: bool = False,
    strip_ws: bool = False,
):
    """Map a string Series through ``lookup`` by resolving each unique value once (#1805)."""
    import numpy as np

    codes, uniques = pd.factorize(series, sort=False)
    mapped_uniques = np.empty(len(uniques), dtype=object)
    for idx, val in enumerate(uniques):
        if isinstance(val, str) and val:
            key = val.split(".", 1)[0] if strip_version else val
            if strip_ws:
                key = key.strip()
            mapped_uniques[idx] = lookup.get(key, "")
        else:
            mapped_uniques[idx] = ""
    out = np.full(len(codes), "", dtype=object)
    valid = codes >= 0
    if valid.any():
        out[valid] = mapped_uniques[codes[valid]]
    return out


def _build_ensembl_gene_name_map(
    releases: tuple[int, ...] = _GENE_NAME_FILL_RELEASES,
) -> dict[str, str]:
    """Build full local Ensembl ``gene_id -> gene_name`` map once for streaming builds (#1805)."""
    id2name: dict[str, str] = {}
    try:
        from pyensembl import EnsemblRelease
    except ImportError:
        return id2name
    for release in releases:
        try:
            data = EnsemblRelease(release)
            if not data.required_local_files_exist():
                continue
            for g in data.genes():
                if g.gene_id and g.gene_name and g.gene_id not in id2name:
                    id2name[g.gene_id] = g.gene_name
        except Exception:
            continue
    return id2name


def _fill_gene_names_via_ensembl(
    df: pd.DataFrame,
    *,
    releases: tuple[int, ...] = _GENE_NAME_FILL_RELEASES,
    verbose: bool = False,
    precomputed_id2name: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Fill empty ``gene_name`` from the Ensembl gene ID via pyensembl.

    The packaged line-expression union carries human ``ENSG`` gene IDs but no
    HGNC symbol for ~9k genes (the symbol lives only on the DepMap rows).  Map
    ``gene_id`` → symbol so ``gene_name`` queries reach those rows too, trying
    each ``release`` in order per ID (the IDs are GRCh37-based, so older 75
    covers most; newer releases backfill recent additions).  A missing pyensembl
    install no-ops with a note; an individual release whose data isn't installed
    is skipped — the build never hard-fails on this (symbols just stay blank).
    """
    if "gene_name" not in df.columns or "gene_id" not in df.columns:
        return df
    gn = df["gene_name"].astype("string").fillna("")
    gid = df["gene_id"].astype("string").fillna("")
    need = (gn.str.strip() == "") & gid.str.match(r"^ENSG[0-9]", na=False)  # human Ensembl IDs only
    if not need.any():
        return df
    want = sorted({g.split(".")[0] for g in gid[need].unique().tolist()})

    if precomputed_id2name is not None:
        id2name = {i: precomputed_id2name[i] for i in want if i in precomputed_id2name}
    else:
        id2name = {}
        for release in releases:
            remaining = [i for i in want if i not in id2name]
            if not remaining:
                break
            try:
                from pyensembl import EnsemblRelease
            except ImportError as e:  # pyensembl not installed at all
                if verbose:
                    print(f"  gene_name fill skipped — pyensembl unavailable ({e})")
                return df
            try:
                data = EnsemblRelease(release)
                # gene_ids() enters PyEnsembl's lazy DB initializer, which otherwise
                # downloads missing GTF/FASTA files even for this optional backfill.
                if not data.required_local_files_exist():
                    continue
                present = set(data.gene_ids())  # raises if this release's DB isn't built
            except Exception:  # this release's data not installed/indexed — try the next
                continue
            for i in remaining:
                if i not in present:  # absent from this release — a later one may have it
                    continue
                try:
                    nm = data.gene_name_of_gene_id(i)
                except Exception:
                    continue
                if nm:
                    id2name[i] = nm

    n_need_rows = int(need.sum())
    if not id2name:
        if verbose:
            print(
                f"  gene_name fill: no usable Ensembl release; "
                f"{n_need_rows:,} rows ({len(want):,} distinct Ensembl IDs) kept blank"
            )
        return df
    filled = _map_unique_strings(gid[need], id2name, strip_version=True)
    df.loc[need, "gene_name"] = filled
    if verbose:
        n_filled_rows = int((filled != "").sum())
        print(
            f"  Filled {n_filled_rows:,}/{n_need_rows:,} blank gene_name rows "
            f"({len(id2name):,}/{len(want):,} distinct Ensembl IDs; "
            f"releases {','.join(map(str, releases))})"
        )
    return df


_LEGACY_MT_SYMBOL_ALIASES: dict[str, str] = {
    "cytochrome b": "MT-CYB",
    "MTND1": "MT-ND1",
    "MTND2": "MT-ND2",
    "MTND3": "MT-ND3",
    "MTND4": "MT-ND4",
    "MTND4L": "MT-ND4L",
    "MTND5": "MT-ND5",
    "MTND6": "MT-ND6",
    "MTCO1": "MT-CO1",
    "MTCO2": "MT-CO2",
    "MTCO3": "MT-CO3",
    "MTATP6": "MT-ATP6",
    "MTATP8": "MT-ATP8",
}


def _load_ncbi_human_gene_info_aliases(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Parse NCBI ``Homo_sapiens.gene_info.gz`` into ``(official_sym_to_ensg, synonym_to_ensg)`` (#1778).

    Returns only unambiguous 1:1 mappings so retired HGNC symbols (``PKM2``, ``CCDC72``,
    ``HBXIP``, ``C11orf10``, ``C17orf76-AS1``) resolve to canonical primary ``ENSG`` IDs.
    """
    import gzip

    opener = gzip.open if path.suffix == ".gz" else open
    off_counts: dict[str, int] = {}
    off_gid: dict[str, str] = {}
    syn_counts: dict[str, int] = {}
    syn_gid: dict[str, str] = {}
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            sym = parts[2].strip()
            syns = parts[4].strip()
            dbxrefs = parts[5].strip()
            ensgs: list[str] = []
            for xref in dbxrefs.split("|"):
                if xref.startswith("Ensembl:ENSG"):
                    ensgs.append(xref.split(":", 1)[1].split(".")[0])
            if len(ensgs) != 1:
                continue
            ensg = ensgs[0]
            if sym and sym != "-":
                off_counts[sym] = off_counts.get(sym, 0) + 1
                off_gid[sym] = ensg
            if syns and syns != "-":
                for syn in syns.split("|"):
                    s = syn.strip()
                    if s and s != "-":
                        syn_counts[s] = syn_counts.get(s, 0) + 1
                        syn_gid[s] = ensg
    official = {s: g for s, g in off_gid.items() if off_counts.get(s) == 1}
    synonyms = {s: g for s, g in syn_gid.items() if syn_counts.get(s) == 1 and s not in official}
    return official, synonyms


def _build_ensembl_gene_id_maps(
    *,
    releases: tuple[int, ...] = (112, 75),
    gene_info_path: Path | None = None,
    include_transcripts: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build human ``(sym_to_gid, tx_to_gid)`` backfill lookup tables once (#1778, #1805)."""
    from .line_expression import _gene_name_map

    sym_counts: dict[str, int] = {}
    sym_to_gid: dict[str, str] = {}
    for ensg, sym in _gene_name_map().items():
        if not sym:
            continue
        sym_counts[sym] = sym_counts.get(sym, 0) + 1
        sym_to_gid[sym] = ensg
    sym_to_gid = {sym: ensg for sym, ensg in sym_to_gid.items() if sym_counts.get(sym) == 1}
    tx_to_gid: dict[str, str] = {}

    primary_contigs = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
    try:
        from pyensembl import EnsemblRelease

        for release in releases:
            try:
                data = EnsemblRelease(release, species="human")
                if not data.required_local_files_exist():
                    continue
                rel_counts: dict[str, int] = {}
                rel_gid: dict[str, str] = {}
                for g in data.genes():
                    if g.gene_name and str(g.contig) in primary_contigs:
                        rel_counts[g.gene_name] = rel_counts.get(g.gene_name, 0) + 1
                        rel_gid[g.gene_name] = g.gene_id
                for sym, ensg in rel_gid.items():
                    if rel_counts.get(sym) == 1 and sym not in sym_to_gid:
                        sym_to_gid[sym] = ensg
                if include_transcripts:
                    for tx in data.transcripts():
                        if tx.transcript_id not in tx_to_gid:
                            tx_to_gid[tx.transcript_id] = tx.gene_id
            except Exception:
                continue
    except ImportError:
        pass

    if gene_info_path is not None and gene_info_path.is_file():
        ncbi_off, ncbi_syn = _load_ncbi_human_gene_info_aliases(gene_info_path)
        for sym, ensg in ncbi_off.items():
            sym_to_gid.setdefault(sym, ensg)
        for syn, ensg in ncbi_syn.items():
            sym_to_gid.setdefault(syn, ensg)

    for old_sym, canon_sym in _LEGACY_MT_SYMBOL_ALIASES.items():
        if old_sym not in sym_to_gid and canon_sym in sym_to_gid:
            sym_to_gid[old_sym] = sym_to_gid[canon_sym]

    return sym_to_gid, tx_to_gid


def _fill_gene_ids_via_ensembl(
    df: pd.DataFrame,
    *,
    releases: tuple[int, ...] = (112, 75),
    gene_info_path: Path | None = None,
    verbose: bool = False,
    precomputed_maps: tuple[dict[str, str], dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Backfill blank human ``gene_id`` (ENSG) from ``transcript_id`` or unambiguous ``gene_name`` (#1778, #1805).

    Enables ``proteins.gene_id -> expression.gene_id`` joins across DepMap and GEO
    study RNA-seq sources that ship HGNC gene symbols or ENST transcript IDs without ENSG.
    Uses local ``pyensembl`` releases and optional ``Homo_sapiens.gene_info.gz`` previous-symbol
    aliases when present on disk (no network). Maps over unique keys so multi-million-row
    transcript batches backfill with bounded RAM and ~100x fewer Python lookups.
    """
    import numpy as np

    if "gene_id" not in df.columns or "gene_name" not in df.columns:
        return df
    gid = df["gene_id"].astype("string").fillna("")
    sp = (
        df["species"].astype("string").fillna("")
        if "species" in df.columns
        else pd.Series("Homo sapiens", index=df.index, dtype="string")
    )
    need = (gid.str.strip() == "") & ((sp == "Homo sapiens") | (sp == ""))
    if not need.any():
        return df

    if precomputed_maps is not None:
        sym_to_gid, tx_to_gid = precomputed_maps
    else:
        has_tx = bool(
            "transcript_id" in df.columns
            and (df.loc[need, "transcript_id"].astype("string").fillna("") != "").any()
        )
        sym_to_gid, tx_to_gid = _build_ensembl_gene_id_maps(
            releases=releases,
            gene_info_path=gene_info_path,
            include_transcripts=has_tx,
        )

    need_idx = df.index[need]
    filled = np.full(len(need_idx), "", dtype=object)
    if tx_to_gid and "transcript_id" in df.columns:
        tx_col = df.loc[need_idx, "transcript_id"].astype("string").fillna("")
        filled = _map_unique_strings(tx_col, tx_to_gid, strip_version=True)
    still = filled == ""
    if still.any() and sym_to_gid:
        gn_col = df.loc[need_idx[still], "gene_name"].astype("string").fillna("")
        filled[still] = _map_unique_strings(gn_col, sym_to_gid, strip_ws=True)

    n_filled = int((filled != "").sum())
    if n_filled:
        df.loc[need, "gene_id"] = filled
    if verbose:
        print(f"  Backfilled {n_filled:,}/{int(need.sum()):,} blank human ENSG gene_ids")
    return df


def _deduplicate_line_expression_rows(df: pd.DataFrame, *, verbose: bool = False) -> pd.DataFrame:
    """Aggregate duplicate ``(line_key, source_id, granularity, gene_id/transcript_id)`` rows (#1778).

    Merging legacy UCSC clusters or retired HGNC aliases onto canonical ``ENSG`` IDs can produce
    multiple rows for the same ``(line_key, source_id, gene_id)``. Summing linear ``tpm`` and
    recomputing ``log2_tpm = log2(tpm + 1)`` preserves simplex mass and guarantees 1:1 joins.
    """
    import numpy as np

    from .line_expression import _gene_name_map

    if df.empty:
        return df

    gran = df["granularity"].astype("string").fillna("")
    gid = df["gene_id"].astype("string").fillna("")
    gname = df["gene_name"].astype("string").fillna("")
    tid = df["transcript_id"].astype("string").fillna("")

    gene_mask = (gran == "gene") & (gid != "")
    gene_name_only_mask = (gran == "gene") & (gid == "") & (gname != "")
    tx_mask = (gran == "transcript") & (tid != "")

    gene_dups = (
        df.loc[gene_mask, ["line_key", "source_id", "gene_id"]].duplicated(keep=False)
        if gene_mask.any()
        else pd.Series(False, index=df.index[:0])
    )
    gene_name_dups = (
        df.loc[gene_name_only_mask, ["line_key", "source_id", "gene_name"]].duplicated(keep=False)
        if gene_name_only_mask.any()
        else pd.Series(False, index=df.index[:0])
    )
    tx_dups = (
        df.loc[tx_mask, ["line_key", "source_id", "transcript_id"]].duplicated(keep=False)
        if tx_mask.any()
        else pd.Series(False, index=df.index[:0])
    )
    if not gene_dups.any() and not gene_name_dups.any() and not tx_dups.any():
        return df

    dup_idx = (
        gene_dups[gene_dups]
        .index.union(gene_name_dups[gene_name_dups].index)
        .union(tx_dups[tx_dups].index)
    )
    keep_part = df.drop(index=dup_idx)
    dup_part = df.loc[dup_idx].copy()
    dup_part["_key_entity"] = np.where(
        dup_part["granularity"].astype(str) == "transcript",
        dup_part["transcript_id"].astype(str),
        np.where(
            dup_part["gene_id"].astype(str) != "",
            dup_part["gene_id"].astype(str),
            dup_part["gene_name"].astype(str),
        ),
    )
    # Sort descending by tpm so 'first' picks the dominant gene_name / metadata row.
    dup_part = dup_part.sort_values("tpm", ascending=False, kind="mergesort")
    group_cols = ["line_key", "source_id", "granularity", "_key_entity"]
    agg_spec: dict[str, str] = {}
    for col in df.columns:
        if col in {"line_key", "source_id", "granularity"}:
            continue
        if col == "tpm":
            agg_spec[col] = "sum"
        else:
            agg_spec[col] = "first"
    merged = dup_part.groupby(group_cols, as_index=False, sort=False).agg(agg_spec)
    merged = merged.drop(columns=["_key_entity"])
    merged["tpm"] = np.maximum(pd.to_numeric(merged["tpm"], errors="coerce").fillna(0.0), 0.0)
    merged["log2_tpm"] = np.log2(merged["tpm"].to_numpy(dtype=np.float64) + 1.0)
    # Prefer canonical HGNC symbol from packaged ENSG -> symbol map when available.
    id2name = _gene_name_map()
    if id2name:
        canon_names = merged["gene_id"].astype(str).map(id2name)
        has_canon = canon_names.notna() & (canon_names != "")
        if has_canon.any():
            merged.loc[has_canon, "gene_name"] = canon_names[has_canon].to_numpy()
    merged = merged[list(df.columns)]
    out = pd.concat([keep_part, merged], ignore_index=True)
    if verbose:
        print(
            f"  Aggregated {len(dup_idx):,} duplicate expression rows into {len(merged):,} unique keys"
        )
    return out


def _parse_ebi_median_tpm(val: object) -> float:
    """Parse EMBL-EBI Expression Atlas 5-number summary ``min,q1,median,q3,max`` or scalar TPM."""
    if val is None or pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if not s:
        return float("nan")
    if "," in s:
        parts = s.split(",")
        tok = parts[len(parts) // 2].strip()
        try:
            return float(tok)
        except ValueError:
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _read_ebi_atlas_gene_tpm(path: Path, column_map: dict[str, str]) -> pd.DataFrame:
    """Parse an EMBL-EBI Expression Atlas ``*-tpms.tsv`` gene matrix into long form (#1778)."""
    import numpy as np

    if not column_map:
        return pd.DataFrame()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
    id_col = "GeneID" if "GeneID" in hdr else ("Gene ID" if "Gene ID" in hdr else "")
    name_col = "Gene Name" if "Gene Name" in hdr else ""
    present_cols = [c for c in column_map if c in hdr]
    if not id_col or not present_cols:
        return pd.DataFrame()
    usecols = [id_col] + ([name_col] if name_col else []) + present_cols
    df = pd.read_csv(path, sep="\t", usecols=usecols, dtype=str, low_memory=False)
    if df.empty:
        return pd.DataFrame()
    gene_ids = df[id_col].fillna("").str.split(".").str[0].str.strip()
    gene_names = (
        df[name_col].fillna("").str.strip()
        if name_col
        else pd.Series("", index=df.index, dtype="string")
    )
    # Group columns by target line_key so multiple groups (e.g. adult male + female organs
    # in Rat BodyMap E-GEOD-53960 or Pig E-MTAB-5895) average cleanly in linear TPM space.
    by_target: dict[str, list[str]] = {}
    for col in present_cols:
        by_target.setdefault(column_map[col], []).append(col)
    frames: list[pd.DataFrame] = []
    for lkey, cols in by_target.items():
        mat = np.column_stack(
            [
                np.fromiter(
                    (_parse_ebi_median_tpm(v) for v in df[col].tolist()),
                    dtype=np.float64,
                    count=len(df),
                )
                for col in cols
            ]
        )
        with np.errstate(all="ignore"):
            vals = np.nanmean(mat, axis=1)
        ok = np.isfinite(vals)
        if not ok.any():
            continue
        tpm = np.maximum(vals[ok], 0.0)
        frames.append(
            pd.DataFrame(
                {
                    "line_key": [lkey] * len(tpm),
                    "gene_id": gene_ids.to_numpy()[ok],
                    "gene_name": gene_names.to_numpy()[ok],
                    "transcript_id": [""] * len(tpm),
                    "profile_id": [",".join(cols)] * len(tpm),
                    "tpm": tpm,
                    "log2_tpm": np.log2(tpm + 1.0),
                    "granularity": ["gene"] * len(tpm),
                }
            )
        )
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out[out["gene_id"].astype(bool) | out["gene_name"].astype(bool)]
    return out.reset_index(drop=True)


def _read_ebi_atlas_transcript_tpm(path: Path, column_map: dict[str, str]) -> pd.DataFrame:
    """Parse an EMBL-EBI Expression Atlas ``*-transcripts-tpms.tsv`` matrix into long form (#1778)."""
    import numpy as np

    if not column_map:
        return pd.DataFrame()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
    gene_col = "Gene ID" if "Gene ID" in hdr else ""
    name_col = "Gene Name" if "Gene Name" in hdr else ""
    # EMBL-EBI transcript TPM TSV headers label the ENSMUST column ``GeneID``.
    tx_col = "Transcript ID" if "Transcript ID" in hdr else ("GeneID" if "GeneID" in hdr else "")
    present_cols = [c for c in column_map if c in hdr]
    if not tx_col or not present_cols:
        return pd.DataFrame()
    usecols = [c for c in (gene_col, name_col, tx_col) if c] + present_cols
    df = pd.read_csv(path, sep="\t", usecols=usecols, low_memory=False)
    if df.empty:
        return pd.DataFrame()
    gene_ids = (
        df[gene_col].astype("string").fillna("").str.split(".").str[0].str.strip()
        if gene_col
        else pd.Series("", index=df.index, dtype="string")
    )
    gene_names = (
        df[name_col].astype("string").fillna("").str.strip()
        if name_col
        else pd.Series("", index=df.index, dtype="string")
    )
    tx_ids = df[tx_col].astype("string").fillna("").str.split(".").str[0].str.strip()
    by_target: dict[str, list[str]] = {}
    for col in present_cols:
        by_target.setdefault(column_map[col], []).append(col)
    frames: list[pd.DataFrame] = []
    for lkey, cols in by_target.items():
        mat = np.column_stack(
            [pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64) for col in cols]
        )
        with np.errstate(all="ignore"):
            vals = np.nanmean(mat, axis=1)
        ok = np.isfinite(vals) & (tx_ids.to_numpy() != "")
        if not ok.any():
            continue
        tpm = np.maximum(vals[ok], 0.0)
        frames.append(
            pd.DataFrame(
                {
                    "line_key": [lkey] * len(tpm),
                    "gene_id": gene_ids.to_numpy()[ok],
                    "gene_name": gene_names.to_numpy()[ok],
                    "transcript_id": tx_ids.to_numpy()[ok],
                    "profile_id": [",".join(cols)] * len(tpm),
                    "tpm": tpm,
                    "log2_tpm": np.log2(tpm + 1.0),
                    "granularity": ["transcript"] * len(tpm),
                }
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_ucsc_kgxref_symbol_map(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Load UCSC hg19 ``kgXrefOld6.txt.gz`` into ``(exact_uc_to_sym, base_uc_to_sym)`` (#1778)."""
    import gzip

    opener = gzip.open if path.suffix == ".gz" else open
    exact: dict[str, str] = {}
    base: dict[str, str] = {}
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            uc_id = parts[0].strip()
            sym = parts[4].strip()
            if uc_id and sym:
                exact[uc_id] = sym
                base.setdefault(uc_id.split(".")[0], sym)
    return exact, base


def _read_study_rnaseq_entry(
    entry: dict,
    data_path: Path,
    *,
    xref_path: Path | None = None,
) -> pd.DataFrame:
    """Parse a declarative ``study_rnaseq.yaml`` entry into canonical long-form rows (#1778)."""
    import gzip
    import io
    import tarfile

    import numpy as np

    fmt = str(entry.get("parser_format") or "").strip()
    gran = str(entry.get("granularity") or "gene").strip()
    arms = list(entry.get("arms") or [])
    if not arms:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    if fmt == "geo_ensg_log2_tpm_tsv":
        df = pd.read_csv(data_path, sep="\t", low_memory=False)
        if df.empty or "gene_id" not in df.columns:
            return pd.DataFrame()
        gids = df["gene_id"].astype("string").fillna("").str.split(".").str[0].str.strip()
        for arm in arms:
            prof_id = str(arm.get("expression_profile_id") or "").strip()
            cols = [c for c in (arm.get("columns") or []) if c in df.columns]
            if not prof_id or not cols:
                continue
            mat = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            # Reconstruct raw TPM per replicate from log2(TPM+1) and average across replicates.
            raw_tpm = np.maximum(np.power(2.0, mat) - 1.0, 0.0)
            with np.errstate(all="ignore"):
                mean_tpm = np.nanmean(raw_tpm, axis=1)
            ok = np.isfinite(mean_tpm) & (gids.to_numpy() != "")
            if not ok.any():
                continue
            tpm = np.maximum(mean_tpm[ok], 0.0)
            frames.append(
                pd.DataFrame(
                    {
                        "line_key": [prof_id] * len(tpm),
                        "gene_id": gids.to_numpy()[ok],
                        "gene_name": [""] * len(tpm),
                        "transcript_id": [""] * len(tpm),
                        "profile_id": [",".join(cols)] * len(tpm),
                        "tpm": tpm,
                        "log2_tpm": np.log2(tpm + 1.0),
                        "granularity": [gran] * len(tpm),
                    }
                )
            )
    elif fmt == "geo_rsem_ucsc_isoforms_tar":
        if xref_path is None or not xref_path.is_file():
            return pd.DataFrame()
        exact_map, base_map = _load_ucsc_kgxref_symbol_map(xref_path)
        rep_gene_tpms: dict[str, dict[str, float]] = {}
        with tarfile.open(data_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                raw_bytes = extracted.read()
                if member.name.endswith(".gz"):
                    text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
                else:
                    text = raw_bytes.decode("utf-8", errors="replace")
                gene_sums: dict[str, float] = {}
                reader = csv.DictReader(io.StringIO(text), delimiter="\t")
                for row in reader:
                    uc = (row.get("transcript_id") or "").strip()
                    tpm_raw = row.get("TPM") or row.get("tpm") or ""
                    if not uc or not tpm_raw:
                        continue
                    sym = exact_map.get(uc) or base_map.get(uc.split(".")[0], "")
                    if not sym:
                        continue
                    try:
                        val = float(tpm_raw)
                    except ValueError:
                        continue
                    if np.isfinite(val):
                        gene_sums[sym] = gene_sums.get(sym, 0.0) + max(val, 0.0)
                if gene_sums:
                    rep_gene_tpms[member.name] = gene_sums

        for arm in arms:
            prof_id = str(arm.get("expression_profile_id") or "").strip()
            subs = [str(s) for s in (arm.get("member_substrings") or []) if s]
            matched_reps = [
                (name, sums)
                for name, sums in sorted(rep_gene_tpms.items())
                if any(sub in name for sub in subs)
            ]
            if not prof_id or not matched_reps:
                continue
            all_syms = sorted({sym for _, sums in matched_reps for sym in sums})
            n_reps = float(len(matched_reps))
            tpms = np.fromiter(
                (sum(sums.get(sym, 0.0) for _, sums in matched_reps) / n_reps for sym in all_syms),
                dtype=np.float64,
                count=len(all_syms),
            )
            frames.append(
                pd.DataFrame(
                    {
                        "line_key": [prof_id] * len(all_syms),
                        "gene_id": [""] * len(all_syms),
                        "gene_name": all_syms,
                        "transcript_id": [""] * len(all_syms),
                        "profile_id": [",".join(n for n, _ in matched_reps)] * len(all_syms),
                        "tpm": tpms,
                        "log2_tpm": np.log2(tpms + 1.0),
                        "granularity": [gran] * len(all_syms),
                    }
                )
            )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _depmap_default_rna_profiles(
    profiles_path: Path | None, defaults_path: Path | None
) -> dict[str, str] | None:
    """Map the release's default RNA ProfileIDs to their ModelIDs.

    Matrix membership decides availability. Library strandedness is distinct
    from the quantification mode: a stranded library can have values in a
    matrix processed in unstranded mode (HAP1 in 24Q4, for example).
    """
    if profiles_path is None or defaults_path is None:
        return None
    profiles = pd.read_csv(profiles_path, dtype=str).fillna("")
    defaults = pd.read_csv(defaults_path, dtype=str).fillna("")
    defaults = defaults[defaults["ProfileType"].eq("rna")]
    if defaults["ModelID"].duplicated().any():
        raise ValueError("DepMap default RNA profiles must be unique per ModelID")
    selected = defaults.merge(
        profiles,
        on=["ModelID", "ProfileID"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if selected["_merge"].ne("both").any():
        raise ValueError("DepMap default RNA profiles do not match OmicsProfiles metadata")
    if selected["Datatype"].ne("rna").any():
        raise ValueError("DepMap default RNA profile points to a non-RNA profile")
    return dict(zip(selected["ProfileID"], selected["ModelID"]))


def _read_gtex_median_tpm_gct(path: Path) -> pd.DataFrame:
    """Parse a GTEx v8 median gene TPM GCT 1.2 file (``.gct`` or ``.gct.gz``) into long form.

    GTEx GCT 1.2 files have two header lines (``#1.2`` and ``n_genes\\tn_tissues``),
    followed by ``Name`` (versioned Ensembl gene ID), ``Description`` (HGNC symbol),
    and one column per tissue containing median raw TPM across donors (#56).
    """
    import numpy as np

    df = pd.read_csv(path, sep="\t", skiprows=2, low_memory=False)
    if df.empty or "Name" not in df.columns or "Description" not in df.columns:
        return pd.DataFrame()
    tissue_cols = [c for c in df.columns if c not in ("Name", "Description")]
    if not tissue_cols:
        return pd.DataFrame()

    # Drop GENCODE chrY pseudoautosomal (_PAR_Y) zero-masked duplicates before stripping
    # Ensembl version suffixes so chrX genes (e.g. CD99, VAMP7) never collide with 0.0 TPM rows.
    raw_names = df["Name"].astype("string").fillna("")
    df = df[~raw_names.str.contains("_PAR_Y", na=False)].copy()
    df = df.rename(columns={"Name": "gene_id", "Description": "gene_name"})
    df["gene_id"] = df["gene_id"].astype("string").fillna("").str.split(".").str[0].str.strip()
    df["gene_name"] = df["gene_name"].astype("string").fillna("").str.strip()

    long = df.melt(
        id_vars=["gene_id", "gene_name"],
        value_vars=tissue_cols,
        var_name="_tissue",
        value_name="tpm",
    )
    long["tpm"] = pd.to_numeric(long["tpm"], errors="coerce")
    long = long.dropna(subset=["tpm"])
    if long.empty:
        return pd.DataFrame()

    long["line_key"] = "GTEx:" + long["_tissue"].astype(str).str.strip()
    long = long.drop(columns=["_tissue"])
    long = long[long["gene_id"].astype(bool) | long["gene_name"].astype(bool)]
    # Guard against any remaining duplicate (line_key, gene_id) rows by summing linear TPM.
    has_gid = long["gene_id"].astype(str) != ""
    if has_gid.any() and long.loc[has_gid].duplicated(["line_key", "gene_id"]).any():
        long = long.groupby(["line_key", "gene_id"], as_index=False, sort=False).agg(
            {"gene_name": "first", "tpm": "sum"}
        )
    long["tpm"] = np.maximum(long["tpm"].to_numpy(dtype=np.float64), 0.0)
    long["log2_tpm"] = np.log2(long["tpm"].to_numpy(dtype=np.float64) + 1.0)
    long["granularity"] = "gene"
    long["transcript_id"] = ""
    long["profile_id"] = ""
    return long.reset_index(drop=True)


def _read_hpa_tissue_tpm_zip(path: Path) -> pd.DataFrame:
    """Parse a Human Protein Atlas ``rna_tissue_hpa.tsv.zip`` (or plain TSV) into long form (#56)."""
    import zipfile

    import numpy as np

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            tsv_members = [n for n in zf.namelist() if n.endswith(".tsv")]
            if not tsv_members:
                return pd.DataFrame()
            with zf.open(tsv_members[0]) as fh:
                df = pd.read_csv(fh, sep="\t", low_memory=False)
    else:
        df = pd.read_csv(path, sep="\t", low_memory=False)

    if (
        df.empty
        or "Gene" not in df.columns
        or "Tissue" not in df.columns
        or "TPM" not in df.columns
    ):
        return pd.DataFrame()

    out = pd.DataFrame(
        {
            "gene_id": df["Gene"].astype("string").fillna("").str.split(".").str[0].str.strip(),
            "gene_name": (
                df["Gene name"].astype("string").fillna("").str.strip()
                if "Gene name" in df.columns
                else pd.Series("", index=df.index, dtype="string")
            ),
            "line_key": "HPA:" + df["Tissue"].astype("string").fillna("").str.strip(),
            "tpm": pd.to_numeric(df["TPM"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["tpm"])
    if out.empty:
        return pd.DataFrame()
    out["log2_tpm"] = np.log2(np.maximum(out["tpm"].to_numpy(dtype=np.float64), 0.0) + 1.0)
    out["granularity"] = "gene"
    out["transcript_id"] = ""
    out["profile_id"] = ""
    out = out[out["gene_id"].astype(bool) | out["gene_name"].astype(bool)]
    return out.reset_index(drop=True)


def _iter_hpa_cell_line_tpm_batches(
    path: Path,
    *,
    eligible_hpa_names: Mapping[str, str],
    chunksize: int = 500_000,
) -> Iterable[pd.DataFrame]:
    """Stream Human Protein Atlas ``rna_celline.tsv.zip`` (or plain TSV) into canonical gene TPM batches.

    Reads strictly the raw linear ``TPM`` column (never ``pTPM`` or ``nTPM``), retains
    measured zeros, and yields filtered batches for cell lines present in
    ``eligible_hpa_names`` (mapping casefolded HPA ``Cell line`` name -> canonical
    ``line_key``, e.g. ``HPA_CELL:624-mel``) (#1818, #1821).
    """
    import zipfile

    import numpy as np

    if not eligible_hpa_names:
        return
    eligible_cf = {
        str(k).casefold().strip(): str(v) for k, v in eligible_hpa_names.items() if k and v
    }

    def _emit_chunks(reader: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for df in reader:
            if (
                df.empty
                or "Gene" not in df.columns
                or "Cell line" not in df.columns
                or "TPM" not in df.columns
            ):
                continue
            cl_cf = df["Cell line"].astype("string").fillna("").str.strip().str.casefold()
            mapped = cl_cf.map(eligible_cf)
            keep = mapped.notna()
            if not keep.any():
                continue
            sub = df.loc[keep]
            tpm = pd.to_numeric(sub["TPM"], errors="coerce")
            valid = tpm.notna()
            if not valid.any():
                continue
            sub = sub.loc[valid]
            tpm_arr = np.maximum(tpm.loc[valid].to_numpy(dtype=np.float64), 0.0)
            out = pd.DataFrame(
                {
                    "gene_id": sub["Gene"]
                    .astype("string")
                    .fillna("")
                    .str.split(".")
                    .str[0]
                    .str.strip(),
                    "gene_name": (
                        sub["Gene name"].astype("string").fillna("").str.strip()
                        if "Gene name" in sub.columns
                        else pd.Series("", index=sub.index, dtype="string")
                    ),
                    "line_key": mapped.loc[keep].loc[valid].astype(str).to_numpy(),
                    "tpm": tpm_arr,
                    "log2_tpm": np.log2(tpm_arr + 1.0),
                    "granularity": "gene",
                    "transcript_id": "",
                    "profile_id": "",
                }
            )
            out = out[out["gene_id"].astype(bool) | out["gene_name"].astype(bool)]
            if not out.empty:
                yield out.reset_index(drop=True)

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            tsv_members = [n for n in zf.namelist() if n.endswith(".tsv")]
            if not tsv_members:
                return
            with zf.open(tsv_members[0]) as fh:
                yield from _emit_chunks(
                    pd.read_csv(
                        fh,
                        sep="\t",
                        usecols=lambda c: c in {"Gene", "Gene name", "Cell line", "TPM"},
                        chunksize=chunksize,
                        low_memory=False,
                    )
                )
    else:
        yield from _emit_chunks(
            pd.read_csv(
                path,
                sep="\t",
                usecols=lambda c: c in {"Gene", "Gene name", "Cell line", "TPM"},
                chunksize=chunksize,
                low_memory=False,
            )
        )


def _build_line_expression_streaming(
    verbose: bool = False,
    *,
    include_all_depmap_lines: bool = False,
    out_path: Path | None = None,
) -> tuple[Path, int, int, pd.DataFrame]:
    """Stream all registered expression sources directly to ``line_expression.parquet`` (#1805).

    Processes one source (and one DepMap/HPA batch) at a time with prebuilt
    Ensembl lookup maps so peak RAM stays bounded (~500 MB) even across 65M+
    gene and transcript TPM rows.
    """
    from .downloads import FETCHABLE_DATASETS, data_dir, load_manifest
    from .line_expression import (
        GTEX_V8_SOURCE_ID,
        HPA_V24_CELL_LINE_SOURCE_ID,
        HPA_V24_TISSUE_SOURCE_ID,
        _alias_to_expression_key,
        _load_packaged_union,
        enrich_line_expression_rows,
        load_cell_line_expression_catalog,
        load_line_expression_anchors,
        load_line_expression_sources,
        load_study_rnaseq_studies,
        resolve_line_key,
        write_line_expression_index_streaming,
    )

    manifest = load_manifest()
    registered = manifest.get("datasets", {}) or {}
    root_dir = data_dir()

    def _registered_path(key: str) -> Path | None:
        entry = registered.get(key)
        if entry and "path" in entry:
            p = Path(entry["path"])
            if p.exists():
                return p
        spec = FETCHABLE_DATASETS.get(key)
        if spec and "filename" in spec:
            cand = root_dir / str(spec["filename"])
            if cand.exists():
                return cand
        return None

    # Lazily build Ensembl lookup maps on the first chunk that actually needs
    # backfill, then reuse them across all remaining streamed chunks (#1805).
    id2name_map: dict[str, str] | None = None
    gene_id_maps: tuple[dict[str, str], dict[str, str]] | None = None
    ncbi_gene_info_path = _registered_path("ncbi_human_gene_info")
    has_tx_matrix = _registered_path("depmap_rna_transcript") is not None

    n_gene_total = 0
    n_tx_total = 0

    def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
        nonlocal id2name_map, gene_id_maps, n_gene_total, n_tx_total
        if raw.empty:
            return raw
        chunk = enrich_line_expression_rows(raw)
        if "gene_name" in chunk.columns and "gene_id" in chunk.columns:
            gn_blank = chunk["gene_name"].astype("string").fillna("").str.strip() == ""
            gid_s = chunk["gene_id"].astype("string").fillna("")
            if (gn_blank & gid_s.str.match(r"^ENSG[0-9]", na=False)).any():
                if id2name_map is None:
                    id2name_map = _build_ensembl_gene_name_map()
                chunk = _fill_gene_names_via_ensembl(
                    chunk,
                    verbose=False,
                    precomputed_id2name=id2name_map,
                )
            sp_s = (
                chunk["species"].astype("string").fillna("")
                if "species" in chunk.columns
                else pd.Series("Homo sapiens", index=chunk.index, dtype="string")
            )
            if ((gid_s.str.strip() == "") & ((sp_s == "Homo sapiens") | (sp_s == ""))).any():
                if gene_id_maps is None:
                    chunk_has_tx = bool(
                        has_tx_matrix
                        or (
                            "transcript_id" in chunk.columns
                            and (chunk["transcript_id"].astype("string").fillna("") != "").any()
                        )
                    )
                    gene_id_maps = _build_ensembl_gene_id_maps(
                        gene_info_path=ncbi_gene_info_path,
                        include_transcripts=chunk_has_tx,
                    )
                chunk = _fill_gene_ids_via_ensembl(
                    chunk,
                    verbose=False,
                    precomputed_maps=gene_id_maps,
                )
        chunk = _deduplicate_line_expression_rows(chunk, verbose=False)
        if not chunk.empty:
            n_gene_total += int((chunk["granularity"] == "gene").sum())
            n_tx_total += int((chunk["granularity"] == "transcript").sum())
        return chunk

    def _iter_chunks() -> Iterable[pd.DataFrame]:
        # --- Packaged CSVs ---
        pkg = _load_packaged_union()
        if not pkg.empty:
            yield _prepare(pkg)

        # --- Optional DepMap gene / transcript matrices (streamed in batches) ---
        model_csv = _registered_path("depmap_models")
        model_lookup = _load_depmap_model_lookup(model_csv)
        line_keys = {
            model_id: key
            for model_id, name in model_lookup.items()
            if (key := resolve_line_key(name)) is not None
        }
        aliases = _alias_to_expression_key()
        line_keys.update(aliases)
        line_keys.update({key: key for key in aliases.values()})
        profiles = _depmap_default_rna_profiles(
            _registered_path("depmap_profiles"), _registered_path("depmap_default_profiles")
        )
        if verbose and model_csv is not None:
            print(f"  Loaded DepMap Model.csv lookup ({len(model_lookup):,} ModelIDs)")

        for key, source_id, granularity, batch_sz in (
            ("depmap_rna", "DepMap_24Q4_gene", "gene", 64),
            ("depmap_rna_transcript", "DepMap_24Q4_transcript", "transcript", 16),
        ):
            p = _registered_path(key)
            if p is None:
                continue
            if verbose:
                print(f"  Reading {key} from {p}")
            eligible = {
                entry.get("expression_key")
                for entry in load_line_expression_anchors()
                if source_id in (entry.get("source_ids") or [])
            }
            if granularity == "gene":
                # Include all verified DepMap 24Q4 RNA-seq lines from cell_line_catalog.yaml
                # (excluding HAP1 which ships packaged as DepMap_24Q4_HAP1_gene) (#1818).
                for cat_entry in load_cell_line_expression_catalog():
                    if source_id in (cat_entry.get("source_ids") or []):
                        ek = cat_entry.get("expression_key")
                        if ek:
                            eligible.add(ek)
            selected_keys = {
                label: value for label, value in line_keys.items() if value in eligible
            }
            if include_all_depmap_lines and granularity == "gene":
                packaged_keys = {
                    entry.get("expression_key")
                    for entry in load_line_expression_anchors()
                    if entry.get("expression_key")
                    and source_id not in (entry.get("source_ids") or [])
                    and any(
                        sid.startswith("DepMap_") and sid.endswith("_gene")
                        for sid in (entry.get("source_ids") or [])
                    )
                }
                for model_id, name in model_lookup.items():
                    if model_id in selected_keys:
                        continue
                    resolved = resolve_line_key(name)
                    if resolved in packaged_keys:
                        continue
                    selected_keys[model_id] = resolved or name
            for batch in _iter_depmap_csv_batches(
                p,
                granularity=granularity,
                line_keys=selected_keys,
                profiles=profiles,
                batch_lines=batch_sz,
            ):
                if batch.empty:
                    continue
                batch["source_id"] = source_id
                yield _prepare(batch)

        # --- Optional GTEx v8 54-tissue median gene TPM matrix (#56) ---
        gtex_path = _registered_path("gtex_v8_tissue_median_tpm")
        if gtex_path is not None:
            if verbose:
                print(f"  Reading gtex_v8_tissue_median_tpm from {gtex_path}")
            gtex_long = _read_gtex_median_tpm_gct(gtex_path)
            if not gtex_long.empty:
                gtex_long["source_id"] = GTEX_V8_SOURCE_ID
                yield _prepare(gtex_long)

        # --- Optional Human Protein Atlas v24 40-tissue gene TPM matrix (#56) ---
        hpa_path = _registered_path("hpa_v24_tissue_rna")
        if hpa_path is not None:
            if verbose:
                print(f"  Reading hpa_v24_tissue_rna from {hpa_path}")
            hpa_long = _read_hpa_tissue_tpm_zip(hpa_path)
            if not hpa_long.empty:
                hpa_long["source_id"] = HPA_V24_TISSUE_SOURCE_ID
                yield _prepare(hpa_long)

        # --- Optional Human Protein Atlas v24 non-DepMap cell-line gene TPM (#1818, #1821) ---
        hpa_cell_path = _registered_path("hpa_v24_cell_line_rna")
        if hpa_cell_path is not None:
            if verbose:
                print(f"  Reading hpa_v24_cell_line_rna from {hpa_cell_path}")
            eligible_hpa: dict[str, str] = {}
            for entry in (*load_line_expression_anchors(), *load_cell_line_expression_catalog()):
                if HPA_V24_CELL_LINE_SOURCE_ID not in (entry.get("source_ids") or []):
                    continue
                ek = str(entry.get("expression_key") or "").strip()
                hpa_nm = str(
                    entry.get("hpa_cell_line")
                    or (
                        ek.removeprefix("HPA_CELL:")
                        if ek.startswith("HPA_CELL:")
                        else entry.get("name") or ""
                    )
                ).strip()
                if ek and hpa_nm and hpa_nm.casefold() != "hek293":
                    eligible_hpa[hpa_nm] = ek
            for batch in _iter_hpa_cell_line_tpm_batches(
                hpa_cell_path,
                eligible_hpa_names=eligible_hpa,
            ):
                if batch.empty:
                    continue
                batch["source_id"] = HPA_V24_CELL_LINE_SOURCE_ID
                yield _prepare(batch)

        # --- Optional EMBL-EBI Expression Atlas multi-species reference RNA-seq (#1778) ---
        for src in load_line_expression_sources():
            if src.get("backend") not in {"reference_rnaseq", "mouse_rnaseq"} or (
                src.get("build_status") != "downloadable"
            ):
                continue
            dkey = str(src.get("download_key") or "").strip()
            cmap = dict(src.get("column_map") or {})
            m_path = _registered_path(dkey) if dkey else None
            if m_path is None or not cmap:
                continue
            if verbose:
                print(f"  Reading {src['source_id']} ({dkey}) from {m_path}")
            if src.get("granularity") == "transcript":
                m_long = _read_ebi_atlas_transcript_tpm(m_path, cmap)
            else:
                m_long = _read_ebi_atlas_gene_tpm(m_path, cmap)
            if not m_long.empty:
                m_long["source_id"] = str(src["source_id"])
                yield _prepare(m_long)

        # --- Optional Tier-0 / same-study paired GEO RNA-seq cohorts (#1778) ---
        for study in load_study_rnaseq_studies():
            dkey = str(study.get("download_key") or "").strip()
            s_path = _registered_path(dkey) if dkey else None
            if s_path is None:
                continue
            xkey = str(study.get("xref_download_key") or "").strip()
            x_path = _registered_path(xkey) if xkey else None
            if xkey and x_path is None:
                if verbose:
                    print(
                        f"  Skipping {study['source_id']} ({dkey}): missing xref dataset '{xkey}'"
                    )
                continue
            if verbose:
                print(f"  Reading {study['source_id']} ({dkey}) from {s_path}")
            s_long = _read_study_rnaseq_entry(study, s_path, xref_path=x_path)
            if not s_long.empty:
                s_long["source_id"] = str(study["source_id"])
                yield _prepare(s_long)

    out, n_rows, n_lines, summary_df = write_line_expression_index_streaming(
        _iter_chunks(),
        path=out_path,
        already_enriched=True,
        sources_updates=_line_expression_source_fingerprints(),
    )
    if verbose:
        if n_rows == 0:
            print(f"  No line-expression sources present — wrote empty {out}")
        else:
            size_mb = out.stat().st_size / 1e6
            print(
                f"  {n_rows:,} rows ({n_gene_total:,} gene + {n_tx_total:,} transcript) "
                f"across {n_lines} lines → {size_mb:.1f} MB"
            )
            print(f"  Wrote {out}")
    return out, n_rows, n_lines, summary_df


def build_expression(
    verbose: bool = False,
    *,
    include_all_depmap_lines: bool = False,
    out_path: Path | None = None,
) -> tuple[Path, int, int, pd.DataFrame]:
    """Build or refresh the unified RNA expression table in a streaming bounded-RAM pass (#1805, #1828).

    Canonical entry point superseding ``build_line_expression()`` naming. Writes
    directly to ``out_path`` when given, or to the active bundle's expression cache.
    """
    return _build_line_expression_streaming(
        verbose=verbose,
        include_all_depmap_lines=include_all_depmap_lines,
        out_path=out_path,
    )


def build_line_expression(
    verbose: bool = False,
    *,
    include_all_depmap_lines: bool = False,
) -> pd.DataFrame:
    """Build ``line_expression.parquet`` — per-line and GTEx tissue RNA / transcript TPM.

    Reads:

    - Every packaged CSV in ``hitlist/data/line_expression/`` that the
      ``sources.yaml`` registry marks ``build_status: packaged``.
    - Optional DepMap gene / transcript log2(TPM+1) matrices when the
      ``depmap_rna`` / ``depmap_rna_transcript`` datasets are registered
      via :mod:`hitlist.downloads` (by default retaining all lines listed in
      ``line_expression_anchors.yaml``; pass ``include_all_depmap_lines=True``
      to retain every DepMap model with gene TPM).
    - Optional GTEx v8 54-tissue median gene TPM matrix when
      ``gtex_v8_tissue_median_tpm`` is registered via :mod:`hitlist.downloads`
      (#56).

    Streams each source batch through enrichment, Ensembl backfill, and exact
    key deduplication into a single ZSTD ``ParquetWriter`` (#1805) so peak RAM
    stays bounded even across 37M+ transcript TPM rows.

    Returns
    -------
    pd.DataFrame
        The long-form table that was written.  Empty when no sources
        contain shippable data (packaged CSVs all missing AND no DepMap/GTEx
        dataset registered).
    """
    out, n_rows, _, _ = _build_line_expression_streaming(
        verbose=verbose,
        include_all_depmap_lines=include_all_depmap_lines,
    )
    if n_rows == 0:
        from .line_expression import LINE_EXPRESSION_COLUMNS

        return pd.DataFrame(columns=list(LINE_EXPRESSION_COLUMNS))
    return pd.read_parquet(out)


#: Columns selected from ``ProteomeIndex.map_peptides`` output, in its
#: own naming.  ``n_sources`` is renamed to ``n_source_proteins`` on the
#: way out, so this is the *pre-rename* view.
_FLANKING_SOURCE_COLS = (
    "gene_name",
    "gene_id",
    "protein_id",
    "position",
    "n_flank",
    "c_flank",
    "n_sources",
)

#: Rename applied between the mapper's naming and ours.
_FLANKING_RENAME = {"n_sources": "n_source_proteins"}

#: The flanking schema as it appears on observations — derived from the
#: source columns rather than restated, so adding a column to the select
#: cannot leave this behind.
_FLANKING_COLS = (
    *(_FLANKING_RENAME.get(c, c) for c in _FLANKING_SOURCE_COLS),
    "flanking_species",
)


def _load_species_index(
    organism: str,
    release: int,
    verbose: bool,
    use_uniprot: bool = False,
):
    """Build a ProteomeIndex for a given species/organism, or None if unsupported."""
    from .downloads import lookup_proteome
    from .proteome import ProteomeIndex

    entry = lookup_proteome(organism, use_uniprot=use_uniprot)
    if entry is None:
        return None, None

    canonical = entry.get("canonical_species", organism)
    kind = entry["kind"]

    if kind == "ensembl":
        species = entry.get("species", "human")
        try:
            if verbose:
                print(f"  [{canonical}] loading pyensembl (species={species}, release={release})")
            idx = ProteomeIndex.from_ensembl(
                release=release,
                species=species,
                verbose=verbose,
            )
            return idx, canonical
        except Exception as e:
            if verbose:
                print(f"  [{canonical}] pyensembl failed: {e}")
            return None, None

    # UniProt FASTA
    from .downloads import fetch_species_proteome

    path = fetch_species_proteome(organism, verbose=verbose, use_uniprot=use_uniprot)
    if path is None or not path.exists():
        return None, None
    if verbose:
        print(f"  [{canonical}] indexing FASTA {path.name}")
    idx = ProteomeIndex.from_fasta(path, verbose=verbose)
    return idx, canonical


def _collect_pmid_extra_proteomes() -> dict[int, list[dict]]:
    """Load per-PMID reference_proteomes overrides from pmid_overrides.yaml.

    Returns a map ``{pmid_int: [{"upid": "UP...", "label": "..."}, ...]}``
    preserving the per-sample ordering (host first, viruses after).  Entries
    may be either dicts with a ``uniprot`` key or bare UPID strings.
    """
    from .curation import load_pmid_overrides

    overrides = load_pmid_overrides()
    result: dict[int, list[dict]] = {}
    for pmid, entry in overrides.items():
        seen: set[str] = set()
        upids: list[dict] = []
        for sample in entry.get("ms_samples", []):
            for proteome in sample.get("reference_proteomes", []):
                if isinstance(proteome, dict):
                    upid = proteome.get("uniprot")
                    label = proteome.get("proteome_label") or proteome.get("label")
                    if proteome.get("label") and not proteome.get("proteome_label"):
                        import warnings

                        warnings.warn(
                            f"PMID {pmid}: reference_proteomes uses deprecated "
                            f"'label:' key, use 'proteome_label:' (v1.7.5).",
                            DeprecationWarning,
                            stacklevel=2,
                        )
                else:
                    upid = str(proteome).strip()
                    label = None
                if not upid or upid in seen:
                    continue
                seen.add(upid)
                upids.append({"upid": upid, "label": label or upid})
        if upids:
            try:
                result[int(pmid)] = upids
            except (ValueError, TypeError):
                continue
    return result


def _map_extra_proteomes(obs: pd.DataFrame, release: int, use_uniprot: bool) -> pd.DataFrame:
    """Fill in flanking for peptides unmapped by the primary species pass
    using per-PMID ``reference_proteomes`` overrides."""
    pmid_extras = _collect_pmid_extra_proteomes()
    if not pmid_extras:
        return obs

    from .downloads import fetch_proteome_by_upid
    from .proteome import DEFAULT_FLANK, ProteomeIndex

    # Collect per-UPID peptides (for any PMID that references it, take only
    # observations that didn't match in the primary pass)
    pmid_col = obs["pmid"] if "pmid" in obs.columns else None
    if pmid_col is None:
        return obs
    unmatched_mask = obs["gene_name"].isna()

    upid_to_peptides: dict[str, tuple[str, set[str]]] = {}
    pmid_priority: dict[int, list[str]] = {}
    for pmid_int, upid_entries in pmid_extras.items():
        sel = unmatched_mask & (pmid_col == pmid_int)
        if not sel.any():
            continue
        peptides = set(obs.loc[sel, "peptide"].dropna())
        pmid_priority[pmid_int] = [e["upid"] for e in upid_entries]
        for e in upid_entries:
            upid = e["upid"]
            label = e["label"]
            if upid not in upid_to_peptides:
                upid_to_peptides[upid] = (label, set())
            upid_to_peptides[upid][1].update(peptides)

    if not upid_to_peptides:
        return obs

    # Map peptides against each extra proteome; store per-UPID best hits
    upid_to_hits: dict[str, pd.DataFrame] = {}
    print(
        f"\n  [extras] mapping {len(upid_to_peptides)} per-PMID override proteome(s) "
        f"for {sum(len(p) for _, p in upid_to_peptides.values()):,} unmatched peptides"
    )
    for upid, (label, peptides) in upid_to_peptides.items():
        path = fetch_proteome_by_upid(upid, label=label, verbose=True)
        if path is None or not path.exists():
            continue
        idx = ProteomeIndex.from_fasta(path, verbose=False)
        flanking = idx.map_peptides(sorted(peptides), flank=DEFAULT_FLANK, verbose=False)
        if flanking.empty:
            continue
        best = flanking.sort_values("n_sources").drop_duplicates("peptide", keep="first")
        best = best[["peptide", *_FLANKING_SOURCE_COLS]].copy()
        best = best.rename(columns=_FLANKING_RENAME)
        best["flanking_species"] = label
        upid_to_hits[upid] = best.set_index("peptide")
        print(f"    [{label}] matched {len(best):,} / {len(peptides):,} peptides")

    if not upid_to_hits:
        return obs

    # For each unmatched observation, try its PMID's priority list and take
    # the first hit.  Update in place.
    for pmid_int, priority in pmid_priority.items():
        sel = unmatched_mask & (pmid_col == pmid_int)
        if not sel.any():
            continue
        for upid in priority:
            hits = upid_to_hits.get(upid)
            if hits is None:
                continue
            # Find which unmatched rows of this PMID have a hit in this UPID
            still_unmatched = unmatched_mask & (pmid_col == pmid_int) & obs["gene_name"].isna()
            if not still_unmatched.any():
                break
            peps = obs.loc[still_unmatched, "peptide"]
            matched_peps = peps[peps.isin(hits.index)]
            if matched_peps.empty:
                continue
            for col in _FLANKING_COLS:
                if col in hits.columns:
                    obs.loc[matched_peps.index, col] = matched_peps.map(hits[col])
            # Recompute unmatched_mask locally for subsequent priority items
            # within this PMID
            unmatched_mask = obs["gene_name"].isna()
    return obs


def _add_flanking(
    obs: pd.DataFrame,
    release: int = 112,
    fetch_missing: bool = True,
    use_uniprot: bool = False,
) -> pd.DataFrame:
    """Map peptides to source proteins with flanking context.

    Routes each observation to its species-specific reference proteome
    based on ``source_organism`` (with ``mhc_species`` as a fallback).
    Reports per-species and overall progress.

    Flanks are stored at :data:`~hitlist.proteome.DEFAULT_FLANK` residues per
    side, truncated at protein termini.

    Parameters
    ----------
    obs
        Observations DataFrame with ``peptide`` + ``source_organism`` columns.
    release
        Ensembl release for Ensembl-supported species.
    fetch_missing
        If True, auto-download missing UniProt proteomes.
    use_uniprot
        If True, fall back to UniProt REST search for organisms that
        aren't in the curated registry.  Resolved mappings are cached
        in the manifest.
    """
    from .proteome import DEFAULT_FLANK

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    from .downloads import fetch_species_proteome, lookup_proteome

    # Decide the organism for each observation: source_organism > mhc_species
    organism = obs["source_organism"].astype(str).str.strip()
    organism = organism.where(organism != "", obs["mhc_species"].astype(str).str.strip())
    obs = obs.assign(_flanking_organism=organism)

    # Group peptides by (registered) canonical proteome.  We cache lookups
    # by raw organism string to avoid redundant UniProt queries.
    lookup_cache: dict[str, dict | None] = {}

    def _lookup(org: str) -> dict | None:
        if org in lookup_cache:
            return lookup_cache[org]
        entry = lookup_proteome(org, use_uniprot=use_uniprot)
        lookup_cache[org] = entry
        return entry

    species_to_peptides: dict[str, set[str]] = {}
    unmapped_organisms: dict[str, int] = {}
    for org, pep in zip(obs["_flanking_organism"], obs["peptide"]):
        if not org:
            continue
        entry = _lookup(org)
        if entry is None:
            unmapped_organisms[org] = unmapped_organisms.get(org, 0) + 1
            continue
        canonical = entry.get("canonical_species", org)
        species_to_peptides.setdefault(canonical, set()).add(pep)

    total_peptides = sum(len(v) for v in species_to_peptides.values())
    n_species = len(species_to_peptides)
    print(
        f"\nMapping peptides to source proteins:"
        f"  {total_peptides:,} unique peptides across {n_species} species"
    )

    if fetch_missing and n_species:
        print("\nEnsuring reference proteomes are available ...")
        for canonical in sorted(species_to_peptides):
            fetch_species_proteome(canonical, verbose=True, use_uniprot=use_uniprot)

    # Map per species; collect representative per peptide (global)
    best_rows: list[pd.DataFrame] = []
    per_species_stats: list[tuple[str, int, int]] = []

    species_list = sorted(species_to_peptides)
    species_progress = (
        tqdm(species_list, desc="Flanking annotation", unit="species")
        if tqdm is not None and n_species > 1
        else None
    )

    for canonical in species_progress if species_progress is not None else species_list:
        peptides = species_to_peptides[canonical]
        if species_progress is not None:
            species_progress.set_postfix_str(f"{canonical} ({len(peptides):,} peps)")
        else:
            print(f"\n  [{canonical}] mapping {len(peptides):,} peptides ...")

        idx, _canonical_out = _load_species_index(
            canonical, release=release, verbose=True, use_uniprot=use_uniprot
        )
        if idx is None:
            per_species_stats.append((canonical, len(peptides), 0))
            continue

        flanking = idx.map_peptides(sorted(peptides), flank=DEFAULT_FLANK, verbose=True)
        if flanking.empty:
            per_species_stats.append((canonical, len(peptides), 0))
            continue

        best = flanking.sort_values("n_sources").drop_duplicates("peptide", keep="first")
        best = best[["peptide", *_FLANKING_SOURCE_COLS]].copy()
        best = best.rename(columns=_FLANKING_RENAME)
        best["flanking_species"] = canonical

        best_rows.append(best)
        per_species_stats.append((canonical, len(peptides), len(best)))

    # Merge per-species results into single (peptide, species) → flanking map.
    # We key on (peptide, _flanking_organism_canonical) so a given peptide
    # routed to different species via different observations can get different
    # source proteins.
    if best_rows:
        best_all = pd.concat(best_rows, ignore_index=True)
    else:
        # _FLANKING_COLS already ends with flanking_species; listing it
        # again produced a duplicate column whose rename yielded two
        # _canonical_species keys and made the merge below raise
        # "column label is not unique" — on the path where no proteome
        # maps anything, i.e. a fresh machine with no pyensembl cache.
        best_all = pd.DataFrame(columns=["peptide", *_FLANKING_COLS])

    # Attach canonical species to each obs row for the join key
    canonical_lookup: dict[str, str] = {}
    for org in obs["_flanking_organism"].unique():
        if not org:
            continue
        entry = _lookup(org)
        if entry is None:
            continue
        canonical_lookup[org] = entry.get("canonical_species", org)
    obs["_canonical_species"] = obs["_flanking_organism"].map(lambda o: canonical_lookup.get(o, ""))

    obs = obs.merge(
        best_all.rename(columns={"flanking_species": "_canonical_species"}),
        on=["peptide", "_canonical_species"],
        how="left",
    )
    obs["flanking_species"] = obs["_canonical_species"].replace("", pd.NA)
    obs = obs.drop(columns=["_canonical_species", "_flanking_organism"])

    # --- Per-sample reference_proteomes override ---
    # For PMIDs whose ms_samples list additional reference_proteomes (e.g.
    # EBV for B-LCLs, Influenza A for infected lung), try each extra
    # proteome for the peptides of that PMID that the primary mapping
    # didn't match.  First hit wins in user-specified order.
    obs = _map_extra_proteomes(obs, release=release, use_uniprot=use_uniprot)

    # --- Coverage report ---
    print("\n  Flanking coverage by species:")
    for canonical, n_peps, n_mapped in sorted(per_species_stats):
        n_obs = int((obs["flanking_species"] == canonical).sum())
        print(f"    {canonical:40s}  peptides: {n_mapped:>8,} / {n_peps:<8,}  rows: {n_obs:>10,}")

    if unmapped_organisms:
        print(f"\n  Organisms with no registered proteome ({len(unmapped_organisms)}):")
        for org, n in sorted(unmapped_organisms.items(), key=lambda x: -x[1])[:10]:
            print(f"    {org!r:60s}  {n:>10,} rows")
        if len(unmapped_organisms) > 10:
            print(f"    ... and {len(unmapped_organisms) - 10} more")

    n_mapped = int(obs["gene_name"].notna().sum())
    print(
        f"\n  Mapped: {n_mapped:,} / {len(obs):,} observations ({100 * n_mapped / len(obs):.1f}%)"
    )

    return obs


_ORIG_BUILD_BULK_PROTEOMICS = build_bulk_proteomics
_ORIG_BUILD_LINE_EXPRESSION = build_line_expression
