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

"""Load the built peptide indexes with optional filters.

Three parallel parquet indexes are built by
:func:`hitlist.builder.build_observations`:

- ``observations.parquet`` — MS-eluted immunopeptidome rows (IEDB +
  CEDAR + supplementary).  Load with :func:`load_observations`, or the
  modality-explicit alias :func:`load_ms_observations`.
- ``binding.parquet`` — binding-assay rows (refolding, MEDi, peptide
  microarray, quantitative-tier measurements).  Load with
  :func:`load_binding`.

- ``other_assays.parquet`` — structural, non-MS ligand, unknown/conflicting,
  and negative-MS evidence. Load with :func:`load_other_assays`.

The indexes share the same schema but keep evidence modalities separate.  Only the MS index gets supplementary
data and sample-level metadata joins (see :mod:`hitlist.export`).

Projected class-quality flags use the current load-time rules, including when
the index stores older flags. Empty results retain requested supported derived
columns and their types without fetching gene mappings just to form a schema.
Missing unsupported source columns are omitted, as on nonempty projections.

Membership filters (all ``str | list[str]`` arguments) split commas in scalar
strings and in every list element, trim surrounding whitespace, and ignore
blank tokens. ``None`` leaves the axis unfiltered. An explicitly empty/blank
selection matches no rows, except ``mhc_restriction`` and ``mhc_allele_in_set``
which require at least one usable allele and raise ``ValueError`` otherwise.
Non-string elements raise ``TypeError``. Scalar-only ``source``, ``species``
and ``mhc_class`` retain their individual matching rules. Candidate-set filters
on legacy indexes without ``mhc_allele_set`` require rebuilding the index.

Usage::

    from hitlist.observations import load_ms_observations, load_binding

    ms = load_ms_observations(mhc_class="I")
    bd = load_binding(mhc_class="I", mhc_restriction="HLA-A*02:01")

For callers that explicitly want both — e.g. affinity-predictor training
pipelines, or CLI flags like tsarina's ``--include-binding-assays`` —
:func:`load_all_evidence` returns a UNION with an ``evidence_kind`` column
(``"ms"`` / ``"binding"``).  Filters apply symmetrically to both indexes.

Species axes (#46 / #306)
-------------------------
A pMHC observation has THREE independent species axes — keep them straight:

================  =========================================================
``mhc_species``   Species of the MHC molecule, derived authoritatively from
                  the allele string (``HLA-*`` → Homo sapiens, ``H2-*`` →
                  Mus musculus, ``DLA-*`` → Canis, ...).  Filter: ``species=``.
``source_species``  **Canonical** species of the source proteome the peptide
                  was sequenced from.  Normalized; coalesces the two raw IEDB
                  inputs below.  Filter: ``source_species=``.  PREFER THIS.
``host_organism`` Species the cells/tissue lived in at MS sampling (normalized
                  from raw ``host``).  Filter: ``host_species=``.
================  =========================================================

The source-proteome axis has two **raw** IEDB inputs that ``source_species``
normalizes over: ``source_organism`` ("Source Organism", strain-level, e.g.
``Mus musculus C57BL/6``) and ``species`` ("Epitope | Species", species-rank,
e.g. ``Mus musculus``).  They describe the *same* axis at different
granularity.  **``species`` is a deprecated/legacy column name** — it collides
with the English "which species" and is kept only for backward compatibility
(the species-summary export still emits it).  New code should read
``source_species`` (or the raw ``source_organism``), never bare ``species``.
When the source proteome and the MHC come from different vertebrate genera the
row is *chimeric* — see ``is_chimeric`` / ``is_engineered_mhc`` / ``xenograft``
and ``exclude_chimeric=``.
"""

from __future__ import annotations

import os
import re
from functools import WRAPPER_ASSIGNMENTS, lru_cache, wraps
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .curation import normalize_serotype_query as _normalize_serotype_query
from .dataset import dataset_cache_check, dataset_path, dataset_snapshot
from .downloads import data_dir
from .filter_values import normalize_filter_values
from .ligand_types import (
    LIGAND_TYPES,
    NONLINEAR_TYPES,
    annotate_ligands,
    ligand_types,
    short_class_ii_mask,
)
from .pandas_utils import fillna_scalar_safe


@lru_cache(maxsize=8)
def _unique_restrictions(path_str: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    """Cached unique values of the ``mhc_restriction`` column for a parquet
    file, keyed by ``(path, mtime_ns, size)`` so a rebuild invalidates.

    Nanosecond mtime + size guards against same-second rebuild collisions
    on filesystems with 1s mtime resolution (HFS+, some network mounts).
    The set of distinct restriction strings is small (~hundreds) and
    changes only when the parquet rebuilds, but we use it on every
    set-aware ``mhc_restriction`` filter call — caching avoids re-reading
    the full column off disk for each query.
    """
    table = pq.read_table(path_str, columns=["mhc_restriction"])
    return tuple(table.column("mhc_restriction").unique().to_pylist())


def _unique_restrictions_for(path: Path) -> tuple[str, ...]:
    """``_unique_restrictions`` keyed by the file's stat tuple."""
    st = os.stat(path)
    return _unique_restrictions(str(path), st.st_mtime_ns, st.st_size)


def observations_path() -> Path:
    """Path to the MS-eluted observations parquet file."""
    return dataset_path("observations.parquet", root=data_dir())


_ATTRIBUTION_CONTEXT_COLUMNS = (
    "pmid",
    "mhc_restriction",
    "mhc_class",
    "cell_name",
    "source_tissue",
    "disease",
    "antigen_processing_comments",
    "assay_comments",
)


@lru_cache(maxsize=2)
def _attribution_context_for_file(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    """Compact source patterns, independent of output filters and rebuild-safe."""
    parquet = pq.ParquetFile(path)
    columns = [c for c in _ATTRIBUTION_CONTEXT_COLUMNS if c in parquet.schema_arrow.names]
    patterns: set[tuple] = set()
    for batch in parquet.iter_batches(batch_size=10000, columns=columns):
        frame = batch.to_pandas()
        frame = frame.reindex(columns=_ATTRIBUTION_CONTEXT_COLUMNS)
        frame["pmid"] = pd.to_numeric(frame["pmid"], errors="coerce")
        frame = frame[frame["pmid"].notna()].copy()
        for column in _ATTRIBUTION_CONTEXT_COLUMNS[1:]:
            frame[column] = frame[column].astype("string").fillna("")
        patterns.update(frame.drop_duplicates().itertuples(index=False, name=None))
    return pd.DataFrame(sorted(patterns), columns=_ATTRIBUTION_CONTEXT_COLUMNS)


def _load_attribution_context(pmids) -> pd.DataFrame:
    """Return independent, narrow study context; never expose the cached frame."""
    path = observations_path()
    stat = path.stat()
    context = _attribution_context_for_file(str(path), stat.st_mtime_ns, stat.st_size)
    return context[context["pmid"].isin(pmids)].copy()


def binding_path() -> Path:
    """Path to the binding-assay parquet file."""
    return dataset_path("binding.parquet", root=data_dir())


def other_assays_path() -> Path:
    """Path to retained structural, non-MS ligand, unknown and negative-MS assays."""
    return dataset_path("other_assays.parquet", root=data_dir())


def _package_stamp(directory):
    # The package verifier covers all files, including inherited manifests.
    stamp = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            stat = path.stat()
            stamp.append(
                (path.relative_to(directory), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            )
    return tuple(stamp)


@lru_cache(maxsize=4)
def _verified_package(directory, stamp):
    import hashlib
    import json

    raw = (directory / "manifest.json").read_bytes()
    envelope = json.loads(raw)
    if envelope.get("schema_version") in (1, 2) and "native_field_disposition" in envelope:
        from .mhc_evidence import verify_mhc_evidence_package

        manifest = verify_mhc_evidence_package(directory)
    elif envelope.get("schema_version") == 2 and "cohort_manifest_sha256" in envelope:
        from .context_evidence import verify_context_evidence_package

        manifest = verify_context_evidence_package(directory)
    else:
        from .evidence_store import EvidenceStore

        manifest = EvidenceStore.open(directory).manifest
    files = manifest.get("files", {})
    if "native/observations.parquet" not in files:
        raise ValueError(f"Package lacks verified native MS observations: {directory}")
    for path in (directory / "native").glob("*.parquet"):
        if str(path.relative_to(directory)) not in files:
            raise ValueError(f"Unlisted native table in evidence package: {path.name}")
    if stamp != _package_stamp(directory):
        raise ValueError(f"Package changed during verification: {directory}")
    return {
        "evidence_package_path": str(directory),
        "evidence_package_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "evidence_package_schema_version": manifest["schema_version"],
        "evidence_package_catalog_schema_version": manifest.get("catalog_schema_version"),
        "hitlist_version": manifest.get("hitlist_version", ""),
    }


_NATIVE_TABLE_MODALITY_KEYS: dict[str, str] = {
    "observations": "ms",
    "mhc_ligand_ms_observations": "ms",
    "binding": "binding",
    "mhc_ligand_binding_observations": "binding",
    "other_assays": "other",
    "mhc_ligand_other_observations": "other",
}


def verify_package(package: str | Path) -> dict[str, object]:
    """Verify an evidence package and return manifest metadata + per-modality Parquet row counts (#1030).

    Verifies the manifest and all native Parquet tables using the same cached
    SHA-256 verifier as :func:`load_observations` without loading row data.
    Reads Parquet footers to populate ``modality_rows`` keyed by logical
    modality name (``"ms"``, ``"binding"``, ``"other"``, matching
    :func:`load_all_evidence` across both legacy ``observations.parquet`` and
    renamed ``mhc_ligand_*_observations.parquet`` layouts).
    """
    directory = Path(package).expanduser().resolve()
    stamp = _package_stamp(directory)
    meta = dict(_verified_package(directory, stamp))
    native_dir = directory / "native"
    modality_rows: dict[str, int] = {}
    if native_dir.is_dir():
        for table_path in sorted(native_dir.glob("*.parquet")):
            key = _NATIVE_TABLE_MODALITY_KEYS.get(table_path.stem, table_path.stem)
            modality_rows[key] = int(pq.read_metadata(table_path).num_rows)
    if _package_stamp(directory) != stamp:
        raise ValueError(f"Package changed during verification: {directory}")
    meta["modality_rows"] = modality_rows
    return meta


def clear_package_cache() -> None:
    """Clear the cached evidence-package verification results (#1030)."""
    _verified_package.cache_clear()


def _index_snapshot(loader):
    @wraps(loader)
    def read(*args, package=None, **kwargs):
        package = package if package is not None else os.environ.get("HITLIST_EVIDENCE_PACKAGE")
        directory = None
        attrs = {}
        if package:
            directory = Path(package).expanduser().resolve()
            stamp = _package_stamp(directory)
            attrs = _verified_package(directory, stamp)
        with dataset_snapshot(directory=directory / "native" if directory else None) as base:
            frame = loader(*args, package=package, **kwargs)
        if directory and _package_stamp(directory) != stamp:
            raise ValueError(f"Package changed during read: {directory}")
        frame.attrs.update(attrs or {"dataset_path": str(base)})
        return frame

    return read


def ensure_observations_built(*, quiet=True):
    """Return the current local index, building it when missing or stale."""
    from contextlib import redirect_stderr, redirect_stdout

    from .builder import build_observations

    if is_built() and observations_cache_is_current() is not False:
        return observations_path()
    if quiet:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return build_observations()
    return build_observations()


@_index_snapshot
def load_other_assays(*, package: str | Path | None = None, **filters) -> pd.DataFrame:
    """Load other assays with the same keyword filters as load_observations.

    Retains assay_modality and raw method/response/polarity fields. These rows
    are excluded from the MS/binding training union. A rebuilt index is required.
    """
    return _load_peptide_index(other_assays_path(), index_name="Other assays", **filters)


def is_built() -> bool:
    """Check if the observations table has been built."""
    return observations_path().exists()


def is_binding_built() -> bool:
    """Check if the binding-assay table has been built."""
    return binding_path().exists()


@dataset_cache_check
def observations_cache_is_current() -> bool | None:
    """Whether the built MS/binding indexes are current, without building anything.

    :func:`is_built` only says a parquet exists. A consumer that gates on it
    serves a legacy artifact forever once the package's schema or curation
    moves on (#448). This answers the question ``build_observations(force=False)``
    asks before deciding to skip — artifact version, source and curation
    fingerprints, parquet fingerprints — and does nothing else: no output, no
    writes, and no download of an externalized curation asset that a wheel
    install has not cached yet (such an asset makes the cache read as stale,
    which is the verdict a build would reach too, since fetching it stamps a
    fresh mtime).

    Returns
    -------
    bool | None
        ``True`` if a build would be a no-op, ``False`` if it would rebuild,
        ``None`` when no IEDB/CEDAR source is registered, so validity cannot
        be judged (``build_observations`` would raise rather than answer).
    """
    import json

    from .builder import _cache_is_valid, _meta_path, _published_bundle_is_valid, _source_paths

    paths = _source_paths()
    if not paths:
        meta = _meta_path()
        if meta.exists():
            try:
                stored = json.loads(meta.read_text())
            except json.JSONDecodeError:
                return False
            if isinstance(stored, dict) and "ci_corpus_manifest_version" in stored:
                return _published_bundle_is_valid(fetch_missing_assets=False)
        return None
    return _cache_is_valid(paths, fetch_missing_assets=False)


@_index_snapshot
def load_observations(
    mhc_class: str | None = None,
    species: str | None = None,
    source_species: str | list[str] | None = None,
    host_species: str | list[str] | None = None,
    exclude_chimeric: bool = False,
    source: str | None = None,
    mhc_restriction: str | list[str] | None = None,
    mhc_allele_in_set: str | list[str] | None = None,
    mhc_allele_provenance: str | list[str] | None = None,
    restriction_evidence: str | list[str] | None = None,
    serotype_source: str | list[str] | None = None,
    gene_name: str | list[str] | None = None,
    gene_id: str | list[str] | None = None,
    peptide: str | list[str] | None = None,
    serotype: str | list[str] | None = None,
    length_min: int | None = None,
    length_max: int | None = None,
    exclude_class_label_suspect: bool = False,
    exclude_class_label_implausible: bool = False,
    exclude_non_peptide_ligand: bool = True,
    columns: list[str] | None = None,
    *,
    attach_genes: bool = False,
    ligand_type: str | list[str] | None = None,
    package: str | Path | None = None,
) -> pd.DataFrame:
    """Load the built MS observations table with optional filters.

    The table contains only MS-eluted immunopeptidome observations.
    Binding-assay data is in a separate parquet — use
    :func:`load_binding` for that.

    Parameters
    ----------
    package
        Verified evidence package directory. Defaults to HITLIST_EVIDENCE_PACKAGE, then the local bundle.
    mhc_class
        Filter to ``"I"``, ``"II"``, or ``"non classical"``.
    species
        Filter by **MHC** species (e.g. ``"Homo sapiens"``) — peptides on a
        human MHC molecule, engineered or native. One of the three species
        axes (#46) that the legacy single ``species`` flag conflated; pair
        with ``source_species`` / ``host_species`` to disambiguate.
    source_species
        Filter by **proteome** species — peptides sequenced from a given
        organism's proteins (``source_organism``), regardless of MHC. In a
        chimeric system (e.g. dog tumor expressing human HLA) this is the dog,
        while ``species`` is human. Accepts a string or list.
    host_species
        Filter by **host** species — the organism the cells/tissue lived in at
        MS sampling (``host``). Distinguishes a native human sample from a
        human-tumor xenograft grown in a mouse. Accepts a string or list.
    exclude_chimeric
        When True, drop rows where the source proteome and the MHC come from
        different vertebrate-host genera (engineered-MHC / xenograft systems —
        HLA-transgenic rats, allogeneic-HLA transfectants, NetH2pan training).
        Use for high-confidence fully-isogenic training data. Default False.
        See ``is_chimeric`` / ``is_engineered_mhc`` / ``xenograft`` (the
        load-time-derived axis columns, projectable via ``columns=``).
    source
        Filter by data source (``"iedb"``, ``"cedar"``, ``"supplement"``).
    mhc_restriction
        **Exact** MHC allele filter on the row's recorded restriction
        (e.g. ``"HLA-A*02:01"``).  Misses class-only rows where the
        donor is multi-allelic — for those, use ``mhc_allele_in_set``.
    mhc_allele_in_set
        Set-membership filter: keep rows whose ``mhc_allele_set``
        (the candidate-allele set from ``expand_allele_set`` — see #137,
        #45) contains any of the listed alleles.  This is the right
        knob for queries like *"show me HLA-A*02:01 melanoma peptides"*
        that need to recover **multi-allelic patient tumor cohorts**
        where IEDB stored only the class label.  Strict subset of
        ``mhc_restriction``: a 4-digit row passes both filters; a
        class-only row with a curated set passes only ``mhc_allele_in_set``.
    mhc_allele_provenance
        Filter by how a row's allele set was obtained:

        - ``"exact"`` — restriction was already 4-digit, set = {restriction}
        - ``"peptide_attribution"`` — set narrowed via per-peptide
          attribution from the paper supplement (#45, e.g. Sarkizova 2020
          patient tumor cohort)
        - ``"sample_allele_match"`` — set = donor's typed alleles from
          IEDB ``Host | MHC Types Present``
        - ``"curated_sample_typing"`` — candidates from the named supplementary
          MS sample. The reported peptide restriction remains blank.
        - ``"pmid_class_pool"`` — set = curated per-PMID pool when no
          per-row donor typing was recorded
        - ``"peptide_locus_match"`` / ``"sample_locus_match"`` /
          ``"pmid_locus_pool"`` — exact typing from the corresponding tier,
          intersected with reported MHC species, class and gene/locus. These
          candidate sets retain the original coarse restriction and resolution;
          even a singleton does not establish an exact allele assignment.
        - ``"peptide_serotype_match"`` / ``"sample_serotype_match"`` /
          ``"pmid_serotype_pool"`` — exact typing from the corresponding tier,
          intersected with the reported serotype's catalogued membership.
          The reported serotype stays separate from the inferred candidate set.
        - ``"haplotype_roster"`` — exact members of a populated, class-scoped
          mhcgnomes haplotype roster; the reported haplotype stays unchanged.
        - ``"unmatched"`` — set empty (no compatible exact typing or no
          supported restriction statement; blanks stay unmatched)

        Use ``"exact"`` for strict allele-resolved training data;
        ``"peptide_attribution"`` for sample-narrowed multi-allelic
        cohorts; the others depending on tolerance for set noise.
    restriction_evidence
        Filter independently by how the named peptide-to-MHC restriction was
        established: ``"experimental"``, ``"monoallelic"``, ``"predicted"``,
        or ``"unknown"``. Unlike ``mhc_allele_provenance``, this axis describes
        evidentiary strength rather than where the candidate allele set came
        from.
    serotype_source
        Filter by whether the row's serotype is primary data or a projection:
        ``"reported"`` (the study typed serologically and no molecule was
        measured), ``"derived"`` (computed from a named molecule through
        mhcgnomes' membership table), or ``"donor_set"`` (a union over a
        donor's typed alleles, so the serotype is a candidate rather than the
        restriction's identity). Use ``"reported"`` to restrict a serotype
        query to serological observations rather than this library's
        projections of molecular ones.
    gene_name, gene_id
        Gene filters — resolved through the peptide mappings sidecar.
    length_min, length_max
        Inclusive peptide length bounds. ``length_min=8, length_max=11``
        filters to MHC-I-compatible peptides; ``length_min=12,
        length_max=25`` to MHC-II. ``None`` (default) means no bound.
    exclude_class_label_suspect
        When True, drop rows where the peptide length disagrees with
        the curated MHC class severely (class I ≤7 or ≥15 aa; class II
        ≤7 or ≥45 aa). Borderline lengths are retained.
        See ``mhc_class_label_suspect`` flag (#182). Useful for model
        training pipelines that should not see IEDB class-label drift.
    exclude_non_peptide_ligand
        By default exclude explicitly non-peptidic objects and rows under
        non-peptide restriction systems. Pass False to inspect both groups.
        The restriction-only flag is ``is_non_peptide_restriction``.
    ligand_type
        Select reported material independently with ``linear_peptide``,
        ``non_peptidic``, ``discontinuous_peptide`` or ``unknown``.
        The default exclusion still applies. Legacy indexes without source
        type evidence report ``unknown``.
    peptide, serotype, columns
        See module docstring.

    Raises
    ------
    FileNotFoundError
        If the observations table has not been built yet.
    """
    return _load_peptide_index(
        observations_path(),
        index_name="Observations",
        mhc_class=mhc_class,
        species=species,
        source_species=source_species,
        host_species=host_species,
        exclude_chimeric=exclude_chimeric,
        source=source,
        mhc_restriction=mhc_restriction,
        mhc_allele_in_set=mhc_allele_in_set,
        mhc_allele_provenance=mhc_allele_provenance,
        restriction_evidence=restriction_evidence,
        serotype_source=serotype_source,
        gene_name=gene_name,
        gene_id=gene_id,
        peptide=peptide,
        serotype=serotype,
        length_min=length_min,
        length_max=length_max,
        exclude_class_label_suspect=exclude_class_label_suspect,
        exclude_class_label_implausible=exclude_class_label_implausible,
        exclude_non_peptide_ligand=exclude_non_peptide_ligand,
        ligand_type=ligand_type,
        columns=columns,
        attach_genes=attach_genes,
    )


#: Everything ``wraps`` normally copies except the identity fields: the
#: alias must keep reporting its own name, or ``help()``, tracebacks,
#: profiler rows and Sphinx all label it ``load_observations``.
_ALIAS_ASSIGNMENTS = tuple(
    a for a in WRAPPER_ASSIGNMENTS if a not in ("__name__", "__qualname__", "__doc__")
)


@wraps(ensure_observations_built, assigned=_ALIAS_ASSIGNMENTS, updated=())
def ensure_mhc_bundle_built(*args, **kwargs):
    """Return the current local MHC bundle, building it when missing or stale (#1035)."""
    return ensure_observations_built(*args, **kwargs)


@wraps(load_other_assays, assigned=_ALIAS_ASSIGNMENTS, updated=())
def load_other_mhc_assays(*args, **kwargs) -> pd.DataFrame:
    """Load structural, non-MS, and negative-MS MHC assays (#1035)."""
    return load_other_assays(*args, **kwargs)


@wraps(observations_cache_is_current, assigned=_ALIAS_ASSIGNMENTS, updated=())
def mhc_bundle_is_current(*args, **kwargs) -> bool | None:
    """Whether the built multi-table MHC bundle is current, without building anything (#1035)."""
    return observations_cache_is_current(*args, **kwargs)


@wraps(load_observations, assigned=_ALIAS_ASSIGNMENTS, updated=())
def load_mhc_elution(*args, **kwargs) -> pd.DataFrame:
    """Load MS-eluted MHC ligand observations (#1035)."""
    return load_observations(*args, **kwargs)


@wraps(load_observations, assigned=_ALIAS_ASSIGNMENTS, updated=())
def load_ms_observations(*args, **kwargs) -> pd.DataFrame:
    return load_observations(*args, **kwargs)


load_ms_observations.__doc__ = (
    "Alias for :func:`load_observations` with the modality explicit in "
    "the name.\n\n    Delegates rather than restating the signature: it "
    "previously re-declared all 20 filter parameters and hand-forwarded "
    "each one, so adding a filter to ``load_observations`` and forgetting "
    "this copy would silently drop it. ``functools.wraps`` keeps the full "
    "signature visible to ``inspect.signature`` and to IDEs.\n    "
)


def load_ms_observations_with_context(
    *args,
    bundle: str | Path | None = None,
    root=None,
    context_columns: list[str] | tuple[str, ...] | None = None,
    compute_if_missing: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Load MS observations joined with sample/condition context from ``samples.parquet``.

    Accepts the same filter keyword arguments as :func:`load_ms_observations`.
    When ``bundle`` is provided, reads observations and ``samples.parquet``
    from that bundle directory; otherwise uses the active dataset snapshot.
    """
    from .bundle_tables import attach_sample_context
    from .dataset import bundle_path

    if bundle is not None:
        obs_dir = bundle_path(None, root=root, bundle=bundle)
        with dataset_snapshot(directory=obs_dir):
            obs = load_ms_observations(*args, **kwargs)
    else:
        obs = load_ms_observations(*args, **kwargs)
    return attach_sample_context(
        obs,
        bundle=bundle,
        root=root,
        columns=context_columns,
        compute_if_missing=compute_if_missing,
    )


@_index_snapshot
def load_binding(
    mhc_class: str | None = None,
    species: str | None = None,
    source_species: str | list[str] | None = None,
    host_species: str | list[str] | None = None,
    exclude_chimeric: bool = False,
    source: str | None = None,
    mhc_restriction: str | list[str] | None = None,
    mhc_allele_in_set: str | list[str] | None = None,
    mhc_allele_provenance: str | list[str] | None = None,
    restriction_evidence: str | list[str] | None = None,
    serotype_source: str | list[str] | None = None,
    gene_name: str | list[str] | None = None,
    gene_id: str | list[str] | None = None,
    peptide: str | list[str] | None = None,
    serotype: str | list[str] | None = None,
    length_min: int | None = None,
    length_max: int | None = None,
    exclude_class_label_suspect: bool = False,
    exclude_class_label_implausible: bool = False,
    exclude_non_peptide_ligand: bool = True,
    columns: list[str] | None = None,
    *,
    attach_genes: bool = False,
    ligand_type: str | list[str] | None = None,
    package: str | Path | None = None,
) -> pd.DataFrame:
    """Load the built binding-assay table with optional filters.

    Short class II assays are retained with ``is_short_class_ii_binding=True``
    for review. Rebuild older indexes to recover previously dropped rows.

    The binding index contains rows flagged as binding assays (peptide
    microarray, refolding, MEDi, quantitative-tier measurements).
    Supplementary data never contributes here — all supplementary
    rows are manually curated as MS.

    Filters match :func:`load_observations`.  Raises FileNotFoundError
    if the binding index has not been built yet.
    """
    return _load_peptide_index(
        binding_path(),
        index_name="Binding",
        mhc_class=mhc_class,
        species=species,
        source_species=source_species,
        host_species=host_species,
        exclude_chimeric=exclude_chimeric,
        source=source,
        mhc_restriction=mhc_restriction,
        mhc_allele_in_set=mhc_allele_in_set,
        mhc_allele_provenance=mhc_allele_provenance,
        restriction_evidence=restriction_evidence,
        serotype_source=serotype_source,
        gene_name=gene_name,
        gene_id=gene_id,
        peptide=peptide,
        serotype=serotype,
        length_min=length_min,
        length_max=length_max,
        exclude_class_label_suspect=exclude_class_label_suspect,
        exclude_class_label_implausible=exclude_class_label_implausible,
        exclude_non_peptide_ligand=exclude_non_peptide_ligand,
        ligand_type=ligand_type,
        columns=columns,
        attach_genes=attach_genes,
    )


@wraps(load_binding, assigned=_ALIAS_ASSIGNMENTS, updated=())
def load_mhc_binding(*args, **kwargs) -> pd.DataFrame:
    """Load MHC binding-assay observations (#1035)."""
    return load_binding(*args, **kwargs)


_VALID_EVIDENCE_MODALITIES: tuple[str, ...] = ("ms", "binding", "other")
_EVIDENCE_MODALITY_ALIASES: dict[str, str] = {
    "ms": "ms",
    "mhc_elution": "ms",
    "binding": "binding",
    "mhc_binding": "binding",
    "other": "other",
    "other_mhc": "other",
}


@_index_snapshot
def load_all_evidence(
    mhc_class: str | None = None,
    species: str | None = None,
    source_species: str | list[str] | None = None,
    host_species: str | list[str] | None = None,
    exclude_chimeric: bool = False,
    source: str | None = None,
    mhc_restriction: str | list[str] | None = None,
    mhc_allele_in_set: str | list[str] | None = None,
    mhc_allele_provenance: str | list[str] | None = None,
    restriction_evidence: str | list[str] | None = None,
    serotype_source: str | list[str] | None = None,
    gene_name: str | list[str] | None = None,
    gene_id: str | list[str] | None = None,
    peptide: str | list[str] | None = None,
    serotype: str | list[str] | None = None,
    length_min: int | None = None,
    length_max: int | None = None,
    exclude_class_label_suspect: bool = False,
    exclude_class_label_implausible: bool = False,
    exclude_non_peptide_ligand: bool = True,
    columns: list[str] | None = None,
    *,
    attach_genes: bool = False,
    ligand_type: str | list[str] | None = None,
    modalities: tuple[str, ...] | list[str] | str | None = None,
    package: str | Path | None = None,
) -> pd.DataFrame:
    """Union of MS, binding and other assays with an ``evidence_kind`` column.

    Applies the same filters to all selected indexes, tags each row with
    ``evidence_kind ∈ {"ms", "binding", "other"}``, and concatenates. Missing
    indexes are silently skipped — the result is whatever has been built
    (both, one, or empty). Pass ``modalities=("ms", "binding")`` to load a
    subset without probing or reading unselected modality files (#1030).

    Filter semantics match :func:`load_observations`. Column projection
    via ``columns=`` will always also include ``evidence_kind`` in the
    output, even if not listed, so downstream consumers can always tell
    the evidence populations apart.

    Returns
    -------
    pd.DataFrame
        Concatenated frame. Empty with an ``evidence_kind`` column when
        no selected index has been built.
    """
    if modalities is None:
        selected_modalities = _VALID_EVIDENCE_MODALITIES
    else:
        raw_mods = [modalities] if isinstance(modalities, str) else list(modalities)
        selected_list: list[str] = []
        for mod in raw_mods:
            raw_key = str(mod).strip().lower()
            key = _EVIDENCE_MODALITY_ALIASES.get(raw_key)
            if key is None:
                raise ValueError(
                    f"Unknown evidence modality {mod!r}; expected one of "
                    f"{_VALID_EVIDENCE_MODALITIES} (or explicit aliases "
                    f"{tuple(k for k in _EVIDENCE_MODALITY_ALIASES if k not in _VALID_EVIDENCE_MODALITIES)})"
                )
            if key not in selected_list:
                selected_list.append(key)
        selected_modalities = tuple(selected_list)

    kwargs = {
        "mhc_class": mhc_class,
        "species": species,
        "source_species": source_species,
        "host_species": host_species,
        "exclude_chimeric": exclude_chimeric,
        "source": source,
        "mhc_restriction": mhc_restriction,
        "mhc_allele_in_set": mhc_allele_in_set,
        "mhc_allele_provenance": mhc_allele_provenance,
        "restriction_evidence": restriction_evidence,
        "serotype_source": serotype_source,
        "gene_name": gene_name,
        "gene_id": gene_id,
        "peptide": peptide,
        "serotype": serotype,
        "length_min": length_min,
        "length_max": length_max,
        "exclude_class_label_suspect": exclude_class_label_suspect,
        "exclude_class_label_implausible": exclude_class_label_implausible,
        "exclude_non_peptide_ligand": exclude_non_peptide_ligand,
        "ligand_type": ligand_type,
        "columns": columns,
        "attach_genes": attach_genes,
    }

    if package:
        kwargs["package"] = package
    parts: list[pd.DataFrame] = []
    for mod in selected_modalities:
        if mod == "ms" and is_built():
            obs = load_observations(**kwargs)
            obs["evidence_kind"] = "ms"
            parts.append(obs)
        elif mod == "binding" and is_binding_built():
            binding = load_binding(**kwargs)
            binding["evidence_kind"] = "binding"
            parts.append(binding)
        elif mod == "other" and other_assays_path().exists():
            other = load_other_assays(**kwargs)
            other["evidence_kind"] = "other"
            parts.append(other)

    if not parts:
        return pd.DataFrame({"evidence_kind": pd.Series(dtype=str)})
    return pd.concat(parts, ignore_index=True, sort=False)


# Columns added at load time, not stored in the parquet. The map records
# which underlying parquet columns each derived column depends on so a
# caller-supplied ``columns=[...]`` projection can pull the deps in
# (otherwise pyarrow rejects the pushdown with "No match for FieldRef").
_DERIVED_COLUMN_DEPS: dict[str, tuple[str, ...]] = {
    "serotype": ("serotypes",),
    **dict.fromkeys(
        (
            "assay_modality",
            "assay_modality_source",
            "is_ms_observation",
            "is_binding_assay",
            "ms_outcome_status",
        ),
        (
            "assay_method",
            "response_measured",
            "source",
            "qualitative_measurement",
            "assay_comments",
        ),
    ),
    "mhc_class_label_suspect": ("mhc_class", "peptide"),
    "mhc_class_label_severity": ("mhc_class", "peptide"),
    # Stored at scan time post-#228, but recomputable from
    # ``mhc_restriction`` so caller projections work on stale parquets.
    "is_non_peptide_ligand": ("mhc_restriction", "epitope_object_type_raw"),
    "is_non_peptide_restriction": ("mhc_restriction",),
    "ligand_type": ("epitope_object_type_raw",),
    "is_short_class_ii_binding": ("mhc_class", "peptide", "epitope_object_type_raw"),
    # Post-#238 these columns are NO LONGER stored on observations.parquet.
    # ``load_observations`` joins them on demand from peptide_mappings.parquet
    # using ``peptide`` as the join key.  Pre-#238 parquets that still carry
    # the columns pass through unchanged.
    "gene_names": ("peptide",),
    "gene_ids": ("peptide",),
    "protein_ids": ("peptide",),
    "n_source_proteins": ("peptide",),
    "n_source_genes": ("peptide",),
    # Multi-axis species columns (#46). Derived at load time from the
    # already-stored host / source_organism / mhc_species so they work on
    # parquets built before this schema, mirroring is_non_peptide_ligand.
    "host_organism": ("host",),
    "source_species": ("source_organism", "species"),
    "is_chimeric": ("source_organism", "species", "mhc_species", "host"),
    "is_engineered_mhc": ("source_organism", "species", "mhc_species", "host"),
    "xenograft": ("source_organism", "species", "host", "mhc_species"),
}

# Missing derived columns on an empty result need no source lookup. Preserve
# existing columns (including stored dtypes); use these only to complete an
# explicitly requested schema, never to manufacture evidence on nonempty rows.
_EMPTY_DERIVED_DTYPES = {
    "assay_modality": "category",
    "assay_modality_source": "category",
    "is_ms_observation": bool,
    "is_binding_assay": bool,
    "ms_outcome_status": str,
    "mhc_class_label_suspect": bool,
    "mhc_class_label_severity": object,
    "is_non_peptide_ligand": bool,
    "is_non_peptide_restriction": bool,
    "ligand_type": "string",
    "is_short_class_ii_binding": bool,
    "gene_names": str,
    "gene_ids": str,
    "protein_ids": str,
    "n_source_proteins": "int64",
    "n_source_genes": "int64",
    "host_organism": str,
    "source_species": str,
    "is_chimeric": bool,
    "is_engineered_mhc": bool,
    "xenograft": bool,
}

#: The #46 species-axis columns derived together by ``_attach_species_axes``.
_SPECIES_AXIS_COLUMNS: tuple[str, ...] = (
    "host_organism",
    "source_species",
    "is_chimeric",
    "is_engineered_mhc",
    "xenograft",
)


def _source_organism_with_fallback(df: pd.DataFrame) -> pd.Series:
    """Coalesce source evidence without letting missing-value labels block fallback.

    The original raw columns are untouched. A valid source_organism takes
    precedence over legacy species, including when the two disagree.
    """
    source = pd.Series("", index=df.index, dtype="string")
    for column in ("source_organism", "species"):
        if column not in df.columns:
            continue
        candidate = df[column].astype("string").fillna("").str.strip()
        candidate = candidate.mask(candidate.str.lower().isin({"unknown", "unidentified"}), "")
        source = source.where(source.ne(""), candidate)
    return source.astype(str)


def _attach_species_axes(df: pd.DataFrame) -> pd.DataFrame:
    """Add the #46 multi-axis species columns to ``df`` in place.

    Derives, when absent, the normalized ``host_organism`` / ``source_species``
    binomials and the ``is_chimeric`` / ``is_engineered_mhc`` / ``xenograft``
    booleans from the stored ``host`` / ``source_organism`` / ``mhc_species``
    columns. Uses unique-value maps so the per-call cost stays sub-second on
    the full index (only a few hundred distinct organism tuples). Columns that
    already exist (e.g. on a future parquet that materializes them) are left
    untouched. Missing input columns yield empty / ``False`` axis columns.
    """
    from .curation import (
        is_chimeric_system,
        is_engineered_mhc,
        is_xenograft,
        normalize_species,
    )

    # fillna("") BEFORE astype(str): a bare .astype(str) turns NaN into the
    # literal "nan"/"None", which then survives the .dropna()/.fillna("") below
    # and gets normalized into a phantom species value instead of blank.
    host = (
        fillna_scalar_safe(df["host"], "").astype(str)
        if "host" in df.columns
        else pd.Series("", index=df.index)
    )
    src = _source_organism_with_fallback(df)
    mhc = (
        fillna_scalar_safe(df["mhc_species"], "").astype(str)
        if "mhc_species" in df.columns
        else pd.Series("", index=df.index)
    )
    if "host_organism" not in df.columns:
        uniq = host.dropna().unique()
        m = {h: normalize_species(h) for h in uniq}
        df["host_organism"] = host.map(m).fillna("").astype(str)
    if "source_species" not in df.columns:
        uniq = src.unique()
        m = {s: normalize_species(s) for s in uniq}
        df["source_species"] = src.map(m).fillna("").astype(str)
    if "is_chimeric" not in df.columns:
        triples = {(s, m, h) for s, m, h in zip(src, mhc, host)}
        flag = {t: is_chimeric_system(*t) for t in triples}
        df["is_chimeric"] = [flag[(s, m, h)] for s, m, h in zip(src, mhc, host)]
    if "is_engineered_mhc" not in df.columns:
        triples = {(s, m, h) for s, m, h in zip(src, mhc, host)}
        flag = {t: is_engineered_mhc(*t) for t in triples}
        df["is_engineered_mhc"] = [flag[(s, m, h)] for s, m, h in zip(src, mhc, host)]
    if "xenograft" not in df.columns:
        triples = {(s, h, m) for s, h, m in zip(src, host, mhc)}
        flag = {t: is_xenograft(*t) for t in triples}
        df["xenograft"] = [flag[(s, h, m)] for s, h, m in zip(src, host, mhc)]

    for col in ("is_chimeric", "is_engineered_mhc", "xenograft"):
        df[col] = df[col].astype(bool)
    return df


_ATTRIBUTION_REPAIR_COLUMNS = (
    "pmid",
    "attributed_sample_label",
    "mhc_allele_provenance",
    "mhc_restriction",
    "assay_iri",
    "peptide",
)


def _repair_scoped_peptide_attributions(df: pd.DataFrame) -> pd.Series | None:
    """Clear stale cross-cohort labels; return a keep mask for duplicate copies."""
    from .curation import load_pmid_overrides

    if df.empty or "pmid" not in df or "attributed_sample_label" not in df:
        return None
    invalid = pd.Series(False, index=df.index)
    pmids = pd.to_numeric(df["pmid"], errors="coerce")
    for pmid, entry in load_pmid_overrides().items():
        scope = entry.get("peptide_attribution_restrictions")
        if scope is None:
            continue
        selected = pmids == pmid
        labels = df.loc[selected, "attributed_sample_label"].astype("string").fillna("")
        selected.loc[selected] = labels.str.strip().ne("")
        if not selected.any():
            continue
        if any(column not in df for column in ("mhc_restriction", "mhc_allele_provenance")):
            raise ValueError(
                "Rebuild the peptide indexes to repair out-of-scope patient attributions: "
                "hitlist build observations --force (required source identity/provenance is missing)"
            )
        reported = df.loc[selected, "mhc_restriction"].astype("string").fillna("")
        allowed = reported.str.strip().str.casefold().isin({value.casefold() for value in scope})
        # Promotion replaces the original class label with a donor typing.
        # Its explicit provenance distinguishes these valid narrowed rows
        # from the independently reported exact restrictions copied in #534.
        promoted = (
            df.loc[selected, "mhc_allele_provenance"]
            .astype("string")
            .fillna("")
            .eq("peptide_attribution")
        )
        invalid.loc[selected] = ~(allowed | promoted)
    if not invalid.any():
        return None
    if any(column not in df for column in ("assay_iri", "peptide")):
        raise ValueError(
            "Rebuild the peptide indexes to repair out-of-scope patient attributions: "
            "hitlist build observations --force (required source assay identity is missing)"
        )
    identifiers = df.loc[invalid, "assay_iri"].astype("string").fillna("").str.strip()
    if identifiers.eq("").any():
        raise ValueError(
            "Rebuild the peptide indexes to repair out-of-scope patient attributions: "
            "hitlist build observations --force (affected rows have no source assay identity)"
        )
    labels = df["attributed_sample_label"]
    if isinstance(labels.dtype, pd.CategoricalDtype) and "" not in labels.cat.categories:
        df["attributed_sample_label"] = labels.cat.add_categories([""])
    df.loc[invalid, "attributed_sample_label"] = ""
    # Deduplicate only the invalid donor copies. Distinct source assays and
    # valid patient splits remain independent observations.
    duplicates = df.loc[invalid].duplicated(
        subset=["pmid", "assay_iri", "peptide", "mhc_restriction"], keep="first"
    )
    keep = pd.Series(True, index=df.index)
    keep.loc[duplicates.index] = ~duplicates
    return keep if not keep.all() else None


_ANTIGEN_CONTEXT = (
    "pmid",
    "cell_name",
    "source_tissue",
    "culture_condition",
    "disease",
    "process_type",
    "mhc_restriction",
    "assay_comments",
    "antigen_processing_comments",
)
_ANTIGEN_OUTPUTS = {
    "antigen_expression_mode",
    "cell_line_name",
    "src_cancer",
    "src_cell_line",
    "src_ex_vivo",
    "src_healthy_tissue",
    "src_healthy_reproductive",
    "src_healthy_reproductive_female",
    "src_healthy_reproductive_male",
    "src_healthy_thymus",
}


def _restore_antigen_context(frame):
    """Reapply reviewed arm rules to older immutable observation snapshots."""
    from .curation import classify_ms_row, load_pmid_overrides

    frame["antigen_expression_mode"] = "unknown"
    if "pmid" not in frame:
        return
    pmids = [
        p
        for p, entry in load_pmid_overrides().items()
        if any("antigen_expression_mode" in rule for rule in entry.get("rules", []))
        or any("antigen_expression_mode" in arm for arm in entry.get("ms_samples", []))
    ]
    selected = frame.loc[frame.pmid.isin(pmids) | frame.pmid.isin(list(map(str, pmids)))]
    if selected.empty:
        return
    fields = selected.reindex(columns=_ANTIGEN_CONTEXT).astype("string").fillna("")
    for values, indices in fields.groupby(list(_ANTIGEN_CONTEXT), sort=False).groups.items():
        result = classify_ms_row(**dict(zip(_ANTIGEN_CONTEXT, values)))
        if result["antigen_expression_mode"] == "unknown":
            continue
        for column in _ANTIGEN_OUTPUTS.intersection(frame.columns):
            if (
                isinstance(frame[column].dtype, pd.CategoricalDtype)
                and result[column] not in frame[column].cat.categories
            ):
                frame[column] = frame[column].cat.add_categories([result[column]])
            frame.loc[indices, column] = result[column]


#: Low-cardinality string columns read directly as PyArrow dictionary arrays
#: (→ ``pd.Categorical``) so 6M+ row loads avoid materializing gigabytes of
#: repeated strings such as ``reference_authors`` (1.6 GB) and ``reference_title``
#: (723 MB) (#63, #678).
_LOAD_DICTIONARY_STRING_COLUMNS: tuple[str, ...] = (
    "reference_authors",
    "reference_title",
    "antigen_processing_comments",
    "host_mhc_types",
    "mhc_allele_set",
    "assay_comments",
    "serotypes",
    "ms_outcome_status",
    "mhc_allele_provenance",
    "assay_location_in_reference",
    "ms_confidence_tier",
    "ms_id_evidence",
    "ms_confidence_source",
    "contaminant_basis",
    "ptm_category",
    "peptidoform_review_status",
    "peptidoform_evidence",
    "supplementary_file",
    "submission_id",
)


def _read_parquet_with_dictionaries(
    path: Path,
    *,
    columns: list[str] | None,
    filters: Any,
    parquet_schema: pa.Schema,
) -> pd.DataFrame:
    """Read parquet while dictionary-encoding high-repetition string columns in C++ (#63)."""
    if columns == []:
        # A derived-only projection (e.g. ligand_type on a legacy index)
        # still needs one row per filtered record. Some Arrow/pandas versions
        # lose the row count on conversion of a zero-column table.
        import pyarrow.dataset as ds

        n_rows = ds.dataset(path, format="parquet").count_rows(filter=filters)
        return pd.DataFrame(index=pd.RangeIndex(n_rows))
    target_cols = set(columns) if columns is not None else set(parquet_schema.names)
    read_dict = [
        c
        for c in _LOAD_DICTIONARY_STRING_COLUMNS
        if c in target_cols
        and c in parquet_schema.names
        and (
            pa.types.is_string(parquet_schema.field(c).type)
            or pa.types.is_large_string(parquet_schema.field(c).type)
        )
    ]
    if read_dict:
        table = pq.read_table(
            path,
            columns=columns,
            filters=filters,
            read_dictionary=read_dict,
        )
        return table.to_pandas()
    return pd.read_parquet(path, columns=columns, filters=filters)


def _load_peptide_index(
    path: Path,
    *,
    index_name: str,
    mhc_class: str | None = None,
    species: str | None = None,
    source_species: str | list[str] | None = None,
    host_species: str | list[str] | None = None,
    exclude_chimeric: bool = False,
    source: str | None = None,
    mhc_restriction: str | list[str] | None = None,
    mhc_allele_in_set: str | list[str] | None = None,
    mhc_allele_provenance: str | list[str] | None = None,
    restriction_evidence: str | list[str] | None = None,
    serotype_source: str | list[str] | None = None,
    gene_name: str | list[str] | None = None,
    gene_id: str | list[str] | None = None,
    peptide: str | list[str] | None = None,
    serotype: str | list[str] | None = None,
    length_min: int | None = None,
    length_max: int | None = None,
    exclude_class_label_suspect: bool = False,
    exclude_class_label_implausible: bool = False,
    exclude_non_peptide_ligand: bool = True,
    columns: list[str] | None = None,
    attach_genes: bool = False,
    ligand_type: str | list[str] | None = None,
) -> pd.DataFrame:
    """Shared loader for the observations and binding parquets.

    Both indexes share the same schema; this helper centralizes filter
    pushdown, gene resolution via the mappings sidecar, and the
    semicolon-joined ``serotypes`` post-filter.
    """
    if not path.exists():
        raise FileNotFoundError(f"{index_name} table not built. Run: hitlist build observations")

    from .curation import normalize_allele, normalize_species, resolve_allele_identity

    source_species = normalize_filter_values(source_species, "source_species")
    host_species = normalize_filter_values(host_species, "host_species")
    mhc_restriction = normalize_filter_values(mhc_restriction, "mhc_restriction")
    mhc_allele_in_set = normalize_filter_values(mhc_allele_in_set, "mhc_allele_in_set")
    mhc_allele_provenance = normalize_filter_values(mhc_allele_provenance, "mhc_allele_provenance")
    restriction_evidence = normalize_filter_values(restriction_evidence, "restriction_evidence")
    serotype_source = normalize_filter_values(serotype_source, "serotype_source")
    gene_name = normalize_filter_values(gene_name, "gene_name")
    gene_id = normalize_filter_values(gene_id, "gene_id")
    peptide = normalize_filter_values(peptide, "peptide")
    serotype = normalize_filter_values(serotype, "serotype")
    selected_types = normalize_filter_values(ligand_type, "ligand_type")
    if selected_types is not None and not set(selected_types).issubset(LIGAND_TYPES):
        raise ValueError(f"Expected ligand_type in {sorted(LIGAND_TYPES)}")

    # Validate allele selections before inspecting rows: even a zero-hit or
    # legacy-schema query must not silently disable an explicitly set filter.
    wanted_restrictions = None
    wanted_candidates = None
    for name, values in (
        ("mhc_restriction", mhc_restriction),
        ("mhc_allele_in_set", mhc_allele_in_set),
    ):
        if values is not None:
            wanted = {resolve_allele_identity(value) for value in values} - {""}
            if not wanted:
                raise ValueError(
                    f"{name} filter received no usable allele values "
                    "after normalization; pass at least one non-empty allele."
                )
            if name == "mhc_restriction":
                wanted_restrictions = wanted
            else:
                wanted_candidates = wanted

    # Determine which of the caller's requested columns actually live in
    # the parquet vs are derived (computed at load time, e.g. post-#238
    # gene_names / gene_ids / protein_ids / n_source_proteins, or the
    # mhc_class_label_* family).  Use this to filter the read-side columns
    # list — passing a derived column to ``pd.read_parquet(columns=...)``
    # raises ``ArrowInvalid: No match for FieldRef.Name(...)``.
    parquet_schema = pq.read_schema(path)
    parquet_columns = set(parquet_schema.names)
    if mhc_allele_in_set is not None and "mhc_allele_set" not in parquet_columns:
        raise ValueError(
            "mhc_allele_in_set requires mhc_allele_set in the index; "
            "rebuild with: hitlist build observations --force"
        )

    from .assays import assay_expression, can_filter_assay_iris
    from .bundle_tables import SAMPLE_KEY_COLUMNS
    from .ms_capture import CAPTURE_COLUMNS, CAPTURE_INPUTS, attach_ms_captures
    from .ms_experiments import EXPERIMENT_CONDITIONS
    from .ms_predictions import CONFIDENCE_COLUMNS, CONFIDENCE_INPUTS, attach_ms_confidence
    from .ms_targets import TARGET_INPUTS, apply_ms_targets, incoming_targets, target_index

    review_targets = index_name == "Observations" and can_filter_assay_iris(parquet_schema)
    identity_filters = []

    restore_confidence = (
        index_name == "Observations"
        and "ms_localization_probability" not in parquet_columns
        and (columns is None or bool(set(CONFIDENCE_COLUMNS).intersection(columns)))
    )
    restore_captures = (
        index_name == "Observations"
        and "capture_experiments" not in parquet_columns
        and (
            columns is None
            or bool({*CAPTURE_COLUMNS, *EXPERIMENT_CONDITIONS}.intersection(columns))
        )
    )
    restore_antigen = (
        index_name == "Observations"
        and "antigen_expression_mode" not in parquet_columns
        and (columns is None or bool(_ANTIGEN_OUTPUTS.intersection(columns)))
    )

    filters: list = []
    if mhc_class is not None:
        # The parquet stores IEDB's spelling ("non classical") while the
        # canonical token is hyphenated, so an exact predicate on either
        # spelling returned nothing.  Match every stored spelling that
        # normalizes to the requested class (#363 follow-up).
        from .curation import mhc_class_spellings

        identity_filters.append(("mhc_class", "in", mhc_class_spellings(mhc_class)))
    if species is not None:
        filters.append(("mhc_species", "==", normalize_species(species)))
    if source is not None:
        filters.append(("source", "==", source))
    if mhc_restriction is not None and wanted_restrictions is not None:
        # Set-membership match (#45): post-#45, ``mhc_restriction`` may
        # be a single 4-digit allele OR a semicolon-joined multi-allele
        # set (the donor's typed alleles when the per-peptide attribution
        # is multi-allelic).  A query for ``"HLA-A*02:01"`` should match
        # both.  We expand the wanted values to all stored restriction
        # strings whose ``;``-split tokens contain any wanted allele,
        # then push down the expanded list — keeps pyarrow's IN
        # predicate fast while honoring set-membership semantics.  The
        # unique-restriction set is cached per ``(path, mtime_ns, size)``
        # so we don't re-read the column on every call.
        all_restrictions = _unique_restrictions_for(path)
        matching = [
            r
            for r in all_restrictions
            if r
            and (
                resolve_allele_identity(r) in wanted_restrictions
                or wanted_restrictions.intersection(resolve_allele_identity(r).split(";"))
            )
        ]
        # A typed empty predicate still reaches the normal derivation and
        # projection path, preserving the public schema when nothing matches.
        if review_targets:
            for target in target_index().values():
                name = target["restriction"]
                if name not in matching and resolve_allele_identity(name) in wanted_restrictions:
                    matching.append(name)
        identity_filters.append(("mhc_restriction", "in", pa.array(matching, type=pa.string())))
    if peptide is not None:
        # An untyped empty list becomes Arrow null, which cannot bind to a
        # large_string peptide column. An empty query must match zero rows.
        filters.append(("peptide", "in", pa.array(peptide, type=pa.string())))
    if mhc_allele_provenance is not None:
        filters.append(
            ("mhc_allele_provenance", "in", pa.array(mhc_allele_provenance, type=pa.string()))
        )
    if restriction_evidence is not None:
        filters.append(
            ("restriction_evidence", "in", pa.array(restriction_evidence, type=pa.string()))
        )
    if gene_name is not None or gene_id is not None:
        # Gene filters resolve to a peptide list via peptide_mappings.parquet,
        # then push down on the obs frame.  Post-#238, the obs parquet itself
        # no longer carries gene_names / gene_ids — peptide_mappings is the
        # authoritative source for both filtering AND for the auto-attached
        # gene_names / gene_ids columns at the bottom of this function.
        from .mappings import is_mappings_built, load_peptide_mappings

        if not is_mappings_built():
            raise FileNotFoundError(
                "Gene filtering requires peptide_mappings.parquet, which has not been built.\n"
                "Run: hitlist build observations"
            )
        mapping_filters: dict = {}
        if gene_name is not None:
            mapping_filters["gene_name"] = gene_name
        if gene_id is not None:
            mapping_filters["gene_id"] = gene_id
        hits = load_peptide_mappings(columns=["peptide"], **mapping_filters)
        matching_peptides = hits["peptide"].unique().tolist()
        filters.append(("peptide", "in", pa.array(matching_peptides, type=pa.string())))

    # Serotype filter runs after load — `serotypes` is a semicolon-joined
    # string column (an allele may belong to a locus-specific serotype AND
    # a public epitope like Bw4), so parquet pushdown can't express it.
    post_serotypes: list[str] | None = None
    if serotype is not None:
        post_serotypes = [_normalize_serotype_query(s) for s in serotype]
        if columns is not None and "serotypes" not in columns:
            read_columns = [*columns, "serotypes"]
        else:
            read_columns = columns

        schema_names = set(pq.read_schema(path).names)
        if "serotypes" not in schema_names:
            raise ValueError(
                "Serotype filtering requires an index built with\n"
                "hitlist >= 1.7.0.  Run: hitlist build observations --force"
            )
    else:
        read_columns = columns

    # Derived columns (computed at load time, not stored in the parquet) need
    # special handling when the caller projects with ``columns=[...]``: they
    # must be stripped from the pushdown list (else pyarrow raises "No match
    # for FieldRef.Name(...)") and replaced with their underlying inputs so
    # the post-load step can compute them.  ``gene_names`` and friends are
    # in ``_DERIVED_COLUMN_DEPS`` post-#238 BUT pre-#238 parquets still
    # carry them on disk — read them directly when present, treat as
    # derived only when absent. Quality/non-peptide flags are always recomputed
    # so stored flags cannot hide later classification corrections (#230/#914).
    if read_columns is not None:
        kept: list[str] = []
        for c in read_columns:
            if c in _DERIVED_COLUMN_DEPS and (
                c not in parquet_columns
                or c
                in {
                    "is_non_peptide_ligand",
                    "is_non_peptide_restriction",
                    "ligand_type",
                    "is_binding_assay",
                    "ms_outcome_status",
                    "mhc_class_label_suspect",
                    "mhc_class_label_severity",
                }
            ):
                for dep in _DERIVED_COLUMN_DEPS[c]:
                    if dep not in kept:
                        kept.append(dep)
            elif c not in kept:
                kept.append(c)
        # The exclude_class_label_* filters need the same deps whether
        # or not the caller explicitly projected the derived flags.
        if exclude_class_label_suspect or exclude_class_label_implausible:
            for dep in _DERIVED_COLUMN_DEPS["mhc_class_label_suspect"]:
                if dep not in kept:
                    kept.append(dep)
        if selected_types is not None or length_min is not None or length_max is not None:
            for dep in _DERIVED_COLUMN_DEPS["ligand_type"]:
                if dep not in kept:
                    kept.append(dep)
        if exclude_non_peptide_ligand:
            for dep in _DERIVED_COLUMN_DEPS["is_non_peptide_ligand"]:
                if dep not in kept:
                    kept.append(dep)
        # A narrowed index may have retained only the normalized type or
        # exclusion flags. Prefer recomputation when the source is present.
        if "epitope_object_type_raw" in kept and "epitope_object_type_raw" not in parquet_columns:
            kept.append("ligand_type")
        if "mhc_restriction" in kept and "mhc_restriction" not in parquet_columns:
            kept.extend(["is_non_peptide_restriction", "is_non_peptide_ligand"])
        # Species-axis filters also need the raw species fallback (#426),
        # even when source_species itself isn't projected.
        if exclude_chimeric or source_species is not None or host_species is not None:
            for col in ("host", "source_organism", "species", "mhc_species"):
                if col not in kept:
                    kept.append(col)
        # The mhc_allele_in_set filter reads mhc_allele_set post-load; without
        # this the column may be unprojected and the filter SILENTLY skipped
        # (the guard below is `... in df.columns`), returning the full table.
        if (
            mhc_allele_in_set is not None or "allele_pairing_status" in kept
        ) and "mhc_allele_set" not in kept:
            kept.append("mhc_allele_set")
        if serotype_source is not None and "serotype_source" not in kept:
            kept.append("serotype_source")
        if attach_genes and "peptide" not in kept:
            kept.append("peptide")
        # Catalog changes affect derived serotypes and candidate counts even
        # when the caller does not request the original restriction.
        if (
            any(c in kept for c in ("serotype", "serotypes", "serotype_source"))
            and "mhc_restriction" not in kept
        ):
            kept.append("mhc_restriction")
        if "mhc_allele_set_size" in kept and "mhc_allele_set" not in kept:
            kept.append("mhc_allele_set")
        # A projection must not hide stale cross-cohort labels or their
        # duplicated donor records. Pull repair inputs, then trim normally.
        if "attributed_sample_label" in parquet_columns:
            for column in _ATTRIBUTION_REPAIR_COLUMNS:
                if column not in kept:
                    kept.append(column)
        if index_name == "Observations" and (
            mhc_restriction is not None or "mhc_restriction" in kept or "allele_resolution" in kept
        ):
            for dep in (
                "mhc_restriction",
                "reported_mhc_name_raw",
                "mhc_allele_provenance",
                "is_monoallelic",
                "restriction_evidence",
            ):
                if dep not in kept:
                    kept.append(dep)
        if index_name == "Observations" and "condition_id" in parquet_columns:
            for dep in ("pmid", "condition_id", "mhc_allele_set", "host_mhc_types"):
                if dep not in kept:
                    kept.append(dep)
        if review_targets and (
            identity_filters
            or set(kept).intersection(
                {
                    "mhc_class",
                    "mhc_class_source",
                    "mhc_class_corrected",
                    "mhc_restriction",
                    "reported_mhc_name_raw",
                    "sample_id",
                    *CAPTURE_COLUMNS,
                }
            )
        ):
            for dep in TARGET_INPUTS:
                if dep not in kept:
                    kept.append(dep)
            if "sample_id" in kept:
                kept.extend(c for c in SAMPLE_KEY_COLUMNS if c not in kept)
        if restore_confidence:
            kept.extend(c for c in CONFIDENCE_INPUTS if c not in kept)
        if restore_captures:
            kept.extend(c for c in ("pmid", *CAPTURE_INPUTS) if c not in kept)
        if restore_antigen:
            kept.extend(c for c in _ANTIGEN_CONTEXT if c not in kept)
        # Drop any requested column that isn't on this parquet (e.g.
        # ``cell_type`` / ``sample_match_type`` on a pre-v1.30.57 build).
        # Projecting a missing column into a *filtered* pyarrow scan raises
        # "No match for FieldRef.Name(...)"; absent columns simply won't
        # appear in the result, and callers that require one check
        # ``df.columns`` themselves (mirrors the no-filter path above).
        read_columns = [c for c in kept if c in parquet_columns]

    predicate = pq.filters_to_expression(filters) if filters else None
    if identity_filters:
        identity = pq.filters_to_expression(identity_filters)
        if review_targets:
            # Widen only the stored class/restriction check. Keep all other
            # predicates in force, including source, material and species.
            identity = identity | pq.filters_to_expression(
                [("assay_iri", "in", incoming_targets())]
            )
        predicate = identity if predicate is None else predicate & identity
    kind = {"Observations": "ms", "Binding": "binding"}.get(index_name)
    if kind:
        modality = assay_expression(parquet_columns, kind)
        predicate = modality if predicate is None else predicate & modality
    if kind == "ms" and "pmid" in parquet_columns:
        from .curation import ms_excluded_pmids

        excluded_pmids = ms_excluded_pmids()
        if excluded_pmids:
            import pyarrow.dataset as ds

            pmid_type = parquet_schema.field("pmid").type
            if pa.types.is_dictionary(pmid_type):
                pmid_type = pmid_type.value_type
            if pa.types.is_integer(pmid_type):
                excluded_vals = sorted(excluded_pmids)
            elif pa.types.is_floating(pmid_type):
                excluded_vals = [float(p) for p in sorted(excluded_pmids)]
            elif pa.types.is_string(pmid_type) or pa.types.is_large_string(pmid_type):
                excluded_vals = [str(p) for p in sorted(excluded_pmids)]
            else:
                excluded_vals = []
            if excluded_vals:
                pmid_field = ds.field("pmid")
                keep_ms_pmid = pmid_field.is_null() | ~pmid_field.isin(excluded_vals)
                predicate = keep_ms_pmid if predicate is None else predicate & keep_ms_pmid
    df = _read_parquet_with_dictionaries(
        path,
        columns=read_columns,
        filters=predicate,
        parquet_schema=parquet_schema,
    )
    if kind == "ms":
        from .curation import restore_ms_restrictions

        if review_targets:
            apply_ms_targets(df)
            if mhc_class is not None:
                df = df.loc[df["mhc_class"].isin(mhc_class_spellings(mhc_class))]
        if restore_confidence:
            attach_ms_confidence(df)
        restore_ms_restrictions(df)
        if restore_captures:
            attach_ms_captures(df, streaming=columns is not None)
        if wanted_restrictions is not None:
            # A legacy singleton may have matched the pushed-down predicate.
            df = df.loc[df["mhc_restriction"].isin(matching)]
    if restore_antigen:
        _restore_antigen_context(df)
    if "serotype" not in df and "serotypes" in df and (columns is None or "serotype" in columns):
        sero_col = df["serotypes"]
        if isinstance(sero_col.dtype, pd.CategoricalDtype):
            first_cats = (
                sero_col.cat.categories.astype("string")
                .str.extract(r"^([^;]*)", expand=False)
                .fillna("")
                .to_numpy(dtype=object)
            )
            u_codes, cats = pd.factorize(pd.Index(first_cats, dtype=object), sort=False)
            raw_codes = sero_col.cat.codes.to_numpy()
            out_codes = np.where(raw_codes >= 0, u_codes[np.maximum(raw_codes, 0)], -1)
            df["serotype"] = pd.Categorical.from_codes(out_codes, categories=cats)
        else:
            df["serotype"] = sero_col.astype("string").str.extract(r"^([^;]*)", expand=False)
    # Arrow has already established admission, including for projected legacy
    # reads. Recompute annotations only when they are requested or unstored.
    from .assays import ANNOTATION_COLUMNS, annotate_assays

    if columns is None or set(columns) & set(ANNOTATION_COLUMNS):
        if kind == "ms":
            df["assay_modality"] = pd.Categorical.from_codes(
                np.zeros(len(df), dtype=np.int8), categories=pd.Index(["ms"])
            )
            df["is_ms_observation"] = True
            df["is_binding_assay"] = False
            if "assay_modality_source" not in df:
                method = df.get("assay_method", pd.Series("", index=df.index))
                if isinstance(method.dtype, pd.CategoricalDtype):
                    m_blank_cat = np.asarray(
                        method.cat.categories.astype("string").fillna("").str.strip() == "",
                        dtype=bool,
                    )
                    m_raw = method.cat.codes.to_numpy()
                    m_blank = np.where(m_raw >= 0, m_blank_cat[np.maximum(m_raw, 0)], True)
                else:
                    m_blank = (
                        method.astype("string").fillna("").str.strip().eq("").to_numpy(dtype=bool)
                    )
                df["assay_modality_source"] = pd.Categorical.from_codes(
                    m_blank.astype(np.int8),
                    categories=pd.Index(["assay_method", "curated_ms_supplement"]),
                )
            if columns is None or "ms_outcome_status" in columns:
                outcome = df.get("qualitative_measurement", pd.Series("", index=df.index))
                if isinstance(outcome.dtype, pd.CategoricalDtype):
                    o_blank_cat = np.asarray(
                        outcome.cat.categories.astype("string").fillna("").str.strip() == "",
                        dtype=bool,
                    )
                    o_raw = outcome.cat.codes.to_numpy()
                    o_blank = np.where(o_raw >= 0, o_blank_cat[np.maximum(o_raw, 0)], True)
                else:
                    o_blank = (
                        outcome.astype("string").fillna("").str.strip().eq("").to_numpy(dtype=bool)
                    )
                ms_outcome_labels = np.array(
                    ["positive_result", "curated_ligand_table"], dtype=object
                )
                df["ms_outcome_status"] = pd.Series(
                    ms_outcome_labels[o_blank.astype(np.int8)],
                    index=df.index,
                    dtype="str",
                )
        elif not set(ANNOTATION_COLUMNS) <= set(df):
            annotate_assays(df)
            if kind == "binding":
                legacy = df.assay_modality.ne("binding")
                df["assay_modality_source"] = df.assay_modality_source.astype("string")
                df.loc[legacy, "assay_modality_source"] = "legacy_binding_flag"
                df["assay_modality"] = "binding"
                df["is_binding_assay"] = True
                df["is_ms_observation"] = False
    # Carry the duplicate decision through the row-wise post-load filters.
    # A private object key cannot collide with a parquet or requested column.
    # Combining it with the normalized non-peptide mask below makes the
    # default full-index load perform one whole-frame row selection (#603).
    repair_keep_column = "__hitlist_repair_keep__"
    while repair_keep_column in df.columns:
        repair_keep_column += "_"
    repair_keep = _repair_scoped_peptide_attributions(df)
    if repair_keep is not None:
        df[repair_keep_column] = repair_keep.to_numpy(dtype=bool)

    if kind == "ms" and "allele_pairing_status" in df:
        from .mhc_genotypes import refresh_allele_pairing_status

        refresh_allele_pairing_status(df)

    # Refresh only derived identities. Reported restrictions stay intact,
    # including on indexes built before the retirement rule (#456).
    if "mhc_allele_set" in df.columns:
        aset_s = df["mhc_allele_set"]
        if isinstance(aset_s.dtype, pd.CategoricalDtype):
            uniq_sets = [str(s) for s in aset_s.cat.categories]
        else:
            uniq_sets = [str(s) for s in aset_s.dropna().unique()]
        identity_map = {
            s: resolve_allele_identity(s) for s in uniq_sets if resolve_allele_identity(s) != s
        }
        if identity_map:
            candidate_sets = aset_s.astype("string").fillna("")
            changed = candidate_sets.isin(identity_map)
            df["mhc_allele_set"] = candidate_sets
            if changed.any():
                df.loc[changed, "mhc_allele_set"] = candidate_sets[changed].map(identity_map)
                if "mhc_allele_set_size" in df.columns:
                    sizes = {s: len(s.split(";")) if s else 0 for s in identity_map.values()}
                    df.loc[changed, "mhc_allele_set_size"] = df.loc[changed, "mhc_allele_set"].map(
                        sizes
                    )
    if "mhc_restriction" in df.columns and any(
        c in df.columns for c in ("serotype", "serotypes", "serotype_source")
    ):
        from .curation import resolve_mhc_annotation

        # Current alias/split tables cannot enumerate historical changes:
        # removed aliases and new IEF memberships also stale stored values
        # (#907). Resolve the distinct vocabulary, then replace only changes.
        rest_s = df["mhc_restriction"]
        if isinstance(rest_s.dtype, pd.CategoricalDtype):
            uniq_restrictions = [str(s) for s in rest_s.cat.categories if str(s).strip()]
        else:
            uniq_restrictions = [str(s) for s in rest_s.dropna().unique() if str(s).strip()]
        annotations = {s: resolve_mhc_annotation(s).as_record_fields() for s in uniq_restrictions}
        if annotations:
            if isinstance(rest_s.dtype, pd.CategoricalDtype):
                rest_cats = [str(c) for c in rest_s.cat.categories]
                rest_codes = rest_s.cat.codes.to_numpy()
                in_scope_cat = np.array([c in annotations for c in rest_cats], dtype=bool)
                in_scope_arr = np.where(
                    rest_codes >= 0, in_scope_cat[np.maximum(rest_codes, 0)], False
                )
                if in_scope_arr.any():
                    for column in ("serotype", "serotypes", "serotype_source"):
                        if column not in df.columns:
                            continue
                        exp_by_rest_cat = np.array(
                            [annotations[c][column] if c in annotations else "" for c in rest_cats],
                            dtype=object,
                        )
                        col_s = df[column]
                        if isinstance(col_s.dtype, pd.CategoricalDtype):
                            cur_cats = [str(c) for c in col_s.cat.categories]
                            cur_codes = col_s.cat.codes.to_numpy()
                            # Fast categorical check: only inspect rows whose
                            # (rest_code, cur_code) pair actually disagrees.
                            # Pack pair into int64 -> check unique pairs (~1k) in <5ms!
                            in_pos = np.flatnonzero(in_scope_arr)
                            rc_sub = rest_codes[in_pos].astype(np.int64)
                            cc_sub = cur_codes[in_pos].astype(np.int64)
                            pair_keys = (rc_sub << 32) | (cc_sub & 0xFFFFFFFF)
                            uniq_pairs, inv = np.unique(pair_keys, return_inverse=True)
                            pair_changed = np.zeros(len(uniq_pairs), dtype=bool)
                            for pi, pk in enumerate(uniq_pairs.tolist()):
                                r_i = pk >> 32
                                c_i = pk & 0xFFFFFFFF
                                if c_i >= 0x80000000:
                                    c_i -= 0x100000000
                                cur_val = cur_cats[c_i] if c_i >= 0 else ""
                                if cur_val != exp_by_rest_cat[r_i]:
                                    pair_changed[pi] = True
                            if not pair_changed.any():
                                continue
                            changed_pos = in_pos[pair_changed[inv]]
                            changed_exp = exp_by_rest_cat[rest_codes[changed_pos]]
                            needed = [
                                v for v in pd.unique(changed_exp) if v not in col_s.cat.categories
                            ]
                            if needed:
                                df[column] = col_s.cat.add_categories(needed)
                            df.loc[df.index[changed_pos], column] = changed_exp
                        else:
                            in_pos = np.flatnonzero(in_scope_arr)
                            expected_arr = exp_by_rest_cat[rest_codes[in_pos]]
                            current_arr = (
                                col_s.iloc[in_pos]
                                .astype("string")
                                .fillna("")
                                .to_numpy(dtype=object)
                            )
                            diff_mask = current_arr != expected_arr
                            if not diff_mask.any():
                                continue
                            df[column] = col_s.astype("string")
                            df.loc[df.index[in_pos[diff_mask]], column] = expected_arr[diff_mask]
            else:
                restrictions = rest_s.astype("string").fillna("")
                in_scope = restrictions.isin(annotations)
                if in_scope.any():
                    for column in ("serotype", "serotypes", "serotype_source"):
                        if column not in df.columns:
                            continue
                        values = {s: fields[column] for s, fields in annotations.items()}
                        expected = (
                            restrictions.loc[in_scope].map(values).astype("string").fillna("")
                        )
                        current = df.loc[in_scope, column].astype("string").fillna("")
                        changed_idx = expected.index[current.ne(expected)]
                        if len(changed_idx) == 0:
                            continue
                        if isinstance(df[column].dtype, pd.CategoricalDtype):
                            needed = [
                                v
                                for v in expected.loc[changed_idx].unique()
                                if v not in df[column].cat.categories
                            ]
                            if needed:
                                df[column] = df[column].cat.add_categories(needed)
                        else:
                            df[column] = df[column].astype("string")
                        df.loc[changed_idx, column] = expected.loc[changed_idx]

    # This provenance is refreshed with membership, so a parquet predicate
    # would discard rows using stale values before they could be repaired.
    if serotype_source is not None:
        df = df[df["serotype_source"].isin(serotype_source)]

    if post_serotypes is not None:
        wanted = set(post_serotypes)
        mask = df["serotypes"].map(
            lambda s: bool(wanted & set(s.split(";"))) if isinstance(s, str) and s else False
        )
        # Empty string/category maps retain their input dtype. Force a row
        # predicate so a zero-hit query cannot erase the schema (#911).
        df = df.loc[mask.astype("boolean").fillna(False)]
        if columns is not None and "serotypes" not in columns:
            df = df.drop(columns=["serotypes"])

    # Set-membership filter (#45 / #137).  ``mhc_allele_set`` is a
    # ``;``-joined string so parquet pushdown can't express the filter;
    # apply post-load.  Cheap on a filtered frame (the heavy filters
    # above already shrunk the row count).
    if wanted_candidates is not None:
        # Vectorized set-membership: pad each cell with leading/trailing
        # ``;`` and substring-match ``;<allele>;``.  Anchors prevent
        # ``HLA-A*02`` from matching ``HLA-A*02:01``.  ``str.contains`` runs
        # in C; one pass per wanted allele beats a per-row Python apply
        # for low-selectivity queries on millions of rows.
        padded = ";" + fillna_scalar_safe(df["mhc_allele_set"], "").astype(str) + ";"
        mask = pd.Series(False, index=df.index)
        for allele in wanted_candidates:
            mask |= padded.str.contains(f";{re.escape(allele)};", regex=True)
        df = df[mask]
        # Don't leak the helper column when the caller didn't project it
        # (mirrors the serotypes post-filter drop above).
        if columns is not None and "mhc_allele_set" not in columns:
            df = df.drop(columns=["mhc_allele_set"])

    # Length bounds (#118). observations.parquet / binding.parquet don't
    # carry an explicit length column — we compute it from the peptide
    # string on read. Post-load filter because parquet pushdown doesn't
    # apply to derived expressions; for the full 4.4M-row observations
    # parquet this costs ~100 ms of str.len on the final frame, which is
    # small relative to the read.
    if length_min is not None or length_max is not None:
        if "peptide" not in df.columns:
            raise ValueError(
                "length_min/length_max require the 'peptide' column; "
                "include it in columns= if projecting."
            )
        lo = length_min if length_min is not None else -1
        hi = length_max if length_max is not None else 10**9
        in_range = df["peptide"].str.len().between(lo, hi)
        df = df[in_range & ~ligand_types(df).isin(NONLINEAR_TYPES)]

    # ── Backstop: normalize ``mhc_restriction`` strings (#181) ────────────
    # Stale parquets built before the supplement-side ``normalize_allele``
    # call (supplement.py:118) carry unprefixed forms like ``A*02:01``
    # alongside canonical ``HLA-A*02:01`` for the same allele. Normalizing
    # at load time guarantees downstream groupbys / filters / sample-allele
    # joins see one canonical string per allele without forcing every
    # consumer to rebuild the parquet. Unique-map over ~hundreds of unique
    # values keeps the per-call cost sub-second on the full 4.4M-row index.
    if "mhc_restriction" in df.columns and len(df) > 0:
        rest_col = df["mhc_restriction"]
        if isinstance(rest_col.dtype, pd.CategoricalDtype):
            uniq = rest_col.cat.categories
            norm_map = {str(a): normalize_allele(a) for a in uniq}
            if any(k != v for k, v in norm_map.items()):
                mapped_cats = [norm_map[str(a)] for a in uniq]
                u_codes, new_cats = pd.factorize(pd.Index(mapped_cats, dtype=object), sort=False)
                raw_codes = rest_col.cat.codes.to_numpy()
                out_codes = np.where(raw_codes >= 0, u_codes[np.maximum(raw_codes, 0)], -1)
                df["mhc_restriction"] = pd.Categorical.from_codes(out_codes, categories=new_cats)
        else:
            uniq = rest_col.dropna().unique()
            if len(uniq) > 0:
                norm_map = {str(a): normalize_allele(a) for a in uniq}
                if any(k != v for k, v in norm_map.items()):
                    normalized = rest_col.astype("string")
                    df["mhc_restriction"] = normalized.map(norm_map).fillna(normalized)

    if "mhc_class" in df.columns and "peptide" in df.columns:
        pep_s = df["peptide"].astype("string")
        has_inline_ptm = pep_s.str.contains(" + ", regex=False, na=False)
        if has_inline_ptm.any():
            plen = pep_s.str.split(" + ", n=1, regex=False).str[0].str.len()
        else:
            plen = pep_s.str.len()
        plen_arr = plen.fillna(-1).to_numpy(dtype=np.int32)

        cls_s = df["mhc_class"]
        if isinstance(cls_s.dtype, pd.CategoricalDtype):
            cls_cats = [str(c) for c in cls_s.cat.categories]
            cls_codes = cls_s.cat.codes.to_numpy()
            i_cat = np.array([c == "I" for c in cls_cats], dtype=bool)
            ii_cat = np.array([c == "II" for c in cls_cats], dtype=bool)
            cls_i = np.where(cls_codes >= 0, i_cat[np.maximum(cls_codes, 0)], False)
            cls_ii = np.where(cls_codes >= 0, ii_cat[np.maximum(cls_codes, 0)], False)
        else:
            cls_str = cls_s.astype("string").fillna("")
            cls_i = cls_str.eq("I").to_numpy(dtype=bool)
            cls_ii = cls_str.eq("II").to_numpy(dtype=bool)

        # Compact int8 codes -> 6 MB Categorical instead of 327 MB object array (#63).
        # 0: ok, 1: borderline, 2: suspect, 3: implausible
        sev_codes = np.zeros(len(df), dtype=np.int8)
        sev_codes[cls_i & (plen_arr >= 13) & (plen_arr <= 14)] = 1
        sev_codes[cls_i & (plen_arr >= 15) & (plen_arr <= 17)] = 2
        sev_codes[cls_i & ((plen_arr >= 18) | ((plen_arr >= 0) & (plen_arr <= 7)))] = 3
        sev_codes[cls_ii & (plen_arr >= 8) & (plen_arr <= 10)] = 1
        sev_codes[cls_ii & (plen_arr >= 5) & (plen_arr <= 7)] = 2
        sev_codes[cls_ii & (((plen_arr >= 0) & (plen_arr <= 4)) | (plen_arr >= 45))] = 3

        sev_labels = np.array(["ok", "borderline", "suspect", "implausible"], dtype=object)
        df["mhc_class_label_severity"] = pd.Series(
            sev_labels[sev_codes], index=df.index, dtype="object"
        )
        df["mhc_class_label_suspect"] = sev_codes >= 2

    # Drop rows whose curated class disagrees with the bimodal length
    # distribution (#182). One-line opt-in for training pipelines that
    # want clean class-conditioned inputs without re-deriving the same
    # check.
    if exclude_class_label_suspect and "mhc_class_label_suspect" in df.columns:
        df = df[~df["mhc_class_label_suspect"]]
    if exclude_class_label_implausible and "mhc_class_label_severity" in df.columns:
        df = df[df["mhc_class_label_severity"] != "implausible"]

    if "is_short_class_ii_binding" not in df and (
        (columns is None and kind == "binding")
        or (columns is not None and "is_short_class_ii_binding" in columns)
    ):
        df["is_short_class_ii_binding"] = short_class_ii_mask(df) if kind == "binding" else False

    # Refresh the restriction mask after normalization, independently of the
    # tested material. Combine all row filters with attribution repair once.
    non_peptide_keep = None
    if (
        columns is None
        or exclude_non_peptide_ligand
        or selected_types is not None
        or set(columns) & {"ligand_type", "is_non_peptide_restriction", "is_non_peptide_ligand"}
    ):
        annotate_ligands(df)
        if exclude_non_peptide_ligand:
            non_peptide_keep = ~df["is_non_peptide_ligand"]
        if selected_types is not None:
            selected = df["ligand_type"].isin(selected_types)
            non_peptide_keep = selected if non_peptide_keep is None else selected & non_peptide_keep

    if repair_keep_column in df.columns:
        repair_keep = df.pop(repair_keep_column)
        non_peptide_keep = (
            repair_keep if non_peptide_keep is None else repair_keep & non_peptide_keep
        )
    if non_peptide_keep is not None:
        df = df.loc[non_peptide_keep]

    # ── Multi-axis species columns + filters (#46) ───────────────────────
    # Disambiguate the three species axes that the legacy single ``species``
    # (== mhc_species) filter conflated:
    #   species=        peptides on a given MHC species  (existing)
    #   source_species= peptides from a given proteome species
    #   host_species=   peptides observed in a given host species
    #   exclude_chimeric=True  drop engineered-MHC / xenograft rows
    # Materialize the derived axis columns when filtering OR when the caller
    # projected any of them; compute from host / source_organism / mhc_species
    # so the filters work on parquets built before this schema.
    want_axis_cols = columns is not None and any(c in columns for c in _SPECIES_AXIS_COLUMNS)
    if exclude_chimeric or source_species is not None or host_species is not None or want_axis_cols:
        _attach_species_axes(df)
        if source_species is not None:
            wanted = {normalize_species(s) for s in source_species} - {""}
            df = df[df["source_species"].isin(wanted)]
        if host_species is not None:
            wanted = {normalize_species(s) for s in host_species} - {""}
            df = df[df["host_organism"].isin(wanted)]
        if exclude_chimeric:
            df = df[~df["is_chimeric"]]
        # Drop axis columns the caller didn't explicitly request.
        if columns is not None:
            drop = [c for c in _SPECIES_AXIS_COLUMNS if c not in columns and c in df.columns]
            if drop:
                df = df.drop(columns=drop)

    # ── Auto-attach gene/protein columns from peptide_mappings (#238) ────
    # Post-v1.30.46 builds elide ``gene_names`` / ``gene_ids`` /
    # ``protein_ids`` / ``n_source_proteins`` from observations.parquet —
    # the same data lives in peptide_mappings.parquet (one row per
    # peptide x protein) and was previously denormalized at build time.
    # When a caller EXPLICITLY requests one of those four columns via
    # ``columns=[...]`` and the parquet doesn't carry it (post-v1.30.46),
    # join on demand against the matched-peptides slice of peptide_mappings.
    # Pre-v1.30.46 parquets that still carry the columns pass through
    # unchanged — no double-join.
    #
    # Auto-attach only fires when the caller named the column in
    # ``columns=[...]``.  No-projection loads (``columns=None``) get the
    # parquet columns as-is — avoids forcing a peptide_mappings dependency
    # on every full load (which would break test fixtures and any consumer
    # that doesn't actually need the gene columns).  Callers that DO need
    # the gene columns post-#238 must list them explicitly in ``columns=``.
    _GENE_DERIVED_ORDER = (
        "gene_names",
        "gene_ids",
        "protein_ids",
        "n_source_proteins",
        "n_source_genes",
    )
    _GENE_DERIVED = set(_GENE_DERIVED_ORDER)
    requested_gene_cols = (_GENE_DERIVED if attach_genes else set()) | (
        _GENE_DERIVED & set(columns) if columns is not None else set()
    )
    missing_gene_cols = requested_gene_cols - set(df.columns)
    if missing_gene_cols and "peptide" in df.columns:
        if len(df) > 0:
            from .mappings import (
                annotate_observations_with_genes,
                is_mappings_built,
                load_peptide_mappings,
            )

            if not is_mappings_built():
                raise FileNotFoundError(
                    f"Loading {sorted(missing_gene_cols)} requires peptide_mappings.parquet, "
                    "which has not been built.  Run: hitlist build observations"
                )
            unique_peptides = df["peptide"].dropna().unique().tolist()
            if unique_peptides:
                mappings = load_peptide_mappings(
                    peptide=unique_peptides,
                    columns=["peptide", "gene_name", "gene_id", "protein_id"],
                )
                df = annotate_observations_with_genes(df, mappings)
            else:
                for col in ("gene_names", "gene_ids", "protein_ids"):
                    df[col] = ""
                df["n_source_proteins"] = 0
                df["n_source_genes"] = 0
        elif attach_genes:
            for col in _GENE_DERIVED_ORDER:
                if col not in df.columns:
                    df[col] = pd.Series(index=df.index, dtype=_EMPTY_DERIVED_DTYPES[col])

    # If the caller explicitly projected, trim back to that exact list now
    # — derived columns pulled extra dependency columns into the read above
    # and the caller doesn't want those leaking into the result.
    if columns is not None:
        final_columns = list(columns)
        if attach_genes:
            for col in _GENE_DERIVED_ORDER:
                if col not in final_columns:
                    final_columns.append(col)
        if df.empty:
            for column in final_columns:
                if column not in df and column in _EMPTY_DERIVED_DTYPES:
                    df[column] = pd.Series(index=df.index, dtype=_EMPTY_DERIVED_DTYPES[column])
        df = df[[c for c in final_columns if c in df.columns]]

    return df
