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

"""hitlist: curated and harmonized MHC ligand mass spectrometry data for pMHC target selection and model training.

Import behavior
---------------
Hitlist requires pandas 3 or newer and uses its default string dtype, backed
by the required PyArrow dependency. Importing the package does not import pandas
or change its process-wide options. Public implementations are loaded lazily.

It never touches the filesystem: no data directory is created or cleaned.
Releases before the #579 fix ``rmtree``-d ``<data_dir>/index`` (a cache
retired in 1.30.41) on every import, following ``HITLIST_DATA_DIR``.
A leftover legacy ``index/`` directory is inert and safe to delete by hand.
"""

from ._legacy_api import _COMPAT_API, _DEPRECATED_API, _DEPRECATED_REPLACEMENTS
from .version import __version__

# ── Curated core public API (#986 Phase 2b, #1035) ──────────────────────────
#
# Resolved lazily (PEP 562) so ``import hitlist`` stays fast and free of import
# cycles — the heavy submodules (builder/export/proteome pull in pyensembl etc.)
# are only imported on first attribute access. Listed in ``__all__`` so the API
# is discoverable via ``dir(hitlist)`` / autocomplete and stable across refactors.
_PUBLIC_API: dict[str, str] = {
    # Cache & downloads
    "data_dir": ".downloads",
    "set_data_dir": ".downloads",
    "fetch": ".downloads",
    "get_path": ".downloads",
    "list_datasets": ".downloads",
    "list_proteomes": ".downloads",
    "dataset_snapshot": ".dataset",
    "latest_bundle": ".dataset",
    "bundle_path": ".dataset",
    "open_release": ".release",
    "build_release": ".release",
    "build_expression": ".builder",
    "verify_package": ".observations",
    "is_offline": ".downloads",
    "set_offline": ".downloads",
    # Core per-assay loaders & bundle helpers (#1035)
    "build_mhc_bundle": ".builder",
    "ensure_mhc_bundle_built": ".observations",
    "mhc_bundle_is_current": ".observations",
    "load_mhc_elution": ".observations",
    "load_mhc_binding": ".observations",
    "load_other_mhc_assays": ".observations",
    "load_bulk_proteomics": ".bulk_proteomics",
    "load_quantitative_ms": ".quantitative_ms",
    "load_processing_assays": ".processing_assays",
    "load_all_evidence": ".observations",
    "load_binding_dataset": ".ml_datasets",
    "load_ms_dataset": ".ml_datasets",
    # Core exports & proteome
    "generate_mhc_elution_table": ".export",
    "generate_ms_samples_table": ".export",
    "generate_training_table": ".export",
    "ProteomeIndex": ".proteome",
    "load_gene_set": ".genes",
    "list_gene_sets": ".genes",
    # Curation, typing & lineage
    "sample_alleles_for_pmid": ".curation",
    "classify_tissue": ".curation",
    "find_mutant_ligands": ".mutant_ligands",
    "load_peptide_mappings": ".mappings",
    "proteome_kmer_set": ".proteome",
    "attribute_peptides": ".aggregate",
    "load_lineage": ".lineage",
    "audit_splits": ".split_audit",
    # Public typed errors (#884, #886, #960)
    "DatasetError": ".errors",
    "InsufficientSpaceError": ".errors",
    "OfflineError": ".errors",
}

__all__ = ["__version__", *sorted(_PUBLIC_API)]


def __getattr__(name: str):
    import importlib

    module = _PUBLIC_API.get(name) or _COMPAT_API.get(name)
    if module is not None:
        return getattr(importlib.import_module(module, __name__), name)

    deprecated_module = _DEPRECATED_API.get(name)
    if deprecated_module is not None:
        import warnings

        replacement = _DEPRECATED_REPLACEMENTS.get(name)
        hint = (
            f"use 'hitlist.{replacement}' instead (#1035)"
            if replacement
            else f"import from 'hitlist{deprecated_module}' instead (#986)"
        )
        warnings.warn(
            f"Importing {name!r} from top-level 'hitlist' is deprecated and will be removed "
            f"in hitlist 3.0.0; {hint}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(deprecated_module, __name__), name)

    raise AttributeError(f"module 'hitlist' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
