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

"""Direct single-pass star-schema collator for Hitlist v2 releases (#1740).

Collates Hitlist's cached source tables (MHC evidence bundle, quantitative MS,
partial-pathway processing assays, T-cell immunogenicity, expression, and
content-deduplicated multi-release proteomes) directly into a single verified
``hitlist-release-v2`` directory (5 dimension tables + 6 physics-scoped fact
tables + ``manifest.json``) using pure PyArrow, NumPy, and ``ahocorasick-rs``.
"""

from __future__ import annotations

import bz2
import csv
import datetime
import gc
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from collections import Counter, defaultdict
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pa_compute
import pyarrow.parquet as pq

from .. import dataset as _dataset
from .. import downloads as _downloads
from ..binding_assay_context import (
    binding_protocol_registry_contract,
    review_binding_targets,
    review_binding_units,
    reviewed_binding_peptide,
)
from ..binding_sources import (
    NETMHCIIPAN43_BA_DATASET,
    netmhciipan43_ba_source_contract,
    scan_netmhciipan43_ba_archive_index,
)
from ..curation import (
    canonical_binomial_species,
    load_ms_acquisition,
    load_pmid_overrides,
    normalize_mhc_class_token,
)
from ..curation_yaml import load_curation_yaml
from ..line_expression import (
    _curated_engineering,
    load_expression_source_metadata,
    resolve_line_key,
    resolve_sample_expression_anchor,
    resolve_study_rnaseq_anchor,
)
from ..lineage import attach_lineage, load_lineage
from ..measurement_operators import resolve_release_binding_operators
from ..mhc_genotypes import lookup_cell_line_genotype
from ..peptide_modifications import normalize_peptide_ptms, parse_peptide_modifications
from ..proteome import DEFAULT_FLANK
from ..quantitative_ms import load_quantitative_ms_registry
from ..stability_context import (
    attach_physical_assay_covariates,
    extract_biophysical_covariates,
)
from ..tcell_immunogenicity import classify_antigen_origin
from ..training_export import (
    MhcCatalogBuilder,
    _classify_contrast_type,
    _compute_contrast_censoring,
    _extract_year_from_text,
    _is_contrast_unobserved,
    _log2_ratio,
    _parse_qual_binding_method,
    _pkg_version,
    installed_mhcseqs_catalog_metadata,
    parse_pmid,
)
from .ms_ontology import (
    MS_ALKYLATION_TIMING_VALUES,
    MS_REDUCTION_REAGENT_VALUES,
    MS_TEN_AXIS_COLUMNS,
    acquisition_scheme_to_paradigm,
    derive_ms_dia_window_tier,
    finalize_sample_ms_protocol,
    normalize_ms_acquisition_scheme,
    normalize_ms_alkylation_state,
    normalize_ms_analyzer_family,
    normalize_ms_binding_post_filter,
    normalize_ms_fdr_level,
    normalize_ms_fdr_tier,
    normalize_ms_fragmentation_mode,
    normalize_ms_id_evidence,
    normalize_ms_ion_mobility,
    normalize_ms_labeling_chemistry,
    normalize_ms_library_provenance,
    normalize_ms_prep_protocol,
    normalize_ms_protocol,
    normalize_ms_quant_ion_source,
    normalize_ms_rescoring_method,
    normalize_ms_search_mode,
    overlay_curated_ms_protocol,
)
from .proteome_mapper import (
    ProteinRecord,
    ProteomeSourceSpec,
    build_deduplicated_proteins,
    map_peptides_fast,
    rescue_unmapped_peptides_from_supplementary,
)
from .release import _validate_destination, write_release
from .schema import (
    ALLELE_SET_COMPLETENESS_VALUES,
    ANTIGEN_ORIGIN_VALUES,
    ASSAY_PREPARATION_VALUES,
    CORECEPTOR_VALUES,
    DELIVERY_MODE_VALUES,
    EXPRESSION_BACKEND_VALUES,
    EXPRESSION_SCHEMA,
    HUMAN_ONLY_EXPRESSION_BACKENDS,
    MS_PEPTIDES_SCHEMA,
    PAIRED_COMPARISONS_SCHEMA,
    PMHC_ASSAYS_SCHEMA,
    PROCESSING_ASSAYS_SCHEMA,
    PROCESSING_PATHWAY_VALUES,
    QUALIFIER_PROVENANCE_VALUES,
    RECEPTOR_ASSAYS_SCHEMA,
    SAMPLES_SCHEMA,
    STRUCTURAL_REGISTERS_SCHEMA,
    TABLE_SCHEMAS,
    TYPING_RESOLUTION_VALUES,
    align_table_to_schema,
    empty_table,
    file_sha256,
)
from .vocab import (
    classify_disease_category,
    normalize_assay_detector,
    normalize_assay_mechanism,
    normalize_capture_clone_and_locus,
    normalize_dataset_id,
    normalize_digestion_enzyme,
    normalize_mhc_class_v2,
    normalize_perturbation_mode,
    normalize_source_tissue_and_organ,
)

pc: Any = _pa_compute

_ROW_GROUP_SIZE: int = 250_000

_UNIDENTIFIED_ORGANISM_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "unidentified",
        "unknown",
        "synthetic",
        "synthetic construct",
        "unclassified",
        "artificial sequences",
        "none",
        "n/a",
    }
)

_BULK_OR_NON_MHC_POOLS: frozenset[str] = frozenset(
    {
        "matched_bulk_proteomics",
        "bulk_proteomics",
        "whole_cell_proteomics",
        "proteasome_associated_peptides",
        "mapp_capture_control",
        "native_extracellular_lymph_peptides",
        "surequant_internal_standard_transition",
        "synthetic_ms_library",
        "synthetic_peptide_standard",
    }
)

_SYNTHETIC_POOLS: frozenset[str] = frozenset(
    {
        "surequant_internal_standard_transition",
        "synthetic_ms_library",
        "synthetic_peptide_standard",
    }
)

_QUAL_POSITIVE: frozenset[str] = frozenset(
    {"Positive", "Positive-High", "Positive-Intermediate", "Positive-Low"}
)
_QUAL_VALID: frozenset[str] = _QUAL_POSITIVE | frozenset({"Negative"})

_PROCESSING_STAGE_BY_PATHWAY: dict[str, str] = {
    "cell_free_proteasome_digest": "proteasome",
    "cell_free_erap_digest": "erap",
    "cell_free_endolysosomal_proteolysis": "cathepsin",
    "purified_tap_transport": "tap",
    "tapbpr_bound_intermediate": "tapbpr",
    "allele_chaperone_dependence": "chaperone",
    "endogenous_whole_cell": "endogenous_mhc_presentation",
    "endogenous_mhc_presentation": "endogenous_mhc_presentation",
}


def _normalize_coreceptor(raw: str) -> str:
    up = raw.strip().upper()
    return up if up in CORECEPTOR_VALUES else ""


def _normalize_antigen_origin(raw: str) -> str:
    low = raw.strip().lower()
    if not low:
        return ""
    return low if low in ANTIGEN_ORIGIN_VALUES else "unknown"


# ── Small Scalar Helpers ──────────────────────────────────────────────────────


def _df_str_col(df: pd.DataFrame, col: str, default: str = "") -> list[str]:
    if col not in df.columns:
        return [default] * len(df)
    return df[col].astype("string").fillna(default).tolist()


def _clean_str(val: object) -> str:
    if val is None or val is pd.NA:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "<na>", "null"}:
        return ""
    return s


def _clean_enum_str(val: object) -> str:
    """Clean a categorical string while preserving explicit ``"none"`` enum values (#1851)."""
    if val is None or val is pd.NA:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "<na>", "null"}:
        return ""
    return s


def _opt_int(val: object) -> int | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f)
    s = _clean_str(val)
    if not s:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else round(f)
    except ValueError:
        return None


def _opt_float(val: object) -> float | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, bool):
        return float(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = _clean_str(val)
    if not s:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _parse_charge_int8(val: object) -> int | None:
    """Parse a single precursor charge state into int8 (1..10); multi-charge strings -> None (#1878)."""
    if val is None or val is pd.NA:
        return None
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        iv = int(val)
        return iv if 1 <= iv <= 10 else None
    s = _clean_str(val)
    if not s or "," in s or ";" in s or "/" in s:
        return None
    try:
        f = float(s)
        if math.isnan(f) or math.isinf(f):
            return None
        iv = round(f)
        return iv if 1 <= iv <= 10 else None
    except ValueError:
        return None


def _linearize_ms_quantity(
    val: float | None,
    *,
    quantity_scale: str,
    quantity_kind: str,
    measurement_unit: str,
    value_status: str = "observed",
) -> float | None:
    """Back-transform log2/log10 MS intensities onto a linear scale for linear units (#1877).

    Leaves explicit log2 fold-change / log-labeled units untouched and preserves MaxQuant
    ``zero_reported`` sentinel zeros (0.0) as linear 0.0 rather than 2**0 = 1.0.
    """
    if val is None or not math.isfinite(val):
        return None
    qk = quantity_kind.strip().lower()
    mu = measurement_unit.strip().lower()
    qs = quantity_scale.strip().lower()
    if qk == "log2_fold_change" or "log2" in mu or "log10" in mu or mu == "fold_change":
        return val
    if qs not in {"log2", "log10"}:
        return val
    if value_status.strip().lower() == "zero_reported" and val == 0.0:
        return 0.0
    if qs == "log2":
        return float(2.0**val) if val <= 500.0 else None
    return float(10.0**val) if val <= 150.0 else None


def _clamp_int16(val: int | None) -> int | None:
    if val is None:
        return None
    return val if -32768 <= val <= 32767 else None


_V2_SPECIES_CANONICAL: dict[str, str] = {
    "Canis lupus familiaris": "Canis lupus",
    "Mycobacterium tuberculosis H37Rv": "Mycobacterium tuberculosis",
}


@lru_cache(maxsize=8192)
def _normalize_species_str(s: str) -> str:
    if not s:
        return ""
    norm = canonical_binomial_species(s)
    out = norm if norm else s
    return _V2_SPECIES_CANONICAL.get(out, out)


def _normalize_species_token(raw: object) -> str:
    return _normalize_species_str(_clean_str(raw))


@lru_cache(maxsize=4096)
def _is_unidentified_organism(raw: str) -> bool:
    return raw.strip().casefold() in _UNIDENTIFIED_ORGANISM_TOKENS


@lru_cache(maxsize=4096)
def _is_bulk_or_non_mhc_pool(measured_pool: str) -> bool:
    low = measured_pool.strip().lower()
    if not low:
        return False
    if low in _BULK_OR_NON_MHC_POOLS:
        return True
    return any(
        tok in low
        for tok in (
            "bulk",
            "synthetic",
            "proteasome_associated",
            "mapp_capture",
            "extracellular_lymph",
        )
    )


@lru_cache(maxsize=1024)
def _normalize_mhc_class_str(s: str) -> str:
    tok = normalize_mhc_class_token(s)
    return normalize_mhc_class_v2(tok or s)


def _normalize_mhc_class(raw: object) -> str:
    return _normalize_mhc_class_str(_clean_str(raw))


class _QmsContrastRow(NamedTuple):
    dataset_id: str
    obs_id: int
    sample_id: int
    measured_pool: str
    acquisition_mode: str
    ms_acquisition_scheme: str
    sample_label: str
    biological_replicate: str
    condition_id: str
    control_condition_id: str
    contrast_group_id: str
    perturbation_target: str
    processing_pathway: str
    quantity_scale: str
    unit: str
    peptide: str
    peptide_proforma: str
    mhc_ids: list[int]
    value: float | None
    lod_value: float | None
    value_status: str
    log2_fc_vs_control: float | None
    q_value: float | None
    protein_group_id: str = ""
    quantity_kind: str = ""
    stable_key: str = ""
    perturbation_mode: str = ""
    ms_search_mode: str = ""
    search_engine: str = ""


class _PaContrastRow(NamedTuple):
    dataset_id: str
    obs_id: int
    sample_id: int
    contrast_group_id: str
    arm_id: str
    control_arm_id: str
    perturbation_target: str
    processing_pathway: str
    endpoint: str
    unit: str
    peptide: str
    peptide_proforma: str
    mhc_ids: list[int]
    value: float | None
    lod_value: float | None
    value_status: str
    log2_fc_vs_control: float | None
    q_value: float | None


class _PmhcContrastRow(NamedTuple):
    study_key: str
    obs_id: int
    sample_id: int
    mhc_ids: list[int]
    peptide: str
    peptide_proforma: str
    endpoint: str
    unit: str
    ph_round: float | None
    temp_round: float | None
    is_plus_dm: bool
    condition_label: str
    value: float
    qualifier: str
    source_record_id: str = ""


_N43_FOLD_RE = re.compile(r":c00(\d+)_ba:line:(\d+)$")


class _BindingSourceLinkObs(NamedTuple):
    obs_id: int
    sample_id: int
    is_direct: bool
    mhc_resolved: bool
    exclusion_reason: str
    fold: int | None
    pair_key: tuple[str, str]


class _BindingSourceDispositionTracker:
    """Aggregate public binding archive source-record disposition tracker (#1816).

    Tracks every ``netmhciipan43_ba`` public source ID (both direct retained rows
    and reverse-linked primary IEDB/CEDAR contributors via ``netmhciipan43_source_records``)
    across ``_stream_binding_to_pmhc`` and partitions all input records into mutually
    exclusive aggregate outcomes once sample splits are finalized, without ever
    emitting protected test IDs, sequences, alleles, or labels.
    """

    def __init__(self) -> None:
        self._links_by_rid: dict[str, list[_BindingSourceLinkObs]] = defaultdict(list)
        self._primary_obs_rids: dict[int, set[str]] = defaultdict(set)
        self._seen_sha256: set[str] = set()

    @staticmethod
    def _parse_fold(rid: str) -> int | None:
        m = _N43_FOLD_RE.search(rid)
        return int(m.group(1)) if m else None

    def record_direct(
        self,
        *,
        rid: str,
        obs_id: int,
        sample_id: int,
        mhc_resolved: bool,
        exclusion_reason: str,
        fold: int | None,
        pair_key: tuple[str, str],
        source_sha256: str = "",
    ) -> None:
        tok = rid.strip()
        if not tok:
            return
        if source_sha256:
            self._seen_sha256.add(source_sha256)
        self._links_by_rid[tok].append(
            _BindingSourceLinkObs(
                obs_id=obs_id,
                sample_id=sample_id,
                is_direct=True,
                mhc_resolved=mhc_resolved,
                exclusion_reason=exclusion_reason,
                fold=fold if fold is not None else self._parse_fold(tok),
                pair_key=pair_key,
            )
        )

    def record_redirected(
        self,
        *,
        raw_link_str: str,
        obs_id: int,
        sample_id: int,
        mhc_resolved: bool,
        exclusion_reason: str,
        pair_key: tuple[str, str],
    ) -> None:
        if not raw_link_str:
            return
        unique_rids = list(dict.fromkeys(r.strip() for r in raw_link_str.split(";") if r.strip()))
        for tok in unique_rids:
            self._primary_obs_rids[obs_id].add(tok)
            self._links_by_rid[tok].append(
                _BindingSourceLinkObs(
                    obs_id=obs_id,
                    sample_id=sample_id,
                    is_direct=False,
                    mhc_resolved=mhc_resolved,
                    exclusion_reason=exclusion_reason,
                    fold=self._parse_fold(tok),
                    pair_key=pair_key,
                )
            )

    def has_observations(self) -> bool:
        return bool(self._links_by_rid)

    def finalize(
        self,
        samples_table: pa.Table,
        *,
        netmhciipan43_tar_path: Path | None = None,
    ) -> dict[str, Any] | None:
        if not self._links_by_rid and netmhciipan43_tar_path is None:
            return None

        sid_to_split: dict[int, str] = {}
        if samples_table.num_rows > 0:
            for sid, sp in zip(
                samples_table.column("sample_id").to_pylist(),
                samples_table.column("split").to_pylist(),
                strict=True,
            ):
                sid_to_split[int(sid)] = str(sp or "")

        contract = netmhciipan43_ba_source_contract()
        archive_sha256 = sorted(self._seen_sha256)[0] if self._seen_sha256 else ""
        pinned_verified = archive_sha256 == str(contract["sha256"]) if archive_sha256 else False
        expected_records: dict[str, tuple[int | None, tuple[str, str]]] = {}

        if netmhciipan43_tar_path is not None and netmhciipan43_tar_path.is_file():
            idx = scan_netmhciipan43_ba_archive_index(
                netmhciipan43_tar_path, verify_pinned_digest=False
            )
            archive_sha256 = str(idx["archive_sha256"])
            pinned_verified = bool(idx["pinned_source_verified"])
            for rid, (fold, pair_key) in idx["source_records"].items():
                expected_records[rid] = (int(fold), pair_key)
        elif pinned_verified:
            for entry in contract["ba_members"]:
                fold = int(entry["fold"])
                base = Path(str(entry["member"])).name
                n_lines = int(entry["n_lines"])
                for ln in range(1, n_lines + 1):
                    rid = f"{NETMHCIIPAN43_BA_DATASET}:{base}:line:{ln}"
                    obs_list = self._links_by_rid.get(rid)
                    pk = obs_list[0].pair_key if obs_list else ("", rid)
                    expected_records[rid] = (fold, pk)

        # Ensure any observed source record ID outside the expected archive is still audited.
        for rid, obs_list in self._links_by_rid.items():
            if rid not in expected_records:
                expected_records[rid] = (obs_list[0].fold, obs_list[0].pair_key)

        outcomes: dict[str, int] = {
            "represented": 0,
            "withheld": 0,
            "excluded": 0,
            "unresolved": 0,
        }
        rep_direct = 0
        rep_redirected = 0
        split_train = 0
        split_val_only = 0
        excluded_by_reason: dict[str, int] = defaultdict(int)
        unresolved_by_reason: dict[str, int] = defaultdict(int)
        by_fold: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "n_input_source_records": 0,
                "represented": 0,
                "represented_direct": 0,
                "represented_redirected_primary": 0,
                "withheld": 0,
                "excluded": 0,
                "unresolved": 0,
            }
        )
        pair_outcomes: dict[tuple[str, str], str] = {}
        _rank = {"represented": 3, "withheld": 2, "excluded": 1, "unresolved": 0}
        n_one_to_many = 0

        for rid in sorted(expected_records):
            fold, pair_key = expected_records[rid]
            fkey = str(fold) if fold is not None else "unknown"
            by_fold[fkey]["n_input_source_records"] += 1

            obs_list = self._links_by_rid.get(rid)
            if not obs_list:
                outcome = "unresolved"
                outcomes["unresolved"] += 1
                unresolved_by_reason["missing_from_export"] += 1
                by_fold[fkey]["unresolved"] += 1
            else:
                if len({o.obs_id for o in obs_list}) > 1:
                    n_one_to_many += 1
                released_resolved = [
                    o
                    for o in obs_list
                    if sid_to_split.get(o.sample_id, "") in {"train", "validation"}
                    and o.mhc_resolved
                    and not o.exclusion_reason
                ]
                if released_resolved:
                    # Released representation always takes precedence without disclosing
                    # whether the same source record also links to a protected split (#1816).
                    outcome = "represented"
                    outcomes["represented"] += 1
                    by_fold[fkey]["represented"] += 1
                    if any(o.is_direct for o in released_resolved):
                        rep_direct += 1
                        by_fold[fkey]["represented_direct"] += 1
                    else:
                        rep_redirected += 1
                        by_fold[fkey]["represented_redirected_primary"] += 1
                    if any(sid_to_split.get(o.sample_id, "") == "train" for o in released_resolved):
                        split_train += 1
                    else:
                        split_val_only += 1
                else:
                    withheld_resolved = [
                        o
                        for o in obs_list
                        if sid_to_split.get(o.sample_id, "") == "test"
                        and o.mhc_resolved
                        and not o.exclusion_reason
                    ]
                    if withheld_resolved:
                        outcome = "withheld"
                        outcomes["withheld"] += 1
                        by_fold[fkey]["withheld"] += 1
                    else:
                        excl_reasons = sorted(
                            {o.exclusion_reason for o in obs_list if o.exclusion_reason}
                        )
                        if excl_reasons:
                            outcome = "excluded"
                            outcomes["excluded"] += 1
                            excluded_by_reason[excl_reasons[0]] += 1
                            by_fold[fkey]["excluded"] += 1
                        else:
                            outcome = "unresolved"
                            outcomes["unresolved"] += 1
                            unresolved_by_reason["failed_allele_resolution"] += 1
                            by_fold[fkey]["unresolved"] += 1

            prev_pair_out = pair_outcomes.get(pair_key)
            if prev_pair_out is None or _rank[outcome] > _rank[prev_pair_out]:
                pair_outcomes[pair_key] = outcome

        unique_pair_outcomes = {
            "represented": sum(1 for v in pair_outcomes.values() if v == "represented"),
            "withheld": sum(1 for v in pair_outcomes.values() if v == "withheld"),
            "excluded": sum(1 for v in pair_outcomes.values() if v == "excluded"),
            "unresolved": sum(1 for v in pair_outcomes.values() if v == "unresolved"),
        }
        n_many_to_one = sum(1 for rids in self._primary_obs_rids.values() if len(rids) > 1)

        return {
            "schema_version": 1,
            "counting_rules": {
                "unit": "public_source_record_id",
                "mutually_exclusive_precedence": [
                    "represented",
                    "withheld",
                    "excluded",
                    "unresolved",
                ],
                "released_splits": ["train", "validation"],
                "protected_splits": ["test"],
                "deduplicated_redirected_policy": (
                    "Public source records redirected to primary IEDB/CEDAR contributors "
                    "are counted once under outcomes.represented (representation_breakdown."
                    "redirected_primary) regardless of link multiplicity."
                ),
                "protected_privacy_policy": (
                    "When a source record links to both released and protected rows, only the "
                    "released representation is reported; no protected record IDs, sequences, "
                    "alleles, or labels are emitted."
                ),
            },
            "sources": {
                NETMHCIIPAN43_BA_DATASET: {
                    "input_sha256": archive_sha256,
                    "pinned_source_verified": pinned_verified,
                    "n_input_source_records": len(expected_records),
                    "n_unique_input_pairs": len(pair_outcomes),
                    "outcomes": outcomes,
                    "representation_breakdown": {
                        "direct": rep_direct,
                        "redirected_primary": rep_redirected,
                        "n_many_to_one_primary_rows": n_many_to_one,
                        "n_one_to_many_source_records": n_one_to_many,
                    },
                    "released_split_breakdown": {
                        "train": split_train,
                        "validation_only": split_val_only,
                    },
                    "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
                    "unresolved_by_reason": dict(sorted(unresolved_by_reason.items())),
                    "by_fold": {fk: dict(by_fold[fk]) for fk in sorted(by_fold)},
                    "unique_pair_outcomes": unique_pair_outcomes,
                    "reconciled": outcomes["unresolved"] == 0,
                }
            },
        }


_ContrastRecord = _QmsContrastRow | _PaContrastRow | _PmhcContrastRow


def _resolve_proforma_cached(
    peptide: str,
    raw_mod: str,
    cache: dict[tuple[str, str], str],
    *,
    existing_proforma: str = "",
) -> str:
    if existing_proforma:
        return existing_proforma
    if not peptide:
        return ""
    if not raw_mod:
        return peptide
    key = (peptide, raw_mod)
    cached = cache.get(key)
    if cached is not None:
        return cached
    _, pf, _ = normalize_peptide_ptms(peptide, raw_mod)
    out = pf or peptide
    cache[key] = out
    return out


_EXCLUDED_LIGAND_TYPES: frozenset[str] = frozenset({"non_peptidic", "discontinuous_peptide"})
_MALFORMED_PEPTIDE_RE = re.compile(r"[\s+:]")


def _is_excluded_ligand_type(
    ligand_type: str = "",
    object_type_raw: str = "",
    is_non_peptide: bool = False,
) -> bool:
    """Return True for non-peptidic small molecules/lipids and discontinuous multi-chain epitopes (#1883)."""
    if is_non_peptide:
        return True
    lt = ligand_type.strip().lower()
    if lt in _EXCLUDED_LIGAND_TYPES:
        return True
    ot = object_type_raw.strip().lower()
    return ot == "non-peptidic" or ot.startswith("discontinuous peptide")


def _strip_raw_iedb_peptide(raw_pep: str, raw_mod: str) -> tuple[str, str]:
    """Defensively split any unstripped IEDB ``PEPTIDE + MOD(POS)`` suffix into ``(bare, mod)`` (#1883)."""
    pep = raw_pep.strip().upper()
    mod = raw_mod.strip()
    if "+" in pep:
        bare, parsed_mod, has_ptm, _ = parse_peptide_modifications(pep)
        if has_ptm and bare:
            pep = bare
            if not mod and parsed_mod:
                mod = parsed_mod
    return pep, mod


def _vdjdb_specimen_context(tissue_val: str) -> list[str]:
    """Map VDJdb ``meta.tissue`` tokens onto canonical ``samples.specimen_context`` tags (#1883)."""
    low = tissue_val.strip().lower()
    if not low:
        return []
    tags: list[str] = []
    parts = [p.strip() for p in re.split(r"[,;/]+", low) if p.strip()]
    for part in parts:
        is_cultured = any(
            kw in part for kw in ("tcl", "ctl", "clone", "cultured", "cell line", "t-cell line")
        )
        is_cancer = any(kw in part for kw in ("til", "tumor", "tumour", "carcinoma", "cancer"))
        if is_cancer:
            if "ex_vivo" not in tags:
                tags.append("ex_vivo")
            if "cancer" not in tags:
                tags.append("cancer")
        elif is_cultured:
            if "cell_line" not in tags:
                tags.append("cell_line")
        else:
            if "ex_vivo" not in tags:
                tags.append("ex_vivo")
    return tags


_CLASS_II_ENGINEERED_HOST_LINES: frozenset[str] = frozenset(
    {"hek293", "hek293t", "293", "293t", "expi293f", "k562", "721.221"}
)
_GENERIC_MHC_TOKENS: frozenset[str] = frozenset(
    {"hla class i", "hla class ii", "mhc class i", "mhc class ii", "class i", "class ii"}
)
_TWO_DIGIT_ALLELE_RE = re.compile(
    r"^HLA-(?:A|B|C|DRB[1345]|DQA1|DQB1|DPA1|DPB1)\*\d{2,3}$", re.IGNORECASE
)
_BETA_ONLY_DQ_DP_RE = re.compile(r"^HLA-(?:DQB1|DPB1)\*\d{2,3}:\d{2,3}$", re.IGNORECASE)


def _fallback_cell_line_mhc_alleles(
    cell_line_name: str,
    mhc_class: str,
    raw_allele_set: str = "",
    *,
    is_monoallelic: bool = False,
    perturbation_target: str = "",
    perturbation_mode: str = "",
    sample_key: str = "",
) -> str:
    """Conservatively resolve untyped/2-digit/beta-only elution cell lines via ``reference_mhc_genotypes.yaml`` (#1883).

    Skips mono-allelic transfectants, ``B2M`` knockouts, blank-IP controls, and engineered
    Class-I/II transfectant hosts (``K562``, ``721.221``, ``C1R`` Class I, ``HEK293``/``Expi293F``
    Class II). When explicit 2-digit or beta-only DQ/DP alleles are reported, requires every
    reported token to match the curated reference genotype before upgrading.
    """
    if is_monoallelic or mhc_class not in {"I", "II"} or not cell_line_name.strip():
        return ""
    if "blank" in sample_key.lower():
        return ""
    if "b2m" in perturbation_target.lower() and perturbation_mode.lower() in {
        "knockout",
        "knockdown",
    }:
        return ""
    cl_norm = re.sub(r"[^a-z0-9.]+", "", cell_line_name.strip().lower())
    if mhc_class == "II" and cl_norm in _CLASS_II_ENGINEERED_HOST_LINES:
        return ""
    match = lookup_cell_line_genotype(
        cell_line_name,
        mhc_class=mhc_class,
        allow_low_endogenous=False,
        include_null_hosts=False,
        require_paired_class_ii=True,
    )
    if match is None or not match.alleles:
        return ""
    ref_alleles = match.reported_alleles
    raw_toks = [
        tok.strip()
        for tok in re.split(r"[;,|\n]+", raw_allele_set or "")
        if tok.strip() and tok.strip().lower() not in _GENERIC_MHC_TOKENS
    ]
    if not raw_toks:
        # A partial reference cannot establish the complete untyped sample genotype.
        return "" if match.unresolved_alleles else ";".join(ref_alleles)
    if all(_TWO_DIGIT_ALLELE_RE.match(t) for t in raw_toks):
        matched: list[str] = []
        for t in raw_toks:
            prefix = f"{t.upper()}:"
            hits = [a for a in ref_alleles if a.upper().startswith(prefix)]
            if not hits or set(match.unresolved_alleles).intersection(hits):
                return ""
            for h in hits:
                if h not in matched:
                    matched.append(h)
        return ";".join(matched)
    if mhc_class == "II" and all(_BETA_ONLY_DQ_DP_RE.match(t) for t in raw_toks):
        matched_pairs: list[str] = []
        for t in raw_toks:
            beta_short = t.upper().removeprefix("HLA-")
            hits = [
                a
                for a in ref_alleles
                if "/" in a and a.upper().split("/", 1)[1].removeprefix("HLA-") == beta_short
            ]
            if not hits or set(match.unresolved_alleles).intersection(hits):
                return ""
            for h in hits:
                if h not in matched_pairs:
                    matched_pairs.append(h)
        return ";".join(matched_pairs)
    return ""


def _registered_asset_path(key: str) -> Path | None:
    """Resolve a registered Hitlist asset from manifest.json, falling back to data_dir() (#1782)."""
    try:
        manifest = _downloads.load_manifest()
    except Exception:
        manifest = {}
    entry = (manifest.get("datasets") or {}).get(key)
    if isinstance(entry, dict) and entry.get("path"):
        cand = Path(str(entry["path"]))
        if cand.is_file():
            return cand
    spec = getattr(_downloads, "FETCHABLE_DATASETS", {}).get(key)
    if isinstance(spec, dict) and spec.get("filename"):
        try:
            fallback = _downloads.data_dir() / str(spec["filename"])
            if fallback.is_file():
                return fallback
        except Exception:
            return None
    return None


# ── Streaming Parquet Writer ──────────────────────────────────────────────────


class _FactParquetWriter:
    """Streaming schema-validated Parquet writer keeping peak RAM O(row_group_size)."""

    def __init__(self, path: Path, table_name: str) -> None:
        self.path = path
        self.table_name = table_name
        self.schema = TABLE_SCHEMAS[table_name]
        self._writer: pq.ParquetWriter | None = None
        self.n_rows: int = 0

    def write(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        aligned = align_table_to_schema(table, self.table_name)
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self.path,
                self.schema,
                compression="zstd",
                use_dictionary=True,
            )
        self._writer.write_table(aligned, row_group_size=_ROW_GROUP_SIZE)
        self.n_rows += aligned.num_rows

    def close(self) -> Path:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        else:
            pq.write_table(
                empty_table(self.table_name),
                self.path,
                compression="zstd",
                use_dictionary=True,
            )
        return self.path


# ── Reference Year & Benchmark Overlap Helpers ────────────────────────────────


def _load_pmid_years_cache(path: Path | None) -> dict[int, int]:
    """Load cached ``pmid -> publication_year`` mappings from a JSON cache file (#1780)."""
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    src = raw.get("years", raw) if isinstance(raw, dict) else {}
    if not isinstance(src, Mapping):
        return {}
    out: dict[int, int] = {}
    for key, val in src.items():
        pi = parse_pmid(key)
        yi = _opt_int(val)
        if pi is not None and yi is not None and 1950 <= yi <= 2030:
            out[pi] = yi
    return out


def fetch_pmid_years_ncbi(
    pmids: Iterable[int],
    *,
    cache_path: Path | str | None = None,
    batch_size: int = 200,
    request_delay_s: float = 0.35,
    timeout_s: float = 30.0,
    offline: bool | None = None,
    verbose: bool = True,
) -> dict[int, int]:
    """Backfill publication years for PMIDs via NCBI PubMed ``esummary.fcgi`` (#1780).

    Reads any existing ``cache_path`` (default ``data_dir() / 'pmid_years.json'``),
    fetches only missing PMIDs in polite batches (<=3 req/s), atomically updates
    the cache, and returns the merged ``pmid -> year`` mapping.
    """
    target = (
        Path(cache_path) if cache_path is not None else (_downloads.data_dir() / "pmid_years.json")
    )
    existing = _load_pmid_years_cache(target)
    want = sorted({int(p) for p in pmids if 1 <= int(p) <= 999_999_999} - set(existing))
    if not want:
        return existing

    _downloads._require_online(f"{len(want)} PubMed PMID years via NCBI esummary", offline=offline)
    step = max(1, int(batch_size))
    fetched = 0
    for idx in range(0, len(want), step):
        chunk = want[idx : idx + step]
        body = urllib.parse.urlencode(
            {"db": "pubmed", "retmode": "json", "id": ",".join(str(p) for p in chunk)}
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            data=body,
            headers={"User-Agent": "hitlist (https://github.com/pirl-unc/hitlist)"},
        )
        payload: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < 4:
                    time.sleep(1.0 * (2**attempt))
        if payload is None:
            raise RuntimeError(
                f"Failed to fetch PubMed esummary batch at offset {idx}: {last_exc}"
            ) from last_exc
        result = payload.get("result", {})
        if isinstance(result, Mapping):
            for pmid in chunk:
                item = result.get(str(pmid))
                if not isinstance(item, Mapping):
                    continue
                for field in ("pubdate", "sortpubdate", "epubdate"):
                    text = str(item.get(field) or "")
                    m = re.search(r"\b(19[5-9]\d|20[0-2]\d|2030)\b", text)
                    if m:
                        existing[pmid] = int(m.group(1))
                        fetched += 1
                        break
        if idx + step < len(want) and request_delay_s > 0:
            time.sleep(request_delay_s)

    target.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "format": "hitlist-pmid-years-v1",
        "source": "ncbi_pubmed_esummary",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_pmids": len(existing),
        "years": {str(k): existing[k] for k in sorted(existing)},
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    if verbose:
        print(
            f"[hitlist-v2] cached {len(existing):,} PMID years in {target} (+{fetched:,} fetched)",
            flush=True,
        )
    return existing


def _build_pmid_year_map(
    bundle_dir: Path | None,
    *,
    pmid_years_path: Path | None = None,
) -> dict[int, int]:
    pmid_to_year: dict[int, int] = {}

    def _scan_parquet(path: Path) -> None:
        if not path.is_file():
            return
        avail = set(pq.read_schema(path).names)
        if "pmid" not in avail or "reference_year" not in avail:
            return
        tbl = pq.read_table(path, columns=["pmid", "reference_year"])
        p_col = tbl.column("pmid").to_pylist()
        y_col = tbl.column("reference_year").to_pylist()
        for p, y in zip(p_col, y_col, strict=True):
            pi = parse_pmid(p)
            yi = _opt_int(y)
            if pi is not None and yi is not None and 1950 <= yi <= 2030 and pi not in pmid_to_year:
                pmid_to_year[pi] = yi

    if bundle_dir is not None:
        for fname in (
            "binding.parquet",
            "mhc_ligand_ms_observations.parquet",
            "other_assays.parquet",
        ):
            _scan_parquet(bundle_dir / fname)

    data_root = Path(__file__).resolve().parent.parent / "data"
    for yaml_name in (
        "binding_sources.yaml",
        "tcell_sources.yaml",
        "processing_assays.yaml",
        "quantitative_ms.yaml",
    ):
        yp = data_root / yaml_name
        if not yp.is_file():
            continue
        doc = load_curation_yaml(yp) or {}
        entries: list[dict[str, Any]] = []
        if isinstance(doc, dict):
            for key in ("studies", "sources", "datasets"):
                val = doc.get(key)
                if isinstance(val, list):
                    entries.extend(x for x in val if isinstance(x, dict))
                elif isinstance(val, dict):
                    entries.extend(x for x in val.values() if isinstance(x, dict))
        for item in entries:
            pmid = parse_pmid(item.get("pmid"))
            if pmid is None or pmid in pmid_to_year:
                continue
            yr = (
                _opt_int(item.get("reference_year"))
                or _extract_year_from_text(_clean_str(item.get("study_label")))
                or _extract_year_from_text(_clean_str(item.get("dataset_id")))
                or _extract_year_from_text(_clean_str(item.get("source_dataset_label")))
                or _extract_year_from_text(_clean_str(item.get("dataset")))
            )
            if yr is not None and 1950 <= yr <= 2030:
                pmid_to_year[pmid] = yr

    for pmid, yr in _load_pmid_years_cache(pmid_years_path).items():
        if pmid not in pmid_to_year:
            pmid_to_year[pmid] = yr
    return pmid_to_year


_TRAINING_SET_OVERLAPS_YAML_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "training_set_overlaps.yaml"
)
_PINNED_MS_PHYSICS_SPLITS_YAML_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "pinned_ms_physics_splits.yaml"
)


@lru_cache(maxsize=1)
def load_pinned_ms_physics_splits() -> tuple[str, dict[str, dict[str, str]]]:
    """Load frozen v20 MS-physics study split pins (``rt_im`` / ``rt_only``) (#1879)."""
    default_seed = "hitlist-v2-release"
    if not _PINNED_MS_PHYSICS_SPLITS_YAML_PATH.is_file():
        return default_seed, {"rt_im": {}, "rt_only": {}}
    doc = load_curation_yaml(_PINNED_MS_PHYSICS_SPLITS_YAML_PATH)
    if not isinstance(doc, Mapping):
        return default_seed, {"rt_im": {}, "rt_only": {}}
    anchor_seed = str(doc.get("seed") or default_seed).strip()
    out: dict[str, dict[str, str]] = {"rt_im": {}, "rt_only": {}}
    for stratum in ("rt_im", "rt_only"):
        raw = doc.get(stratum)
        if isinstance(raw, Mapping):
            for study_key, split_val in raw.items():
                sk = str(study_key).strip()
                sv = str(split_val).strip()
                if sk and sv in {"train", "validation", "test"}:
                    out[stratum][sk] = sv
    return anchor_seed, out


_EXTERNAL_BENCHMARK_PEP_COLS: frozenset[str] = frozenset(
    {"peptide", "peptides", "peptide_sequence", "sequence", "seq", "epitope", "ligand", "pep"}
)
_POSITIVE_LABEL_COLS: frozenset[str] = frozenset(
    {"label", "hit", "is_hit", "target", "tgt", "y", "bind", "positive"}
)
_PEP_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{5,50}$")
_CLASS2_ALLELE_RE = re.compile(
    r"(?:^|[-*/_])(?:DR[AB]\d*|DQ[AB]\d*|DP[AB]\d*|IA[AB]?|IE[AB]?|BLB\d*|BLA\d*)",
    re.IGNORECASE,
)
_DTU_BA_RE = re.compile(r"^[cf]\d+_ba(?:\.txt)?$", re.IGNORECASE)
_DTU_EL_RE = re.compile(r"^[cf]\d+_el(?:\.txt)?$", re.IGNORECASE)
_DTU_FINETUNE_RE = re.compile(r"^[cf]\d+_(?:iedb|cedar)(?:\.txt)?$", re.IGNORECASE)


@lru_cache(maxsize=1)
def load_training_set_overlap_registry() -> dict[str, dict[str, Any]]:
    """Load the YAML-declared external predictor training-set registry (#1716)."""
    doc = load_curation_yaml(_TRAINING_SET_OVERLAPS_YAML_PATH)
    if not isinstance(doc, Mapping):
        return {}
    raw_sources = doc.get("sources")
    if not isinstance(raw_sources, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for flag_name, spec in raw_sources.items():
        if isinstance(spec, Mapping):
            out[str(flag_name)] = dict(spec)
    return out


def _is_positive_label_token(raw: object) -> bool:
    s = str(raw if raw is not None else "").strip().lower()
    if not s or s in {"0", "0.0", "false", "no", "negative", "neg", "nan", "none", "null"}:
        return False
    if s in {"1", "1.0", "true", "yes", "positive", "pos"}:
        return True
    try:
        v = float(s)
        return math.isfinite(v) and v > 0.0
    except ValueError:
        return False


def _extract_peptides_from_csv_stream(
    text_stream: Iterable[str],
    *,
    delimiter: str = ",",
    positive_only_if_labeled: bool = False,
    required_mhc_class: str | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
    peptide_columns: Collection[str] | None = None,
) -> set[str]:
    """Stream unique canonical AA peptides from a CSV/TSV text iterator with bounded RAM."""
    out: set[str] = set()
    reader = csv.reader(text_stream, delimiter=delimiter)
    header = next(reader, None)
    if not header:
        return out
    low_cols = [c.lstrip("\ufeff").strip().lower() for c in header]
    allowed_pep_cols = (
        frozenset(str(c).strip().lower() for c in peptide_columns)
        if peptide_columns
        else _EXTERNAL_BENCHMARK_PEP_COLS
    )
    pep_idxs = [i for i, c in enumerate(low_cols) if c in allowed_pep_cols]
    label_idx: int | None = None
    if positive_only_if_labeled:
        for i, c in enumerate(low_cols):
            if c in _POSITIVE_LABEL_COLS:
                label_idx = i
                break
    cls_idx: int | None = None
    allele_idx: int | None = None
    req_cls = (required_mhc_class or "").strip().upper()
    if req_cls in {"I", "II"}:
        for i, c in enumerate(low_cols):
            if c == "mhc_class" and cls_idx is None:
                cls_idx = i
            elif c in {"allele", "mhc", "hla"} and allele_idx is None:
                allele_idx = i

    if not pep_idxs:
        # Single-column headerless peptide list fallback
        if len(header) == 1:
            p0 = header[0].lstrip("\ufeff").strip().upper()
            if (
                _PEP_AA_RE.match(p0)
                and (min_len is None or len(p0) >= min_len)
                and (max_len is None or len(p0) <= max_len)
            ):
                out.add(p0)
            for row in reader:
                if row:
                    p = row[0].strip().upper()
                    if (
                        _PEP_AA_RE.match(p)
                        and (min_len is None or len(p) >= min_len)
                        and (max_len is None or len(p) <= max_len)
                    ):
                        out.add(p)
        return out

    for row in reader:
        if label_idx is not None and (
            label_idx >= len(row) or not _is_positive_label_token(row[label_idx])
        ):
            continue
        if cls_idx is not None and cls_idx < len(row):
            row_cls = row[cls_idx].strip().upper()
            if row_cls and row_cls != req_cls:
                continue
        if req_cls == "I" and allele_idx is not None and allele_idx < len(row):
            al = row[allele_idx].strip()
            if al and _CLASS2_ALLELE_RE.search(al):
                continue
        for idx in pep_idxs:
            if idx < len(row):
                p = row[idx].strip().upper()
                if (
                    p
                    and _PEP_AA_RE.match(p)
                    and (min_len is None or len(p) >= min_len)
                    and (max_len is None or len(p) <= max_len)
                ):
                    out.add(p)
    return out


def _extract_peptides_from_dataframe(
    df: pd.DataFrame,
    *,
    positive_only_if_labeled: bool = False,
    peptide_columns: Collection[str] | None = None,
) -> set[str]:
    out: set[str] = set()
    allowed_pep_cols = (
        frozenset(str(c).strip().lower() for c in peptide_columns)
        if peptide_columns
        else _EXTERNAL_BENCHMARK_PEP_COLS
    )
    pep_cols = [c for c in df.columns if str(c).strip().lower() in allowed_pep_cols]
    if not pep_cols:
        return out
    sub = df
    if positive_only_if_labeled:
        label_cols = [c for c in df.columns if str(c).strip().lower() in _POSITIVE_LABEL_COLS]
        if label_cols:
            mask = df[label_cols[0]].map(_is_positive_label_token)
            sub = df.loc[mask]
    for col in pep_cols:
        for val in sub[col].dropna().astype(str).tolist():
            p = val.strip().upper()
            if _PEP_AA_RE.match(p):
                out.add(p)
    return out


def _extract_peptides_dtu_netmhc_tar(path: Path) -> set[str]:
    """Stream DTU NetMHCpan/NetMHCIIpan training tarballs (BA all rows; EL positive-only; IEDB/CEDAR all)."""
    out: set[str] = set()

    def _scan_lines(lines: Iterable[bytes], *, positive_only: bool) -> None:
        for raw in lines:
            parts = raw.decode("utf-8", errors="replace").split()
            if not parts:
                continue
            pep = parts[0].strip().upper()
            if not _PEP_AA_RE.match(pep):
                continue
            if positive_only and (len(parts) < 2 or not _is_positive_label_token(parts[1])):
                continue
            out.add(pep)

    suffixes = [s.lower() for s in path.suffixes]
    if ".tar" in suffixes or any(s in {".tgz", ".txz"} for s in suffixes):
        with tarfile.open(path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base.startswith("._"):
                    continue
                if _DTU_BA_RE.match(base) or _DTU_FINETUNE_RE.match(base):
                    fh = tf.extractfile(member)
                    if fh is not None:
                        with fh:
                            _scan_lines(fh, positive_only=False)
                elif _DTU_EL_RE.match(base):
                    fh = tf.extractfile(member)
                    if fh is not None:
                        with fh:
                            _scan_lines(fh, positive_only=True)
    else:
        # Plain text/gzipped partition fallback
        if suffixes and suffixes[-1] == ".gz":
            with gzip.open(path, "rb") as fh:
                _scan_lines(fh, positive_only=("_el" in path.name.lower()))
        else:
            with path.open("rb") as fh:
                _scan_lines(fh, positive_only=("_el" in path.name.lower()))
    return out


def _extract_peptides_mhcflurry_tar(
    path: Path,
    members: Sequence[str] | None = None,
    *,
    required_mhc_class: str | None = "I",
) -> set[str]:
    """Stream MHCflurry ``data_curated`` or ``models_class1_presentation`` tar.bz2 training sets."""
    out: set[str] = set()
    wanted = {Path(m).name.lower() for m in (members or ())}
    with tarfile.open(path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            base = Path(member.name).name.lower()
            if base.startswith("._"):
                continue
            pos_only = False
            if wanted:
                if base not in wanted:
                    continue
            else:
                # Support passing models_class1_presentation.*.tar.bz2 directly as well
                if base in {
                    "affinity_predictor_train_data.csv.bz2",
                    "curated_training_data.csv.bz2",
                    "curated_training_data.with_mass_spec.csv.bz2",
                    "ms.by_pmid.csv.bz2",
                }:
                    pos_only = False
                elif base.startswith("processing_predictor_") and base.endswith(
                    "_train_data.csv.bz2"
                ):
                    pos_only = True
                else:
                    continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            with fh:
                # MHCflurry 1.x/2.x architectures strictly train on 8-15mer Class I peptides.
                if base.endswith(".bz2"):
                    with bz2.open(fh, "rt", encoding="utf-8-sig", errors="replace") as txt:
                        out |= _extract_peptides_from_csv_stream(
                            txt,
                            delimiter=",",
                            positive_only_if_labeled=pos_only,
                            required_mhc_class=required_mhc_class,
                            min_len=8,
                            max_len=15,
                        )
                elif base.endswith(".gz"):
                    with gzip.open(fh, "rt", encoding="utf-8-sig", errors="replace") as txt:
                        out |= _extract_peptides_from_csv_stream(
                            txt,
                            delimiter=",",
                            positive_only_if_labeled=pos_only,
                            required_mhc_class=required_mhc_class,
                            min_len=8,
                            max_len=15,
                        )
                else:
                    txt = io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace")
                    out |= _extract_peptides_from_csv_stream(
                        txt,
                        delimiter=",",
                        positive_only_if_labeled=pos_only,
                        required_mhc_class=required_mhc_class,
                        min_len=8,
                        max_len=15,
                    )
    return out


def _extract_peptides_netmhcstabpan_txt(path: Path) -> set[str]:
    """Stream NetMHCstabpan-1.0 ``Stability.txt`` (``HLA Pep Thalf`` whitespace rows)."""
    out: set[str] = set()
    with path.open("rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            pep = parts[1].strip().upper()
            if _PEP_AA_RE.match(pep):
                out.add(pep)
    return out


def _extract_peptides_from_excel(
    source: Path | io.BytesIO | Any,
    *,
    positive_only_if_labeled: bool = False,
    peptide_columns: Collection[str] | None = None,
) -> set[str]:
    """Extract canonical peptides across sheets of an Excel workbook (#1831)."""
    out: set[str] = set()
    sheets = pd.read_excel(source, sheet_name=None, dtype=str)
    for sheet_df in sheets.values():
        if isinstance(sheet_df, pd.DataFrame) and not sheet_df.empty:
            # Some supplementary workbooks put a title above the header. Only
            # promote that row when it contains a declared peptide column.
            if peptide_columns:
                allowed = {name.lower() for name in peptide_columns}
                header = {str(c).strip().lower() for c in sheet_df.columns}
                if not header.intersection(allowed):
                    first = [str(c).strip() for c in sheet_df.iloc[0]]
                    if any(c.lower() in allowed for c in first):
                        sheet_df = sheet_df.iloc[1:].set_axis(first, axis="columns")
            out |= _extract_peptides_from_dataframe(
                sheet_df,
                positive_only_if_labeled=positive_only_if_labeled,
                peptide_columns=peptide_columns,
            )
    return out


def _member_matches(member_name: str, wanted: Collection[str] | None) -> bool:
    if not wanted:
        return True
    norm = member_name.strip().lstrip("./").lower()
    base = Path(norm).name
    return any(w in (norm, base) for w in wanted)


def _load_training_set_peptides(
    path: Path | None,
    *,
    parser: str = "tabular_positive_if_labeled",
    members: Sequence[str] | None = None,
    required_mhc_class: str | None = None,
    peptide_columns: Collection[str] | None = None,
) -> set[str]:
    """Load unique experimental training peptides from a predictor archive/table (#1716, #1831)."""
    if path is None or not path.is_file():
        return set()
    try:
        if parser == "dtu_netmhc_train_tar":
            return _extract_peptides_dtu_netmhc_tar(path)
        if parser == "mhcflurry_curated_tar":
            return _extract_peptides_mhcflurry_tar(
                path, members=members, required_mhc_class=required_mhc_class or "I"
            )
        if parser == "netmhcstabpan_txt":
            return _extract_peptides_netmhcstabpan_txt(path)
        pos_only = parser == "tabular_positive_if_labeled"
        wanted_members = (
            frozenset(str(m).strip().lstrip("./").lower() for m in members) if members else None
        )
        allowed_pep_cols = (
            frozenset(str(c).strip().lower() for c in peptide_columns)
            if peptide_columns
            else _EXTERNAL_BENCHMARK_PEP_COLS
        )
        suffixes = [s.lower() for s in path.suffixes]
        out: set[str] = set()
        if ".parquet" in suffixes:
            avail = pq.read_schema(path).names
            want = [
                c
                for c in avail
                if c.strip().lower() in allowed_pep_cols
                or (pos_only and c.strip().lower() in _POSITIVE_LABEL_COLS)
            ]
            if want:
                out |= _extract_peptides_from_dataframe(
                    pq.read_table(path, columns=want).to_pandas(),
                    positive_only_if_labeled=pos_only,
                    peptide_columns=peptide_columns,
                )
        elif ".xlsx" in suffixes or ".xls" in suffixes:
            out |= _extract_peptides_from_excel(
                path,
                positive_only_if_labeled=pos_only,
                peptide_columns=peptide_columns,
            )
        elif ".tar" in suffixes or any(s in {".tgz", ".txz"} for s in suffixes):
            with tarfile.open(path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    low = member.name.lower()
                    if "__macosx" in low or Path(low).name.startswith("._"):
                        continue
                    if not _member_matches(member.name, wanted_members):
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    with fh:
                        if low.endswith(".parquet"):
                            out |= _extract_peptides_from_dataframe(
                                pd.read_parquet(fh),
                                positive_only_if_labeled=pos_only,
                                peptide_columns=peptide_columns,
                            )
                        elif low.endswith((".xlsx", ".xls")):
                            out |= _extract_peptides_from_excel(
                                io.BytesIO(fh.read()),
                                positive_only_if_labeled=pos_only,
                                peptide_columns=peptide_columns,
                            )
                        elif low.endswith(
                            (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".csv.bz2", ".tsv.bz2")
                        ):
                            sep = "\t" if (".tsv" in low or low.endswith(".txt")) else ","
                            if low.endswith(".gz"):
                                with gzip.open(
                                    fh, "rt", encoding="utf-8-sig", errors="replace"
                                ) as txt:
                                    out |= _extract_peptides_from_csv_stream(
                                        txt,
                                        delimiter=sep,
                                        positive_only_if_labeled=pos_only,
                                        required_mhc_class=required_mhc_class,
                                        peptide_columns=peptide_columns,
                                    )
                            elif low.endswith(".bz2"):
                                with bz2.open(
                                    fh, "rt", encoding="utf-8-sig", errors="replace"
                                ) as txt:
                                    out |= _extract_peptides_from_csv_stream(
                                        txt,
                                        delimiter=sep,
                                        positive_only_if_labeled=pos_only,
                                        required_mhc_class=required_mhc_class,
                                        peptide_columns=peptide_columns,
                                    )
                            else:
                                txt = io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace")
                                out |= _extract_peptides_from_csv_stream(
                                    txt,
                                    delimiter=sep,
                                    positive_only_if_labeled=pos_only,
                                    required_mhc_class=required_mhc_class,
                                    peptide_columns=peptide_columns,
                                )
        elif ".zip" in suffixes:
            with zipfile.ZipFile(path) as zf:
                for name in zf.namelist():
                    low = name.lower()
                    if low.endswith("/") or "__macosx" in low or Path(low).name.startswith("._"):
                        continue
                    if not _member_matches(name, wanted_members):
                        continue
                    if low.endswith(".parquet"):
                        with zf.open(name) as fh:
                            out |= _extract_peptides_from_dataframe(
                                pd.read_parquet(fh),
                                positive_only_if_labeled=pos_only,
                                peptide_columns=peptide_columns,
                            )
                    elif low.endswith((".xlsx", ".xls")):
                        with zf.open(name) as fh:
                            out |= _extract_peptides_from_excel(
                                io.BytesIO(fh.read()),
                                positive_only_if_labeled=pos_only,
                                peptide_columns=peptide_columns,
                            )
                    elif low.endswith((".csv", ".tsv", ".txt")):
                        sep = "\t" if (".tsv" in low or low.endswith(".txt")) else ","
                        with zf.open(name) as fh:
                            txt = io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace")
                            out |= _extract_peptides_from_csv_stream(
                                txt,
                                delimiter=sep,
                                positive_only_if_labeled=pos_only,
                                required_mhc_class=required_mhc_class,
                                peptide_columns=peptide_columns,
                            )
        elif any(s in suffixes for s in (".csv", ".tsv", ".txt")):
            sep = "\t" if any(s in suffixes for s in (".tsv", ".txt")) else ","
            if suffixes[-1] == ".gz":
                with gzip.open(path, "rt", encoding="utf-8-sig", errors="replace") as txt:
                    out |= _extract_peptides_from_csv_stream(
                        txt,
                        delimiter=sep,
                        positive_only_if_labeled=pos_only,
                        required_mhc_class=required_mhc_class,
                        peptide_columns=peptide_columns,
                    )
            elif suffixes[-1] == ".bz2":
                with bz2.open(path, "rt", encoding="utf-8-sig", errors="replace") as txt:
                    out |= _extract_peptides_from_csv_stream(
                        txt,
                        delimiter=sep,
                        positive_only_if_labeled=pos_only,
                        required_mhc_class=required_mhc_class,
                        peptide_columns=peptide_columns,
                    )
            else:
                with path.open("rt", encoding="utf-8-sig", errors="replace") as txt:
                    out |= _extract_peptides_from_csv_stream(
                        txt,
                        delimiter=sep,
                        positive_only_if_labeled=pos_only,
                        required_mhc_class=required_mhc_class,
                        peptide_columns=peptide_columns,
                    )
        return out
    except Exception:
        return set()


class _TrainingSetOverlapIndex:
    """Fast peptide overlap index against versioned external predictor training sets (#1716, #1740)."""

    def __init__(
        self,
        binding_path: Path | None,
        *,
        source_paths: Mapping[str, Path | Sequence[Path] | None] | None = None,
        registry: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        reg = dict(registry) if registry is not None else load_training_set_overlap_registry()
        resolved_paths = dict(source_paths or {})
        sets: dict[str, set[str]] = defaultdict(set)
        source_manifest: dict[str, dict[str, Any]] = {}

        # 1. Load every explicitly resolved / cached predictor training archive directly
        #    (captures 100% of peptides, including rows deduplicated against IEDB in binding.parquet).
        all_names = sorted(set(reg) | set(resolved_paths))
        for flag_name in all_names:
            spec = reg.get(flag_name, {})
            raw_path_spec = resolved_paths.get(flag_name)
            path_list: list[Path] = []
            if isinstance(raw_path_spec, Path):
                if raw_path_spec.is_file():
                    path_list.append(raw_path_spec)
            elif isinstance(raw_path_spec, Sequence) and not isinstance(
                raw_path_spec, (str, bytes)
            ):
                for item in raw_path_spec:
                    p = Path(item)
                    if p.is_file():
                        path_list.append(p)
            parser = str(spec.get("parser") or "tabular_positive_if_labeled")
            members = spec.get("members")
            member_seq = (
                tuple(str(m) for m in members) if isinstance(members, (list, tuple)) else None
            )
            raw_pep_cols = spec.get("peptide_columns")
            pep_col_seq = (
                tuple(str(c) for c in raw_pep_cols)
                if isinstance(raw_pep_cols, (list, tuple))
                else None
            )
            entry: dict[str, Any] = {
                "predictor": str(spec.get("predictor") or flag_name),
                "version": str(spec.get("version") or ""),
                "mhc_class": str(spec.get("mhc_class") or ""),
                "status": "not_fetched",
                "n_unique_peptides": 0,
                "path": None,
            }
            loaded_paths: list[str] = []
            union_peps: set[str] = set()
            for p in path_list:
                peps = _load_training_set_peptides(
                    p,
                    parser=parser,
                    members=member_seq,
                    required_mhc_class=str(spec.get("mhc_class") or "") or None,
                    peptide_columns=pep_col_seq,
                )
                if peps:
                    union_peps.update(peps)
                    loaded_paths.append(str(p))
            if union_peps:
                sets[flag_name].update(union_peps)
                entry["status"] = "loaded"
                entry["n_unique_peptides"] = len(union_peps)
                entry["path"] = (
                    loaded_paths[0] if len(loaded_paths) == 1 else ";".join(loaded_paths)
                )
            source_manifest[flag_name] = entry

        # 2. Bundle fallback for kim2014 / netmhcstabpan_1_0 / netmhciipan_4_3 (and any custom
        #    benchmark_partition) when the raw archive was not supplied on disk (e.g. hermetic tests).
        if binding_path is not None and binding_path.is_file():
            avail = set(pq.read_schema(binding_path).names)
            cols = [c for c in ("peptide", "source", "benchmark_partition") if c in avail]
            if "peptide" in cols:
                tbl = pq.read_table(binding_path, columns=cols)
                peps = tbl.column("peptide").to_pylist()
                srcs = tbl.column("source").to_pylist() if "source" in cols else [""] * tbl.num_rows
                bparts = (
                    tbl.column("benchmark_partition").to_pylist()
                    if "benchmark_partition" in cols
                    else [""] * tbl.num_rows
                )
                fallback_sets: dict[str, set[str]] = defaultdict(set)
                for pep_raw, src_raw, bp_raw in zip(peps, srcs, bparts, strict=True):
                    pep = _clean_str(pep_raw).upper()
                    if not pep:
                        continue
                    src = _clean_str(src_raw).lower()
                    bp = _clean_str(bp_raw)
                    if src == "kim2014" or bp == "kim2014_public_training":
                        fallback_sets["kim2014"].add(pep)
                    elif src == "netmhcstabpan":
                        fallback_sets["netmhcstabpan_1_0"].add(pep)
                    elif src == "netmhciipan43_ba" or bp == "netmhciipan43_public_ba_training":
                        fallback_sets["netmhciipan_4_3"].add(pep)
                    elif bp:
                        fallback_sets[bp].add(pep)
                for flag_name, fpeps in fallback_sets.items():
                    if not fpeps:
                        continue
                    if not sets.get(flag_name):
                        sets[flag_name].update(fpeps)
                        if flag_name in source_manifest:
                            source_manifest[flag_name]["status"] = "bundle_fallback"
                            source_manifest[flag_name]["n_unique_peptides"] = len(fpeps)
                            source_manifest[flag_name]["path"] = str(binding_path)
                        else:
                            source_manifest[flag_name] = {
                                "predictor": flag_name,
                                "version": "",
                                "mhc_class": "",
                                "status": "bundle_fallback",
                                "n_unique_peptides": len(fpeps),
                                "path": str(binding_path),
                            }

        self.source_manifest: dict[str, dict[str, Any]] = source_manifest
        self._ordered: list[tuple[str, frozenset[str]]] = [
            (name, frozenset(p_set)) for name, p_set in sorted(sets.items()) if p_set
        ]
        self._cache: dict[str, list[str]] = {}

    def flags_for_list(self, peptides: Sequence[str]) -> list[list[str]]:
        if not self._ordered:
            return [[] for _ in peptides]
        cache = self._cache
        ordered = self._ordered
        out: list[list[str]] = []
        for pep in peptides:
            hit = cache.get(pep)
            if hit is None:
                hit = [name for name, pset in ordered if pep in pset]
                cache[pep] = hit
            out.append(hit)
        return out


# ── Sample Registry (Unified ``samples.parquet`` Hub) ─────────────────────────


_SPECIMEN_FLAG_MAP: tuple[tuple[str, str], ...] = (
    ("src_cancer", "cancer"),
    ("src_adjacent_to_tumor", "adjacent_to_tumor"),
    ("src_healthy_tissue", "healthy_tissue"),
    ("src_healthy_thymus", "healthy_thymus"),
    ("src_healthy_reproductive", "healthy_reproductive"),
    ("src_cell_line", "cell_line"),
    ("src_ebv_lcl", "ebv_lcl"),
    ("src_ex_vivo", "ex_vivo"),
    ("src_activated_apc", "activated_apc"),
)


def _extract_specimen_context(rec: Mapping[Any, Any]) -> list[str]:
    tags: list[str] = []
    for col, tag in _SPECIMEN_FLAG_MAP:
        val = rec.get(col)
        if val is True or (isinstance(val, (bool, np.bool_)) and bool(val)):
            tags.append(tag)
    return tags


def _clean_completeness(raw: object) -> str:
    tok = _clean_str(raw)
    return tok if tok in ALLELE_SET_COMPLETENESS_VALUES else ""


def _clean_typing_resolution(raw: object) -> str:
    tok = _clean_str(raw)
    return tok if tok in TYPING_RESOLUTION_VALUES else ""


@lru_cache(maxsize=1)
def _load_ms_acq_chemistry_by_pmid() -> dict[int, tuple[str, str, str]]:
    """Load curated (alkylation_state, reduction_reagent, alkylation_timing) by PMID (#1792, #1793)."""
    out: dict[int, tuple[str, str, str]] = {}
    try:
        acq = load_ms_acquisition()
    except Exception:
        return out

    def _chem_tok(val: object) -> str:
        # Preserve literal YAML enum value "none" (unlike _clean_str which maps "none" -> "").
        if val is None or val is pd.NA:
            return ""
        s = str(val).strip().lower()
        return "" if s in {"nan", "<na>", "null"} else s

    for pmid_int, entry in (acq.get("pmids") or {}).items():
        if not isinstance(entry, Mapping):
            continue
        alk = _chem_tok(entry.get("alkylation_state"))
        red = _chem_tok(entry.get("reduction_reagent"))
        timing = _chem_tok(entry.get("alkylation_timing"))
        if alk or red or timing:
            out[int(pmid_int)] = (alk, red, timing)
    return out


def _resolve_curated_ms_chemistry(
    pmid: int | None,
    raw_alk: str,
    raw_red: str = "unknown",
    raw_timing: str = "unknown",
) -> tuple[str, str, str]:
    """Overlay primary-Methods-verified cysteine chemistry for ``mhc_elution`` samples (#1792, #1793)."""
    cur = _load_ms_acq_chemistry_by_pmid().get(pmid) if pmid is not None else None
    cur_alk, cur_red, cur_timing = cur if cur is not None else ("", "", "")
    alk = cur_alk if (cur_alk and cur_alk != "unknown") else (raw_alk or "unknown")
    red = cur_red if (cur_red and cur_red != "unknown") else (raw_red or "unknown")
    timing = cur_timing if (cur_timing and cur_timing != "unknown") else (raw_timing or "unknown")
    if red not in MS_REDUCTION_REAGENT_VALUES or not red:
        red = "unknown"
    if timing not in MS_ALKYLATION_TIMING_VALUES or not timing:
        timing = "unknown"
    return alk, red, timing


_CONTAMINANT_ELIGIBILITY_STATUSES: frozenset[str] = frozenset(
    {
        "contaminant_flagged",
        "reverse_decoy_flagged",
        "technical_standard_irt",
        "calibration_standard",
    }
)


def _is_biognosys_irt_protein(parent_protein_raw: str) -> bool:
    """Detect Biognosys iRT synthetic retention-time standards without matching SIRT1 (#1854)."""
    low = parent_protein_raw.strip().lower()
    return bool(low) and ("biognosys" in low or "irt-kit" in low or "irt_kit" in low)


def _aggregate_sample_ms_id_evidence(ev_set: set[str], *, has_detected: bool = False) -> str:
    """Aggregate per-row ``ms_id_evidence`` into an order-independent sample summary (#1855).

    When ``has_detected`` is True, a sample with detected observations (whose per-row
    evidence is ``"unknown"``/unreported) mixed with missing/undetected rows must
    NEVER collapse to ``"unobserved"``.
    """
    if not ev_set:
        return "unknown"
    observed = ev_set - {"unobserved", "unknown", ""}
    if len(observed) == 1:
        return next(iter(observed))
    if len(observed) > 1:
        return "mixed"
    if has_detected:
        return "unknown"
    if "unobserved" in ev_set:
        return "unobserved"
    return "unknown"


# Primary-source-verified #1857 corrections for stale bundle samples.parquet rows where older
# ms_acquisition.yaml entries misattributed paper-level DIA or wrong instrument/search_mode.
_STALE_BUNDLE_PROTOCOL_CORRECTIONS_1857: dict[int, dict[str, tuple[set[str], str]]] = {
    40466865: {
        "ms_acquisition_scheme": ({"dia"}, "dda"),
        "ms_fragmentation_mode": ({"unknown"}, "hcd"),
    },
    28514659: {
        "ms_acquisition_scheme": ({"dia"}, "unknown"),
    },
    40498839: {
        "ms_search_mode": ({"database_search", "unknown"}, "spectral_library"),
    },
    29493099: {
        "ms_acquisition_scheme": ({"dia"}, "dda"),
    },
}


def _load_ms_acq_protocol_by_pmid() -> dict[int, dict[str, Any]]:
    """Build normalized MS physics protocol defaults per PMID from ``ms_acquisition.yaml`` (#1848, #1881)."""
    out: dict[int, dict[str, Any]] = {}
    try:
        acq = load_ms_acquisition()
    except Exception:
        return out
    for pmid_int, entry in (acq.get("pmids") or {}).items():
        if not isinstance(entry, Mapping):
            continue
        out[int(pmid_int)] = normalize_ms_protocol(
            acquisition_mode=_clean_str(entry.get("acquisition_mode")),
            instrument=_clean_str(entry.get("instrument")),
            ion_mobility_mode=_clean_enum_str(entry.get("ion_mobility_mode")),
            fragmentation=_clean_str(entry.get("fragmentation")),
            alkylation_state=_clean_enum_str(entry.get("alkylation_state")),
            search_modifications=entry.get("search_modifications"),
            reduction_reagent=_clean_enum_str(entry.get("reduction_reagent")) or "unknown",
            alkylation_timing=_clean_enum_str(entry.get("alkylation_timing")) or "unknown",
            labeling=_clean_str(entry.get("labeling")),
            prep_protocol=_clean_str(entry.get("prep_protocol")),
            measured_pool="mhc_elution",
            search_mode=_clean_str(entry.get("search_mode")),
            search_engine=_clean_str(entry.get("search_engine")),
            rescoring_method=_clean_enum_str(entry.get("rescoring_method")),
            quant_ion_source=_clean_str(entry.get("quant_ion_source")),
            dia_window_tier=_clean_str(entry.get("dia_window_tier")),
            dia_window_width_th=entry.get("dia_window_width_th"),
            library_provenance=_clean_str(entry.get("library_provenance")),
            binding_post_filter=_clean_enum_str(entry.get("binding_post_filter")),
        )
    return out


# Backward-compatible private alias for tests importing from hitlist.release.collate.
_overlay_curated_ms_protocol = overlay_curated_ms_protocol


def _default_sample_row(sample_id: int, sample_key: str) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "sample_key": sample_key,
        "study_id": "",
        "dataset_id": "",
        "pmid": None,
        "reference_year": None,
        "benchmark_partition": "",
        "split": "train",
        "unseen_study_val": False,
        "species_apc": "",
        "species_mhc": "",
        "species_antigen": "",
        "cell_line_name": "",
        "source_tissue": "",
        "organ_system": "",
        "disease": "",
        "disease_category": "",
        "expression_profile_id": "",
        "expression_match_tier": 6,
        "expression_backend": "none",
        "bulk_protein_profile_id": "",
        "mhc_ids": [],
        "mhc_class": "",
        "mhc_resolution_status": "untyped_mhc",
        "is_monoallelic": False,
        "has_predicted_restriction": False,
        "mhc_allele_set_completeness": "",
        "mhc_typing_resolution": "",
        "allele_pairing_status": "",
        "mhc_capture_locus": "",
        "capture_clone": "",
        "fdr_tier": "",
        "fdr_level": "",
        "specimen_context": [],
        "processing_pathway": "",
        "active_machinery": "",
        "absent_machinery": "",
        "cytokines": "",
        "perturbation_target": "",
        "perturbation_mode": "",
        "ms_scope": "",
        "ms_acquisition_scheme": "",
        "ms_acquisition_paradigm": "",
        "ms_analyzer_family": "",
        "ms_ion_mobility": "",
        "ms_fragmentation_mode": "",
        "ms_alkylation_state": "",
        "ms_reduction_reagent": "",
        "ms_alkylation_timing": "",
        "ms_labeling_chemistry": "",
        "ms_prep_protocol": "",
        "ms_search_mode": "",
        "ms_rescoring_method": "",
        "ms_id_evidence": "",
        "ms_quant_ion_source": "",
        "ms_dia_window_tier": "",
        "ms_dia_window_width_th": None,
        "ms_library_provenance": "",
        "ms_binding_post_filter": "",
        "digestion_enzyme": "",
        "assay_preparation": "",
        "assay_mechanism": "",
        "assay_detector": "",
        "delivery_mode": "",
        "temperature_c": None,
        "ph": None,
        "incubation_time_min": None,
    }


_RNA_BACKEND_PRIORITY: dict[str, int] = {
    "study_rnaseq": 0,
    "packaged_rnaseq": 1,
    "depmap_rna": 2,
    "hpa_cell_line": 3,
    "encode_rnaseq": 4,
    "reference_rnaseq": 5,
    "mouse_rnaseq": 5,
    "pirlygenes": 6,
    "gtex_rnaseq": 7,
    "hpa_tissue": 8,
}

_CONTROL_PERTURBATION_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "untreated",
        "control",
        "ctrl",
        "vehicle",
        "dmso",
        "mock",
        "wt",
        "wildtype",
        "wild-type",
        "wild_type",
        "baseline",
        "unperturbed",
        "unmodified",
        "na",
        "n/a",
    }
)


_BASELINE_PERTURBATION_SUBSTRINGS: tuple[str, ...] = (
    "uninfected",
    "unexposed",
    "constitutive steady-state",
    "ex vivo normal",
    "untreated control",
    "vehicle control",
)

_NON_ORGAN_FLUID_TISSUES: frozenset[str] = frozenset(
    {
        "plasma",
        "serum",
        "effusion_fluid",
        "pleural effusion",
        "ascites",
        "synovial fluid",
        "csf",
        "cell-line mixture",
    }
)

#: Strict, unambiguous organ-named disease fallbacks used ONLY when ``source_tissue`` and
#: ``canonical_organ`` are both blank/generic (e.g. ``"other"``), never for systemic fluids (#1778).
_DISEASE_ORGAN_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("glioblastoma", "brain"),
    ("glioma", "brain"),
    ("brain cancer", "brain"),
    ("nervous system cancer", "brain"),
    ("uterine cancer", "uterus"),
    ("endometrial cancer", "uterus"),
    ("ovarian cancer", "ovary"),
    ("mantle cell lymphoma", "lymph node"),
    ("b-cell lymphoma", "lymph node"),
    ("follicular lymphoma", "lymph node"),
    ("autoimmune thyroiditis", "thyroid"),
    ("thyroid cancer", "thyroid"),
    ("skin melanoma", "skin"),
    ("cutaneous melanoma", "skin"),
)


def _is_truthy_flag(val: object) -> bool:
    """Return True only for actual boolean True or truthy flag strings (never ``'false'``)."""
    if val is True or (isinstance(val, (bool, np.bool_)) and bool(val)):
        return True
    if val is False or val is None or val is pd.NA:
        return False
    return _clean_str(val).lower() in {"true", "1", "yes", "t", "y"}


def _is_active_perturbation(value: str) -> bool:
    """Return True when ``value`` names an actual perturbation/stimulation rather than a control."""
    tok = value.strip().lower()
    if not tok or tok in _CONTROL_PERTURBATION_TOKENS:
        return False
    return not any(sub in tok for sub in _BASELINE_PERTURBATION_SUBSTRINGS)


def _resolve_disease_organ(disease: str) -> str:
    """Extract an unambiguous organ label from a cancer/organ-specific disease string (#1778)."""
    low = disease.strip().lower()
    if not low:
        return ""
    for pat, organ in _DISEASE_ORGAN_FALLBACKS:
        if pat in low:
            return organ
    return ""


def _is_human_species(species: str) -> bool:
    return species.strip().lower() in {"homo sapiens", "human"}


def _is_mouse_species(species: str) -> bool:
    return species.strip().lower() in {"mus musculus", "mouse"}


def _profile_species_compatible(backend: str, species_apc: str, profile_id: str = "") -> bool:
    """Return True when ``(backend, profile_id)`` is valid for an APC of ``species_apc`` (#1778)."""
    sp_clean = species_apc.strip()
    sp_low = sp_clean.lower()
    if not sp_low:
        return True
    if backend in HUMAN_ONLY_EXPRESSION_BACKENDS:
        return _is_human_species(species_apc)
    if backend == "mouse_rnaseq":
        return _is_mouse_species(species_apc)
    if backend == "reference_rnaseq":
        if _is_human_species(species_apc):
            return False
        if profile_id and ":" in profile_id:
            return profile_id.startswith(f"{sp_clean}:")
        return True
    return True


class SampleRegistry:
    """Interns all samples across modalities into ``int32`` ``sample_id``s with zero-leakage splits."""

    def __init__(
        self,
        *,
        available_rna_profiles: Collection[tuple[str, str]] | None = None,
        bulk_protein_profiles: Collection[str] | None = None,
    ) -> None:
        self._key_to_id: dict[str, int] = {}
        self._rows: list[dict[str, Any]] = []
        self.bundle_ms_sid_map: dict[str, int] = {}
        self.ms_proto_by_sid: dict[str, dict[str, Any]] = {}
        self.ms_proto_by_pmid: dict[int, dict[str, Any]] = {}
        self.available_rna_profiles: frozenset[tuple[str, str]] | None = (
            frozenset(available_rna_profiles) if available_rna_profiles is not None else None
        )
        self.rna_backend_by_key: dict[str, str] = {}
        if available_rna_profiles is not None:
            for line_key, backend in sorted(
                available_rna_profiles,
                key=lambda item: (_RNA_BACKEND_PRIORITY.get(item[1], 99), item[1], item[0]),
            ):
                if line_key and backend:
                    self.rna_backend_by_key.setdefault(line_key, backend)
        self.bulk_protein_profiles: frozenset[str] = (
            frozenset(bulk_protein_profiles) if bulk_protein_profiles is not None else frozenset()
        )
        self._expr_cache: dict[
            tuple[str, str, str, str, str, str, int | None, bool | None, tuple[str, ...], str, str],
            tuple[str, int, str],
        ] = {}
        self._sample_cam_counts: dict[int, int] = defaultdict(int)
        self._sample_cysmod_counts: dict[int, int] = defaultdict(int)
        self._sample_has_rt: set[int] = set()
        self._sample_has_im: set[int] = set()
        self._sample_mhc_ms_rows: dict[int, int] = defaultdict(int)

    def record_mhc_ms_obs(
        self,
        sample_id: int,
        peptide_proforma: str,
        *,
        has_rt: bool = False,
        has_im: bool = False,
    ) -> None:
        """Track per-sample cysteine PTMs and RT/IM coverage for v8 refinement & splits (#1793, #1794)."""
        self._sample_mhc_ms_rows[sample_id] += 1
        if has_rt:
            self._sample_has_rt.add(sample_id)
        if has_im:
            self._sample_has_im.add(sample_id)
        if "[" in peptide_proforma:
            if (
                "Carbamidomethyl" in peptide_proforma
                or "UNIMOD:4]" in peptide_proforma
                or "+57.021" in peptide_proforma
            ):
                self._sample_cam_counts[sample_id] += 1
            if (
                "Cysteinyl" in peptide_proforma
                or "UNIMOD:312]" in peptide_proforma
                or "+119.004" in peptide_proforma
            ):
                self._sample_cysmod_counts[sample_id] += 1

    def _profile_is_available(self, profile_id: str, backend: str) -> bool:
        if not profile_id or not backend or backend == "none":
            return False
        if backend == "bulk_protein":
            return profile_id in self.bulk_protein_profiles
        return bool(
            self.available_rna_profiles and (profile_id, backend) in self.available_rna_profiles
        )

    def resolve_expression(
        self,
        *,
        species_apc: str = "",
        sample_label: str = "",
        cell_line_name: str = "",
        source_tissue: str = "",
        fallback_tissue: str = "",
        disease: str = "",
        pmid: int | None = None,
        engineered: bool | None = None,
        mhc_alleles: Collection[str] = (),
        perturbation: str = "",
        cytokines: str = "",
    ) -> tuple[str, int, str]:
        """Resolve ``(expression_profile_id, expression_match_tier, expression_backend)`` (#1778)."""
        if not self.available_rna_profiles and not self.bulk_protein_profiles:
            return "", 6, "none"

        sp_low = species_apc.strip().lower()
        is_human = _is_human_species(species_apc)

        # Require an explicit species before falling back to tissue/disease medians so an
        # untyped non-human sample can never silently link to human GTEx/HPA tissues (#1778).
        tissue_arg = source_tissue.strip() if sp_low else ""
        fallback_arg = fallback_tissue.strip() if sp_low else ""
        disease_arg = disease.strip() if sp_low else ""
        label_arg = sample_label.strip() or cell_line_name.strip()
        cell_arg = cell_line_name.strip()
        alleles_key = tuple(sorted({str(a).strip() for a in mhc_alleles if str(a).strip()}))
        pert_arg = perturbation.strip()
        cyto_arg = cytokines.strip()
        if (
            not label_arg
            and not cell_arg
            and not tissue_arg
            and not fallback_arg
            and not disease_arg
            and pmid is None
        ):
            return "", 6, "none"

        cache_key = (
            sp_low,
            label_arg,
            cell_arg,
            tissue_arg,
            fallback_arg,
            disease_arg,
            pmid,
            engineered,
            alleles_key,
            pert_arg,
            cyto_arg,
        )
        cached = self._expr_cache.get(cache_key)
        if cached is not None:
            return cached

        # Priority 0: Same-study / same-specimen paired RNA-seq from study_rnaseq.yaml (#1778).
        if pmid is not None and self.available_rna_profiles:
            study_anchor = resolve_study_rnaseq_anchor(
                pmid=pmid,
                species=species_apc,
                cell_line_name=cell_arg,
                sample_label=label_arg,
                mhc_alleles=alleles_key,
                perturbation=pert_arg,
                cytokines=cyto_arg,
                available_profiles=self.available_rna_profiles,
            )
            if (
                study_anchor is not None
                and study_anchor.expression_key
                and _profile_species_compatible("study_rnaseq", species_apc)
            ):
                res_study = (
                    study_anchor.expression_key,
                    int(study_anchor.expression_match_tier),
                    "study_rnaseq",
                )
                self._expr_cache[cache_key] = res_study
                return res_study

        # Ordered tissue candidates: specific source_tissue FIRST, then coarse canonical_organ
        # fallback, then strict organ-named disease fallback (never overriding systemic fluids).
        tissue_candidates: list[str] = []
        if tissue_arg:
            tissue_candidates.append(tissue_arg)
        if fallback_arg and fallback_arg.lower() != tissue_arg.lower():
            tissue_candidates.append(fallback_arg)
        if (
            disease_arg
            and tissue_arg.lower() not in _NON_ORGAN_FLUID_TISSUES
            and fallback_arg.lower() not in _NON_ORGAN_FLUID_TISSUES
            and cell_arg.lower() not in _NON_ORGAN_FLUID_TISSUES
        ):
            dis_organ = _resolve_disease_organ(disease_arg)
            if dis_organ and dis_organ.lower() not in {t.lower() for t in tissue_candidates}:
                tissue_candidates.append(dis_organ)
        if not tissue_candidates:
            tissue_candidates.append("")

        result: tuple[str, int, str] = ("", 6, "none")
        if self.available_rna_profiles:
            for cand_tissue in tissue_candidates:
                anchor = resolve_sample_expression_anchor(
                    label_arg,
                    cell_name=cell_arg or None,
                    pmid=pmid,
                    engineered=engineered,
                    lineage_tissue=cand_tissue or None,
                    available_profiles=self.available_rna_profiles,
                    species=species_apc or None,
                )
                if anchor.expression_key and anchor.expression_match_tier <= 5:
                    backend = anchor.expression_backend
                    if (
                        backend in EXPRESSION_BACKEND_VALUES
                        and backend != "none"
                        and _profile_species_compatible(backend, species_apc, anchor.expression_key)
                    ):
                        result = (anchor.expression_key, int(anchor.expression_match_tier), backend)
                        break

        # Prefer exact-line human bulk_protein (Tier 1/2) over a Tier-5 tissue median or unlinked
        # Tier 6, while keeping Tier 0-4 line/family/cancer RNA ahead of bulk_protein.
        if (
            (not sp_low or is_human)
            and self.bulk_protein_profiles
            and (not result[0] or result[1] >= 5)
        ):
            for cand in (cell_arg, label_arg):
                if not cand:
                    continue
                canonical = resolve_line_key(cand) or cand
                if canonical in self.bulk_protein_profiles:
                    if engineered is True:
                        demoted = True
                    elif engineered is False:
                        demoted = False
                    else:
                        eng_state, eng_lines = _curated_engineering(pmid, label_arg)
                        demoted = eng_state == "engineered" or (
                            eng_state == "unresolved"
                            and any(
                                (resolve_line_key(line) or line) == canonical for line in eng_lines
                            )
                        )
                    result = (canonical, 2 if demoted else 1, "bulk_protein")
                    break

        self._expr_cache[cache_key] = result
        return result

    def resolve_bulk_protein_profile(
        self,
        *,
        species_apc: str = "",
        sample_label: str = "",
        cell_line_name: str = "",
        expression_profile_id: str = "",
    ) -> str:
        """Resolve canonical human baseline ``bulk_protein`` FK in ``expression.parquet`` (#1778)."""
        if not self.bulk_protein_profiles:
            return ""
        sp_low = species_apc.strip().lower()
        if sp_low and not _is_human_species(species_apc):
            return ""
        for cand in (expression_profile_id.strip(), cell_line_name.strip(), sample_label.strip()):
            if not cand:
                continue
            if cand in self.bulk_protein_profiles:
                return cand
            canonical = resolve_line_key(cand)
            if canonical and canonical in self.bulk_protein_profiles:
                return canonical
        return ""

    def lookup(self, sample_key: str) -> int | None:
        return self._key_to_id.get(sample_key)

    def get_or_add(self, sample_key: str, **fields: Any) -> int:
        existing = self._key_to_id.get(sample_key)
        if existing is not None:
            return existing
        sid = len(self._rows)
        row = _default_sample_row(sid, sample_key)
        for k, v in fields.items():
            if k in row and v is not None:
                row[k] = v
        self._rows.append(row)
        self._key_to_id[sample_key] = sid
        return sid

    def row(self, sample_id: int) -> dict[str, Any]:
        return self._rows[sample_id]

    def load_bundle_ms_samples(
        self,
        samples_path: Path,
        mhc_builder: MhcCatalogBuilder,
        pmid_to_year: Mapping[int, int],
        *,
        mhc_id_to_allele: Mapping[int, str] | None = None,
    ) -> None:
        """Pre-register all MS samples from ``bundle_dir/samples.parquet``."""
        if not samples_path.is_file():
            return
        df = pd.read_parquet(samples_path)
        if df.empty:
            return
        pmid_proto_votes: dict[int, dict[str, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
        curated_proto_by_pmid = _load_ms_acq_protocol_by_pmid()
        try:
            pmid_overrides = load_pmid_overrides()
        except Exception:
            pmid_overrides = {}

        for rec in df.to_dict(orient="records"):
            raw_sid = _clean_str(rec.get("sample_id"))
            if not raw_sid:
                continue
            pmid = parse_pmid(rec.get("pmid"))
            yr = pmid_to_year.get(pmid) if pmid is not None else None
            study_id = _clean_str(rec.get("study_id")) or (
                f"pmid:{pmid}" if pmid is not None else f"ms:{raw_sid}"
            )
            dataset_id = _clean_str(rec.get("source")) or "iedb_ms"
            aset = _clean_str(rec.get("mhc_allele_set"))
            mhc_ids, res_status, cat_cls = mhc_builder.resolve_allele_set(
                aset, is_untyped_modality=True
            )
            mhc_cls = cat_cls or _normalize_mhc_class(rec.get("mhc_class"))

            sp_mhc = _normalize_species_token(
                _clean_str(rec.get("introduced_mhc_species")) or _clean_str(rec.get("mhc_species"))
            )
            sp_apc = _normalize_species_token(
                _clean_str(rec.get("presenting_species"))
                or _clean_str(rec.get("host_species"))
                or _clean_str(rec.get("mhc_species"))
            )
            sp_ant = _normalize_species_token(rec.get("mhc_species"))

            inst = _clean_str(rec.get("instrument")) or _clean_str(rec.get("capture_instrument"))
            inst_fam = _clean_str(rec.get("instrument_family"))
            acq = _clean_str(rec.get("acquisition_mode"))
            qmeth = _clean_str(rec.get("quantification_method"))
            im = _clean_enum_str(rec.get("ion_mobility_mode"))
            frag = _clean_str(rec.get("fragmentation")) or _clean_str(
                rec.get("capture_fragmentation")
            )
            alk = _clean_str(rec.get("alkylation_state"))
            smods = _clean_str(rec.get("search_modifications"))
            lbl = _clean_str(rec.get("labeling")) or _clean_str(rec.get("condition_labeling"))
            prep = _clean_str(rec.get("prep_protocol"))
            se = _clean_str(rec.get("search_engine")) or _clean_str(
                rec.get("capture_search_engine")
            )
            se_fam = _clean_str(rec.get("search_engine_family"))
            smode = _clean_str(rec.get("search_mode"))
            raw_rescore = _clean_enum_str(rec.get("rescoring_method"))

            alk_state, red_reagent, alk_timing = _resolve_curated_ms_chemistry(
                pmid, normalize_ms_alkylation_state(alk, smods)
            )
            inferred_axes: set[str] = set()
            if not smode:
                inferred_axes.add("ms_search_mode")
            if not raw_rescore:
                inferred_axes.add("ms_rescoring_method")
            proto = overlay_curated_ms_protocol(
                normalize_ms_protocol(
                    acquisition_mode=acq,
                    quantification_method=qmeth,
                    instrument=inst,
                    instrument_family=inst_fam,
                    ion_mobility_mode=im,
                    fragmentation=frag,
                    alkylation_state=alk_state,
                    reduction_reagent=red_reagent,
                    alkylation_timing=alk_timing,
                    labeling=lbl,
                    prep_protocol=prep,
                    measured_pool="mhc_elution",
                    search_mode=smode,
                    search_engine=se,
                    search_engine_family=se_fam,
                    rescoring_method=raw_rescore,
                    ms_id_evidence="unknown",
                ),
                curated_proto_by_pmid.get(pmid) if pmid is not None else None,
                inferred_axes=inferred_axes,
            )
            # Reconcile stale bundle protocol labels for primary-source-verified #1857 PMIDs.
            if pmid is not None and pmid in _STALE_BUNDLE_PROTOCOL_CORRECTIONS_1857:
                for ax, (stale_vals, corrected_val) in _STALE_BUNDLE_PROTOCOL_CORRECTIONS_1857[
                    pmid
                ].items():
                    if proto.get(ax) in stale_vals:
                        proto[ax] = corrected_val
                eff_sch = str(proto.get("ms_acquisition_scheme") or "unknown")
                eff_par = acquisition_scheme_to_paradigm(eff_sch)
                proto["ms_acquisition_paradigm"] = eff_par
                wt, ww = derive_ms_dia_window_tier(
                    proto.get("ms_dia_window_tier", ""),
                    proto.get("ms_dia_window_width_th"),
                    scheme=eff_sch,
                    paradigm=eff_par,
                )
                proto["ms_dia_window_tier"] = wt
                proto["ms_dia_window_width_th"] = ww
            self.ms_proto_by_sid[raw_sid] = proto
            if pmid is not None:
                for ax, val in proto.items():
                    if isinstance(val, str) and val and val != "unknown":
                        pmid_proto_votes[pmid][ax][val] += 1

            ko = _clean_str(rec.get("condition_knockout_genes"))
            kd = _clean_str(rec.get("condition_knockdown_genes"))
            oe = _clean_str(rec.get("condition_overexpression_genes"))
            apm_genes = _clean_str(rec.get("apm_genes_perturbed"))
            baseline_eng = _clean_str(rec.get("condition_baseline_engineering"))
            pert_raw = _clean_str(rec.get("perturbation"))
            pert_target = ko or kd or oe or apm_genes or pert_raw
            apm_pert_flag = _is_truthy_flag(rec.get("apm_perturbed"))
            cytokines_val = _clean_str(rec.get("condition_cytokines"))
            pert_mode = (
                "knockout"
                if ko
                else (
                    "knockdown"
                    if kd
                    else (
                        "overexpression"
                        if oe
                        else (
                            "cytokine"
                            if _is_active_perturbation(cytokines_val)
                            else ("perturbed" if apm_pert_flag else "")
                        )
                    )
                )
            )
            is_mono = _is_truthy_flag(rec.get("is_monoallelic"))
            is_perturbed = (
                apm_pert_flag
                or is_mono
                or any(
                    _is_active_perturbation(val)
                    for val in (ko, kd, oe, pert_target, cytokines_val, baseline_eng)
                )
            )
            raw_line_key = _clean_str(rec.get("line_key"))
            raw_parent_key = _clean_str(rec.get("expression_parent_key"))
            raw_tier = _opt_int(rec.get("expression_match_tier"))
            raw_backend = _clean_str(rec.get("expression_backend"))
            cell_line_val = _clean_str(rec.get("cell_line_name"))
            specific_tissue_val = _clean_str(rec.get("source_tissue"))
            coarse_organ_val = _clean_str(rec.get("canonical_organ"))
            # Apply curated cell_line pmid_overrides when bundle left cell_line_name blank
            # (e.g. PMID 28514659 721.221 soluble HLA transfectants misannotated as spleen, #1857).
            pm_ov = pmid_overrides.get(pmid) if pmid is not None else None
            if (
                isinstance(pm_ov, Mapping)
                and str(pm_ov.get("override") or "").strip().lower() == "cell_line"
                and not cell_line_val
            ):
                ov_host = _clean_str(pm_ov.get("mono_allelic_host")) or _clean_str(
                    pm_ov.get("cell_line_name")
                )
                if ov_host:
                    cell_line_val = ov_host
                    specific_tissue_val = ""
                    coarse_organ_val = ""
            source_tissue_val = specific_tissue_val or coarse_organ_val
            disease_val = _clean_str(rec.get("disease"))
            sample_lbl_val = _clean_str(rec.get("sample_label"))
            rescued_from_ref = False
            if not mhc_ids and cell_line_val:
                fb_aset = _fallback_cell_line_mhc_alleles(
                    cell_line_val,
                    mhc_cls,
                    aset,
                    is_monoallelic=is_mono,
                    perturbation_target=pert_target,
                    perturbation_mode=pert_mode,
                    sample_key=f"ms:{raw_sid}",
                )
                if fb_aset:
                    fb_mids, fb_res, fb_cls = mhc_builder.resolve_allele_set(
                        fb_aset, is_untyped_modality=True
                    )
                    if fb_mids:
                        mhc_ids, res_status = fb_mids, fb_res
                        mhc_cls = fb_cls or mhc_cls
                        rescued_from_ref = True
            sample_alleles = (
                [mhc_id_to_allele[mid] for mid in mhc_ids if mid in mhc_id_to_allele]
                if mhc_id_to_allele
                else []
            )
            # Always run species-safe, Tier-0-aware resolution first (specific source_tissue
            # before coarse canonical_organ) so newly added study_rnaseq / DepMap / mouse_rnaseq
            # profiles upgrade stale bundle anchors without degrading specific organs (#1778).
            res_prof, res_tier, res_backend = self.resolve_expression(
                species_apc=sp_apc,
                sample_label=sample_lbl_val or cell_line_val,
                cell_line_name=cell_line_val,
                source_tissue=specific_tissue_val,
                fallback_tissue=coarse_organ_val,
                disease=disease_val,
                pmid=pmid,
                engineered=True if is_perturbed else None,
                mhc_alleles=sample_alleles,
                perturbation=pert_target,
                cytokines=cytokines_val,
            )
            raw_valid = (
                bool(raw_line_key)
                and raw_tier is not None
                and 0 <= raw_tier <= 5
                and raw_backend in EXPRESSION_BACKEND_VALUES
                and raw_backend != "none"
                and _profile_species_compatible(raw_backend, sp_apc, raw_line_key)
                and self._profile_is_available(raw_line_key, raw_backend)
            )
            raw_tier_eff = (
                2 if (is_perturbed and raw_tier == 1) else raw_tier if raw_tier is not None else 6
            )
            if res_prof and (
                not raw_valid or res_backend == "study_rnaseq" or res_tier <= raw_tier_eff
            ):
                expr_prof, expr_tier, expr_backend = res_prof, res_tier, res_backend
            elif raw_valid:
                expr_prof = raw_line_key
                expr_tier = int(raw_tier_eff)
                expr_backend = raw_backend
            else:
                expr_prof, expr_tier, expr_backend = "", 6, "none"
                if not sp_apc or _is_human_species(sp_apc):
                    for cand_raw in (raw_line_key, raw_parent_key):
                        if not cand_raw:
                            continue
                        for cand in (cand_raw, resolve_line_key(cand_raw) or ""):
                            if not cand:
                                continue
                            if cand in self.rna_backend_by_key and _profile_species_compatible(
                                self.rna_backend_by_key[cand], sp_apc
                            ):
                                expr_prof = cand
                                expr_tier = 2 if is_perturbed else 1
                                expr_backend = self.rna_backend_by_key[cand]
                                break
                            if cand in self.bulk_protein_profiles:
                                expr_prof = cand
                                expr_tier = 2 if is_perturbed else 1
                                expr_backend = "bulk_protein"
                                break
                        if expr_prof:
                            break

            bulk_prof_id = self.resolve_bulk_protein_profile(
                species_apc=sp_apc,
                sample_label=_clean_str(rec.get("sample_label")) or cell_line_val,
                cell_line_name=cell_line_val,
                expression_profile_id=expr_prof,
            )

            pred_raw = rec.get("has_predicted_restriction")
            has_pred = _is_truthy_flag(pred_raw)
            comp_val = _clean_completeness(rec.get("mhc_allele_set_completeness"))
            if rescued_from_ref and comp_val in {"", "untyped"}:
                comp_val = "complete"
            elif not comp_val:
                comp_val = "complete" if mhc_ids else "untyped"
            res_val = _clean_typing_resolution(rec.get("mhc_typing_resolution"))
            if (
                rescued_from_ref and res_val in {"", "class_only", "locus_only", "serotype_only"}
            ) or (not res_val and mhc_ids):
                res_val = "single_allele" if len(mhc_ids) == 1 else "multi_allele"
            pair_status_val = _clean_str(rec.get("allele_pairing_status"))
            if rescued_from_ref and pair_status_val in {
                "",
                "untyped",
                "beta_only_ambiguous_alpha",
            }:
                pair_status_val = "paired_alpha_beta" if mhc_cls == "II" else "single_chain_class_i"
            cap_locus = _clean_str(rec.get("capture_locus")) or _clean_str(
                rec.get("mhc_capture_locus")
            )
            cap_clone = _clean_str(rec.get("capture_clone")) or _clean_str(rec.get("ip_antibody"))

            sid = self.get_or_add(
                f"ms:{raw_sid}",
                study_id=study_id,
                dataset_id=dataset_id,
                pmid=pmid,
                reference_year=yr,
                species_apc=sp_apc,
                species_mhc=sp_mhc,
                species_antigen=sp_ant,
                cell_line_name=cell_line_val,
                source_tissue=source_tissue_val,
                disease=_clean_str(rec.get("disease")),
                expression_profile_id=expr_prof,
                expression_match_tier=expr_tier,
                expression_backend=expr_backend,
                bulk_protein_profile_id=bulk_prof_id,
                mhc_ids=mhc_ids,
                mhc_class=mhc_cls,
                mhc_resolution_status=res_status,
                is_monoallelic=is_mono,
                has_predicted_restriction=has_pred,
                mhc_allele_set_completeness=comp_val,
                mhc_typing_resolution=res_val,
                allele_pairing_status=pair_status_val,
                mhc_capture_locus=cap_locus,
                capture_clone=cap_clone,
                fdr_tier=normalize_ms_fdr_tier(_clean_str(rec.get("fdr_tier"))),
                fdr_level=normalize_ms_fdr_level(_clean_str(rec.get("fdr_level"))),
                specimen_context=_extract_specimen_context(rec),
                processing_pathway="endogenous_mhc_presentation",
                absent_machinery=ko,
                cytokines=cytokines_val,
                perturbation_target=pert_target,
                perturbation_mode=pert_mode,
                ms_scope="mhc_elution",
                assay_preparation="cellular",
                assay_mechanism="mass_spectrometry",
                assay_detector="lc_ms_ms",
                delivery_mode="endogenous",
                **proto,
            )
            self.bundle_ms_sid_map[raw_sid] = sid

        for pmid, ax_votes in pmid_proto_votes.items():
            resolved: dict[str, Any] = {}
            for ax in (
                *MS_TEN_AXIS_COLUMNS,
                "ms_acquisition_paradigm",
                "ms_reduction_reagent",
                "ms_alkylation_timing",
                "ms_quant_ion_source",
                "ms_dia_window_tier",
                "ms_library_provenance",
                "ms_binding_post_filter",
            ):
                votes = ax_votes.get(ax)
                if votes:
                    resolved[ax] = max(votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
                else:
                    resolved[ax] = "unknown"
            self.ms_proto_by_pmid[pmid] = resolved

    def finalize_table(
        self,
        *,
        split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: str = "hitlist-v2-release",
        valid_expression_profiles: Collection[str] | None = None,
        valid_rna_profiles: Collection[str] | None = None,
        valid_bulk_profiles: Collection[str] | None = None,
    ) -> pa.Table:
        """Assign zero-leakage lineage-grouped splits across all samples and emit ``samples.parquet``."""
        n = len(self._rows)
        if n == 0:
            return empty_table("samples.parquet")

        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        # 1. Union samples sharing pmid or study_id across ALL modalities.
        first_by_token: dict[str, int] = {}

        def _register_token(idx: int, token: str) -> None:
            if not token:
                return
            prev = first_by_token.get(token)
            if prev is None:
                first_by_token[token] = idx
            else:
                union(prev, idx)

        for idx, row in enumerate(self._rows):
            if row["pmid"] is not None:
                _register_token(idx, f"pmid:{row['pmid']}")
            if row["study_id"]:
                _register_token(idx, f"study:{row['study_id']}")

        # 1b. Union samples linked by a curated shared synthetic peptide library in
        #     processing_assays.yaml (e.g. Østerbye 2020 PMID 32482711 and Wendorff 2020
        #     PMID 32903714 sharing 9,010 exact / 9,011 I/L-equivalent 13-mers, #1841)
        #     so shared-library peptide families can never leak across train/validation/test.
        try:
            from ..processing_assays import load_processing_assays_registry

            pmid_to_library_ids: dict[int, list[str]] = defaultdict(list)
            for entry in load_processing_assays_registry().values():
                lib_id = str(entry.get("shared_peptide_library_id") or "").strip()
                lib_pmids = entry.get("shared_peptide_library_pmids") or ()
                if lib_id and lib_pmids:
                    for raw_pm in lib_pmids:
                        pm_i = parse_pmid(raw_pm)
                        if pm_i is not None and lib_id not in pmid_to_library_ids[pm_i]:
                            pmid_to_library_ids[pm_i].append(lib_id)
            if pmid_to_library_ids:
                for idx, row in enumerate(self._rows):
                    pm_val = row["pmid"]
                    if pm_val is not None and pm_val in pmid_to_library_ids:
                        for lib_id in pmid_to_library_ids[pm_val]:
                            _register_token(idx, f"shared_peptide_library:{lib_id}")
        except Exception:
            pass

        # 2. Union samples sharing curated biological lineage identities
        #    (experimental_origin, specimen, donor) so reanalyses never split.
        try:
            registry = load_lineage()
            lin_input = pd.DataFrame(
                {
                    "pmid": [r["pmid"] for r in self._rows],
                    "cell_line_name": [r["cell_line_name"] for r in self._rows],
                    "sample_label": [r["sample_key"] for r in self._rows],
                }
            )
            lin_df = attach_lineage(lin_input, registry=registry, copy=False)
            for axis in ("experimental_origin", "specimen", "donor"):
                col = f"{axis}_ids"
                if col not in lin_df.columns:
                    continue
                for idx, raw_json in enumerate(lin_df[col].tolist()):
                    if not raw_json or raw_json == "[]":
                        continue
                    try:
                        ids = json.loads(raw_json)
                    except Exception:
                        continue
                    for ident in ids:
                        if isinstance(ident, str) and ident:
                            _register_token(idx, f"lin:{axis}:{ident}")
        except Exception:
            # Lineage registry attachment is best-effort for synthetic tests without lineage metadata.
            pass

        # 3. Deterministic hash per connected component -> train / validation / test,
        #    stratifying MS-physics cohorts (RT+IM and RT-only) so unseen-study validation
        #    and test splits always retain retention-time and ion-mobility coverage (#1794).
        train_f, val_f, test_f = split_fractions
        total_f = train_f + val_f + test_f
        train_cut = train_f / total_f
        val_cut = (train_f + val_f) / total_f

        comp_min_key: dict[int, str] = {}
        comp_keys: dict[int, set[str]] = defaultdict(set)
        comp_indices: dict[int, list[int]] = defaultdict(list)
        for idx, row in enumerate(self._rows):
            root = find(idx)
            comp_indices[root].append(idx)
            ckey = (
                f"pmid:{row['pmid']}"
                if row["pmid"] is not None
                else (row["study_id"] or row["sample_key"])
            )
            comp_keys[root].add(ckey)
            prev = comp_min_key.get(root)
            if prev is None or ckey < prev:
                comp_min_key[root] = ckey

        def _assign_hash_split(root: int) -> str:
            ckey = comp_min_key[root]
            digest = hashlib.sha256(f"{seed}:{ckey}".encode()).digest()
            u = int.from_bytes(digest[:8], "big") / float(1 << 64)
            if u < train_cut:
                return "train"
            if u < val_cut:
                return "validation"
            return "test"

        rt_im_roots: list[int] = []
        rt_only_roots: list[int] = []
        default_roots: list[int] = []
        for root, idxs in comp_indices.items():
            if any(i in self._sample_has_im for i in idxs):
                rt_im_roots.append(root)
            elif any(i in self._sample_has_rt for i in idxs):
                rt_only_roots.append(root)
            else:
                default_roots.append(root)

        comp_split: dict[int, str] = {root: _assign_hash_split(root) for root in default_roots}
        want_val = val_f > 0.0
        want_test = test_f > 0.0
        min_needed = 1 + int(want_val) + int(want_test)
        pin_seed, pinned_by_stratum = load_pinned_ms_physics_splits()
        use_pins = seed == pin_seed and want_val and want_test

        def _stratum_sort_key(stratum: str, r: int) -> str:
            return hashlib.sha256(
                f"{seed}:ms_physics:{stratum}:{comp_min_key[r]}".encode()
            ).hexdigest()

        for stratum_name, stratum_roots in (
            ("rt_im", rt_im_roots),
            ("rt_only", rt_only_roots),
        ):
            if not stratum_roots:
                continue
            pinned_map = pinned_by_stratum.get(stratum_name, {}) if use_pins else {}
            pinned_roots: set[int] = set()
            unpinned_roots: list[int] = []
            for root in stratum_roots:
                matched_splits = {pinned_map[ck] for ck in comp_keys[root] if ck in pinned_map}
                if len(matched_splits) > 1:
                    raise ValueError(
                        f"Conflicting pinned MS-physics splits in {stratum_name} component "
                        f"{sorted(comp_keys[root])[:5]}: {sorted(matched_splits)}"
                    )
                if len(matched_splits) == 1:
                    comp_split[root] = next(iter(matched_splits))
                    pinned_roots.add(root)
                else:
                    unpinned_roots.append(root)

            if pinned_roots:
                # Honor frozen v20 pins and assign every unpinned/new cohort via pure
                # order-independent SHA-256 hashing so adding new cohorts can never
                # shift any existing study across train/validation/test (#1879).
                for root in unpinned_roots:
                    comp_split[root] = _assign_hash_split(root)
            elif len(stratum_roots) < min_needed or not (want_val or want_test):
                for root in stratum_roots:
                    comp_split[root] = _assign_hash_split(root)
                continue
            else:
                # Unpinned synthetic / minimal corpus fallback (#1794): anchor largest
                # cohort to train and hash the rest, promoting lowest-hash cohorts only
                # when validation or test would otherwise be empty.
                largest_root = max(
                    stratum_roots,
                    key=lambda r: (
                        sum(self._sample_mhc_ms_rows.get(i, 1) for i in comp_indices[r]),
                        comp_min_key[r],
                    ),
                )
                comp_split[largest_root] = "train"
                unpinned_roots = [r for r in stratum_roots if r != largest_root]
                for root in unpinned_roots:
                    comp_split[root] = _assign_hash_split(root)

            # Guarantee non-empty validation/test only if missing and unpinned candidates remain.
            if len(stratum_roots) >= min_needed and unpinned_roots:
                cand_pool = sorted(unpinned_roots, key=lambda r: _stratum_sort_key(stratum_name, r))
                if want_val and not any(comp_split[r] == "validation" for r in stratum_roots):
                    for r in cand_pool:
                        if comp_split[r] == "train":
                            comp_split[r] = "validation"
                            break
                if want_test and not any(comp_split[r] == "test" for r in stratum_roots):
                    for r in cand_pool:
                        if comp_split[r] == "train":
                            comp_split[r] = "test"
                            break

        valid_profiles_set = (
            frozenset(valid_expression_profiles) if valid_expression_profiles is not None else None
        )
        valid_rna_set = frozenset(valid_rna_profiles) if valid_rna_profiles is not None else None
        valid_bulk_set = frozenset(valid_bulk_profiles) if valid_bulk_profiles is not None else None
        for idx, row in enumerate(self._rows):
            sp = comp_split[find(idx)]
            row["split"] = sp
            row["unseen_study_val"] = sp == "validation"

            # Per-sample observed-PTM cysteine refinement for mixed/unknown mhc_elution samples
            # (#1793), plus strict MS vs non-MS scoping of reduction_reagent & alkylation_timing.
            if row["ms_scope"] == "mhc_elution":
                n_cam = self._sample_cam_counts.get(idx, 0)
                n_cysmod = self._sample_cysmod_counts.get(idx, 0)
                if row["ms_alkylation_state"] in {"mixed", "unknown"}:
                    if n_cam >= 10 and n_cysmod == 0:
                        row["ms_alkylation_state"] = "alkylated"
                    elif n_cysmod >= 10 and n_cam == 0:
                        row["ms_alkylation_state"] = "open_cysteinylation"
                        if row["ms_alkylation_timing"] == "lysis_only":
                            row["ms_alkylation_timing"] = "none"
                    elif n_cam >= 10 and n_cysmod >= 10:
                        row["ms_alkylation_state"] = "mixed"
            prof = row["expression_profile_id"]
            if prof:
                backend = row["expression_backend"]
                if valid_profiles_set is not None and prof not in valid_profiles_set:
                    row["expression_profile_id"] = ""
                elif backend == "bulk_protein":
                    if valid_bulk_set is not None and prof not in valid_bulk_set:
                        row["expression_profile_id"] = ""
                elif valid_rna_set is not None and prof not in valid_rna_set:
                    row["expression_profile_id"] = ""
            if not row["expression_profile_id"]:
                row["expression_match_tier"] = 6
                row["expression_backend"] = "none"
            bp_prof = row["bulk_protein_profile_id"]
            if bp_prof and valid_bulk_set is not None and bp_prof not in valid_bulk_set:
                row["bulk_protein_profile_id"] = ""

            # Single-source-of-truth controlled-vocabulary normalization across all modalities
            # (SCHEMA_VERSION = 7..13; guarantees uniform enums regardless of sample origin).
            row["dataset_id"] = normalize_dataset_id(row["dataset_id"])
            row["mhc_class"] = normalize_mhc_class_v2(row["mhc_class"])
            canon_tissue, organ_sys = normalize_source_tissue_and_organ(
                row["source_tissue"], cell_line=row["cell_line_name"]
            )
            row["source_tissue"] = canon_tissue
            row["organ_system"] = organ_sys
            row["disease_category"] = classify_disease_category(row["disease"])
            row["perturbation_mode"] = normalize_perturbation_mode(row["perturbation_mode"])
            row["digestion_enzyme"] = normalize_digestion_enzyme(row["digestion_enzyme"])
            c_clone, c_locus = normalize_capture_clone_and_locus(
                row["capture_clone"], row["mhc_capture_locus"]
            )
            row["capture_clone"] = c_clone
            row["mhc_capture_locus"] = c_locus
            row["assay_mechanism"] = normalize_assay_mechanism(row["assay_mechanism"])
            row["assay_detector"] = normalize_assay_detector(row["assay_detector"])
            if not row["delivery_mode"]:
                row["delivery_mode"] = "unknown"
            # Enforce universal frozen MS protocol ontology, paradigm & scoping (#1881).
            finalize_sample_ms_protocol(row)

        arrays: list[pa.Array] = []
        for field in SAMPLES_SCHEMA:
            vals = [row[field.name] for row in self._rows]
            arrays.append(pa.array(vals, type=field.type))
        return pa.Table.from_arrays(arrays, schema=SAMPLES_SCHEMA)


# ── Pass 1: Pre-Resolve MHC Catalog Across All Sources ────────────────────────


def _collect_unique_strings(path: Path | None, columns: Sequence[str]) -> set[str]:
    if path is None or not path.is_file():
        return set()
    avail = set(pq.read_schema(path).names)
    read_cols = [c for c in columns if c in avail]
    if not read_cols:
        return set()
    pf = pq.ParquetFile(path)
    out: set[str] = set()
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=read_cols)
        for col_name in read_cols:
            uniq = pc.unique(tbl.column(col_name)).to_pylist()
            for v in uniq:
                s = _clean_str(v)
                if s:
                    out.add(s)
    return out


def _collect_promoted_systemhc_mhc_tokens(systemhc_atlas_path: Path | None) -> set[str]:
    """Collect verified full HLA haplotype tokens for promoted SysteMHC Atlas cohorts (#1827)."""
    if systemhc_atlas_path is None or not systemhc_atlas_path.is_file():
        return set()
    from ..systemhc_atlas import load_systemhc_promoted_cohorts

    cfg = load_systemhc_promoted_cohorts()
    samples_cfg = cfg.get("samples") or {}
    tokens: set[str] = set()
    for spec in samples_cfg.values():
        if not isinstance(spec, Mapping):
            continue
        alleles = [str(a).strip() for a in (spec.get("verified_alleles") or []) if str(a).strip()]
        if alleles:
            tokens.add(";".join(alleles))
            tokens.update(alleles)
    return tokens


def _collect_fallback_cell_line_mhc_tokens(
    bundle_dir: Path | None,
    quantitative_ms_path: Path | None,
) -> set[str]:
    """Collect curated 4-digit fallback tokens for untyped/2-digit/beta-only cell-line samples (#1883)."""
    tokens: set[str] = set()

    def _scan_table(path: Path | None, *, is_qms: bool) -> None:
        if path is None or not path.is_file():
            return
        avail = set(pq.read_schema(path).names)
        if "cell_line_name" not in avail:
            return
        want = [
            c
            for c in (
                "sample_id",
                "cell_line_name",
                "mhc_class",
                "mhc_allele_set",
                "is_monoallelic",
                "mhc_construct",
                "perturbation_target",
                "perturbation_mode",
                "condition_knockout_genes",
                "measured_pool",
            )
            if c in avail
        ]
        df = pq.read_table(path, columns=want).to_pandas()
        if df.empty:
            return
        dedup_cols = [c for c in want if c != "sample_id"]
        if dedup_cols:
            df = df.drop_duplicates(subset=dedup_cols)
        for rec in df.to_dict(orient="records"):
            if is_qms and _is_bulk_or_non_mhc_pool(_clean_str(rec.get("measured_pool"))):
                continue
            cl = _clean_str(rec.get("cell_line_name"))
            if not cl:
                continue
            mcls = _normalize_mhc_class(rec.get("mhc_class"))
            aset = _clean_str(rec.get("mhc_allele_set"))
            is_mono = _is_truthy_flag(rec.get("is_monoallelic")) or (
                _clean_str(rec.get("mhc_construct")).lower()
                in {"mhc_transfectant", "soluble_mhc", "single_chain_trimer"}
            )
            ko = _clean_str(rec.get("condition_knockout_genes"))
            pert_t = _clean_str(rec.get("perturbation_target")) or ko
            pert_m = _clean_str(rec.get("perturbation_mode")) or ("knockout" if ko else "")
            skey = _clean_str(rec.get("sample_id"))
            fb = _fallback_cell_line_mhc_alleles(
                cl,
                mcls,
                aset,
                is_monoallelic=is_mono,
                perturbation_target=pert_t,
                perturbation_mode=pert_m,
                sample_key=skey,
            )
            if fb:
                tokens.add(fb)

    if bundle_dir is not None:
        _scan_table(bundle_dir / "samples.parquet", is_qms=False)
    _scan_table(quantitative_ms_path, is_qms=True)
    return tokens


def _build_mhc_catalog(
    *,
    bundle_dir: Path | None,
    quantitative_ms_path: Path | None,
    processing_assays_path: Path | None,
    tcell_path: Path | None,
    vdjdb_path: Path | None = None,
    systemhc_atlas_path: Path | None = None,
    mhc_catalog: Any | None = None,
) -> tuple[MhcCatalogBuilder, pa.Table]:
    builder = MhcCatalogBuilder(catalog=mhc_catalog)
    tokens: set[str] = set()
    if bundle_dir is not None:
        tokens |= _collect_unique_strings(bundle_dir / "samples.parquet", ("mhc_allele_set",))
        tokens |= _collect_unique_strings(
            bundle_dir / "mhc_ligand_ms_observations.parquet",
            ("mhc_allele_set", "mhc_restriction"),
        )
        tokens |= _collect_unique_strings(
            bundle_dir / "binding.parquet",
            ("mhc_allele_set", "mhc_restriction", "reported_mhc_construct"),
        )
        tokens |= _collect_unique_strings(
            bundle_dir / "other_assays.parquet",
            ("mhc_allele_set", "mhc_restriction"),
        )
    tokens |= _collect_unique_strings(quantitative_ms_path, ("mhc_allele_set",))
    tokens |= _collect_unique_strings(processing_assays_path, ("mhc_allele_set", "mhc_construct"))
    tokens |= _collect_unique_strings(
        tcell_path, ("mhc_allele_set", "mhc_allele", "host_mhc_genotype")
    )
    tokens |= _collect_vdjdb_mhc_tokens(vdjdb_path)
    tokens |= _collect_promoted_systemhc_mhc_tokens(systemhc_atlas_path)
    tokens |= _collect_fallback_cell_line_mhc_tokens(bundle_dir, quantitative_ms_path)

    builder.register_allele_sets(sorted(tokens))
    mhc_table = builder.finalize_table()
    return builder, mhc_table


# ── Unified Expression Dimension Table ────────────────────────────────────────


def _write_expression_table(
    bundle_dir: Path | None,
    out_path: Path,
    *,
    expression_path: Path | None = None,
    stream_expression_sources: bool = False,
    stage_dir: Path | None = None,
    verbose: bool = False,
) -> tuple[int, frozenset[tuple[str, str]], frozenset[str], frozenset[str]]:
    """Stream RNA expression + canonical baseline ``bulk_proteomics`` to zstd ``expression.parquet`` (#1778, #1828).

    Accepts an explicit ``expression_path``, a bundle ``expression.parquet`` or legacy
    ``line_expression.parquet``, or (when ``stream_expression_sources=True`` and no populated
    bundle table is present) streams directly from registered expression sources without requiring
    an intermediate ``line_expression.parquet`` bundle build.
    """
    rna_profiles: set[tuple[str, str]] = set()
    bulk_protein_profiles: set[str] = set()
    seen_sources: set[str] = set()
    src_qtype_map: dict[str, str] = {
        sid: str(meta.get("quantity_type") or "tpm")
        for sid, meta in load_expression_source_metadata().items()
    }
    # Collect unambiguous human gene_name -> ENSG mappings while streaming line_expression.parquet
    # so bulk_protein rows (Bekker-Jensen / CCLE) get ENSG gene_ids hermetically without extra I/O.
    expr_sym_gid: dict[str, str] = {}
    expr_sym_ambig: set[str] = set()
    primary_expr_sym_gid: dict[str, str] = {}
    primary_expr_sym_ambig: set[str] = set()
    _primary_human_sources = frozenset(
        {
            "DepMap_24Q4_gene",
            "DepMap_24Q4_HAP1_gene",
            "GTEx_v8_tissue_median_gene",
            "HPA_v24_tissue_gene",
            "HPA_v24_HEK293_gene",
            "HPA_v24_cell_line_gene",
            "ENCODE_GM12878_polyA_rnaseq",
        }
    )
    total_rows = 0

    writer = pq.ParquetWriter(
        out_path,
        EXPRESSION_SCHEMA,
        compression="zstd",
        use_dictionary=True,
    )
    try:
        le_path: Path | None = None
        if expression_path is not None and expression_path.is_file():
            le_path = expression_path
        elif bundle_dir is not None:
            for cand_name in ("expression.parquet", "line_expression.parquet"):
                cand = bundle_dir / cand_name
                if cand.is_file() and pq.ParquetFile(cand).metadata.num_rows > 0:
                    le_path = cand
                    break
        if le_path is None and stream_expression_sources and stage_dir is not None:
            from ..builder import _build_line_expression_streaming

            streamed_path = stage_dir / "_streamed_expression_sources.parquet"
            _, n_streamed, _, _ = _build_line_expression_streaming(
                verbose=verbose,
                out_path=streamed_path,
            )
            if n_streamed > 0 and streamed_path.is_file():
                le_path = streamed_path

        if le_path is not None and le_path.is_file():
            pf = pq.ParquetFile(le_path)
            avail = set(pf.schema_arrow.names)
            read_cols = [
                c
                for c in (
                    "line_key",
                    "granularity",
                    "backend",
                    "source_id",
                    "gene_id",
                    "gene_name",
                    "transcript_id",
                    "tpm",
                    "log2_tpm",
                )
                if c in avail
            ]
            if read_cols:
                for batch in pf.iter_batches(batch_size=250_000, columns=read_cols):
                    n = batch.num_rows
                    if n == 0:
                        continue
                    col_idx = {name: i for i, name in enumerate(batch.schema.names)}

                    def _b_str(
                        name: str,
                        default: str = "",
                        *,
                        _col_idx: dict[str, int] = col_idx,
                        _n: int = n,
                        _batch: pa.RecordBatch = batch,
                    ) -> pa.Array:
                        idx = _col_idx.get(name)
                        if idx is None:
                            return pa.array([default] * _n, type=pa.string())
                        return pc.fill_null(pc.cast(_batch.column(idx), pa.string()), default)

                    def _b_f32(
                        name: str,
                        *,
                        _col_idx: dict[str, int] = col_idx,
                        _n: int = n,
                        _batch: pa.RecordBatch = batch,
                    ) -> pa.Array:
                        idx = _col_idx.get(name)
                        if idx is None:
                            return pa.nulls(_n, type=pa.float32())
                        return pc.cast(_batch.column(idx), pa.float32(), safe=False)

                    line_keys_arr = _b_str("line_key")
                    backends_arr = _b_str("backend", "depmap_rna")
                    prof_tbl = (
                        pa.table({"k": line_keys_arr, "b": backends_arr})
                        .group_by(["k", "b"])
                        .aggregate([])
                    )
                    for lk, bk in zip(
                        prof_tbl.column("k").to_pylist(),
                        prof_tbl.column("b").to_pylist(),
                        strict=True,
                    ):
                        if lk and bk:
                            rna_profiles.add((str(lk), str(bk)))

                    gran = _b_str("granularity", "gene")
                    is_tx = pc.equal(gran, "transcript")
                    modality = pc.if_else(is_tx, "rna_transcript", "rna_gene")
                    src = _b_str("source_id") if "source_id" in col_idx else backends_arr
                    seen_sources.update(
                        s for s in pc.unique(src).to_pylist() if isinstance(s, str) and s
                    )
                    gids_arr = _b_str("gene_id")
                    gnames_arr = _b_str("gene_name")
                    tpm_arr = _b_f32("tpm")
                    l2_tpm_arr = _b_f32("log2_tpm")
                    # Harvest unique human gene_name -> ENSG mappings from gene-level rows.
                    # Use ^ENSG[0-9] so Gallus gallus ENSGALG... IDs never collide (#1802).
                    is_human_gene = pc.and_(
                        pc.invert(is_tx),
                        pc.and_(
                            pc.match_substring_regex(gids_arr, "^ENSG[0-9]"),
                            pc.greater(pc.utf8_length(gnames_arr), 0),
                        ),
                    )
                    if bool(pc.any(is_human_gene).as_py()):
                        hg_tbl = (
                            pa.table(
                                {
                                    "src": pc.filter(src, is_human_gene),
                                    "gn": pc.filter(gnames_arr, is_human_gene),
                                    "gid": pc.filter(gids_arr, is_human_gene),
                                }
                            )
                            .group_by(["src", "gn", "gid"])
                            .aggregate([])
                        )
                        for src_v, gn_v, gid_v in zip(
                            hg_tbl.column("src").to_pylist(),
                            hg_tbl.column("gn").to_pylist(),
                            hg_tbl.column("gid").to_pylist(),
                            strict=True,
                        ):
                            if (
                                src_v in _primary_human_sources
                                and gn_v not in primary_expr_sym_ambig
                            ):
                                prev_p = primary_expr_sym_gid.get(gn_v)
                                if prev_p is None:
                                    primary_expr_sym_gid[gn_v] = gid_v
                                elif prev_p != gid_v:
                                    primary_expr_sym_ambig.add(gn_v)
                                    primary_expr_sym_gid.pop(gn_v, None)
                            if gn_v in expr_sym_ambig:
                                continue
                            prev = expr_sym_gid.get(gn_v)
                            if prev is None:
                                expr_sym_gid[gn_v] = gid_v
                            elif prev != gid_v:
                                expr_sym_ambig.add(gn_v)
                                expr_sym_gid.pop(gn_v, None)
                    src_vals = src.to_pylist()
                    qtypes_arr = pa.array(
                        [src_qtype_map.get(str(s), "tpm") for s in src_vals],
                        type=pa.string(),
                    )
                    chunk = pa.Table.from_arrays(
                        [
                            line_keys_arr,
                            modality,
                            src,
                            qtypes_arr,
                            gids_arr,
                            gnames_arr,
                            _b_str("transcript_id"),
                            pa.array([""] * n, type=pa.string()),
                            tpm_arr,
                            tpm_arr,
                            l2_tpm_arr,
                            pa.nulls(n, type=pa.float32()),
                            pa.nulls(n, type=pa.float32()),
                        ],
                        schema=EXPRESSION_SCHEMA,
                    )
                    writer.write_table(chunk)
                    total_rows += n

        if bundle_dir is not None:
            bp_path = bundle_dir / "bulk_proteomics.parquet"
            if bp_path.is_file():
                avail = set(pq.read_schema(bp_path).names)
                if "granularity" in avail:
                    read_cols = [
                        c
                        for c in (
                            "granularity",
                            "source",
                            "species",
                            "perturbation",
                            "enrichment",
                            "digestion_enzyme",
                            "n_fractions_in_run",
                            "cell_line_name",
                            "sample_label",
                            "gene_symbol",
                            "uniprot_acc",
                            "log2_intensity",
                            "abundance_log2_normalized",
                        )
                        if c in avail
                    ]
                    bp_tbl = pq.read_table(
                        bp_path,
                        columns=read_cols,
                        filters=[("granularity", "==", "protein")],
                    )
                    if bp_tbl.num_rows > 0:
                        bp_df = bp_tbl.to_pandas()
                        # Keep only unperturbed, unenriched human whole-cell baseline profiles
                        # (excludes TiO2 phosphoproteomics, non-human, and perturbed arms).
                        keep_mask = pd.Series(True, index=bp_df.index)
                        if "species" in bp_df.columns:
                            sp_s = bp_df["species"].astype("string").fillna("").str.strip()
                            keep_mask &= sp_s.eq("") | sp_s.map(_is_human_species)
                        if "perturbation" in bp_df.columns:
                            p_s = bp_df["perturbation"].astype("string").fillna("").str.strip()
                            keep_mask &= ~p_s.map(_is_active_perturbation)
                        if "enrichment" in bp_df.columns:
                            e_s = (
                                bp_df["enrichment"]
                                .astype("string")
                                .fillna("")
                                .str.strip()
                                .str.lower()
                            )
                            keep_mask &= e_s.isin(["", "none", "unmodified", "whole_cell"])
                        bp_df = bp_df.loc[keep_mask].copy()
                        if not bp_df.empty:
                            cl_s = (
                                bp_df["cell_line_name"].astype("string").fillna("").str.strip()
                                if "cell_line_name" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            sl_s = (
                                bp_df["sample_label"].astype("string").fillna("").str.strip()
                                if "sample_label" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            raw_prof = cl_s.where(cl_s != "", sl_s)
                            canon_map = {
                                raw: (resolve_line_key(raw) or raw) if raw else ""
                                for raw in raw_prof.unique().tolist()
                            }
                            bp_df["_prof"] = raw_prof.map(canon_map).astype(str)
                            bp_df["_src"] = (
                                bp_df["source"].astype("string").fillna("").str.strip()
                                if "source" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            bp_df["_acc"] = (
                                bp_df["uniprot_acc"].astype("string").fillna("").str.strip()
                                if "uniprot_acc" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            bp_df["_gene"] = (
                                bp_df["gene_symbol"].astype("string").fillna("").str.strip()
                                if "gene_symbol" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            bp_df["_enz"] = (
                                bp_df["digestion_enzyme"].astype("string").fillna("").str.strip()
                                if "digestion_enzyme" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            bp_df["_nfrac"] = (
                                bp_df["n_fractions_in_run"].astype("string").fillna("").str.strip()
                                if "n_fractions_in_run" in bp_df.columns
                                else pd.Series("", index=bp_df.index, dtype="string")
                            )
                            # CCLE reports normalized log2 abundance. Do not mix this scale
                            # with log2 intensity during aggregation or in the intensity column.
                            for column in ("log2_intensity", "abundance_log2_normalized"):
                                bp_df[column] = pd.to_numeric(
                                    bp_df.get(column, np.nan), errors="coerce"
                                )
                            intensities = bp_df["log2_intensity"]
                            normalized = bp_df["abundance_log2_normalized"]
                            bp_df["_quantity"] = np.where(
                                intensities.notna(),
                                "protein_log2_intensity",
                                "protein_abundance_log2_normalized",
                            )
                            bp_df["_l2"] = intensities.fillna(normalized)
                            bp_df = bp_df.loc[np.isfinite(bp_df["_l2"])].copy()
                            if bp_df.empty:
                                raise ValueError(
                                    "Bulk protein profiles have no finite abundance values"
                                )
                            # When a (source, profile) contains multiple protease / fractionation
                            # runs (e.g. Bekker-Jensen HeLa Trypsin 14/39/46/70f + LysC/GluC/Chymo),
                            # select the single deepest Trypsin arm so each profile is 1:1 per protein.
                            chosen_parts: list[pd.DataFrame] = []
                            for (_src, _prof), grp in bp_df.groupby(["_src", "_prof"], sort=False):
                                runs = grp.groupby(["_enz", "_nfrac"], sort=False)
                                if runs.ngroups > 1:
                                    scored: list[tuple[int, int, str, str, pd.DataFrame]] = []
                                    for (enz, nfrac), rgrp in runs:
                                        is_tryp = 1 if (not enz or "trypsin" in enz.lower()) else 0
                                        n_uniq = int(
                                            rgrp.drop_duplicates(["_acc", "_gene"]).shape[0]
                                        )
                                        scored.append((is_tryp, n_uniq, str(enz), str(nfrac), rgrp))
                                    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                                    grp = scored[0][4]
                                chosen_parts.append(grp)
                            bp_sel = pd.concat(chosen_parts, ignore_index=True)
                            # Deduplicate any remaining ties on (profile, source, accession, gene).
                            if bp_sel.groupby(["_prof", "_src"])["_quantity"].nunique().gt(1).any():
                                raise ValueError(
                                    "Mixed protein abundance scales in a single source profile"
                                )
                            if bp_sel.duplicated(["_prof", "_src", "_acc", "_gene"]).any():
                                bp_sel = bp_sel.groupby(
                                    ["_prof", "_src", "_acc", "_gene", "_quantity"],
                                    as_index=False,
                                    sort=False,
                                ).agg({"_l2": "median"})
                            # Backfill unambiguous human ENSG gene_id from streamed RNA symbols
                            # + packaged _gene_name_map() so Presto can join bulk_protein by gene_id.
                            sym_counts: dict[str, int] = {}
                            pkg_sym_to_gid: dict[str, str] = {}
                            from ..line_expression import _gene_name_map

                            for ensg, sym in _gene_name_map().items():
                                if sym:
                                    sym_counts[sym] = sym_counts.get(sym, 0) + 1
                                    pkg_sym_to_gid[sym] = ensg
                            sym_to_gid = dict(primary_expr_sym_gid)
                            for s, g in expr_sym_gid.items():
                                sym_to_gid.setdefault(s, g)
                            for s, g in pkg_sym_to_gid.items():
                                if sym_counts.get(s) == 1 and s not in expr_sym_ambig:
                                    sym_to_gid.setdefault(s, g)
                            gids = [sym_to_gid.get(s, "") for s in bp_sel["_gene"].tolist()]
                            bulk_protein_profiles.update(
                                p for p in bp_sel["_prof"].unique().tolist() if p
                            )
                            seen_sources.update(s for s in bp_sel["_src"].unique().tolist() if s)
                            n = len(bp_sel)
                            l2_pa = pa.array(
                                bp_sel["_l2"].to_numpy(dtype=np.float32),
                                type=pa.float32(),
                            )
                            chunk = pa.Table.from_arrays(
                                [
                                    pa.array(bp_sel["_prof"].tolist(), type=pa.string()),
                                    pa.array(["bulk_protein"] * n, type=pa.string()),
                                    pa.array(bp_sel["_src"].tolist(), type=pa.string()),
                                    pa.array(bp_sel["_quantity"], type=pa.string()),
                                    pa.array(gids, type=pa.string()),
                                    pa.array(bp_sel["_gene"].tolist(), type=pa.string()),
                                    pa.array([""] * n, type=pa.string()),
                                    pa.array(bp_sel["_acc"].tolist(), type=pa.string()),
                                    l2_pa,
                                    pa.nulls(n, type=pa.float32()),
                                    pa.nulls(n, type=pa.float32()),
                                    pa.array(
                                        bp_sel["_l2"].where(
                                            bp_sel["_quantity"].eq("protein_log2_intensity")
                                        ),
                                        type=pa.float32(),
                                        from_pandas=True,
                                    ),
                                    pa.nulls(n, type=pa.float32()),
                                ],
                                schema=EXPRESSION_SCHEMA,
                            )
                            writer.write_table(chunk)
                            total_rows += n
    finally:
        writer.close()

    if total_rows == 0:
        pq.write_table(empty_table("expression.parquet"), out_path, compression="zstd")
    return (
        total_rows,
        frozenset(rna_profiles),
        frozenset(bulk_protein_profiles),
        frozenset(seen_sources),
    )


def _build_expression_table(
    bundle_dir: Path | None,
) -> tuple[pa.Table, frozenset[tuple[str, str]], frozenset[str]]:
    """In-memory wrapper around :func:`_write_expression_table` for small/unit fixtures."""
    with tempfile.TemporaryDirectory(prefix="hitlist-expr-") as td:
        out_path = Path(td) / "expression.parquet"
        _, rna_profs, bulk_profs, _ = _write_expression_table(bundle_dir, out_path)
        return pq.read_table(out_path), rna_profs, bulk_profs


# ── Unified Content-Deduplicated Proteome Builder ─────────────────────────────


def _collect_default_proteome_sources(
    *,
    bundle_dir: Path | None,
    processing_assays_path: Path | None,
    ensembl_releases: Sequence[int],
) -> list[ProteomeSourceSpec]:
    sources: list[ProteomeSourceSpec] = []

    # 1. Installed pyensembl releases for registered Ensembl species (priority 0:
    #    richest gene_id / gene_name / biotype / transcript_id metadata).
    #    Deduplicate by canonical (norm_sp, rel) so species aliases like "Rattus sp."
    #    never duplicate Ensembl 112 proteomes (#1778).
    ensembl_species_covered: set[str] = set()
    seen_ensembl_specs: set[tuple[str, int]] = set()
    if ensembl_releases:
        try:
            from pyensembl import EnsemblRelease

            for sp_name, info in sorted(_downloads.SPECIES_PROTEOMES.items()):
                if info.get("kind") != "ensembl":
                    continue
                ens_sp = str(info.get("species") or "")
                if not ens_sp:
                    continue
                norm_sp = _normalize_species_token(sp_name)
                for rel_idx, rel in enumerate(ensembl_releases):
                    spec_key = (norm_sp, int(rel))
                    if spec_key in seen_ensembl_specs:
                        continue
                    try:
                        data = EnsemblRelease(release=int(rel), species=ens_sp)
                        if data.required_local_files_exist():
                            seen_ensembl_specs.add(spec_key)
                            sources.append(
                                ProteomeSourceSpec(
                                    release_tag=f"ensembl_{int(rel)}",
                                    species=norm_sp,
                                    kind="ensembl",
                                    ensembl_release=int(rel),
                                    ensembl_species=ens_sp,
                                    is_default_background=(rel_idx == 0),
                                    priority=rel_idx,
                                )
                            )
                            ensembl_species_covered.add(norm_sp)
                    except Exception:
                        continue

            # 1b. Supplementary local Ensembl all-translated biotypes (incl. NMD / retained-intron
            #     / IG / TR / alt-haplotype HLA, plus historical GRCh37 Ensembl 75 & newer Ensembl
            #     115 for human when locally cached) with is_default_background=False so canonical
            #     negative sampling stays strictly on Ensembl 112 protein-coding (#1778).
            supp_human_releases = [int(r) for r in ensembl_releases] + [
                r for r in (75, 115) if r not in {int(x) for x in ensembl_releases}
            ]
            supp_all_translated_targets: tuple[tuple[str, str, list[int]], ...] = (
                ("Homo sapiens", "human", supp_human_releases),
                ("Mus musculus", "mouse", [int(r) for r in ensembl_releases]),
                ("Rattus norvegicus", "rat", [int(r) for r in ensembl_releases]),
            )
            for norm_sp, ens_sp, rel_list in supp_all_translated_targets:
                for s_idx, rel in enumerate(rel_list):
                    try:
                        data = EnsemblRelease(release=rel, species=ens_sp)
                        if data.required_local_files_exist():
                            sources.append(
                                ProteomeSourceSpec(
                                    release_tag=f"ensembl_{rel}_all_translated",
                                    species=norm_sp,
                                    kind="ensembl",
                                    ensembl_release=rel,
                                    ensembl_species=ens_sp,
                                    is_default_background=False,
                                    priority=6 + s_idx,
                                    include_all_translated=True,
                                )
                            )
                    except Exception:
                        continue
        except ImportError:
            pass

        # 1c. Cached vertebrate UniProt FASTA proteomes in ~/.hitlist/proteomes/ (rescues
        #     non-Ensembl MS host species like Canis lupus, Bos taurus, Sus scrofa, Gallus
        #     gallus, Sarcophilus harrisii, Equus caballus, Macaca mulatta) + supplementary
        #     human IPD-IMGT/HLA (hla_prot.fasta) & UniProt human FASTAs (#1778).
        root_dir = _downloads.data_dir()
        prot_dir = root_dir / "proteomes"
        vertebrate_hosts = (
            "Anas platyrhynchos",
            "Bos taurus",
            "Callithrix jacchus",
            "Canis lupus",
            "Capra hircus",
            "Carassius auratus",
            "Cavia porcellus",
            "Danio rerio",
            "Equus caballus",
            "Felis catus",
            "Gallus gallus",
            "Macaca mulatta",
            "Oryctolagus cuniculus",
            "Ovis aries",
            "Pan troglodytes",
            "Pteropus alecto",
            "Sarcophilus harrisii",
            "Sus scrofa",
            "Xenopus laevis",
        )
        if prot_dir.is_dir():
            for sp_name in vertebrate_hosts:
                norm_sp = _normalize_species_token(sp_name)
                cand = prot_dir / f"{sp_name.lower().replace(' ', '_')}.fasta"
                if cand.is_file():
                    sources.append(
                        ProteomeSourceSpec(
                            release_tag=f"uniprot_{sp_name.lower().replace(' ', '_')}",
                            species=norm_sp,
                            kind="fasta",
                            path=cand,
                            is_default_background=(norm_sp not in ensembl_species_covered),
                            priority=5,
                        )
                    )
        hla_fasta = root_dir / "hla_prot.fasta"
        if hla_fasta.is_file():
            sources.append(
                ProteomeSourceSpec(
                    release_tag="ipd_imgt_hla",
                    species="Homo sapiens",
                    kind="fasta",
                    path=hla_fasta,
                    is_default_background=False,
                    priority=15,
                )
            )
        uniprot_human_dir = root_dir / "uniprot" / "human"
        if uniprot_human_dir.is_dir():
            up_fastas = sorted(uniprot_human_dir.glob("*/uniprot-human-*.fasta"))
            if up_fastas:
                sources.append(
                    ProteomeSourceSpec(
                        release_tag=f"uniprot_human_{up_fastas[-1].parent.name}",
                        species="Homo sapiens",
                        kind="fasta",
                        path=up_fastas[-1],
                        is_default_background=False,
                        priority=12,
                    )
                )
        for asset_key, sp_label in (
            ("uniprot_human_reference", "Homo sapiens"),
            ("uniprot_mouse_reference", "Mus musculus"),
            ("uniprot_rat_reference", "Rattus norvegicus"),
        ):
            up_ref = _registered_asset_path(asset_key)
            if up_ref is not None and up_ref.is_file():
                sources.append(
                    ProteomeSourceSpec(
                        release_tag=asset_key,
                        species=sp_label,
                        kind="fasta",
                        path=up_ref,
                        is_default_background=False,
                        priority=11,
                    )
                )

    # 2. Bundle host_protein_sequences.parquet (covers all 392 mapped host + pathogen species).
    if bundle_dir is not None:
        hps_path = bundle_dir / "host_protein_sequences.parquet"
        if hps_path.is_file():
            hps_tbl = pq.read_table(hps_path, columns=["proteome_id", "protein_id", "sequence"])
            by_species: dict[str, list[ProteinRecord]] = defaultdict(list)
            for pid_sp, acc, seq in zip(
                hps_tbl.column("proteome_id").to_pylist(),
                hps_tbl.column("protein_id").to_pylist(),
                hps_tbl.column("sequence").to_pylist(),
                strict=True,
            ):
                sp_norm = _normalize_species_token(pid_sp)
                seq_s = _clean_str(seq).upper().rstrip("*")
                if not sp_norm or not seq_s:
                    continue
                by_species[sp_norm].append(
                    ProteinRecord(
                        accession=_clean_str(acc),
                        sequence=seq_s,
                        is_canonical_transcript=True,
                    )
                )
            for sp_norm, recs in sorted(by_species.items()):
                sources.append(
                    ProteomeSourceSpec(
                        release_tag="hitlist_bundle_proteome",
                        species=sp_norm,
                        kind="records",
                        records=tuple(recs),
                        is_default_background=(sp_norm not in ensembl_species_covered),
                        priority=10,
                    )
                )

    # 3. Recombinant / synthetic substrate sequences from processing_assays.parquet
    #    (is_default_background=False so endogenous negative sampling stays clean).
    if processing_assays_path is not None and processing_assays_path.is_file():
        avail = set(pq.read_schema(processing_assays_path).names)
        if "substrate_sequence" in avail:
            read_cols = [
                c
                for c in (
                    "substrate_sequence",
                    "substrate_uniprot",
                    "substrate_id",
                    "source_organism",
                    "organism_name",
                    "mhc_species",
                )
                if c in avail
            ]
            sub_tbl = pq.read_table(processing_assays_path, columns=read_cols)
            by_sp_sub: dict[str, dict[str, ProteinRecord]] = defaultdict(dict)
            seqs = sub_tbl.column("substrate_sequence").to_pylist()
            ups = (
                sub_tbl.column("substrate_uniprot").to_pylist()
                if "substrate_uniprot" in read_cols
                else [""] * sub_tbl.num_rows
            )
            sids = (
                sub_tbl.column("substrate_id").to_pylist()
                if "substrate_id" in read_cols
                else [""] * sub_tbl.num_rows
            )
            sorgs = (
                sub_tbl.column("source_organism").to_pylist()
                if "source_organism" in read_cols
                else [""] * sub_tbl.num_rows
            )
            orgs = (
                sub_tbl.column("organism_name").to_pylist()
                if "organism_name" in read_cols
                else [""] * sub_tbl.num_rows
            )
            msps = (
                sub_tbl.column("mhc_species").to_pylist()
                if "mhc_species" in read_cols
                else [""] * sub_tbl.num_rows
            )
            for seq_r, up_r, sid_r, sorg_r, org_r, msp_r in zip(
                seqs, ups, sids, sorgs, orgs, msps, strict=True
            ):
                seq_s = _clean_str(seq_r).upper().rstrip("*")
                if not seq_s:
                    continue
                sp = (
                    _normalize_species_token(sorg_r)
                    or _normalize_species_token(org_r)
                    or _normalize_species_token(msp_r)
                    or "substrate"
                )
                if _is_unidentified_organism(sp):
                    sp = (
                        _normalize_species_token(msp_r)
                        or _normalize_species_token(org_r)
                        or "substrate"
                    )
                if seq_s not in by_sp_sub[sp]:
                    acc = _clean_str(up_r) or _clean_str(sid_r) or f"substrate:{len(by_sp_sub[sp])}"
                    by_sp_sub[sp][seq_s] = ProteinRecord(accession=acc, sequence=seq_s)
            for sp, seq_map in sorted(by_sp_sub.items()):
                sources.append(
                    ProteomeSourceSpec(
                        release_tag="processing_assay_substrate",
                        species=sp,
                        kind="records",
                        records=tuple(seq_map.values()),
                        is_default_background=False,
                        priority=20,
                    )
                )

    return sources


# ── Modality Streamers & Builders ─────────────────────────────────────────────


def _record_peptide_species(
    peptides_by_species: dict[str, set[str]],
    peptide: str,
    raw_source_org: str,
    sample_row: Mapping[str, Any],
) -> None:
    """Register ``peptide`` under its resolved source species, fixing the ``unidentified`` bug (#1740)."""
    if len(peptide) < 7:
        return
    sp = _normalize_species_token(raw_source_org) if raw_source_org else ""
    if _is_unidentified_organism(sp):
        for fallback_key in ("species_antigen", "species_mhc", "species_apc"):
            cand = str(sample_row.get(fallback_key) or "")
            if cand and not _is_unidentified_organism(cand):
                sp = cand
                break
    if sp and not _is_unidentified_organism(sp):
        peptides_by_species[sp].add(peptide)


def _stream_bundle_mhc_ms(
    *,
    ms_path: Path,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    non_peptidic_filtered: dict[str, int] | None = None,
) -> int:
    """Stream linear-peptide rows of ``mhc_ligand_ms_observations.parquet`` into ``mhc_ms_peptides``."""
    if not ms_path.is_file():
        return 0
    pf = pq.ParquetFile(ms_path)
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "sample_id",
            "peptide",
            "peptide_modifications",
            "peptide_modifications_raw",
            "ligand_type",
            "epitope_object_type_raw",
            "mhc_allele_set",
            "mhc_restriction",
            "mhc_class",
            "mhc_species",
            "source_organism",
            "pmid",
            "reference_iri",
            "reference_year",
            "source",
            "provenance_id",
            "assay_iri",
            "qualitative_measurement",
            "ms_confidence_tier",
            "ms_id_evidence",
            "is_predicted_restriction",
            "is_potential_contaminant",
            "ms_psm_count",
            "ms_qvalue",
            "ms_pep",
            "cell_line_name",
            "source_tissue",
            "disease",
        )
        if c in avail
    ]
    untyped_restrictions: dict[int, str] = {}
    n_emitted = 0
    allele_cache: dict[str, tuple[list[int], str, str]] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want).to_pandas()
        n = len(df)
        if n == 0:
            continue

        raw_sids = (
            df["sample_id"].astype("string").fillna("").tolist()
            if "sample_id" in df.columns
            else [""] * n
        )
        raw_peps = df["peptide"].astype("string").fillna("").tolist()
        mods = (
            df["peptide_modifications"].astype("string").fillna("").tolist()
            if "peptide_modifications" in df.columns
            else (
                df["peptide_modifications_raw"].astype("string").fillna("").tolist()
                if "peptide_modifications_raw" in df.columns
                else [""] * n
            )
        )
        ltypes = _df_str_col(df, "ligand_type")
        otypes = _df_str_col(df, "epitope_object_type_raw")
        asets = (
            df["mhc_allele_set"].astype("string").fillna("").str.strip().tolist()
            if "mhc_allele_set" in df.columns
            else [""] * n
        )
        mrests = (
            df["mhc_restriction"].astype("string").fillna("").str.strip().tolist()
            if "mhc_restriction" in df.columns
            else [""] * n
        )
        mclss = (
            df["mhc_class"].astype("string").fillna("").tolist()
            if "mhc_class" in df.columns
            else [""] * n
        )
        msps = (
            df["mhc_species"].astype("string").fillna("").tolist()
            if "mhc_species" in df.columns
            else [""] * n
        )
        sorgs = (
            df["source_organism"].astype("string").fillna("").tolist()
            if "source_organism" in df.columns
            else [""] * n
        )
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        years = (
            [_opt_int(v) for v in df["reference_year"].tolist()]
            if "reference_year" in df.columns
            else [None] * n
        )
        srcs = (
            df["source"].astype("string").fillna("iedb").tolist()
            if "source" in df.columns
            else ["iedb"] * n
        )
        provs = (
            df["provenance_id"].astype("string").fillna("").tolist()
            if "provenance_id" in df.columns
            else [""] * n
        )
        iris = (
            df["assay_iri"].astype("string").fillna("").tolist()
            if "assay_iri" in df.columns
            else [""] * n
        )
        quals = (
            df["qualitative_measurement"].astype("string").fillna("").tolist()
            if "qualitative_measurement" in df.columns
            else [""] * n
        )
        tiers = (
            df["ms_confidence_tier"].astype("string").fillna("").tolist()
            if "ms_confidence_tier" in df.columns
            else [""] * n
        )
        ms_id_evs = (
            df["ms_id_evidence"].astype("string").fillna("").tolist()
            if "ms_id_evidence" in df.columns
            else [""] * n
        )
        pred_flags = (
            df["is_predicted_restriction"].fillna(False).astype(bool).tolist()
            if "is_predicted_restriction" in df.columns
            else [False] * n
        )
        contam_flags = (
            df["is_potential_contaminant"].fillna(False).astype(bool).tolist()
            if "is_potential_contaminant" in df.columns
            else [False] * n
        )
        psms = (
            [_opt_int(v) for v in df["ms_psm_count"].tolist()]
            if "ms_psm_count" in df.columns
            else [None] * n
        )
        qvals = (
            [_opt_float(v) for v in df["ms_qvalue"].tolist()]
            if "ms_qvalue" in df.columns
            else [None] * n
        )
        pep_scores = (
            [_opt_float(v) for v in df["ms_pep"].tolist()] if "ms_pep" in df.columns else [None] * n
        )
        clines = (
            df["cell_line_name"].astype("string").fillna("").tolist()
            if "cell_line_name" in df.columns
            else [""] * n
        )
        tissues = (
            df["source_tissue"].astype("string").fillna("").tolist()
            if "source_tissue" in df.columns
            else [""] * n
        )
        diseases = (
            df["disease"].astype("string").fillna("").tolist()
            if "disease" in df.columns
            else [""] * n
        )

        sample_ids: list[int] = []
        peps_out: list[str] = []
        proformas: list[str] = []
        row_mhc_ids: list[list[int] | None] = []
        src_rec_ids: list[str] = []
        detected_col: list[bool] = []
        pred_flags_out: list[bool] = []
        contam_flags_out: list[bool] = []
        id_ev_col: list[str] = []
        tiers_out: list[str] = []
        psms_out: list[int | None] = []
        qvals_out: list[float | None] = []
        pep_scores_out: list[float | None] = []
        ev_cache: dict[str, str] = {}

        for i in range(n):
            if _is_excluded_ligand_type(ltypes[i], otypes[i]):
                if non_peptidic_filtered is not None:
                    non_peptidic_filtered["mhc_ms"] = non_peptidic_filtered.get("mhc_ms", 0) + 1
                continue
            pep, mod_val = _strip_raw_iedb_peptide(raw_peps[i], mods[i])
            if not pep or _MALFORMED_PEPTIDE_RE.search(pep):
                if non_peptidic_filtered is not None:
                    non_peptidic_filtered["malformed_peptide"] = (
                        non_peptidic_filtered.get("malformed_peptide", 0) + 1
                    )
                continue
            raw_sid = raw_sids[i]
            sid = samples.bundle_ms_sid_map.get(raw_sid)
            aset_tok = asets[i] or mrests[i]
            res = allele_cache.get(aset_tok)
            if res is None:
                res = mhc_builder.resolve_allele_set(aset_tok, is_untyped_modality=True)
                allele_cache[aset_tok] = res
            mids, res_stat, cat_cls = res

            if sid is None:
                pm = pmids[i]
                yr = years[i] or (pmid_to_year.get(pm) if pm is not None else None)
                sp_mhc = _normalize_species_token(msps[i])
                fb_key = f"ms_fallback:{srcs[i]}:{pm or 'nopmid'}:{raw_sid or aset_tok}"
                fb_prof, fb_tier, fb_backend = samples.resolve_expression(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or raw_sid,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    pmid=pm,
                )
                fb_bulk_prof = samples.resolve_bulk_protein_profile(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or raw_sid,
                    cell_line_name=clines[i],
                    expression_profile_id=fb_prof,
                )
                fb_alk, fb_red, fb_timing = _resolve_curated_ms_chemistry(pm, "unknown")
                sid = samples.get_or_add(
                    fb_key,
                    study_id=f"pmid:{pm}" if pm is not None else fb_key,
                    dataset_id=srcs[i] or "iedb_ms",
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_mhc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_mhc,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    disease=diseases[i],
                    expression_profile_id=fb_prof,
                    expression_match_tier=fb_tier,
                    expression_backend=fb_backend,
                    bulk_protein_profile_id=fb_bulk_prof,
                    mhc_ids=mids,
                    mhc_class=cat_cls or _normalize_mhc_class(mclss[i]),
                    mhc_resolution_status=res_stat,
                    has_predicted_restriction=bool(pred_flags[i]),
                    mhc_allele_set_completeness="complete" if mids else "untyped",
                    mhc_typing_resolution=(
                        "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                    ),
                    processing_pathway="endogenous_mhc_presentation",
                    ms_scope="mhc_elution",
                    ms_alkylation_state=fb_alk,
                    ms_reduction_reagent=fb_red,
                    ms_alkylation_timing=fb_timing,
                    assay_preparation="cellular",
                    assay_mechanism="mass_spectrometry",
                    assay_detector="lc_ms_ms",
                    delivery_mode="endogenous",
                )
            sample_row = samples.row(sid)
            sample_ids.append(sid)
            peps_out.append(pep)
            # Keep sample identity stable when the observation source reports
            # several serotypes under one untyped host (e.g. PMID 26154972).
            if (
                sample_row["is_monoallelic"]
                and not sample_row["mhc_ids"]
                and aset_tok
                and untyped_restrictions.setdefault(sid, aset_tok) != aset_tok
            ):
                sample_row["is_monoallelic"] = False
            # A reported restriction outside a declared complete set makes the
            # set incomplete. A prediction alone cannot change a genotype.
            if (
                mids
                and not pred_flags[i]
                and sample_row["mhc_ids"]
                and sample_row["mhc_allele_set_completeness"] == "complete"
                and any(mid not in sample_row["mhc_ids"] for mid in mids)
            ):
                sample_row["mhc_allele_set_completeness"] = "partial_subset"
                sample_row["is_monoallelic"] = False
            # Inherit samples.mhc_ids (null override) when identical; emit explicit override when differing.
            if mids == sample_row["mhc_ids"] or not mids:
                row_mhc_ids.append(None)
            else:
                row_mhc_ids.append(mids)

            pf_val = _resolve_proforma_cached(pep, mod_val, ptm_cache)
            proformas.append(pf_val)
            samples.record_mhc_ms_obs(sid, pf_val)
            src_rec_ids.append(provs[i] or iris[i] or f"ms:{n_emitted + i}")
            detected_col.append(quals[i].strip().lower() != "negative")
            pred_flags_out.append(pred_flags[i])
            contam_flags_out.append(contam_flags[i])
            tiers_out.append(tiers[i])
            psms_out.append(psms[i])
            qvals_out.append(qvals[i])
            pep_scores_out.append(pep_scores[i])
            raw_ev = ms_id_evs[i]
            norm_ev = ev_cache.get(raw_ev)
            if norm_ev is None:
                norm_ev = normalize_ms_id_evidence(raw_ev)
                ev_cache[raw_ev] = norm_ev
            id_ev_col.append(norm_ev)
            _record_peptide_species(peptides_by_species, pep, sorgs[i], sample_row)

        m = len(peps_out)
        if m == 0:
            del df
            continue
        ov_flags = overlap_index.flags_for_list(peps_out)
        obs_ids = [next(obs_counter) for _ in range(m)]
        tbl = pa.Table.from_arrays(
            [
                pa.array(obs_ids, type=pa.int64()),
                pa.array(sample_ids, type=pa.int32()),
                pa.array(peps_out, type=pa.string()),
                pa.array(proformas, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array(row_mhc_ids, type=pa.list_(pa.int32())),
                pa.array(src_rec_ids, type=pa.string()),
                pa.array(ov_flags, type=pa.list_(pa.string())),
                pa.array([True] * m, type=pa.bool_()),
                pa.array(detected_col, type=pa.bool_()),
                pa.array(pred_flags_out, type=pa.bool_()),
                pa.array(contam_flags_out, type=pa.bool_()),
                pa.array(id_ev_col, type=pa.string()),
                pa.array(tiers_out, type=pa.string()),
                pa.array(psms_out, type=pa.int32()),
                pa.array(qvals_out, type=pa.float32()),
                pa.array(pep_scores_out, type=pa.float32()),
                pa.nulls(m, type=pa.int16()),
                pa.nulls(m, type=pa.int16()),
                pa.nulls(m, type=pa.float64()),
                pa.array([""] * m, type=pa.string()),
                pa.array([False] * m, type=pa.bool_()),
                pa.nulls(m, type=pa.float64()),
                pa.array([""] * m, type=pa.string()),
                pa.nulls(m, type=pa.int8()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.array([""] * m, type=pa.string()),
                pa.array(["mhc_elution"] * m, type=pa.string()),
                pa.array(["admitted"] * m, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
            ],
            schema=MS_PEPTIDES_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += m
        del df, tbl
    return n_emitted


_PLAIN_CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def _stream_bundle_other_assays(
    *,
    other_path: Path,
    mhc_ms_writer: _FactParquetWriter,
    pmhc_writer: _FactParquetWriter,
    receptor_writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    non_peptidic_filtered: dict[str, int] | None = None,
) -> dict[str, int]:
    """Migrate non-SysteMHC IEDB/CEDAR rows from ``other_assays.parquet`` into release fact tables (#1827).

    Routes:
    - Measured negative MS ligand presentations (``assay_modality="ms"``, ``ms_outcome_status="negative"``)
      -> ``mhc_ms_peptides.parquet`` with ``detected=False`` and ``ms_id_evidence="unobserved"``.
    - 3D pMHC crystal/cryo-EM structures (``assay_modality="structural"``)
      -> ``pmhc_assays.parquet`` with ``endpoint="pmhc_structure"``.
    - Non-MS cellular ligand elutions (Edman degradation, coelution)
      -> ``pmhc_assays.parquet`` with ``endpoint="non_ms_ligand_elution"``.
    - Non-MS T-cell recognition ligand presentation rows
      -> ``receptor_assays.parquet`` with ``endpoint="other_cellular_tcell"``.

    Legacy ``source="systemhc_atlas"`` rows are skipped here; curated non-IEDB SysteMHC cohorts
    with verified full HLA haplotypes stream separately via :func:`_stream_promoted_systemhc_atlas`.
    """
    counts = {"ms_negative": 0, "structural": 0, "non_ms_ligand": 0, "receptor": 0}
    if not other_path.is_file():
        return counts
    pf = pq.ParquetFile(other_path)
    if pf.metadata.num_rows == 0:
        return counts
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "peptide",
            "peptide_modifications",
            "mhc_allele_set",
            "mhc_restriction",
            "mhc_class",
            "mhc_species",
            "source_organism",
            "pmid",
            "reference_iri",
            "reference_year",
            "source",
            "provenance_id",
            "assay_iri",
            "assay_modality",
            "assay_method",
            "ligand_type",
            "epitope_object_type_raw",
            "qualitative_measurement",
            "ms_outcome_status",
            "is_predicted_restriction",
            "pdb_id",
            "cell_line_name",
            "source_tissue",
            "disease",
        )
        if c in avail
    ]
    if "peptide" not in want or "assay_modality" not in want:
        return counts

    acq_pmids: Mapping[int, Any] = {}
    try:
        acq_pmids = (load_ms_acquisition() or {}).get("pmids") or {}
    except Exception:
        acq_pmids = {}

    allele_cache: dict[str, tuple[list[int], str, str]] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want).to_pandas()
        n = len(df)
        if n == 0:
            continue

        srcs = _df_str_col(df, "source")
        raw_peps = _df_str_col(df, "peptide")
        mods = _df_str_col(df, "peptide_modifications")
        ltypes = _df_str_col(df, "ligand_type")
        otypes = _df_str_col(df, "epitope_object_type_raw")
        peps: list[str] = []
        mods_clean: list[str] = []
        for rp, rm in zip(raw_peps, mods, strict=True):
            cp, cm = _strip_raw_iedb_peptide(rp, rm)
            peps.append(cp)
            mods_clean.append(cm)
        asets = _df_str_col(df, "mhc_allele_set")
        mrests = _df_str_col(df, "mhc_restriction")
        mclss = _df_str_col(df, "mhc_class")
        msps = _df_str_col(df, "mhc_species")
        sorgs = _df_str_col(df, "source_organism")
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        ref_iris = _df_str_col(df, "reference_iri")
        years = (
            [_opt_int(v) for v in df["reference_year"].tolist()]
            if "reference_year" in df.columns
            else [None] * n
        )
        provs = _df_str_col(df, "provenance_id")
        iris = _df_str_col(df, "assay_iri")
        modalities = [m.strip().lower() for m in _df_str_col(df, "assay_modality")]
        methods = _df_str_col(df, "assay_method")
        quals = [q.strip().lower() for q in _df_str_col(df, "qualitative_measurement")]
        ms_stats = [s.strip().lower() for s in _df_str_col(df, "ms_outcome_status")]
        pred_flags = (
            df["is_predicted_restriction"].fillna(False).astype(bool).tolist()
            if "is_predicted_restriction" in df.columns
            else [False] * n
        )
        pdbs = _df_str_col(df, "pdb_id")
        clines = _df_str_col(df, "cell_line_name")
        tissues = _df_str_col(df, "source_tissue")
        diseases = _df_str_col(df, "disease")

        ov_flags = overlap_index.flags_for_list(peps)

        ms_buf: dict[str, list[Any]] = {
            "obs_id": [],
            "sample_id": [],
            "peptide": [],
            "peptide_proforma": [],
            "mhc_ids": [],
            "source_record_id": [],
            "training_set_overlap": [],
            "is_predicted_restriction": [],
        }
        pmhc_buf: dict[str, list[Any]] = {
            "obs_id": [],
            "sample_id": [],
            "peptide": [],
            "peptide_proforma": [],
            "mhc_ids": [],
            "source_record_id": [],
            "training_set_overlap": [],
            "endpoint": [],
            "value": [],
            "source_category": [],
            "source_reference_id": [],
        }
        rec_buf: dict[str, list[Any]] = {
            "obs_id": [],
            "sample_id": [],
            "peptide": [],
            "peptide_proforma": [],
            "mhc_ids": [],
            "source_record_id": [],
            "training_set_overlap": [],
            "receptor_family": [],
            "coreceptor": [],
            "antigen_origin": [],
            "value": [],
        }

        for i in range(n):
            src = (srcs[i] or "iedb").strip().lower()
            if src == "systemhc_atlas":
                continue
            if _is_excluded_ligand_type(ltypes[i], otypes[i]):
                if non_peptidic_filtered is not None:
                    non_peptidic_filtered["other_assays"] = (
                        non_peptidic_filtered.get("other_assays", 0) + 1
                    )
                continue
            pep = peps[i]
            if not pep or not _PLAIN_CANONICAL_AA_RE.match(pep):
                continue

            mod_kind = modalities[i]
            meth = methods[i].strip()
            meth_low = meth.lower()
            qual_low = quals[i]
            is_neg = qual_low == "negative" or ms_stats[i] == "negative"
            if mod_kind == "ms" and not is_neg:
                continue
            if mod_kind not in {"ms", "structural", "non_ms_ligand"}:
                continue

            aset_tok = asets[i] or mrests[i]
            res = allele_cache.get(aset_tok)
            if res is None:
                res = mhc_builder.resolve_allele_set(aset_tok, is_untyped_modality=True)
                allele_cache[aset_tok] = res
            mids, res_stat, cat_cls = res
            mhc_cls = cat_cls or _normalize_mhc_class(mclss[i])

            pm = pmids[i]
            yr = years[i] or (pmid_to_year.get(pm) if pm is not None else None)
            sp_mhc = _normalize_species_token(msps[i])
            sp_ant = _normalize_species_token(sorgs[i]) if sorgs[i] else sp_mhc
            pf_val = _resolve_proforma_cached(pep, mods_clean[i], ptm_cache)

            if mod_kind == "ms":
                skey = f"other_ms_neg:{src}:{pm or 'nopmid'}:{clines[i] or tissues[i] or aset_tok}"
                fb_prof, fb_tier, fb_backend = samples.resolve_expression(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    pmid=pm,
                )
                fb_bulk_prof = samples.resolve_bulk_protein_profile(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    expression_profile_id=fb_prof,
                )
                fb_alk, fb_red, fb_timing = _resolve_curated_ms_chemistry(pm, "unknown")
                acq_entry = acq_pmids.get(pm) if pm is not None else None
                acq_inst = (
                    str(acq_entry.get("instrument") or "") if isinstance(acq_entry, Mapping) else ""
                )
                acq_frag = (
                    str(acq_entry.get("fragmentation") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_mode = (
                    str(acq_entry.get("acquisition_mode") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_prep = (
                    str(acq_entry.get("prep_protocol") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_ab = (
                    str(acq_entry.get("ip_antibody") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_se = (
                    str(acq_entry.get("search_engine") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_smode = (
                    str(acq_entry.get("search_mode") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_im = (
                    str(acq_entry.get("ion_mobility_mode") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_lbl = (
                    str(acq_entry.get("labeling") or "") if isinstance(acq_entry, Mapping) else ""
                )
                acq_rescore = (
                    str(acq_entry.get("rescoring_method") or "")
                    if isinstance(acq_entry, Mapping)
                    else ""
                )
                acq_sch = normalize_ms_acquisition_scheme(acq_mode)
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else skey,
                    dataset_id=src or "iedb",
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_mhc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    disease=diseases[i],
                    expression_profile_id=fb_prof,
                    expression_match_tier=fb_tier,
                    expression_backend=fb_backend,
                    bulk_protein_profile_id=fb_bulk_prof,
                    mhc_ids=mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    has_predicted_restriction=bool(pred_flags[i]),
                    mhc_allele_set_completeness="complete" if mids else "untyped",
                    mhc_typing_resolution=(
                        "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                    ),
                    capture_clone=acq_ab,
                    processing_pathway="endogenous_mhc_presentation",
                    ms_scope="mhc_elution",
                    ms_acquisition_scheme=acq_sch,
                    ms_analyzer_family=normalize_ms_analyzer_family(acq_inst),
                    ms_ion_mobility=normalize_ms_ion_mobility(acq_im, acq_inst, acq_mode),
                    ms_fragmentation_mode=normalize_ms_fragmentation_mode(acq_frag),
                    ms_labeling_chemistry=normalize_ms_labeling_chemistry(acq_lbl),
                    ms_prep_protocol=normalize_ms_prep_protocol(acq_prep, "mhc_elution"),
                    ms_search_mode=normalize_ms_search_mode(acq_smode, acq_se, acq_sch),
                    ms_rescoring_method=normalize_ms_rescoring_method(acq_se, "", acq_rescore),
                    ms_id_evidence="unobserved",
                    ms_alkylation_state=fb_alk,
                    ms_reduction_reagent=fb_red,
                    ms_alkylation_timing=fb_timing,
                    assay_preparation="cellular",
                    assay_mechanism="mass_spectrometry",
                    assay_detector="lc_ms_ms",
                    delivery_mode="endogenous",
                )
                srow = samples.row(sid)
                ms_buf["obs_id"].append(next(obs_counter))
                ms_buf["sample_id"].append(sid)
                ms_buf["peptide"].append(pep)
                ms_buf["peptide_proforma"].append(pf_val)
                ms_buf["mhc_ids"].append(None if (mids == srow["mhc_ids"] or not mids) else mids)
                ms_buf["source_record_id"].append(provs[i] or iris[i] or f"other_ms_neg:{rg}:{i}")
                ms_buf["training_set_overlap"].append(ov_flags[i])
                ms_buf["is_predicted_restriction"].append(bool(pred_flags[i]))
                _record_peptide_species(peptides_by_species, pep, sorgs[i], srow)
                counts["ms_negative"] += 1
            elif mod_kind == "structural":
                skey = f"other_struct:{src}:{pm or 'nopmid'}:{aset_tok}"
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else skey,
                    dataset_id=src or "iedb",
                    pmid=pm,
                    reference_year=yr,
                    species_apc="",
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    mhc_ids=mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    has_predicted_restriction=bool(pred_flags[i]),
                    mhc_allele_set_completeness="complete" if mids else "untyped",
                    mhc_typing_resolution=(
                        "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                    ),
                    processing_pathway="preformed_pmhc",
                    assay_preparation="purified",
                    assay_mechanism="structural_determination",
                    assay_detector="x_ray_or_cryoem",
                    delivery_mode="recombinant_pmhc",
                )
                srow = samples.row(sid)
                pdb_tok = pdbs[i].strip().upper()
                pmhc_buf["obs_id"].append(next(obs_counter))
                pmhc_buf["sample_id"].append(sid)
                pmhc_buf["peptide"].append(pep)
                pmhc_buf["peptide_proforma"].append(pf_val)
                pmhc_buf["mhc_ids"].append(None if (mids == srow["mhc_ids"] or not mids) else mids)
                pmhc_buf["source_record_id"].append(
                    f"pdb:{pdb_tok}"
                    if pdb_tok
                    else (iris[i] or provs[i] or f"other_struct:{rg}:{i}")
                )
                pmhc_buf["training_set_overlap"].append(ov_flags[i])
                pmhc_buf["endpoint"].append("pmhc_structure")
                pmhc_buf["value"].append(0.0 if is_neg else 1.0)
                pmhc_buf["source_category"].append(quals[i])
                pmhc_buf["source_reference_id"].append(
                    _resolve_source_reference_id(ref_iris[i], pm, "")
                )
                _record_peptide_species(peptides_by_species, pep, sorgs[i], srow)
                counts["structural"] += 1
            elif "t cell" in meth_low:
                skey = f"other_rec:{src}:{pm or 'nopmid'}:{clines[i] or tissues[i] or aset_tok}"
                fb_prof, fb_tier, fb_backend = samples.resolve_expression(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    pmid=pm,
                )
                fb_bulk_prof = samples.resolve_bulk_protein_profile(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    expression_profile_id=fb_prof,
                )
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else skey,
                    dataset_id=src or "iedb",
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_mhc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    disease=diseases[i],
                    expression_profile_id=fb_prof,
                    expression_match_tier=fb_tier,
                    expression_backend=fb_backend,
                    bulk_protein_profile_id=fb_bulk_prof,
                    mhc_ids=mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    has_predicted_restriction=bool(pred_flags[i]),
                    mhc_allele_set_completeness="complete" if mids else "untyped",
                    mhc_typing_resolution=(
                        "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                    ),
                    processing_pathway="endogenous_mhc_presentation",
                    assay_preparation="cellular",
                    assay_mechanism="functional_target_assay",
                    assay_detector="tcell_activation_or_reporter",
                    delivery_mode="endogenous",
                )
                srow = samples.row(sid)
                rec_buf["obs_id"].append(next(obs_counter))
                rec_buf["sample_id"].append(sid)
                rec_buf["peptide"].append(pep)
                rec_buf["peptide_proforma"].append(pf_val)
                rec_buf["mhc_ids"].append(None if (mids == srow["mhc_ids"] or not mids) else mids)
                rec_buf["source_record_id"].append(iris[i] or provs[i] or f"other_rec:{rg}:{i}")
                rec_buf["training_set_overlap"].append(ov_flags[i])
                rec_corec = "CD8" if mhc_cls == "I" else ("CD4" if mhc_cls == "II" else "")
                rec_fam = (
                    "tcr_cd8"
                    if rec_corec == "CD8"
                    else ("tcr_cd4" if rec_corec == "CD4" else "unknown")
                )
                rec_ant_orig, _ = classify_antigen_origin(
                    epitope_source_organism=sorgs[i] or sp_ant,
                    host_species=sp_mhc,
                )
                rec_buf["receptor_family"].append(rec_fam)
                rec_buf["coreceptor"].append(rec_corec)
                rec_buf["antigen_origin"].append(
                    _normalize_antigen_origin(rec_ant_orig) or "unknown"
                )
                rec_buf["value"].append(0.0 if is_neg else 1.0)
                _record_peptide_species(peptides_by_species, pep, sorgs[i], srow)
                counts["receptor"] += 1
            else:
                detector = (
                    "edman_degradation"
                    if "edman" in meth_low
                    else ("coelution" if "coelut" in meth_low else "other")
                )
                skey = f"other_elut:{src}:{pm or 'nopmid'}:{detector}:{clines[i] or tissues[i] or aset_tok}"
                fb_prof, fb_tier, fb_backend = samples.resolve_expression(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    pmid=pm,
                )
                fb_bulk_prof = samples.resolve_bulk_protein_profile(
                    species_apc=sp_mhc,
                    sample_label=clines[i] or skey,
                    cell_line_name=clines[i],
                    expression_profile_id=fb_prof,
                )
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else skey,
                    dataset_id=src or "iedb",
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_mhc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    disease=diseases[i],
                    expression_profile_id=fb_prof,
                    expression_match_tier=fb_tier,
                    expression_backend=fb_backend,
                    bulk_protein_profile_id=fb_bulk_prof,
                    mhc_ids=mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    has_predicted_restriction=bool(pred_flags[i]),
                    mhc_allele_set_completeness="complete" if mids else "untyped",
                    mhc_typing_resolution=(
                        "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                    ),
                    processing_pathway="endogenous_mhc_presentation",
                    assay_preparation="cellular",
                    assay_mechanism="other",
                    assay_detector=detector,
                    delivery_mode="endogenous",
                )
                srow = samples.row(sid)
                pmhc_buf["obs_id"].append(next(obs_counter))
                pmhc_buf["sample_id"].append(sid)
                pmhc_buf["peptide"].append(pep)
                pmhc_buf["peptide_proforma"].append(pf_val)
                pmhc_buf["mhc_ids"].append(None if (mids == srow["mhc_ids"] or not mids) else mids)
                pmhc_buf["source_record_id"].append(iris[i] or provs[i] or f"other_elut:{rg}:{i}")
                pmhc_buf["training_set_overlap"].append(ov_flags[i])
                pmhc_buf["endpoint"].append("non_ms_ligand_elution")
                pmhc_buf["value"].append(0.0 if is_neg else 1.0)
                pmhc_buf["source_category"].append(quals[i])
                pmhc_buf["source_reference_id"].append(
                    _resolve_source_reference_id(ref_iris[i], pm, "")
                )
                _record_peptide_species(peptides_by_species, pep, sorgs[i], srow)
                counts["non_ms_ligand"] += 1

        if ms_buf["obs_id"]:
            m = len(ms_buf["obs_id"])
            mhc_ms_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(ms_buf["obs_id"], type=pa.int64()),
                        pa.array(ms_buf["sample_id"], type=pa.int32()),
                        pa.array(ms_buf["peptide"], type=pa.string()),
                        pa.array(ms_buf["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(ms_buf["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(ms_buf["source_record_id"], type=pa.string()),
                        pa.array(ms_buf["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array([True] * m, type=pa.bool_()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.array(ms_buf["is_predicted_restriction"], type=pa.bool_()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.array(["unobserved"] * m, type=pa.string()),
                        pa.array(["unknown"] * m, type=pa.string()),
                        pa.nulls(m, type=pa.int32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.int16()),
                        pa.nulls(m, type=pa.int16()),
                        pa.nulls(m, type=pa.float64()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.nulls(m, type=pa.float64()),
                        pa.array([""] * m, type=pa.string()),
                        pa.nulls(m, type=pa.int8()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["mhc_elution_negative"] * m, type=pa.string()),
                        pa.array(["admitted"] * m, type=pa.string()),
                        pa.array(["unobserved"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                    ],
                    schema=MS_PEPTIDES_SCHEMA,
                )
            )
        if pmhc_buf["obs_id"]:
            m = len(pmhc_buf["obs_id"])
            pmhc_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(pmhc_buf["obs_id"], type=pa.int64()),
                        pa.array(pmhc_buf["sample_id"], type=pa.int32()),
                        pa.array(pmhc_buf["peptide"], type=pa.string()),
                        pa.array(pmhc_buf["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(pmhc_buf["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(pmhc_buf["source_record_id"], type=pa.string()),
                        pa.array(pmhc_buf["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array(pmhc_buf["endpoint"], type=pa.string()),
                        pa.array(pmhc_buf["value"], type=pa.float64()),
                        pa.array(["="] * m, type=pa.string()),
                        pa.array(["binary"] * m, type=pa.string()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.nulls(m, type=pa.float64()),
                        pa.array(["verified"] * m, type=pa.string()),
                        pa.array(["reported_in_source_table"] * m, type=pa.string()),
                        pa.array(["unavailable"] * m, type=pa.string()),
                        pa.nulls(m, type=pa.float64()),
                        pa.nulls(m, type=pa.float64()),
                        pa.nulls(m, type=pa.bool_()),
                        pa.nulls(m, type=pa.bool_()),
                        pa.nulls(m, type=pa.float64()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["unreviewed"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(pmhc_buf["source_category"], type=pa.string()),
                        pa.array(pmhc_buf["source_reference_id"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                    ],
                    schema=PMHC_ASSAYS_SCHEMA,
                )
            )
        if rec_buf["obs_id"]:
            m = len(rec_buf["obs_id"])
            receptor_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(rec_buf["obs_id"], type=pa.int64()),
                        pa.array(rec_buf["sample_id"], type=pa.int32()),
                        pa.array(rec_buf["peptide"], type=pa.string()),
                        pa.array(rec_buf["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(rec_buf["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(rec_buf["source_record_id"], type=pa.string()),
                        pa.array(rec_buf["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array(rec_buf["receptor_family"], type=pa.string()),
                        pa.array(rec_buf["coreceptor"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["tcell_recognition"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(rec_buf["antigen_origin"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["missing"] * m, type=pa.string()),
                        pa.array(["polyclonal_repertoire"] * m, type=pa.string()),
                        pa.array(["endogenous_cellular_pmhc"] * m, type=pa.string()),
                        pa.array(["none"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([[] for _ in range(m)], type=pa.list_(pa.string())),
                        pa.nulls(m, type=pa.float32()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["other_cellular_tcell"] * m, type=pa.string()),
                        pa.array(rec_buf["value"], type=pa.float64()),
                        pa.array(["="] * m, type=pa.string()),
                        pa.array(["binary"] * m, type=pa.string()),
                        pa.nulls(m, type=pa.int32()),
                        pa.nulls(m, type=pa.int32()),
                    ],
                    schema=RECEPTOR_ASSAYS_SCHEMA,
                )
            )
        del df
    return counts


def _stream_promoted_systemhc_atlas(
    *,
    systemhc_atlas_path: Path | None,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
) -> int:
    """Promote curated non-IEDB SysteMHC Atlas cohorts with verified full HLA haplotypes (#1827).

    Discards computational ``top_allele`` and ``annotation_score`` completely, attaches
    primary-paper / DSMZ verified full HLA haplotypes and per-sample acquisition/prep metadata
    from ``hitlist/data/systemhc_promoted_cohorts.yaml``, and preserves per-hit
    ``spectral_counts`` (-> ``n_psms``) and iProphet ``prob`` (-> ``pep = 1 - prob``).
    """
    if systemhc_atlas_path is None or not systemhc_atlas_path.is_file():
        return 0
    from ..systemhc_atlas import (
        _read_systemhc_csv,
        clean_systemhc_sample_id,
        load_systemhc_promoted_cohorts,
    )

    cfg = load_systemhc_promoted_cohorts()
    promoted_samples: Mapping[str, Any] = cfg.get("samples") or {}
    if not promoted_samples:
        return 0
    min_prob = float(cfg.get("min_iprophet_prob", 0.99))
    excluded_prefixes = tuple(
        str(p) for p in (cfg.get("excluded_synthetic_sample_prefixes") or ()) if str(p)
    )

    raw_df = _read_systemhc_csv(systemhc_atlas_path)
    if raw_df.empty or "SampleID" not in raw_df.columns or "search_hit" not in raw_df.columns:
        return 0

    raw_df = raw_df.copy()
    raw_df["_line_num"] = np.arange(2, len(raw_df) + 2, dtype=np.int64)
    raw_sids = raw_df["SampleID"].astype("string").fillna("")
    sid_cache = {s: clean_systemhc_sample_id(s) for s in raw_sids.unique().tolist()}
    raw_df["_clean_sample"] = raw_sids.map(sid_cache)

    keep = raw_df["_clean_sample"].isin(promoted_samples.keys())
    if excluded_prefixes:
        keep &= ~raw_df["_clean_sample"].str.startswith(excluded_prefixes)
    probs = pd.to_numeric(raw_df["prob"], errors="coerce")
    keep &= probs.notna() & probs.ge(min_prob)
    if not keep.any():
        return 0

    sub = raw_df.loc[keep].copy()
    sub["_pep"] = sub["search_hit"].astype("string").fillna("").str.strip().str.upper()
    sub["_prob"] = probs.loc[keep].astype(float)
    sub["_sc"] = (
        pd.to_numeric(sub["spectral_counts"], errors="coerce").fillna(0).astype(np.int64)
        if "spectral_counts" in sub.columns
        else 0
    )
    sub = sub.loc[sub["_pep"].str.match(_PLAIN_CANONICAL_AA_RE, na=False)]
    if sub.empty:
        return 0

    n_emitted = 0
    for clean_sample, grp in sub.groupby("_clean_sample", sort=True):
        spec = promoted_samples.get(str(clean_sample))
        if not isinstance(spec, Mapping):
            continue
        mhc_cls = str(spec.get("mhc_class") or "I").strip()
        min_len = 12 if mhc_cls == "II" else 8
        grp = grp.loc[grp["_pep"].str.len().ge(min_len)]
        if grp.empty:
            continue

        # Aggregate duplicate (sample, peptide) protein-isoform rows: max iProphet prob + sum PSMs.
        agg = (
            grp.groupby("_pep", sort=True, as_index=False)
            .agg(
                max_prob=("_prob", "max"),
                total_sc=("_sc", "sum"),
                first_line=("_line_num", "min"),
            )
            .reset_index(drop=True)
        )
        m = len(agg)
        if m == 0:
            continue

        verified_alleles = [
            str(a).strip() for a in (spec.get("verified_alleles") or []) if str(a).strip()
        ]
        mids, res_stat, cat_cls = mhc_builder.resolve_allele_set(
            ";".join(verified_alleles), is_untyped_modality=False
        )
        pm = _opt_int(spec.get("pmid"))
        yr = _opt_int(spec.get("reference_year")) or (
            pmid_to_year.get(pm) if pm is not None else None
        )
        species = _normalize_species_token(str(spec.get("species") or "Homo sapiens"))
        cline = str(spec.get("cell_line_name") or "").strip()
        tissue = str(spec.get("source_tissue") or "").strip()
        pert_mode = str(spec.get("perturbation_mode") or "none").strip()
        pert_target = str(spec.get("perturbation_target") or "").strip()
        cytokines = str(spec.get("cytokines") or "").strip()
        is_perturbed = pert_mode not in {"", "none"} or bool(pert_target) or bool(cytokines)

        expr_prof, expr_tier, expr_backend = samples.resolve_expression(
            species_apc=species,
            sample_label=cline or str(clean_sample),
            cell_line_name=cline,
            source_tissue=tissue,
            pmid=pm,
            engineered=is_perturbed,
        )
        bulk_prof = samples.resolve_bulk_protein_profile(
            species_apc=species,
            sample_label=cline or str(clean_sample),
            cell_line_name=cline,
            expression_profile_id=expr_prof,
        )

        skey = f"systemhc_promoted:{clean_sample}"
        sid = samples.get_or_add(
            skey,
            study_id=str(spec.get("study_id") or (f"pmid:{pm}" if pm is not None else skey)),
            dataset_id="systemhc_atlas",
            pmid=pm,
            reference_year=yr,
            species_apc=species,
            species_mhc=species,
            species_antigen=species,
            cell_line_name=cline,
            source_tissue=tissue,
            disease=str(spec.get("disease") or ""),
            disease_category=str(spec.get("disease_category") or ""),
            expression_profile_id=expr_prof,
            expression_match_tier=expr_tier,
            expression_backend=expr_backend,
            bulk_protein_profile_id=bulk_prof,
            mhc_ids=mids,
            mhc_class=cat_cls or mhc_cls,
            mhc_resolution_status=res_stat,
            is_monoallelic=(len(mids) == 1),
            has_predicted_restriction=False,
            mhc_allele_set_completeness="complete" if mids else "untyped",
            mhc_typing_resolution=(
                "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
            ),
            mhc_capture_locus=str(spec.get("mhc_capture_locus") or ""),
            capture_clone=str(spec.get("capture_clone") or ""),
            fdr_tier=str(spec.get("fdr_tier") or "strict_le_1pct"),
            fdr_level=str(spec.get("fdr_level") or "psm"),
            specimen_context=[str(x) for x in (spec.get("specimen_context") or [])],
            processing_pathway="endogenous_mhc_presentation",
            cytokines=cytokines,
            perturbation_target=pert_target,
            perturbation_mode=pert_mode,
            ms_scope="mhc_elution",
            ms_acquisition_scheme=str(spec.get("ms_acquisition_scheme") or "dda"),
            ms_analyzer_family=str(spec.get("ms_analyzer_family") or "unknown"),
            ms_fragmentation_mode=str(spec.get("ms_fragmentation_mode") or "unknown"),
            ms_alkylation_state=str(spec.get("ms_alkylation_state") or "unalkylated"),
            ms_reduction_reagent=str(spec.get("ms_reduction_reagent") or "none"),
            ms_alkylation_timing=str(spec.get("ms_alkylation_timing") or "none"),
            ms_prep_protocol=str(spec.get("ms_prep_protocol") or "acid_elution_ip"),
            ms_search_mode=str(spec.get("ms_search_mode") or "database_search"),
            ms_rescoring_method=str(spec.get("ms_rescoring_method") or "iprophet"),
            ms_id_evidence="msms_direct",
            assay_preparation="cellular",
            assay_mechanism="mass_spectrometry",
            assay_detector="lc_ms_ms",
            delivery_mode="endogenous",
        )
        srow = samples.row(sid)

        peps = agg["_pep"].tolist()
        ov_flags = overlap_index.flags_for_list(peps)
        psms = [int(v) if int(v) > 0 else None for v in agg["total_sc"].tolist()]
        pep_errs = [max(0.0, 1.0 - float(p)) for p in agg["max_prob"].tolist()]
        srec_ids = [f"systemhc:{clean_sample}:line:{int(ln)}" for ln in agg["first_line"].tolist()]
        for pep in peps:
            samples.record_mhc_ms_obs(sid, pep)
            _record_peptide_species(peptides_by_species, pep, species, srow)

        obs_ids = [next(obs_counter) for _ in range(m)]
        tbl = pa.Table.from_arrays(
            [
                pa.array(obs_ids, type=pa.int64()),
                pa.array([sid] * m, type=pa.int32()),
                pa.array(peps, type=pa.string()),
                pa.array(peps, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array([None] * m, type=pa.list_(pa.int32())),
                pa.array(srec_ids, type=pa.string()),
                pa.array(ov_flags, type=pa.list_(pa.string())),
                pa.array([True] * m, type=pa.bool_()),
                pa.array([True] * m, type=pa.bool_()),
                pa.array([False] * m, type=pa.bool_()),
                pa.array([False] * m, type=pa.bool_()),
                pa.array(["msms_direct"] * m, type=pa.string()),
                pa.array(["strict_le_1pct"] * m, type=pa.string()),
                pa.array(psms, type=pa.int32()),
                pa.nulls(m, type=pa.float32()),
                pa.array(pep_errs, type=pa.float32()),
                pa.nulls(m, type=pa.int16()),
                pa.nulls(m, type=pa.int16()),
                pa.nulls(m, type=pa.float64()),
                pa.array([""] * m, type=pa.string()),
                pa.array([False] * m, type=pa.bool_()),
                pa.nulls(m, type=pa.float64()),
                pa.array([""] * m, type=pa.string()),
                pa.nulls(m, type=pa.int8()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.nulls(m, type=pa.float32()),
                pa.array([""] * m, type=pa.string()),
                pa.array(["hla_ligand_atlas_elution"] * m, type=pa.string()),
                pa.array(["admitted"] * m, type=pa.string()),
                pa.array(["msms_direct"] * m, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
            ],
            schema=MS_PEPTIDES_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += m
    return n_emitted


def _stream_bulk_proteomics_peptides(
    *,
    bulk_path: Path,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
) -> int:
    """Stream peptide-level ``bulk_proteomics.parquet`` rows into ``bulk_ms_peptides`` (``mhc_ids=[]``)."""
    if not bulk_path.is_file():
        return 0
    pf = pq.ParquetFile(bulk_path)
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "granularity",
            "source",
            "pmid",
            "study_label",
            "species",
            "cell_line_name",
            "sample_label",
            "perturbation",
            "peptide",
            "log2_intensity",
            "n_replicates_detected",
            "n_replicates_possible",
            "instrument",
            "fragmentation",
            "acquisition_mode",
            "labeling",
            "search_engine",
            "digestion_enzyme",
            "digestion",
            "fractionation",
            "modifications",
            "quantification",
        )
        if c in avail
    ]
    n_emitted = 0

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want).to_pandas()
        if "granularity" in df.columns:
            df = df[df["granularity"].astype("string").fillna("peptide").eq("peptide")]
        n = len(df)
        if n == 0:
            continue

        peps = df["peptide"].astype("string").fillna("").str.strip().str.upper().tolist()
        srcs = (
            df["source"].astype("string").fillna("bulk_proteomics").tolist()
            if "source" in df.columns
            else ["bulk_proteomics"] * n
        )
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        slabels = (
            df["study_label"].astype("string").fillna("").tolist()
            if "study_label" in df.columns
            else [""] * n
        )
        sps = (
            df["species"].astype("string").fillna("").tolist()
            if "species" in df.columns
            else [""] * n
        )
        clines = (
            df["cell_line_name"].astype("string").fillna("").tolist()
            if "cell_line_name" in df.columns
            else [""] * n
        )
        smps = (
            df["sample_label"].astype("string").fillna("").tolist()
            if "sample_label" in df.columns
            else [""] * n
        )
        perts = (
            df["perturbation"].astype("string").fillna("").tolist()
            if "perturbation" in df.columns
            else [""] * n
        )
        l2s = (
            [_opt_float(v) for v in df["log2_intensity"].tolist()]
            if "log2_intensity" in df.columns
            else [None] * n
        )
        rdet = (
            [_clamp_int16(_opt_int(v)) for v in df["n_replicates_detected"].tolist()]
            if "n_replicates_detected" in df.columns
            else [None] * n
        )
        rtot = (
            [_clamp_int16(_opt_int(v)) for v in df["n_replicates_possible"].tolist()]
            if "n_replicates_possible" in df.columns
            else [None] * n
        )
        insts = (
            df["instrument"].astype("string").fillna("").tolist()
            if "instrument" in df.columns
            else [""] * n
        )
        frags = (
            df["fragmentation"].astype("string").fillna("").tolist()
            if "fragmentation" in df.columns
            else [""] * n
        )
        acqs = (
            df["acquisition_mode"].astype("string").fillna("").tolist()
            if "acquisition_mode" in df.columns
            else [""] * n
        )
        lbls = (
            df["labeling"].astype("string").fillna("").tolist()
            if "labeling" in df.columns
            else [""] * n
        )
        ses = (
            df["search_engine"].astype("string").fillna("").tolist()
            if "search_engine" in df.columns
            else [""] * n
        )
        denz = (
            df["digestion_enzyme"].astype("string").fillna("").tolist()
            if "digestion_enzyme" in df.columns
            else [""] * n
        )
        digs = (
            df["digestion"].astype("string").fillna("").tolist()
            if "digestion" in df.columns
            else [""] * n
        )
        fracs = (
            df["fractionation"].astype("string").fillna("").tolist()
            if "fractionation" in df.columns
            else [""] * n
        )
        mods = (
            df["modifications"].astype("string").fillna("").tolist()
            if "modifications" in df.columns
            else [""] * n
        )
        quants = (
            df["quantification"].astype("string").fillna("").tolist()
            if "quantification" in df.columns
            else [""] * n
        )

        ov_flags = overlap_index.flags_for_list(peps)
        sample_ids: list[int] = []
        proformas: list[str] = []
        iunits: list[str] = []

        for i in range(n):
            enzyme = denz[i] or digs[i]
            skey = f"bulk:{srcs[i]}:{smps[i] or clines[i]}:{perts[i]}:{enzyme}:{fracs[i]}"
            sid = samples.lookup(skey)
            if sid is None:
                pm = pmids[i]
                yr = (
                    (pmid_to_year.get(pm) if pm is not None else None)
                    or _extract_year_from_text(slabels[i])
                    or _extract_year_from_text(srcs[i])
                )
                sp = _normalize_species_str(sps[i])
                sch = normalize_ms_acquisition_scheme(acqs[i], quants[i])
                bp_prof, bp_tier, bp_backend = samples.resolve_expression(
                    species_apc=sp,
                    sample_label=smps[i] or clines[i],
                    cell_line_name=clines[i],
                    pmid=pm,
                    engineered=True if _is_active_perturbation(perts[i]) else None,
                )
                bp_bulk_prof = samples.resolve_bulk_protein_profile(
                    species_apc=sp,
                    sample_label=smps[i] or clines[i],
                    cell_line_name=clines[i],
                    expression_profile_id=bp_prof,
                )
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else f"bulk:{srcs[i]}",
                    dataset_id=srcs[i],
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp,
                    species_mhc="",
                    species_antigen=sp,
                    cell_line_name=clines[i],
                    expression_profile_id=bp_prof,
                    expression_match_tier=bp_tier,
                    expression_backend=bp_backend,
                    bulk_protein_profile_id=bp_bulk_prof,
                    mhc_ids=[],
                    mhc_class="",
                    mhc_resolution_status="untyped_mhc",
                    mhc_allele_set_completeness="untyped",
                    specimen_context=["cell_line"] if clines[i] else [],
                    processing_pathway="none_non_mhc",
                    perturbation_target=perts[i],
                    ms_scope="bulk_shotgun",
                    ms_acquisition_scheme=sch,
                    ms_analyzer_family=normalize_ms_analyzer_family(insts[i]),
                    ms_ion_mobility=normalize_ms_ion_mobility("", insts[i], acqs[i]),
                    ms_fragmentation_mode=normalize_ms_fragmentation_mode(frags[i]),
                    ms_alkylation_state=normalize_ms_alkylation_state("", mods[i]),
                    ms_reduction_reagent="unknown",
                    ms_alkylation_timing="unknown",
                    ms_labeling_chemistry=normalize_ms_labeling_chemistry(lbls[i], quants[i]),
                    ms_prep_protocol="enzymatic_digest",
                    ms_search_mode=normalize_ms_search_mode("", ses[i], sch),
                    ms_rescoring_method=normalize_ms_rescoring_method(ses[i]),
                    ms_id_evidence="msms_direct",
                    digestion_enzyme=enzyme,
                    assay_preparation="lysate",
                    assay_mechanism="mass_spectrometry",
                    assay_detector="lc_ms_ms",
                    delivery_mode="endogenous",
                )
            sample_row = samples.row(sid)
            sample_ids.append(sid)
            proformas.append(_resolve_proforma_cached(peps[i], "", ptm_cache))
            iunits.append("log2_intensity" if l2s[i] is not None else "")
            _record_peptide_species(
                peptides_by_species, peps[i], sample_row["species_antigen"], sample_row
            )

        obs_ids = [next(obs_counter) for _ in range(n)]
        tbl = pa.Table.from_arrays(
            [
                pa.array(obs_ids, type=pa.int64()),
                pa.array(sample_ids, type=pa.int32()),
                pa.array(peps, type=pa.string()),
                pa.array(proformas, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array([[] for _ in range(n)], type=pa.list_(pa.int32())),
                pa.array([f"bulk:{obs_ids[i]}" for i in range(n)], type=pa.string()),
                pa.array(ov_flags, type=pa.list_(pa.string())),
                pa.array([True] * n, type=pa.bool_()),
                pa.array([True] * n, type=pa.bool_()),
                pa.array([False] * n, type=pa.bool_()),
                pa.array([False] * n, type=pa.bool_()),
                pa.array(["msms_direct"] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.nulls(n, type=pa.int32()),
                pa.nulls(n, type=pa.float32()),
                pa.nulls(n, type=pa.float32()),
                pa.array(rdet, type=pa.int16()),
                pa.array(rtot, type=pa.int16()),
                pa.array(l2s, type=pa.float64()),
                pa.array(iunits, type=pa.string()),
                pa.array([False] * n, type=pa.bool_()),
                pa.nulls(n, type=pa.float64()),
                pa.array([""] * n, type=pa.string()),
                pa.nulls(n, type=pa.int8()),
                pa.nulls(n, type=pa.float32()),
                pa.nulls(n, type=pa.float32()),
                pa.nulls(n, type=pa.float32()),
                pa.nulls(n, type=pa.float32()),
                pa.nulls(n, type=pa.float32()),
                pa.array([""] * n, type=pa.string()),
                pa.array(["bulk_proteomics"] * n, type=pa.string()),
                pa.array(["admitted"] * n, type=pa.string()),
                pa.array(["msms_direct"] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
            ],
            schema=MS_PEPTIDES_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += n
        del df, tbl
    return n_emitted


def _compute_primary_precursor_flags(
    sample_ids: Sequence[int],
    proformas: Sequence[str],
    detected: Sequence[bool],
    intensities: Sequence[float | None],
    n_psms: Sequence[int | None],
    charges: Sequence[int | None],
    obs_ids: Sequence[int],
    *,
    stable_keys: Sequence[str] | None = None,
    protein_group_ids: Sequence[str] | None = None,
    quantity_kinds: Sequence[str] | None = None,
) -> list[bool]:
    """Deterministically mark exactly one primary precursor row per analyte group (#1853, #1855).

    Non-empty ``peptide_proforma`` rows group by ``(sample_id, "pf", peptide_proforma)``;
    blank-peptide protein-group rows group separately by
    ``(sample_id, "pg", protein_group_id, quantity_kind)``. Ties break deterministically
    by ``stable_keys`` (upstream ``measurement_id`` / ``source_record_id``) when provided.
    """
    best: dict[tuple[int, str, str, str], tuple[tuple[int, float, int, int, str, int], int]] = {}
    for idx in range(len(sample_ids)):
        pf = proformas[idx]
        if pf:
            key = (sample_ids[idx], "pf", pf, "")
        else:
            pg = protein_group_ids[idx] if protein_group_ids is not None else ""
            qk = quantity_kinds[idx] if quantity_kinds is not None else ""
            key = (sample_ids[idx], "pg", pg, qk)
        ival = intensities[idx]
        neg_int = -ival if ival is not None else float("inf")
        pval = n_psms[idx]
        neg_psm = -pval if pval is not None else 1
        cval_raw = charges[idx]
        cval = int(cval_raw) if cval_raw is not None else 999
        skey_tie = stable_keys[idx] if stable_keys is not None else ""
        rank = (0 if detected[idx] else 1, neg_int, neg_psm, cval, skey_tie, obs_ids[idx])
        prev = best.get(key)
        if prev is None or rank < prev[0]:
            best[key] = (rank, idx)
    flags = [False] * len(sample_ids)
    for _, winner_idx in best.values():
        flags[winner_idx] = True
    return flags


def _stream_quantitative_ms(
    *,
    qms_path: Path | None,
    mhc_writer: _FactParquetWriter,
    bulk_writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    mhc_id_to_allele: Mapping[int, str] | None = None,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    contrast_records: list[_ContrastRecord],
) -> tuple[int, int]:
    """Stream 100% of ``quantitative_ms.parquet`` into ``mhc_ms_peptides`` and ``bulk_ms_peptides``."""
    if qms_path is None or not qms_path.is_file():
        return 0, 0

    pf = pq.ParquetFile(qms_path)
    avail = set(pf.schema_arrow.names)

    # Identify datasets that participate in APC, cross-pool, DIA-vs-DDA, or cross-DIA contrasts (#1881).
    scan_cols = [
        c
        for c in (
            "dataset_id",
            "control_condition_id",
            "contrast_group_id",
            "measured_pool",
            "acquisition_mode",
        )
        if c in avail
    ]
    scan_df = pd.read_parquet(qms_path, columns=scan_cols)
    contrast_datasets: set[str] = set()
    if not scan_df.empty and "dataset_id" in scan_df.columns:
        for flag_col in ("control_condition_id", "contrast_group_id"):
            if flag_col in scan_df.columns:
                has_c = scan_df[flag_col].astype("string").fillna("").str.strip().ne("")
                contrast_datasets.update(scan_df.loc[has_c, "dataset_id"].astype(str).unique())
        if {"measured_pool", "acquisition_mode"} <= set(scan_df.columns):
            for (ds, _pool), grp in scan_df.groupby(["dataset_id", "measured_pool"], sort=False):
                paradigms = {
                    acquisition_scheme_to_paradigm(normalize_ms_acquisition_scheme(a))
                    for a in grp["acquisition_mode"].dropna().astype(str).unique()
                }
                if "dia" in paradigms and "dda" in paradigms:
                    contrast_datasets.add(str(ds))
    del scan_df

    # Pass 1 (#1853, #1855): compute global order-independent primary precursor winners
    # across ALL Parquet row groups and aggregate sample-level ms_id_evidence per sample_key.
    p1_cols = [
        c
        for c in (
            "dataset_id",
            "sample_id",
            "sample_label",
            "condition_id",
            "biological_replicate",
            "technical_replicate",
            "run_id",
            "mhc_allele_set",
            "measured_pool",
            "acquisition_mode",
            "peptide",
            "peptide_proforma",
            "peptide_modifications_raw",
            "peptide_modifications",
            "parent_protein_raw",
            "quantity_kind",
            "quantity_scale",
            "measurement_unit",
            "measurement_id",
            "source_record_id",
            "value_status",
            "quantitative_value",
            "n_supporting_psms",
            "precursor_charge",
            "ms_id_evidence",
            "quant_evidence_type",
            "is_match_between_runs",
            "is_imputed",
            "temperature_c",
            "incubation_time_min",
        )
        if c in avail
    ]
    total_qms_rows = int(pf.metadata.num_rows)
    primary_winner_flags = bytearray(total_qms_rows)
    sample_ev_sets: dict[str, set[str]] = defaultdict(set)
    sample_targets: dict[str, set[str]] = defaultdict(set)
    sample_has_detected: set[str] = set()
    best_by_group: dict[bytes, tuple[tuple[int, float, int, int, str], int]] = {}
    skey_to_int: dict[str, int] = {}
    p1_ev_cache: dict[tuple[str, str, bool, bool, str], str] = {}
    rg_offsets: list[int] = []
    running_offset = 0
    for rg in range(pf.num_row_groups):
        rg_offsets.append(running_offset)
        p1_df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        p1_n = len(p1_df)
        if p1_n == 0:
            continue
        p1_ds = _df_str_col(p1_df, "dataset_id")
        p1_sids = _df_str_col(p1_df, "sample_id")
        p1_slbls = _df_str_col(p1_df, "sample_label")
        p1_cids = _df_str_col(p1_df, "condition_id")
        p1_reps = _df_str_col(p1_df, "biological_replicate")
        p1_treps = _df_str_col(p1_df, "technical_replicate")
        p1_rids = _df_str_col(p1_df, "run_id")
        p1_pools = _df_str_col(p1_df, "measured_pool")
        p1_targets = _df_str_col(p1_df, "mhc_allele_set")
        p1_acqs = _df_str_col(p1_df, "acquisition_mode")
        p1_peps = [p.strip().upper() for p in _df_str_col(p1_df, "peptide")]
        p1_pf_ex = _df_str_col(p1_df, "peptide_proforma")
        p1_mods = (
            _df_str_col(p1_df, "peptide_modifications_raw")
            if "peptide_modifications_raw" in p1_df.columns
            else _df_str_col(p1_df, "peptide_modifications")
        )
        p1_parents = _df_str_col(p1_df, "parent_protein_raw")
        p1_qkinds = _df_str_col(p1_df, "quantity_kind")
        p1_qscales = _df_str_col(p1_df, "quantity_scale")
        p1_units = _df_str_col(p1_df, "measurement_unit")
        p1_mids = _df_str_col(p1_df, "measurement_id")
        p1_srecs = _df_str_col(p1_df, "source_record_id")
        p1_vstats = _df_str_col(p1_df, "value_status", "observed")
        p1_vals = (
            [_opt_float(v) for v in p1_df["quantitative_value"].tolist()]
            if "quantitative_value" in p1_df.columns
            else [None] * p1_n
        )
        p1_psms = (
            [_opt_int(v) for v in p1_df["n_supporting_psms"].tolist()]
            if "n_supporting_psms" in p1_df.columns
            else [None] * p1_n
        )
        p1_chgs = (
            [_parse_charge_int8(v) for v in p1_df["precursor_charge"].tolist()]
            if "precursor_charge" in p1_df.columns
            else [None] * p1_n
        )
        p1_evs = _df_str_col(p1_df, "ms_id_evidence")
        p1_qevs = _df_str_col(p1_df, "quant_evidence_type")
        p1_mbrs = (
            p1_df["is_match_between_runs"].tolist()
            if "is_match_between_runs" in p1_df.columns
            else [None] * p1_n
        )
        p1_imps = p1_df["is_imputed"].tolist() if "is_imputed" in p1_df.columns else [None] * p1_n
        p1_temps = (
            [_opt_float(v) for v in p1_df["temperature_c"].tolist()]
            if "temperature_c" in p1_df.columns
            else [None] * p1_n
        )
        p1_incubs = (
            [_opt_float(v) for v in p1_df["incubation_time_min"].tolist()]
            if "incubation_time_min" in p1_df.columns
            else [None] * p1_n
        )

        for i in range(p1_n):
            inj_tok = p1_rids[i] or (f"{p1_reps[i]}:{p1_treps[i]}" if p1_treps[i] else p1_reps[i])
            t_suf = f":T{p1_temps[i]}" if p1_temps[i] is not None else ""
            i_suf = f":I{p1_incubs[i]}" if p1_incubs[i] is not None else ""
            skey = (
                f"qms:{p1_ds[i]}:{p1_sids[i] or p1_slbls[i]}:{p1_cids[i]}:"
                f"{inj_tok}:{p1_pools[i]}:{p1_acqs[i]}{t_suf}{i_suf}"
            )
            ekey = (p1_evs[i], p1_qevs[i], p1_mbrs[i] is True, p1_imps[i] is True, p1_vstats[i])
            rev = p1_ev_cache.get(ekey)
            if rev is None:
                rev = normalize_ms_id_evidence(
                    p1_evs[i],
                    quant_ev=p1_qevs[i],
                    is_mbr=p1_mbrs[i],
                    is_imputed=p1_imps[i],
                    value_status=p1_vstats[i],
                )
                p1_ev_cache[ekey] = rev
            sample_ev_sets[skey].add(rev)
            if p1_targets[i]:
                sample_targets[skey].add(p1_targets[i])

            sid_int = skey_to_int.get(skey)
            if sid_int is None:
                sid_int = len(skey_to_int)
                skey_to_int[skey] = sid_int

            pf_str = _resolve_proforma_cached(
                p1_peps[i], p1_mods[i], ptm_cache, existing_proforma=p1_pf_ex[i]
            )
            if pf_str:
                g_tok = f"{sid_int}\x1fpf\x1f{pf_str}"
            else:
                g_tok = f"{sid_int}\x1fpg\x1f{p1_parents[i]}\x1f{p1_qkinds[i]}"
            g_digest = hashlib.blake2b(g_tok.encode("utf-8"), digest_size=16).digest()

            is_det = p1_vstats[i].strip().lower() == "observed"
            if is_det:
                sample_has_detected.add(skey)
            ival = _linearize_ms_quantity(
                p1_vals[i],
                quantity_scale=p1_qscales[i],
                quantity_kind=p1_qkinds[i],
                measurement_unit=p1_units[i],
                value_status=p1_vstats[i],
            )
            neg_int = -ival if ival is not None else float("inf")
            pval = p1_psms[i]
            neg_psm = -pval if pval is not None else 1
            cval_raw = p1_chgs[i]
            cval = int(cval_raw) if cval_raw is not None else 999
            stable_tie = p1_mids[i] or p1_srecs[i]
            rank = (0 if is_det else 1, neg_int, neg_psm, cval, stable_tie)
            prev = best_by_group.get(g_digest)
            if prev is None or rank < prev[0]:
                best_by_group[g_digest] = (rank, running_offset + i)
        running_offset += p1_n
        del p1_df

    for _, win_gidx in best_by_group.values():
        primary_winner_flags[win_gidx] = 1
    del best_by_group, skey_to_int, p1_ev_cache
    sample_agg_ev: dict[str, str] = {
        sk: _aggregate_sample_ms_id_evidence(evs_s, has_detected=(sk in sample_has_detected))
        for sk, evs_s in sample_ev_sets.items()
    }
    del sample_ev_sets

    try:
        qms_registry = load_quantitative_ms_registry()
    except Exception:
        qms_registry = {}
    curated_proto_by_pmid = _load_ms_acq_protocol_by_pmid()

    n_mhc_out = 0
    n_bulk_out = 0
    allele_cache: dict[str, tuple[list[int], str, str]] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue

        ds_l = _df_str_col(df, "dataset_id")
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        slabels = _df_str_col(df, "study_label")
        sids_raw = _df_str_col(df, "sample_id")
        smpl_lbls = _df_str_col(df, "sample_label")
        cids = _df_str_col(df, "condition_id")
        ctrl_cids = _df_str_col(df, "control_condition_id")
        reps = _df_str_col(df, "biological_replicate")
        tech_reps = _df_str_col(df, "technical_replicate")
        run_ids = _df_str_col(df, "run_id")
        ms_sids = _df_str_col(df, "ms_sample_id")
        ip_abs = _df_str_col(df, "ip_antibody")
        pools = _df_str_col(df, "measured_pool")
        asets = _df_str_col(df, "mhc_allele_set")
        mclss = _df_str_col(df, "mhc_class")
        mcons = _df_str_col(df, "mhc_construct")
        peps = [p.strip().upper() for p in _df_str_col(df, "peptide")]
        pf_existing = _df_str_col(df, "peptide_proforma")
        mods_raw = (
            _df_str_col(df, "peptide_modifications_raw")
            if "peptide_modifications_raw" in df.columns
            else _df_str_col(df, "peptide_modifications")
        )
        mids_rec = _df_str_col(df, "measurement_id")
        srec_ids = _df_str_col(df, "source_record_id")
        orgs = (
            _df_str_col(df, "organism_name")
            if "organism_name" in df.columns
            else _df_str_col(df, "species")
        )
        sorgs = _df_str_col(df, "source_organism")
        msps = _df_str_col(df, "mhc_species")
        clines = _df_str_col(df, "cell_line_name")
        tissues = _df_str_col(df, "source_tissue")
        pways = _df_str_col(df, "processing_pathway")
        act_m = _df_str_col(df, "active_machinery")
        abs_m = _df_str_col(df, "absent_machinery")
        cgs = _df_str_col(df, "contrast_group_id")
        perts = _df_str_col(df, "perturbation_target")
        pmodes = _df_str_col(df, "perturbation_mode")
        qmeths = _df_str_col(df, "quantification_method")
        qkinds = _df_str_col(df, "quantity_kind")
        qscales = _df_str_col(df, "quantity_scale")
        units = _df_str_col(df, "measurement_unit")
        vstats = _df_str_col(df, "value_status", "observed")
        eligs = _df_str_col(df, "eligibility_status", "admitted")
        parents_raw = _df_str_col(df, "parent_protein_raw")
        lod_bases = _df_str_col(df, "lod_basis")
        insts = _df_str_col(df, "instrument")
        acqs = _df_str_col(df, "acquisition_mode")
        ims = _df_str_col(df, "ion_mobility_mode")
        frags = _df_str_col(df, "fragmentation")
        alks = _df_str_col(df, "alkylation_state")
        preps = _df_str_col(df, "prep_protocol")
        ses = _df_str_col(df, "search_engine")
        evs = _df_str_col(df, "ms_id_evidence")
        qevs = _df_str_col(df, "quant_evidence_type")
        fdrs = _df_str_col(df, "fdr_tier")
        mbrs = (
            df["is_match_between_runs"].tolist()
            if "is_match_between_runs" in df.columns
            else [None] * n
        )
        imps = df["is_imputed"].tolist() if "is_imputed" in df.columns else [None] * n
        vals = (
            [_opt_float(v) for v in df["quantitative_value"].tolist()]
            if "quantitative_value" in df.columns
            else [None] * n
        )
        lods = (
            [_opt_float(v) for v in df["lod_value"].tolist()]
            if "lod_value" in df.columns
            else [None] * n
        )
        lloqs = (
            [_opt_float(v) for v in df["lloq_value"].tolist()]
            if "lloq_value" in df.columns
            else [None] * n
        )
        charges = (
            [_parse_charge_int8(v) for v in df["precursor_charge"].tolist()]
            if "precursor_charge" in df.columns
            else [None] * n
        )
        psms = (
            [_opt_int(v) for v in df["n_supporting_psms"].tolist()]
            if "n_supporting_psms" in df.columns
            else [None] * n
        )
        qvals = (
            [_opt_float(v) for v in df["identification_qvalue"].tolist()]
            if "identification_qvalue" in df.columns
            else [None] * n
        )
        pep_errs = (
            [_opt_float(v) for v in df["identification_pep"].tolist()]
            if "identification_pep" in df.columns
            else [None] * n
        )
        rts = (
            [_opt_float(v) for v in df["retention_time_min"].tolist()]
            if "retention_time_min" in df.columns
            else [None] * n
        )
        irts = [_opt_float(v) for v in df["irt"].tolist()] if "irt" in df.columns else [None] * n
        irt_preds = (
            [_opt_float(v) for v in df["irt_predicted"].tolist()]
            if "irt_predicted" in df.columns
            else [None] * n
        )
        im_k0s = (
            [_opt_float(v) for v in df["ion_mobility_inv_k0"].tolist()]
            if "ion_mobility_inv_k0" in df.columns
            else [None] * n
        )
        log2_fcs = (
            [_opt_float(v) for v in df["log2_fc_vs_control"].tolist()]
            if "log2_fc_vs_control" in df.columns
            else [None] * n
        )
        adj_ps = (
            [_opt_float(v) for v in df["adj_pvalue"].tolist()]
            if "adj_pvalue" in df.columns
            else [None] * n
        )
        temps = (
            [_opt_float(v) for v in df["temperature_c"].tolist()]
            if "temperature_c" in df.columns
            else [None] * n
        )
        incubs = (
            [_opt_float(v) for v in df["incubation_time_min"].tolist()]
            if "incubation_time_min" in df.columns
            else [None] * n
        )

        ov_flags = overlap_index.flags_for_list(peps)

        # Split rows cleanly into MHC-eluted MS vs bulk/synthetic/non-MHC MS.
        buckets: dict[str, dict[str, list[Any]]] = {
            "mhc": defaultdict(list),
            "bulk": defaultdict(list),
        }
        ev_cache: dict[tuple[str, str, bool, bool, str], str] = {}

        for i in range(n):
            pool = pools[i]
            is_bulk = _is_bulk_or_non_mhc_pool(pool)
            b = buckets["bulk" if is_bulk else "mhc"]

            ds = ds_l[i]
            if is_bulk:
                mids: list[int] = []
                res_stat = "untyped_mhc"
                cat_cls = ""
            else:
                aset_tok = asets[i].strip()
                res = allele_cache.get(aset_tok)
                if res is None:
                    res = mhc_builder.resolve_allele_set(aset_tok, is_untyped_modality=True)
                    allele_cache[aset_tok] = res
                mids, res_stat, cat_cls = res

            # Include technical_replicate when run_id is absent/shared so distinct MS injections
            # keep distinct sample_ids and LoD bounds (#1773).
            inj_tok = run_ids[i] or (f"{reps[i]}:{tech_reps[i]}" if tech_reps[i] else reps[i])
            t_suf = f":T{temps[i]}" if temps[i] is not None else ""
            i_suf = f":I{incubs[i]}" if incubs[i] is not None else ""
            skey = (
                f"qms:{ds}:{sids_raw[i] or smpl_lbls[i]}:{cids[i]}:{inj_tok}:{pool}:"
                f"{acqs[i]}{t_suf}{i_suf}"
            )
            if not is_bulk and not mids and clines[i]:
                q_mhc_cls_fb = cat_cls or _normalize_mhc_class_str(mclss[i])
                q_is_mono_fb = mcons[i].strip().lower() in {
                    "mhc_transfectant",
                    "soluble_mhc",
                    "single_chain_trimer",
                }
                fb_aset = _fallback_cell_line_mhc_alleles(
                    clines[i],
                    q_mhc_cls_fb,
                    aset_tok,
                    is_monoallelic=q_is_mono_fb,
                    perturbation_target=perts[i],
                    perturbation_mode=pmodes[i],
                    sample_key=skey,
                )
                if fb_aset:
                    res_fb = allele_cache.get(fb_aset)
                    if res_fb is None:
                        res_fb = mhc_builder.resolve_allele_set(fb_aset, is_untyped_modality=True)
                        allele_cache[fb_aset] = res_fb
                    if res_fb[0]:
                        mids, res_stat, cat_cls = res_fb
            ekey = (evs[i], qevs[i], mbrs[i] is True, imps[i] is True, vstats[i])
            row_id_ev = ev_cache.get(ekey)
            if row_id_ev is None:
                row_id_ev = normalize_ms_id_evidence(
                    evs[i],
                    quant_ev=qevs[i],
                    is_mbr=mbrs[i],
                    is_imputed=imps[i],
                    value_status=vstats[i],
                )
                ev_cache[ekey] = row_id_ev

            sid = samples.lookup(skey)
            if sid is None:
                # Per-peptide targets can differ within a single quantitative
                # injection. Resolve the union before writing any inherited IDs.
                row_targets = mids
                if not is_bulk and len(sample_targets[skey]) > 1:
                    targets = ";".join(sorted(sample_targets[skey]))
                    mids, res_stat, cat_cls = mhc_builder.resolve_allele_set(
                        targets, is_untyped_modality=True
                    )
                pm = pmids[i]
                yr = (
                    (pmid_to_year.get(pm) if pm is not None else None)
                    or _extract_year_from_text(slabels[i])
                    or _extract_year_from_text(ds)
                )
                q_is_synth = (
                    pool.lower() in _SYNTHETIC_POOLS
                    or pways[i].strip().lower() == "synthetic_ms_library"
                )
                ms_scope = (
                    "synthetic_library"
                    if q_is_synth
                    else ("bulk_shotgun" if is_bulk else "mhc_elution")
                )
                scov = samples.ms_proto_by_sid.get(ms_sids[i])
                pcov = (
                    (samples.ms_proto_by_pmid.get(pm) or curated_proto_by_pmid.get(pm))
                    if (pm is not None and not is_bulk)
                    else None
                )
                q_reg = qms_registry.get(ds) or {}
                q_pool_ov = (q_reg.get("pool_overrides") or {}).get(pool) or {}
                q_arm_ov = (q_reg.get("arm_metadata") or {}).get(cids[i]) or {}

                def _reg_val(
                    field_name: str,
                    *,
                    inherit_study_on_bulk: bool = True,
                    _ao=q_arm_ov,
                    _po=q_pool_ov,
                    _rg=q_reg,
                    _is_bulk=is_bulk,
                ) -> Any:
                    if field_name in _ao and _ao[field_name] is not None:
                        return _ao[field_name]
                    if field_name in _po and _po[field_name] is not None:
                        return _po[field_name]
                    if (inherit_study_on_bulk or not _is_bulk) and _rg.get(field_name) is not None:
                        return _rg[field_name]
                    return None

                def _reg_str(
                    field_name: str,
                    *,
                    inherit_study_on_bulk: bool = True,
                ) -> str:
                    val = _reg_val(field_name, inherit_study_on_bulk=inherit_study_on_bulk)
                    return str(val).strip() if val is not None else ""

                def _fb(ax_name: str, val: str, _sc=scov, _pc=pcov) -> str:
                    if val != "unknown":
                        return val
                    if _sc is not None and _sc.get(ax_name, "unknown") not in {"", "unknown"}:
                        return str(_sc[ax_name])
                    if _pc is not None and _pc.get(ax_name, "unknown") not in {"", "unknown"}:
                        return str(_pc[ax_name])
                    return "unknown"

                sch = _fb(
                    "ms_acquisition_scheme", normalize_ms_acquisition_scheme(acqs[i], qmeths[i])
                )
                paradigm = acquisition_scheme_to_paradigm(sch)
                an_fam = _fb("ms_analyzer_family", normalize_ms_analyzer_family(insts[i]))
                im_mode = _fb(
                    "ms_ion_mobility", normalize_ms_ion_mobility(ims[i], insts[i], acqs[i])
                )
                frag_m = _fb("ms_fragmentation_mode", normalize_ms_fragmentation_mode(frags[i]))
                if is_bulk:
                    # Do not apply mhc_elution lysis-only curation to matched tryptic bulk arms (#1792).
                    alk_s = normalize_ms_alkylation_state(alks[i])
                    red_r = "unknown"
                    alk_t = "unknown"
                else:
                    alk_s, red_r, alk_t = _resolve_curated_ms_chemistry(
                        pm,
                        _fb("ms_alkylation_state", normalize_ms_alkylation_state(alks[i])),
                        _fb("ms_reduction_reagent", "unknown"),
                        _fb("ms_alkylation_timing", "unknown"),
                    )
                raw_lbl = _reg_str("labeling")
                lbl_c = _fb(
                    "ms_labeling_chemistry", normalize_ms_labeling_chemistry(raw_lbl, qmeths[i])
                )
                prep_p = _fb("ms_prep_protocol", normalize_ms_prep_protocol(preps[i], pool))
                raw_smode = _reg_str("search_mode", inherit_study_on_bulk=False)
                smode = _fb("ms_search_mode", normalize_ms_search_mode(raw_smode, ses[i], sch))
                if (
                    not is_bulk
                    and not raw_smode
                    and pcov is not None
                    and pcov.get("ms_search_mode") == "direct_dia"
                    and paradigm in {"dia", "mixed", "unknown"}
                ):
                    smode = "direct_dia"
                raw_rescore = _reg_str("rescoring_method", inherit_study_on_bulk=False)
                rescore = normalize_ms_rescoring_method(ses[i], "", raw_rescore)
                # Preserve explicit arm/pool/study rescoring_method="none", while allowing an
                # unannotated FragPipe/MSFragger arm (raw_rescore=="", inferred "none") to inherit
                # verified sample/PMID rescoring defaults (#1851).
                if not raw_rescore and rescore in {"", "unknown", "none"}:
                    cur_res = ""
                    if scov is not None and scov.get("ms_rescoring_method", "unknown") not in {
                        "",
                        "unknown",
                        "none",
                    }:
                        cur_res = str(scov["ms_rescoring_method"])
                    elif pcov is not None and pcov.get("ms_rescoring_method", "unknown") not in {
                        "",
                        "unknown",
                        "none",
                    }:
                        cur_res = str(pcov["ms_rescoring_method"])
                    if cur_res:
                        rescore = cur_res
                    elif rescore == "unknown":
                        rescore = _fb("ms_rescoring_method", rescore)
                raw_qion = _reg_str("quant_ion_source", inherit_study_on_bulk=False)
                qion = _fb(
                    "ms_quant_ion_source",
                    normalize_ms_quant_ion_source(raw_qion, quant_method=qmeths[i], labeling=lbl_c),
                )
                raw_wtier = _reg_str("dia_window_tier", inherit_study_on_bulk=False)
                raw_wwidth = _reg_val("dia_window_width_th", inherit_study_on_bulk=False)
                if raw_wwidth is None and not is_bulk and pcov is not None:
                    raw_wwidth = pcov.get("ms_dia_window_width_th")
                if not raw_wtier and not is_bulk and pcov is not None:
                    raw_wtier = str(pcov.get("ms_dia_window_tier") or "")
                win_tier, win_width = derive_ms_dia_window_tier(
                    raw_wtier, raw_wwidth, scheme=sch, paradigm=paradigm
                )
                raw_lib_prov = _reg_str("library_provenance", inherit_study_on_bulk=False)
                lib_prov = _fb(
                    "ms_library_provenance",
                    normalize_ms_library_provenance(
                        raw_lib_prov, search_mode=smode, paradigm=paradigm
                    ),
                )
                raw_bpf = _reg_str("binding_post_filter", inherit_study_on_bulk=False)
                bpf = _fb(
                    "ms_binding_post_filter",
                    normalize_ms_binding_post_filter(raw_bpf),
                )
                mhc_cls = "" if is_bulk else (cat_cls or _normalize_mhc_class_str(mclss[i]))
                sp_apc = _normalize_species_str(orgs[i] or msps[i])
                sp_mhc = "" if is_bulk else _normalize_species_str(msps[i] or orgs[i])
                sp_ant = _normalize_species_str(sorgs[i] or orgs[i] or msps[i])

                matched_bundle_sid = samples.bundle_ms_sid_map.get(ms_sids[i])
                matched_row = (
                    samples.row(matched_bundle_sid) if matched_bundle_sid is not None else None
                )
                q_is_mono_construct = mcons[i].strip().lower() in {
                    "mhc_transfectant",
                    "soluble_mhc",
                    "single_chain_trimer",
                }
                is_mono_q = (
                    False
                    if is_bulk
                    else (
                        bool(matched_row["is_monoallelic"])
                        if matched_row is not None
                        else (len(mids) == 1 and q_is_mono_construct)
                    )
                )
                has_pred_q = (
                    bool(matched_row["has_predicted_restriction"])
                    if (matched_row is not None and not is_bulk)
                    else False
                )
                explicit_comp_q = (
                    ""
                    if is_bulk
                    else str(
                        q_arm_ov.get("mhc_allele_set_completeness")
                        or q_pool_ov.get("mhc_allele_set_completeness")
                        or ""
                    ).strip()
                )
                comp_q = (
                    "untyped"
                    if is_bulk
                    else (
                        explicit_comp_q
                        if explicit_comp_q
                        else (
                            str(matched_row["mhc_allele_set_completeness"])
                            if (
                                matched_row is not None
                                and matched_row["mhc_allele_set_completeness"]
                            )
                            else ("complete" if mids else "untyped")
                        )
                    )
                )
                tres_q = (
                    ""
                    if is_bulk
                    else (
                        str(matched_row["mhc_typing_resolution"])
                        if (matched_row is not None and matched_row["mhc_typing_resolution"])
                        else (
                            "single_allele" if len(mids) == 1 else ("multi_allele" if mids else "")
                        )
                    )
                )
                pair_q = (
                    ""
                    if is_bulk
                    else (
                        str(matched_row["allele_pairing_status"]) if matched_row is not None else ""
                    )
                )
                clocus_q = (
                    ""
                    if is_bulk
                    else (str(matched_row["mhc_capture_locus"]) if matched_row is not None else "")
                )
                cclone_q = (
                    ""
                    if is_bulk
                    else (
                        ip_abs[i]
                        or (str(matched_row["capture_clone"]) if matched_row is not None else "")
                    )
                )
                fdr_q = normalize_ms_fdr_tier(
                    fdrs[i] or (str(matched_row["fdr_tier"]) if matched_row is not None else "")
                )
                fdr_lvl_q = normalize_ms_fdr_level(
                    str(matched_row["fdr_level"]) if matched_row is not None else ""
                )
                spec_ctx_q = (
                    list(matched_row["specimen_context"])
                    if matched_row is not None
                    else (["cell_line"] if clines[i] else [])
                )

                q_cyto = str(matched_row["cytokines"]) if matched_row is not None else ""
                q_is_perturbed = q_is_mono_construct or any(
                    _is_active_perturbation(val) for val in (perts[i], pmodes[i], abs_m[i], q_cyto)
                )
                if (
                    pool.lower() in _SYNTHETIC_POOLS
                    or pways[i].strip().lower() == "synthetic_ms_library"
                ):
                    q_expr_prof, q_expr_tier, q_expr_backend, q_bulk_prof = "", 6, "none", ""
                else:
                    q_alleles = (
                        [mhc_id_to_allele[mid] for mid in mids if mid in mhc_id_to_allele]
                        if mhc_id_to_allele
                        else []
                    )
                    q_lbl = smpl_lbls[i] or clines[i] or sids_raw[i]
                    res_prof, res_tier, res_backend = samples.resolve_expression(
                        species_apc=sp_apc,
                        sample_label=q_lbl,
                        cell_line_name=clines[i],
                        source_tissue=tissues[i],
                        pmid=pm,
                        engineered=True if q_is_perturbed else None,
                        mhc_alleles=q_alleles,
                        perturbation=perts[i],
                        cytokines=q_cyto,
                    )
                    m_prof = (
                        str(matched_row["expression_profile_id"]) if matched_row is not None else ""
                    )
                    m_backend = (
                        str(matched_row["expression_backend"])
                        if matched_row is not None
                        else "none"
                    )
                    m_tier = (
                        int(matched_row["expression_match_tier"]) if matched_row is not None else 6
                    )
                    if q_is_perturbed and m_tier == 1:
                        m_tier = 2
                    m_ok = bool(m_prof) and _profile_species_compatible(m_backend, sp_apc, m_prof)
                    if res_prof and (
                        not m_ok or res_backend == "study_rnaseq" or res_tier <= m_tier
                    ):
                        q_expr_prof, q_expr_tier, q_expr_backend = res_prof, res_tier, res_backend
                    elif m_ok:
                        q_expr_prof, q_expr_tier, q_expr_backend = m_prof, m_tier, m_backend
                    else:
                        q_expr_prof, q_expr_tier, q_expr_backend = "", 6, "none"
                    q_bulk_prof = (
                        str(matched_row["bulk_protein_profile_id"])
                        if (matched_row is not None and _is_human_species(sp_apc))
                        else ""
                    ) or samples.resolve_bulk_protein_profile(
                        species_apc=sp_apc,
                        sample_label=q_lbl,
                        cell_line_name=clines[i],
                        expression_profile_id=q_expr_prof,
                    )

                raw_q_pw = pways[i].strip().lower()
                if q_is_synth or is_bulk:
                    q_pw = "none_non_mhc"
                elif raw_q_pw in {"", "endogenous_whole_cell", "endogenous_mhc_presentation"}:
                    q_pw = "endogenous_mhc_presentation"
                elif raw_q_pw in PROCESSING_PATHWAY_VALUES:
                    q_pw = raw_q_pw
                else:
                    q_pw = "endogenous_mhc_presentation"

                s_id_ev = sample_agg_ev.get(skey, row_id_ev)
                if s_id_ev in {"", "unknown"} and skey in sample_has_detected:
                    # Fall back to curated study-level or matched-bundle MS ID evidence
                    # when detected rows carry unreported per-row evidence (#1855).
                    reg_ev_raw = str(
                        q_arm_ov.get("ms_id_evidence")
                        or q_pool_ov.get("ms_id_evidence")
                        or ("" if is_bulk else (q_reg.get("ms_id_evidence") or ""))
                    ).strip()
                    reg_ev = (
                        normalize_ms_id_evidence(reg_ev_raw, value_status="observed")
                        if reg_ev_raw
                        else "unknown"
                    )
                    if reg_ev not in {"", "unknown", "unobserved"}:
                        s_id_ev = reg_ev
                    elif matched_row is not None:
                        m_ev = str(matched_row.get("ms_id_evidence") or "")
                        if m_ev not in {"", "unknown", "unobserved"}:
                            s_id_ev = m_ev
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else f"qms:{ds}",
                    dataset_id=ds,
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_apc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    expression_profile_id=q_expr_prof,
                    expression_match_tier=q_expr_tier,
                    expression_backend=q_expr_backend,
                    bulk_protein_profile_id=q_bulk_prof,
                    mhc_ids=mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    is_monoallelic=is_mono_q and len(mids) <= 1,
                    has_predicted_restriction=has_pred_q,
                    mhc_allele_set_completeness=comp_q,
                    mhc_typing_resolution="multi_allele" if len(mids) > 1 else tres_q,
                    allele_pairing_status=pair_q,
                    mhc_capture_locus=clocus_q,
                    capture_clone=cclone_q,
                    fdr_tier=fdr_q,
                    fdr_level=fdr_lvl_q,
                    specimen_context=spec_ctx_q,
                    processing_pathway=q_pw,
                    active_machinery=act_m[i],
                    absent_machinery=abs_m[i],
                    perturbation_target=perts[i],
                    perturbation_mode=pmodes[i],
                    ms_scope=ms_scope,
                    ms_acquisition_scheme=sch,
                    ms_acquisition_paradigm=paradigm,
                    ms_analyzer_family=an_fam,
                    ms_ion_mobility=im_mode,
                    ms_fragmentation_mode=frag_m,
                    ms_alkylation_state=alk_s,
                    ms_reduction_reagent=red_r,
                    ms_alkylation_timing=alk_t,
                    ms_labeling_chemistry=lbl_c,
                    ms_prep_protocol=prep_p,
                    ms_search_mode=smode,
                    ms_rescoring_method=rescore,
                    ms_id_evidence=s_id_ev,
                    ms_quant_ion_source=qion,
                    ms_dia_window_tier=win_tier,
                    ms_dia_window_width_th=win_width,
                    ms_library_provenance=lib_prov,
                    ms_binding_post_filter=bpf,
                    assay_preparation=(
                        "purified" if q_is_synth else ("lysate" if is_bulk else "cellular")
                    ),
                    assay_mechanism="mass_spectrometry",
                    assay_detector="lc_ms_ms",
                    delivery_mode=(
                        "synthetic_peptide_library"
                        if q_is_synth
                        else (
                            "exogenous_peptide"
                            if q_pw == "exogenous_peptide_loading"
                            else "endogenous"
                        )
                    ),
                    temperature_c=temps[i],
                    incubation_time_min=incubs[i],
                )
                mids = row_targets
            sample_row = samples.row(sid)
            oid = next(obs_counter)
            pep = peps[i]
            pf_str = _resolve_proforma_cached(
                pep, mods_raw[i], ptm_cache, existing_proforma=pf_existing[i]
            )
            vs_low = vstats[i].strip().lower()
            is_det = vs_low == "observed"
            lod_v = lods[i] if lods[i] is not None else lloqs[i]
            is_blod = vs_low in {"below_lod", "below_lloq"} or (
                vs_low in {"missing", "zero_reported"} and lod_v is not None
            )

            row_mhc: list[int] | None
            if is_bulk:
                row_mhc = []
            elif mids == sample_row["mhc_ids"] or not mids:
                row_mhc = None
            else:
                row_mhc = mids

            raw_elig = eligs[i].strip() or "admitted"
            parent_str = parents_raw[i].strip()
            qkind_str = qkinds[i].strip()
            qscale_str = qscales[i].strip()
            unit_str = units[i].strip()
            emit_val = _linearize_ms_quantity(
                vals[i],
                quantity_scale=qscale_str,
                quantity_kind=qkind_str,
                measurement_unit=unit_str,
                value_status=vstats[i],
            )
            emit_lod = _linearize_ms_quantity(
                lod_v,
                quantity_scale=qscale_str,
                quantity_kind=qkind_str,
                measurement_unit=unit_str,
                value_status="observed",
            )
            was_linearized = (
                qscale_str.lower() in {"log2", "log10"}
                and qkind_str.lower() != "log2_fold_change"
                and "log2" not in unit_str.lower()
                and "log10" not in unit_str.lower()
                and unit_str.lower() != "fold_change"
            )
            emit_unit = (
                ""
                if (emit_val is None and emit_lod is None and unit_str.lower() in {"", "unknown"})
                else unit_str
            )
            if _is_biognosys_irt_protein(parent_str):
                elig_val = "technical_standard_irt"
            elif raw_elig == "admitted" and (
                pool.endswith("_differential_contrast") or qkind_str == "log2_fold_change"
            ):
                elig_val = "differential_summary"
            else:
                elig_val = raw_elig
            is_contam = (
                elig_val.lower() in _CONTAMINANT_ELIGIBILITY_STATUSES
                or _is_biognosys_irt_protein(parent_str)
            )
            pg_id = parent_str if not pep else ""
            is_prim = bool(primary_winner_flags[rg_offsets[rg] + i])

            b["obs_id"].append(oid)
            b["sample_id"].append(sid)
            b["peptide"].append(pep)
            b["peptide_proforma"].append(pf_str)
            b["mhc_ids"].append(row_mhc)
            b["source_record_id"].append(srec_ids[i] or mids_rec[i] or f"qms:{oid}")
            b["training_set_overlap"].append(ov_flags[i])
            b["is_primary_precursor"].append(is_prim)
            b["detected"].append(is_det)
            b["is_potential_contaminant"].append(is_contam)
            b["ms_id_evidence"].append(row_id_ev)
            b["ms_confidence_tier"].append(fdrs[i])
            b["n_psms"].append(psms[i])
            b["qvalue"].append(qvals[i])
            b["pep"].append(pep_errs[i])
            b["intensity"].append(emit_val)
            b["intensity_unit"].append(emit_unit)
            b["is_below_lod"].append(is_blod)
            b["lod_value"].append(emit_lod)
            b["lod_basis"].append(lod_bases[i])
            b["precursor_charge"].append(charges[i])
            b["retention_time_min"].append(rts[i])
            b["irt"].append(irts[i])
            b["irt_predicted"].append(irt_preds[i])
            b["ion_mobility_inv_k0"].append(im_k0s[i])
            b["source_measurement_id"].append(mids_rec[i])
            b["measured_pool"].append(pool)
            b["eligibility_status"].append(elig_val)
            b["quant_evidence_type"].append(qevs[i])
            b["quantity_kind"].append(qkind_str)
            b["protein_group_id"].append(pg_id)

            if not is_bulk:
                samples.record_mhc_ms_obs(
                    sid,
                    pf_str,
                    has_rt=(rts[i] is not None),
                    has_im=(im_k0s[i] is not None),
                )

            _record_peptide_species(peptides_by_species, pep, sorgs[i], sample_row)

            if ds in contrast_datasets:
                contrast_records.append(
                    _QmsContrastRow(
                        dataset_id=ds,
                        obs_id=oid,
                        sample_id=sid,
                        measured_pool=pool,
                        acquisition_mode=acqs[i],
                        ms_acquisition_scheme=str(sample_row["ms_acquisition_scheme"]),
                        sample_label=smpl_lbls[i],
                        biological_replicate=reps[i],
                        condition_id=cids[i],
                        control_condition_id=ctrl_cids[i],
                        contrast_group_id=cgs[i],
                        perturbation_target=perts[i],
                        processing_pathway=pways[i],
                        quantity_scale=("raw" if was_linearized else qscale_str),
                        unit=emit_unit,
                        peptide=pep,
                        peptide_proforma=pf_str,
                        mhc_ids=mids,
                        value=emit_val,
                        lod_value=emit_lod,
                        value_status=vstats[i],
                        log2_fc_vs_control=log2_fcs[i],
                        q_value=adj_ps[i],
                        protein_group_id=pg_id,
                        quantity_kind=qkind_str,
                        stable_key=mids_rec[i] or srec_ids[i],
                        perturbation_mode=pmodes[i],
                        ms_search_mode=str(sample_row["ms_search_mode"]),
                        search_engine=ses[i],
                    )
                )

        for bname, target_writer in (("mhc", mhc_writer), ("bulk", bulk_writer)):
            b = buckets[bname]
            bn = len(b["obs_id"])
            if bn == 0:
                continue
            tbl = pa.Table.from_arrays(
                [
                    pa.array(b["obs_id"], type=pa.int64()),
                    pa.array(b["sample_id"], type=pa.int32()),
                    pa.array(b["peptide"], type=pa.string()),
                    pa.array(b["peptide_proforma"], type=pa.string()),
                    pa.array([""] * bn, type=pa.string()),
                    pa.array(b["mhc_ids"], type=pa.list_(pa.int32())),
                    pa.array(b["source_record_id"], type=pa.string()),
                    pa.array(b["training_set_overlap"], type=pa.list_(pa.string())),
                    pa.array(b["is_primary_precursor"], type=pa.bool_()),
                    pa.array(b["detected"], type=pa.bool_()),
                    pa.array([False] * bn, type=pa.bool_()),
                    pa.array(b["is_potential_contaminant"], type=pa.bool_()),
                    pa.array(b["ms_id_evidence"], type=pa.string()),
                    pa.array(b["ms_confidence_tier"], type=pa.string()),
                    pa.array(b["n_psms"], type=pa.int32()),
                    pa.array(b["qvalue"], type=pa.float32()),
                    pa.array(b["pep"], type=pa.float32()),
                    pa.nulls(bn, type=pa.int16()),
                    pa.nulls(bn, type=pa.int16()),
                    pa.array(b["intensity"], type=pa.float64()),
                    pa.array(b["intensity_unit"], type=pa.string()),
                    pa.array(b["is_below_lod"], type=pa.bool_()),
                    pa.array(b["lod_value"], type=pa.float64()),
                    pa.array(b["lod_basis"], type=pa.string()),
                    pa.array(b["precursor_charge"], type=pa.int8()),
                    pa.array(b["retention_time_min"], type=pa.float32()),
                    pa.array(b["irt"], type=pa.float32()),
                    pa.array(b["irt_predicted"], type=pa.float32()),
                    pa.array(b["ion_mobility_inv_k0"], type=pa.float32()),
                    pa.nulls(bn, type=pa.float32()),
                    pa.array(b["source_measurement_id"], type=pa.string()),
                    pa.array(b["measured_pool"], type=pa.string()),
                    pa.array(b["eligibility_status"], type=pa.string()),
                    pa.array(b["quant_evidence_type"], type=pa.string()),
                    pa.array(b["quantity_kind"], type=pa.string()),
                    pa.array(b["protein_group_id"], type=pa.string()),
                ],
                schema=MS_PEPTIDES_SCHEMA,
            )
            target_writer.write(tbl)
            if bname == "mhc":
                n_mhc_out += bn
            else:
                n_bulk_out += bn
        del df
    return n_mhc_out, n_bulk_out


_STABILITY_RM_HINT_RE = re.compile(
    r"half\s*life|temperature|off\s*rate|on\s*rate|dissociation\s*rate|association\s*rate|sds",
    re.IGNORECASE,
)
_DM_COMMENT_HINT_RE = re.compile(r"\b(?:hla-?dm|h2-?dm|\bdm\b|hla-?do|tapbpr|tapasin)\b", re.I)


def _catalyst_to_machinery(catalyst_context: str, mhc_class: str) -> tuple[str, str]:
    """Map biophysical ``catalyst_context`` to ``(active_machinery, absent_machinery)``."""
    ctx = catalyst_context.strip().lower()
    if ctx == "hla_dm":
        return "HLA-DM", ""
    if ctx == "hla_dm_do":
        return "HLA-DM;HLA-DO", ""
    if ctx == "tapbpr":
        return "TAPBPR", ""
    if ctx == "tapasin":
        return "TAPBP", ""
    if ctx == "none" and mhc_class == "II":
        return "", "HLA-DM"
    return "", ""


_MOLAR_UNIT_TO_NM: dict[str, float] = {
    "nM": 1.0,
    "nm": 1.0,
    "pM": 1e-3,
    "pm": 1e-3,
    "fM": 1e-6,
    "fm": 1e-6,
    "uM": 1e3,
    "um": 1e3,
    "µM": 1e3,
    "μM": 1e3,
    "mM": 1e6,
    "M": 1e9,
}

_TIME_UNIT_TO_HOURS: dict[str, float] = {
    "min": 1.0 / 60.0,
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "s": 1.0 / 3600.0,
    "sec": 1.0 / 3600.0,
    "secs": 1.0 / 3600.0,
    "second": 1.0 / 3600.0,
    "seconds": 1.0 / 3600.0,
    "h": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "hour": 1.0,
    "hours": 1.0,
    "d": 24.0,
    "day": 24.0,
    "days": 24.0,
}

_ENDPOINT_TO_PROTOCOL_FAMILY: dict[str, str] = {
    "ic50": "literal_ic50",
    "kd_ic50": "kd_ic50",
    "kd_ec50": "kd_ec50",
    "ec50": "ec50",
    "kd": "kd",
}


def _resolve_source_reference_id(
    reference_iri: str,
    pmid: int | None,
    submission_id: str,
    *,
    doi: str = "",
) -> str:
    """Resolve a stable reference-level identifier without fabricating studies from source names (#1839).

    Retains the original IEDB ``reference_iri`` even when a ``pmid`` is also present so
    downstream consumers can group by literature reference or IEDB submission cleanly.
    """
    ref = reference_iri.strip()
    if ref:
        return ref
    if pmid is not None:
        return f"pmid:{pmid}"
    sub = submission_id.strip()
    if sub:
        return f"iedb_submission:{sub}"
    doi_clean = doi.strip()
    if doi_clean:
        return f"doi:{doi_clean}"
    return ""


class _BindingProtocolMatcher:
    """Match rows unambiguously against ``binding_assay_protocol_registry.json`` (#721, #785, #1839)."""

    def __init__(self) -> None:
        self._by_pmid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        try:
            contract = binding_protocol_registry_contract()
        except Exception:
            return
        for proto in contract.get("protocols") or []:
            src = proto.get("source") or {}
            pm = src.get("pmid")
            if isinstance(pm, int):
                scope = proto.get("scope") or {}
                self._by_pmid[pm].append(
                    {
                        "protocol_id": str(proto["protocol_id"]),
                        "methods": frozenset(
                            str(x).strip() for x in (scope.get("allowed_methods") or [])
                        ),
                        "families": frozenset(
                            str(x).strip() for x in (scope.get("allowed_endpoint_families") or [])
                        ),
                        "classes": frozenset(
                            str(x).strip().upper() for x in (scope.get("allowed_mhc_classes") or [])
                        ),
                        "alleles": frozenset(
                            str(x).strip() for x in (scope.get("allowed_alleles") or [])
                        ),
                    }
                )

    def match(
        self,
        *,
        pmid: int | None,
        assay_method: str,
        endpoint: str,
        mhc_class: str,
        alleles: Sequence[str],
    ) -> str:
        if pmid is None:
            return ""
        cands = self._by_pmid.get(pmid)
        if not cands:
            return ""
        meth = assay_method.strip()
        fam = _ENDPOINT_TO_PROTOCOL_FAMILY.get(endpoint, endpoint)
        cls = mhc_class.strip().upper()
        matched: list[str] = []
        for entry in cands:
            if entry["methods"] and meth not in entry["methods"]:
                continue
            if entry["families"] and fam not in entry["families"]:
                continue
            if entry["classes"] and cls not in entry["classes"]:
                continue
            if entry["alleles"] and (
                not alleles or not all(a in entry["alleles"] for a in alleles)
            ):
                continue
            matched.append(entry["protocol_id"])
        return matched[0] if len(matched) == 1 else ""


def _map_binding_endpoint(
    response_measured: str,
    raw_unit: str,
    quant_val: float | None,
    qual_val: str,
    source: str,
    *,
    measured_complex_target: str = "",
    reviewed_unit_status: str = "",
) -> tuple[str, float | None, str, str, float]:
    """Normalize binding.parquet row into ``(endpoint, value, unit, unit_review_status, scale)``.

    ``scale`` is the multiplicative conversion factor from submitted ``raw_unit`` to
    canonical ``unit`` so callers can convert ``raw_value``, ``value_lower``, and
    ``value_upper`` together (#1837).
    """
    rm = response_measured.strip().lower()
    u = raw_unit.strip()
    u_low = u.lower()
    target = measured_complex_target.strip().lower()
    qc_override = (
        reviewed_unit_status.strip()
        if reviewed_unit_status.strip() not in {"", "not_unit_reviewed", "verified"}
        else ""
    )

    def _finish(
        ep: str, val: float | None, unit: str, status: str, scale: float = 1.0
    ) -> tuple[str, float | None, str, str, float]:
        return ep, val, unit, (qc_override or status), scale

    # Target-review overrides (#1223, #1718): never mix association on-rate half-times
    # (inverted sign, PMID 22394599) or TCR pentamer staining decay (PMID 22737070)
    # into pMHC dissociation half-life ``t_half``.
    if target == "pmhc_association_on_rate_half_time":
        if quant_val is not None:
            scale = _TIME_UNIT_TO_HOURS.get(u_low, 1.0)
            return _finish("t_half_association", quant_val * scale, "hours", "verified", scale)
        if qual_val in _QUAL_VALID:
            return _finish(
                "t_half_association",
                (1.0 if qual_val in _QUAL_POSITIVE else 0.0),
                "binary",
                "verified",
                1.0,
            )
    if target == "tcr_pmhc_avidity_pentamer_staining" and quant_val is not None:
        scale = _TIME_UNIT_TO_HOURS.get(u_low, 1.0)
        return (
            "tcr_multimer_decay_t_half",
            quant_val * scale,
            "hours",
            qc_override or "non_pmhc_stability_target_excluded",
            scale,
        )

    # Distinct SDS-PAGE dimer stability endpoint (#1783) — never merged into t_half or tm.
    if "sds" in rm and any(tok in rm for tok in ("dimer", "stabil", "resist")):
        if quant_val is not None:
            return _finish("sds_dimer_stability", quant_val, u or "fraction_sds_stable", "verified")
        if qual_val in _QUAL_VALID:
            return _finish(
                "sds_dimer_stability",
                (1.0 if qual_val in _QUAL_POSITIVE else 0.0),
                "binary",
                "verified",
            )

    # Qualitative binding rows that carry a unitless score (e.g. % binding with empty unit)
    # stay unified under endpoint="qualitative_binding" / unit="binary" when qual_val is valid.
    if "qualitative" in rm and not u and qual_val in _QUAL_VALID:
        return _finish(
            "qualitative_binding",
            (1.0 if qual_val in _QUAL_POSITIVE else 0.0),
            "binary",
            "verified",
        )

    if quant_val is not None:
        if "half life" in rm or "half-life" in rm or source == "netmhcstabpan":
            scale = _TIME_UNIT_TO_HOURS.get(u_low, 1.0)
            return _finish("t_half", quant_val * scale, "hours", "verified", scale)
        if "temperature" in rm or u in {"°C", "C"}:
            return _finish("tm", quant_val, "celsius", "verified", 1.0)
        if "off rate" in rm or "dissociation rate" in rm:
            if u_low in {"min^-1", "min-1", "1/min", "/min"}:
                scale = 1.0 / 60.0
                return _finish("k_off", quant_val * scale, "1/s", "verified", scale)
            if u_low in {"h^-1", "hr^-1", "1/h", "1/hr", "/h", "/hr"}:
                scale = 1.0 / 3600.0
                return _finish("k_off", quant_val * scale, "1/s", "verified", scale)
            if u_low in {"s^-1", "s-1", "1/s", "sec^-1", "1/sec", "/s", ""}:
                return _finish("k_off", quant_val, "1/s", "verified", 1.0)
            return _finish("k_off", quant_val, u, "verified", 1.0)
        if "on rate" in rm or "association rate" in rm:
            return _finish("k_on", quant_val, u or "nM^-1s^-1", "verified", 1.0)
        # Molar concentration conversion (nM, uM/µM, mM, M, pM, fM -> nM) so values
        # and interval bounds convert together (#1837).
        molar_scale = _MOLAR_UNIT_TO_NM.get(u)
        molar_unit = "nM" if (molar_scale is not None or not u) else u
        m_scale = molar_scale if molar_scale is not None else 1.0
        # Mixed molar affinity benchmarks (#1814: e.g. NetMHCIIpan-4.3 BA / Kim 2014
        # "molar binding affinity (mixed IC50/EC50/KD)") MUST precede substring checks
        # for "ic50" and "kd" so mixed compilations are never misrouted to "kd_ic50".
        if "molar binding affinity" in rm or "mixed ic50" in rm:
            return _finish("affinity_mixed", quant_val * m_scale, molar_unit, "verified", m_scale)
        if "ic50" in rm and "kd" in rm:
            return _finish("kd_ic50", quant_val * m_scale, molar_unit, "verified", m_scale)
        if "ec50" in rm and "kd" in rm:
            return _finish("kd_ec50", quant_val * m_scale, molar_unit, "verified", m_scale)
        if "ic50" in rm:
            return _finish("ic50", quant_val * m_scale, molar_unit, "verified", m_scale)
        if "ec50" in rm:
            return _finish("ec50", quant_val * m_scale, molar_unit, "verified", m_scale)
        if "dissociation constant" in rm or "kd" in rm:
            return _finish("kd", quant_val * m_scale, molar_unit, "verified", m_scale)
        if source == "kim2014":
            return _finish("affinity_mixed", quant_val * m_scale, molar_unit, "verified", m_scale)
        norm_rm = re.sub(r"\s+", "_", rm) if rm else "binding_value"
        return _finish(norm_rm, quant_val, u, ("verified" if u else "unreviewed"), 1.0)

    if qual_val in _QUAL_VALID:
        return _finish(
            "qualitative_binding",
            (1.0 if qual_val in _QUAL_POSITIVE else 0.0),
            "binary",
            "verified",
            1.0,
        )

    norm_rm = re.sub(r"\s+", "_", rm) if rm else "qualitative_binding"
    return _finish(norm_rm, None, u, "unreviewed", 1.0)


def _stream_binding_to_pmhc(
    *,
    binding_path: Path,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    mhc_id_to_allele: Mapping[int, str],
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    contrast_records: list[_ContrastRecord] | None = None,
    disposition_tracker: _BindingSourceDispositionTracker | None = None,
    resolution_stats: dict[str, Any] | None = None,
    non_peptidic_filtered: dict[str, int] | None = None,
) -> int:
    """Stream linear-peptide rows of ``binding.parquet`` (affinity + qualitative binding + stability) into ``pmhc_assays``."""
    if not binding_path.is_file():
        return 0
    pf = pq.ParquetFile(binding_path)
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "evidence_row_id",
            "peptide",
            "peptide_modifications",
            "ligand_type",
            "epitope_object_type_raw",
            "mhc_allele_set",
            "mhc_restriction",
            "reported_mhc_construct",
            "is_mutant_mhc",
            "mhc_class",
            "mhc_species",
            "source_organism",
            "pmid",
            "reference_iri",
            "submission_id",
            "reference_year",
            "source",
            "source_sha256",
            "provenance_id",
            "assay_iri",
            "source_record_id",
            "assay_method",
            "assay_comments",
            "assay_location_in_reference",
            "response_measured",
            "measurement_units",
            "measurement_inequality",
            "raw_qualifier",
            "qualifier_provenance",
            "censoring_evidence_status",
            "quantitative_value",
            "raw_stability_hours",
            "qualitative_measurement",
            "benchmark_partition",
            "is_non_peptide_ligand",
            "netmhciipan_cv_fold",
            "netmhciipan43_source_records",
            "netmhciipan43_overlap_status",
        )
        if c in avail
    ]
    n_emitted = 0
    allele_cache: dict[str, tuple[list[int], str, str]] = {}
    protocol_matcher = _BindingProtocolMatcher()
    rel_counts: Counter[str] = Counter()
    rev_status_counts: Counter[str] = Counter()
    qprov_counts: Counter[str] = Counter()
    distinct_ref_ids: set[str] = set()
    distinct_nopmid_ref_iris: set[str] = set()
    n_with_ref_id = 0
    n_nopmid_with_ref_iri = 0
    n_with_protocol_id = 0
    peptide_reviews: Counter[str] = Counter()

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want).to_pandas()
        n = len(df)
        if n == 0:
            continue

        # Target, unit, and versioned operator/interval reviews (#1142, #1223, #1392, #1837, #1838).
        target_rev = review_binding_targets(df)
        unit_rev = review_binding_units(df)
        op_res = resolve_release_binding_operators(df)
        measured_targets = _df_str_col(target_rev, "measured_complex_target")
        unit_rev_statuses = _df_str_col(unit_rev, "unit_review_status")
        del target_rev, unit_rev

        raw_peps = _df_str_col(df, "peptide")
        mods = _df_str_col(df, "peptide_modifications")
        ltypes = _df_str_col(df, "ligand_type")
        otypes = _df_str_col(df, "epitope_object_type_raw")
        asets = _df_str_col(df, "mhc_allele_set")
        mrests = _df_str_col(df, "mhc_restriction")
        constructs = _df_str_col(df, "reported_mhc_construct")
        is_muts = (
            df["is_mutant_mhc"].fillna(False).astype(bool).tolist()
            if "is_mutant_mhc" in df.columns
            else [False] * n
        )
        mclss = _df_str_col(df, "mhc_class")
        msps = _df_str_col(df, "mhc_species")
        sorgs = _df_str_col(df, "source_organism")
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        ref_iris = _df_str_col(df, "reference_iri")
        sub_ids = _df_str_col(df, "submission_id")
        years = (
            [_opt_int(v) for v in df["reference_year"].tolist()]
            if "reference_year" in df.columns
            else [None] * n
        )
        srcs = _df_str_col(df, "source", "iedb")
        src_shas = _df_str_col(df, "source_sha256")
        provs = _df_str_col(df, "provenance_id")
        iris = _df_str_col(df, "assay_iri")
        srecs = _df_str_col(df, "source_record_id")
        methods = _df_str_col(df, "assay_method")
        comments = _df_str_col(df, "assay_comments")
        resps = _df_str_col(df, "response_measured")
        munits = _df_str_col(df, "measurement_units")
        qprovs_in = _df_str_col(df, "qualifier_provenance")
        censor_evs_in = _df_str_col(df, "censoring_evidence_status")
        qvals = (
            [_opt_float(v) for v in df["quantitative_value"].tolist()]
            if "quantitative_value" in df.columns
            else [None] * n
        )
        stab_h = (
            [_opt_float(v) for v in df["raw_stability_hours"].tolist()]
            if "raw_stability_hours" in df.columns
            else [None] * n
        )
        quals = _df_str_col(df, "qualitative_measurement")
        bparts = _df_str_col(df, "benchmark_partition")
        non_peps = (
            df["is_non_peptide_ligand"].fillna(False).astype(bool).tolist()
            if "is_non_peptide_ligand" in df.columns
            else [False] * n
        )
        n43_folds = (
            [_opt_int(v) for v in df["netmhciipan_cv_fold"].tolist()]
            if "netmhciipan_cv_fold" in df.columns
            else [None] * n
        )
        n43_links = _df_str_col(df, "netmhciipan43_source_records")

        # Biophysical covariate extraction (#1783): run full stability covariate + study
        # backfill on stability/kinetic rows, and strict no-default parsing on non-stability
        # rows whose assay_comments mention HLA-DM/chaperones (e.g. IC50 +/- HLA-DM).
        ph_vals: list[float | None] = [None] * n
        temp_vals: list[float | None] = [None] * n
        incub_vals: list[float | None] = [None] * n
        cat_ctxs: list[str] = [""] * n
        cat_concs: list[float | None] = [None] * n

        stab_positions: list[int] = []
        dm_other_positions: list[int] = []
        for idx in range(n):
            if _STABILITY_RM_HINT_RE.search(resps[idx]) or srcs[idx] == "netmhcstabpan":
                stab_positions.append(idx)
            elif comments[idx] and _DM_COMMENT_HINT_RE.search(comments[idx]):
                dm_other_positions.append(idx)

        if stab_positions:
            stab_sub = attach_physical_assay_covariates(df.iloc[stab_positions], is_stability=True)
            sub_phs = stab_sub["assay_ph"].tolist()
            sub_temps = stab_sub["assay_temperature_c"].tolist()
            sub_incubs = stab_sub["incubation_time_min"].tolist()
            sub_cats = stab_sub["catalyst_context"].astype("string").fillna("").tolist()
            sub_concs = stab_sub["catalyst_conc_um"].tolist()
            for pos, pv, tv, iv, cc, cconc in zip(
                stab_positions, sub_phs, sub_temps, sub_incubs, sub_cats, sub_concs, strict=True
            ):
                ph_vals[pos] = _opt_float(pv)
                temp_vals[pos] = _opt_float(tv)
                incub_vals[pos] = _opt_float(iv)
                cat_ctxs[pos] = str(cc)
                cat_concs[pos] = _opt_float(cconc)
            del stab_sub

        if dm_other_positions:
            for pos in dm_other_positions:
                cov = extract_biophysical_covariates(
                    assay_method=methods[pos],
                    response_measured=resps[pos],
                    assay_comments=comments[pos],
                    source=srcs[pos],
                    mhc_class=mclss[pos],
                    allow_protocol_defaults=False,
                )
                ph_vals[pos] = cov.assay_ph
                temp_vals[pos] = cov.assay_temperature_c
                incub_vals[pos] = cov.incubation_time_min
                cat_ctxs[pos] = cov.catalyst_context
                cat_concs[pos] = cov.catalyst_conc_um

        obs_ids: list[int] = []
        sample_ids: list[int] = []
        peps_out: list[str] = []
        proformas: list[str] = []
        row_mhc_ids: list[list[int] | None] = []
        src_rec_ids: list[str] = []
        endpoints: list[str] = []
        values: list[float | None] = []
        qualifiers: list[str] = []
        units_out: list[str] = []
        is_blods: list[bool] = []
        lod_vals: list[float | None] = []
        rev_stats: list[str] = []
        qual_provs_out: list[str | None] = []
        meas_rels_out: list[str] = []
        val_lowers_out: list[float | None] = []
        val_uppers_out: list[float | None] = []
        lo_incs_out: list[bool | None] = []
        hi_incs_out: list[bool | None] = []
        raw_vals_out: list[float | None] = []
        raw_quals_out: list[str] = []
        prov_quals_out: list[str] = []
        op_rev_stats_out: list[str] = []
        op_revs_out: list[str] = []
        op_evs_out: list[str] = []
        src_cats_out: list[str] = []
        src_ref_ids_out: list[str] = []
        proto_ids_out: list[str] = []

        op_raw_qs = op_res["raw_qualifier"]
        op_res_qs = op_res["resolved_qualifier"]
        op_rels = op_res["measurement_relation"]
        op_vlos = op_res["value_lower_raw"]
        op_vhis = op_res["value_upper_raw"]
        op_lo_incs = op_res["lower_inclusive"]
        op_hi_incs = op_res["upper_inclusive"]
        op_prov_qs = op_res["provider_qualifier"]
        op_statuses = op_res["operator_review_status"]
        op_revisions = op_res["operator_review_revision"]
        op_evidences = op_res["operator_evidence"]
        op_src_cats = op_res["source_category"]
        op_ep_ovrs = op_res["endpoint_override"]

        for i in range(n):
            if _is_excluded_ligand_type(ltypes[i], otypes[i], non_peps[i]):
                if non_peptidic_filtered is not None:
                    non_peptidic_filtered["pmhc"] = non_peptidic_filtered.get("pmhc", 0) + 1
                if disposition_tracker is not None:
                    src_ex = srcs[i] or "iedb"
                    if src_ex == NETMHCIIPAN43_BA_DATASET or n43_links[i]:
                        pair_k_ex = (
                            raw_peps[i].strip().upper(),
                            constructs[i] or asets[i] or mrests[i],
                        )
                        if src_ex == NETMHCIIPAN43_BA_DATASET:
                            disposition_tracker.record_direct(
                                rid=srecs[i] or n43_links[i] or provs[i] or iris[i] or "",
                                obs_id=-1,
                                sample_id=-1,
                                mhc_resolved=False,
                                exclusion_reason="non_peptide_ligand",
                                fold=n43_folds[i],
                                pair_key=pair_k_ex,
                                source_sha256=src_shas[i],
                            )
                        elif n43_links[i]:
                            disposition_tracker.record_redirected(
                                raw_link_str=n43_links[i],
                                obs_id=-1,
                                sample_id=-1,
                                mhc_resolved=False,
                                exclusion_reason="non_peptide_ligand",
                                pair_key=pair_k_ex,
                            )
                continue
            raw_peptide = raw_peps[i]
            if " " in raw_peptide and not mods[i]:
                review = reviewed_binding_peptide(srcs[i], pmids[i], iris[i], raw_peptide)
                if review is not None:
                    raw_peptide, review_id = review
                    peptide_reviews[review_id] += 1
            pep, mod_val = _strip_raw_iedb_peptide(raw_peptide, mods[i])
            if not pep or _MALFORMED_PEPTIDE_RE.search(pep):
                if non_peptidic_filtered is not None:
                    non_peptidic_filtered["malformed_peptide"] = (
                        non_peptidic_filtered.get("malformed_peptide", 0) + 1
                    )
                if disposition_tracker is not None:
                    src_ex = srcs[i] or "iedb"
                    if src_ex == NETMHCIIPAN43_BA_DATASET or n43_links[i]:
                        pair_k_ex = (
                            raw_peps[i].strip().upper(),
                            constructs[i] or asets[i] or mrests[i],
                        )
                        if src_ex == NETMHCIIPAN43_BA_DATASET:
                            disposition_tracker.record_direct(
                                rid=srecs[i] or n43_links[i] or provs[i] or iris[i] or "",
                                obs_id=-1,
                                sample_id=-1,
                                mhc_resolved=False,
                                exclusion_reason="malformed_peptide",
                                fold=n43_folds[i],
                                pair_key=pair_k_ex,
                                source_sha256=src_shas[i],
                            )
                        elif n43_links[i]:
                            disposition_tracker.record_redirected(
                                raw_link_str=n43_links[i],
                                obs_id=-1,
                                sample_id=-1,
                                mhc_resolved=False,
                                exclusion_reason="malformed_peptide",
                                pair_key=pair_k_ex,
                            )
                continue
            tok = (constructs[i] if (is_muts[i] and constructs[i]) else "") or asets[i] or mrests[i]
            res = allele_cache.get(tok)
            if res is None:
                res = mhc_builder.resolve_allele_set(tok, is_untyped_modality=False)
                allele_cache[tok] = res
            mids, res_stat, cat_cls = res
            mhc_cls = cat_cls or _normalize_mhc_class(mclss[i])

            pm = pmids[i]
            src = srcs[i] or "iedb"
            bp = bparts[i]
            sp_mhc = _normalize_species_str(msps[i])
            act_mach, abs_mach = _catalyst_to_machinery(cat_ctxs[i], mhc_cls)
            ph_v = ph_vals[i]
            temp_v = temp_vals[i]
            incub_v = incub_vals[i]
            ph_tok = f"{round(ph_v, 2):g}" if ph_v is not None else ""
            temp_tok = f"{round(temp_v, 2):g}" if temp_v is not None else ""
            incub_tok = f"{round(incub_v, 2):g}" if incub_v is not None else ""
            cond_suffix = (
                f":cond={act_mach}|{abs_mach}|{ph_tok}|{temp_tok}|{incub_tok}"
                if (act_mach or abs_mach or ph_tok or temp_tok or incub_tok)
                else ""
            )
            covalent_hint = (
                f"{constructs[i]} {comments[i]}".lower() if (constructs[i] or comments[i]) else ""
            )
            is_covalent_tether = "covalent" in covalent_hint and any(
                k in covalent_hint for k in ("tether", "linker", "single-chain", "g4s")
            )
            cov_suffix = ":covalent_tether" if is_covalent_tether else ""
            skey = (
                f"pmhc:{src}:{pm or 'nopmid'}:{methods[i]}:{mhc_cls}:{sp_mhc}:"
                f"{bp}:{res_stat}{cond_suffix}{cov_suffix}"
            )
            sid = samples.lookup(skey)
            if sid is None:
                yr = years[i] or (pmid_to_year.get(pm) if pm is not None else None)
                method_low = methods[i].lower()
                is_mixed_benchmark = src in {NETMHCIIPAN43_BA_DATASET, "kim2014"} or (
                    "mixed" in method_low and "benchmark" in method_low
                )
                if is_mixed_benchmark:
                    # Mixed compilations (NetMHCIIpan-4.3 BA / Kim 2014) combine cellular
                    # and purified IEDB assays without per-row method metadata (#1814):
                    # never fabricate preparation, mechanism, or detector.
                    bind_prep = "unknown"
                    mech = "unknown"
                    det = "unknown"
                else:
                    prep, mech, det = _parse_qual_binding_method(methods[i])
                    bind_prep = prep if prep in ASSAY_PREPARATION_VALUES else "unknown"
                if is_covalent_tether:
                    bind_pw = "covalent_sct_display"
                    bind_deliv = "single_chain_trimer"
                elif bind_prep == "cellular":
                    bind_pw = "exogenous_peptide_loading"
                    bind_deliv = "exogenous_peptide"
                elif bind_prep in {"purified", "cell_free", "lysate"}:
                    bind_pw = "cell_free_pmhc_loading"
                    bind_deliv = "recombinant_pmhc"
                else:
                    bind_pw = "unknown"
                    bind_deliv = "unknown"
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else f"pmhc:{src}",
                    dataset_id=src,
                    pmid=pm,
                    reference_year=yr,
                    benchmark_partition=bp,
                    species_apc="",
                    species_mhc=sp_mhc,
                    species_antigen=sp_mhc,
                    mhc_ids=[],
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    processing_pathway=bind_pw,
                    active_machinery=act_mach,
                    absent_machinery=abs_mach,
                    assay_preparation=bind_prep,
                    assay_mechanism=mech,
                    assay_detector=det,
                    delivery_mode=bind_deliv,
                    temperature_c=temp_v,
                    ph=ph_v,
                    incubation_time_min=incub_v,
                )
            qv = qvals[i] if qvals[i] is not None else stab_h[i]
            ep, val, unit, rev, scale = _map_binding_endpoint(
                resps[i],
                munits[i],
                qv,
                quals[i],
                src,
                measured_complex_target=measured_targets[i],
                reviewed_unit_status=unit_rev_statuses[i],
            )
            if op_ep_ovrs[i]:
                ep = op_ep_ovrs[i]

            raw_op = op_raw_qs[i]
            mrel = op_rels[i]
            op_st = op_statuses[i]
            qual = op_res_qs[i]

            # Convert submitted raw value and both interval bounds together using the
            # exact same unit-conversion scale (#1837).
            raw_val_conv = (qv * scale) if qv is not None else None
            v_lo_conv = (op_vlos[i] * scale) if op_vlos[i] is not None else None
            v_hi_conv = (op_vhis[i] * scale) if op_vhis[i] is not None else None
            lo_inc = op_lo_incs[i]
            hi_inc = op_hi_incs[i]

            # Qualitative-only binary rows carry no numeric concentration in source.
            if ep == "qualitative_binding" and unit == "binary":
                mrel = "unavailable"
                qual = "=" if val is not None else ""
                v_lo_conv = None
                v_hi_conv = None
                lo_inc = None
                hi_inc = None
                raw_val_conv = None
            elif mrel in {"interval", "ordinal", "conflict"}:
                # Never expose a band edge or conflict as a point value to legacy readers (#1837, #1838).
                val = None
            elif mrel == "upper_bound":
                val = v_hi_conv
            elif mrel == "lower_bound":
                val = v_lo_conv

            is_blod = mrel in {"upper_bound", "lower_bound"} and val is not None
            lod_v = val if is_blod else None

            # Preserve honest qualifier provenance (#1814, #1837, SCHEMA_VERSION >= 10).
            # Only inherit censoring_evidence_status when it is already a canonical
            # QUALIFIER_PROVENANCE_VALUES token (legacy netmhciipan43 bundles); non-canonical
            # censoring labels like "explicit_source_operator" (Jappe / PMC stability) fall
            # through to reported_exact / reported_inequality based on raw_op.
            raw_qprov = qprovs_in[i] or (
                censor_evs_in[i] if censor_evs_in[i] in QUALIFIER_PROVENANCE_VALUES else ""
            )
            if mrel == "conflict":
                qprov_out: str | None = "conflict_unresolved"
            elif op_st == "reviewed" and mrel in {"interval", "ordinal"}:
                qprov_out = "source_reviewed_interval"
            elif op_st == "reviewed":
                qprov_out = "source_reviewed_operator"
            elif raw_qprov:
                qprov_out = raw_qprov
            elif raw_op in {">", ">=", "<", "<="}:
                qprov_out = "reported_inequality"
            elif raw_op == "=":
                qprov_out = "reported_exact"
            elif qv is not None and ep != "qualitative_binding":
                qprov_out = "unreported_in_source_table"
            else:
                qprov_out = None

            sref_id = _resolve_source_reference_id(ref_iris[i], pm, sub_ids[i])
            row_alleles = [mhc_id_to_allele[mid] for mid in mids if mid in mhc_id_to_allele]
            proto_id = protocol_matcher.match(
                pmid=pm,
                assay_method=methods[i],
                endpoint=ep,
                mhc_class=mhc_cls,
                alleles=row_alleles,
            )

            rel_counts[mrel] += 1
            rev_status_counts[op_st] += 1
            qprov_counts[qprov_out or "none"] += 1
            if sref_id:
                n_with_ref_id += 1
                distinct_ref_ids.add(sref_id)
            if pm is None and ref_iris[i].strip():
                n_nopmid_with_ref_iri += 1
                distinct_nopmid_ref_iris.add(ref_iris[i].strip())
            if proto_id:
                n_with_protocol_id += 1

            oid = next(obs_counter)
            pf_seq = _resolve_proforma_cached(pep, mod_val, ptm_cache)
            srec_id = srecs[i] or provs[i] or iris[i] or f"bind:{oid}"
            obs_ids.append(oid)
            sample_ids.append(sid)
            peps_out.append(pep)
            proformas.append(pf_seq)
            row_mhc_ids.append(mids)
            src_rec_ids.append(srec_id)
            endpoints.append(ep)
            values.append(val)
            qualifiers.append(qual)
            units_out.append(unit)
            is_blods.append(is_blod)
            lod_vals.append(lod_v)
            rev_stats.append(rev)
            qual_provs_out.append(qprov_out)
            meas_rels_out.append(mrel)
            val_lowers_out.append(v_lo_conv)
            val_uppers_out.append(v_hi_conv)
            lo_incs_out.append(lo_inc)
            hi_incs_out.append(hi_inc)
            raw_vals_out.append(raw_val_conv)
            raw_quals_out.append(raw_op)
            prov_quals_out.append(op_prov_qs[i])
            op_rev_stats_out.append(op_st)
            op_revs_out.append(op_revisions[i])
            op_evs_out.append(op_evidences[i])
            src_cats_out.append(op_src_cats[i])
            src_ref_ids_out.append(sref_id)
            proto_ids_out.append(proto_id)
            _record_peptide_species(peptides_by_species, pep, sorgs[i], samples.row(sid))

            if disposition_tracker is not None:
                excl_reason = ""
                if non_peps[i]:
                    excl_reason = "non_peptide_ligand"
                elif not pep:
                    excl_reason = "empty_peptide"
                elif (
                    val is None
                    and v_lo_conv is None
                    and v_hi_conv is None
                    and mrel not in {"interval", "ordinal"}
                ):
                    excl_reason = "missing_quantitative_value"
                pair_k = (pep, constructs[i] or asets[i] or mrests[i])
                if src == NETMHCIIPAN43_BA_DATASET:
                    disposition_tracker.record_direct(
                        rid=srecs[i] or n43_links[i] or srec_id,
                        obs_id=oid,
                        sample_id=sid,
                        mhc_resolved=bool(mids),
                        exclusion_reason=excl_reason,
                        fold=n43_folds[i],
                        pair_key=pair_k,
                        source_sha256=src_shas[i],
                    )
                elif n43_links[i]:
                    disposition_tracker.record_redirected(
                        raw_link_str=n43_links[i],
                        obs_id=oid,
                        sample_id=sid,
                        mhc_resolved=bool(mids),
                        exclusion_reason=excl_reason,
                        pair_key=pair_k,
                    )

            if (
                contrast_records is not None
                and pm is not None
                and mids
                and pep
                and ep in {"t_half", "k_off", "ic50", "kd", "tm"}
                and val is not None
                and math.isfinite(val)
                and val > 0.0
                and rev == "verified"
                and (act_mach == "HLA-DM" or (act_mach == "" and abs_mach == "HLA-DM"))
            ):
                is_plus = act_mach == "HLA-DM"
                if is_plus:
                    if cat_concs[i] is not None:
                        cond_lbl = f"plus_hla_dm_{cat_concs[i]:g}uM"
                    elif "saturating" in comments[i].lower():
                        cond_lbl = "plus_hla_dm_saturating"
                    else:
                        cond_lbl = "plus_hla_dm"
                else:
                    cond_lbl = "intrinsic_no_dm"
                contrast_records.append(
                    _PmhcContrastRow(
                        study_key=f"pmid:{pm}",
                        obs_id=oid,
                        sample_id=sid,
                        mhc_ids=mids,
                        peptide=pep,
                        peptide_proforma=pf_seq,
                        endpoint=ep,
                        unit=unit,
                        ph_round=(round(ph_v, 2) if ph_v is not None else None),
                        temp_round=(round(temp_v, 2) if temp_v is not None else None),
                        is_plus_dm=is_plus,
                        condition_label=cond_lbl,
                        value=float(val),
                        qualifier=qual,
                        source_record_id=srec_id,
                    )
                )

        m = len(obs_ids)
        if m == 0:
            del df
            continue
        ov_flags_out = overlap_index.flags_for_list(peps_out)
        tbl = pa.Table.from_arrays(
            [
                pa.array(obs_ids, type=pa.int64()),
                pa.array(sample_ids, type=pa.int32()),
                pa.array(peps_out, type=pa.string()),
                pa.array(proformas, type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array(row_mhc_ids, type=pa.list_(pa.int32())),
                pa.array(src_rec_ids, type=pa.string()),
                pa.array(ov_flags_out, type=pa.list_(pa.string())),
                pa.array(endpoints, type=pa.string()),
                pa.array(values, type=pa.float64()),
                pa.array(qualifiers, type=pa.string()),
                pa.array(units_out, type=pa.string()),
                pa.array(is_blods, type=pa.bool_()),
                pa.array(lod_vals, type=pa.float64()),
                pa.array(rev_stats, type=pa.string()),
                pa.array(qual_provs_out, type=pa.string()),
                pa.array(meas_rels_out, type=pa.string()),
                pa.array(val_lowers_out, type=pa.float64()),
                pa.array(val_uppers_out, type=pa.float64()),
                pa.array(lo_incs_out, type=pa.bool_()),
                pa.array(hi_incs_out, type=pa.bool_()),
                pa.array(raw_vals_out, type=pa.float64()),
                pa.array(raw_quals_out, type=pa.string()),
                pa.array(prov_quals_out, type=pa.string()),
                pa.array(op_rev_stats_out, type=pa.string()),
                pa.array(op_revs_out, type=pa.string()),
                pa.array(op_evs_out, type=pa.string()),
                pa.array(src_cats_out, type=pa.string()),
                pa.array(src_ref_ids_out, type=pa.string()),
                pa.array(proto_ids_out, type=pa.string()),
            ],
            schema=PMHC_ASSAYS_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += m
        del df, tbl
    if resolution_stats is not None:
        resolution_stats["measurement_resolution"] = {
            "n_binding_rows": n_emitted,
            "by_measurement_relation": dict(sorted(rel_counts.items())),
            "by_operator_review_status": dict(sorted(rev_status_counts.items())),
            "by_qualifier_provenance": dict(sorted(qprov_counts.items())),
        }
        resolution_stats["reference_provenance"] = {
            "n_binding_rows": n_emitted,
            "n_rows_by_peptide_review": dict(sorted(peptide_reviews.items())),
            "n_with_source_reference_id": n_with_ref_id,
            "n_distinct_source_reference_ids": len(distinct_ref_ids),
            "n_missing_pmid_with_reference_iri": n_nopmid_with_ref_iri,
            "n_distinct_missing_pmid_reference_iris": len(distinct_nopmid_ref_iris),
            "n_with_protocol_id": n_with_protocol_id,
            "study_id_fallback_note": (
                "samples.study_id='pmhc:<source>' is a source-level placeholder when pmid is absent; "
                "use pmhc_assays.source_reference_id and protocol_id for reference-level grouping (#1839)."
            ),
        }
    return n_emitted


_SOLUBLE_MHC_CONSTRUCTS: frozenset[str] = frozenset(
    {
        "soluble_recombinant",
        "disulfide_empty_recombinant",
        "tapbpr_assisted_recombinant",
        "uv_exchange_recombinant",
    }
)
_CELLULAR_MHC_CONSTRUCTS: frozenset[str] = frozenset(
    {
        "cell_surface_pulsed",
        "mhc_transfectant",
        "mhc_transgenic",
        "native_endogenous",
    }
)
_YEAST_MHC_CONSTRUCTS: frozenset[str] = frozenset(
    {
        "yeast_display_single_chain",
        "yeast_display_decoupled_peptide",
    }
)


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, (int, float)):
        return bool(val)
    text = str(val).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _resolve_processing_assay_context(
    *,
    is_synth: bool,
    is_pmhc: bool,
    is_rec: bool,
    processing_pathway: str,
    endpoint: str,
    mhc_construct: str,
    assay_method: str,
    prep_protocol: str,
    extraction_method: str,
    cell_line_name: str,
    peptide_covalently_tethered: bool | None,
) -> tuple[str, str, str, str, str]:
    """Resolve ``(processing_pathway, assay_preparation, delivery_mode, receptor_origin, pmhc_presentation_format)``
    from row-level construct, endpoint, and method metadata without dataset-name heuristics (#1840).

    Contradictory or uninformative row-level metadata resolves to explicit ``"unknown"``
    rather than guessing from the dataset identifier.
    """
    if is_synth:
        return (
            "none_non_mhc",
            "purified",
            "synthetic_peptide_library",
            "unspecified",
            "unspecified",
        )

    pw = processing_pathway.strip().lower()
    ep = endpoint.strip().lower()
    con = mhc_construct.strip().lower()
    am = assay_method.strip().lower()
    pp = prep_protocol.strip().lower()
    ext = extraction_method.strip().lower()
    cl = cell_line_name.strip().lower()
    method_text = f"{am} {pp}".strip()

    if is_pmhc:
        evidence_modes: set[str] = set()
        if (
            con in _YEAST_MHC_CONSTRUCTS
            or ep == "yeast_display_mhc_binding"
            or "yeast" in method_text
        ):
            evidence_modes.add("yeast")
        if (
            con in _SOLUBLE_MHC_CONSTRUCTS
            or ep in {"mhc_binding_ic50", "ic50", "ec50", "kd", "kd_ic50", "kd_ec50"}
            or cl == "cell_free_recombinant"
            or any(
                tok in method_text
                for tok in (
                    "fluorescence_polarization",
                    "competition_ic50",
                    "soluble_mhc2_fp",
                    "surface_plasmon",
                    "purified",
                )
            )
        ):
            evidence_modes.add("purified")
        if (
            con in _CELLULAR_MHC_CONSTRUCTS
            or ep == "mhc_surface_stabilization"
            or any(
                tok in method_text
                for tok in ("rma_s", "t2_", "surface_stabilization", "cell_surface")
            )
        ):
            evidence_modes.add("cellular")
        # extraction_method="purified_in_vitro" is also set on yeast-display datasets
        # (because extraction_method has no yeast value); only use it when no primary
        # construct/endpoint/method mode was identified.
        if not evidence_modes and ext == "purified_in_vitro":
            evidence_modes.add("purified")

        if len(evidence_modes) != 1:
            # Either uninformative (0 modes) or conflicting (>1 modes): fail closed to unknown.
            return ("unknown", "unknown", "", "unspecified", "unspecified")

        mode = next(iter(evidence_modes))
        if mode == "yeast":
            if con == "yeast_display_decoupled_peptide" or (
                con != "yeast_display_single_chain" and peptide_covalently_tethered is False
            ):
                deliv = (
                    "preformed_pmhc_multimer"
                    if ("tetramer" in method_text or "multimer" in method_text)
                    else "recombinant_pmhc"
                )
                return (
                    "cell_free_pmhc_loading",
                    "yeast_display",
                    deliv,
                    "unspecified",
                    "unspecified",
                )
            return (
                "covalent_sct_display",
                "yeast_display",
                "single_chain_trimer",
                "unspecified",
                "unspecified",
            )
        if mode == "cellular":
            return (
                "exogenous_peptide_loading",
                "cellular",
                "exogenous_peptide",
                "unspecified",
                "unspecified",
            )
        return (
            "cell_free_pmhc_loading",
            "purified",
            "recombinant_pmhc",
            "unspecified",
            "unspecified",
        )

    if is_rec:
        evidence_modes = set()
        if con in _YEAST_MHC_CONSTRUCTS or "yeast" in method_text:
            evidence_modes.add("yeast")
        if ("tetramer" in method_text or "multimer" in method_text) and "yeast" not in method_text:
            evidence_modes.add("multimer_cellular")
        if (
            con in _CELLULAR_MHC_CONSTRUCTS
            or pw == "innate_receptor_activation"
            or any(
                tok in method_text
                for tok in ("jurkat", "primary_nk", "cd107a", "nk_degranulation", "cell_surface")
            )
        ):
            evidence_modes.add("cellular_activation")
        if (
            (
                con in _SOLUBLE_MHC_CONSTRUCTS
                or any(tok in method_text for tok in ("surface_plasmon", "spr", "bli", "purified"))
            )
            and "tetramer" not in method_text
            and "multimer" not in method_text
        ):
            evidence_modes.add("purified_biophysical")
        if not evidence_modes and ext == "purified_in_vitro":
            evidence_modes.add("purified_biophysical")

        if len(evidence_modes) != 1:
            return ("unknown", "unknown", "", "unspecified", "unspecified")

        mode = next(iter(evidence_modes))
        if mode == "yeast":
            if con == "yeast_display_decoupled_peptide" or (
                con != "yeast_display_single_chain" and peptide_covalently_tethered is False
            ):
                return (
                    "preformed_pmhc",
                    "yeast_display",
                    "preformed_pmhc_multimer",
                    "yeast_display_library",
                    "pmhc_tetramer",
                )
            return (
                "covalent_sct_display",
                "yeast_display",
                "single_chain_trimer",
                "yeast_display_library",
                "yeast_sct_pmhc",
            )
        if mode == "multimer_cellular":
            return (
                "preformed_pmhc",
                "cellular",
                "preformed_pmhc_multimer",
                "engineered_receptor_cell_line",
                "pmhc_tetramer",
            )
        if mode == "cellular_activation":
            return (
                "exogenous_peptide_loading",
                "cellular",
                "exogenous_peptide",
                "engineered_receptor_cell_line",
                "pulsed_cellular_pmhc",
            )
        return (
            "preformed_pmhc",
            "purified",
            "recombinant_pmhc",
            "unspecified",
            "immobilized_recombinant_pmhc",
        )

    sample_pw = (
        "endogenous_mhc_presentation"
        if pw == "endogenous_whole_cell"
        else (pw if pw in PROCESSING_PATHWAY_VALUES else "unknown")
    )
    if sample_pw == "unknown":
        sample_prep = "unknown"
        sample_deliv = ""
    elif "cell_free" in sample_pw:
        sample_prep = "cell_free"
        sample_deliv = "exogenous_peptide"
    elif "purified" in sample_pw or "tapbpr" in sample_pw:
        sample_prep = "purified"
        sample_deliv = "exogenous_peptide"
    else:
        sample_prep = "cellular"
        sample_deliv = (
            "endogenous"
            if sample_pw
            in {
                "endogenous_mhc_presentation",
                "intracellular_proteasome_mapp",
                "allele_chaperone_dependence",
            }
            else "exogenous_peptide"
        )
    return (sample_pw, sample_prep, sample_deliv, "unspecified", "unspecified")


def _stream_processing_assays(
    *,
    pa_path: Path | None,
    pmhc_writer: _FactParquetWriter,
    bulk_ms_writer: _FactParquetWriter,
    proc_writer: _FactParquetWriter,
    receptor_writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    substrate_sha_to_pid: Mapping[tuple[str, str], int],
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    contrast_records: list[_ContrastRecord],
) -> dict[str, int]:
    """Route ``processing_assays.parquet`` cleanly into ``pmhc_assays``, ``bulk_ms_peptides``,
    ``receptor_assays``, and ``processing_assays`` (with ``substrate_protein_id`` FK)."""
    counts = {"pmhc": 0, "bulk_ms": 0, "processing": 0, "receptor": 0}
    if pa_path is None or not pa_path.is_file():
        return counts

    pf = pq.ParquetFile(pa_path)
    avail = set(pf.schema_arrow.names)
    pa_contrast_datasets: set[str] = set()
    if {"dataset_id", "control_arm_id"} <= avail:
        scan_tbl = pq.read_table(pa_path, columns=["dataset_id", "control_arm_id"])
        has_ca = pc.greater(
            pc.utf8_length(pc.fill_null(pc.cast(scan_tbl["control_arm_id"], pa.string()), "")), 0
        )
        if bool(pc.any(has_ca).as_py()):
            pa_contrast_datasets = set(pc.unique(scan_tbl["dataset_id"].filter(has_ca)).to_pylist())
    allele_cache: dict[str, tuple[list[int], str, str]] = {}
    pa_ms_sids: set[int] = set()
    pa_sid_ev_sets: dict[int, set[str]] = defaultdict(set)
    pa_sid_has_det: set[int] = set()

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue

        rids = _df_str_col(df, "assay_record_id")
        ds_l = _df_str_col(df, "dataset_id")
        dois = _df_str_col(df, "doi")
        pmids = [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
        slabels = _df_str_col(df, "study_label")
        pways = _df_str_col(df, "processing_pathway")
        act_m = _df_str_col(df, "active_machinery")
        abs_m = _df_str_col(df, "absent_machinery")
        constructs = _df_str_col(df, "mhc_construct")
        ext_meths = _df_str_col(df, "extraction_method")
        tethered_flags = (
            [_opt_bool(v) for v in df["peptide_covalently_tethered"].tolist()]
            if "peptide_covalently_tethered" in df.columns
            else [None] * n
        )
        orgs = (
            _df_str_col(df, "organism_name")
            if "organism_name" in df.columns
            else _df_str_col(df, "species")
        )
        sorgs = _df_str_col(df, "source_organism")
        msps = _df_str_col(df, "mhc_species")
        rec_fams = _df_str_col(df, "effector_receptor_family")
        rec_names = _df_str_col(df, "effector_receptor_name")
        corecs = _df_str_col(df, "coreceptor")
        rec_genes = _df_str_col(df, "receptor_gene")
        clines = _df_str_col(df, "cell_line_name")
        tissues = _df_str_col(df, "source_tissue")
        mclss = _df_str_col(df, "mhc_class")
        asets = _df_str_col(df, "mhc_allele_set")
        cgs = _df_str_col(df, "contrast_group_id")
        arms = _df_str_col(df, "arm_id")
        c_arms = _df_str_col(df, "control_arm_id")
        perts = _df_str_col(df, "perturbation_target")
        pmodes = _df_str_col(df, "perturbation_mode")
        peps = [p.strip().upper() for p in _df_str_col(df, "peptide")]
        precs = [p.strip().upper() for p in _df_str_col(df, "precursor_sequence")]
        mods = _df_str_col(df, "peptide_modifications_raw")
        sub_seqs = [p.strip().upper().rstrip("*") for p in _df_str_col(df, "substrate_sequence")]
        starts = (
            [_clamp_int16(_opt_int(v)) for v in df["start_pos"].tolist()]
            if "start_pos" in df.columns
            else [None] * n
        )
        temps = (
            [_opt_float(v) for v in df["temperature_c"].tolist()]
            if "temperature_c" in df.columns
            else [None] * n
        )
        phs = [_opt_float(v) for v in df["ph"].tolist()] if "ph" in df.columns else [None] * n
        incubs = (
            [_opt_float(v) for v in df["incubation_time_min"].tolist()]
            if "incubation_time_min" in df.columns
            else [None] * n
        )
        insts = _df_str_col(df, "instrument")
        acqs = _df_str_col(df, "acquisition_mode")
        preps = _df_str_col(df, "prep_protocol")
        ses = _df_str_col(df, "search_engine")
        evs = _df_str_col(df, "ms_id_evidence")
        eps = _df_str_col(df, "endpoint")
        atypes = _df_str_col(df, "assay_type")
        amethods = _df_str_col(df, "assay_method")
        amechs_in = _df_str_col(df, "assay_mechanism")
        adets_in = _df_str_col(df, "assay_detector")
        qvals = (
            [_opt_float(v) for v in df["quant_value"].tolist()]
            if "quant_value" in df.columns
            else [None] * n
        )
        qraws = _df_str_col(df, "quant_raw")
        enr_scores = (
            [_opt_float(v) for v in df["display_enrichment_score"].tolist()]
            if "display_enrichment_score" in df.columns
            else [None] * n
        )
        qunits = _df_str_col(df, "quant_unit")
        quals = _df_str_col(df, "qualifier")
        vstats = _df_str_col(df, "value_status", "observed")
        conflict_notes = _df_str_col(df, "source_conflict_note")
        lods = (
            [_opt_float(v) for v in df["lod_value"].tolist()]
            if "lod_value" in df.columns
            else [None] * n
        )
        lloqs = (
            [_opt_float(v) for v in df["lloq_value"].tolist()]
            if "lloq_value" in df.columns
            else [None] * n
        )
        lod_bases = _df_str_col(df, "lod_basis")
        log2_fcs = (
            [_opt_float(v) for v in df["log2_fc_vs_control"].tolist()]
            if "log2_fc_vs_control" in df.columns
            else [None] * n
        )
        adj_ps = (
            [_opt_float(v) for v in df["adj_pvalue"].tolist()]
            if "adj_pvalue" in df.columns
            else [None] * n
        )

        ov_flags = overlap_index.flags_for_list(peps)

        b_pmhc: dict[str, list[Any]] = defaultdict(list)
        b_bulk: dict[str, list[Any]] = defaultdict(list)
        b_proc: dict[str, list[Any]] = defaultdict(list)
        b_rec: dict[str, list[Any]] = defaultdict(list)

        for i in range(n):
            # Exclude in-silico model predictions (e.g. NetMHC predicted IC50 tables) from
            # experimental Hitlist v2 fact tables (SCHEMA_VERSION = 7).
            if "in_silico" in (
                f"{amethods[i]} {eps[i]} {atypes[i]} {amechs_in[i]} {adets_in[i]}".lower()
            ):
                continue
            ds = ds_l[i]
            pw = pways[i].strip().lower()
            ep = eps[i].strip()
            rec_fam = rec_fams[i].strip()
            is_synth = pw == "synthetic_ms_library" or ep == "synthetic_ms1_response"
            is_rec = pw in {"innate_receptor_binding", "innate_receptor_activation"} or bool(
                rec_fam
            )
            is_pmhc = (not is_synth) and (not is_rec) and pw == "purified_mhc_binding"

            if is_synth:
                mids: list[int] = []
                res_stat = "untyped_mhc"
                mhc_cls = ""
            else:
                tok = asets[i].strip() or constructs[i].strip()
                res = allele_cache.get(tok)
                if res is None:
                    res = mhc_builder.resolve_allele_set(tok, is_untyped_modality=True)
                    allele_cache[tok] = res
                mids, res_stat, cat_cls = res
                mhc_cls = cat_cls or _normalize_mhc_class(mclss[i])

            (
                sample_pw,
                sample_prep,
                sample_deliv,
                rec_src_type,
                rec_pmhc_fmt,
            ) = _resolve_processing_assay_context(
                is_synth=is_synth,
                is_pmhc=is_pmhc,
                is_rec=is_rec,
                processing_pathway=pw,
                endpoint=ep,
                mhc_construct=constructs[i],
                assay_method=amethods[i],
                prep_protocol=preps[i],
                extraction_method=ext_meths[i],
                cell_line_name=clines[i],
                peptide_covalently_tethered=tethered_flags[i],
            )

            skey = (
                f"proc:{ds}:{arms[i] or cgs[i]}:{sample_pw}:{sample_prep}:{sample_deliv}:"
                f"{mhc_cls}:{ep}:{temps[i]}:{phs[i]}:{incubs[i]}"
            )
            sid = samples.lookup(skey)
            if sid is None:
                pm = pmids[i]
                yr = (
                    (pmid_to_year.get(pm) if pm is not None else None)
                    or _extract_year_from_text(slabels[i])
                    or _extract_year_from_text(ds)
                )
                sp_apc = _normalize_species_str(orgs[i])
                sp_mhc = "" if is_synth else _normalize_species_str(msps[i] or orgs[i])
                sp_ant = _normalize_species_str(sorgs[i] or orgs[i])
                acq_low = acqs[i].strip().lower()
                am_low = amethods[i].strip().lower()
                inst_low = insts[i].strip().lower()
                is_non_ms_ep = acq_low == "non_ms" or any(
                    tok in am_low
                    for tok in (
                        "flow_cytometry",
                        "fluorescence",
                        "radiometric",
                        "spr",
                        "bli",
                        "itc",
                        "elisa",
                        "thermal_shift",
                        "dsf",
                    )
                )
                is_maldi_ep = (not is_non_ms_ep) and ("maldi" in am_low or "maldi" in inst_low)
                is_lc_ms_ep = (
                    (not is_non_ms_ep)
                    and (not is_maldi_ep)
                    and (
                        is_synth
                        or "lc_ms" in am_low
                        or "lc-ms" in am_low
                        or "mass_spec" in am_low
                        or any(
                            tok in inst_low
                            for tok in (
                                "orbitrap",
                                "q exactive",
                                "fusion",
                                "lumos",
                                "eclipse",
                                "exploris",
                                "astral",
                                "timstof",
                                "tripletof",
                                "zenotof",
                                "velos",
                                "ltq",
                                "synapt",
                                "impact",
                                "q-tof",
                                "qtof",
                                "xevo",
                                "agilent",
                            )
                        )
                        or acq_low in {"dda", "dia", "prm", "mrm", "srm", "dda_pasef", "dia_pasef"}
                    )
                )
                is_ms_ep = is_maldi_ep or is_lc_ms_ep
                sch = normalize_ms_acquisition_scheme(acqs[i]) if is_ms_ep else ""
                if is_maldi_ep:
                    det_str = "maldi_ms"
                elif is_lc_ms_ep:
                    det_str = "lc_ms_ms"
                else:
                    det_str = amethods[i] or ("unknown" if sample_prep == "unknown" else "")
                sid = samples.get_or_add(
                    skey,
                    study_id=f"pmid:{pm}" if pm is not None else f"proc:{ds}",
                    dataset_id=ds,
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp_apc,
                    species_mhc=sp_mhc,
                    species_antigen=sp_ant,
                    cell_line_name=clines[i],
                    source_tissue=tissues[i],
                    mhc_ids=[] if is_synth else mids,
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    processing_pathway=sample_pw,
                    active_machinery=act_m[i],
                    absent_machinery=abs_m[i],
                    perturbation_target=perts[i],
                    perturbation_mode=pmodes[i],
                    ms_scope="synthetic_library" if is_synth else "",
                    ms_reduction_reagent="unknown" if is_synth else "",
                    ms_alkylation_timing="unknown" if is_synth else "",
                    ms_acquisition_scheme=sch
                    if (is_ms_ep and (insts[i] or acqs[i] or is_synth))
                    else "",
                    ms_analyzer_family=normalize_ms_analyzer_family(insts[i])
                    if (is_ms_ep and insts[i])
                    else "",
                    ms_ion_mobility=normalize_ms_ion_mobility("", insts[i], acqs[i])
                    if (is_ms_ep and insts[i])
                    else "",
                    ms_prep_protocol=normalize_ms_prep_protocol(preps[i], pw)
                    if (is_ms_ep and (preps[i] or is_synth))
                    else "",
                    ms_search_mode=normalize_ms_search_mode("", ses[i], sch)
                    if (is_ms_ep and ses[i])
                    else "",
                    ms_rescoring_method=normalize_ms_rescoring_method(ses[i])
                    if (is_ms_ep and ses[i])
                    else "",
                    ms_id_evidence=normalize_ms_id_evidence(evs[i], value_status=vstats[i])
                    if (is_ms_ep and evs[i])
                    else "",
                    assay_preparation=sample_prep,
                    assay_mechanism=amethods[i] or ("unknown" if sample_prep == "unknown" else pw),
                    assay_detector=det_str,
                    delivery_mode=sample_deliv,
                    temperature_c=temps[i],
                    ph=phs[i],
                    incubation_time_min=incubs[i],
                )
                if is_ms_ep:
                    pa_ms_sids.add(sid)
            sample_row = samples.row(sid)
            oid = next(obs_counter)
            pep = peps[i]
            pf_str = _resolve_proforma_cached(pep, mods[i], ptm_cache)
            val = qvals[i] if qvals[i] is not None else enr_scores[i]
            lod_v = lods[i] if lods[i] is not None else lloqs[i]
            vs_low = vstats[i].strip().lower()
            is_det = vs_low == "observed"
            row_pa_ev = (
                normalize_ms_id_evidence(evs[i], value_status=vstats[i])
                if evs[i]
                else (
                    "msms_direct"
                    if (is_synth and is_det)
                    else ("unknown" if is_det else "unobserved")
                )
            )
            if sid in pa_ms_sids:
                if evs[i] or is_synth:
                    pa_sid_ev_sets[sid].add(row_pa_ev)
                if is_det:
                    pa_sid_has_det.add(sid)
            is_blod = vs_low in {"below_lod", "below_lloq"} or (
                vs_low in {"missing", "zero_reported"} and lod_v is not None
            )
            srec = rids[i] or f"pa:{oid}"
            _record_peptide_species(peptides_by_species, pep, sorgs[i], sample_row)

            row_mhc: list[int] | None = (
                None if (mids == sample_row["mhc_ids"] or not mids) else mids
            )

            if is_synth:
                b_bulk["obs_id"].append(oid)
                b_bulk["sample_id"].append(sid)
                b_bulk["peptide"].append(pep)
                b_bulk["peptide_proforma"].append(pf_str)
                b_bulk["source_record_id"].append(srec)
                b_bulk["training_set_overlap"].append(ov_flags[i])
                b_bulk["detected"].append(is_det)
                b_bulk["ms_id_evidence"].append(row_pa_ev)
                b_bulk["intensity"].append(val)
                b_bulk["intensity_unit"].append(qunits[i])
                b_bulk["is_below_lod"].append(is_blod)
                b_bulk["lod_value"].append(lod_v)
                b_bulk["lod_basis"].append(lod_bases[i])
            elif is_rec:
                b_rec["obs_id"].append(oid)
                b_rec["sample_id"].append(sid)
                b_rec["peptide"].append(pep)
                b_rec["peptide_proforma"].append(pf_str)
                b_rec["mhc_ids"].append(row_mhc)
                b_rec["source_record_id"].append(srec)
                b_rec["training_set_overlap"].append(ov_flags[i])
                b_rec["receptor_family"].append(rec_fam or "nk")
                # Strictly MHC coreceptors (CD8/CD4) only; primary NK receptors stay in
                # receptor_family / receptor_gene (#1786).
                b_rec["coreceptor"].append(_normalize_coreceptor(corecs[i]))
                b_rec["receptor_gene"].append(rec_genes[i] or corecs[i])
                b_rec["assay_family"].append(amethods[i] or pw)
                rec_ao_pa, _ = classify_antigen_origin(
                    epitope_source_organism=sorgs[i],
                    host_species=msps[i] or orgs[i],
                )
                b_rec["antigen_origin"].append(_normalize_antigen_origin(rec_ao_pa) or "unknown")
                b_rec["effector_tcr_name"].append(rec_names[i])
                b_rec["receptor_origin"].append(rec_src_type)
                b_rec["pmhc_presentation_format"].append(rec_pmhc_fmt)
                b_rec["endpoint"].append(ep or pw)
                b_rec["value"].append(val)
                b_rec["qualifier"].append(quals[i] or "=")
                b_rec["unit"].append(qunits[i])
            elif is_pmhc:
                pmhc_ep = "ic50" if ep == "mhc_binding_ic50" else (ep or "cell_free_pmhc_loading")
                raw_q_tok = quals[i].strip()
                raw_num = _opt_float(qraws[i])
                if val is None:
                    q_tok = ""
                    pa_rel = "unavailable"
                    pa_vlo, pa_vhi = None, None
                    pa_lo_inc, pa_hi_inc = None, None
                    pa_raw_val = raw_num
                    pa_src_cat = (
                        vs_low
                        if vs_low
                        in {
                            "failed_qc",
                            "missing",
                            "below_lod",
                            "below_lloq",
                            "non_numeric",
                            "unsearched",
                        }
                        else ""
                    )
                    pa_qprov = (
                        "reported_in_source_table"
                        if (raw_num is not None or qraws[i].strip())
                        else "unreported_in_source_table"
                    )
                else:
                    q_tok = raw_q_tok or "="
                    pa_raw_val = val
                    pa_src_cat = "zero_reported" if vs_low == "zero_reported" else ""
                    if q_tok in {"<", "<="}:
                        pa_rel = "upper_bound"
                        pa_vlo, pa_vhi = None, val
                        pa_lo_inc, pa_hi_inc = None, (q_tok == "<=")
                        pa_qprov = "reported_inequality"
                    elif q_tok in {">", ">="}:
                        pa_rel = "lower_bound"
                        pa_vlo, pa_vhi = val, None
                        pa_lo_inc, pa_hi_inc = (q_tok == ">="), None
                        pa_qprov = "reported_inequality"
                    else:
                        pa_rel = "exact"
                        pa_vlo, pa_vhi = None, None
                        pa_lo_inc, pa_hi_inc = None, None
                        pa_qprov = "reported_exact"
                b_pmhc["obs_id"].append(oid)
                b_pmhc["sample_id"].append(sid)
                b_pmhc["peptide"].append(pep)
                b_pmhc["peptide_proforma"].append(pf_str)
                b_pmhc["mhc_ids"].append(row_mhc)
                b_pmhc["source_record_id"].append(srec)
                b_pmhc["training_set_overlap"].append(ov_flags[i])
                b_pmhc["endpoint"].append(pmhc_ep)
                b_pmhc["value"].append(val)
                b_pmhc["qualifier"].append(q_tok)
                b_pmhc["unit"].append(
                    qunits[i] or ("enrichment" if enr_scores[i] is not None else "")
                )
                b_pmhc["is_below_lod"].append(is_blod)
                b_pmhc["lod_value"].append(lod_v)
                b_pmhc["unit_review_status"].append("verified")
                b_pmhc["qualifier_provenance"].append(pa_qprov)
                b_pmhc["measurement_relation"].append(pa_rel)
                b_pmhc["value_lower"].append(pa_vlo)
                b_pmhc["value_upper"].append(pa_vhi)
                b_pmhc["lower_inclusive"].append(pa_lo_inc)
                b_pmhc["upper_inclusive"].append(pa_hi_inc)
                b_pmhc["raw_value"].append(pa_raw_val)
                b_pmhc["raw_qualifier"].append(raw_q_tok)
                b_pmhc["operator_evidence"].append(conflict_notes[i].strip())
                b_pmhc["source_category"].append(pa_src_cat)
                b_pmhc["source_reference_id"].append(
                    _resolve_source_reference_id("", pmids[i], "", doi=dois[i])
                )
            else:
                sub_pid: int | None = None
                if sub_seqs[i]:
                    sub_sha = hashlib.sha256(
                        sub_seqs[i].encode("ascii", errors="ignore")
                    ).hexdigest()
                    sp_cand = (
                        str(sample_row["species_antigen"])
                        or str(sample_row["species_apc"])
                        or str(sample_row["species_mhc"])
                        or "substrate"
                    )
                    if _is_unidentified_organism(sp_cand):
                        sp_cand = (
                            str(sample_row["species_mhc"])
                            or str(sample_row["species_apc"])
                            or "substrate"
                        )
                    sub_pid = substrate_sha_to_pid.get((sp_cand, sub_sha))
                    if sub_pid is None:
                        # Fallback match by sha alone if species label varied across rows.
                        sub_pid = substrate_sha_to_pid.get(("*", sub_sha))

                b_proc["obs_id"].append(oid)
                b_proc["sample_id"].append(sid)
                b_proc["peptide"].append(pep)
                b_proc["peptide_proforma"].append(pf_str)
                b_proc["mhc_ids"].append(row_mhc)
                b_proc["source_record_id"].append(srec)
                b_proc["training_set_overlap"].append(ov_flags[i])
                b_proc["processing_stage"].append(
                    _PROCESSING_STAGE_BY_PATHWAY.get(pw, pw or "other")
                )
                b_proc["substrate_protein_id"].append(sub_pid)
                b_proc["precursor_peptide"].append(precs[i])
                # Source adapters use -1 when no contiguous coordinate exists.
                start = starts[i]
                b_proc["cleavage_site"].append(start if start is not None and start > 0 else None)
                b_proc["endpoint"].append(ep or pw)
                b_proc["value"].append(val)
                b_proc["qualifier"].append(quals[i] or "=")
                b_proc["unit"].append(qunits[i])
                b_proc["is_below_lod"].append(is_blod)
                b_proc["lod_value"].append(lod_v)

            if ds in pa_contrast_datasets and (c_arms[i] or arms[i]):
                contrast_records.append(
                    _PaContrastRow(
                        dataset_id=ds,
                        obs_id=oid,
                        sample_id=sid,
                        contrast_group_id=cgs[i],
                        arm_id=arms[i],
                        control_arm_id=c_arms[i],
                        perturbation_target=perts[i],
                        processing_pathway=pw,
                        endpoint=ep,
                        unit=qunits[i],
                        peptide=pep,
                        peptide_proforma=pf_str,
                        mhc_ids=mids,
                        value=val,
                        lod_value=lod_v,
                        value_status=vstats[i],
                        log2_fc_vs_control=log2_fcs[i],
                        q_value=adj_ps[i],
                    )
                )

        if b_pmhc["obs_id"]:
            m = len(b_pmhc["obs_id"])
            pmhc_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(b_pmhc["obs_id"], type=pa.int64()),
                        pa.array(b_pmhc["sample_id"], type=pa.int32()),
                        pa.array(b_pmhc["peptide"], type=pa.string()),
                        pa.array(b_pmhc["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_pmhc["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(b_pmhc["source_record_id"], type=pa.string()),
                        pa.array(b_pmhc["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array(b_pmhc["endpoint"], type=pa.string()),
                        pa.array(b_pmhc["value"], type=pa.float64()),
                        pa.array(b_pmhc["qualifier"], type=pa.string()),
                        pa.array(b_pmhc["unit"], type=pa.string()),
                        pa.array(b_pmhc["is_below_lod"], type=pa.bool_()),
                        pa.array(b_pmhc["lod_value"], type=pa.float64()),
                        pa.array(b_pmhc["unit_review_status"], type=pa.string()),
                        pa.array(b_pmhc["qualifier_provenance"], type=pa.string()),
                        pa.array(b_pmhc["measurement_relation"], type=pa.string()),
                        pa.array(b_pmhc["value_lower"], type=pa.float64()),
                        pa.array(b_pmhc["value_upper"], type=pa.float64()),
                        pa.array(b_pmhc["lower_inclusive"], type=pa.bool_()),
                        pa.array(b_pmhc["upper_inclusive"], type=pa.bool_()),
                        pa.array(b_pmhc["raw_value"], type=pa.float64()),
                        pa.array(b_pmhc["raw_qualifier"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["unreviewed"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_pmhc["operator_evidence"], type=pa.string()),
                        pa.array(b_pmhc["source_category"], type=pa.string()),
                        pa.array(b_pmhc["source_reference_id"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                    ],
                    schema=PMHC_ASSAYS_SCHEMA,
                )
            )
            counts["pmhc"] += m

        if b_bulk["obs_id"]:
            m = len(b_bulk["obs_id"])
            bulk_ms_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(b_bulk["obs_id"], type=pa.int64()),
                        pa.array(b_bulk["sample_id"], type=pa.int32()),
                        pa.array(b_bulk["peptide"], type=pa.string()),
                        pa.array(b_bulk["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([[] for _ in range(m)], type=pa.list_(pa.int32())),
                        pa.array(b_bulk["source_record_id"], type=pa.string()),
                        pa.array(b_bulk["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array([True] * m, type=pa.bool_()),
                        pa.array(b_bulk["detected"], type=pa.bool_()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.array([False] * m, type=pa.bool_()),
                        pa.array(b_bulk["ms_id_evidence"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.nulls(m, type=pa.int32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.int16()),
                        pa.nulls(m, type=pa.int16()),
                        pa.array(b_bulk["intensity"], type=pa.float64()),
                        pa.array(b_bulk["intensity_unit"], type=pa.string()),
                        pa.array(b_bulk["is_below_lod"], type=pa.bool_()),
                        pa.array(b_bulk["lod_value"], type=pa.float64()),
                        pa.array(b_bulk["lod_basis"], type=pa.string()),
                        pa.nulls(m, type=pa.int8()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.nulls(m, type=pa.float32()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["processing_assay_synthetic_ms"] * m, type=pa.string()),
                        pa.array(["admitted"] * m, type=pa.string()),
                        pa.array(["msms_direct"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                    ],
                    schema=MS_PEPTIDES_SCHEMA,
                )
            )
            counts["bulk_ms"] += m

        if b_proc["obs_id"]:
            m = len(b_proc["obs_id"])
            proc_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(b_proc["obs_id"], type=pa.int64()),
                        pa.array(b_proc["sample_id"], type=pa.int32()),
                        pa.array(b_proc["peptide"], type=pa.string()),
                        pa.array(b_proc["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_proc["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(b_proc["source_record_id"], type=pa.string()),
                        pa.array(b_proc["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array(b_proc["processing_stage"], type=pa.string()),
                        pa.array(b_proc["substrate_protein_id"], type=pa.int32()),
                        pa.array(b_proc["precursor_peptide"], type=pa.string()),
                        pa.array(b_proc["cleavage_site"], type=pa.int16()),
                        pa.array(b_proc["endpoint"], type=pa.string()),
                        pa.array(b_proc["value"], type=pa.float64()),
                        pa.array(b_proc["qualifier"], type=pa.string()),
                        pa.array(b_proc["unit"], type=pa.string()),
                        pa.array(b_proc["is_below_lod"], type=pa.bool_()),
                        pa.array(b_proc["lod_value"], type=pa.float64()),
                    ],
                    schema=PROCESSING_ASSAYS_SCHEMA,
                )
            )
            counts["processing"] += m

        if b_rec["obs_id"]:
            m = len(b_rec["obs_id"])
            receptor_writer.write(
                pa.Table.from_arrays(
                    [
                        pa.array(b_rec["obs_id"], type=pa.int64()),
                        pa.array(b_rec["sample_id"], type=pa.int32()),
                        pa.array(b_rec["peptide"], type=pa.string()),
                        pa.array(b_rec["peptide_proforma"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_rec["mhc_ids"], type=pa.list_(pa.int32())),
                        pa.array(b_rec["source_record_id"], type=pa.string()),
                        pa.array(b_rec["training_set_overlap"], type=pa.list_(pa.string())),
                        pa.array(b_rec["receptor_family"], type=pa.string()),
                        pa.array(b_rec["coreceptor"], type=pa.string()),
                        pa.array(b_rec["receptor_gene"], type=pa.string()),
                        pa.array(b_rec["assay_family"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_rec["antigen_origin"], type=pa.string()),
                        pa.array(b_rec["effector_tcr_name"], type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(["missing"] * m, type=pa.string()),
                        pa.array(b_rec["receptor_origin"], type=pa.string()),
                        pa.array(b_rec["pmhc_presentation_format"], type=pa.string()),
                        pa.array(["none"] * m, type=pa.string()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array([[] for _ in range(m)], type=pa.list_(pa.string())),
                        pa.nulls(m, type=pa.float32()),
                        pa.array([""] * m, type=pa.string()),
                        pa.array(b_rec["endpoint"], type=pa.string()),
                        pa.array(b_rec["value"], type=pa.float64()),
                        pa.array(b_rec["qualifier"], type=pa.string()),
                        pa.array(b_rec["unit"], type=pa.string()),
                        pa.nulls(m, type=pa.int32()),
                        pa.nulls(m, type=pa.int32()),
                    ],
                    schema=RECEPTOR_ASSAYS_SCHEMA,
                )
            )
            counts["receptor"] += m
        del df
    # Aggregate sample-level ms_id_evidence across all rows of each MS sample (#1855)
    # so missing row 0 never leaves a sample with detected observations labeled "unobserved".
    for sid, evs_s in pa_sid_ev_sets.items():
        samples.row(sid)["ms_id_evidence"] = _aggregate_sample_ms_id_evidence(
            evs_s, has_detected=(sid in pa_sid_has_det)
        )
    return counts


def _stream_tcell_to_receptor(
    *,
    tcell_path: Path | None,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
) -> int:
    """Stream 100% of ``tcell_immunogenicity/training.parquet`` into ``receptor_assays``."""
    if tcell_path is None or not tcell_path.is_file():
        return 0
    pf = pq.ParquetFile(tcell_path)
    n_emitted = 0
    allele_cache: dict[str, tuple[list[int], str, str]] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        n = len(df)
        if n == 0:
            continue

        peps = [p.strip().upper() for p in _df_str_col(df, "peptide")]
        wts = [p.strip().upper() for p in _df_str_col(df, "wt_peptide")]
        asets = _df_str_col(df, "mhc_allele_set")
        malleles = _df_str_col(df, "mhc_allele")
        mclss = _df_str_col(df, "reported_mhc_class")
        msps = _df_str_col(df, "mhc_species")
        hsps = _df_str_col(df, "host_species")
        sorgs = _df_str_col(df, "epitope_source_organism")
        rec_fams = _df_str_col(df, "effector_receptor_family")
        corecs = _df_str_col(df, "coreceptor")
        rec_genes = _df_str_col(df, "receptor_gene")
        afams = _df_str_col(df, "assay_family")
        invivos = _df_str_col(df, "in_vivo_exposure")
        apcs = _df_str_col(df, "apc_context")
        ant_orgs = _df_str_col(df, "antigen_origin")
        rep_types = _df_str_col(df, "effector_repertoire_type")
        tcrs = _df_str_col(df, "effector_tcr_name")
        hmhcs = _df_str_col(df, "host_mhc_genotype")
        mods_imm = _df_str_col(df, "immunogenicity_modality")
        resps = _df_str_col(df, "response_measured")
        amethods = _df_str_col(df, "assay_method")
        deliv_primary = _df_str_col(df, "antigen_delivery")
        deliv_mode = _df_str_col(df, "antigen_delivery_mode")
        delivs = [d1 or d2 for d1, d2 in zip(deliv_primary, deliv_mode, strict=False)]
        is_pred_tcell = (
            df["is_predicted_restriction"].fillna(False).astype(bool).tolist()
            if "is_predicted_restriction" in df.columns
            else [False] * n
        )
        qvals = (
            [_opt_float(v) for v in df["quantitative_value"].tolist()]
            if "quantitative_value" in df.columns
            else [None] * n
        )
        tvals = df["target_value"].tolist() if "target_value" in df.columns else [None] * n
        ineqs = _df_str_col(df, "measurement_inequality")
        munits = _df_str_col(df, "measurement_units")
        ntest = (
            [_opt_int(v) for v in df["n_subjects_tested"].tolist()]
            if "n_subjects_tested" in df.columns
            else [None] * n
        )
        npos = (
            [_opt_int(v) for v in df["n_subjects_positive"].tolist()]
            if "n_subjects_positive" in df.columns
            else [None] * n
        )
        ex_ids = _df_str_col(df, "example_id")
        saids = _df_str_col(df, "source_assay_id")
        sds = _df_str_col(df, "source_dataset", "iedb_tcell")
        sgids = _df_str_col(df, "study_group_id")
        rpmids = (
            [parse_pmid(v) for v in df["reference_pmid"].tolist()]
            if "reference_pmid" in df.columns
            else (
                [parse_pmid(v) for v in df["pmid"].tolist()] if "pmid" in df.columns else [None] * n
            )
        )
        ryears = (
            [_opt_int(v) for v in df["reference_year"].tolist()]
            if "reference_year" in df.columns
            else [None] * n
        )
        diseases = _df_str_col(df, "disease_context")
        pmhc_bind_conf = (
            df["pmhc_binding_confirmed"].tolist()
            if "pmhc_binding_confirmed" in df.columns
            else [None] * n
        )

        ov_flags = overlap_index.flags_for_list(peps)

        obs_ids: list[int] = []
        sample_ids: list[int] = []
        proformas: list[str] = []
        row_mhc_ids: list[list[int] | None] = []
        src_rec_ids: list[str] = []
        rfam_out: list[str] = []
        corec_out: list[str] = []
        ant_orig_out: list[str] = []
        tcr_src_out: list[str] = []
        pmhc_fmt_out: list[str] = []
        ev_crit_out: list[list[str]] = []
        ep_out: list[str] = []
        val_out: list[float | None] = []
        qual_out: list[str] = []
        unit_out: list[str] = []

        for i in range(n):
            is_pred = bool(is_pred_tcell[i])
            tok = asets[i].strip() or malleles[i].strip() or ("" if is_pred else hmhcs[i].strip())
            res = allele_cache.get(tok)
            if res is None:
                res = mhc_builder.resolve_allele_set(tok, is_untyped_modality=True)
                allele_cache[tok] = res
            mids, res_stat, cat_cls = res
            corec_clean = _normalize_coreceptor(corecs[i])
            mhc_cls = cat_cls or _normalize_mhc_class(mclss[i])
            if not mhc_cls:
                if corec_clean == "CD8":
                    mhc_cls = "I"
                elif corec_clean == "CD4":
                    mhc_cls = "II"

            deliv_raw = delivs[i].strip().lower()
            am_low = amethods[i].strip().lower()
            if deliv_raw in {"endogenous", "endogenous_processed"}:
                tcell_pw = "endogenous_mhc_presentation"
                tcell_deliv = "endogenous"
                tcell_prep = "cellular"
                tcell_pmhc_fmt = "endogenous_cellular_pmhc"
            elif deliv_raw == "exogenous_peptide":
                tcell_pw = "exogenous_peptide_loading"
                tcell_deliv = "exogenous_peptide"
                tcell_prep = "cellular"
                tcell_pmhc_fmt = "pulsed_cellular_pmhc"
            elif deliv_raw == "whole_protein_or_organism":
                tcell_pw = "whole_antigen_uptake"
                tcell_deliv = "whole_protein_or_organism"
                tcell_prep = "cellular"
                tcell_pmhc_fmt = "whole_antigen_cellular_pmhc"
            elif deliv_raw == "preformed_pmhc_multimer":
                tcell_pw = "preformed_pmhc"
                tcell_deliv = "preformed_pmhc_multimer"
                tcell_prep = "purified"
                if "barcoded" in am_low or "umi" in am_low:
                    tcell_pmhc_fmt = "pmhc_barcoded_multimer_pool"
                elif "dextramer" in am_low:
                    tcell_pmhc_fmt = "pmhc_dextramer"
                elif "monomer" in am_low:
                    tcell_pmhc_fmt = "pmhc_monomer"
                else:
                    tcell_pmhc_fmt = "pmhc_multimer_other"
            else:
                tcell_pw = "unknown"
                tcell_deliv = deliv_raw if deliv_raw in DELIVERY_MODE_VALUES else "other"
                tcell_prep = "cellular"
                tcell_pmhc_fmt = "unspecified"

            rep_raw = rep_types[i].strip().lower()
            tcell_src_type = (
                "tcr_clone_or_transduced"
                if rep_raw == "tcr_clone_or_transduced"
                else "polyclonal_repertoire"
            )

            pm = rpmids[i]
            yr = (
                ryears[i]
                or (pmid_to_year.get(pm) if pm is not None else None)
                or _extract_year_from_text(sds[i])
            )
            sp_apc = _normalize_species_token(hsps[i] or msps[i])
            sp_mhc = _normalize_species_token(msps[i] or hsps[i])
            sp_ant = _normalize_species_token(sorgs[i])
            study = sgids[i] or (f"pmid:{pm}" if pm is not None else f"tcell:{sds[i]}")
            pred_tok = ":pred" if is_pred else ""
            skey = (
                f"tcell:{sds[i]}:{study}:{afams[i]}:{tcell_deliv}:{invivos[i]}:"
                f"{apcs[i]}:{mhc_cls}{pred_tok}"
            )
            sid = samples.get_or_add(
                skey,
                study_id=study,
                dataset_id=sds[i] or "iedb_tcell",
                pmid=pm,
                reference_year=yr,
                species_apc=sp_apc,
                species_mhc=sp_mhc,
                species_antigen=sp_ant,
                disease=diseases[i],
                mhc_ids=[],
                mhc_class=mhc_cls,
                mhc_resolution_status=res_stat,
                has_predicted_restriction=is_pred,
                processing_pathway=tcell_pw,
                assay_preparation=tcell_prep,
                assay_mechanism=amethods[i] or afams[i],
                assay_detector=resps[i] or afams[i],
                delivery_mode=tcell_deliv,
            )
            oid = next(obs_counter)
            obs_ids.append(oid)
            sample_ids.append(sid)
            proformas.append(_resolve_proforma_cached(peps[i], "", ptm_cache))
            row_mhc_ids.append(mids)
            src_rec_ids.append(saids[i] or ex_ids[i] or f"tcell:{oid}")
            rfam_out.append(rec_fams[i] or "tcr")
            corec_out.append(corec_clean)
            ant_orig_out.append(_normalize_antigen_origin(ant_orgs[i]))
            tcr_src_out.append(tcell_src_type)
            pmhc_fmt_out.append(tcell_pmhc_fmt)
            ev_crit_out.append(["pmhc_binding_confirmed"] if pmhc_bind_conf[i] is True else [])
            raw_ep = mods_imm[i] or resps[i] or "tcell_response"
            ep_out.append("tcr_binding" if raw_ep == "pmhc_multimer" else raw_ep)

            if qvals[i] is not None:
                val_out.append(qvals[i])
                unit_out.append(munits[i])
                qual_out.append(ineqs[i] or "=")
            elif tvals[i] is not None and not pd.isna(tvals[i]):
                val_out.append(1.0 if bool(tvals[i]) else 0.0)
                unit_out.append("binary")
                qual_out.append("=")
            else:
                val_out.append(None)
                unit_out.append(munits[i])
                qual_out.append(ineqs[i] or "=")

            _record_peptide_species(peptides_by_species, peps[i], sorgs[i], samples.row(sid))

        tbl = pa.Table.from_arrays(
            [
                pa.array(obs_ids, type=pa.int64()),
                pa.array(sample_ids, type=pa.int32()),
                pa.array(peps, type=pa.string()),
                pa.array(proformas, type=pa.string()),
                pa.array(wts, type=pa.string()),
                pa.array(row_mhc_ids, type=pa.list_(pa.int32())),
                pa.array(src_rec_ids, type=pa.string()),
                pa.array(ov_flags, type=pa.list_(pa.string())),
                pa.array(rfam_out, type=pa.string()),
                pa.array(corec_out, type=pa.string()),
                pa.array(rec_genes, type=pa.string()),
                pa.array(afams, type=pa.string()),
                pa.array(invivos, type=pa.string()),
                pa.array(apcs, type=pa.string()),
                pa.array(ant_orig_out, type=pa.string()),
                pa.array(tcrs, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array(["missing"] * n, type=pa.string()),
                pa.array(tcr_src_out, type=pa.string()),
                pa.array(pmhc_fmt_out, type=pa.string()),
                pa.array(["none"] * n, type=pa.string()),
                pa.array([""] * n, type=pa.string()),
                pa.array(ev_crit_out, type=pa.list_(pa.string())),
                pa.nulls(n, type=pa.float32()),
                pa.array(hmhcs, type=pa.string()),
                pa.array(ep_out, type=pa.string()),
                pa.array(val_out, type=pa.float64()),
                pa.array(qual_out, type=pa.string()),
                pa.array(unit_out, type=pa.string()),
                pa.array(ntest, type=pa.int32()),
                pa.array(npos, type=pa.int32()),
            ],
            schema=RECEPTOR_ASSAYS_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += n
        del df, tbl
    return n_emitted


_CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_VDJDB_SPECIES_MAP: dict[str, str] = {
    "homosapiens": "Homo sapiens",
    "musmusculus": "Mus musculus",
    "macacamulatta": "Macaca mulatta",
    "bostaurus": "Bos taurus",
}
_VDJDB_10X_APPNOTE_SUBSTR = "10xgenomics.com/resources/application-notes"


@contextmanager
def _open_vdjdb_lines(path: Path) -> Generator[Iterator[str], None, None]:
    """Stream UTF-8 lines from a VDJdb archive (``.zip``) or TSV (``.txt`` / ``.txt.gz``)."""
    name_low = path.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            members = zf.namelist()
            target = next(
                (m for m in members if m.endswith("vdjdb_full.txt.gz")),
                None,
            ) or next(
                (m for m in members if m.endswith("vdjdb_full.txt")),
                None,
            )
            if target is None:
                raise ValueError(f"VDJdb archive {path} missing vdjdb_full.txt(.gz)")
            with zf.open(target) as raw:
                if target.endswith(".gz"):
                    with gzip.GzipFile(fileobj=raw) as gz:
                        yield (line.decode("utf-8", errors="replace") for line in gz)
                else:
                    yield (line.decode("utf-8", errors="replace") for line in raw)
    elif name_low.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield iter(fh)
    else:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            yield iter(fh)


def _vdjdb_mhc_candidate_tokens(mhc_class: str, mhc_a: str, mhc_b: str) -> tuple[str, ...]:
    """Return ordered MHC resolution tokens for one VDJdb ``(mhc.class, mhc.a, mhc.b)`` row.

    For Class I, ``mhc.b`` is invariant ``B2M`` so ``mhc.a`` is the sole token.
    For Class II, try the full ``mhc.a/mhc.b`` heterodimer first; if ``mhc.a`` is
    monomorphic ``HLA-DRA*01`` (2-digit), also permit fallback to the 4-digit beta
    chain ``mhc.b`` (never dropping polymorphic ``DQA1``/``DPA1`` alpha chains),
    and if ``mhc.a`` is already a mouse haplotype name (``H2-IAb`` paired with
    ``H2-Ab1``), allow fallback to ``mhc.a``.
    """
    a = mhc_a.strip()
    b = mhc_b.strip()
    cls_up = mhc_class.strip().upper()
    if not a and not b:
        return ()
    if cls_up == "MHCI" or not b or b.upper() == "B2M" or a == b:
        return (a,) if a else (b,)
    out: list[str] = [f"{a}/{b}" if a else b]
    if a.upper().startswith("HLA-DRA"):
        out.append(b)
    elif a.upper().startswith("H2-I") and b.upper().startswith(("H2-A", "H2-E")):
        out.append(a)
    return tuple(out)


def _collect_vdjdb_mhc_tokens(vdjdb_path: Path | None) -> set[str]:
    if vdjdb_path is None or not vdjdb_path.is_file():
        return set()
    tokens: set[str] = set()
    with _open_vdjdb_lines(vdjdb_path) as lines:
        header_line = next(lines, None)
        if header_line is None:
            return tokens
        hdr = header_line.rstrip("\r\n").split("\t")
        idx = {col: i for i, col in enumerate(hdr)}
        i_cls = idx.get("mhc.class")
        i_a = idx.get("mhc.a")
        i_b = idx.get("mhc.b")
        if i_a is None:
            return tokens
        n_hdr = len(hdr)
        for line in lines:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < n_hdr:
                continue
            cls_v = parts[i_cls] if i_cls is not None else ""
            a_v = parts[i_a]
            b_v = parts[i_b] if i_b is not None else ""
            for tok in _vdjdb_mhc_candidate_tokens(cls_v, a_v, b_v):
                if tok:
                    tokens.add(tok)
    return tokens


_VDJDB_ANTIGEN_SPECIES_MAP: dict[str, str] = {
    "homosapiens": "Homo sapiens",
    "musmusculus": "Mus musculus",
    "macacamulatta": "Macaca mulatta",
    "bostaurus": "Bos taurus",
    "gallusgallus": "Gallus gallus",
    "sars-cov-2": "SARS-CoV-2",
    "sars-cov": "SARS-CoV",
    "hiv-1": "HIV-1",
    "htlv-1": "Human T-lymphotropic virus 1",
    "yfv": "Yellow fever virus",
    "cmv": "Human cytomegalovirus",
    "mcmv": "Murine cytomegalovirus",
    "ebv": "Epstein-Barr virus",
    "influenzaa": "Influenza A virus",
    "influenzab": "Influenza B virus",
    "hcv": "Hepatitis C virus",
    "hbv": "Hepatitis B virus",
    "hsv-1": "Herpes simplex virus 1",
    "hsv-2": "Herpes simplex virus 2",
    "vzv": "Varicella-zoster virus",
    "lcmv": "Lymphocytic choriomeningitis virus",
    "hpv": "Human papillomavirus",
    "hpv16": "Human papillomavirus 16",
    "hpv18": "Human papillomavirus 18",
    "mcpyv": "Merkel cell polyomavirus",
    "b19": "Parvovirus B19",
    "hhv": "Human herpesvirus",
    "hhv8": "Human herpesvirus 8",
    "hhv-6b": "Human herpesvirus 6B",
    "hmpv": "Human metapneumovirus",
    "mlv": "Murine leukemia virus",
    "denv": "Dengue virus",
    "hcov-hku1": "Human coronavirus HKU1",
    "hcov-oc43": "Human coronavirus OC43",
    "hcov-229e,hcov-nl63": "Human coronavirus 229E/NL63",
    "hadv2": "Human adenovirus 2",
    "hadv5": "Human adenovirus 5",
    "adv": "Adenovirus",
    "vsv": "Vesicular stomatitis virus",
    "rsv": "Respiratory syncytial virus",
    "coxsackievirusb": "Coxsackievirus B",
    "rotavirusa": "Rotavirus A",
    "vacciniavirus": "Vaccinia virus",
    "murineleukemiavirus": "Murine leukemia virus",
    "m.tuberculosis": "Mycobacterium tuberculosis",
    "mycobacteriumtuberculosis": "Mycobacterium tuberculosis",
    "m.avium": "Mycobacterium avium",
    "s.pneumoniae": "Streptococcus pneumoniae",
    "e.coli": "Escherichia coli",
    "trypanosomacruzi": "Trypanosoma cruzi",
    "plasmodiumfalciparum": "Plasmodium falciparum",
    "plasmodiumberghei": "Plasmodium berghei",
    "toxoplasmagondii": "Toxoplasma gondii",
    "synthetic": "Synthetic",
    "unknown": "Unknown",
}


def _normalize_vdjdb_species(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    low = s.lower()
    mapped = _VDJDB_ANTIGEN_SPECIES_MAP.get(low) or _VDJDB_SPECIES_MAP.get(low)
    if mapped is not None:
        return mapped
    if "-" in s:
        # Preserve hyphenated pathogen identifiers like HCoV-OC43 / SARS-CoV-2 without mangling.
        return s
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return _normalize_species_token(spaced)


def _normalize_vdjdb_method_tokens(raw: str) -> str:
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    return ",".join(dict.fromkeys(tokens))


def _parse_vdjdb_frequency(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    if "/" in s:
        parts = re.split(r"/+", s, maxsplit=1)
        if len(parts) == 2:
            try:
                num, den = float(parts[0]), float(parts[1])
                if den > 0.0 and 0.0 <= num <= den:
                    return num / den
            except ValueError:
                return None
        return None
    if s.endswith("%"):
        try:
            v = float(s[:-1]) / 100.0
            return v if 0.0 <= v <= 1.0 else None
        except ValueError:
            return None
    try:
        v = float(s)
        return v if 0.0 <= v <= 1.0 else None
    except ValueError:
        return None


def _classify_vdjdb_cohort_exposure(cohort_raw: str) -> str:
    low = cohort_raw.strip().lower()
    if not low:
        return ""
    if any(tok in low for tok in ("vaccin", "yfv")):
        return "vaccination"
    if any(
        tok in low
        for tok in ("cancer", "melanoma", "tumor", "carcinoma", "leukemia", "aml", "nsclc")
    ):
        return "cancer"
    if any(tok in low for tok in ("autoimm", "t1d", "celiac", "diabetes", "arthritis", "lupus")):
        return "autoimmunity"
    if any(
        tok in low
        for tok in (
            "covid",
            "incov",
            "sars",
            "hiv",
            "cmv",
            "ebv",
            "hcv",
            "hbv",
            "flu",
            "influenza",
            "infect",
            "convalescent",
            "tuberculosis",
        )
    ):
        return "infection"
    if low in {"hd", "healthy", "healthy donor", "healthy_donor"} or "healthy" in low:
        return "healthy_naive"
    return ""


def _prescan_vdjdb_metadata(
    vdjdb_path: Path, *, min_cdr3_len: int = 6
) -> tuple[
    frozenset[tuple[str, str]],
    frozenset[tuple[str, str]],
    frozenset[tuple[str, str]],
]:
    """Single pre-scan of VDJdb computing fixed-chain blocks, cross-study & confirmed pairs (#1781)."""
    alphas: dict[tuple[str, str], set[str]] = defaultdict(set)
    betas: dict[tuple[str, str], set[str]] = defaultdict(set)
    pair_refs: dict[tuple[str, str], set[str]] = defaultdict(set)
    confirmed_pairs: set[tuple[str, str]] = set()
    with _open_vdjdb_lines(vdjdb_path) as lines:
        header_line = next(lines, None)
        if header_line is None:
            return frozenset(), frozenset(), frozenset()
        hdr = header_line.rstrip("\r\n").split("\t")
        idx = {col: i for i, col in enumerate(hdr)}
        i_a = idx.get("cdr3.alpha")
        i_b = idx.get("cdr3.beta")
        i_ep = idx.get("antigen.epitope")
        i_ref = idx.get("reference.id")
        i_sid = idx.get("meta.study.id")
        i_ver = idx.get("method.verification")
        i_pdb = idx.get("meta.structure.id")
        i_hash = idx.get("TCR_hash")
        if i_a is None or i_b is None:
            return frozenset(), frozenset(), frozenset()
        n_hdr = len(hdr)
        for line in lines:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < n_hdr:
                continue
            ta = parts[i_a].strip().upper()
            tb = parts[i_b].strip().upper()
            if len(ta) < min_cdr3_len or len(tb) < min_cdr3_len:
                continue
            ref_v = parts[i_ref].strip() if i_ref is not None else ""
            sid_v = parts[i_sid].strip() if i_sid is not None else ""
            bkey = (ref_v, sid_v)
            alphas[bkey].add(ta)
            betas[bkey].add(tb)
            ep_v = parts[i_ep].strip().upper() if i_ep is not None else ""
            tcr_k = (
                parts[i_hash].strip()
                if (i_hash is not None and parts[i_hash].strip())
                else f"{ta}|{tb}"
            )
            if ep_v:
                pkey = (tcr_k, ep_v)
                if ref_v:
                    pair_refs[pkey].add(ref_v)
                if (i_ver is not None and parts[i_ver].strip()) or (
                    i_pdb is not None and parts[i_pdb].strip()
                ):
                    confirmed_pairs.add(pkey)
    fixed_blocks: set[tuple[str, str]] = set()
    for bkey, a_set in alphas.items():
        na = len(a_set)
        nb = len(betas[bkey])
        lo = min(na, nb)
        hi = max(na, nb)
        if 1 <= lo <= 3 and hi >= 50 and (hi / lo) >= 50.0:
            fixed_blocks.add(bkey)
    cross_study = frozenset(pk for pk, refs in pair_refs.items() if len(refs) >= 2)
    return frozenset(fixed_blocks), cross_study, frozenset(confirmed_pairs)


def _classify_vdjdb_biology(
    *,
    method_norm: str,
    verif_norm: str,
    ref_raw: str,
    singlecell_raw: str,
    sequencing_raw: str,
    pdb_id: str,
    is_fixed_chain: bool,
) -> tuple[str, str, str, str, str, str, str, str]:
    """Classify one VDJdb record into strictly orthogonal immunological axes (#1781, #1786).

    Returns ``(processing_pathway, delivery_mode, assay_preparation, assay_detector,
    assay_family, receptor_origin, pmhc_presentation_format, verification_assay)``.
    """
    rlow = ref_raw.strip().lower()
    sc_yes = singlecell_raw.strip().lower() == "yes"
    seq_low = sequencing_raw.strip().lower()

    # 1. TCR source type (how the effector clone/library was generated)
    if "phage" in method_norm:
        tcr_source = "phage_display_library"
    elif "yamtad" in method_norm or "yeast" in method_norm:
        tcr_source = "yeast_display_library"
    elif is_fixed_chain:
        tcr_source = "fixed_chain_library"
    elif sc_yes:
        tcr_source = "endogenous_single_cell_paired"
    else:
        tcr_source = "endogenous_clone_or_bulk_paired"

    # 2. Antigen processing pathway, pMHC presentation format, delivery, prep, detector, assay_family
    if "phage" in method_norm:
        pw = "preformed_pmhc"
        deliv = "recombinant_pmhc"
        prep = "phage_display"
        det = "phage_bead_panning"
        afam = "phage_display_tcr"
        pmhc_fmt = "immobilized_recombinant_pmhc"
    elif "yamtad" in method_norm or "yeast" in method_norm:
        pw = "covalent_sct_display"
        deliv = "single_chain_trimer"
        prep = "yeast_display"
        det = "yeast_sct_selection"
        afam = "yeast_display_pmhc_tcr"
        pmhc_fmt = "yeast_sct_pmhc"
    elif "dextramer-umi" in method_norm or _VDJDB_10X_APPNOTE_SUBSTR in rlow:
        pw = "preformed_pmhc"
        deliv = "preformed_pmhc_multimer"
        prep = "purified"
        det = "dextramer_umi_sequencing"
        afam = "pmhc_dextramer_umi"
        pmhc_fmt = "pmhc_barcoded_multimer_pool"
    elif "dextramer" in method_norm:
        pw = "preformed_pmhc"
        deliv = "preformed_pmhc_multimer"
        prep = "purified"
        det = "flow_cytometry_sorting"
        afam = "pmhc_dextramer_sort"
        pmhc_fmt = "pmhc_dextramer"
    elif "tetramer" in method_norm:
        pw = "preformed_pmhc"
        deliv = "preformed_pmhc_multimer"
        prep = "purified"
        det = "flow_cytometry_sorting"
        afam = "pmhc_tetramer_sort"
        pmhc_fmt = "pmhc_tetramer"
    elif "monomer-sort" in method_norm:
        pw = "preformed_pmhc"
        deliv = "recombinant_pmhc"
        prep = "purified"
        det = "flow_cytometry_sorting"
        afam = "pmhc_multimer"
        pmhc_fmt = "pmhc_monomer"
    elif any(tok in method_norm for tok in ("streptamer", "pentamer", "pelimer", "multimer")):
        pw = "preformed_pmhc"
        deliv = "preformed_pmhc_multimer"
        prep = "purified"
        det = "flow_cytometry_sorting"
        afam = "pmhc_multimer"
        pmhc_fmt = "pmhc_multimer_other"
    elif "antigen-expressing" in method_norm or "t-scan" in method_norm:
        pw = "endogenous_mhc_presentation"
        deliv = "endogenous"
        prep = "cellular"
        det = "functional_target_activation"
        afam = "antigen_target_functional"
        pmhc_fmt = "endogenous_cellular_pmhc"
    elif any(
        tok in method_norm
        for tok in (
            "antigen-loaded",
            "peptide-stimulation",
            "peptide-restimulation",
            "elispot",
            "ifng",
            "elisa",
            "tnf",
            "cd137",
            "nfat",
            "cultured-t-cells",
            "ctl",
            "limiting-dilution",
        )
    ):
        pw = "exogenous_peptide_loading"
        deliv = "exogenous_peptide"
        prep = "cellular"
        det = "nfat_luminescence" if "nfat" in method_norm else "functional_target_activation"
        afam = "antigen_target_functional"
        pmhc_fmt = "pulsed_cellular_pmhc"
    elif "structural" in method_norm or (
        not method_norm and ("structural" in verif_norm or pdb_id)
    ):
        pw = "preformed_pmhc"
        deliv = "recombinant_pmhc"
        prep = "purified"
        det = "x_ray_or_cryoem"
        afam = "structural_tcr"
        pmhc_fmt = "structural_complex"
    else:
        pw = "unknown"
        deliv = "other"
        prep = "unknown"
        det = (
            "single_cell_rna_seq"
            if "rna-seq" in seq_low
            else (
                "amplicon_seq"
                if "amplicon" in seq_low
                else ("sanger_seq" if "sanger" in seq_low else "unspecified")
            )
        )
        afam = "tcr_specificity"
        pmhc_fmt = "unspecified"

    # 3. Highest-tier independent confirmation assay (explicit biology, not bare "verified")
    if "structural" in verif_norm or pdb_id:
        ver_assay = "structural_pdb"
    elif "direct" in verif_norm:
        ver_assay = "direct_biophysical"
    elif "antigen-expressing" in verif_norm:
        ver_assay = "functional_endogenous_targets"
    elif "antigen-loaded" in verif_norm:
        ver_assay = "functional_pulsed_targets"
    elif any(tok in verif_norm for tok in ("tetramer", "dextramer", "pentamer", "multimer")):
        ver_assay = "multimer_restain"
    else:
        ver_assay = "none"

    return pw, deliv, prep, det, afam, tcr_source, pmhc_fmt, ver_assay


def _build_vdjdb_evidence_criteria(
    *,
    method_norm: str,
    verif_norm: str,
    singlecell_raw: str,
    sequencing_raw: str,
    clonal_freq: float | None,
    pdb_id: str,
    cdr3fix_a: str,
    cdr3fix_b: str,
    is_cross_study: bool,
    is_cross_entry_confirmed: bool,
) -> list[str]:
    crit: list[str] = []
    # Primary selection / identification signals
    if "dextramer-umi" in method_norm:
        crit.append("primary:dextramer_umi")
    elif "dextramer" in method_norm:
        crit.append("primary:dextramer_sort")
    if "tetramer" in method_norm:
        crit.append("primary:tetramer_sort")
    if "monomer-sort" in method_norm:
        crit.append("primary:monomer_sort")
    if any(tok in method_norm for tok in ("streptamer", "pentamer", "pelimer", "multimer")):
        crit.append("primary:multimer_other")
    if "phage" in method_norm:
        crit.append("primary:phage_bead_panning")
    if "yamtad" in method_norm or "yeast" in method_norm:
        crit.append("primary:yeast_sct")
    if "antigen-expressing" in method_norm:
        crit.append("primary:functional_endogenous_targets")
    if "antigen-loaded" in method_norm:
        crit.append("primary:functional_pulsed_targets")
    if "cultured-t-cells" in method_norm:
        crit.append("primary:cultured_t_cells")
    if "peptide-stimulation" in method_norm or "peptide-restimulation" in method_norm:
        crit.append("primary:peptide_stimulation")
    if "t-scan" in method_norm:
        crit.append("primary:t_scan")
    if "nfat" in method_norm:
        crit.append("primary:nfat_reporter")
    if "cd137" in method_norm:
        crit.append("primary:cd137")
    if any(tok in method_norm for tok in ("elispot", "ifng", "elisa", "tnf")):
        crit.append("primary:cytokine_or_elispot")
    if "limiting-dilution" in method_norm:
        crit.append("primary:limiting_dilution_clone")
    if "structural" in method_norm:
        crit.append("primary:structural_pdb")

    # Pairing & sequencing provenance
    if singlecell_raw.strip().lower() == "yes":
        crit.append("pairing:single_cell")
    seq_norm = _normalize_vdjdb_method_tokens(sequencing_raw)
    for tok in seq_norm.split(","):
        if tok:
            crit.append(f"seq:{tok.replace('-', '_')}")

    # Independent secondary confirmation assays
    if "structural" in verif_norm:
        crit.append("confirmed:structural_pdb")
    if "direct" in verif_norm:
        crit.append("confirmed:direct_biophysical")
    if "antigen-expressing" in verif_norm:
        crit.append("confirmed:functional_endogenous_targets")
    if "antigen-loaded" in verif_norm:
        crit.append("confirmed:functional_pulsed_targets")
    if any(tok in verif_norm for tok in ("tetramer", "dextramer", "pentamer", "multimer")):
        crit.append("confirmed:multimer_restain")

    # Quantitative clonal, cross-study, structural, and sequence-QC evidence
    if clonal_freq is not None:
        crit.append("clonal_frequency_reported")
    if is_cross_study:
        crit.append("cross_study_replicated")
    if is_cross_entry_confirmed and not verif_norm and not pdb_id:
        crit.append("cross_entry_confirmed_match")
    if pdb_id:
        crit.append(f"pdb:{pdb_id}")
    if cdr3fix_a and ("'good': False" in cdr3fix_a or '"good": false' in cdr3fix_a):
        crit.append("qc:cdr3fix_alpha_failed")
    if cdr3fix_b and ("'good': False" in cdr3fix_b or '"good": false' in cdr3fix_b):
        crit.append("qc:cdr3fix_beta_failed")
    if (cdr3fix_a and ("'fixNeeded': True" in cdr3fix_a or '"fixNeeded": true' in cdr3fix_a)) or (
        cdr3fix_b and ("'fixNeeded': True" in cdr3fix_b or '"fixNeeded": true' in cdr3fix_b)
    ):
        crit.append("qc:cdr3fix_modified")

    return sorted(dict.fromkeys(crit))


def _parse_vdjdb_reference(
    ref_raw: str, pmid_to_year: Mapping[int, int]
) -> tuple[int | None, str, int | None]:
    ref = ref_raw.strip()
    pmid: int | None = None
    m = re.search(r"PMID:(\d+)", ref, flags=re.IGNORECASE)
    if m:
        pmid = parse_pmid(m.group(1))
    if pmid is not None:
        return pmid, f"pmid:{pmid}", pmid_to_year.get(pmid)
    if not ref:
        return None, "vdjdb:unspecified", None
    yr: int | None = None
    if _VDJDB_10X_APPNOTE_SUBSTR in ref.lower():
        yr = 2019
    else:
        yr = _extract_year_from_text(ref)
        if yr is None:
            m_pat = re.search(r"\b(?:US|WO|EP)(19[89]\d|20[0-2]\d)\d{4,}", ref)
            if m_pat:
                yr = int(m_pat.group(1))
    clean_ref = re.sub(r"^https?://", "", ref).rstrip("/#")
    return None, f"vdjdb_ref:{clean_ref}", yr


_STANDARD_CODON_TABLE: dict[str, str] = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "AGT": "S",
    "AGC": "S",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "AGA": "R",
    "AGG": "R",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}
_IMGT_J_FR4_RE1 = re.compile(r"([FWCLIVY])([GA].GT[A-Z]{5,9})$")
_IMGT_J_FR4_RE2 = re.compile(r"([FWCL])([GA].G[A-Z]{6,10})$")


def _translate_imgt_gapped_v(nt_seq: str, frame: int) -> str:
    s = nt_seq.upper().replace("\n", "").replace(" ", "")
    offset = max(0, frame - 1)
    out: list[str] = []
    for i in range(offset, len(s) - 2, 3):
        codon = s[i : i + 3]
        if codon == "...":
            out.append(".")
        elif "." in codon or len(codon) < 3:
            out.append("X")
        else:
            out.append(_STANDARD_CODON_TABLE.get(codon, "X"))
    return "".join(out)


def _translate_imgt_ungapped_j(nt_seq: str, frame: int) -> str:
    s = nt_seq.upper().replace(".", "").replace("\n", "").replace(" ", "")
    offset = max(0, frame - 1)
    return "".join(
        _STANDARD_CODON_TABLE.get(s[i : i + 3], "X") for i in range(offset, len(s) - 2, 3)
    )


def _canonicalize_imgt_species_dir(sp_dir: str) -> tuple[str, bool] | None:
    """Map an IMGT reference folder name to ``(canonical_species, is_strain_fallback)``."""
    raw = sp_dir.strip()
    if not raw or raw.lower() == "nonhuman_primates":
        return None
    if raw.startswith("Mus_musculus_"):
        return "Mus musculus", True
    if raw.startswith("Homo_sapiens_"):
        return "Homo sapiens", True
    return raw.replace("_", " "), False


class ImgtTcrGermlineCatalog:
    """Cross-species IMGT/V-QUEST germline V/J catalog for full TCR V-domain reconstruction (#1781, #1786).

    Loads IMGT-gapped ``TRAV``/``TRBV`` and ``TRAJ``/``TRBJ`` FASTA tables across all vertebrate
    species in ``IMGT_V-QUEST_reference_directory.zip`` (or an unpacked directory), extracting
    exact pre-Cys104 V prefixes (FR1-CDR1-FR2-CDR2-FR3) and post-118 J suffixes (FR4).
    """

    def __init__(self, source_path: Path | str) -> None:
        self.source_path = Path(source_path)
        self.source_sha256: str = (
            file_sha256(self.source_path) if self.source_path.is_file() else ""
        )
        # (species, allele) -> (prefix_before_104, c104_aa, functionality, is_strain_fallback)
        self._v_alleles: dict[tuple[str, str], tuple[str, str, str, bool]] = {}
        self._v_genes: dict[tuple[str, str], tuple[str, str, str, bool, bool]] = {}
        # (species, allele) -> (suffix_after_118, j118_aa, functionality, is_strain_fallback)
        self._j_alleles: dict[tuple[str, str], tuple[str, str, str, bool]] = {}
        self._j_genes: dict[tuple[str, str], tuple[str, str, str, bool, bool]] = {}
        self._species_loaded: set[str] = set()
        self._load()

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(sorted(self._species_loaded))

    def _iter_tr_fastas(self) -> Iterator[tuple[str, str, str]]:
        """Yield ``(species_dir, locus, fasta_text)`` across all TR loci."""
        wanted_loci = {"TRAV", "TRAJ", "TRBV", "TRBJ"}
        if self.source_path.is_dir():
            for path in sorted(self.source_path.rglob("*.fasta")):
                locus = path.stem.upper()
                if locus not in wanted_loci or path.parent.name.upper() != "TR":
                    continue
                yield (
                    path.parent.parent.name,
                    locus,
                    path.read_text(encoding="utf-8", errors="replace"),
                )
            return
        with zipfile.ZipFile(self.source_path) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".fasta"):
                    continue
                parts = member.strip("/").split("/")
                if len(parts) < 3 or parts[-2].upper() != "TR":
                    continue
                locus = Path(parts[-1]).stem.upper()
                if locus not in wanted_loci:
                    continue
                yield parts[-3], locus, zf.read(member).decode("utf-8", errors="replace")

    def _parse_fasta_records(self, text: str) -> Iterator[tuple[str, str]]:
        hdr: str | None = None
        seq_parts: list[str] = []
        for line in text.splitlines():
            if line.startswith(">"):
                if hdr is not None:
                    yield hdr, "".join(seq_parts)
                hdr = line[1:]
                seq_parts = []
            elif hdr is not None:
                seq_parts.append(line.strip())
        if hdr is not None:
            yield hdr, "".join(seq_parts)

    def _load(self) -> None:
        # Process primary species folders before strain fallbacks (e.g. Mus_musculus before C57BL6J).
        entries: list[tuple[bool, str, str, str]] = []
        for sp_dir, locus, text in self._iter_tr_fastas():
            canon = _canonicalize_imgt_species_dir(sp_dir)
            if canon is None:
                continue
            sp_name, is_strain = canon
            entries.append((is_strain, sp_name, locus, text))
        entries.sort(key=lambda x: (x[0], x[1], x[2]))

        for is_strain, sp_name, locus, text in entries:
            self._species_loaded.add(sp_name)
            is_v = locus in {"TRAV", "TRBV"}
            for hdr, nt_seq in self._parse_fasta_records(text):
                fields = hdr.split("|")
                if len(fields) < 8:
                    continue
                allele = fields[1].strip()
                func = fields[3].strip()
                if not allele:
                    continue
                try:
                    frame = int(fields[7].strip())
                except ValueError:
                    frame = 1
                gene = allele.split("*", 1)[0]
                is_01 = allele.endswith("*01")
                if is_v:
                    ga = _translate_imgt_gapped_v(nt_seq, frame)
                    if len(ga) < 104:
                        continue
                    pref = ga[:103].replace(".", "")
                    c104 = ga[103]
                    if not pref or "*" in pref or "X" in pref:
                        continue
                    cur = self._v_alleles.get((sp_name, allele))
                    if cur is None or (cur[3] and not is_strain) or (cur[2] != "F" and func == "F"):
                        self._v_alleles[(sp_name, allele)] = (pref, c104, func, is_strain)
                    cur_g = self._v_genes.get((sp_name, gene))
                    if cur_g is None or (
                        not is_strain
                        and (
                            cur_g[3]
                            or (is_01 and not cur_g[4])
                            or (func == "F" and cur_g[2] != "F")
                        )
                    ):
                        self._v_genes[(sp_name, gene)] = (pref, c104, func, is_strain, is_01)
                else:
                    aa = _translate_imgt_ungapped_j(nt_seq, frame)
                    mt = _IMGT_J_FR4_RE1.search(aa) or _IMGT_J_FR4_RE2.search(aa)
                    if mt is None:
                        continue
                    j118, suff = mt.group(1), mt.group(2)
                    if not suff or "*" in suff or "X" in suff:
                        continue
                    cur = self._j_alleles.get((sp_name, allele))
                    if cur is None or (cur[3] and not is_strain) or (cur[2] != "F" and func == "F"):
                        self._j_alleles[(sp_name, allele)] = (suff, j118, func, is_strain)
                    cur_g = self._j_genes.get((sp_name, gene))
                    if cur_g is None or (
                        not is_strain
                        and (
                            cur_g[3]
                            or (is_01 and not cur_g[4])
                            or (func == "F" and cur_g[2] != "F")
                        )
                    ):
                        self._j_genes[(sp_name, gene)] = (suff, j118, func, is_strain, is_01)

    def _resolve_v(self, species: str, v_tok: str) -> tuple[str, str] | None:
        tok = v_tok.strip()
        if not tok:
            return None
        hit = self._v_alleles.get((species, tok))
        if hit is not None:
            return hit[0], hit[1]
        gene = tok.split("*", 1)[0]
        ghit = self._v_genes.get((species, gene))
        return (ghit[0], ghit[1]) if ghit is not None else None

    def _resolve_j(self, species: str, j_tok: str) -> tuple[str, str] | None:
        tok = j_tok.strip()
        if not tok:
            return None
        hit = self._j_alleles.get((species, tok))
        if hit is not None:
            return hit[0], hit[1]
        gene = tok.split("*", 1)[0]
        ghit = self._j_genes.get((species, gene))
        return (ghit[0], ghit[1]) if ghit is not None else None

    def reconstruct_chain(
        self, species: str, v_allele: str, cdr3: str, j_allele: str
    ) -> str | None:
        """Stitch ``FR1-CDR1-FR2-CDR2-FR3-CDR3-FR4`` when V, J, and IMGT anchors are valid."""
        c = cdr3.strip().upper()
        if len(c) < 6 or not _CANONICAL_AA_RE.match(c):
            return None
        v_hit = self._resolve_v(species, v_allele)
        j_hit = self._resolve_j(species, j_allele)
        if v_hit is None or j_hit is None:
            return None
        v_pref, v_c104 = v_hit
        j_suff, j_118 = j_hit
        if c[0] not in ("C", v_c104) or c[-1] not in ("F", "W", j_118):
            return None
        return f"{v_pref}{c}{j_suff}"


def _stream_vdjdb_to_receptor(
    *,
    vdjdb_path: Path | None,
    tcr_germline: ImgtTcrGermlineCatalog | None = None,
    writer: _FactParquetWriter,
    samples: SampleRegistry,
    mhc_builder: MhcCatalogBuilder,
    pmid_to_year: Mapping[int, int],
    overlap_index: _TrainingSetOverlapIndex,
    obs_counter: itertools.count[int],
    peptides_by_species: dict[str, set[str]],
    ptm_cache: dict[tuple[str, str], str],
    require_paired: bool = True,
    min_cdr3_len: int = 6,
) -> tuple[int, int]:
    """Stream paired TCR alpha/beta-pMHC records from VDJdb into ``receptor_assays`` (#1781, #1786).

    By default (``require_paired=True``), only records with both canonical 20-AA
    ``cdr3.alpha`` and ``cdr3.beta`` sequences of length >= ``min_cdr3_len`` are
    emitted so single-chain positive-only repertoire clones never leak into
    binary T-cell immunogenicity streams. When ``tcr_germline`` is supplied, paired
    rows with valid V/J alleles and IMGT 104/118 anchors are stitched into full
    ~110-120 AA V-domains (``tcr_sequence_provenance="reconstructed_from_vj_cdr3"``)
    while preserving raw CDR3s in ``tcr_cdr3_alpha`` / ``tcr_cdr3_beta``.
    """
    if vdjdb_path is None or not vdjdb_path.is_file():
        return 0, 0

    fixed_chain_blocks, cross_study_pairs, confirmed_pairs = _prescan_vdjdb_metadata(
        vdjdb_path, min_cdr3_len=min_cdr3_len
    )
    allele_cache: dict[tuple[str, str, str], tuple[list[int], str, str]] = {}
    ref_cache: dict[str, tuple[int | None, str, int | None]] = {}
    origin_cache: dict[tuple[str, str], str] = {}
    chain_recon_cache: dict[tuple[str, str, str, str], str | None] = {}
    n_emitted = 0
    n_reconstructed = 0
    chunk_size = 50_000

    buf: dict[str, list[Any]] = defaultdict(list)

    def _flush() -> None:
        nonlocal n_emitted
        m = len(buf["obs_id"])
        if m == 0:
            return
        peps_chunk = buf["peptide"]
        ov_flags = overlap_index.flags_for_list(peps_chunk)
        tbl = pa.Table.from_arrays(
            [
                pa.array(buf["obs_id"], type=pa.int64()),
                pa.array(buf["sample_id"], type=pa.int32()),
                pa.array(peps_chunk, type=pa.string()),
                pa.array(buf["peptide_proforma"], type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array(buf["mhc_ids"], type=pa.list_(pa.int32())),
                pa.array(buf["source_record_id"], type=pa.string()),
                pa.array(ov_flags, type=pa.list_(pa.string())),
                pa.array(buf["receptor_family"], type=pa.string()),
                pa.array(buf["coreceptor"], type=pa.string()),
                pa.array(buf["receptor_gene"], type=pa.string()),
                pa.array(buf["assay_family"], type=pa.string()),
                pa.array(buf["in_vivo_exposure"], type=pa.string()),
                pa.array([""] * m, type=pa.string()),
                pa.array(buf["antigen_origin"], type=pa.string()),
                pa.array(buf["effector_tcr_name"], type=pa.string()),
                pa.array(buf["tcr_alpha"], type=pa.string()),
                pa.array(buf["tcr_beta"], type=pa.string()),
                pa.array(buf["tcr_cdr3_alpha"], type=pa.string()),
                pa.array(buf["tcr_cdr3_beta"], type=pa.string()),
                pa.array(buf["tcr_sequence_provenance"], type=pa.string()),
                pa.array(buf["receptor_origin"], type=pa.string()),
                pa.array(buf["pmhc_presentation_format"], type=pa.string()),
                pa.array(buf["verification_assay"], type=pa.string()),
                pa.array(buf["curation_confidence_tier"], type=pa.string()),
                pa.array(buf["evidence_criteria"], type=pa.list_(pa.string())),
                pa.array(buf["clonal_frequency"], type=pa.float32()),
                pa.array(buf["host_mhc_genotype"], type=pa.string()),
                pa.array(["tcr_binding"] * m, type=pa.string()),
                pa.array([1.0] * m, type=pa.float64()),
                pa.array(["="] * m, type=pa.string()),
                pa.array(["binary"] * m, type=pa.string()),
                pa.nulls(m, type=pa.int32()),
                pa.nulls(m, type=pa.int32()),
            ],
            schema=RECEPTOR_ASSAYS_SCHEMA,
        )
        writer.write(tbl)
        n_emitted += m
        buf.clear()

    with _open_vdjdb_lines(vdjdb_path) as lines:
        header_line = next(lines, None)
        if header_line is None:
            return 0, 0
        hdr = header_line.rstrip("\r\n").split("\t")
        idx = {col: i for i, col in enumerate(hdr)}
        required_cols = ("cdr3.alpha", "cdr3.beta", "antigen.epitope", "mhc.a")
        if any(c not in idx for c in required_cols):
            raise ValueError(f"VDJdb table {vdjdb_path} missing required columns: {required_cols}")
        n_hdr = len(hdr)

        def _col(parts: list[str], name: str) -> str:
            ci = idx.get(name)
            return parts[ci].strip() if ci is not None and ci < len(parts) else ""

        for row_num, line in enumerate(lines, start=1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < n_hdr:
                continue
            pep = _col(parts, "antigen.epitope").upper()
            if len(pep) < 5 or not _CANONICAL_AA_RE.match(pep):
                continue

            ta = _col(parts, "cdr3.alpha").upper()
            tb = _col(parts, "cdr3.beta").upper()
            ta_ok = len(ta) >= min_cdr3_len and bool(_CANONICAL_AA_RE.match(ta))
            tb_ok = len(tb) >= min_cdr3_len and bool(_CANONICAL_AA_RE.match(tb))
            if require_paired:
                if not (ta_ok and tb_ok):
                    continue
            elif not (ta_ok or tb_ok):
                continue

            mhc_cls_raw = _col(parts, "mhc.class")
            mhc_a = _col(parts, "mhc.a")
            mhc_b = _col(parts, "mhc.b")
            akey = (mhc_cls_raw, mhc_a, mhc_b)
            res = allele_cache.get(akey)
            if res is None:
                cands = _vdjdb_mhc_candidate_tokens(mhc_cls_raw, mhc_a, mhc_b)
                mids: list[int] = []
                res_stat = "unresolved_excluded"
                cat_cls = ""
                for tok in cands:
                    mids, res_stat, cat_cls = mhc_builder.resolve_allele_set(
                        tok, is_untyped_modality=False
                    )
                    if mids:
                        break
                res = (mids, res_stat, cat_cls)
                allele_cache[akey] = res
            mids, res_stat, cat_cls = res
            mhc_cls = cat_cls or _normalize_mhc_class(mhc_cls_raw)

            subset_up = _col(parts, "meta.cell.subset").upper()
            if "CD8" in subset_up and "CD4" not in subset_up:
                corec = "CD8"
            elif "CD4" in subset_up and "CD8" not in subset_up:
                corec = "CD4"
            elif mhc_cls == "I":
                corec = "CD8"
            elif mhc_cls == "II":
                corec = "CD4"
            else:
                corec = ""
            rfam = "tcr_cd8" if corec == "CD8" else ("tcr_cd4" if corec == "CD4" else "tcr")

            sp = _normalize_vdjdb_species(_col(parts, "species"))
            ant_sp_raw = _col(parts, "antigen.species")
            ant_sp = _normalize_vdjdb_species(ant_sp_raw) if ant_sp_raw else ""
            okey = (ant_sp, sp)
            ant_origin = origin_cache.get(okey)
            if ant_origin is None:
                ant_origin, _ = classify_antigen_origin(
                    epitope_source_organism=ant_sp,
                    host_species=sp,
                )
                origin_cache[okey] = ant_origin

            ref_raw = _col(parts, "reference.id")
            r_info = ref_cache.get(ref_raw)
            if r_info is None:
                r_info = _parse_vdjdb_reference(ref_raw, pmid_to_year)
                ref_cache[ref_raw] = r_info
            pm, study_id, yr = r_info

            method_raw = _col(parts, "method.identification")
            verif_raw = _col(parts, "method.verification")
            singlecell_raw = _col(parts, "method.singlecell")
            sequencing_raw = _col(parts, "method.sequencing")
            meta_study_id = _col(parts, "meta.study.id")
            pdb_id = _col(parts, "meta.structure.id")
            score_tok = _col(parts, "vdjdb.score")
            clonal_freq = _parse_vdjdb_frequency(_col(parts, "method.frequency"))
            exposure = _classify_vdjdb_cohort_exposure(_col(parts, "meta.subject.cohort"))

            method_norm = _normalize_vdjdb_method_tokens(method_raw)
            verif_norm = _normalize_vdjdb_method_tokens(verif_raw)
            is_fixed_chain = (ref_raw, meta_study_id) in fixed_chain_blocks
            (
                pathway,
                deliv,
                prep,
                det_val,
                afam,
                tcr_src_type,
                pmhc_fmt,
                ver_assay,
            ) = _classify_vdjdb_biology(
                method_norm=method_norm,
                verif_norm=verif_norm,
                ref_raw=ref_raw,
                singlecell_raw=singlecell_raw,
                sequencing_raw=sequencing_raw,
                pdb_id=pdb_id,
                is_fixed_chain=is_fixed_chain,
            )

            mech_val = method_norm or ("structural" if pdb_id else "unspecified")
            curation_tier = f"vdjdb_score_{score_tok}" if score_tok in {"0", "1", "2", "3"} else ""
            tissue_val = _col(parts, "meta.tissue")
            skey = (
                f"vdjdb:{study_id}:{sp}:{mhc_cls}:{pathway}:{prep}:{deliv}:"
                f"{mech_val}:{det_val}:{tissue_val}:{res_stat}"
            )
            sid = samples.lookup(skey)
            if sid is None:
                spec_tags = _vdjdb_specimen_context(tissue_val)
                sid = samples.get_or_add(
                    skey,
                    study_id=study_id,
                    dataset_id="vdjdb",
                    pmid=pm,
                    reference_year=yr,
                    species_apc=sp,
                    species_mhc=sp,
                    species_antigen=ant_sp,
                    source_tissue=tissue_val,
                    mhc_ids=[],
                    mhc_class=mhc_cls,
                    mhc_resolution_status=res_stat,
                    specimen_context=spec_tags,
                    processing_pathway=pathway,
                    assay_preparation=prep,
                    assay_mechanism=mech_val,
                    assay_detector=det_val,
                    delivery_mode=deliv,
                )

            v_a, j_a = _col(parts, "v.alpha"), _col(parts, "j.alpha")
            v_b, d_b, j_b = _col(parts, "v.beta"), _col(parts, "d.beta"), _col(parts, "j.beta")
            alpha_seg = ";".join(x for x in (v_a, j_a) if x)
            beta_seg = ";".join(x for x in (v_b, d_b, j_b) if x)
            rgene_parts: list[str] = []
            if alpha_seg:
                rgene_parts.append(f"TRA:{alpha_seg}")
            if beta_seg:
                rgene_parts.append(f"TRB:{beta_seg}")
            rgene = "|".join(rgene_parts)

            tcr_hash = _col(parts, "TCR_hash")
            tcr_k = tcr_hash or f"{ta}|{tb}"
            pkey = (tcr_k, pep)
            ev_criteria = _build_vdjdb_evidence_criteria(
                method_norm=method_norm,
                verif_norm=verif_norm,
                singlecell_raw=singlecell_raw,
                sequencing_raw=sequencing_raw,
                clonal_freq=clonal_freq,
                pdb_id=pdb_id,
                cdr3fix_a=_col(parts, "cdr3fix.alpha"),
                cdr3fix_b=_col(parts, "cdr3fix.beta"),
                is_cross_study=pkey in cross_study_pairs,
                is_cross_entry_confirmed=pkey in confirmed_pairs,
            )

            src_rec = (
                f"vdjdb:{row_num}:score{score_tok}:{tcr_hash}"
                if tcr_hash
                else f"vdjdb:{row_num}:score{score_tok}"
            )

            oid = next(obs_counter)
            buf["obs_id"].append(oid)
            buf["sample_id"].append(sid)
            buf["peptide"].append(pep)
            buf["peptide_proforma"].append(_resolve_proforma_cached(pep, "", ptm_cache))
            buf["mhc_ids"].append(mids)
            buf["source_record_id"].append(src_rec)
            buf["receptor_family"].append(rfam)
            buf["coreceptor"].append(corec)
            buf["receptor_gene"].append(rgene)
            buf["assay_family"].append(afam)
            buf["in_vivo_exposure"].append(exposure)
            buf["antigen_origin"].append(ant_origin)
            buf["effector_tcr_name"].append(_col(parts, "meta.clone.id"))
            full_a: str | None = None
            full_b: str | None = None
            if tcr_germline is not None and ta_ok and tb_ok:
                ka = (sp, v_a, ta, j_a)
                if ka not in chain_recon_cache:
                    chain_recon_cache[ka] = tcr_germline.reconstruct_chain(sp, v_a, ta, j_a)
                full_a = chain_recon_cache[ka]
                if full_a is not None:
                    kb = (sp, v_b, tb, j_b)
                    if kb not in chain_recon_cache:
                        chain_recon_cache[kb] = tcr_germline.reconstruct_chain(sp, v_b, tb, j_b)
                    full_b = chain_recon_cache[kb]
            if full_a is not None and full_b is not None:
                tcr_a_out, tcr_b_out = full_a, full_b
                tcr_prov = "reconstructed_from_vj_cdr3"
                n_reconstructed += 1
            else:
                tcr_a_out = ta if ta_ok else ""
                tcr_b_out = tb if tb_ok else ""
                tcr_prov = "cdr3_vj_only"

            buf["tcr_alpha"].append(tcr_a_out)
            buf["tcr_beta"].append(tcr_b_out)
            buf["tcr_cdr3_alpha"].append(ta if ta_ok else "")
            buf["tcr_cdr3_beta"].append(tb if tb_ok else "")
            buf["tcr_sequence_provenance"].append(tcr_prov)
            buf["receptor_origin"].append(tcr_src_type)
            buf["pmhc_presentation_format"].append(pmhc_fmt)
            buf["verification_assay"].append(ver_assay)
            buf["curation_confidence_tier"].append(curation_tier)
            buf["evidence_criteria"].append(ev_criteria)
            buf["clonal_frequency"].append(clonal_freq)
            buf["host_mhc_genotype"].append(_col(parts, "meta.donor.MHC"))
            _record_peptide_species(
                peptides_by_species, pep, ant_sp or ant_sp_raw, samples.row(sid)
            )

            if len(buf["obs_id"]) >= chunk_size:
                _flush()

    _flush()
    return n_emitted, n_reconstructed


# ── Contrasts Builder (Integer FKs into ``samples`` and Observation Tables) ──


def _dm_record_stem(source_record_id: str) -> str:
    """Return structured stem before the trailing arm token when >=2 colons exist (#1783)."""
    tok = source_record_id.strip()
    if tok.count(":") >= 2:
        return tok.rsplit(":", 1)[0]
    return ""


def _select_dm_intrinsic_control(
    ra: _PmhcContrastRow,
    minus_list: Sequence[_PmhcContrastRow],
) -> tuple[_PmhcContrastRow | None, bool]:
    """Deterministically match a ``+HLA-DM`` arm to its intrinsic ``-HLA-DM`` control (#1783).

    Returns ``(control_row, is_ambiguous_skip)``. Priority order:
    1. Explicit comparator-arm prefix link (``ra.source_record_id`` starts with
       ``f"{rb.source_record_id}:"``).
    2. Unique shared structured ``source_record_id`` stem (e.g. ``PMC4077652:T2:QNT5:*``).
    3. Single unambiguous intrinsic control in the matching chemical/assay group.
    4. Multiple intrinsic controls whose ``(value, qualifier)`` agree within ``1e-9``
       relative tolerance (deterministic sorted first).
    5. Multiple incompatible intrinsic controls -> skip & count as ambiguous rather
       than silently picking an arbitrary control.
    """
    if not minus_list:
        return None, False

    if ra.source_record_id:
        explicit_prefix = [
            rb
            for rb in minus_list
            if rb.source_record_id and ra.source_record_id.startswith(f"{rb.source_record_id}:")
        ]
        if len(explicit_prefix) == 1:
            return explicit_prefix[0], False

        stem_a = _dm_record_stem(ra.source_record_id)
        if stem_a:
            stem_matches = [
                rb
                for rb in minus_list
                if rb.source_record_id and _dm_record_stem(rb.source_record_id) == stem_a
            ]
            if len(stem_matches) == 1:
                return stem_matches[0], False

    if len(minus_list) == 1:
        return minus_list[0], False

    ref = minus_list[0]
    if all(
        rb.qualifier == ref.qualifier and math.isclose(rb.value, ref.value, rel_tol=1e-9)
        for rb in minus_list[1:]
    ):
        return ref, False

    return None, True


def _build_v2_paired_comparisons(
    contrast_records: Sequence[_ContrastRecord],
    *,
    stats_out: dict[str, int] | None = None,
) -> pa.Table:
    if not contrast_records:
        return empty_table("paired_comparisons.parquet")

    cols: dict[str, list[Any]] = {f.name: [] for f in PAIRED_COMPARISONS_SCHEMA}
    cid_gen = itertools.count(0)

    qms_by_ds: dict[str, list[_QmsContrastRow]] = defaultdict(list)
    pa_by_ds: dict[str, list[_PaContrastRow]] = defaultdict(list)
    pmhc_rows: list[_PmhcContrastRow] = []
    for rec in contrast_records:
        if isinstance(rec, _QmsContrastRow):
            qms_by_ds[rec.dataset_id].append(rec)
        elif isinstance(rec, _PaContrastRow):
            pa_by_ds[rec.dataset_id].append(rec)
        else:
            pmhc_rows.append(rec)

    def _prefer_contrast_row(cand: _QmsContrastRow, cur: _QmsContrastRow) -> bool:
        """Deterministic precursor disambiguation: prefer finite observed, unmodified, higher value (#1852, #1855)."""
        cand_obs = cand.value is not None and math.isfinite(cand.value)
        cur_obs = cur.value is not None and math.isfinite(cur.value)
        if cand_obs != cur_obs:
            return cand_obs
        cand_unmod = cand.peptide_proforma == cand.peptide
        cur_unmod = cur.peptide_proforma == cur.peptide
        if cand_unmod != cur_unmod:
            return cand_unmod
        if (
            cand_obs
            and cur_obs
            and cand.value is not None
            and cur.value is not None
            and cand.value != cur.value
        ):
            return cand.value > cur.value
        if cand.stable_key and cur.stable_key and cand.stable_key != cur.stable_key:
            return cand.stable_key < cur.stable_key
        return cand.obs_id < cur.obs_id

    def _qms_analyte_key(r: _QmsContrastRow) -> tuple[str, str] | None:
        """Canonical analyte identity preventing blank-peptide protein-group collisions (#1853)."""
        if r.peptide:
            return ("peptide", r.peptide)
        if r.protein_group_id:
            return ("protein_group", r.protein_group_id)
        return None

    # 1. Quantitative MS APC perturbations, scoped cross-pool elution/compartment pairs & DIA-vs-DDA pairs.
    for ds_str, rows in sorted(qms_by_ds.items()):
        # Key controls by canonical analyte + measurement kind + scale + unit (#1853).
        # Value -1 marks an ambiguous multi-row protein-group control that must not be paired.
        ctrl_exact: dict[tuple[str, str, str, tuple[str, str], str, str, str, str], int] = {}
        ctrl_fb: dict[tuple[str, str, str, tuple[str, str], str, str, str], int] = {}
        # Scoped cross-pool control index keyed by verified (contrast_group_id, acquisition_mode,
        # condition_id, peptide, biological_replicate) — strictly excludes bulk proteome pools (#1852).
        xpool_exact: dict[tuple[str, str, str, str, str], int] = {}
        xpool_norep: dict[tuple[str, str, str, str], int] = {}
        for idx, r in enumerate(rows):
            akey = _qms_analyte_key(r)
            if akey is None:
                continue
            is_pg_row = akey[0] == "protein_group"
            k_fb = (
                r.measured_pool,
                r.acquisition_mode,
                r.condition_id,
                akey,
                r.quantity_kind,
                r.quantity_scale,
                r.unit,
            )
            k_ex = (*k_fb, r.biological_replicate)
            if is_pg_row:
                # Refuse ambiguous protein-group controls when multiple rows collide on the same key (#1853).
                if k_ex not in ctrl_exact:
                    ctrl_exact[k_ex] = idx
                else:
                    ctrl_exact[k_ex] = -1
                if k_fb not in ctrl_fb:
                    ctrl_fb[k_fb] = idx
                else:
                    ctrl_fb[k_fb] = -1
            else:
                if k_ex not in ctrl_exact or _prefer_contrast_row(r, rows[ctrl_exact[k_ex]]):
                    ctrl_exact[k_ex] = idx
                if k_fb not in ctrl_fb or _prefer_contrast_row(r, rows[ctrl_fb[k_fb]]):
                    ctrl_fb[k_fb] = idx
                if r.contrast_group_id and "bulk" not in r.measured_pool.lower():
                    xk_base = (r.contrast_group_id, r.acquisition_mode, r.condition_id, r.peptide)
                    xk_ex = (*xk_base, r.biological_replicate)
                    if xk_ex not in xpool_exact or _prefer_contrast_row(
                        r, rows[xpool_exact[xk_ex]]
                    ):
                        xpool_exact[xk_ex] = idx
                    if not r.biological_replicate and (
                        xk_base not in xpool_norep
                        or _prefer_contrast_row(r, rows[xpool_norep[xk_base]])
                    ):
                        xpool_norep[xk_base] = idx

        # Collect cross-pool descriptive pairs per (sample_id_a, sample_id_b) so global
        # yield offsets between elution protocols/compartments are median-centered (#1852).
        xpool_pairs_by_samps: dict[
            tuple[int, int], dict[str, tuple[_QmsContrastRow, _QmsContrastRow]]
        ] = defaultdict(dict)

        for r in rows:
            ccid = r.control_condition_id
            if not ccid or ccid == r.condition_id:
                continue
            akey = _qms_analyte_key(r)
            if akey is None:
                continue
            is_pg_row = akey[0] == "protein_group"
            base_lookup = (
                r.measured_pool,
                r.acquisition_mode,
                ccid,
                akey,
                r.quantity_kind,
                r.quantity_scale,
                r.unit,
            )
            j = ctrl_exact.get((*base_lookup, r.biological_replicate))
            if j == -1:
                continue
            if j is None:
                fb_j = ctrl_fb.get(base_lookup)
                # For protein-group rows with an explicit biological replicate, refuse
                # ambiguous or cross-replicate fallback unless a single unambiguous control exists.
                if (
                    fb_j is not None
                    and fb_j != -1
                    and (
                        (not is_pg_row)
                        or (not r.biological_replicate)
                        or (not rows[fb_j].biological_replicate)
                    )
                ):
                    j = fb_j
            if j is not None:
                rb = rows[j]
                if (
                    rb.quantity_kind != r.quantity_kind
                    or rb.quantity_scale != r.quantity_scale
                    or rb.unit != r.unit
                ):
                    continue
                va, vb = r.value, rb.value
                dval, dunit, censor_status, target_fc = _compute_contrast_censoring(
                    va,
                    vb,
                    lod_a=r.lod_value,
                    lod_b=rb.lod_value,
                    status_a=r.value_status,
                    status_b=rb.value_status,
                    reported_log2_fc=r.log2_fc_vs_control,
                    quantity_scale=r.quantity_scale,
                    unit=r.unit,
                )
                pert = r.perturbation_target or r.condition_id
                ctype = _classify_contrast_type(
                    ds_str,
                    pert,
                    r.condition_id,
                    r.processing_pathway,
                    perturbation_target_b=rb.perturbation_target,
                    perturbation_mode=r.perturbation_mode,
                )
                cols["comparison_id"].append(next(cid_gen))
                cols["comparison_type"].append(ctype)
                cols["sample_id_a"].append(r.sample_id)
                cols["sample_id_b"].append(rb.sample_id)
                cols["obs_id_a"].append(r.obs_id)
                cols["obs_id_b"].append(rb.obs_id)
                cols["peptide"].append(r.peptide)
                cols["peptide_proforma"].append(r.peptide_proforma)
                cols["protein_group_id"].append(r.protein_group_id if is_pg_row else "")
                cols["quantity_kind"].append(r.quantity_kind)
                cols["mhc_ids"].append(r.mhc_ids or rb.mhc_ids)
                cols["perturbation_target"].append(pert)
                cols["condition_a"].append(r.condition_id)
                cols["condition_b"].append(ccid)
                cols["value_a"].append(va)
                cols["value_b"].append(vb)
                cols["delta_value"].append(dval)
                cols["delta_unit"].append(dunit)
                cols["fc_censor_status"].append(censor_status)
                cols["target_log2_fc"].append(target_fc)
                cols["p_value"].append(None)
                cols["q_value"].append(r.q_value)
                continue

            # Explicitly scoped cross-pool elution/compartment pairing (#1852): requires
            # matching contrast_group_id, acquisition_mode, replicate/donor identity (never
            # crossing donors), non-bulk pools, and compatible quantitative scale + unit.
            if is_pg_row or not r.contrast_group_id or "bulk" in r.measured_pool.lower():
                continue
            xj = xpool_exact.get(
                (r.contrast_group_id, r.acquisition_mode, ccid, r.peptide, r.biological_replicate)
            )
            if xj is None and not r.biological_replicate:
                xj = xpool_norep.get((r.contrast_group_id, r.acquisition_mode, ccid, r.peptide))
            if xj is None:
                continue
            rb = rows[xj]
            if (
                rb.measured_pool == r.measured_pool
                or "bulk" in rb.measured_pool.lower()
                or rb.quantity_scale != r.quantity_scale
                or rb.unit != r.unit
            ):
                continue
            sp_key = (r.sample_id, rb.sample_id)
            prev_pair = xpool_pairs_by_samps[sp_key].get(r.peptide)
            if prev_pair is None or _prefer_contrast_row(r, prev_pair[0]):
                xpool_pairs_by_samps[sp_key][r.peptide] = (r, rb)

        def _emit_protocol_contrast_pairs(
            arm_a_map: Mapping[str, _QmsContrastRow],
            arm_b_map: Mapping[str, _QmsContrastRow],
            *,
            comparison_type: str,
            perturbation_target: str,
            cond_a_fallback: str,
            cond_b_fallback: str,
            q_val_from_a: bool = False,
            allow_presence_only_asymmetry: bool = False,
            emitted_keys: set[tuple[str, int, int, str]] | None = None,
        ) -> None:
            """Emit median-centered quantitative or presence-only protocol pairs (#1852, #1881)."""
            if not arm_a_map or not arm_b_map:
                return
            shared = sorted(set(arm_a_map) & set(arm_b_map))
            raw_deltas: dict[str, float] = {}
            for p in shared:
                ra, rb = arm_a_map[p], arm_b_map[p]
                sa = ra.quantity_scale.lower()
                is_log2 = "log2" in sa
                is_log10 = (not is_log2) and ("log10" in sa)
                if _is_contrast_unobserved(
                    ra.value, status=ra.value_status, is_log_scale=(is_log2 or is_log10)
                ):
                    continue
                if _is_contrast_unobserved(
                    rb.value, status=rb.value_status, is_log_scale=(is_log2 or is_log10)
                ):
                    continue
                r_val = _log2_ratio(ra.value, rb.value, is_log2=is_log2, is_log10=is_log10)
                if r_val is not None:
                    raw_deltas[p] = r_val

            has_any_numeric = bool(raw_deltas) or any(
                (r.value is not None and math.isfinite(r.value))
                for r in (*arm_a_map.values(), *arm_b_map.values())
            )
            if allow_presence_only_asymmetry and not has_any_numeric:
                rep_a = next(iter(arm_a_map.values()))
                rep_b = next(iter(arm_b_map.values()))
                for p in sorted(set(arm_a_map) | set(arm_b_map)):
                    ra = arm_a_map.get(p)
                    rb = arm_b_map.get(p)
                    sa_id = ra.sample_id if ra is not None else rep_a.sample_id
                    sb_id = rb.sample_id if rb is not None else rep_b.sample_id
                    ekey = (comparison_type, sa_id, sb_id, p)
                    if emitted_keys is not None:
                        if ekey in emitted_keys:
                            continue
                        emitted_keys.add(ekey)
                    if ra is not None and rb is not None:
                        dval_p: float | None = 0.0
                        censor_p = "exact"
                    elif ra is not None:
                        dval_p = 1.0
                        censor_p = "right_censored"
                    else:
                        dval_p = -1.0
                        censor_p = "left_censored"
                    ref = ra if ra is not None else rb
                    assert ref is not None
                    cols["comparison_id"].append(next(cid_gen))
                    cols["comparison_type"].append(comparison_type)
                    cols["sample_id_a"].append(sa_id)
                    cols["sample_id_b"].append(sb_id)
                    cols["obs_id_a"].append(ra.obs_id if ra is not None else None)
                    cols["obs_id_b"].append(rb.obs_id if rb is not None else None)
                    cols["peptide"].append(p)
                    cols["peptide_proforma"].append(ref.peptide_proforma)
                    cols["protein_group_id"].append("")
                    cols["quantity_kind"].append(ref.quantity_kind)
                    cols["mhc_ids"].append(
                        (ra.mhc_ids if ra is not None else None)
                        or (rb.mhc_ids if rb is not None else None)
                        or []
                    )
                    cols["perturbation_target"].append(perturbation_target)
                    cols["condition_a"].append(
                        (ra.condition_id if ra is not None else rep_a.condition_id)
                        or cond_a_fallback
                    )
                    cols["condition_b"].append(
                        (rb.condition_id if rb is not None else rep_b.condition_id)
                        or cond_b_fallback
                    )
                    cols["value_a"].append(None)
                    cols["value_b"].append(None)
                    cols["delta_value"].append(dval_p)
                    cols["delta_unit"].append("presence_delta")
                    cols["fc_censor_status"].append(censor_p)
                    cols["target_log2_fc"].append(None)
                    cols["p_value"].append(None)
                    cols["q_value"].append(None)
                return

            if not shared:
                return
            med = float(np.median(list(raw_deltas.values()))) if raw_deltas else 0.0
            for p in shared:
                ra, rb = arm_a_map[p], arm_b_map[p]
                ekey = (comparison_type, ra.sample_id, rb.sample_id, p)
                if emitted_keys is not None:
                    if ekey in emitted_keys:
                        continue
                    emitted_keys.add(ekey)
                if p in raw_deltas:
                    dval_q: float | None = raw_deltas[p] - med
                    dunit_q = "median_centered_log2_delta"
                    censor_q = "exact"
                    target_fc_q: float | None = dval_q
                else:
                    dval_q = None
                    dunit_q = "presence_delta"
                    _, _, censor_q, raw_bound = _compute_contrast_censoring(
                        ra.value,
                        rb.value,
                        lod_a=ra.lod_value,
                        lod_b=rb.lod_value,
                        status_a=ra.value_status,
                        status_b=rb.value_status,
                        quantity_scale=ra.quantity_scale,
                        unit=ra.unit,
                    )
                    target_fc_q = (raw_bound - med) if raw_bound is not None else None
                cols["comparison_id"].append(next(cid_gen))
                cols["comparison_type"].append(comparison_type)
                cols["sample_id_a"].append(ra.sample_id)
                cols["sample_id_b"].append(rb.sample_id)
                cols["obs_id_a"].append(ra.obs_id)
                cols["obs_id_b"].append(rb.obs_id)
                cols["peptide"].append(p)
                cols["peptide_proforma"].append(ra.peptide_proforma)
                cols["protein_group_id"].append("")
                cols["quantity_kind"].append(ra.quantity_kind)
                cols["mhc_ids"].append(ra.mhc_ids or rb.mhc_ids)
                cols["perturbation_target"].append(perturbation_target)
                cols["condition_a"].append(ra.condition_id or cond_a_fallback)
                cols["condition_b"].append(rb.condition_id or cond_b_fallback)
                cols["value_a"].append(ra.value)
                cols["value_b"].append(rb.value)
                cols["delta_value"].append(dval_q)
                cols["delta_unit"].append(dunit_q)
                cols["fc_censor_status"].append(censor_q)
                cols["target_log2_fc"].append(target_fc_q)
                cols["p_value"].append(None)
                cols["q_value"].append(ra.q_value if q_val_from_a else None)

        emitted_protocol_keys: set[tuple[str, int, int, str]] = set()
        for (_sa_id, _sb_id), pep_pairs in sorted(xpool_pairs_by_samps.items()):
            arm_a_xp = {p: pair[0] for p, pair in pep_pairs.items()}
            arm_b_xp = {p: pair[1] for p, pair in pep_pairs.items()}
            first_a, first_b = next(iter(pep_pairs.values()))
            _emit_protocol_contrast_pairs(
                arm_a_xp,
                arm_b_xp,
                comparison_type="elution_or_compartment",
                perturbation_target=f"cross_pool:{first_a.measured_pool}_vs_{first_b.measured_pool}",
                cond_a_fallback=first_a.condition_id,
                cond_b_fallback=first_b.condition_id,
                q_val_from_a=True,
                emitted_keys=emitted_protocol_keys,
            )

        # Paradigm-driven within-specimen DIA-vs-DDA pairs (#1850, #1852, #1881):
        # 1) Primary match on shared (measured_pool, sample_label, biological_replicate)
        # 2) Secondary match on explicit (measured_pool, contrast_group_id, biological_replicate,
        #    perturbation_target) for cohorts whose DDA/DIA raw filenames differ (e.g. dia-PASEF
        #    vs dda-PASEF on matched donor aliquots).
        by_dia_dda_primary: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        by_dia_dda_cg: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            if not r.peptide:
                continue
            par = acquisition_scheme_to_paradigm(r.ms_acquisition_scheme)
            if par not in {"dia", "dda"}:
                continue
            if r.sample_label:
                by_dia_dda_primary[
                    (r.measured_pool, r.sample_label, r.biological_replicate)
                ].append(idx)
            if r.contrast_group_id:
                by_dia_dda_cg[
                    (
                        r.measured_pool,
                        r.contrast_group_id,
                        r.biological_replicate,
                        r.perturbation_target,
                    )
                ].append(idx)

        def _pair_dia_vs_dda_group(
            qms_rows: Sequence[_QmsContrastRow],
            idxs: list[int],
            label_hint: str,
            emitted_keys: set[tuple[str, int, int, str]],
        ) -> None:
            dia_map: dict[str, _QmsContrastRow] = {}
            dda_map: dict[str, _QmsContrastRow] = {}
            for idx in idxs:
                r = qms_rows[idx]
                par = acquisition_scheme_to_paradigm(r.ms_acquisition_scheme)
                p = r.peptide
                if par == "dia" and (p not in dia_map or _prefer_contrast_row(r, dia_map[p])):
                    dia_map[p] = r
                elif par == "dda" and (p not in dda_map or _prefer_contrast_row(r, dda_map[p])):
                    dda_map[p] = r
            _emit_protocol_contrast_pairs(
                dia_map,
                dda_map,
                comparison_type="dia_vs_dda",
                perturbation_target="acquisition_dia_vs_dda",
                cond_a_fallback=f"{label_hint}_dia",
                cond_b_fallback=f"{label_hint}_dda",
                emitted_keys=emitted_keys,
            )

        for (_pool, slbl, _brep), idxs in sorted(by_dia_dda_primary.items()):
            _pair_dia_vs_dda_group(rows, idxs, slbl, emitted_protocol_keys)
        for (_pool, cg_id, brep, _pert), idxs in sorted(by_dia_dda_cg.items()):
            _pair_dia_vs_dda_group(
                rows, idxs, f"{cg_id}_{brep}" if brep else cg_id, emitted_protocol_keys
            )

        # Within-specimen cross-DIA search-mode contrasts (#1881): compares library-free
        # direct_dia, hybrid, and empirical spectral_library searches of the same DIA
        # specimen/raw files (strictly within matching search_engine when multiple engines exist).
        _dia_mode_rank = {"direct_dia": 0, "hybrid": 1, "spectral_library": 2}
        by_dia_search_mode: dict[tuple[str, str, str, str, str], list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            if not r.peptide:
                continue
            if acquisition_scheme_to_paradigm(r.ms_acquisition_scheme) != "dia":
                continue
            if r.ms_search_mode not in _dia_mode_rank:
                continue
            spec_key = r.contrast_group_id or r.sample_label
            if not spec_key:
                continue
            eng_key = r.search_engine.strip().lower()
            by_dia_search_mode[
                (r.measured_pool, spec_key, r.biological_replicate, r.perturbation_target, eng_key)
            ].append(idx)

        for (_pool, spec_key, _brep, _pert, _eng), idxs in sorted(by_dia_search_mode.items()):
            by_mode: dict[str, dict[str, _QmsContrastRow]] = defaultdict(dict)
            for idx in idxs:
                r = rows[idx]
                m = r.ms_search_mode
                p = r.peptide
                if p not in by_mode[m] or _prefer_contrast_row(r, by_mode[m][p]):
                    by_mode[m][p] = r
            if len(by_mode) < 2:
                continue
            ordered_modes = sorted(by_mode, key=lambda m: _dia_mode_rank[m])
            for mi in range(len(ordered_modes)):
                for mj in range(mi + 1, len(ordered_modes)):
                    mode_a, mode_b = ordered_modes[mi], ordered_modes[mj]
                    _emit_protocol_contrast_pairs(
                        by_mode[mode_a],
                        by_mode[mode_b],
                        comparison_type="dia_search_mode",
                        perturbation_target=f"dia_search_mode:{mode_a}_vs_{mode_b}",
                        cond_a_fallback=f"{spec_key}_{mode_a}",
                        cond_b_fallback=f"{spec_key}_{mode_b}",
                        allow_presence_only_asymmetry=True,
                        emitted_keys=emitted_protocol_keys,
                    )

    # 2. Processing assay paired contrasts (+/-HLA-DM, i20S/c20S, ERAP, TAPBPR, KIR).
    for ds_str, rows in sorted(pa_by_ds.items()):
        ctrl_map: dict[tuple[str, str, str], int] = {}
        for idx, r in enumerate(rows):
            key = (r.contrast_group_id, r.arm_id, r.peptide)
            if key not in ctrl_map or (rows[ctrl_map[key]].value is None and r.value is not None):
                ctrl_map[key] = idx
        for r in rows:
            ca = r.control_arm_id
            if not ca or ca == r.arm_id:
                continue
            j = ctrl_map.get((r.contrast_group_id, ca, r.peptide))
            if j is None:
                continue
            rb = rows[j]
            va, vb = r.value, rb.value
            dval, dunit, censor_status, target_fc = _compute_contrast_censoring(
                va,
                vb,
                lod_a=r.lod_value,
                lod_b=rb.lod_value,
                status_a=r.value_status,
                status_b=rb.value_status,
                reported_log2_fc=r.log2_fc_vs_control,
                unit=r.unit,
                endpoint=r.endpoint,
            )
            pert = r.perturbation_target or r.arm_id
            ctype = _classify_contrast_type(ds_str, pert, r.arm_id, r.processing_pathway)
            cols["comparison_id"].append(next(cid_gen))
            cols["comparison_type"].append(ctype)
            cols["sample_id_a"].append(r.sample_id)
            cols["sample_id_b"].append(rb.sample_id)
            cols["obs_id_a"].append(r.obs_id)
            cols["obs_id_b"].append(rb.obs_id)
            cols["peptide"].append(r.peptide)
            cols["peptide_proforma"].append(r.peptide_proforma)
            cols["protein_group_id"].append("")
            cols["quantity_kind"].append(r.endpoint)
            cols["mhc_ids"].append(r.mhc_ids or rb.mhc_ids)
            cols["perturbation_target"].append(pert)
            cols["condition_a"].append(r.arm_id)
            cols["condition_b"].append(ca)
            cols["value_a"].append(va)
            cols["value_b"].append(vb)
            cols["delta_value"].append(dval)
            cols["delta_unit"].append(dunit)
            cols["fc_censor_status"].append(censor_status)
            cols["target_log2_fc"].append(target_fc)
            cols["p_value"].append(None)
            cols["q_value"].append(r.q_value)

    # 3. Direct biophysical pMHC +HLA-DM vs -HLA-DM kinetic/affinity pairs (#1783).
    # Direction convention: arm A = +HLA-DM, arm B = intrinsic (-HLA-DM),
    # delta_value / target_log2_fc = log2(value_a / value_b).
    n_dm_emitted = 0
    n_dm_skipped_ambiguous = 0
    if pmhc_rows:
        pmhc_groups: dict[
            tuple[str, tuple[int, ...], str, str, str, str, float | None, float | None],
            tuple[list[_PmhcContrastRow], list[_PmhcContrastRow]],
        ] = defaultdict(lambda: ([], []))
        for rec in pmhc_rows:
            gkey = (
                rec.study_key,
                tuple(rec.mhc_ids),
                rec.peptide,
                rec.peptide_proforma,
                rec.endpoint,
                rec.unit,
                rec.ph_round,
                rec.temp_round,
            )
            plus_list, minus_list = pmhc_groups[gkey]
            if rec.is_plus_dm:
                plus_list.append(rec)
            else:
                minus_list.append(rec)

        def _row_sort_key(r: _PmhcContrastRow) -> tuple[str, str, float, str, int]:
            return (r.source_record_id, r.condition_label, r.value, r.qualifier, r.obs_id)

        for gkey in sorted(
            pmhc_groups,
            key=lambda k: (
                k[0],
                k[1],
                k[2],
                k[3],
                k[4],
                k[5],
                k[6] if k[6] is not None else -1.0,
                k[7] if k[7] is not None else -1.0,
            ),
        ):
            plus_list, minus_list = pmhc_groups[gkey]
            if not plus_list or not minus_list:
                continue
            plus_sorted = sorted(plus_list, key=_row_sort_key)
            minus_sorted = sorted(minus_list, key=_row_sort_key)
            for ra in plus_sorted:
                rb, is_ambig = _select_dm_intrinsic_control(ra, minus_sorted)
                if is_ambig or rb is None:
                    if is_ambig:
                        n_dm_skipped_ambiguous += 1
                    continue
                qa = ra.qualifier
                qb = rb.qualifier
                l2 = float(math.log2(ra.value / rb.value))
                if qa == "=" and qb == "=":
                    dval: float | None = l2
                    censor_status = "exact"
                    target_fc: float | None = l2
                elif (qa in {"<", "<="} and qb in {"=", ">", ">="}) or (
                    qa == "=" and qb in {">", ">="}
                ):
                    dval = None
                    censor_status = "left_censored"
                    target_fc = l2
                elif (qa in {">", ">="} and qb in {"=", "<", "<="}) or (
                    qa == "=" and qb in {"<", "<="}
                ):
                    dval = None
                    censor_status = "right_censored"
                    target_fc = l2
                else:
                    continue
                cols["comparison_id"].append(next(cid_gen))
                cols["comparison_type"].append("dm_editing_kinetics")
                cols["sample_id_a"].append(ra.sample_id)
                cols["sample_id_b"].append(rb.sample_id)
                cols["obs_id_a"].append(ra.obs_id)
                cols["obs_id_b"].append(rb.obs_id)
                cols["peptide"].append(ra.peptide)
                cols["peptide_proforma"].append(ra.peptide_proforma)
                cols["protein_group_id"].append("")
                cols["quantity_kind"].append(ra.endpoint)
                cols["mhc_ids"].append(ra.mhc_ids)
                cols["perturbation_target"].append("HLA-DM")
                cols["condition_a"].append(ra.condition_label)
                cols["condition_b"].append(rb.condition_label)
                cols["value_a"].append(ra.value)
                cols["value_b"].append(rb.value)
                cols["delta_value"].append(dval)
                cols["delta_unit"].append(f"log2_{ra.endpoint}_ratio")
                cols["fc_censor_status"].append(censor_status)
                cols["target_log2_fc"].append(target_fc)
                cols["p_value"].append(None)
                cols["q_value"].append(None)
                n_dm_emitted += 1

    if stats_out is not None:
        stats_out["n_dm_editing_kinetics_pairs"] = n_dm_emitted
        stats_out["n_dm_skipped_ambiguous_controls"] = n_dm_skipped_ambiguous

    if not cols["comparison_id"]:
        return empty_table("paired_comparisons.parquet")

    arrays = [pa.array(cols[f.name], type=f.type) for f in PAIRED_COMPARISONS_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=PAIRED_COMPARISONS_SCHEMA)


def _default_structural_registers_path() -> Path | None:
    """Locate the packaged experimental PDB pMHC register table (#1795)."""
    cand = Path(__file__).resolve().parent.parent / "data" / "structural_pmhc_registers.csv.gz"
    return cand if cand.is_file() else None


def _build_structural_registers_table(
    path: Path | None,
    *,
    mhc_table: pa.Table,
) -> pa.Table:
    """Build ``structural_registers.parquet`` with nullable ``mhc_id`` FKs into ``mhc.parquet`` (#1795)."""
    if path is None or not path.is_file():
        return empty_table("structural_registers.parquet")

    df = pd.read_csv(path, keep_default_na=True)
    if df.empty:
        return empty_table("structural_registers.parquet")

    allele_to_mhc_id: dict[str, int] = {}
    groove_to_mhc_id: dict[tuple[str, str, str], int] = {}
    if mhc_table.num_rows > 0:
        for mid, allele, cls, g1, g2 in zip(
            mhc_table.column("mhc_id").to_pylist(),
            mhc_table.column("canonical_allele").to_pylist(),
            mhc_table.column("mhc_class").to_pylist(),
            mhc_table.column("groove1").to_pylist(),
            mhc_table.column("groove2").to_pylist(),
            strict=True,
        ):
            mid_int = int(mid)
            if allele:
                allele_to_mhc_id.setdefault(str(allele), mid_int)
            if cls and g1 and g2:
                groove_to_mhc_id.setdefault((str(cls), str(g1), str(g2)), mid_int)

    n = len(df)
    cols: dict[str, list[Any]] = {f.name: [] for f in STRUCTURAL_REGISTERS_SCHEMA}
    for rid, rec in enumerate(df.to_dict(orient="records")):
        mcls = _clean_str(rec.get("mhc_class"))
        allele = _clean_str(rec.get("mhc_allele"))
        g1 = _clean_str(rec.get("groove1"))
        g2 = _clean_str(rec.get("groove2"))
        mid_hit = allele_to_mhc_id.get(allele)
        if mid_hit is None and allele and "/" in allele:
            # Handle canonical DRA shorthand (e.g. HLA-DRA*01:01/HLA-DRB1*01:01 vs HLA-DRA*01:01/DRB1*01:01)
            a_part, b_part = allele.split("/", 1)
            if b_part.startswith("HLA-"):
                mid_hit = allele_to_mhc_id.get(f"{a_part}/{b_part[4:]}")
        if mid_hit is None and mcls and g1 and g2:
            mid_hit = groove_to_mhc_id.get((mcls, g1, g2))

        cols["register_id"].append(rid)
        cols["pdb_id"].append(_clean_str(rec.get("pdb_id")).upper())
        cols["mhc_id"].append(mid_hit)
        cols["mhc_class"].append(mcls)
        cols["species"].append(_normalize_species_token(rec.get("species")))
        cols["mhc_allele"].append(allele)
        cols["groove1"].append(g1)
        cols["groove2"].append(g2)
        cols["alpha_chain"].append(_clean_str(rec.get("alpha_chain")))
        cols["beta_chain"].append(_clean_str(rec.get("beta_chain")))
        cols["peptide_chain"].append(_clean_str(rec.get("peptide_chain")))
        cols["peptide"].append(_clean_str(rec.get("peptide")).upper())
        cols["core_start"].append(_opt_int(rec.get("core_start")) or 0)
        cols["core_9mer"].append(_clean_str(rec.get("core_9mer")).upper())
        cols["binding_span"].append(_clean_str(rec.get("binding_span")).upper())
        cols["p2_pos"].append(_clamp_int16(_opt_int(rec.get("p2_pos"))))
        cols["p_omega_pos"].append(_clamp_int16(_opt_int(rec.get("p_omega_pos"))))
        cols["bulge_len"].append(_clamp_int16(_opt_int(rec.get("bulge_len"))))
        cols["n_pfr_len"].append(_clamp_int16(_opt_int(rec.get("n_pfr_len"))) or 0)
        cols["c_pfr_len"].append(_clamp_int16(_opt_int(rec.get("c_pfr_len"))) or 0)
        cols["d_p1_a"].append(_opt_float(rec.get("d_p1_a")))
        cols["d_p4_a"].append(_opt_float(rec.get("d_p4_a")))
        cols["d_p6_a"].append(_opt_float(rec.get("d_p6_a")))
        cols["d_p9_a"].append(_opt_float(rec.get("d_p9_a")))
        cols["d_p2_a"].append(_opt_float(rec.get("d_p2_a")))
        cols["d_p_omega_a"].append(_opt_float(rec.get("d_p_omega_a")))
        cols["margin_a"].append(_opt_float(rec.get("margin_a")))
        cols["is_tethered"].append(_is_truthy_flag(rec.get("is_tethered")))
        cols["resolution_a"].append(_opt_float(rec.get("resolution_a")))
        cols["release_date"].append(_clean_str(rec.get("release_date")))
        cols["split"].append(_clean_str(rec.get("split")) or "train")

    if n == 0:
        return empty_table("structural_registers.parquet")
    arrays = [pa.array(cols[f.name], type=f.type) for f in STRUCTURAL_REGISTERS_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=STRUCTURAL_REGISTERS_SCHEMA)


def _summarize_shared_peptide_library_protections(
    *,
    samples_table: pa.Table,
    pmhc_path: Path,
) -> dict[str, dict[str, Any]]:
    """Summarize aggregate split/peptide-family protections for shared synthetic libraries (#1841).

    Computes exact and I/L-equivalent overlap counts across studies sharing a declared
    ``shared_peptide_library_id`` in :file:`processing_assays.yaml` and verifies zero
    cross-split leakage without ever exposing protected ``split == "test"`` identifiers
    or peptide sequences.
    """
    if samples_table.num_rows == 0 or not pmhc_path.is_file():
        return {}
    try:
        from ..processing_assays import load_processing_assays_registry

        registry = load_processing_assays_registry()
    except Exception:
        return {}

    lib_to_pmids: dict[str, set[int]] = defaultdict(set)
    for entry in registry.values():
        lib_id = str(entry.get("shared_peptide_library_id") or "").strip()
        if not lib_id:
            continue
        for raw_pm in entry.get("shared_peptide_library_pmids") or ():
            pm_i = parse_pmid(raw_pm)
            if pm_i is not None:
                lib_to_pmids[lib_id].add(pm_i)
    if not lib_to_pmids:
        return {}

    sid_to_pmid: dict[int, int] = {}
    sid_to_split: dict[int, str] = {}
    pmid_to_splits: dict[int, set[str]] = defaultdict(set)
    for sid, pm, sp in zip(
        samples_table.column("sample_id").to_pylist(),
        samples_table.column("pmid").to_pylist(),
        samples_table.column("split").to_pylist(),
        strict=True,
    ):
        pm_i = parse_pmid(pm)
        if pm_i is None:
            continue
        sid_i = int(sid)
        sp_s = str(sp or "")
        sid_to_pmid[sid_i] = pm_i
        sid_to_split[sid_i] = sp_s
        pmid_to_splits[pm_i].add(sp_s)

    active_libs = {
        lib_id: sorted(pmids & set(pmid_to_splits))
        for lib_id, pmids in lib_to_pmids.items()
        if len(pmids & set(pmid_to_splits)) >= 2
    }
    if not active_libs:
        return {}

    tracked_pmids = {pm for pms in active_libs.values() for pm in pms}
    tracked_sids = {sid for sid, pm in sid_to_pmid.items() if pm in tracked_pmids}
    peps_by_pmid: dict[int, set[str]] = defaultdict(set)
    il_by_pmid: dict[int, set[str]] = defaultdict(set)
    splits_by_exact: dict[str, dict[str, set[str]]] = {
        lib_id: defaultdict(set) for lib_id in active_libs
    }
    splits_by_il: dict[str, dict[str, set[str]]] = {
        lib_id: defaultdict(set) for lib_id in active_libs
    }
    pmid_to_libs: dict[int, list[str]] = defaultdict(list)
    for lib_id, pms in active_libs.items():
        for pm in pms:
            pmid_to_libs[pm].append(lib_id)

    pf = pq.ParquetFile(pmhc_path)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["sample_id", "peptide"])
        sids = tbl.column("sample_id").to_pylist()
        peps = tbl.column("peptide").to_pylist()
        for sid, pep in zip(sids, peps, strict=True):
            sid_i = int(sid)
            if sid_i not in tracked_sids:
                continue
            p_s = str(pep or "").strip().upper()
            if not p_s:
                continue
            pm_i = sid_to_pmid[sid_i]
            sp_s = sid_to_split[sid_i]
            il_p = p_s.replace("I", "L")
            peps_by_pmid[pm_i].add(p_s)
            il_by_pmid[pm_i].add(il_p)
            for lib_id in pmid_to_libs[pm_i]:
                splits_by_exact[lib_id][p_s].add(sp_s)
                splits_by_il[lib_id][il_p].add(sp_s)

    summary: dict[str, dict[str, Any]] = {}
    for lib_id, present_pmids in sorted(active_libs.items()):
        all_splits: set[str] = set()
        for pm in present_pmids:
            all_splits |= pmid_to_splits[pm]
        exact_counts: dict[str, int] = defaultdict(int)
        il_counts: dict[str, int] = defaultdict(int)
        for pm in present_pmids:
            for p_s in peps_by_pmid[pm]:
                exact_counts[p_s] += 1
            for il_p in il_by_pmid[pm]:
                il_counts[il_p] += 1
        n_exact_shared = sum(1 for c in exact_counts.values() if c >= 2)
        n_il_shared = sum(1 for c in il_counts.values() if c >= 2)
        n_cross_exact = sum(1 for sps in splits_by_exact[lib_id].values() if len(sps) > 1)
        n_cross_il = sum(1 for sps in splits_by_il[lib_id].values() if len(sps) > 1)
        summary[lib_id] = {
            "pmids_present": present_pmids,
            "shared_single_split": len(all_splits) == 1,
            "n_exact_shared_peptides": int(n_exact_shared),
            "n_il_equiv_shared_peptides": int(n_il_shared),
            "n_cross_split_exact_leaks": int(n_cross_exact),
            "n_cross_split_il_leaks": int(n_cross_il),
        }
    return summary


# ── Main Public Entry Point ───────────────────────────────────────────────────


def build_release(
    output_dir: Path | str,
    *,
    bundle_dir: Path | str | None = None,
    expression_path: Path | str | None = None,
    stream_expression_sources: bool = False,
    quantitative_ms_path: Path | str | None = None,
    processing_assays_path: Path | str | None = None,
    tcell_path: Path | str | None = None,
    vdjdb_path: Path | str | None = None,
    systemhc_atlas_path: Path | str | None = None,
    tcr_germline_path: Path | str | None = None,
    pmid_years_path: Path | str | None = None,
    structural_registers_path: Path | str | None = None,
    training_set_overlaps: Mapping[str, Path | str] | None = None,
    hlapollo_path: Path | str | None = None,
    mhcprime_path: Path | str | None = None,
    netmhciipan43_tar_path: Path | str | None = None,
    include_monomer_chemistry: bool = False,
    prospect_ptms_dir: Path | str | None = None,
    proteome_sources: Sequence[ProteomeSourceSpec] | None = None,
    ensembl_releases: Sequence[int] = (112,),
    hpa_path: Path | str | None = None,
    uniprot_subcell_path: Path | str | None = None,
    mhc_catalog: Any | None = None,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-v2-release",
    flank: int = DEFAULT_FLANK,
    max_workers: int = 8,
    verify: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build a complete, verified Hitlist star-schema release directory (#1740, #1829)."""
    # Preflight destination before reading multi-million-row sources (#1775).
    target_dir = Path(output_dir).absolute()
    _validate_destination(target_dir, check_hashes=False)
    lock_marker = target_dir.parent / f".{target_dir.name}.writer.lock"
    if lock_marker.exists() or lock_marker.is_symlink():
        raise FileExistsError(f"Release writer lock already exists: {lock_marker}")

    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    def _log(msg: str) -> None:
        if verbose:
            print(f"[hitlist-v2] {msg}", flush=True)

    # Auto-discover standard Hitlist caches when caller omits paths.
    resolved_bundle: Path | None = Path(bundle_dir) if bundle_dir is not None else None
    if resolved_bundle is None:
        latest = _dataset.latest_bundle()
        if latest is not None and latest.is_dir():
            resolved_bundle = latest

    resolved_qms: Path | None = (
        Path(quantitative_ms_path) if quantitative_ms_path is not None else None
    )
    if resolved_qms is None and bundle_dir is None:
        cand = Path.home() / ".hitlist" / "quantitative_ms" / "quantitative_ms.parquet"
        if cand.is_file():
            resolved_qms = cand

    resolved_pa: Path | None = (
        Path(processing_assays_path) if processing_assays_path is not None else None
    )
    if resolved_pa is None and bundle_dir is None:
        cand = Path.home() / ".hitlist" / "processing_assays" / "processing_assays.parquet"
        if cand.is_file():
            resolved_pa = cand

    resolved_tcell: Path | None = Path(tcell_path) if tcell_path is not None else None
    if resolved_tcell is None and bundle_dir is None:
        cand = Path.home() / ".hitlist" / "tcell_immunogenicity" / "training.parquet"
        if cand.is_file():
            resolved_tcell = cand

    resolved_vdjdb: Path | None = Path(vdjdb_path) if vdjdb_path is not None else None
    if resolved_vdjdb is None and bundle_dir is None:
        resolved_vdjdb = _registered_asset_path("vdjdb")

    resolved_systemhc: Path | None = (
        Path(systemhc_atlas_path)
        if systemhc_atlas_path is not None and str(systemhc_atlas_path).strip()
        else None
    )
    if resolved_systemhc is None and systemhc_atlas_path is None and bundle_dir is None:
        resolved_systemhc = _registered_asset_path("systemhc_atlas")

    resolved_tcr_germline: Path | None = (
        Path(tcr_germline_path) if tcr_germline_path is not None else None
    )
    if resolved_tcr_germline is None and bundle_dir is None:
        resolved_tcr_germline = _registered_asset_path("imgt_vquest_tcr_germline")
    tcr_germline_catalog: ImgtTcrGermlineCatalog | None = (
        ImgtTcrGermlineCatalog(resolved_tcr_germline)
        if resolved_tcr_germline is not None and resolved_tcr_germline.exists()
        else None
    )
    if tcr_germline_catalog is not None:
        _log(
            f"tcr germline catalog: {len(tcr_germline_catalog.species)} species loaded from "
            f"{tcr_germline_catalog.source_path.name}"
        )

    resolved_n43_tar: Path | None = (
        Path(netmhciipan43_tar_path) if netmhciipan43_tar_path is not None else None
    )
    if resolved_n43_tar is None and bundle_dir is None:
        resolved_n43_tar = _registered_asset_path(NETMHCIIPAN43_BA_DATASET)

    resolved_pmid_years: Path | None = (
        Path(pmid_years_path) if pmid_years_path is not None else None
    )
    if resolved_pmid_years is None and bundle_dir is None:
        cand = _downloads.data_dir() / "pmid_years.json"
        if cand.is_file():
            resolved_pmid_years = cand

    resolved_structural: Path | None
    if structural_registers_path is None:
        resolved_structural = _default_structural_registers_path()
    elif str(structural_registers_path) == "":
        resolved_structural = None
    else:
        resolved_structural = Path(structural_registers_path)

    overlap_registry = load_training_set_overlap_registry()
    resolved_overlap_paths: dict[str, Path | Sequence[Path] | None] = {}
    if bundle_dir is None:
        ddir = _downloads.data_dir()

        def _resolve_one_overlap(ds_key_raw: Any, rel_fname_raw: Any) -> Path | None:
            cand_p: Path | None = None
            if ds_key_raw:
                cand_p = _registered_asset_path(str(ds_key_raw))
            if cand_p is None and rel_fname_raw:
                c = ddir / str(rel_fname_raw)
                if c.is_file():
                    cand_p = c
            return cand_p

        for flag_name, spec in overlap_registry.items():
            found_paths: list[Path] = []
            primary_p = _resolve_one_overlap(spec.get("dataset_key"), spec.get("filename"))
            if primary_p is None and spec.get("fallback_filename"):
                primary_p = _resolve_one_overlap(None, spec["fallback_filename"])
            if primary_p is not None:
                found_paths.append(primary_p)
            extra = spec.get("additional_sources")
            if isinstance(extra, list):
                for item in extra:
                    if not isinstance(item, Mapping):
                        continue
                    extra_p = _resolve_one_overlap(item.get("dataset_key"), item.get("filename"))
                    if extra_p is not None and extra_p not in found_paths:
                        found_paths.append(extra_p)
            if not found_paths:
                resolved_overlap_paths[flag_name] = None
            elif len(found_paths) == 1:
                resolved_overlap_paths[flag_name] = found_paths[0]
            else:
                resolved_overlap_paths[flag_name] = tuple(found_paths)
    if hlapollo_path is not None:
        resolved_overlap_paths["hlapollo"] = Path(hlapollo_path)
    if mhcprime_path is not None:
        resolved_overlap_paths["mhcprime"] = Path(mhcprime_path)
    if training_set_overlaps is not None:
        for flag_name, raw_p in training_set_overlaps.items():
            key = str(flag_name).strip()
            if not key:
                continue
            resolved_overlap_paths[key] = Path(raw_p) if str(raw_p).strip() else None

    # 1. Pre-resolve MHC catalog once across all sources, plus curated PDB structural registers.
    ts = time.perf_counter()
    mhc_builder, mhc_table = _build_mhc_catalog(
        bundle_dir=resolved_bundle,
        quantitative_ms_path=resolved_qms,
        processing_assays_path=resolved_pa,
        tcell_path=resolved_tcell,
        vdjdb_path=resolved_vdjdb,
        systemhc_atlas_path=resolved_systemhc,
        mhc_catalog=mhc_catalog,
    )
    structural_registers_table = _build_structural_registers_table(
        resolved_structural, mhc_table=mhc_table
    )
    mhc_id_to_allele: dict[int, str] = (
        dict(
            zip(
                mhc_table.column("mhc_id").to_pylist(),
                mhc_table.column("canonical_allele").to_pylist(),
                strict=True,
            )
        )
        if mhc_table.num_rows > 0
        else {}
    )
    timings["mhc_catalog_s"] = round(time.perf_counter() - ts, 2)
    _log(
        f"mhc.parquet: {mhc_table.num_rows:,} resolved molecules ({timings['mhc_catalog_s']:.2f}s)"
    )

    stage_dir = Path(tempfile.mkdtemp(prefix="hitlist-v2-stage-"))
    try:
        # 2. Stream unified expression.parquet (RNA gene/transcript TPM + canonicalized baseline
        #    bulk proteomics) up front so all sample registration paths can resolve available
        #    expression anchors with bounded memory (#1778).
        ts = time.perf_counter()
        resolved_expr_path = (
            Path(expression_path)
            if expression_path is not None and str(expression_path).strip()
            else None
        )
        expression_file = stage_dir / "expression.parquet"
        (
            n_expr_rows,
            available_rna_profiles,
            bulk_protein_profiles,
            seen_expression_sources,
        ) = _write_expression_table(
            resolved_bundle,
            expression_file,
            expression_path=resolved_expr_path,
            stream_expression_sources=stream_expression_sources,
            stage_dir=stage_dir,
            verbose=verbose,
        )
        timings["expression_s"] = round(time.perf_counter() - ts, 2)
        _log(f"expression.parquet: {n_expr_rows:,} rows ({timings['expression_s']:.2f}s)")

        # 3. Build reference-year map, external benchmark overlap index, and sample registry.
        ts = time.perf_counter()
        pmid_to_year = _build_pmid_year_map(resolved_bundle, pmid_years_path=resolved_pmid_years)
        binding_path = (
            (resolved_bundle / "binding.parquet") if resolved_bundle is not None else None
        )
        overlap_index = _TrainingSetOverlapIndex(
            binding_path,
            source_paths=resolved_overlap_paths,
            registry=overlap_registry,
        )
        loaded_ov = [
            f"{k}={v['n_unique_peptides']:,}"
            for k, v in sorted(overlap_index.source_manifest.items())
            if v.get("status") != "not_fetched"
        ]
        if loaded_ov:
            _log(f"training_set_overlap sources: {', '.join(loaded_ov)}")
        samples = SampleRegistry(
            available_rna_profiles=available_rna_profiles,
            bulk_protein_profiles=bulk_protein_profiles,
        )
        if resolved_bundle is not None:
            samples.load_bundle_ms_samples(
                resolved_bundle / "samples.parquet",
                mhc_builder,
                pmid_to_year,
                mhc_id_to_allele=mhc_id_to_allele,
            )
        timings["init_lookups_s"] = round(time.perf_counter() - ts, 2)

        # 4. Build content-deduplicated multi-release proteins.parquet (with HPA + UniProt subcell).
        ts = time.perf_counter()
        resolved_hpa = (
            Path(hpa_path)
            if hpa_path is not None
            else (
                _registered_asset_path("hpa_subcellular_location")
                if proteome_sources is None
                else None
            )
        )
        resolved_up = (
            Path(uniprot_subcell_path)
            if uniprot_subcell_path is not None
            else (
                _registered_asset_path("uniprot_human_subcellular")
                if proteome_sources is None
                else None
            )
        )
        if proteome_sources is None:
            missing_subcell = [
                key
                for key, path in (
                    ("hpa_subcellular_location", resolved_hpa),
                    ("uniprot_human_subcellular", resolved_up),
                )
                if path is None
            ]
            if missing_subcell:
                fetch_cmds = " && ".join(f"hitlist data fetch {key}" for key in missing_subcell)
                msg = (
                    f"Subcellular localization asset(s) missing ({', '.join(missing_subcell)}); "
                    "proteins.parquet annotations will be incomplete/unknown. "
                    f"Run `{fetch_cmds}` before rebuilding (#1782)."
                )
                _log(f"WARNING: {msg}")
                warnings.warn(msg, UserWarning, stacklevel=2)
        if proteome_sources is not None:
            core_prot_specs = list(proteome_sources)
            supp_prot_specs: list[ProteomeSourceSpec] = []
        else:
            all_prot_specs = _collect_default_proteome_sources(
                bundle_dir=resolved_bundle,
                processing_assays_path=resolved_pa,
                ensembl_releases=ensembl_releases,
            )
            core_prot_specs = [
                s
                for s in all_prot_specs
                if s.is_default_background or s.release_tag == "processing_assay_substrate"
            ]
            supp_prot_specs = [
                s
                for s in all_prot_specs
                if not s.is_default_background and s.release_tag != "processing_assay_substrate"
            ]
        proteins_table = build_deduplicated_proteins(
            core_prot_specs, hpa_path=resolved_hpa, uniprot_subcell_path=resolved_up
        )
        substrate_sha_to_pid: dict[tuple[str, str], int] = {}
        if proteins_table.num_rows > 0:
            for pid, sp, sha in zip(
                proteins_table.column("protein_id").to_pylist(),
                proteins_table.column("species").to_pylist(),
                proteins_table.column("sequence_sha256").to_pylist(),
                strict=True,
            ):
                substrate_sha_to_pid[(sp, sha)] = int(pid)
                substrate_sha_to_pid.setdefault(("*", sha), int(pid))
        timings["proteins_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"proteins.parquet: {proteins_table.num_rows:,} deduplicated proteins "
            f"({timings['proteins_s']:.2f}s)"
        )

        # 5. Stream all 5 observation fact tables into temporary zstd Parquet files (bounded RAM).
        mhc_ms_writer = _FactParquetWriter(
            stage_dir / "mhc_ms_peptides.parquet", "mhc_ms_peptides.parquet"
        )
        bulk_ms_writer = _FactParquetWriter(
            stage_dir / "bulk_ms_peptides.parquet", "bulk_ms_peptides.parquet"
        )
        pmhc_writer = _FactParquetWriter(stage_dir / "pmhc_assays.parquet", "pmhc_assays.parquet")
        proc_writer = _FactParquetWriter(
            stage_dir / "processing_assays.parquet", "processing_assays.parquet"
        )
        receptor_writer = _FactParquetWriter(
            stage_dir / "receptor_assays.parquet", "receptor_assays.parquet"
        )

        obs_counter: itertools.count[int] = itertools.count(0)
        peptides_by_species: dict[str, set[str]] = defaultdict(set)
        ptm_cache: dict[tuple[str, str], str] = {}
        contrast_records: list[_ContrastRecord] = []

        ts = time.perf_counter()
        disposition_tracker = _BindingSourceDispositionTracker()
        pmhc_resolution_stats: dict[str, Any] = {}
        non_peptidic_filtered: dict[str, int] = {
            "mhc_ms": 0,
            "pmhc": 0,
            "other_assays": 0,
            "malformed_peptide": 0,
        }
        if resolved_bundle is not None:
            n_ms = _stream_bundle_mhc_ms(
                ms_path=resolved_bundle / "mhc_ligand_ms_observations.parquet",
                writer=mhc_ms_writer,
                samples=samples,
                mhc_builder=mhc_builder,
                pmid_to_year=pmid_to_year,
                overlap_index=overlap_index,
                obs_counter=obs_counter,
                peptides_by_species=peptides_by_species,
                ptm_cache=ptm_cache,
                non_peptidic_filtered=non_peptidic_filtered,
            )
            _log(f"streamed bundle MHC MS: {n_ms:,} rows")
            n_bp = _stream_bulk_proteomics_peptides(
                bulk_path=resolved_bundle / "bulk_proteomics.parquet",
                writer=bulk_ms_writer,
                samples=samples,
                pmid_to_year=pmid_to_year,
                overlap_index=overlap_index,
                obs_counter=obs_counter,
                peptides_by_species=peptides_by_species,
                ptm_cache=ptm_cache,
            )
            _log(f"streamed bulk proteomics peptides: {n_bp:,} rows")
            n_bind = _stream_binding_to_pmhc(
                binding_path=resolved_bundle / "binding.parquet",
                writer=pmhc_writer,
                samples=samples,
                mhc_builder=mhc_builder,
                mhc_id_to_allele=mhc_id_to_allele,
                pmid_to_year=pmid_to_year,
                overlap_index=overlap_index,
                obs_counter=obs_counter,
                peptides_by_species=peptides_by_species,
                ptm_cache=ptm_cache,
                contrast_records=contrast_records,
                disposition_tracker=disposition_tracker,
                resolution_stats=pmhc_resolution_stats,
                non_peptidic_filtered=non_peptidic_filtered,
            )
            _log(f"streamed binding/stability: {n_bind:,} rows")
            other_counts = _stream_bundle_other_assays(
                other_path=resolved_bundle / "other_assays.parquet",
                mhc_ms_writer=mhc_ms_writer,
                pmhc_writer=pmhc_writer,
                receptor_writer=receptor_writer,
                samples=samples,
                mhc_builder=mhc_builder,
                pmid_to_year=pmid_to_year,
                overlap_index=overlap_index,
                obs_counter=obs_counter,
                peptides_by_species=peptides_by_species,
                ptm_cache=ptm_cache,
                non_peptidic_filtered=non_peptidic_filtered,
            )
            if sum(other_counts.values()) > 0:
                _log(f"migrated bundle other_assays: {other_counts}")
            if sum(non_peptidic_filtered.values()) > 0:
                _log(f"filtered non-peptidic/discontinuous rows: {non_peptidic_filtered}")
        else:
            other_counts = {"ms_negative": 0, "structural": 0, "non_ms_ligand": 0, "receptor": 0}
        n_sysmhc_promoted = _stream_promoted_systemhc_atlas(
            systemhc_atlas_path=resolved_systemhc,
            writer=mhc_ms_writer,
            samples=samples,
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            obs_counter=obs_counter,
            peptides_by_species=peptides_by_species,
        )
        if n_sysmhc_promoted:
            _log(f"promoted verified non-IEDB SysteMHC Atlas MS: {n_sysmhc_promoted:,} rows")
        timings["bundle_facts_s"] = round(time.perf_counter() - ts, 2)

        ts = time.perf_counter()
        n_qms_mhc, n_qms_bulk = _stream_quantitative_ms(
            qms_path=resolved_qms,
            mhc_writer=mhc_ms_writer,
            bulk_writer=bulk_ms_writer,
            samples=samples,
            mhc_builder=mhc_builder,
            mhc_id_to_allele=mhc_id_to_allele,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            obs_counter=obs_counter,
            peptides_by_species=peptides_by_species,
            ptm_cache=ptm_cache,
            contrast_records=contrast_records,
        )
        timings["quantitative_ms_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"streamed quantitative_ms: {n_qms_mhc:,} MHC + {n_qms_bulk:,} bulk "
            f"({timings['quantitative_ms_s']:.2f}s)"
        )

        ts = time.perf_counter()
        pa_counts = _stream_processing_assays(
            pa_path=resolved_pa,
            pmhc_writer=pmhc_writer,
            bulk_ms_writer=bulk_ms_writer,
            proc_writer=proc_writer,
            receptor_writer=receptor_writer,
            samples=samples,
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            substrate_sha_to_pid=substrate_sha_to_pid,
            obs_counter=obs_counter,
            peptides_by_species=peptides_by_species,
            ptm_cache=ptm_cache,
            contrast_records=contrast_records,
        )
        timings["processing_assays_s"] = round(time.perf_counter() - ts, 2)
        _log(f"streamed processing_assays: {pa_counts} ({timings['processing_assays_s']:.2f}s)")

        ts = time.perf_counter()
        n_tcell = _stream_tcell_to_receptor(
            tcell_path=resolved_tcell,
            writer=receptor_writer,
            samples=samples,
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            obs_counter=obs_counter,
            peptides_by_species=peptides_by_species,
            ptm_cache=ptm_cache,
        )
        timings["tcell_s"] = round(time.perf_counter() - ts, 2)
        _log(f"streamed tcell_immunogenicity: {n_tcell:,} rows ({timings['tcell_s']:.2f}s)")

        ts = time.perf_counter()
        n_vdjdb, n_vdjdb_recon = _stream_vdjdb_to_receptor(
            vdjdb_path=resolved_vdjdb,
            tcr_germline=tcr_germline_catalog,
            writer=receptor_writer,
            samples=samples,
            mhc_builder=mhc_builder,
            pmid_to_year=pmid_to_year,
            overlap_index=overlap_index,
            obs_counter=obs_counter,
            peptides_by_species=peptides_by_species,
            ptm_cache=ptm_cache,
        )
        timings["vdjdb_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"streamed vdjdb paired TCR: {n_vdjdb:,} rows "
            f"({n_vdjdb_recon:,} full V-domain reconstructed, {timings['vdjdb_s']:.2f}s)"
        )

        mhc_ms_file = mhc_ms_writer.close()
        bulk_ms_file = bulk_ms_writer.close()
        pmhc_file = pmhc_writer.close()
        proc_file = proc_writer.close()
        receptor_file = receptor_writer.close()

        # 6. Build paired_comparisons.parquet with integer FKs into samples & observation tables.
        ts = time.perf_counter()
        paired_comp_stats: dict[str, int] = {}
        paired_comparisons_table = _build_v2_paired_comparisons(
            contrast_records, stats_out=paired_comp_stats
        )
        contrast_records.clear()
        timings["paired_comparisons_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"paired_comparisons.parquet: {paired_comparisons_table.num_rows:,} pairs "
            f"(dm_kinetics={paired_comp_stats.get('n_dm_editing_kinetics_pairs', 0):,}, "
            f"skipped_ambiguous_dm={paired_comp_stats.get('n_dm_skipped_ambiguous_controls', 0):,}, "
            f"{timings['paired_comparisons_s']:.2f}s)"
        )

        # 7. Assign zero-leakage lineage-grouped splits across all samples.
        ts = time.perf_counter()
        valid_rna_profs = {k for k, _ in available_rna_profiles}
        valid_bulk_profs = set(bulk_protein_profiles)
        valid_expr_profiles = valid_rna_profs | valid_bulk_profs
        samples_table = samples.finalize_table(
            split_fractions=split_fractions,
            seed=seed,
            valid_expression_profiles=valid_expr_profiles,
            valid_rna_profiles=valid_rna_profs,
            valid_bulk_profiles=valid_bulk_profs,
        )
        binding_disposition_meta = disposition_tracker.finalize(
            samples_table,
            netmhciipan43_tar_path=resolved_n43_tar,
        )
        if binding_disposition_meta is not None:
            n43_disp = binding_disposition_meta["sources"][NETMHCIIPAN43_BA_DATASET]
            _log(
                f"binding_source_disposition ({NETMHCIIPAN43_BA_DATASET}): "
                f"input={n43_disp['n_input_source_records']:,} "
                f"pairs={n43_disp['n_unique_input_pairs']:,} "
                f"outcomes={n43_disp['outcomes']} "
                f"reconciled={n43_disp['reconciled']}"
            )
        timings["samples_splits_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"samples.parquet: {samples_table.num_rows:,} samples "
            f"({timings['samples_splits_s']:.2f}s)"
        )

        # 8. Three-stage ahocorasick-rs peptide -> protein mapping:
        #    Stage 1: canonical default-background proteomes (fast, bounded RAM).
        #    Stage 2: stream supplementary (all-translated, Ensembl 75/115, HLA, UniProt 2026)
        #             proteomes ONLY for still-unmapped peptides, appending ONLY matching proteins.
        #    Stage 3: honestly Bos taurus-labeled FBS fallback for still-unmapped human peptides.
        ts = time.perf_counter()
        peptide_mappings_table = map_peptides_fast(
            peptides_by_species,
            proteins_table,
            flank=flank,
            max_workers=max_workers,
        )
        if supp_prot_specs:
            mapped_peps = (
                set(pc.unique(peptide_mappings_table.column("peptide")).to_pylist())
                if peptide_mappings_table.num_rows > 0
                else set()
            )
            unmapped_by_species = {
                sp: {p for p in peps if len(p) >= 7 and p not in mapped_peps}
                for sp, peps in peptides_by_species.items()
            }
            unmapped_by_species = {sp: s for sp, s in unmapped_by_species.items() if s}
            if unmapped_by_species:
                existing_sp_sha = (
                    set(
                        zip(
                            proteins_table.column("species").to_pylist(),
                            proteins_table.column("sequence_sha256").to_pylist(),
                            strict=True,
                        )
                    )
                    if proteins_table.num_rows > 0
                    else set()
                )
                supp_proteins, supp_mappings = rescue_unmapped_peptides_from_supplementary(
                    unmapped_by_species,
                    supp_prot_specs,
                    existing_species_sha256=existing_sp_sha,
                    id_offset=proteins_table.num_rows,
                    flank=flank,
                    max_workers=max_workers,
                    hpa_path=resolved_hpa,
                    uniprot_subcell_path=resolved_up,
                )
                if supp_proteins.num_rows > 0:
                    proteins_table = pa.concat_tables([proteins_table, supp_proteins])
                    if supp_mappings.num_rows > 0:
                        n_supp_peps = len(pc.unique(supp_mappings.column("peptide")))
                        peptide_mappings_table = pa.concat_tables(
                            [peptide_mappings_table, supp_mappings]
                        )
                        _log(
                            f"supplementary proteomes rescued +{n_supp_peps:,} unmapped peptides "
                            f"(+{supp_proteins.num_rows:,} proteins, {supp_mappings.num_rows:,} hits)"
                        )
        human_peps = peptides_by_species.get("Homo sapiens")
        if human_peps and proteins_table.num_rows > 0:
            avail_species = set(pc.unique(proteins_table.column("species")).to_pylist())
            if "Bos taurus" in avail_species:
                mapped_peps = (
                    set(pc.unique(peptide_mappings_table.column("peptide")).to_pylist())
                    if peptide_mappings_table.num_rows > 0
                    else set()
                )
                unmapped_human = {p for p in human_peps if len(p) >= 7 and p not in mapped_peps}
                if unmapped_human:
                    fbs_table = map_peptides_fast(
                        {"Bos taurus": unmapped_human},
                        proteins_table,
                        flank=flank,
                        max_workers=max_workers,
                    )
                    if fbs_table.num_rows > 0:
                        n_fbs_peps = len(pc.unique(fbs_table.column("peptide")))
                        peptide_mappings_table = pa.concat_tables(
                            [peptide_mappings_table, fbs_table]
                        )
                        _log(
                            f"FBS Bos taurus fallback mapped +{n_fbs_peps:,} unmapped human "
                            f"peptides ({fbs_table.num_rows:,} hits)"
                        )
        n_unique_peps_queried = len({p for s in peptides_by_species.values() for p in s})
        peptides_by_species.clear()
        gc.collect()
        timings["peptide_mapping_s"] = round(time.perf_counter() - ts, 2)
        _log(
            f"peptide_mappings.parquet: {peptide_mappings_table.num_rows:,} hits across "
            f"{n_unique_peps_queried:,} unique peptides ({timings['peptide_mapping_s']:.2f}s)"
        )

        # 9. Optional PTM-aware monomer chemistry & PROSPECT peptide properties (#1790, #1883).
        optional_tables: dict[str, pa.Table | Path] = {}
        monomer_chem_meta: dict[str, Any] | None = None
        peptide_prop_meta: dict[str, Any] | None = None
        resolved_prospect_dir: Path | None = None
        if prospect_ptms_dir is not None:
            if str(prospect_ptms_dir).strip():
                resolved_prospect_dir = Path(prospect_ptms_dir)
        elif bundle_dir is None:
            cand_prospect = _downloads.data_dir() / "peptide_properties" / "prospect_ptms_irt"
            if cand_prospect.is_dir() and any(cand_prospect.glob("*.parquet")):
                resolved_prospect_dir = cand_prospect
        want_monomer_chem = bool(include_monomer_chemistry or resolved_prospect_dir is not None)
        if want_monomer_chem:
            from .peptide_properties import (
                build_monomer_chemistry_table,
                build_peptide_properties_from_prospect,
                summarize_monomer_chemistry_manifest,
            )

            ts = time.perf_counter()
            monomer_table = build_monomer_chemistry_table()
            optional_tables["monomer_chemistry.parquet"] = monomer_table
            monomer_chem_meta = dict(summarize_monomer_chemistry_manifest(monomer_table))
            timings["monomer_chemistry_s"] = round(time.perf_counter() - ts, 2)
            _log(
                f"monomer_chemistry.parquet: {monomer_table.num_rows:,} monomers "
                f"({timings['monomer_chemistry_s']:.2f}s)"
            )
            if resolved_prospect_dir is not None:
                ts = time.perf_counter()
                peptide_props_file = stage_dir / "peptide_properties.parquet"
                peptide_prop_meta = build_peptide_properties_from_prospect(
                    resolved_prospect_dir,
                    peptide_props_file,
                    monomer_ids=frozenset(monomer_table.column("monomer_id").to_pylist()),
                )
                optional_tables["peptide_properties.parquet"] = peptide_props_file
                timings["peptide_properties_s"] = round(time.perf_counter() - ts, 2)
                _log(
                    f"peptide_properties.parquet: {peptide_prop_meta['n_rows']:,} rows "
                    f"({peptide_prop_meta['n_paired_ptm_rows']:,} matched ±PTM pairs, "
                    f"{timings['peptide_properties_s']:.2f}s)"
                )

        # 10. Publish atomically and verify SHA-256 + exact schemas + every FK.
        ts = time.perf_counter()
        timings["total_before_publish_s"] = round(time.perf_counter() - t0, 2)
        all_expr_source_meta = load_expression_source_metadata()
        expr_sources_manifest: dict[str, Any] = {}
        for sid in sorted(seen_expression_sources):
            expr_sources_manifest[sid] = all_expr_source_meta.get(
                sid,
                {
                    "species": "unknown",
                    "backend": "unknown",
                    "modality": "rna_gene",
                    "biophysical_quantity": "mrna_abundance",
                    "assay_type": "unknown",
                    "quantity_type": "tpm",
                    "native_transform": "tpm",
                    "length_normalized": True,
                    "denominator_scope": "unknown",
                    "quantifier": "unknown",
                    "quantifier_version": "unknown",
                    "library_prep": "unknown",
                    "strandedness": "unknown",
                    "genome_build": "unknown",
                    "reference_annotation": "unknown",
                    "aggregation": "unknown",
                    "zeros_retained": None,
                },
            )
        metadata: dict[str, Any] = {
            "seed": seed,
            "split_fractions": list(split_fractions),
            "ensembl_releases": [int(r) for r in ensembl_releases],
            "software": {
                "hitlist": _pkg_version("hitlist"),
                "mhcseqs": _pkg_version("mhcseqs"),
                "mhcgnomes": _pkg_version("mhcgnomes"),
                "pyarrow": _pkg_version("pyarrow"),
                **installed_mhcseqs_catalog_metadata(),
            },
            "expression_sources": expr_sources_manifest,
            "training_set_overlap_sources": overlap_index.source_manifest,
            "sources": {
                "bundle_dir": str(resolved_bundle) if resolved_bundle is not None else None,
                "quantitative_ms_path": str(resolved_qms) if resolved_qms is not None else None,
                "processing_assays_path": str(resolved_pa) if resolved_pa is not None else None,
                "tcell_path": str(resolved_tcell) if resolved_tcell is not None else None,
                "vdjdb_path": str(resolved_vdjdb) if resolved_vdjdb is not None else None,
                "systemhc_atlas_path": (
                    str(resolved_systemhc) if resolved_systemhc is not None else None
                ),
                "systemhc_promoted_rows": int(n_sysmhc_promoted),
                "other_assays_migrated": other_counts,
                "non_peptidic_filtered": non_peptidic_filtered,
                "tcr_germline_path": (
                    str(resolved_tcr_germline) if resolved_tcr_germline is not None else None
                ),
                "tcr_germline_sha256": (
                    tcr_germline_catalog.source_sha256 if tcr_germline_catalog is not None else None
                ),
                "tcr_germline_species_count": (
                    len(tcr_germline_catalog.species) if tcr_germline_catalog is not None else 0
                ),
                "vdjdb_reconstructed_v_domain_rows": n_vdjdb_recon,
                "pmid_years_path": (
                    str(resolved_pmid_years) if resolved_pmid_years is not None else None
                ),
                "structural_registers_path": (
                    str(resolved_structural) if resolved_structural is not None else None
                ),
                "prospect_ptms_dir": (
                    str(resolved_prospect_dir) if resolved_prospect_dir is not None else None
                ),
            },
            "timings_seconds": timings,
        }
        if monomer_chem_meta is not None:
            metadata["monomer_chemistry"] = monomer_chem_meta
        if peptide_prop_meta is not None:
            metadata["peptide_properties"] = {
                k: v for k, v in peptide_prop_meta.items() if k != "out_path"
            }
        if binding_disposition_meta is not None:
            metadata["binding_source_disposition"] = binding_disposition_meta
        if "measurement_resolution" in pmhc_resolution_stats:
            metadata["pmhc_measurement_resolution_summary"] = pmhc_resolution_stats[
                "measurement_resolution"
            ]
        if "reference_provenance" in pmhc_resolution_stats:
            metadata["pmhc_reference_provenance"] = pmhc_resolution_stats["reference_provenance"]
        if paired_comp_stats:
            metadata["paired_comparisons_summary"] = paired_comp_stats
        peptide_lib_protections = _summarize_shared_peptide_library_protections(
            samples_table=samples_table,
            pmhc_path=pmhc_file,
        )
        if peptide_lib_protections:
            metadata["peptide_library_split_protections"] = peptide_lib_protections
        manifest = write_release(
            output_dir,
            {
                "mhc.parquet": mhc_table,
                "proteins.parquet": proteins_table,
                "peptide_mappings.parquet": peptide_mappings_table,
                "expression.parquet": expression_file,
                "samples.parquet": samples_table,
                "structural_registers.parquet": structural_registers_table,
                "mhc_ms_peptides.parquet": mhc_ms_file,
                "bulk_ms_peptides.parquet": bulk_ms_file,
                "pmhc_assays.parquet": pmhc_file,
                "processing_assays.parquet": proc_file,
                "receptor_assays.parquet": receptor_file,
                "paired_comparisons.parquet": paired_comparisons_table,
                **optional_tables,
            },
            metadata=metadata,
            verify=verify,
        )
        timings["publish_verify_s"] = round(time.perf_counter() - ts, 2)
        timings["total_s"] = round(time.perf_counter() - t0, 2)
        _log(f"Published & verified {output_dir} in {timings['total_s']:.2f}s")
        return manifest
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


#: Backward-compatible alias for :func:`build_release` (#1829).
build_v2_release = build_release
