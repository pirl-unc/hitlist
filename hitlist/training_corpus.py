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

"""Model-agnostic, multi-modality Parquet training corpus exporter & verifier.

Exports a coherent, self-contained, SHA-256-verified relational Parquet directory
combining all Hitlist evidence modalities for downstream antigen-presentation and
immunopeptidomics model training:

* **Fact tables** (unified stage-isolation & cross-modality zero-leakage splits):
  - ``ms_presentation.parquet``: MS-eluted pMHC observations across all species
    with ``sample_id`` FK, primary flank/gene summary, PTMs, and pathway stages.
  - ``binding_affinity.parquet``: qualified molar binding affinities (``nM``)
    with explicit censoring operators.
  - ``pmhc_stability.parquet``: qualified pMHC stability measurements
    (half-life in ``min``, Tm in ``celsius``, kinetic rates) with censoring.
  - ``processing_assays.parquet``: Stage 1-5 partial-pathway biochemical /
    cell-free assays (proteasome, TAP, ERAP1, tapasin, TAPBPR, cathepsins).
  - ``quantitative_ms.parquet``: matched perturbation / KO / inhibitor /
    targeted / MAPP quantitative MS tables with ``line_key`` and ``lod_basis``.
* **Dimension / lookup tables**:
  - ``samples.parquet``: 1 row per ``sample_id`` with conditions, MS methods,
    species context, RNA anchor, pathway stages, lineage IDs, and split.
  - ``alleles.parquet``: lean reference-only allele table (canonical IDs,
    accession status, and modality counts; MHC protein sequences remain in
    ``mhcseqs``, pinned by version in ``manifest.json``).
  - ``peptide_mappings.parquet``: multi-mapping peptide→protein/flank sidecar.
  - ``line_expression.parquet``: reference cell-line & tissue RNA TPM.
  - ``bulk_proteomics.parquet``: shotgun bulk proteomics abundances.
* **Provenance & audit artifacts**:
  - ``manifest.json``, ``split_audit.json``, ``exclusion_summary.json``, ``README.md``.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import re
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import dataset, lineage, model_training, processing_assays, quantitative_ms, split_audit
from .assays import (
    ASSAY_COLUMNS,
    ASSAY_TYPE_COLUMNS,
    annotate_assays,
    ms_exclusion_reasons,
    positive_ms_dataset_expression,
)
from .binding_assay_context import canonical_binding_study_id
from .bundle_tables import AlleleStatsAccumulator, parse_allele_set
from .curation import (
    STRINGIFIED_NULL_ALLELE_TOKENS,
    canonicalize_mhc_allele_set_series,
    clear_ambiguous_host_conditions,
    ms_excluded_pmids,
    normalize_mhc_class_token,
    normalize_species,
    restore_ms_restrictions,
)
from .ligand_types import peptide_exclusions
from .line_expression import (
    SAMPLE_EXPRESSION_LINK_COLUMNS,
    _unambiguous_symbol_to_ensg_map,
    backfill_line_expression_gene_ids,
    build_sample_expression_links,
    resolve_expression_parent_profile_key,
    resolve_sample_expression_anchor,
)
from .ms_capture import CAPTURE_CONTEXT, attach_ms_captures, scope_sample_captures
from .parquet_io import atomic_write_parquet, standardize_arrow_table
from .processing_assays import (
    DEFAULT_PATHWAY_STAGES,
    LOD_BASIS_VALUES,
    PROCESSING_PATHWAY_VALUES,
    PROCESSING_STAGE_VALUES,
)
from .related_objects import MATERIAL_CONTEXT
from .schema_conventions import (
    NULLABLE_BOOLEAN_TRAINING_COLUMNS,
    STRUCTURAL_CRYSTAL_CONDITION_COLUMNS,
    assert_no_structural_conditions_in_assay_projection,
    coalesce_verified_alias_pair,
    coerce_nullable_boolean_series,
    project_native_quantitative_frame,
)
from .subcellular_localization import (
    SUBCELLULAR_LOCALIZATION_COLUMNS,
    SUBCELLULAR_LOCALIZATION_SET,
    SUBCELLULAR_LOCALIZATION_SOURCE_SET,
    annotate_host_protein_subcellular_localization,
)

SCHEMA_VERSION: int = 2

FACT_TABLES: tuple[str, ...] = (
    "ms_presentation.parquet",
    "binding_affinity.parquet",
    "pmhc_stability.parquet",
    "processing_assays.parquet",
    "quantitative_ms.parquet",
)

OPTIONAL_FACT_TABLES: tuple[str, ...] = ("tcell_immunogenicity.parquet",)
ALL_FACT_TABLES: tuple[str, ...] = (*FACT_TABLES, *OPTIONAL_FACT_TABLES)

QUANTITATIVE_FACT_TABLES: tuple[str, ...] = (
    "binding_affinity.parquet",
    "pmhc_stability.parquet",
    "processing_assays.parquet",
    "quantitative_ms.parquet",
)

UNIFIED_STAGE_COLUMNS: tuple[str, ...] = (
    "processing_pathway",
    "included_processing_stages",
    "excluded_processing_stages",
    "active_machinery",
    "absent_machinery",
)

UNIFIED_FACT_COLUMNS: tuple[str, ...] = (
    "study_id",
    "pmid",
    "peptide",
    "mhc_class",
    "mhc_species",
    "mhc_allele_set",
    *UNIFIED_STAGE_COLUMNS,
    "split_partition",
)

UNIFIED_QUANTITATIVE_COLUMNS: tuple[str, ...] = (
    "measurement_value",
    "measurement_unit",
    "measurement_kind",
    "measurement_raw",
    "measurement_inequality",
    "value_status",
    "lod_basis",
)

_CLASS_I_DEFAULT_INCLUDED: tuple[str, ...] = (
    "proteasome",
    "cytosolic_peptidases",
    "tap_transport",
    "erap_trimming",
    "plc_tapasin_editing",
    "mhc_binding",
    "ms_detection",
)
_CLASS_I_DEFAULT_EXCLUDED: tuple[str, ...] = (
    "endolysosomal_proteolysis",
    "cd74_clip",
    "hla_dm_do_editing",
)

_CLASS_II_DEFAULT_INCLUDED: tuple[str, ...] = (
    "endolysosomal_proteolysis",
    "cd74_clip",
    "hla_dm_do_editing",
    "mhc_binding",
    "ms_detection",
)
_CLASS_II_DEFAULT_EXCLUDED: tuple[str, ...] = (
    "proteasome",
    "cytosolic_peptidases",
    "tap_transport",
    "erap_trimming",
    "plc_tapasin_editing",
    "tapbpr_editing",
)


def _pkg_version(name: str) -> str:
    if name == "hitlist":
        from .version import __version__

        return __version__
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _file_digest(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "size_bytes": path.stat().st_size}


def _split_tokens(raw: object) -> list[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return []
    return [tok.strip() for tok in text.replace(",", ";").split(";") if tok.strip()]


def derive_sample_processing_stages(
    mhc_class: object,
    *,
    condition_knockout_genes: object = "",
    condition_mhc_context: object = "",
    condition_drugs: object = "",
    condition_background: object = "",
    condition_transduction: object = "",
) -> tuple[str, str, str, str, str]:
    """Derive unified stage-isolation metadata for an MS sample arm.

    Returns ``(processing_pathway, included_processing_stages,
    excluded_processing_stages, active_machinery, absent_machinery)`` using the
    canonical :data:`hitlist.processing_assays.PROCESSING_STAGE_VALUES` vocabulary.
    Distinguishes intrinsic background absence (``condition_background``, e.g.
    ``HLA-DM_negative`` in parental HeLa cells, #1557) from an experimental
    knockout (``condition_knockout_genes``) without collapsing the two fields.
    """
    cls = normalize_mhc_class_token(str(mhc_class or "").strip())
    ko_genes = [g for g in _split_tokens(condition_knockout_genes) if g.lower() != "none"]
    ko_upper = {g.upper() for g in ko_genes}
    bg_upper = {b.upper() for b in _split_tokens(condition_background)}
    trans_upper = {t.upper() for t in _split_tokens(condition_transduction)}
    mhc_ctx = {c.lower() for c in _split_tokens(condition_mhc_context)}
    drugs = {d.lower() for d in _split_tokens(condition_drugs)}
    absent_tokens: set[str] = set(ko_genes)

    if "refolded_mhc" in mhc_ctx:
        pathway = "purified_mhc_binding"
        included = ["mhc_binding", "ms_detection"]
        excluded = sorted(PROCESSING_STAGE_VALUES - set(included))
        return pathway, ";".join(included), ";".join(excluded), "", ";".join(sorted(absent_tokens))

    pathway = "endogenous_whole_cell"
    if cls == "II":
        included_set = set(_CLASS_II_DEFAULT_INCLUDED)
        excluded_set = set(_CLASS_II_DEFAULT_EXCLUDED)
        dm_ko = bool(ko_upper & {"HLA-DM", "HLA-DMA", "HLA-DMB", "H2-DM", "H2-DMA", "H2-DMB"})
        dm_bg_absent = bool(
            bg_upper & {"HLA-DM_NEGATIVE", "HLA-DM_ABSENT", "HLA-DM_DEFICIENT", "DM_NEGATIVE"}
        ) and not bool(trans_upper & {"HLA-DM", "HLA-DMA", "HLA-DMB"})
        if dm_ko or dm_bg_absent:
            included_set.discard("hla_dm_do_editing")
            excluded_set.add("hla_dm_do_editing")
            if dm_bg_absent and not dm_ko:
                absent_tokens.add("HLA-DM")
        if "CD74" in ko_upper:
            included_set.discard("cd74_clip")
            excluded_set.add("cd74_clip")
    else:
        included_set = set(_CLASS_I_DEFAULT_INCLUDED)
        excluded_set = set(_CLASS_I_DEFAULT_EXCLUDED)
        if ko_upper & {"TAP1", "TAP2", "TAPBP-NULL"}:
            included_set.discard("tap_transport")
            excluded_set.add("tap_transport")
        if "TAPBP" in ko_upper:
            included_set.discard("plc_tapasin_editing")
            excluded_set.add("plc_tapasin_editing")
        if {"ERAP1", "ERAP2"} <= ko_upper:
            included_set.discard("erap_trimming")
            excluded_set.add("erap_trimming")
        if ko_upper & {"TAPBPR", "TAPBPL"}:
            included_set.discard("tapbpr_editing")
            excluded_set.add("tapbpr_editing")
        if any(tok in d for d in drugs for tok in ("epoxomicin", "bortezomib", "carfilzomib")):
            # Proteasome inhibition is a perturbation, not total absence; preserve stage
            # while leaving machinery explicit via condition_drugs.
            pass

    ordered_inc = [
        s for s in (*_CLASS_I_DEFAULT_INCLUDED, *_CLASS_II_DEFAULT_INCLUDED) if s in included_set
    ]
    # Deduplicate while preserving biological stage order
    seen: set[str] = set()
    included_list: list[str] = []
    for stage in ordered_inc:
        if stage not in seen:
            seen.add(stage)
            included_list.append(stage)
    excluded_list = sorted(excluded_set)
    absent = ";".join(sorted(absent_tokens))
    return pathway, ";".join(included_list), ";".join(excluded_list), "", absent


def derive_lod_basis(df: pd.DataFrame) -> pd.Series:
    """Return explicit per-row ``lod_basis`` for quantitative MS or processing assays.

    Preserves authoritative pre-populated ``lod_basis`` values (e.g., ``reported_lloq``,
    ``reported_lod``, ``empirical_run_min`` from ``quantitative_ms.parquet`` or
    ``processing_assays.parquet``, #1120) and derives a fallback only for rows where
    ``lod_basis`` is absent or empty.
    """
    n_rows = len(df)
    if n_rows == 0:
        return pd.Series([], dtype="string")
    has_lloq = (
        df["lloq_value"].notna() if "lloq_value" in df.columns else pd.Series(False, index=df.index)
    )
    has_lod = (
        df["lod_value"].notna() if "lod_value" in df.columns else pd.Series(False, index=df.index)
    )
    status = (
        df["value_status"].astype("string").fillna("")
        if "value_status" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    not_detected = status.isin(["missing", "zero_reported"])
    derived = pd.Series("not_applicable", index=df.index, dtype="string")
    derived = derived.mask(not_detected, "unreported_not_detected")
    derived = derived.mask(has_lod, "reported_lod")
    derived = derived.mask(has_lloq, "reported_lloq")
    if "lod_basis" in df.columns:
        existing = df["lod_basis"].astype("string").fillna("").str.strip()
        valid_existing = existing.isin(LOD_BASIS_VALUES)
        return existing.where(valid_existing, derived).astype("string")
    return derived


def _primary_flank_summary(mappings_path: Path) -> pd.DataFrame:
    """Collapse ``peptide_mappings.parquet`` to one canonical representative flank/gene row per ``(peptide, proteome_id)`` (#1516, #1517).

    Uses the exact deterministic canonical-isoform tie-breaking order of
    :func:`hitlist.host_flanks.build_primary_flanks_table` and keeps mapping-row
    count (``n_mappings``), distinct protein count (``n_protein_mappings``),
    distinct gene count (``n_genes_mapped``), and ``gene_mapping_status``
    independent of ``flank_status``.
    """
    avail = set(pq.read_schema(mappings_path).names)
    prot_col = (
        "proteome_id" if "proteome_id" in avail else ("proteome" if "proteome" in avail else None)
    )
    cols = [
        "peptide",
        *([] if prot_col is None else [prot_col]),
        "protein_id",
        "gene_id",
        "gene_name",
        "gene_biotype",
        "transcript_id",
        "is_canonical_transcript",
        "position",
        "n_flank",
        "c_flank",
    ]
    use_cols = [c for c in cols if c in avail]
    mp = pd.read_parquet(mappings_path, columns=use_cols)
    if prot_col == "proteome" and "proteome_id" not in mp.columns:
        mp = mp.rename(columns={"proteome": "proteome_id"})
    if mp.empty:
        return pd.DataFrame(
            columns=[
                "peptide",
                "proteome_id",
                "protein_id",
                "gene_id",
                "gene_name",
                "transcript_id",
                "n_flank",
                "c_flank",
                "n_mappings",
                "n_protein_mappings",
                "n_genes_mapped",
                "gene_mapping_status",
                "flank_status",
            ]
        )
    for col in (
        "peptide",
        "proteome_id",
        "protein_id",
        "gene_id",
        "gene_name",
        "gene_biotype",
        "transcript_id",
        "n_flank",
        "c_flank",
    ):
        if col not in mp.columns:
            mp[col] = pd.Series("", index=mp.index, dtype="string")
        else:
            mp[col] = mp[col].astype("string").fillna("")
    if "is_canonical_transcript" in mp.columns:
        is_canon = mp["is_canonical_transcript"].fillna(False).astype(bool)
    else:
        is_canon = pd.Series(False, index=mp.index, dtype=bool)
    if "position" in mp.columns:
        pos_num = pd.to_numeric(mp["position"], errors="coerce").fillna(-1).astype("int64")
    else:
        pos_num = pd.Series(-1, index=mp.index, dtype="int64")

    # Sort into the exact canonical representative order of host_flanks.build_primary_flanks_table (#1516).
    mp["_rank_canon"] = (~is_canon).astype(np.int8)
    mp["_rank_coding"] = mp["gene_biotype"].ne("protein_coding").astype(np.int8)
    mp["_rank_gene"] = mp["gene_name"].eq("").astype(np.int8)
    mp["_rank_flank_len"] = -(
        mp["n_flank"].str.len().to_numpy(dtype=np.int16)
        + mp["c_flank"].str.len().to_numpy(dtype=np.int16)
    )
    mp["_pos_sort"] = pos_num
    mp = mp.sort_values(
        [
            "proteome_id",
            "peptide",
            "_rank_canon",
            "_rank_coding",
            "_rank_gene",
            "_rank_flank_len",
            "protein_id",
            "_pos_sort",
            "n_flank",
            "c_flank",
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    n_rows = len(mp)
    pep_codes, pep_uniq = pd.factorize(mp["peptide"], sort=False)
    prot_codes, prot_uniq = pd.factorize(mp["proteome_id"], sort=False)
    grp_keys = (prot_codes.astype(np.uint64) << np.uint64(32)) | pep_codes.astype(np.uint64)
    grp_codes_raw, uniq_grp_keys = pd.factorize(grp_keys, sort=False)
    grp_codes = grp_codes_raw.astype(np.int64, copy=False)
    n_groups = len(uniq_grp_keys)

    first_pos = np.empty(n_groups, dtype=np.int64)
    first_pos[grp_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    # Total mapping rows per (peptide, proteome_id), matching primary_flanks.n_mappings (#1517).
    n_mappings = np.bincount(grp_codes, minlength=n_groups).astype(np.int64)

    # Distinct protein_id count per (peptide, proteome_id) via uint64 packing (#63).
    pid_codes, _ = pd.factorize(mp["protein_id"], sort=False)
    gp_keys = (grp_codes.astype(np.uint64) << np.uint64(32)) | pid_codes.astype(np.uint64)
    uniq_gp = np.unique(gp_keys)
    n_protein_mappings = np.bincount(
        (uniq_gp >> np.uint64(32)).astype(np.int64), minlength=n_groups
    ).astype(np.int64)

    # Distinct non-empty gene_id count per (peptide, proteome_id), independent of flanks (#1517).
    nonempty_gene = mp["gene_id"].ne("").to_numpy(dtype=bool)
    if nonempty_gene.any():
        gid_codes, _ = pd.factorize(mp["gene_id"].loc[nonempty_gene], sort=False)
        gg_keys = (grp_codes[nonempty_gene].astype(np.uint64) << np.uint64(32)) | gid_codes.astype(
            np.uint64
        )
        uniq_gg = np.unique(gg_keys)
        n_genes_mapped = np.bincount(
            (uniq_gg >> np.uint64(32)).astype(np.int64), minlength=n_groups
        ).astype(np.int64)
    else:
        n_genes_mapped = np.zeros(n_groups, dtype=np.int64)
    gene_mapping_status = np.where(
        n_genes_mapped == 0,
        "unmapped_gene",
        np.where(n_genes_mapped == 1, "unique_gene", "ambiguous_gene"),
    )

    # Check if any row in a group has a different (n_flank, c_flank) from first_pos (#63).
    nf_codes, nf_uniq = pd.factorize(mp["n_flank"], sort=False)
    cf_codes, cf_uniq = pd.factorize(mp["c_flank"], sort=False)
    first_nf = nf_codes[first_pos]
    first_cf = cf_codes[first_pos]
    flank_diff = (nf_codes != first_nf[grp_codes]) | (cf_codes != first_cf[grp_codes])
    has_ambig_flank = (
        np.bincount(grp_codes, weights=flank_diff.astype(np.int8), minlength=n_groups) > 0
    )

    first_nf_str = nf_uniq[first_nf]
    first_cf_str = cf_uniq[first_cf]
    has_flank = np.array(
        [bool(a) or bool(b) for a, b in zip(first_nf_str, first_cf_str, strict=False)], dtype=bool
    )
    flank_status = np.where(
        ~has_flank,
        "mapped_no_flank",
        np.where(has_ambig_flank, "ambiguous_flank_pair", "unique_flank_pair"),
    )

    first = pd.DataFrame(
        {
            "peptide": pep_uniq[pep_codes[first_pos]],
            "proteome_id": prot_uniq[prot_codes[first_pos]],
            "protein_id": mp["protein_id"].iloc[first_pos].to_numpy(),
            "gene_id": mp["gene_id"].iloc[first_pos].to_numpy(),
            "gene_name": mp["gene_name"].iloc[first_pos].to_numpy(),
            "transcript_id": mp["transcript_id"].iloc[first_pos].to_numpy(),
            "n_flank": first_nf_str,
            "c_flank": first_cf_str,
            "n_mappings": n_mappings,
            "n_protein_mappings": n_protein_mappings,
            "n_genes_mapped": n_genes_mapped,
            "gene_mapping_status": gene_mapping_status,
            "flank_status": flank_status,
        }
    )
    for col in (
        "peptide",
        "proteome_id",
        "protein_id",
        "gene_id",
        "gene_name",
        "transcript_id",
        "n_flank",
        "c_flank",
        "gene_mapping_status",
        "flank_status",
    ):
        first[col] = first[col].astype("string")
    return first


def _assign_joint_splits(
    samples_df: pd.DataFrame,
    extra_pmids: set[int],
    extra_group_keys: set[str],
    *,
    fractions: dict[str, float],
    seed: str,
) -> tuple[dict[tuple[int | None, str], str], dict[int, str], dict[str, str], dict[str, Any]]:
    """Assign a single lineage-grouped split across all modalities with zero leakage.

    Connects units sharing any ``experimental_origin``, ``specimen``, ``donor``,
    or ``pmid`` so that no biological entity and no publication ever spans two
    partitions across ``ms_presentation``, ``binding_affinity``, ``pmhc_stability``,
    ``processing_assays``, or ``quantitative_ms``.
    """
    # Build one row per PMID (plus un-PMID'd group keys) with all its curated
    # condition_ids attached to lineage so split_audit groups donors/specimens/origins
    # across studies AND keeps every study atomic across all 5 modalities.
    unit_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, str]] = set()
    if not samples_df.empty:
        for pmid_val, cid_val, n_rows_val in zip(
            samples_df["pmid"].tolist(),
            samples_df["condition_id"].tolist(),
            samples_df["n_rows"].tolist(),
            strict=False,
        ):
            if pd.notna(pmid_val):
                p = int(pmid_val)
                cid = str(cid_val or "").strip()
                key = (p, cid)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    unit_rows.append(
                        {
                            "evidence_row_id": f"pmid:{p}:cid:{cid}",
                            "pmid": p,
                            "condition_id": cid,
                            "weight": max(int(n_rows_val or 1), 1),
                        }
                    )

    known_pmids = {r["pmid"] for r in unit_rows}
    for p in sorted(extra_pmids - known_pmids):
        unit_rows.append(
            {
                "evidence_row_id": f"pmid:{p}:cid:",
                "pmid": int(p),
                "condition_id": "",
                "weight": 1,
            }
        )

    for gk in sorted(extra_group_keys):
        unit_rows.append(
            {
                "evidence_row_id": f"group:{gk}",
                "pmid": pd.NA,
                "condition_id": "",
                "weight": 1,
            }
        )

    units_df = pd.DataFrame(unit_rows)
    if units_df.empty:
        return (
            {},
            {},
            {},
            {
                "policy": "independent_experiments_cross_modality",
                "seed": seed,
                "fractions": fractions,
                "n_units": 0,
                "n_units_by_partition": dict.fromkeys(fractions, 0),
                "lineage_registry_sha256": "",
                "cross_partition_reuse": [],
                "verdict": "empty",
            },
        )

    # First attach lineage IDs via split_audit and merge connected components across
    # experimental_origin, specimen, donor, AND pmid so no paper splits across modalities.
    assigned, summary = split_audit.assign_lineage_grouped_splits(
        units_df[["evidence_row_id", "pmid", "condition_id"]].copy(),
        fractions=fractions,
        group_axes=("experimental_origin", "specimen", "donor"),
        policy="independent_experiments",
        seed=seed,
    )

    # Union-find over rows sharing a split_audit lineage_component_id OR a PMID
    # so that (a) no donor/specimen/origin ever crosses partitions and (b) no
    # publication splits across modalities (e.g. ms_presentation vs quantitative_ms).
    n_u = len(assigned)
    parent = list(range(n_u))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pmids_list: list[Any] = assigned["pmid"].tolist()
    eids_list: list[str] = [str(x) for x in assigned["evidence_row_id"].tolist()]
    cids_list: list[str] = [str(x or "").strip() for x in assigned["condition_id"].tolist()]
    weights_list: list[int] = [int(x) for x in units_df["weight"].tolist()]
    comp_ids_list: list[str] = (
        [str(x or "").strip() for x in assigned["lineage_component_id"].tolist()]
        if "lineage_component_id" in assigned.columns
        else [""] * n_u
    )

    by_key: dict[tuple[str, str], int] = {}
    for idx in range(n_u):
        p_val = pmids_list[idx]
        if pd.notna(p_val):
            k = ("pmid", str(int(p_val)))
            if k in by_key:
                _union(by_key[k], idx)
            else:
                by_key[k] = idx
        comp_id = comp_ids_list[idx]
        if comp_id and comp_id not in {"[]", "nan", "None", "<NA>"}:
            k = ("component", comp_id)
            if k in by_key:
                _union(by_key[k], idx)
            else:
                by_key[k] = idx

    # Deterministically assign each merged component to train/val/test via
    # weight-balanced greedy assignment seeded by component key + seed.
    comp_members: dict[int, list[int]] = {}
    for idx in range(n_u):
        comp_members.setdefault(_find(idx), []).append(idx)

    total_weight = sum(weights_list)
    active_parts = [p for p, frac in fractions.items() if frac > 0]
    target_weights = {p: fractions[p] * total_weight for p in active_parts}
    assigned_weights = dict.fromkeys(active_parts, 0.0)

    comp_order: list[tuple[int, str, int]] = []
    for root, members in comp_members.items():
        w = sum(weights_list[i] for i in members)
        rep = min(eids_list[i] for i in members)
        h = hashlib.sha256(f"{seed}:{rep}".encode()).hexdigest()
        comp_order.append((w, h, root))
    # Place largest components first for tight weight balance; break ties by hash.
    comp_order.sort(key=lambda item: (-item[0], item[1]))

    comp_part: dict[int, str] = {}
    for w, _h, root in comp_order:
        best_p = max(
            active_parts,
            key=lambda p: (target_weights[p] - assigned_weights[p]) / max(target_weights[p], 1.0),
        )
        comp_part[root] = best_p
        assigned_weights[best_p] += w

    final_parts = [comp_part[_find(idx)] for idx in range(n_u)]
    assigned["split_partition"] = pd.Series(final_parts, index=assigned.index, dtype="string")

    # Audit zero cross-partition reuse across experimental_origin, specimen, donor
    part_frames = {
        part: assigned[assigned["split_partition"].eq(part)].copy()
        for part in fractions
        if (assigned["split_partition"].eq(part)).any()
    }
    if len(part_frames) >= 2:
        audit_res = split_audit.audit_splits(part_frames, policy="independent_experiments")
    else:
        audit_res = {
            "lineage_registry_sha256": summary.get("lineage_registry_sha256", ""),
            "cross_partition_reuse": [],
            "verdict": "single_partition_only",
        }

    pair_map: dict[tuple[int | None, str], str] = {}
    pmid_map: dict[int, str] = {}
    group_map: dict[str, str] = {}
    for idx in range(n_u):
        part = final_parts[idx]
        eid = eids_list[idx]
        p_val = pmids_list[idx]
        cid = cids_list[idx]
        if pd.notna(p_val):
            p = int(p_val)
            pair_map[(p, cid)] = part
            pmid_map[p] = part
        elif eid.startswith("group:"):
            group_map[eid[len("group:") :]] = part

    audit_payload = {
        "policy": "independent_experiments_cross_modality",
        "seed": seed,
        "fractions": fractions,
        "n_units": n_u,
        "n_units_by_partition": {
            p: int(sum(1 for fp in final_parts if fp == p)) for p in fractions
        },
        "lineage_registry_sha256": audit_res.get("lineage_registry_sha256", ""),
        "cross_partition_reuse": audit_res.get("cross_partition_reuse", []),
        "verdict": audit_res.get("verdict", ""),
        "base_split_summary": summary,
    }
    return pair_map, pmid_map, group_map, audit_payload


def _map_split_for_frame(
    df: pd.DataFrame,
    *,
    pair_map: dict[tuple[int | None, str], str],
    pmid_map: dict[int, str],
    group_map: dict[str, str],
    fallback_group_col: str | None = None,
    default_partition: str = "train",
) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype="string")
    n_rows = len(df)
    if "pmid" in df.columns:
        pmid_arr = pd.to_numeric(df["pmid"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        valid_p = np.isfinite(pmid_arr)
        pmid_int = np.where(valid_p, pmid_arr, -1).astype(np.int64)
        p_codes_raw, p_uniq = pd.factorize(pmid_int, sort=False)
        p_codes = p_codes_raw.astype(np.int32, copy=False)
    else:
        p_codes = np.zeros(n_rows, dtype=np.int32)
        p_uniq = np.array([-1], dtype=np.int64)

    if "condition_id" in df.columns:
        c_codes_raw, c_uniq = pd.factorize(
            df["condition_id"].astype("string").fillna("").str.strip(), sort=False
        )
        c_codes = c_codes_raw.astype(np.int32, copy=False)
        c_uniq_arr = np.asarray(c_uniq, dtype=object)
    else:
        c_codes = np.zeros(n_rows, dtype=np.int32)
        c_uniq_arr = np.array([""], dtype=object)

    if fallback_group_col and fallback_group_col in df.columns:
        f_codes_raw, f_uniq = pd.factorize(
            df[fallback_group_col].astype("string").fillna("").str.strip(), sort=False
        )
        f_codes = f_codes_raw.astype(np.int32, copy=False)
        f_uniq_arr = np.asarray(f_uniq, dtype=object)
    else:
        f_codes = np.zeros(n_rows, dtype=np.int32)
        f_uniq_arr = np.array([""], dtype=object)

    mat = np.ascontiguousarray(np.column_stack((p_codes, c_codes, f_codes)))
    view = mat.view(np.dtype((np.void, 12))).ravel()
    t_codes, uniq_view = pd.factorize(view, sort=False)
    n_uniq = len(uniq_view)
    first_pos = np.empty(n_uniq, dtype=np.int64)
    first_pos[t_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    u_p = p_uniq[p_codes[first_pos]].tolist()
    u_c = c_uniq_arr[c_codes[first_pos]].tolist()
    u_f = f_uniq_arr[f_codes[first_pos]].tolist()
    part_lookup = np.empty(n_uniq, dtype=object)
    for i, (p_val, cid, fb) in enumerate(zip(u_p, u_c, u_f, strict=False)):
        if p_val >= 0:
            part_lookup[i] = pair_map.get((p_val, cid)) or pmid_map.get(p_val) or default_partition
        elif fb and fb in group_map:
            part_lookup[i] = group_map[fb]
        else:
            part_lookup[i] = default_partition
    return pd.Series(part_lookup[t_codes], index=df.index, dtype="string")


_QMS_ENGINEERED_MODE_TOKENS: frozenset[str] = frozenset(
    {
        "knockout",
        "knockdown",
        "crispr",
        "shrna",
        "sirna",
        "overexpression",
        "transfection",
        "transduction",
        "genetic_ko",
        "genetic_kd",
        "mhc_transfectant",
    }
)


def _qms_row_is_genetically_engineered(perturbation_mode: str) -> bool | None:
    """Return True when quantitative MS row metadata explicitly indicates genetic engineering."""
    mode = str(perturbation_mode or "").strip().casefold()
    if not mode or mode in {"none", "wildtype", "wt", "control", "unperturbed", "untreated"}:
        return None
    for tok in re.split(r"[;,|\s]+", mode):
        if tok in _QMS_ENGINEERED_MODE_TOKENS:
            return True
    return None


def _line_expression_profile_pairs(expr_path: Path) -> frozenset[tuple[str, str]]:
    """Return distinct non-empty ``(line_key, backend)`` pairs from ``line_expression.parquet``."""
    schema_names = set(pq.read_schema(expr_path).names)
    if "line_key" not in schema_names or "backend" not in schema_names:
        return frozenset()
    tbl = pd.read_parquet(expr_path, columns=["line_key", "backend"])
    if tbl.empty:
        return frozenset()
    lk = tbl["line_key"].astype("string").fillna("").str.strip()
    be = tbl["backend"].astype("string").fillna("").str.strip()
    dedup = pd.DataFrame({"line_key": lk, "backend": be}).drop_duplicates()
    return frozenset(
        (str(k), str(b))
        for k, b in zip(dedup["line_key"].tolist(), dedup["backend"].tolist(), strict=False)
        if k and b
    )


def _refresh_curated_sample_context(
    samples_df: pd.DataFrame,
    indexed_expression_pairs: frozenset[tuple[str, str]] | None,
) -> pd.DataFrame:
    """Refresh curated study host cell line, arm engineering/background, and expression proxy on samples (#1563).

    Allows training-corpus exports from frozen ``samples.parquet`` snapshots to pick up
    curated ``pmid_overrides.yaml`` producer and condition corrections (e.g., restoring
    ``K562`` and ``mhc_transfectant`` over a generic ``lymphoblast`` label on PMID 22898188,
    re-running ``resolve_sample_expression_anchor()`` so parental ``K562`` resolves as a
    tier-2 proxy rather than ``HPA:bone marrow``).
    """
    if samples_df.empty or "pmid" not in samples_df.columns:
        return samples_df

    from .cell_name_parser import parse_cell_name
    from .conditions import engineered_material_mask
    from .curation import load_pmid_overrides, registry_verdict

    overrides = load_pmid_overrides()
    pmids_num = pd.to_numeric(samples_df["pmid"], errors="coerce")
    arm_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    study_cell_by_pmid: dict[int, str] = {}

    for pmid_val in pmids_num.dropna().unique().tolist():
        p_int = int(pmid_val)
        entry = overrides.get(p_int)
        if not entry:
            continue
        if entry.get("cell_name") and entry.get("override") not in {
            "cancer_patient",
            "adjacent",
            "activated_apc",
            "healthy",
        }:
            parsed = parse_cell_name(str(entry["cell_name"]))
            if parsed.cell_line_name and registry_verdict(parsed.cell_line_name) is not None:
                study_cell_by_pmid[p_int] = parsed.cell_line_name
        for arm in entry.get("ms_samples") or ():
            cid = str(arm.get("condition_id") or "").strip()
            if cid:
                arm_by_key[(p_int, cid)] = arm

    if not study_cell_by_pmid and not arm_by_key:
        return samples_df

    out = samples_df.copy()
    cids = (
        out["condition_id"].astype("string").fillna("").str.strip().tolist()
        if "condition_id" in out.columns
        else [""] * len(out)
    )
    cell_lines = (
        out["cell_line_name"].astype("string").fillna("").str.strip().tolist()
        if "cell_line_name" in out.columns
        else [""] * len(out)
    )
    mhc_ctxs = (
        out["condition_mhc_context"].astype("string").fillna("").str.strip().tolist()
        if "condition_mhc_context" in out.columns
        else [""] * len(out)
    )
    backgrounds = (
        out["condition_background"].astype("string").fillna("").str.strip().tolist()
        if "condition_background" in out.columns
        else [""] * len(out)
    )
    sample_labels = (
        out["sample_label"].astype("string").fillna("").str.strip().tolist()
        if "sample_label" in out.columns
        else [""] * len(out)
    )

    recompute_expr_rows: list[int] = []
    changed_cl = False
    changed_ctx = False
    changed_bg = False
    changed_lbl = False

    for pos, (p_val, cid) in enumerate(zip(pmids_num.tolist(), cids, strict=False)):
        if pd.isna(p_val):
            continue
        p_int = int(p_val)
        row_changed = False

        curated_cl = study_cell_by_pmid.get(p_int)
        if curated_cl:
            cur_cl = cell_lines[pos]
            if not cur_cl or (
                cur_cl != curated_cl
                and registry_verdict(parse_cell_name(cur_cl).cell_line_name) is None
            ):
                cell_lines[pos] = curated_cl
                changed_cl = True
                row_changed = True

        arm = arm_by_key.get((p_int, cid)) if cid else None
        if arm is not None:
            curated_ctx = str(arm.get("condition_mhc_context") or "").strip()
            if curated_ctx and not mhc_ctxs[pos]:
                mhc_ctxs[pos] = curated_ctx
                changed_ctx = True
                row_changed = True
            curated_bg = str(arm.get("condition_background") or "").strip()
            if curated_bg and not backgrounds[pos]:
                backgrounds[pos] = curated_bg
                changed_bg = True
                row_changed = True
            curated_lbl = str(arm.get("sample_label") or "").strip()
            if curated_lbl and curated_lbl != sample_labels[pos] and curated_cl:
                sample_labels[pos] = curated_lbl
                changed_lbl = True
                row_changed = True

        if row_changed:
            recompute_expr_rows.append(pos)

    if changed_cl:
        out["cell_line_name"] = pd.Series(cell_lines, index=out.index, dtype="string")
    if changed_ctx:
        out["condition_mhc_context"] = pd.Series(mhc_ctxs, index=out.index, dtype="string")
    if changed_bg:
        out["condition_background"] = pd.Series(backgrounds, index=out.index, dtype="string")
    if changed_lbl and "sample_label" in out.columns:
        out["sample_label"] = pd.Series(sample_labels, index=out.index, dtype="string")

    if recompute_expr_rows and "line_key" in out.columns and "expression_backend" in out.columns:
        eng_mask = engineered_material_mask(out).tolist()
        for col in ("line_key", "expression_backend", "expression_parent_key"):
            if col in out.columns:
                out[col] = out[col].astype("string")
        cols_list = out.columns.tolist()
        lk_idx = cols_list.index("line_key")
        be_idx = cols_list.index("expression_backend")
        tier_idx = (
            cols_list.index("expression_match_tier")
            if "expression_match_tier" in out.columns
            else None
        )
        par_idx = (
            cols_list.index("expression_parent_key")
            if "expression_parent_key" in out.columns
            else None
        )
        has_idx = (
            cols_list.index("has_line_expression") if "has_line_expression" in out.columns else None
        )
        for pos in recompute_expr_rows:
            p_val = pmids_num.iloc[pos]
            p_int = None if pd.isna(p_val) else int(p_val)
            host_sp = (
                str(out["host_species"].iloc[pos] or "").strip()
                if "host_species" in out.columns
                else ""
            )
            mhc_sp = (
                str(out["mhc_species"].iloc[pos] or "").strip()
                if "mhc_species" in out.columns
                else ""
            )
            sp_hint = normalize_species(host_sp or mhc_sp) if (host_sp or mhc_sp) else ""
            if sp_hint and sp_hint != "Homo sapiens":
                continue
            s_lbl = sample_labels[pos]
            attr_lbl = (
                str(out["attributed_sample_label"].iloc[pos] or "").strip()
                if "attributed_sample_label" in out.columns
                else ""
            )
            cl_name = cell_lines[pos]
            s_tissue = (
                str(out["source_tissue"].iloc[pos] or "").strip()
                if "source_tissue" in out.columns
                else ""
            )
            anchor = resolve_sample_expression_anchor(
                sample_label=s_lbl or attr_lbl or cl_name,
                cell_name=cl_name or None,
                pmid=p_int,
                engineered=True if eng_mask[pos] else None,
                lineage_tissue=s_tissue or None,
                available_profiles=indexed_expression_pairs,
            )
            lk = str(anchor.expression_key or "")
            be = str(anchor.expression_backend or "none")
            tier = int(anchor.expression_match_tier)
            par = str(anchor.expression_parent_key or "")
            out.iat[pos, lk_idx] = lk
            out.iat[pos, be_idx] = be
            if tier_idx is not None:
                out.iat[pos, tier_idx] = tier
            if par_idx is not None:
                out.iat[pos, par_idx] = par
            if has_idx is not None:
                matched = (
                    (lk, be) in indexed_expression_pairs
                    if indexed_expression_pairs is not None
                    else bool(lk and be != "none")
                )
                out.iat[pos, has_idx] = bool(lk and matched)

    return out


def _clear_unindexed_sample_expression_keys(
    samples_df: pd.DataFrame,
    indexed_pairs: frozenset[tuple[str, str]],
) -> pd.DataFrame:
    """Clear sample ``(line_key, expression_backend)`` values absent from ``line_expression`` (#1586)."""
    if (
        samples_df.empty
        or "line_key" not in samples_df.columns
        or "expression_backend" not in samples_df.columns
    ):
        return samples_df
    lk = samples_df["line_key"].astype("string").fillna("").str.strip()
    be = samples_df["expression_backend"].astype("string").fillna("").str.strip()
    bad_mask = [
        bool((k or (b and b != "none")) and (k, b) not in indexed_pairs)
        for k, b in zip(lk.tolist(), be.tolist(), strict=False)
    ]
    if not any(bad_mask):
        return samples_df
    out = samples_df.copy()
    mask_ser = pd.Series(bad_mask, index=out.index, dtype=bool)
    out.loc[mask_ser, "line_key"] = ""
    out.loc[mask_ser, "expression_backend"] = "none"
    if "expression_match_tier" in out.columns:
        out.loc[mask_ser, "expression_match_tier"] = 6
    if "expression_parent_key" in out.columns:
        out.loc[mask_ser, "expression_parent_key"] = ""
    if "has_line_expression" in out.columns:
        out.loc[mask_ser, "has_line_expression"] = False
    return out


def _enrich_quantitative_ms_expression_anchors(
    df: pd.DataFrame,
    *,
    samples_df: pd.DataFrame | None = None,
    available_profiles: frozenset[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Attach ``line_key``, ``expression_match_tier``, ``expression_backend``, ``expression_parent_key``.

    For rows linked to ``samples.parquet`` via non-empty ``ms_sample_id``,
    inherits the canonical sample-level expression anchor directly so joined
    ``quantitative_ms`` and ``samples`` views never disagree on profile, tier,
    parental line, or cross-species exclusion (#1239). For unlinked rows,
    gates human expression proxies on human species and passes full row
    context (``sample_label``, ``cell_line_name``, ``source_tissue``, ``pmid``,
    and explicit genetic engineering mode) into :func:`resolve_sample_expression_anchor`.
    When ``available_profiles`` is provided, requires every emitted
    ``(line_key, expression_backend)`` pair — including linked sample anchors —
    to exist in the supplied ``line_expression`` index (#1586).
    """
    if df.empty:
        out = df.copy(deep=False)
        out["line_key"] = pd.Series([], dtype="string")
        out["expression_match_tier"] = pd.Series([], dtype="Int64")
        out["expression_backend"] = pd.Series([], dtype="string")
        out["expression_parent_key"] = pd.Series([], dtype="string")
        return out

    # Build O(1) lookup for linked ms_sample_id rows from samples_df (#1239).
    sample_anchor_map: dict[str, tuple[str, int, str, str]] = {}
    if samples_df is not None and not samples_df.empty and "sample_id" in samples_df.columns:
        tier_frame = samples_df
        if (
            "expression_match_tier" in samples_df.columns
            and "expression_tier" in samples_df.columns
        ):
            tier_frame = coalesce_verified_alias_pair(
                samples_df[["expression_match_tier", "expression_tier"]],
                "expression_match_tier",
                "expression_tier",
                strict=True,
                drop_alias=False,
                numeric=True,
            )
            tier_col = "expression_match_tier"
        else:
            tier_col = (
                "expression_match_tier"
                if "expression_match_tier" in samples_df.columns
                else ("expression_tier" if "expression_tier" in samples_df.columns else None)
            )
        if tier_col is not None and "line_key" in samples_df.columns:
            s_ids = samples_df["sample_id"].astype("string").fillna("").str.strip().tolist()
            s_lks = samples_df["line_key"].astype("string").fillna("").str.strip().tolist()
            s_tiers = (
                pd.to_numeric(tier_frame[tier_col], errors="coerce").fillna(6).astype(int).tolist()
            )
            s_bes = (
                samples_df["expression_backend"]
                .astype("string")
                .fillna("none")
                .str.strip()
                .tolist()
                if "expression_backend" in samples_df.columns
                else ["none"] * len(samples_df)
            )
            s_pars = (
                samples_df["expression_parent_key"].astype("string").fillna("").str.strip().tolist()
                if "expression_parent_key" in samples_df.columns
                else [""] * len(samples_df)
            )
            for sid, lk, tier, be, par in zip(s_ids, s_lks, s_tiers, s_bes, s_pars, strict=False):
                if sid:
                    sample_anchor_map[sid] = (lk, int(tier), be or "none", par)

    n_rows = len(df)

    def _str_col(col: str) -> tuple[np.ndarray, np.ndarray]:
        if col not in df.columns:
            return np.zeros(n_rows, dtype=np.int32), np.array([""], dtype=object)
        codes_raw, uniq = pd.factorize(df[col].astype("string").fillna("").str.strip(), sort=False)
        return codes_raw.astype(np.int32, copy=False), np.asarray(uniq, dtype=object)

    sid_codes, sid_uniq = _str_col("ms_sample_id")
    c_codes, c_uniq_arr = _str_col("cell_line_name")
    lbl_codes, lbl_uniq_arr = _str_col("sample_label")
    tis_codes, tis_uniq_arr = _str_col("source_tissue")
    msp_codes, msp_uniq_arr = _str_col("mhc_species")
    org_codes, org_uniq_arr = _str_col("organism_name")
    pm_codes, pm_uniq_arr = _str_col("perturbation_mode")
    pw_codes, pw_uniq_arr = _str_col("processing_pathway")
    pool_codes, pool_uniq_arr = _str_col("measured_pool")

    if "pmid" in df.columns:
        pmid_arr = pd.to_numeric(df["pmid"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        pmid_int = np.where(np.isfinite(pmid_arr), pmid_arr, -1).astype(np.int64)
        p_codes_raw, p_uniq = pd.factorize(pmid_int, sort=False)
        p_codes = p_codes_raw.astype(np.int32, copy=False)
    else:
        p_codes = np.zeros(n_rows, dtype=np.int32)
        p_uniq = np.array([-1], dtype=np.int64)

    mat = np.ascontiguousarray(
        np.column_stack(
            [
                sid_codes,
                c_codes,
                lbl_codes,
                tis_codes,
                msp_codes,
                org_codes,
                pm_codes,
                pw_codes,
                pool_codes,
                p_codes,
            ]
        )
    )
    view = mat.view(np.dtype((np.void, mat.shape[1] * 4))).ravel()
    u_codes_raw, uniq_view = pd.factorize(view, sort=False)
    u_codes = u_codes_raw.astype(np.int32, copy=False)
    n_uniq = len(uniq_view)
    first_pos = np.empty(n_uniq, dtype=np.int64)
    first_pos[u_codes[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    lk_lookup = np.empty(n_uniq, dtype=object)
    tier_lookup = np.empty(n_uniq, dtype=np.int64)
    be_lookup = np.empty(n_uniq, dtype=object)
    par_lookup = np.empty(n_uniq, dtype=object)

    _SYNTHETIC_NO_EXPR_POOLS = frozenset(
        {
            "surequant_internal_standard_transition",
            "iso18_direct_spike_calibration",
            "iso18_hipmhc_calibration",
        }
    )

    for i, pos in enumerate(first_pos.tolist()):
        # Synthetic calibration spikes & heavy internal standards must not inherit
        # endogenous cell-line RNA expression profiles (#1229).
        pw_val = str(pw_uniq_arr[pw_codes[pos]])
        pool_val = str(pool_uniq_arr[pool_codes[pos]])
        if pw_val == "synthetic_ms_library" or pool_val in _SYNTHETIC_NO_EXPR_POOLS:
            lk_lookup[i] = ""
            tier_lookup[i] = 6
            be_lookup[i] = "none"
            par_lookup[i] = ""
            continue
        ms_sid = str(sid_uniq[sid_codes[pos]])
        if ms_sid and ms_sid in sample_anchor_map:
            lk, tier, be, par = sample_anchor_map[ms_sid]
            if (
                available_profiles is not None
                and (lk or (be and be != "none"))
                and (lk, be) not in available_profiles
            ):
                lk, tier, be, par = "", 6, "none", ""
            lk_lookup[i] = lk
            tier_lookup[i] = tier
            be_lookup[i] = be
            par_lookup[i] = par
            continue

        sp_raw = str(msp_uniq_arr[msp_codes[pos]]) or str(org_uniq_arr[org_codes[pos]])
        sp_norm = normalize_species(sp_raw) if sp_raw else ""
        if sp_norm and sp_norm != "Homo sapiens":
            lk_lookup[i] = ""
            tier_lookup[i] = 6
            be_lookup[i] = "none"
            par_lookup[i] = ""
            continue

        cl = str(c_uniq_arr[c_codes[pos]])
        s_lbl = str(lbl_uniq_arr[lbl_codes[pos]])
        s_tis = str(tis_uniq_arr[tis_codes[pos]])
        p_mode = str(pm_uniq_arr[pm_codes[pos]])
        p_val = int(p_uniq[p_codes[pos]])
        p_arg = p_val if p_val >= 0 else None
        if not cl and not s_lbl and not s_tis:
            lk_lookup[i] = ""
            tier_lookup[i] = 6
            be_lookup[i] = "none"
            par_lookup[i] = ""
        else:
            anc = resolve_sample_expression_anchor(
                s_lbl or cl,
                cell_name=cl or None,
                pmid=p_arg,
                engineered=_qms_row_is_genetically_engineered(p_mode),
                lineage_tissue=s_tis or None,
                available_profiles=available_profiles,
            )
            lk = str(anc.expression_key or "")
            tier = int(anc.expression_match_tier)
            be = str(anc.expression_backend or "none")
            par = str(anc.expression_parent_key or "")
            if (
                available_profiles is not None
                and (lk or (be and be != "none"))
                and (lk, be) not in available_profiles
            ):
                lk, tier, be, par = "", 6, "none", ""
            lk_lookup[i] = lk
            tier_lookup[i] = tier
            be_lookup[i] = be
            par_lookup[i] = par

    out = df.copy(deep=False)
    out["line_key"] = pd.Series(lk_lookup[u_codes], index=out.index, dtype="string")
    out["expression_match_tier"] = pd.Series(tier_lookup[u_codes], index=out.index, dtype="Int64")
    out["expression_backend"] = pd.Series(be_lookup[u_codes], index=out.index, dtype="string")
    out["expression_parent_key"] = pd.Series(par_lookup[u_codes], index=out.index, dtype="string")
    return out


def _canonical_fact_study_id(df: pd.DataFrame) -> pd.Series:
    """Derive a guaranteed non-empty canonical ``study_id`` across any fact modality."""
    if len(df) == 0:
        return pd.Series(dtype="string")
    base = canonical_binding_study_id(df)
    if "dataset_id" in df.columns:
        ds = df["dataset_id"].astype("string").fillna("").str.strip()
        # Use dataset:<id> when pmid/reference_iri fell back to source:* or unknown_study.
        fallback = base.eq("unknown_study") | base.str.startswith("source:")
        has_ds = fallback & ds.ne("")
        if has_ds.any():
            base = base.copy()
            base.loc[has_ds] = "dataset:" + ds.loc[has_ds]
    return base.astype("string")


def _binding_pathway_for_preparation(assay_preparation: str, endpoint_group: str) -> str:
    """Map ``assay_preparation`` + endpoint group ('binding'/'stability') to canonical pathway (#1191)."""
    prep = str(assay_preparation or "").strip().casefold()
    if prep == "purified_mhc":
        return f"purified_mhc_{endpoint_group}"
    if prep == "cellular_mhc":
        return f"cellular_mhc_{endpoint_group}"
    if prep == "lysate_mhc":
        return f"lysate_mhc_{endpoint_group}"
    return "unknown"


def _harmonize_binding_like_frame(frame: pd.DataFrame, pathway: str) -> pd.DataFrame:
    """Harmonize binding_affinity / pmhc_stability onto unified v2 fact columns (#1191).

    Derives each row's ``processing_pathway``, ``included_processing_stages``, and
    ``excluded_processing_stages`` from its supported ``assay_preparation`` rather
    than labeling cellular, lysate, or unknown-preparation assays as purified.
    """
    out = frame.copy()
    endpoint_group = "stability" if pathway.endswith("_stability") else "binding"
    if "assay_preparation" not in out.columns:
        out = lineage.attach_lineage_applicability(out, copy=False)
    preps = out["assay_preparation"].astype("string").fillna("unknown").str.strip()
    if len(out) == 0:
        out["processing_pathway"] = pd.Series(dtype="string")
        out["included_processing_stages"] = pd.Series(dtype="string")
        out["excluded_processing_stages"] = pd.Series(dtype="string")
    else:
        uniq_preps = preps.unique().tolist()
        pway_map = {p: _binding_pathway_for_preparation(p, endpoint_group) for p in uniq_preps}
        inc_map = {p: ";".join(DEFAULT_PATHWAY_STAGES[pw][0]) for p, pw in pway_map.items()}
        exc_map = {p: ";".join(DEFAULT_PATHWAY_STAGES[pw][1]) for p, pw in pway_map.items()}
        out["processing_pathway"] = preps.map(pway_map).astype("string")
        out["included_processing_stages"] = preps.map(inc_map).astype("string")
        out["excluded_processing_stages"] = preps.map(exc_map).astype("string")
    out["active_machinery"] = ""
    out["absent_machinery"] = ""
    if "mhc_allele_set" not in out.columns:
        if "allele" in out.columns:
            out["mhc_allele_set"] = out["allele"].astype("string").fillna("")
        elif "mhc_restriction" in out.columns:
            out["mhc_allele_set"] = out["mhc_restriction"].astype("string").fillna("")
        else:
            out["mhc_allele_set"] = pd.Series("", index=out.index, dtype="string")
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])
    if "study_id" not in out.columns:
        out["study_id"] = _canonical_fact_study_id(out)
    else:
        existing = out["study_id"].astype("string").fillna("").str.strip()
        blank = existing.eq("")
        if blank.any():
            existing = existing.copy()
            existing.loc[blank] = _canonical_fact_study_id(out.loc[blank])
        out["study_id"] = existing

    vals = (
        pd.to_numeric(out["measurement_value"], errors="coerce")
        if "measurement_value" in out.columns
        else pd.Series(np.nan, index=out.index, dtype="float64")
    )
    ineq = (
        out["measurement_inequality"].astype("string").fillna("").str.strip()
        if "measurement_inequality" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    raw_ineq = (
        out["raw_measurement_inequality"].astype("string").fillna("").str.strip()
        if "raw_measurement_inequality" in out.columns
        else ineq
    )
    if "raw_measurement_inequality" not in out.columns:
        out["raw_measurement_inequality"] = raw_ineq
    # Preserve verbatim source measurement text without float re-serialization (#1204).
    if "measurement_raw" not in out.columns:
        if "raw_measurement_text" in out.columns and (
            out["raw_measurement_text"].astype("string").fillna("").str.strip().ne("").any()
            or "quantitative_measurement" in out.columns
        ):
            out["measurement_raw"] = (
                out["raw_measurement_text"].astype("string").fillna("").str.strip()
            )
        elif "quantitative_measurement" in out.columns:
            out["measurement_raw"] = (
                out["quantitative_measurement"].astype("string").fillna("").str.strip()
            )
        elif "raw_measurement_value" in out.columns:
            raw_v = out["raw_measurement_value"]
            out["measurement_raw"] = raw_v.astype("string").fillna("")
        else:
            out["measurement_raw"] = vals.astype("string").fillna("")

    has_lloq = (
        pd.to_numeric(out["lloq_value"], errors="coerce").notna()
        if "lloq_value" in out.columns
        else pd.Series(False, index=out.index, dtype=bool)
    )
    has_lod = (
        pd.to_numeric(out["lod_value"], errors="coerce").notna()
        if "lod_value" in out.columns
        else pd.Series(False, index=out.index, dtype=bool)
    )
    left_bound = raw_ineq.isin({"<", "<="}) | ineq.isin({"<", "<="})

    # Never infer below_lod or reported_lod from an inequality operator alone (#1204):
    # require explicit scoped LoD/LLOQ evidence so bounds of unresolved origin
    # (e.g. Kim 2014 `< 1.0 nM` tight binders) remain usable bounds without
    # fabricating a detection-limit mechanism.
    if "value_status" not in out.columns:
        finite = vals.notna() & np.isfinite(vals.to_numpy(dtype="float64", na_value=np.nan))
        vs = pd.Series("missing", index=out.index, dtype="string")
        vs.loc[finite & vals.ne(0.0)] = "observed"
        vs.loc[finite & vals.eq(0.0)] = "zero_reported"
        vs.loc[finite & left_bound & has_lod] = "below_lod"
        vs.loc[finite & left_bound & has_lloq] = "below_lloq"
        out["value_status"] = vs

    if "lod_basis" not in out.columns:
        out["lod_basis"] = derive_lod_basis(out)
    else:
        existing_lb = out["lod_basis"].astype("string").fillna("").str.strip()
        unsupported_lod = existing_lb.eq("reported_lod") & ~has_lod
        unsupported_lloq = existing_lb.eq("reported_lloq") & ~has_lloq
        if unsupported_lod.any() or unsupported_lloq.any():
            repaired = derive_lod_basis(out.drop(columns=["lod_basis"]))
            existing_lb = existing_lb.where(~(unsupported_lod | unsupported_lloq), repaired)
        out["lod_basis"] = existing_lb.where(
            existing_lb.isin(LOD_BASIS_VALUES), derive_lod_basis(out)
        )

    for col in ("measurement_unit", "measurement_kind", "measurement_inequality"):
        if col not in out.columns:
            out[col] = pd.Series("", index=out.index, dtype="string")

    # Enforce #1203 schema invariants: no leaked PDB crystallization conditions,
    # singular raw_measurement_unit, and nullable Arrow boolean dtype across all partitions.
    assert_no_structural_conditions_in_assay_projection(out, table_name=pathway)
    if "raw_measurement_units" in out.columns:
        out = coalesce_verified_alias_pair(
            out,
            "raw_measurement_unit",
            "raw_measurement_units",
            strict=True,
            drop_alias=True,
        )
    for bool_col in sorted(NULLABLE_BOOLEAN_TRAINING_COLUMNS):
        if bool_col in out.columns:
            out[bool_col] = coerce_nullable_boolean_series(out[bool_col])
        else:
            out[bool_col] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    return out


def _harmonize_processing_assays_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize processing_assays onto unified v2 fact & quantitative column names (#1203)."""
    out = project_native_quantitative_frame(df, "processing_assays", strict=True)
    if "organism_name" in out.columns or "processing_species" in out.columns:
        out = coalesce_verified_alias_pair(
            out,
            "processing_species",
            "organism_name",
            strict=True,
            drop_alias=True,
        )
    else:
        out["processing_species"] = pd.Series("", index=out.index, dtype="string")
    out["study_id"] = _canonical_fact_study_id(out)
    for col, dtype in (
        ("mhc_allele_set", "string"),
        ("measurement_unit", "string"),
        ("measurement_kind", "string"),
        ("measurement_raw", "string"),
        ("measurement_inequality", "string"),
        ("value_status", "string"),
    ):
        if col not in out.columns:
            out[col] = pd.Series("", index=out.index, dtype=dtype)
    if "measurement_value" not in out.columns:
        out["measurement_value"] = pd.Series(np.nan, index=out.index, dtype="float64")
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])
    out["lod_basis"] = derive_lod_basis(out)

    # Normalize pre-v203 Bashirova 2020 (+tpn/-tpn) MFI ratio label from inverted
    # "tapasin_independence_score" to "tapasin_dependence_score" without altering values (#1560).
    if "dataset_id" in out.columns:
        is_bashirova = (
            out["dataset_id"].astype("string").fillna("").eq("bashirova_2020_tapasin_dependence")
        )
        if is_bashirova.any():
            for col in ("measurement_kind", "endpoint"):
                if col in out.columns:
                    col_s = out[col].astype("string").fillna("")
                    fix_mask = is_bashirova & col_s.eq("tapasin_independence_score")
                    if fix_mask.any():
                        out[col] = col_s.mask(fix_mask, "tapasin_dependence_score")

    # Backfill canonical nullable coreceptor and receptor_gene on NK/KIR/LILRB rows (#1616).
    from .species_contexts import attach_canonical_coreceptor_columns

    attach_canonical_coreceptor_columns(out)
    return out


def _harmonize_quantitative_ms_frame(
    df: pd.DataFrame,
    samples_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Harmonize quantitative_ms onto unified v2 fact & quantitative column names."""
    out = df.copy(deep=False)
    # Ensure #1154 shotgun MS intensity & linkage columns exist even on pre-v4 inputs.
    had_qlevel = "quantification_level" in out.columns
    for col in ("ms_sample_id", "quantification_level"):
        if col not in out.columns:
            out[col] = pd.Series("", index=out.index, dtype="string")
    for col in ("is_imputed", "is_match_between_runs"):
        if col not in out.columns:
            out[col] = pd.Series(pd.NA, index=out.index, dtype="boolean")
        else:
            out[col] = quantitative_ms._coerce_nullable_bool_series(out[col])
    # Reconcile nullable is_match_between_runs consistently from ms_id_evidence (#1295).
    quantitative_ms.project_match_between_runs_flag(out)
    if "n_supporting_psms" not in out.columns:
        out["n_supporting_psms"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    else:
        out["n_supporting_psms"] = pd.to_numeric(out["n_supporting_psms"], errors="coerce").astype(
            "Int64"
        )
    for col in ("identification_qvalue", "retention_time_min", "ion_mobility_inv_k0"):
        if col not in out.columns:
            out[col] = pd.Series(np.nan, index=out.index, dtype="float64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if not had_qlevel and "dataset_id" in out.columns:
        added_temp_cols: list[str] = []
        for req_col in (
            "measured_pool",
            "peptide",
            "precursor_charge",
            "value_status",
            "quantity_kind",
        ):
            if req_col not in out.columns:
                out[req_col] = pd.Series("", index=out.index, dtype="string")
                added_temp_cols.append(req_col)
        if "quantitative_value" not in out.columns:
            out["quantitative_value"] = pd.Series(np.nan, index=out.index, dtype="float64")
            added_temp_cols.append("quantitative_value")
        quantitative_ms._apply_shotgun_metadata_defaults(out)
        if added_temp_cols:
            out = out.drop(columns=added_temp_cols)
    else:
        ql = out["quantification_level"].astype("string").fillna("").str.strip()
        ql = ql.where(ql.ne(""), "unknown")
        out["quantification_level"] = ql

    if samples_df is not None and not samples_df.empty:
        out["ms_sample_id"] = quantitative_ms.resolve_quantitative_ms_sample_links(out, samples_df)

    # Ensure #1272 MS covariates & #1183 deconvolution columns exist even on pre-v5 inputs.
    quantitative_ms._apply_v5_ms_covariate_defaults(out)
    if samples_df is not None and not samples_df.empty:
        out = quantitative_ms.backfill_quantitative_ms_sample_covariates(out, samples_df)
    quantitative_ms._apply_deconvolution_metadata_defaults(out)

    # Ensure #1712 standardized PTM + ProForma 2.0 columns exist even on pre-v7 inputs.
    if (
        "peptide_modifications" not in out.columns
        or "peptide_proforma" not in out.columns
        or "has_ptm" not in out.columns
    ):
        quantitative_ms._apply_standardized_ptm_columns(out)
    else:
        if "peptide_modification_sites" in out.columns:
            out = out.drop(columns=["peptide_modification_sites"])
        out["has_ptm"] = quantitative_ms._coerce_nullable_bool_series(out["has_ptm"])

    out = project_native_quantitative_frame(out, "quantitative_ms", strict=True)
    if "arm_id" in out.columns and "condition_id" in out.columns:
        out = coalesce_verified_alias_pair(
            out, "arm_id", "condition_id", strict=True, drop_alias=False
        )
    if "control_arm_id" in out.columns and "control_condition_id" in out.columns:
        out = coalesce_verified_alias_pair(
            out, "control_arm_id", "control_condition_id", strict=True, drop_alias=False
        )
    out["study_id"] = _canonical_fact_study_id(out)
    for col in (
        "mhc_allele_set",
        "measurement_unit",
        "measurement_kind",
        "measurement_raw",
        "value_status",
    ):
        if col not in out.columns:
            out[col] = pd.Series("", index=out.index, dtype="string")
    if "measurement_value" not in out.columns:
        out["measurement_value"] = pd.Series(np.nan, index=out.index, dtype="float64")
    if "measurement_inequality" not in out.columns:
        vs = out["value_status"].astype("string").fillna("")
        ineq_arr = np.where(
            vs.isin({"observed", "zero_reported"}).to_numpy(dtype=bool),
            "=",
            np.where(vs.isin({"below_lod", "below_lloq"}).to_numpy(dtype=bool), "<", ""),
        )
        out["measurement_inequality"] = pd.Series(ineq_arr, index=out.index, dtype="string")
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])
    out["lod_basis"] = derive_lod_basis(out)
    return out


def _harmonize_tcell_immunogenicity_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Attach unified training-corpus fact columns to a T-cell immunogenicity chunk (#1711)."""
    out = df.copy()
    if "pmid" not in out.columns:
        ref_pmid = (
            out["reference_pmid"]
            if "reference_pmid" in out.columns
            else pd.Series("", index=out.index, dtype="string")
        )
        out["pmid"] = pd.to_numeric(ref_pmid, errors="coerce").astype("Int64")
    else:
        out["pmid"] = pd.to_numeric(out["pmid"], errors="coerce").astype("Int64")

    if "mhc_class" not in out.columns:
        raw_cls = (
            out["reported_mhc_class"].astype("string").fillna("")
            if "reported_mhc_class" in out.columns
            else pd.Series("", index=out.index, dtype="string")
        )
        out["mhc_class"] = pd.Series(
            [normalize_mhc_class_token(v) for v in raw_cls.tolist()],
            index=out.index,
            dtype="string",
        )
    if "mhc_species" not in out.columns:
        out["mhc_species"] = pd.Series("", index=out.index, dtype="string")
    if "mhc_allele_set" not in out.columns:
        out["mhc_allele_set"] = pd.Series("", index=out.index, dtype="string")
    out["mhc_allele_set"] = canonicalize_mhc_allele_set_series(out["mhc_allele_set"])

    # Canonical study_id: pmid:<N> when numeric PMID is known, else study_group_id/source_reference_id.
    pmid_vals = out["pmid"].tolist()
    sg_vals = (
        out["study_group_id"].astype("string").fillna("").str.strip().tolist()
        if "study_group_id" in out.columns
        else [""] * len(out)
    )
    ds_vals = (
        out["source_dataset"].astype("string").fillna("").str.strip().tolist()
        if "source_dataset" in out.columns
        else ["tcell"] * len(out)
    )
    study_ids: list[str] = []
    for pv, sg, ds in zip(pmid_vals, sg_vals, ds_vals, strict=False):
        if pv is not None and not pd.isna(pv):
            study_ids.append(f"pmid:{int(pv)}")
        elif sg:
            study_ids.append(sg)
        else:
            study_ids.append(f"dataset:{ds or 'tcell_immunogenicity'}")
    out["study_id"] = pd.Series(study_ids, index=out.index, dtype="string")

    # Biologically honest stage isolation for cellular T-cell immunogenicity tracks.
    fam_vals = (
        out["assay_family"].astype("string").fillna("").str.strip().tolist()
        if "assay_family" in out.columns
        else [""] * len(out)
    )
    deliv_vals = (
        out["antigen_delivery"].astype("string").fillna("").str.strip().tolist()
        if "antigen_delivery" in out.columns
        else [""] * len(out)
    )
    cls_vals = out["mhc_class"].astype("string").fillna("").str.strip().tolist()
    pways: list[str] = []
    incs: list[str] = []
    excs: list[str] = []
    for fam, deliv, cls in zip(fam_vals, deliv_vals, cls_vals, strict=False):
        if fam == "pmhc_multimer" or deliv == "preformed_pmhc_multimer":
            pways.append("purified_mhc_binding")
            inc = ["mhc_binding"]
        elif deliv in {"endogenous", "whole_protein_or_organism"}:
            pways.append("endogenous_whole_cell")
            base_inc = _CLASS_II_DEFAULT_INCLUDED if cls == "II" else _CLASS_I_DEFAULT_INCLUDED
            inc = [s for s in base_inc if s != "ms_detection"]
        elif deliv == "exogenous_peptide":
            pways.append("cellular_mhc_binding")
            inc = ["mhc_binding"]
        else:
            pways.append("unknown")
            inc = []
        exc = sorted(PROCESSING_STAGE_VALUES - set(inc)) if inc else []
        incs.append(";".join(inc))
        excs.append(";".join(exc))
    out["processing_pathway"] = pd.Series(pways, index=out.index, dtype="string")
    out["included_processing_stages"] = pd.Series(incs, index=out.index, dtype="string")
    out["excluded_processing_stages"] = pd.Series(excs, index=out.index, dtype="string")
    out["active_machinery"] = pd.Series("", index=out.index, dtype="string")
    out["absent_machinery"] = pd.Series("", index=out.index, dtype="string")
    return out


def _render_readme(manifest: dict[str, Any]) -> str:
    lines = [
        "# Hitlist Multi-Modality Training Corpus",
        "",
        f"- **Schema version**: `{manifest['schema_version']}`",
        f"- **Software versions**: `hitlist=={manifest['software']['hitlist']}`, "
        f"`mhcgnomes=={manifest['software']['mhcgnomes']}`, "
        f"`mhcseqs=={manifest['software']['mhcseqs']}`",
        f"- **Source bundle generation**: `{manifest['source_bundle']['generation']}`",
        "- **MHC protein sequences**: deferred to `mhcseqs` (canonical allele/pair tokens in `alleles.parquet` resolve directly via `mhcseqs.load_catalog().get()`).",
        "",
        "## Files",
        "",
        "| File | Role | Rows | Columns | Size (MB) |",
        "|---|---|---:|---:|---:|",
    ]
    for name, info in manifest["files"].items():
        if not name.endswith(".parquet"):
            continue
        lines.append(
            f"| `{name}` | {info.get('role', '')} | {info.get('n_rows', 0):,} | "
            f"{info.get('n_columns', 0)} | {info['size_bytes'] / 1e6:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Join Keys",
            "",
            "- `ms_presentation.sample_id` → `samples.sample_id` (conditions, MS instrument/antibody/FDR, species context, RNA anchor).",
            "- `quantitative_ms.ms_sample_id` → `samples.sample_id` (canonical 1-to-1 MHC elution arm link when a quantitative cohort overlaps `ms_presentation.parquet`; empty for bulk proteomics / MAPP / unmatched arms; `#1154`).",
            "- `quantitative_ms.(dataset_id, run_id|sample_id, measured_pool, measurement_kind, measurement_unit, quantity_scale, quant_metric)` → `quantitative_ms_runs.(dataset_id, run_key, measured_pool, measurement_kind, measurement_unit, quantity_scale, quant_metric)` (per-run empirical LoD and p01-p99 intensity quantiles for scale-invariant Q3/Q4 deconvolution; `#1183`).",
            "- `(ms_presentation.peptide, samples.proteome_id)` → `peptide_mappings.(peptide, proteome_id)` (full multi-mapping protein/gene/flank lookup).",
            "- `(peptide_mappings.proteome_id, peptide_mappings.protein_id)` → `host_protein_sequences.(proteome_id, protein_id)` (reference protein sequence, `gene_id`, `gene_name`, and UniProt/HPA `subcellular_localization` + `primary_subcellular_localization`; `#1617`).",
            "- `sample_expression_links.sample_id` → `samples.sample_id` and `(sample_expression_links.line_key, sample_expression_links.expression_backend)` → `line_expression.(line_key, backend)` (compact FK bridge for sample-matched `(sample_id, gene_id) -> tpm` lookup via `hitlist.line_expression.query_sample_gene_tpm()`; `#1617`).",
            "- `(samples.line_key / quantitative_ms.line_key, gene_id)` → `line_expression.(line_key, gene_id)` (baseline RNA TPM).",
            "- `(samples.cell_line_name / quantitative_ms.cell_line_name, gene_name)` → `bulk_proteomics.(cell_line_name, gene_name)` (baseline shotgun protein/peptide abundance).",
            "- Every fact table (`ms_presentation`, `binding_affinity`, `pmhc_stability`, `processing_assays`, `quantitative_ms`) carries unified `study_id`, `pmid`, `peptide`, `mhc_class`, `mhc_species`, `mhc_allele_set`, `processing_pathway`, `included_processing_stages`, `excluded_processing_stages`, `active_machinery`, `absent_machinery`, and cross-modality zero-leakage `split_partition`.",
            "- Every quantitative fact table (`binding_affinity`, `pmhc_stability`, `processing_assays`, `quantitative_ms`) carries unified `measurement_value`, `measurement_unit`, `measurement_kind`, `measurement_raw`, `measurement_inequality`, `value_status`, and `lod_basis`.",
            "- `binding_affinity.parquet` and `pmhc_stability.parquet` carry guaranteed non-empty canonical `study_id` (`pmid:<int>` or `iedb_ref:<id>` fallback when `pmid` is null) and explicit `unit_qc_flag` / `unit_review_status` annotations (`unit_suspect_hours_as_minutes` on IEDB direct submissions `reference/1014192` and `reference/1014194`, preserved verbatim without conversion; `#1142`).",
            "",
        ]
    )
    return "\n".join(lines)


def _validate_split_fractions(
    split_fractions: Sequence[float],
) -> tuple[float, float, float]:
    """Validate (train, val, test) fractions; 0.0 explicitly disables a partition (#1651)."""
    msg = (
        "split_fractions must be 3 finite non-negative floats (train, val, test) "
        f"summing to 1.0 (0.0 disables a partition); got {split_fractions!r}"
    )
    if isinstance(split_fractions, (str, bytes)) or not isinstance(split_fractions, Sequence):
        raise ValueError(msg)
    if len(split_fractions) != 3:
        raise ValueError(msg)
    parsed: list[float] = []
    for f in split_fractions:
        if isinstance(f, bool):
            raise ValueError(msg)
        try:
            fv = float(f)
        except (TypeError, ValueError) as exc:
            raise ValueError(msg) from exc
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(msg)
        parsed.append(fv)
    if abs(sum(parsed) - 1.0) > 1e-6:
        raise ValueError(msg)
    return (parsed[0], parsed[1], parsed[2])


def _registered_download_path(dataset_key: str) -> Path | None:
    """Return an existing locally registered download path for *dataset_key*, or ``None``."""
    from .downloads import load_manifest

    try:
        manifest = load_manifest()
    except Exception:
        return None
    entry = (manifest.get("datasets") or {}).get(dataset_key)
    if not isinstance(entry, dict) or not entry.get("path"):
        return None
    path = Path(str(entry["path"]))
    return path if path.exists() else None


def _human_mapping_symbol_to_ensg(mappings_path: Path) -> dict[str, set[str]]:
    """Collect ``gene_name -> {ENSG...}`` pairs from human rows in ``peptide_mappings.parquet``."""
    if not mappings_path.exists():
        return {}
    avail = set(pq.read_schema(mappings_path).names)
    prot_col = (
        "proteome_id" if "proteome_id" in avail else ("proteome" if "proteome" in avail else None)
    )
    if prot_col is None or "gene_id" not in avail or "gene_name" not in avail:
        return {}
    mp = pd.read_parquet(mappings_path, columns=[prot_col, "gene_id", "gene_name"])
    if mp.empty:
        return {}
    sp = mp[prot_col].astype("string").fillna("").str.strip().str.casefold()
    hs = mp.loc[sp.isin({"homo sapiens", "human"})]
    if hs.empty:
        return {}
    gids = hs["gene_id"].astype("string").fillna("").str.strip().str.split(".", n=1).str[0]
    gnames = hs["gene_name"].astype("string").fillna("").str.strip()
    valid = gids.str.match(r"^ENSG[0-9]", na=False) & gnames.ne("")
    if not valid.any():
        return {}
    pairs = (
        pd.DataFrame({"gene_id": gids[valid], "gene_name": gnames[valid]})
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    out: dict[str, set[str]] = {}
    for gid_val, sym_val in pairs:
        out.setdefault(str(sym_val), set()).add(str(gid_val))
    return out


def export_training_corpus(
    output_dir: str | Path,
    *,
    species: str = "all",
    mhc_class: str | None = None,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
    include_processing_assays: bool = True,
    include_quantitative_ms: bool = True,
    include_tcell_immunogenicity: bool = True,
    include_mappings: bool = True,
    include_host_proteins: bool = True,
    include_expression: bool = True,
    include_bulk_proteomics: bool = True,
    allow_unpaired_class_ii_chains: bool = False,
    allow_mutant_mhc: bool = False,
    allow_modified_peptides: bool = True,
    exclude_potential_contaminants: bool = True,
    exclude_benchmark_partitions: Iterable[str] | None = None,
    bundle_dir: str | Path | None = None,
    processing_assays_file: str | Path | None = None,
    quantitative_ms_file: str | Path | None = None,
    tcell_immunogenicity_file: str | Path | None = None,
    hpa_subcellular_file: str | Path | None = None,
    uniprot_subcellular_file: str | Path | None = None,
) -> dict[str, Any]:
    """Export a coherent, SHA-256-verified multi-modality training corpus directory.

    ``split_fractions`` accepts 3 finite non-negative floats ``(train, val, test)``
    summing to ``1.0``; setting any partition weight to ``0.0`` leaves that
    partition inactive with zero assigned units or rows (#1651).
    """
    split_fractions = _validate_split_fractions(split_fractions)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    src_dir = (
        Path(bundle_dir)
        if bundle_dir is not None
        else dataset.dataset_path("observations.parquet").parent
    )
    obs_file = src_dir / "mhc_ligand_ms_observations.parquet"
    if not obs_file.exists():
        obs_file = src_dir / "observations.parquet"
    samples_file = src_dir / "samples.parquet"
    alleles_file = src_dir / "alleles.parquet"
    binding_file = src_dir / "binding.parquet"
    mappings_file = src_dir / "peptide_mappings.parquet"
    host_proteins_file = src_dir / "host_protein_sequences.parquet"
    expr_file = src_dir / "line_expression.parquet"
    bulk_file = src_dir / "bulk_proteomics.parquet"
    contributors_file = src_dir / "observation_contributors.parquet"
    obs_meta_file = src_dir / "observations_meta.json"
    excluded_bench_list = [
        str(p).strip() for p in (exclude_benchmark_partitions or ()) if str(p).strip()
    ]

    for req in (obs_file, samples_file, binding_file):
        if not req.exists():
            raise FileNotFoundError(f"Required bundle table missing: {req}")

    target_species = (
        normalize_species(species) if species and str(species).strip().casefold() != "all" else ""
    )
    target_class = normalize_mhc_class_token(mhc_class) if mhc_class else ""

    # 1. Load & enrich samples.parquet with unified stage-isolation columns + lineage IDs
    indexed_expression_pairs: frozenset[tuple[str, str]] | None = (
        _line_expression_profile_pairs(expr_file)
        if (include_expression and expr_file.exists())
        else None
    )
    from .bundle_tables import SAMPLE_KEY_COLUMNS
    from .mhc_genotypes import refresh_allele_pairing_status
    from .ms_targets import apply_ms_targets, refresh_target_samples

    excluded_ms_pmids = ms_excluded_pmids()
    obs_schema = pq.read_schema(obs_file)
    obs_avail = set(obs_schema.names)

    samples_df = refresh_target_samples(pd.read_parquet(samples_file), obs_file)
    if "sample_id" in samples_df.columns and "sample_id" in obs_avail:
        all_obs_sids = set(
            pd.read_parquet(obs_file, columns=["sample_id"])["sample_id"]
            .dropna()
            .astype("string")
            .unique()
            .tolist()
        )
        if all_obs_sids:
            pos_expr = positive_ms_dataset_expression(obs_schema, excluded_pmids=excluded_ms_pmids)
            pos_obs_sids = set(
                pd.read_parquet(obs_file, columns=["sample_id"], filters=pos_expr)["sample_id"]
                .dropna()
                .astype("string")
                .unique()
                .tolist()
            )
            non_ms_only_sids = all_obs_sids - pos_obs_sids
            if non_ms_only_sids:
                samples_df = samples_df[
                    ~samples_df["sample_id"].astype("string").isin(non_ms_only_sids)
                ].copy()
    clear_ambiguous_host_conditions(samples_df)
    scope_sample_captures(samples_df, observations=obs_file)
    refresh_allele_pairing_status(samples_df)
    if "expression_tier" in samples_df.columns:
        samples_df = coalesce_verified_alias_pair(
            samples_df,
            "expression_match_tier",
            "expression_tier",
            strict=True,
            drop_alias=True,
            numeric=True,
        )
    if "expression_parent_key" not in samples_df.columns:
        samples_df["expression_parent_key"] = pd.Series("", index=samples_df.index, dtype="string")
    samples_df = _refresh_curated_sample_context(samples_df, indexed_expression_pairs)
    if indexed_expression_pairs is not None:
        samples_df = _clear_unindexed_sample_expression_keys(samples_df, indexed_expression_pairs)
    if target_species and "mhc_species" in samples_df.columns:
        samples_df = samples_df[samples_df["mhc_species"].astype(str).eq(target_species)].copy()
    if target_class and "mhc_class" in samples_df.columns:
        samples_df = samples_df[samples_df["mhc_class"].astype(str).eq(target_class)].copy()

    stage_tuples = [
        derive_sample_processing_stages(
            cls,
            condition_knockout_genes=ko,
            condition_mhc_context=ctx,
            condition_drugs=drg,
            condition_background=bg,
            condition_transduction=tr,
        )
        for cls, ko, ctx, drg, bg, tr in zip(
            samples_df.get("mhc_class", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get(
                "condition_knockout_genes", pd.Series("", index=samples_df.index)
            ).tolist(),
            samples_df.get("condition_mhc_context", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get("condition_drugs", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get("condition_background", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get(
                "condition_transduction", pd.Series("", index=samples_df.index)
            ).tolist(),
            strict=False,
        )
    ]
    for idx_col, col_name in enumerate(UNIFIED_STAGE_COLUMNS):
        samples_df[col_name] = pd.Series(
            [t[idx_col] for t in stage_tuples], index=samples_df.index, dtype="string"
        )
    samples_df = lineage.attach_lineage(samples_df, copy=True)

    # 2. Load & qualify binding_affinity and pmhc_stability (single shared qualification pass, #63)
    binding_raw = pd.read_parquet(binding_file)
    binding_loaded, binding_bundle_info = model_training._load_source_frame(
        binding_raw, default_evidence_kind="binding"
    )
    del binding_raw
    binding_only = binding_loaded[
        binding_loaded["evidence_kind"].astype("string").eq("binding")
    ].reset_index(drop=True)
    del binding_loaded
    from .binding_sources import expand_stability_comparator_arms

    binding_only = expand_stability_comparator_arms(binding_only)
    qualified_binding = model_training.qualify_binding_measurements(binding_only)
    del binding_only

    aff_sel = model_training.prepare_affinity_training_data(
        qualified_binding,
        species=species,
        mhc_class=mhc_class,
        allow_unpaired_class_ii_chains=allow_unpaired_class_ii_chains,
        allow_mutant_mhc=allow_mutant_mhc,
        allow_modified_peptides=allow_modified_peptides,
        exclude_benchmark_partitions=excluded_bench_list or None,
        benchmark_contributors_path=contributors_file if contributors_file.exists() else None,
        prequalified=qualified_binding,
        prequalified_bundle_info=binding_bundle_info,
        include_excluded=False,
    )
    stab_sel = model_training.prepare_stability_training_data(
        qualified_binding,
        endpoints=model_training.KINETIC_STABILITY_ENDPOINTS,
        species=species,
        mhc_class=mhc_class,
        allow_unpaired_class_ii_chains=allow_unpaired_class_ii_chains,
        allow_mutant_mhc=allow_mutant_mhc,
        allow_modified_peptides=allow_modified_peptides,
        exclude_benchmark_partitions=excluded_bench_list or None,
        benchmark_contributors_path=contributors_file if contributors_file.exists() else None,
        prequalified=qualified_binding,
        prequalified_bundle_info=binding_bundle_info,
        include_excluded=False,
    )
    del qualified_binding
    aff_df = _harmonize_binding_like_frame(aff_sel.accepted, "purified_mhc_binding")
    stab_df = _harmonize_binding_like_frame(stab_sel.accepted, "purified_mhc_stability")

    # 3. Scan split keys from optional processing_assays & quantitative_ms (streaming, #63)
    pa_path = (
        Path(processing_assays_file)
        if processing_assays_file is not None
        else processing_assays.processing_assays_path()
    )
    has_pa = bool(include_processing_assays and pa_path.exists())
    qms_path = (
        Path(quantitative_ms_file)
        if quantitative_ms_file is not None
        else quantitative_ms.quantitative_ms_path()
    )
    has_qms = bool(include_quantitative_ms and qms_path.exists())
    if tcell_immunogenicity_file is not None:
        tcell_path = Path(tcell_immunogenicity_file)
    else:
        tcell_path = src_dir / "tcell_immunogenicity.parquet"
        if not tcell_path.exists() and bundle_dir is None:
            from .tcell_immunogenicity import tcell_immunogenicity_path

            tcell_path = tcell_immunogenicity_path()
    has_tcell = bool(include_tcell_immunogenicity and tcell_path.exists())

    def _collect_split_keys(
        frame: pd.DataFrame,
        fb_col: str,
        pmids_out: set[int],
        groups_out: set[str],
    ) -> None:
        if frame.empty:
            return
        if "pmid" in frame.columns:
            p_ser = pd.to_numeric(frame["pmid"], errors="coerce")
            pmids_out.update(int(x) for x in p_ser.dropna().unique())
            if fb_col in frame.columns:
                groups_out.update(
                    str(x).strip()
                    for x in frame.loc[p_ser.isna(), fb_col].dropna().unique()
                    if str(x).strip()
                )
        elif fb_col in frame.columns:
            groups_out.update(
                str(x).strip() for x in frame[fb_col].dropna().unique() if str(x).strip()
            )

    def _filter_pa_mask(frame: pd.DataFrame) -> pd.Series | None:
        mask: pd.Series | None = None
        if target_species:
            m = frame["mhc_species"].astype(str).eq(target_species) | frame["organism_name"].astype(
                str
            ).eq(target_species)
            mask = m if mask is None else (mask & m)
        if target_class:
            m = frame["mhc_class"].astype(str).isin([target_class, ""])
            mask = m if mask is None else (mask & m)
        return mask

    def _filter_qms_mask(frame: pd.DataFrame) -> pd.Series | None:
        mask: pd.Series | None = None
        if target_species:
            m = frame["mhc_species"].astype(str).eq(target_species) | frame["organism_name"].astype(
                str
            ).str.contains(target_species, na=False)
            mask = m if mask is None else (mask & m)
        if target_class:
            m = frame["mhc_class"].astype(str).isin([target_class, ""])
            mask = m if mask is None else (mask & m)
        return mask

    # 4. Joint cross-modality lineage-grouped holdout split assignment
    extra_pmids: set[int] = set()
    extra_groups: set[str] = set()
    _collect_split_keys(aff_df, "study_id", extra_pmids, extra_groups)
    _collect_split_keys(stab_df, "study_id", extra_pmids, extra_groups)

    if has_pa:
        pa_avail = set(pq.read_schema(pa_path).names)
        pa_key_cols = [
            c
            for c in ("pmid", "dataset_id", "mhc_species", "organism_name", "mhc_class")
            if c in pa_avail
        ]
        pa_keys_df = pd.read_parquet(pa_path, columns=pa_key_cols)
        pa_m = _filter_pa_mask(pa_keys_df)
        if pa_m is not None:
            pa_keys_df = pa_keys_df.loc[pa_m]
        _collect_split_keys(pa_keys_df, "dataset_id", extra_pmids, extra_groups)
        del pa_keys_df

    if has_qms:
        qms_avail = set(pq.read_schema(qms_path).names)
        qms_key_cols = [
            c
            for c in ("pmid", "dataset_id", "mhc_species", "organism_name", "mhc_class")
            if c in qms_avail
        ]
        qms_keys_df = pd.read_parquet(qms_path, columns=qms_key_cols)
        qms_m = _filter_qms_mask(qms_keys_df)
        if qms_m is not None:
            qms_keys_df = qms_keys_df.loc[qms_m]
        _collect_split_keys(qms_keys_df, "dataset_id", extra_pmids, extra_groups)
        del qms_keys_df

    def _filter_tcell_mask(frame: pd.DataFrame) -> pd.Series | None:
        mask: pd.Series | None = None
        if target_species:
            m_sp = (
                frame["mhc_species"].astype(str).eq(target_species)
                if "mhc_species" in frame.columns
                else pd.Series(False, index=frame.index)
            )
            h_sp = (
                frame["host_species"].astype(str).eq(target_species)
                if "host_species" in frame.columns
                else pd.Series(False, index=frame.index)
            )
            m = m_sp | h_sp
            mask = m if mask is None else (mask & m)
        if target_class:
            cls_col = "mhc_class" if "mhc_class" in frame.columns else "reported_mhc_class"
            if cls_col in frame.columns:
                norm_c = pd.Series(
                    [normalize_mhc_class_token(v) for v in frame[cls_col].astype(str).tolist()],
                    index=frame.index,
                )
                m = norm_c.isin([target_class, ""])
                mask = m if mask is None else (mask & m)
        return mask

    if has_tcell:
        tc_avail = set(pq.read_schema(tcell_path).names)
        tc_key_cols = [
            c
            for c in (
                "pmid",
                "reference_pmid",
                "study_group_id",
                "mhc_species",
                "host_species",
                "mhc_class",
                "reported_mhc_class",
            )
            if c in tc_avail
        ]
        tc_keys_df = pd.read_parquet(tcell_path, columns=tc_key_cols)
        tc_m = _filter_tcell_mask(tc_keys_df)
        if tc_m is not None:
            tc_keys_df = tc_keys_df.loc[tc_m]
        if "pmid" not in tc_keys_df.columns and "reference_pmid" in tc_keys_df.columns:
            tc_keys_df["pmid"] = pd.to_numeric(tc_keys_df["reference_pmid"], errors="coerce")
        _collect_split_keys(tc_keys_df, "study_group_id", extra_pmids, extra_groups)
        del tc_keys_df

    fractions = {
        "train": float(split_fractions[0]),
        "val": float(split_fractions[1]),
        "test": float(split_fractions[2]),
    }
    default_partition = max(
        (p for p, frac in fractions.items() if frac > 0.0),
        key=lambda p: fractions[p],
    )
    pair_map, pmid_map, group_map, split_audit_payload = _assign_joint_splits(
        samples_df,
        extra_pmids,
        extra_groups,
        fractions=fractions,
        seed=seed,
    )

    samples_df["split_partition"] = _map_split_for_frame(
        samples_df,
        pair_map=pair_map,
        pmid_map=pmid_map,
        group_map=group_map,
        default_partition=default_partition,
    )

    # 5. Stream-write fact tables & dimension sidecars one modality at a time (#63)
    files_manifest: dict[str, dict[str, Any]] = {}
    _NO_DICT_COLUMNS = frozenset(
        {
            "measurement_id",
            "provenance_id",
            "evidence_row_id",
            "source_record_id",
            "source_locator",
            "assay_iri",
            "peptide",
            "parent_protein_raw",
            "measurement_raw",
            "substrate_sequence",
            "sequence",
            "sequence_sha256",
        }
    )

    def _partition_counts(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        vc = frame["split_partition"].value_counts()
        return {p: int(vc.get(p, 0)) for p in fractions}

    def _write_table(filename: str, frame: pd.DataFrame, role: str) -> None:
        dest = out_path / filename
        dict_cols = [c for c in frame.columns if c not in _NO_DICT_COLUMNS]
        atomic_write_parquet(
            frame,
            dest,
            row_group_size=250_000,
            compression="zstd",
            compression_level=1,
            use_dictionary=dict_cols,
        )
        digest = _file_digest(dest)
        files_manifest[filename] = {
            "role": role,
            "n_rows": len(frame),
            "n_columns": len(frame.columns),
            "columns": list(frame.columns),
            **digest,
        }

    def _copy_parquet(
        filename: str,
        src: Path,
        role: str,
        *,
        column_renames: dict[str, str] | None = None,
    ) -> None:
        dest = out_path / filename
        src_names = pq.read_schema(src).names
        needs_rename = bool(
            column_renames
            and any(
                old in src_names and new not in src_names for old, new in column_renames.items()
            )
        )
        if needs_rename and column_renames:
            tbl = pq.read_table(src)
            new_names = [
                column_renames[c]
                if c in column_renames and column_renames[c] not in src_names
                else c
                for c in tbl.column_names
            ]
            tbl = standardize_arrow_table(tbl.rename_columns(new_names))
            partial = dest.with_suffix(dest.suffix + ".partial")
            pq.write_table(
                tbl,
                partial,
                row_group_size=250_000,
                compression="zstd",
                compression_level=1,
            )
            partial.replace(dest)
        else:
            shutil.copy2(src, dest)
        pf = pq.ParquetFile(dest)
        digest = _file_digest(dest)
        files_manifest[filename] = {
            "role": role,
            "n_rows": int(pf.metadata.num_rows),
            "n_columns": len(pf.schema_arrow.names),
            "columns": list(pf.schema_arrow.names),
            **digest,
        }

    def _stream_write_parquet(
        filename: str,
        src_path: Path,
        role: str,
        transform_fn,
        *,
        read_cols: list[str] | None = None,
    ) -> tuple[int, dict[str, int]]:
        dest = out_path / filename
        partial = dest.with_suffix(dest.suffix + ".partial")
        pf_in = pq.ParquetFile(src_path)
        writer: pq.ParquetWriter | None = None
        writer_schema: pa.Schema | None = None
        total_rows = 0
        out_cols: list[str] = []
        part_counts: Counter[str] = Counter()
        try:
            for rg in range(pf_in.num_row_groups):
                batch_df = pf_in.read_row_group(rg, columns=read_cols).to_pandas()
                batch_df = transform_fn(batch_df)
                if batch_df is None or batch_df.empty:
                    del batch_df
                    continue
                total_rows += len(batch_df)
                if "split_partition" in batch_df.columns:
                    for p_key, cnt in batch_df["split_partition"].value_counts().items():
                        part_counts[str(p_key)] += int(cnt)
                tbl = standardize_arrow_table(pa.Table.from_pandas(batch_df, preserve_index=False))
                del batch_df
                if writer is None:
                    # Make every field nullable so later batches with nulls cast cleanly.
                    writer_schema = pa.schema(
                        [pa.field(f.name, f.type, nullable=True) for f in tbl.schema],
                        metadata=tbl.schema.metadata,
                    )
                    if tbl.schema != writer_schema:
                        tbl = tbl.cast(writer_schema)
                    out_cols = list(writer_schema.names)
                    dict_cols = [c for c in out_cols if c not in _NO_DICT_COLUMNS]
                    writer = pq.ParquetWriter(
                        partial,
                        writer_schema,
                        compression="zstd",
                        compression_level=1,
                        use_dictionary=dict_cols,
                    )
                elif writer_schema is not None and tbl.schema != writer_schema:
                    tbl = tbl.select(writer_schema.names).cast(writer_schema)
                writer.write_table(tbl)
                del tbl
        finally:
            if writer is not None:
                writer.close()
        if total_rows > 0:
            partial.replace(dest)
            digest = _file_digest(dest)
            files_manifest[filename] = {
                "role": role,
                "n_rows": total_rows,
                "n_columns": len(out_cols),
                "columns": out_cols,
                **digest,
            }
            p_dict = {p: int(part_counts.get(p, 0)) for p in fractions}
        else:
            partial.unlink(missing_ok=True)
            p_dict = {}
        gc.collect()
        pa.default_memory_pool().release_unused()
        return total_rows, p_dict

    modality_partition_counts: dict[str, dict[str, int]] = {}
    allele_stats = AlleleStatsAccumulator()

    aff_df["split_partition"] = _map_split_for_frame(
        aff_df,
        pair_map=pair_map,
        pmid_map=pmid_map,
        group_map=group_map,
        fallback_group_col="study_id",
        default_partition=default_partition,
    )
    # Report benchmark contributor reuse separately from the biological lineage audit (#1625).
    split_audit_payload["benchmark_contributor_audit"] = (
        split_audit.audit_benchmark_contributor_splits(
            aff_df,
            contributors_path=contributors_file if contributors_file.exists() else None,
        )
    )
    allele_stats.update(aff_df, mode="binding")
    modality_partition_counts["binding_affinity"] = _partition_counts(aff_df)
    _write_table("binding_affinity.parquet", aff_df, "fact:molar_binding_affinity_nm")
    del aff_df

    stab_df["split_partition"] = _map_split_for_frame(
        stab_df,
        pair_map=pair_map,
        pmid_map=pmid_map,
        group_map=group_map,
        fallback_group_col="study_id",
        default_partition=default_partition,
    )
    allele_stats.update(stab_df, mode="stability")
    modality_partition_counts["pmhc_stability"] = _partition_counts(stab_df)
    _write_table("pmhc_stability.parquet", stab_df, "fact:pmhc_stability_and_kinetics")
    del stab_df
    gc.collect()
    pa.default_memory_pool().release_unused()

    if has_pa:

        def _transform_pa_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
            pa_m = _filter_pa_mask(chunk_df)
            if pa_m is not None:
                chunk_df = chunk_df.loc[pa_m].copy()
            if chunk_df.empty:
                return chunk_df
            chunk_df = _harmonize_processing_assays_frame(chunk_df)
            chunk_df["split_partition"] = _map_split_for_frame(
                chunk_df,
                pair_map=pair_map,
                pmid_map=pmid_map,
                group_map=group_map,
                fallback_group_col="dataset_id",
                default_partition=default_partition,
            )
            allele_stats.update(chunk_df, mode="processing_assays")
            return chunk_df

        _, modality_partition_counts["processing_assays"] = _stream_write_parquet(
            "processing_assays.parquet",
            pa_path,
            "fact:partial_pathway_processing_assays",
            _transform_pa_chunk,
        )
    else:
        modality_partition_counts["processing_assays"] = {}

    if has_qms:
        qms_run_stats = quantitative_ms.QuantitativeMsRunStatsAccumulator()

        def _transform_qms_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
            qms_m = _filter_qms_mask(chunk_df)
            if qms_m is not None:
                chunk_df = chunk_df.loc[qms_m].copy()
            if chunk_df.empty:
                return chunk_df
            chunk_df = _harmonize_quantitative_ms_frame(chunk_df, samples_df=samples_df)
            chunk_df = _enrich_quantitative_ms_expression_anchors(
                chunk_df,
                samples_df=samples_df,
                available_profiles=indexed_expression_pairs,
            )
            chunk_df["split_partition"] = _map_split_for_frame(
                chunk_df,
                pair_map=pair_map,
                pmid_map=pmid_map,
                group_map=group_map,
                fallback_group_col="dataset_id",
                default_partition=default_partition,
            )
            allele_stats.update(chunk_df, mode="quantitative_ms")
            qms_run_stats.update(chunk_df)
            return chunk_df

        _, modality_partition_counts["quantitative_ms"] = _stream_write_parquet(
            "quantitative_ms.parquet",
            qms_path,
            "fact:quantitative_perturbation_ms",
            _transform_qms_chunk,
        )
        qms_runs_df = qms_run_stats.to_frame()
        _write_table(
            "quantitative_ms_runs.parquet",
            qms_runs_df,
            "summary:quantitative_ms_run_lod_quantiles",
        )
        del qms_runs_df, qms_run_stats
    else:
        modality_partition_counts["quantitative_ms"] = {}

    if has_tcell:

        def _transform_tcell_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
            tc_m = _filter_tcell_mask(chunk_df)
            if tc_m is not None:
                chunk_df = chunk_df.loc[tc_m].copy()
            if chunk_df.empty:
                return chunk_df
            chunk_df = _harmonize_tcell_immunogenicity_frame(chunk_df)
            chunk_df["split_partition"] = _map_split_for_frame(
                chunk_df,
                pair_map=pair_map,
                pmid_map=pmid_map,
                group_map=group_map,
                fallback_group_col="study_group_id",
                default_partition=default_partition,
            )
            allele_stats.update(chunk_df, mode="other")
            return chunk_df

        _, modality_partition_counts["tcell_immunogenicity"] = _stream_write_parquet(
            "tcell_immunogenicity.parquet",
            tcell_path,
            "fact:tcell_immunogenicity_screens",
            _transform_tcell_chunk,
        )
    else:
        modality_partition_counts["tcell_immunogenicity"] = {}

    # 6. Stream-build & write lean ms_presentation.parquet from canonical MS observations + samples FK
    from .ms_predictions import CONFIDENCE_COLUMNS, CONFIDENCE_INPUTS, attach_ms_confidence

    ms_keep_cols = [
        "provenance_id",
        "sample_id",
        # A parent assay can have multiple explicit source memberships.
        # Preserve the discriminator used to regenerate evidence_row_id.
        "attributed_sample_label",
        "pmid",
        "source",
        "assay_iri",
        "reference_iri",
        "assay_method",
        "response_measured",
        *ASSAY_TYPE_COLUMNS,
        "assay_location_in_reference",
        "qualitative_measurement",
        "assay_modality",
        "assay_modality_source",
        "ms_outcome_status",
        "is_ms_observation",
        *MATERIAL_CONTEXT,
        "peptide",
        "peptide_modifications",
        "has_ptm",
        "ptm_category",
        "mhc_restriction",
        "mhc_allele_set",
        "mhc_allele_provenance",
        "host_mhc_types",
        "mhc_restriction_evidence_code",
        "mhc_restriction_evidence_iri",
        *CAPTURE_CONTEXT,
        "mhc_allele_set_size",
        "mhc_typing_resolution",
        "mhc_allele_set_completeness",
        "allele_pairing_status",
        "mhc_class",
        "mhc_class_reported",
        "mhc_class_source",
        "mhc_class_corrected",
        "mhc_species",
        "source_organism",
        "is_monoallelic",
        "is_predicted_restriction",
        "restriction_evidence",
        "ms_confidence_tier",
        *CONFIDENCE_COLUMNS,
        "is_potential_contaminant",
        "contaminant_basis",
        "is_non_peptide_ligand",
    ]
    obs_read_cols = [c for c in ms_keep_cols if c in obs_avail]
    identity_context = [
        c
        for c in dict.fromkeys((*SAMPLE_KEY_COLUMNS, *CONFIDENCE_INPUTS, *ASSAY_COLUMNS))
        if c in obs_avail and c not in obs_read_cols
    ]
    obs_read_cols.extend(identity_context)
    n_ms_input = 0
    ms_exclusion_counts: Counter[str] = Counter()

    # Pre-build tiny sample lookup + flank lookup indices once across all row groups (#63).
    sample_join_cols = [
        c
        for c in (
            "sample_id",
            "condition_id",
            "sample_attribution",
            "host_species",
            "is_chimeric_mhc_host",
            "proteome_id",
            *UNIFIED_STAGE_COLUMNS,
            "split_partition",
        )
        if c in samples_df.columns
    ]
    sample_lookup = (
        samples_df[sample_join_cols].drop_duplicates(subset=["sample_id"]).set_index("sample_id")
    )
    sid_idx = pd.Index(sample_lookup.index.astype("string"), dtype="string")
    sample_lookup_arrays: dict[str, np.ndarray] = {}
    for col in sample_lookup.columns:
        if col == "is_chimeric_mhc_host":
            sample_lookup_arrays[col] = sample_lookup[col].fillna(False).to_numpy(dtype=bool)
        elif col == "split_partition":
            sample_lookup_arrays[col] = (
                sample_lookup[col].astype("string").fillna(default_partition).to_numpy(dtype=object)
            )
        else:
            sample_lookup_arrays[col] = (
                sample_lookup[col].astype("string").fillna("").to_numpy(dtype=object)
            )

    flank_lookup_ready = False
    flank_has_rows = False
    pep_idx_fs: pd.Index | None = None
    prot_idx_fs: pd.Index | None = None
    fs_keys_sorted: np.ndarray | None = None
    fs_order: np.ndarray | None = None
    fs_str_arrays: dict[str, np.ndarray] = {}
    fs_nmap_vals: np.ndarray | None = None
    fs_npm_vals: np.ndarray | None = None
    fs_ngene_vals: np.ndarray | None = None
    fs_gstat_vals: np.ndarray | None = None
    fs_fstat_vals: np.ndarray | None = None
    if mappings_file.exists():
        flank_lookup_ready = True
        flank_summary = _primary_flank_summary(mappings_file)
        if not flank_summary.empty:
            flank_has_rows = True
            fs_peps = flank_summary["peptide"].astype("string").fillna("")
            fs_prots = flank_summary["proteome_id"].astype("string").fillna("")
            pep_idx_fs = pd.Index(fs_peps.unique(), dtype="string")
            prot_idx_fs = pd.Index(fs_prots.unique(), dtype="string")
            fs_pep_c = pep_idx_fs.get_indexer(pd.Index(fs_peps))
            fs_prot_c = prot_idx_fs.get_indexer(pd.Index(fs_prots))
            fs_keys = (fs_prot_c.astype(np.uint64) << np.uint64(32)) | fs_pep_c.astype(np.uint64)
            fs_order = np.argsort(fs_keys)
            fs_keys_sorted = fs_keys[fs_order]
            for col in (
                "protein_id",
                "gene_id",
                "gene_name",
                "transcript_id",
                "n_flank",
                "c_flank",
            ):
                fs_str_arrays[col] = (
                    flank_summary[col].astype("string").fillna("").to_numpy(dtype=object)
                )
            fs_nmap_vals = flank_summary["n_mappings"].fillna(0).to_numpy(dtype=np.int32)
            fs_npm_vals = flank_summary["n_protein_mappings"].fillna(0).to_numpy(dtype=np.int32)
            fs_ngene_vals = flank_summary["n_genes_mapped"].fillna(0).to_numpy(dtype=np.int32)
            fs_gstat_vals = (
                flank_summary["gene_mapping_status"]
                .astype("string")
                .fillna("unmapped_gene")
                .to_numpy(dtype=object)
            )
            fs_fstat_vals = (
                flank_summary["flank_status"]
                .astype("string")
                .fillna("unmapped")
                .to_numpy(dtype=object)
            )
        del flank_summary

    def _transform_ms_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
        nonlocal n_ms_input
        n_ms_input += len(chunk_df)
        if "reported_mhc_name_raw" not in chunk_df and "mhc_restriction" in chunk_df:
            chunk_df["reported_mhc_name_raw"] = pd.Series(
                pd.NA, index=chunk_df.index, dtype="string"
            )
        assay_ann = annotate_assays(chunk_df.reindex(columns=ASSAY_COLUMNS))
        assay_reasons = ms_exclusion_reasons(assay_ann)
        for col in ("assay_modality", "assay_modality_source", "ms_outcome_status"):
            chunk_df[col] = assay_ann[col].astype("string")
        chunk_df["is_ms_observation"] = assay_ann["is_ms_observation"].astype(bool)
        apply_ms_targets(chunk_df)
        attach_ms_confidence(chunk_df)
        chunk_df = chunk_df.drop(columns=identity_context)
        keep_mask = pd.Series(True, index=chunk_df.index)
        not_ms = ~assay_ann["is_ms_observation"].to_numpy(dtype=bool)
        if not_ms.any():
            for reason, count in assay_reasons.loc[not_ms].value_counts().items():
                if reason:
                    ms_exclusion_counts[str(reason)] += int(count)
            keep_mask &= ~pd.Series(not_ms, index=chunk_df.index)
        if excluded_ms_pmids and "pmid" in chunk_df.columns:
            bad_pmid = pd.to_numeric(chunk_df["pmid"], errors="coerce").isin(excluded_ms_pmids)
            n_bad_pmid = int((keep_mask & bad_pmid).sum())
            if n_bad_pmid:
                ms_exclusion_counts["excluded_ms_pmid"] += n_bad_pmid
                keep_mask &= ~bad_pmid
        non_peptide, discontinuous = peptide_exclusions(chunk_df)
        for reason, bad in (
            ("discontinuous_peptide", discontinuous),
            ("non_peptide_ligand", non_peptide),
        ):
            ms_exclusion_counts[reason] += int((keep_mask & bad).sum())
            keep_mask &= ~bad
        if exclude_potential_contaminants and "is_potential_contaminant" in chunk_df.columns:
            bad = chunk_df["is_potential_contaminant"].fillna(False).astype(bool)
            ms_exclusion_counts["potential_contaminant"] += int((keep_mask & bad).sum())
            keep_mask &= ~bad
        if not allow_modified_peptides and "has_ptm" in chunk_df.columns:
            bad = chunk_df["has_ptm"].fillna(False).astype(bool)
            ms_exclusion_counts["modified_peptide_excluded"] += int((keep_mask & bad).sum())
            keep_mask &= ~bad
        if target_species and "mhc_species" in chunk_df.columns:
            bad = ~chunk_df["mhc_species"].astype(str).eq(target_species)
            ms_exclusion_counts["species_filtered"] += int((keep_mask & bad).sum())
            keep_mask &= ~bad
        if target_class and "mhc_class" in chunk_df.columns:
            bad = ~chunk_df["mhc_class"].astype(str).eq(target_class)
            ms_exclusion_counts["mhc_class_filtered"] += int((keep_mask & bad).sum())
            keep_mask &= ~bad

        keep_cols_out = [c for c in chunk_df.columns if c != "is_non_peptide_ligand"]
        ms_chunk = chunk_df.loc[keep_mask, keep_cols_out].copy()
        if ms_chunk.empty:
            return ms_chunk

        s_pos = sid_idx.get_indexer(pd.Index(ms_chunk["sample_id"].astype("string")))
        s_found = s_pos >= 0
        s_safe = np.where(s_found, s_pos, 0)
        for col, col_arr in sample_lookup_arrays.items():
            if col == "split_partition":
                ms_chunk[col] = pd.Series(
                    np.where(s_found, col_arr[s_safe], default_partition),
                    index=ms_chunk.index,
                    dtype="string",
                )
            elif col == "is_chimeric_mhc_host":
                ms_chunk[col] = pd.Series(
                    np.where(s_found, col_arr[s_safe], False),
                    index=ms_chunk.index,
                    dtype=bool,
                )
            else:
                ms_chunk[col] = pd.Series(
                    np.where(s_found, col_arr[s_safe], ""),
                    index=ms_chunk.index,
                    dtype="string",
                )

        if flank_lookup_ready:
            ms_chunk["peptide"] = ms_chunk["peptide"].astype("string")
            ms_chunk["proteome_id"] = ms_chunk["proteome_id"].astype("string").fillna("")
            if not flank_has_rows:
                for col in (
                    "protein_id",
                    "gene_id",
                    "gene_name",
                    "transcript_id",
                    "n_flank",
                    "c_flank",
                ):
                    ms_chunk[col] = pd.Series("", index=ms_chunk.index, dtype="string")
                ms_chunk["n_mappings"] = pd.Series(0, index=ms_chunk.index, dtype="int32")
                ms_chunk["n_protein_mappings"] = pd.Series(0, index=ms_chunk.index, dtype="int32")
                ms_chunk["n_genes_mapped"] = pd.Series(0, index=ms_chunk.index, dtype="int32")
                ms_chunk["gene_mapping_status"] = pd.Series(
                    "unmapped_gene", index=ms_chunk.index, dtype="string"
                )
                ms_chunk["flank_status"] = pd.Series(
                    "unmapped", index=ms_chunk.index, dtype="string"
                )
            else:
                assert pep_idx_fs is not None and prot_idx_fs is not None
                assert fs_keys_sorted is not None and fs_order is not None
                assert fs_nmap_vals is not None and fs_npm_vals is not None
                assert (
                    fs_ngene_vals is not None
                    and fs_gstat_vals is not None
                    and fs_fstat_vals is not None
                )
                ms_pep_c = pep_idx_fs.get_indexer(pd.Index(ms_chunk["peptide"]))
                ms_prot_c = prot_idx_fs.get_indexer(pd.Index(ms_chunk["proteome_id"]))
                both_known = (ms_pep_c >= 0) & (ms_prot_c >= 0)
                ms_keys = np.where(
                    both_known,
                    (np.maximum(ms_prot_c, 0).astype(np.uint64) << np.uint64(32))
                    | np.maximum(ms_pep_c, 0).astype(np.uint64),
                    np.uint64(0),
                )
                pos_in_fs = np.searchsorted(fs_keys_sorted, ms_keys)
                in_bounds = both_known & (pos_in_fs < len(fs_keys_sorted))
                safe_pos = np.where(in_bounds, pos_in_fs, 0)
                matched = in_bounds & (fs_keys_sorted[safe_pos] == ms_keys)
                src_row = fs_order[safe_pos]
                for col, cvals in fs_str_arrays.items():
                    ms_chunk[col] = pd.Series(
                        np.where(matched, cvals[src_row], ""),
                        index=ms_chunk.index,
                        dtype="string",
                    )
                ms_chunk["n_mappings"] = pd.Series(
                    np.where(matched, fs_nmap_vals[src_row], np.int32(0)),
                    index=ms_chunk.index,
                    dtype="int32",
                )
                ms_chunk["n_protein_mappings"] = pd.Series(
                    np.where(matched, fs_npm_vals[src_row], np.int32(0)),
                    index=ms_chunk.index,
                    dtype="int32",
                )
                ms_chunk["n_genes_mapped"] = pd.Series(
                    np.where(matched, fs_ngene_vals[src_row], np.int32(0)),
                    index=ms_chunk.index,
                    dtype="int32",
                )
                ms_chunk["gene_mapping_status"] = pd.Series(
                    np.where(matched, fs_gstat_vals[src_row], "unmapped_gene"),
                    index=ms_chunk.index,
                    dtype="string",
                )
                ms_chunk["flank_status"] = pd.Series(
                    np.where(matched, fs_fstat_vals[src_row], "unmapped"),
                    index=ms_chunk.index,
                    dtype="string",
                )

        ms_chunk["study_id"] = _canonical_fact_study_id(ms_chunk)
        if "mhc_allele_set" not in ms_chunk.columns:
            ms_chunk["mhc_allele_set"] = (
                ms_chunk["mhc_restriction"].astype("string").fillna("")
                if "mhc_restriction" in ms_chunk.columns
                else pd.Series("", index=ms_chunk.index, dtype="string")
            )
        ms_chunk["mhc_allele_set"] = canonicalize_mhc_allele_set_series(ms_chunk["mhc_allele_set"])
        restore_ms_restrictions(ms_chunk)
        attach_ms_captures(ms_chunk, streaming=True)
        ms_chunk = ms_chunk.drop(columns=list(CAPTURE_CONTEXT), errors="ignore")
        refresh_allele_pairing_status(ms_chunk)
        allele_stats.update(ms_chunk, mode="ms")
        return ms_chunk

    n_ms_accepted, modality_partition_counts["ms_presentation"] = _stream_write_parquet(
        "ms_presentation.parquet",
        obs_file,
        "fact:ms_elution_presentation",
        _transform_ms_chunk,
        read_cols=obs_read_cols,
    )
    if n_ms_accepted == 0:
        empty_ms = _transform_ms_chunk(pd.read_parquet(obs_file, columns=obs_read_cols).iloc[:0])
        for col in (*UNIFIED_FACT_COLUMNS,):
            if col not in empty_ms.columns:
                empty_ms[col] = pd.Series([], dtype="string")
        _write_table("ms_presentation.parquet", empty_ms, "fact:ms_elution_presentation")
        modality_partition_counts["ms_presentation"] = dict.fromkeys(fractions, 0)
    fs_str_arrays.clear()
    fs_keys_sorted = None
    fs_order = None
    fs_npm_vals = None
    fs_fstat_vals = None
    gc.collect()
    pa.default_memory_pool().release_unused()

    _write_table("samples.parquet", samples_df, "dimension:ms_samples_and_conditions")

    base_alleles_df = pd.read_parquet(alleles_file) if alleles_file.exists() else None
    alleles_df = allele_stats.to_dataframe(
        base_alleles=base_alleles_df,
        preserve_unseen_base=not (target_species or target_class),
    )
    _write_table("alleles.parquet", alleles_df, "dimension:reference_alleles_mhcseqs_key")
    del base_alleles_df, alleles_df
    if include_mappings and mappings_file.exists():
        _copy_parquet(
            "peptide_mappings.parquet",
            mappings_file,
            "dimension:peptide_protein_flank_mappings",
            column_renames={"proteome": "proteome_id"},
        )
    if include_host_proteins and host_proteins_file.exists():
        hpa_subcell_path = (
            Path(hpa_subcellular_file)
            if hpa_subcellular_file is not None
            else _registered_download_path("hpa_subcellular_location")
        )
        uniprot_subcell_path = (
            Path(uniprot_subcellular_file)
            if uniprot_subcellular_file is not None
            else _registered_download_path("uniprot_human_subcellular")
        )
        host_proteins_df = annotate_host_protein_subcellular_localization(
            pd.read_parquet(host_proteins_file),
            peptide_mappings=mappings_file if mappings_file.exists() else None,
            hpa_path=hpa_subcell_path,
            uniprot_path=uniprot_subcell_path,
        )
        _write_table(
            "host_protein_sequences.parquet",
            host_proteins_df,
            "dimension:source_protein_sequences_and_subcellular_localization",
        )
        del host_proteins_df
    if include_expression and expr_file.exists():
        expr_avail = set(pq.read_schema(expr_file).names)
        needs_gene_id_backfill = False
        sym_to_ensg: dict[str, str] = {}
        if "gene_id" in expr_avail and "gene_name" in expr_avail:
            check_cols = [c for c in ("gene_id", "gene_name", "species") if c in expr_avail]
            expr_id_scan = pd.read_parquet(expr_file, columns=check_cols)
            raw_gids = expr_id_scan["gene_id"].astype("string").fillna("").str.strip()
            nullish_gids = raw_gids.str.casefold().isin({"", "nan", "none", "<na>", "null"})
            raw_gnames = expr_id_scan["gene_name"].astype("string").fillna("").str.strip()
            if "species" in expr_id_scan.columns:
                sp_scan = (
                    expr_id_scan["species"].astype("string").fillna("").str.strip().str.casefold()
                )
                human_scan = sp_scan.isin({"", "homo sapiens", "human"})
            else:
                human_scan = pd.Series(True, index=expr_id_scan.index, dtype=bool)
            if bool((human_scan & nullish_gids & raw_gnames.ne("")).any()) or bool(
                raw_gids.str.casefold().isin({"nan", "none", "<na>", "null"}).any()
            ):
                extra_map = _human_mapping_symbol_to_ensg(mappings_file)
                sym_to_ensg = _unambiguous_symbol_to_ensg_map(
                    expr_id_scan, extra_symbol_to_gene_ids=extra_map
                )
                needs_gene_id_backfill = True
            del expr_id_scan

        if needs_gene_id_backfill:

            def _transform_expr_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
                return backfill_line_expression_gene_ids(
                    chunk_df,
                    symbol_to_ensg=sym_to_ensg,
                )

            _stream_write_parquet(
                "line_expression.parquet",
                expr_file,
                "dimension:baseline_rna_expression_tpm",
                _transform_expr_chunk,
            )
        else:
            _copy_parquet(
                "line_expression.parquet",
                expr_file,
                "dimension:baseline_rna_expression_tpm",
            )
        exported_expr_path = out_path / "line_expression.parquet"
        sample_expr_links_df = build_sample_expression_links(samples_df, exported_expr_path)
        _write_table(
            "sample_expression_links.parquet",
            sample_expr_links_df,
            "dimension:sample_to_expression_profile_links",
        )
        del sample_expr_links_df
    if include_bulk_proteomics and bulk_file.exists():
        _copy_parquet(
            "bulk_proteomics.parquet",
            bulk_file,
            "dimension:baseline_bulk_proteomics",
            column_renames={"gene_symbol": "gene_name"},
        )

    # 7. Write split_audit.json, exclusion_summary.json, manifest.json, README.md
    split_audit_payload["n_rows_by_modality_and_partition"] = {
        "ms_presentation": modality_partition_counts["ms_presentation"],
        "binding_affinity": modality_partition_counts["binding_affinity"],
        "pmhc_stability": modality_partition_counts["pmhc_stability"],
        "processing_assays": modality_partition_counts["processing_assays"],
        "quantitative_ms": modality_partition_counts["quantitative_ms"],
        **(
            {"tcell_immunogenicity": modality_partition_counts["tcell_immunogenicity"]}
            if modality_partition_counts.get("tcell_immunogenicity")
            else {}
        ),
    }

    split_path = out_path / "split_audit.json"
    split_path.write_text(json.dumps(split_audit_payload, indent=2, default=str) + "\n")
    files_manifest["split_audit.json"] = {
        "role": "audit:cross_modality_holdout_splits",
        **_file_digest(split_path),
    }

    excl_payload = {
        "ms_presentation": {
            "n_input_rows": n_ms_input,
            "n_accepted_rows": n_ms_accepted,
            "n_excluded_rows": n_ms_input - n_ms_accepted,
            "exclusion_reasons": dict(sorted(ms_exclusion_counts.items())),
        },
        "binding_affinity": aff_sel.summary,
        "pmhc_stability": stab_sel.summary,
    }
    excl_path = out_path / "exclusion_summary.json"
    excl_path.write_text(json.dumps(excl_payload, indent=2, default=str) + "\n")
    files_manifest["exclusion_summary.json"] = {
        "role": "audit:row_conservation_exclusions",
        **_file_digest(excl_path),
    }

    source_bundle_info: dict[str, Any] = {"generation": src_dir.name}
    if obs_meta_file.exists():
        source_bundle_info["observations_meta_sha256"] = _file_digest(obs_meta_file)["sha256"]

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "software": {
            "hitlist": _pkg_version("hitlist"),
            "mhcgnomes": _pkg_version("mhcgnomes"),
            "mhcseqs": _pkg_version("mhcseqs"),
        },
        "options": {
            "species": species,
            "mhc_class": mhc_class,
            "split_fractions": list(split_fractions),
            "seed": seed,
            "allow_unpaired_class_ii_chains": allow_unpaired_class_ii_chains,
            "allow_modified_peptides": allow_modified_peptides,
            "exclude_potential_contaminants": exclude_potential_contaminants,
            **(
                {"exclude_benchmark_partitions": excluded_bench_list} if excluded_bench_list else {}
            ),
        },
        "source_bundle": source_bundle_info,
        "sequence_authority": "mhcseqs",
        "files": files_manifest,
    }

    readme_path = out_path / "README.md"
    readme_path.write_text(_render_readme(manifest))
    manifest["files"]["README.md"] = {"role": "docs:data_dictionary", **_file_digest(readme_path)}

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_training_corpus(corpus_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 integrity, schemas, foreign keys, stage vocabulary, and split isolation."""
    root = Path(corpus_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Training corpus manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported training corpus schema_version: {manifest.get('schema_version')}"
        )

    for filename, info in manifest["files"].items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing corpus file: {path}")
        actual = _file_digest(path)
        if actual["sha256"] != info["sha256"] or actual["size_bytes"] != info["size_bytes"]:
            raise ValueError(
                f"Digest mismatch for {filename}: expected {info['sha256']}, got {actual['sha256']}"
            )
        if filename.endswith(".parquet"):
            pf = pq.ParquetFile(path)
            if pf.metadata.num_rows != info["n_rows"]:
                raise ValueError(
                    f"Row count mismatch for {filename}: {pf.metadata.num_rows} != {info['n_rows']}"
                )
            if list(pf.schema_arrow.names) != info["columns"]:
                raise ValueError(f"Column schema mismatch for {filename}")

    # Verify unified fact columns, quantitative columns, non-empty study_id, stage vocabulary,
    # active split partitions, and clean canonical mhc_allele_set tokens across all 5 fact tables.
    raw_split_fracs = (manifest.get("options") or {}).get("split_fractions")
    active_split_partitions: set[str] | None = None
    if isinstance(raw_split_fracs, list) and len(raw_split_fracs) == 3:
        active_split_partitions = {
            name
            for name, frac in zip(("train", "val", "test"), raw_split_fracs, strict=True)
            if float(frac) > 0.0
        }
    fact_allele_tokens_by_table: dict[str, set[str]] = {}
    for fact in ALL_FACT_TABLES:
        if fact not in manifest["files"]:
            continue
        cols = set(manifest["files"][fact]["columns"])
        missing = [c for c in UNIFIED_FACT_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"{fact} missing unified training columns: {missing}")
        if fact in QUANTITATIVE_FACT_TABLES:
            q_missing = [c for c in UNIFIED_QUANTITATIVE_COLUMNS if c not in cols]
            if q_missing:
                raise ValueError(f"{fact} missing unified quantitative columns: {q_missing}")
        fact_check = pd.read_parquet(
            root / fact,
            columns=["study_id", "processing_pathway", "mhc_allele_set", "split_partition"],
        )
        if active_split_partitions is not None and not fact_check.empty:
            seen_parts = set(fact_check["split_partition"].dropna().astype(str).unique())
            disallowed_parts = seen_parts - active_split_partitions
            if disallowed_parts:
                raise ValueError(
                    f"{fact} assigned rows to inactive or unknown split_partition(s): "
                    f"{sorted(disallowed_parts)} (active: {sorted(active_split_partitions)})"
                )
        blank_study = fact_check["study_id"].isna() | fact_check["study_id"].astype(
            str
        ).str.strip().eq("")
        if blank_study.any():
            raise ValueError(f"{fact} has {int(blank_study.sum())} blank/null study_id row(s)")
        pathways = set(fact_check["processing_pathway"].dropna().astype(str).unique())
        invalid_pways = pathways - PROCESSING_PATHWAY_VALUES - {""}
        if invalid_pways:
            raise ValueError(
                f"{fact} has invalid processing_pathway values: {sorted(invalid_pways)}"
            )
        if fact in {"binding_affinity.parquet", "pmhc_stability.parquet"}:
            arrow_schema = pq.read_schema(root / fact)
            for bool_col in sorted(NULLABLE_BOOLEAN_TRAINING_COLUMNS):
                if bool_col in arrow_schema.names:
                    field = arrow_schema.field(bool_col)
                    if not pa.types.is_boolean(field.type):
                        raise ValueError(
                            f"{fact} column {bool_col!r} must have nullable Arrow boolean type, "
                            f"got {field.type} (#1203)"
                        )
            if "raw_measurement_units" in cols and "raw_measurement_unit" in cols:
                raise ValueError(
                    f"{fact} duplicates legacy 'raw_measurement_units' alongside canonical "
                    "'raw_measurement_unit' (#1203)"
                )
            leaked_crystal = sorted(set(STRUCTURAL_CRYSTAL_CONDITION_COLUMNS) & cols)
            if leaked_crystal:
                raise ValueError(
                    f"{fact} leaked structural crystallization condition column(s) "
                    f"{leaked_crystal} (#1203)"
                )
        if fact in {"binding_affinity.parquet", "pmhc_stability.parquet"} and "lod_basis" in cols:
            lod_read_cols = [c for c in ("lod_basis", "lod_value", "lloq_value") if c in cols]
            lod_df = pd.read_parquet(root / fact, columns=lod_read_cols)
            if not lod_df.empty:
                lb_s = lod_df["lod_basis"].astype("string").fillna("").str.strip()
                has_lod_col = (
                    pd.to_numeric(lod_df["lod_value"], errors="coerce").notna()
                    if "lod_value" in lod_df.columns
                    else pd.Series(False, index=lod_df.index, dtype=bool)
                )
                has_lloq_col = (
                    pd.to_numeric(lod_df["lloq_value"], errors="coerce").notna()
                    if "lloq_value" in lod_df.columns
                    else pd.Series(False, index=lod_df.index, dtype=bool)
                )
                n_bad_lod = int((lb_s.eq("reported_lod") & ~has_lod_col).sum())
                n_bad_lloq = int((lb_s.eq("reported_lloq") & ~has_lloq_col).sum())
                if n_bad_lod or n_bad_lloq:
                    raise ValueError(
                        f"{fact} has unsupported LoD/LLOQ claims without scoped limit values "
                        f"(reported_lod={n_bad_lod}, reported_lloq={n_bad_lloq}; #1204)"
                    )
        if (
            fact in {"binding_affinity.parquet", "pmhc_stability.parquet"}
            and "assay_preparation" in cols
        ):
            endpoint_group = "stability" if fact == "pmhc_stability.parquet" else "binding"
            prep_check = pd.read_parquet(
                root / fact, columns=["assay_preparation", "processing_pathway"]
            )
            if not prep_check.empty:
                pairs = (
                    prep_check.assign(
                        assay_preparation=prep_check["assay_preparation"]
                        .astype("string")
                        .fillna("unknown")
                        .str.strip(),
                        processing_pathway=prep_check["processing_pathway"]
                        .astype("string")
                        .fillna("")
                        .str.strip(),
                    )
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                )
                contradictions = [
                    (prep, pway)
                    for prep, pway in pairs
                    if pway != _binding_pathway_for_preparation(prep, endpoint_group)
                ]
                if contradictions:
                    raise ValueError(
                        f"{fact} has contradictory (assay_preparation, processing_pathway) "
                        f"combinations: {sorted(contradictions)}"
                    )
        if fact == "tcell_immunogenicity.parquet":
            from .tcell_immunogenicity import ANTIGEN_ORIGIN_VALUES, MUTATION_TYPE_VALUES

            tc_check_cols = [c for c in ("antigen_origin", "mutation_type") if c in cols]
            if tc_check_cols:
                tc_df = pd.read_parquet(root / fact, columns=tc_check_cols)
                if not tc_df.empty:
                    if "antigen_origin" in tc_df.columns:
                        bad_orig = (
                            set(tc_df["antigen_origin"].astype("string").fillna("").unique())
                            - ANTIGEN_ORIGIN_VALUES
                        )
                        if bad_orig:
                            raise ValueError(
                                f"{fact} has invalid antigen_origin values: {sorted(bad_orig)} (#1711)"
                            )
                    if "mutation_type" in tc_df.columns:
                        bad_mut = (
                            set(tc_df["mutation_type"].astype("string").fillna("").unique())
                            - MUTATION_TYPE_VALUES
                        )
                        if bad_mut:
                            raise ValueError(
                                f"{fact} has invalid mutation_type values: {sorted(bad_mut)} (#1711)"
                            )
        tokens: set[str] = set()
        bad_null_tokens: set[str] = set()
        for raw_aset in fact_check["mhc_allele_set"].dropna().astype(str).unique():
            for tok in parse_allele_set(raw_aset):
                if tok.casefold() in STRINGIFIED_NULL_ALLELE_TOKENS:
                    bad_null_tokens.add(tok)
                else:
                    tokens.add(tok)
        if bad_null_tokens:
            raise ValueError(
                f"{fact} has stringified-null allele token(s) in mhc_allele_set: "
                f"{sorted(bad_null_tokens)}"
            )
        fact_allele_tokens_by_table[fact] = tokens

    # Verify harmonized dimension join keys
    if "peptide_mappings.parquet" in manifest["files"]:
        pm_cols = set(manifest["files"]["peptide_mappings.parquet"]["columns"])
        if "proteome_id" not in pm_cols:
            raise ValueError(
                "peptide_mappings.parquet missing harmonized 'proteome_id' join column"
            )
    if "bulk_proteomics.parquet" in manifest["files"]:
        bp_cols = set(manifest["files"]["bulk_proteomics.parquet"]["columns"])
        if "gene_name" not in bp_cols:
            raise ValueError("bulk_proteomics.parquet missing harmonized 'gene_name' join column")
    if "host_protein_sequences.parquet" in manifest["files"]:
        hp_cols = set(manifest["files"]["host_protein_sequences.parquet"]["columns"])
        req_hp_cols = {
            "proteome_id",
            "protein_id",
            "sequence",
            "sequence_sha256",
            *SUBCELLULAR_LOCALIZATION_COLUMNS,
        }
        missing_hp = sorted(req_hp_cols - hp_cols)
        if missing_hp:
            raise ValueError(
                f"host_protein_sequences.parquet missing required columns: {missing_hp} (#1617)"
            )
        hp_check = pd.read_parquet(
            root / "host_protein_sequences.parquet",
            columns=list(SUBCELLULAR_LOCALIZATION_COLUMNS),
        )
        if not hp_check.empty:
            bad_primary = (
                set(
                    hp_check["primary_subcellular_localization"]
                    .astype("string")
                    .fillna("")
                    .unique()
                )
                - SUBCELLULAR_LOCALIZATION_SET
            )
            if bad_primary:
                raise ValueError(
                    "host_protein_sequences.parquet has invalid primary_subcellular_localization "
                    f"values: {sorted(bad_primary)} (#1617)"
                )
            bad_tokens: set[str] = set()
            for raw_loc in (
                hp_check["subcellular_localization"].astype("string").fillna("").unique()
            ):
                toks = [t.strip() for t in str(raw_loc).split(";") if t.strip()]
                if not toks:
                    bad_tokens.add("")
                for tok in toks:
                    if tok not in SUBCELLULAR_LOCALIZATION_SET:
                        bad_tokens.add(tok)
            if bad_tokens:
                raise ValueError(
                    "host_protein_sequences.parquet has invalid subcellular_localization "
                    f"token(s): {sorted(bad_tokens)} (#1617)"
                )
            bad_sources = (
                set(
                    hp_check["subcellular_localization_source"].astype("string").fillna("").unique()
                )
                - SUBCELLULAR_LOCALIZATION_SOURCE_SET
            )
            if bad_sources:
                raise ValueError(
                    "host_protein_sequences.parquet has invalid subcellular_localization_source "
                    f"values: {sorted(bad_sources)} (#1617)"
                )

    # Verify sample_id FK completeness between ms_presentation and samples
    ms_sids = set(
        pd.read_parquet(root / "ms_presentation.parquet", columns=["sample_id"])["sample_id"]
        .dropna()
        .astype(str)
        .unique()
    )
    samp_sids = set(
        pd.read_parquet(root / "samples.parquet", columns=["sample_id"])["sample_id"]
        .dropna()
        .astype(str)
        .unique()
    )
    orphan_sids = ms_sids - samp_sids
    if orphan_sids:
        raise ValueError(
            f"ms_presentation.parquet has {len(orphan_sids)} orphan sample_id values not in samples.parquet"
        )

    # Verify quantitative_ms.ms_sample_id FK completeness against samples (#1154)
    if "quantitative_ms.parquet" in manifest["files"]:
        qms_cols = set(manifest["files"]["quantitative_ms.parquet"]["columns"])
        if "ms_sample_id" in qms_cols:
            qms_sids = {
                s
                for s in pd.read_parquet(
                    root / "quantitative_ms.parquet", columns=["ms_sample_id"]
                )["ms_sample_id"]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
                if s
            }
            orphan_qms_sids = qms_sids - samp_sids
            if orphan_qms_sids:
                raise ValueError(
                    f"quantitative_ms.parquet has {len(orphan_qms_sids)} orphan ms_sample_id "
                    f"values not in samples.parquet: {sorted(orphan_qms_sids)[:5]}"
                )

    # Verify every nonempty (line_key, expression_backend) FK in samples.parquet
    # and quantitative_ms.parquet (including linked rows) resolves in line_expression.parquet (#1586).
    if "line_expression.parquet" in manifest["files"]:
        indexed_expr_pairs = _line_expression_profile_pairs(root / "line_expression.parquet")
        for fk_table in ("samples.parquet", "quantitative_ms.parquet"):
            if fk_table not in manifest["files"]:
                continue
            fk_cols = set(manifest["files"][fk_table]["columns"])
            if "line_key" not in fk_cols or "expression_backend" not in fk_cols:
                continue
            fk_df = pd.read_parquet(root / fk_table, columns=["line_key", "expression_backend"])
            if fk_df.empty:
                continue
            fk_lk = fk_df["line_key"].astype("string").fillna("").str.strip()
            fk_be = fk_df["expression_backend"].astype("string").fillna("").str.strip()
            pair_df = pd.DataFrame(
                {"line_key": fk_lk, "expression_backend": fk_be}
            ).drop_duplicates()
            unmatched_pairs = sorted(
                {
                    (str(k), str(b))
                    for k, b in zip(
                        pair_df["line_key"].tolist(),
                        pair_df["expression_backend"].tolist(),
                        strict=False,
                    )
                    if (k or (b and b != "none")) and (k, b) not in indexed_expr_pairs
                }
            )
            if unmatched_pairs:
                raise ValueError(
                    f"{fk_table} has {len(unmatched_pairs)} unindexed (line_key, expression_backend) "
                    f"pair(s) missing from line_expression.parquet: {unmatched_pairs[:10]}"
                )
            if "expression_parent_key" in fk_cols:
                par_df = pd.read_parquet(
                    root / fk_table, columns=["expression_parent_key", "expression_backend"]
                )
                if not par_df.empty:
                    p_keys = par_df["expression_parent_key"].astype("string").fillna("").str.strip()
                    p_bes = par_df["expression_backend"].astype("string").fillna("").str.strip()
                    non_empty_pars = (
                        pd.DataFrame({"parent": p_keys, "backend": p_bes})
                        .loc[p_keys.ne("")]
                        .drop_duplicates()
                    )
                    unresolved_pars: list[tuple[str, str]] = []
                    for p_key, p_be in zip(
                        non_empty_pars["parent"].tolist(),
                        non_empty_pars["backend"].tolist(),
                        strict=False,
                    ):
                        resolved = resolve_expression_parent_profile_key(
                            str(p_key),
                            str(p_be),
                            available_profiles=indexed_expr_pairs,
                        )
                        if resolved is None:
                            unresolved_pars.append((str(p_key), str(p_be)))
                    if unresolved_pars:
                        raise ValueError(
                            f"{fk_table} has {len(unresolved_pars)} unindexed "
                            "expression_parent_key alias(es) missing from line_expression.parquet: "
                            f"{unresolved_pars[:10]} (#1203)"
                        )
        if "sample_expression_links.parquet" in manifest["files"]:
            sel_cols = set(manifest["files"]["sample_expression_links.parquet"]["columns"])
            missing_sel = sorted(set(SAMPLE_EXPRESSION_LINK_COLUMNS) - sel_cols)
            if missing_sel:
                raise ValueError(
                    f"sample_expression_links.parquet missing required columns: {missing_sel} (#1617)"
                )
            sel_df = pd.read_parquet(
                root / "sample_expression_links.parquet",
                columns=["sample_id", "line_key", "expression_backend", "n_genes_available"],
            )
            if not sel_df.empty:
                sel_sids = sel_df["sample_id"].astype("string").fillna("").str.strip()
                if sel_sids.eq("").any() or sel_sids.duplicated().any():
                    raise ValueError(
                        "sample_expression_links.parquet has blank or duplicate sample_id values (#1617)"
                    )
                orphan_sel_sids = set(sel_sids.unique()) - samp_sids
                if orphan_sel_sids:
                    raise ValueError(
                        f"sample_expression_links.parquet has {len(orphan_sel_sids)} orphan "
                        f"sample_id(s) missing from samples.parquet: {sorted(orphan_sel_sids)[:5]} (#1617)"
                    )
                sel_pairs = {
                    (str(k), str(b))
                    for k, b in zip(
                        sel_df["line_key"].astype("string").fillna("").str.strip().tolist(),
                        sel_df["expression_backend"]
                        .astype("string")
                        .fillna("")
                        .str.strip()
                        .tolist(),
                        strict=False,
                    )
                }
                bad_sel_pairs = sorted(sel_pairs - indexed_expr_pairs)
                if bad_sel_pairs:
                    raise ValueError(
                        f"sample_expression_links.parquet has {len(bad_sel_pairs)} unindexed "
                        f"(line_key, expression_backend) pair(s): {bad_sel_pairs[:5]} (#1617)"
                    )
                if (
                    pd.to_numeric(sel_df["n_genes_available"], errors="coerce").fillna(0) <= 0
                ).any():
                    raise ValueError(
                        "sample_expression_links.parquet has linked row(s) with n_genes_available <= 0 (#1617)"
                    )

    # Verify quantitative_ms_runs.parquet row-count conservation & quantile monotonicity (#1183)
    if "quantitative_ms_runs.parquet" in manifest["files"]:
        req_run_cols = {
            "dataset_id",
            "run_key",
            "n_rows",
            "n_detected",
            "empirical_run_min",
            "p01",
            "p05",
            "p10",
            "p25",
            "p50",
            "p75",
            "p90",
            "p99",
            "max_observed",
            "effective_lod",
            "effective_lod_basis",
        }
        run_cols = set(manifest["files"]["quantitative_ms_runs.parquet"]["columns"])
        missing_run_cols = sorted(req_run_cols - run_cols)
        if missing_run_cols:
            raise ValueError(
                f"quantitative_ms_runs.parquet missing required columns: {missing_run_cols}"
            )
        runs_df = pd.read_parquet(
            root / "quantitative_ms_runs.parquet",
            columns=[
                "n_rows",
                "n_detected",
                "empirical_run_min",
                "p01",
                "p05",
                "p10",
                "p25",
                "p50",
                "p75",
                "p90",
                "p99",
                "max_observed",
            ],
        )
        if "quantitative_ms.parquet" in manifest["files"]:
            qms_total = int(manifest["files"]["quantitative_ms.parquet"]["n_rows"])
            runs_total = int(runs_df["n_rows"].fillna(0).sum()) if not runs_df.empty else 0
            if runs_total != qms_total:
                raise ValueError(
                    f"quantitative_ms_runs.parquet n_rows sum ({runs_total}) != "
                    f"quantitative_ms.parquet n_rows ({qms_total})"
                )
        if not runs_df.empty:
            det_runs = runs_df[runs_df["n_detected"].fillna(0) > 0]
            if not det_runs.empty:
                q_seq = (
                    "empirical_run_min",
                    "p01",
                    "p05",
                    "p10",
                    "p25",
                    "p50",
                    "p75",
                    "p90",
                    "p99",
                    "max_observed",
                )
                for lo_c, hi_c in itertools.pairwise(q_seq):
                    bad_mono = (
                        det_runs[lo_c].notna()
                        & det_runs[hi_c].notna()
                        & ((det_runs[lo_c] - det_runs[hi_c]) > 1e-12)
                    )
                    if bad_mono.any():
                        raise ValueError(
                            f"quantitative_ms_runs.parquet violates quantile monotonicity "
                            f"({lo_c} > {hi_c}) on {int(bad_mono.sum())} run(s)"
                        )

    # Verify alleles.parquet remains reference-only (no duplicated sequence columns)
    # and covers 100% of non-empty canonical allele tokens across all 5 fact tables.
    if "alleles.parquet" in manifest["files"]:
        allele_cols = set(manifest["files"]["alleles.parquet"]["columns"])
        seq_cols = allele_cols & {"sequence", "mature_sequence", "groove1", "groove2", "groove_seq"}
        if seq_cols:
            raise ValueError(
                f"alleles.parquet should defer sequences to mhcseqs, found: {sorted(seq_cols)}"
            )
        known_alleles = {
            s
            for s in pd.read_parquet(root / "alleles.parquet", columns=["allele"])["allele"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            if s
        }
        for fact, fact_tokens in fact_allele_tokens_by_table.items():
            orphan_alleles = fact_tokens - known_alleles
            if orphan_alleles:
                raise ValueError(
                    f"{fact} has {len(orphan_alleles)} orphan allele token(s) missing from "
                    f"alleles.parquet: {sorted(orphan_alleles)[:10]}"
                )

    # Verify zero cross-partition reuse in split_audit.json
    split_audit_data = json.loads((root / "split_audit.json").read_text())
    reuse = split_audit_data.get("cross_partition_reuse", [])
    if reuse:
        raise ValueError(f"Training corpus split audit reported cross-partition reuse: {reuse[:5]}")

    # Verify excluded benchmark partitions left zero direct or linked rows behind (#1625).
    excluded_benchmarks = {
        str(p).strip()
        for p in ((manifest.get("options") or {}).get("exclude_benchmark_partitions") or ())
        if str(p).strip()
    }
    bench_audit = split_audit_data.get("benchmark_contributor_audit")
    if excluded_benchmarks and "binding_affinity.parquet" in manifest["files"]:
        aff_cols = set(manifest["files"]["binding_affinity.parquet"]["columns"])
        check_cols = [
            c
            for c in (
                "benchmark_partition",
                "kim2014_overlap_status",
                "kim2014_source_lines",
                "netmhciipan43_overlap_status",
                "netmhciipan43_source_records",
            )
            if c in aff_cols
        ]
        if check_cols:
            bcheck = pd.read_parquet(root / "binding_affinity.parquet", columns=check_cols)
            if not bcheck.empty:
                if "benchmark_partition" in bcheck.columns:
                    leaked_direct = int(
                        bcheck["benchmark_partition"]
                        .astype("string")
                        .fillna("")
                        .str.strip()
                        .isin(excluded_benchmarks)
                        .sum()
                    )
                    if leaked_direct:
                        raise ValueError(
                            f"binding_affinity.parquet retains {leaked_direct} row(s) in "
                            f"excluded benchmark_partition(s) {sorted(excluded_benchmarks)} (#1625)"
                        )
                for bench_part, link_cols in (
                    ("kim2014_public_training", ("kim2014_overlap_status", "kim2014_source_lines")),
                    (
                        "netmhciipan43_public_ba_training",
                        ("netmhciipan43_overlap_status", "netmhciipan43_source_records"),
                    ),
                ):
                    if bench_part in excluded_benchmarks:
                        for link_col in link_cols:
                            if link_col in bcheck.columns:
                                leaked_link = int(
                                    bcheck[link_col]
                                    .astype("string")
                                    .fillna("")
                                    .str.strip()
                                    .ne("")
                                    .sum()
                                )
                                if leaked_link:
                                    raise ValueError(
                                        f"binding_affinity.parquet retains {leaked_link} row(s) with "
                                        f"non-empty {link_col} despite excluding {bench_part} (#1625, #1708)"
                                    )
        if (
            isinstance(bench_audit, dict)
            and bench_audit.get("benchmark_partition") in excluded_benchmarks
        ):
            leaked_total = int(
                (bench_audit.get("benchmark_exclusion_coverage") or {}).get(
                    "n_total_linked_affinity_rows", 0
                )
            )
            if leaked_total:
                raise ValueError(
                    f"benchmark_contributor_audit reported {leaked_total} linked affinity row(s) "
                    f"despite excluding {bench_audit.get('benchmark_partition')!r} (#1625)"
                )

    receipt: dict[str, Any] = {
        "verified": True,
        "schema_version": SCHEMA_VERSION,
        "n_files": len(manifest["files"]),
        "n_ms_rows": manifest["files"]["ms_presentation.parquet"]["n_rows"],
        "n_binding_affinity_rows": manifest["files"]["binding_affinity.parquet"]["n_rows"],
        "n_pmhc_stability_rows": manifest["files"]["pmhc_stability.parquet"]["n_rows"],
        "n_processing_assay_rows": manifest["files"]
        .get("processing_assays.parquet", {})
        .get("n_rows", 0),
        "n_quantitative_ms_rows": manifest["files"]
        .get("quantitative_ms.parquet", {})
        .get("n_rows", 0),
        "n_quantitative_ms_runs": manifest["files"]
        .get("quantitative_ms_runs.parquet", {})
        .get("n_rows", 0),
        "n_tcell_immunogenicity_rows": manifest["files"]
        .get("tcell_immunogenicity.parquet", {})
        .get("n_rows", 0),
        "n_samples": manifest["files"]["samples.parquet"]["n_rows"],
        "n_alleles": manifest["files"].get("alleles.parquet", {}).get("n_rows", 0),
        "n_host_proteins": manifest["files"]
        .get("host_protein_sequences.parquet", {})
        .get("n_rows", 0),
        "n_sample_expression_links": manifest["files"]
        .get("sample_expression_links.parquet", {})
        .get("n_rows", 0),
        "n_cross_partition_reuse": len(reuse),
    }
    if isinstance(bench_audit, dict):
        receipt["n_benchmark_multi_partition_groups"] = int(
            bench_audit.get("n_multi_partition_source_rows", 0)
        )
        receipt["benchmark_inline_exclusion_complete"] = bool(
            (bench_audit.get("benchmark_exclusion_coverage") or {}).get(
                "inline_exclusion_complete", True
            )
        )
    return receipt
