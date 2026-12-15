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

import hashlib
import json
import shutil
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import dataset, lineage, model_training, processing_assays, quantitative_ms, split_audit
from .binding_assay_context import canonical_binding_study_id
from .curation import normalize_mhc_class_token, normalize_species
from .line_expression import resolve_sample_expression_anchor
from .parquet_io import atomic_write_parquet, standardize_arrow_table
from .processing_assays import (
    DEFAULT_PATHWAY_STAGES,
    LOD_BASIS_VALUES,
    PROCESSING_PATHWAY_VALUES,
    PROCESSING_STAGE_VALUES,
)

SCHEMA_VERSION: int = 2

FACT_TABLES: tuple[str, ...] = (
    "ms_presentation.parquet",
    "binding_affinity.parquet",
    "pmhc_stability.parquet",
    "processing_assays.parquet",
    "quantitative_ms.parquet",
)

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
) -> tuple[str, str, str, str, str]:
    """Derive unified stage-isolation metadata for an MS sample arm.

    Returns ``(processing_pathway, included_processing_stages,
    excluded_processing_stages, active_machinery, absent_machinery)`` using the
    canonical :data:`hitlist.processing_assays.PROCESSING_STAGE_VALUES` vocabulary.
    """
    cls = normalize_mhc_class_token(str(mhc_class or "").strip())
    ko_genes = [g for g in _split_tokens(condition_knockout_genes) if g.lower() != "none"]
    ko_upper = {g.upper() for g in ko_genes}
    mhc_ctx = {c.lower() for c in _split_tokens(condition_mhc_context)}
    drugs = {d.lower() for d in _split_tokens(condition_drugs)}

    if "refolded_mhc" in mhc_ctx:
        pathway = "purified_mhc_binding"
        included = ["mhc_binding", "ms_detection"]
        excluded = sorted(PROCESSING_STAGE_VALUES - set(included))
        return pathway, ";".join(included), ";".join(excluded), "", ";".join(sorted(ko_genes))

    pathway = "endogenous_whole_cell"
    if cls == "II":
        included_set = set(_CLASS_II_DEFAULT_INCLUDED)
        excluded_set = set(_CLASS_II_DEFAULT_EXCLUDED)
        if ko_upper & {"HLA-DM", "HLA-DMA", "HLA-DMB", "H2-DM", "H2-DMA", "H2-DMB"}:
            included_set.discard("hla_dm_do_editing")
            excluded_set.add("hla_dm_do_editing")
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
    absent = ";".join(sorted(set(ko_genes)))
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
    """Collapse ``peptide_mappings.parquet`` to one primary flank/gene row per ``(peptide, proteome_id)``."""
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
        "transcript_id",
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
                "n_protein_mappings",
                "flank_status",
            ]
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
    ):
        if col not in mp.columns:
            mp[col] = ""
        else:
            mp[col] = mp[col].astype("string").fillna("")

    mp["_flank_pair"] = mp["n_flank"] + "|" + mp["c_flank"]
    grouped = mp.groupby(["peptide", "proteome_id"], sort=False, observed=True)
    first = grouped.agg(
        protein_id=("protein_id", "first"),
        gene_id=("gene_id", "first"),
        gene_name=("gene_name", "first"),
        transcript_id=("transcript_id", "first"),
        n_flank=("n_flank", "first"),
        c_flank=("c_flank", "first"),
        n_protein_mappings=("protein_id", "nunique"),
        _n_flank_pairs=("_flank_pair", "nunique"),
    ).reset_index()

    has_flank = first["n_flank"].ne("") | first["c_flank"].ne("")
    first["flank_status"] = "mapped_no_flank"
    first.loc[has_flank & first["_n_flank_pairs"].eq(1), "flank_status"] = "unique_flank_pair"
    first.loc[has_flank & first["_n_flank_pairs"].gt(1), "flank_status"] = "ambiguous_flank_pair"
    first = first.drop(columns=["_n_flank_pairs"])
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
        return {}, {}, {}, {"n_units": 0, "cross_partition_reuse": []}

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
            "lineage_registry_sha256": "",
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
    pmids = (
        pd.to_numeric(df["pmid"], errors="coerce")
        if "pmid" in df.columns
        else pd.Series(pd.NA, index=df.index)
    )
    cids = (
        df["condition_id"].astype("string").fillna("").str.strip()
        if "condition_id" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    fallback = (
        df[fallback_group_col].astype("string").fillna("").str.strip()
        if fallback_group_col and fallback_group_col in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    out: list[str] = []
    for p_val, cid, fb in zip(pmids.tolist(), cids.tolist(), fallback.tolist(), strict=False):
        if pd.notna(p_val):
            p = int(p_val)
            out.append(pair_map.get((p, cid)) or pmid_map.get(p) or default_partition)
        elif fb and fb in group_map:
            out.append(group_map[fb])
        else:
            out.append(default_partition)
    return pd.Series(out, index=df.index, dtype="string")


def _enrich_quantitative_ms_expression_anchors(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ``line_key``, ``expression_match_tier``, ``expression_backend`` to quantitative MS."""
    if df.empty:
        df["line_key"] = pd.Series([], dtype="string")
        df["expression_match_tier"] = pd.Series([], dtype="Int64")
        df["expression_backend"] = pd.Series([], dtype="string")
        return df

    cells = (
        df["cell_line_name"].astype("string").fillna("").str.strip()
        if "cell_line_name" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    pmids = (
        pd.to_numeric(df["pmid"], errors="coerce")
        if "pmid" in df.columns
        else pd.Series(pd.NA, index=df.index)
    )
    cache: dict[tuple[str, int | None], tuple[str, int, str]] = {}
    keys: list[str] = []
    tiers: list[int] = []
    backends: list[str] = []
    for cl, p_val in zip(cells.tolist(), pmids.tolist(), strict=False):
        p = int(p_val) if pd.notna(p_val) else None
        ck = (cl, p)
        if ck not in cache:
            if not cl:
                cache[ck] = ("", 6, "none")
            else:
                anc = resolve_sample_expression_anchor(cl, pmid=p)
                cache[ck] = (
                    str(anc.expression_key or ""),
                    int(anc.expression_match_tier),
                    str(anc.expression_backend or "none"),
                )
        lk, tier, backend = cache[ck]
        keys.append(lk)
        tiers.append(tier)
        backends.append(backend)

    out = df.copy()
    out["line_key"] = pd.Series(keys, index=out.index, dtype="string")
    out["expression_match_tier"] = pd.Series(tiers, index=out.index, dtype="Int64")
    out["expression_backend"] = pd.Series(backends, index=out.index, dtype="string")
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


def _harmonize_binding_like_frame(frame: pd.DataFrame, pathway: str) -> pd.DataFrame:
    """Harmonize binding_affinity / pmhc_stability onto unified v2 fact columns."""
    out = frame.copy()
    inc, exc = DEFAULT_PATHWAY_STAGES[pathway]
    out["processing_pathway"] = pathway
    out["included_processing_stages"] = ";".join(inc)
    out["excluded_processing_stages"] = ";".join(exc)
    out["active_machinery"] = ""
    out["absent_machinery"] = ""
    if "mhc_allele_set" not in out.columns:
        if "allele" in out.columns:
            out["mhc_allele_set"] = out["allele"].astype("string").fillna("")
        elif "mhc_restriction" in out.columns:
            out["mhc_allele_set"] = out["mhc_restriction"].astype("string").fillna("")
        else:
            out["mhc_allele_set"] = pd.Series("", index=out.index, dtype="string")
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
    if "measurement_raw" not in out.columns:
        if "raw_measurement_value" in out.columns:
            raw_v = out["raw_measurement_value"]
            out["measurement_raw"] = raw_v.astype("string").fillna("")
        else:
            out["measurement_raw"] = vals.astype("string").fillna("")

    if "value_status" not in out.columns:
        finite = vals.notna() & np.isfinite(vals.to_numpy(dtype="float64", na_value=np.nan))
        vs = pd.Series("missing", index=out.index, dtype="string")
        vs.loc[finite & vals.gt(0.0)] = "observed"
        vs.loc[finite & vals.eq(0.0)] = "zero_reported"
        vs.loc[finite & ineq.isin({"<", "<="})] = "below_lod"
        out["value_status"] = vs

    if "lod_basis" not in out.columns:
        finite = vals.notna() & np.isfinite(vals.to_numpy(dtype="float64", na_value=np.nan))
        lb = pd.Series("not_applicable", index=out.index, dtype="string")
        lb.loc[~finite] = "unreported_not_detected"
        lb.loc[finite & ineq.isin({"<", "<="})] = "reported_lod"
        out["lod_basis"] = lb

    for col in ("measurement_unit", "measurement_kind", "measurement_inequality"):
        if col not in out.columns:
            out[col] = pd.Series("", index=out.index, dtype="string")
    return out


def _harmonize_processing_assays_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize processing_assays onto unified v2 fact & quantitative column names."""
    out = df.copy()
    rename_map = {
        "quant_value": "measurement_value",
        "quant_unit": "measurement_unit",
        "endpoint": "measurement_kind",
        "quant_raw": "measurement_raw",
        "qualifier": "measurement_inequality",
    }
    actual_renames = {
        old: new for old, new in rename_map.items() if old in out.columns and new not in out.columns
    }
    if actual_renames:
        out = out.rename(columns=actual_renames)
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
    out["lod_basis"] = derive_lod_basis(out)
    return out


def _harmonize_quantitative_ms_frame(
    df: pd.DataFrame,
    samples_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Harmonize quantitative_ms onto unified v2 fact & quantitative column names."""
    out = df.copy()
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

    rename_map = {
        "quantitative_value": "measurement_value",
        "quantity_kind": "measurement_kind",
        "quantitative_raw": "measurement_raw",
    }
    actual_renames = {
        old: new for old, new in rename_map.items() if old in out.columns and new not in out.columns
    }
    if actual_renames:
        out = out.rename(columns=actual_renames)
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
        ineq = pd.Series("", index=out.index, dtype="string")
        ineq.loc[vs.isin({"observed", "zero_reported"})] = "="
        ineq.loc[vs.isin({"below_lod", "below_lloq"})] = "<"
        out["measurement_inequality"] = ineq
    out["lod_basis"] = derive_lod_basis(out)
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
            "- `(ms_presentation.peptide, samples.proteome_id)` → `peptide_mappings.(peptide, proteome_id)` (full multi-mapping protein/gene/flank lookup).",
            "- `(samples.line_key / quantitative_ms.line_key, gene_id)` → `line_expression.(line_key, gene_id)` (baseline RNA TPM).",
            "- `(samples.cell_line_name / quantitative_ms.cell_line_name, gene_name)` → `bulk_proteomics.(cell_line_name, gene_name)` (baseline shotgun protein/peptide abundance).",
            "- Every fact table (`ms_presentation`, `binding_affinity`, `pmhc_stability`, `processing_assays`, `quantitative_ms`) carries unified `study_id`, `pmid`, `peptide`, `mhc_class`, `mhc_species`, `mhc_allele_set`, `processing_pathway`, `included_processing_stages`, `excluded_processing_stages`, `active_machinery`, `absent_machinery`, and cross-modality zero-leakage `split_partition`.",
            "- Every quantitative fact table (`binding_affinity`, `pmhc_stability`, `processing_assays`, `quantitative_ms`) carries unified `measurement_value`, `measurement_unit`, `measurement_kind`, `measurement_raw`, `measurement_inequality`, `value_status`, and `lod_basis`.",
            "- `binding_affinity.parquet` and `pmhc_stability.parquet` carry guaranteed non-empty canonical `study_id` (`pmid:<int>` or `iedb_ref:<id>` fallback when `pmid` is null) and explicit `unit_qc_flag` / `unit_review_status` annotations (`unit_suspect_hours_as_minutes` on IEDB direct submissions `reference/1014192` and `reference/1014194`, preserved verbatim without conversion; `#1142`).",
            "",
        ]
    )
    return "\n".join(lines)


def export_training_corpus(
    output_dir: str | Path,
    *,
    species: str = "all",
    mhc_class: str | None = None,
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "hitlist-training-corpus-v1",
    include_processing_assays: bool = True,
    include_quantitative_ms: bool = True,
    include_mappings: bool = True,
    include_expression: bool = True,
    include_bulk_proteomics: bool = True,
    allow_unpaired_class_ii_chains: bool = False,
    allow_modified_peptides: bool = True,
    exclude_potential_contaminants: bool = True,
    bundle_dir: str | Path | None = None,
    processing_assays_file: str | Path | None = None,
    quantitative_ms_file: str | Path | None = None,
) -> dict[str, Any]:
    """Export a coherent, SHA-256-verified multi-modality training corpus directory."""
    if (
        len(split_fractions) != 3
        or any(f < 0 for f in split_fractions)
        or abs(sum(split_fractions) - 1.0) > 1e-6
    ):
        raise ValueError(
            f"split_fractions must be 3 non-negative floats summing to 1.0; got {split_fractions}"
        )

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
    expr_file = src_dir / "line_expression.parquet"
    bulk_file = src_dir / "bulk_proteomics.parquet"
    obs_meta_file = src_dir / "observations_meta.json"

    for req in (obs_file, samples_file, binding_file):
        if not req.exists():
            raise FileNotFoundError(f"Required bundle table missing: {req}")

    target_species = (
        normalize_species(species) if species and str(species).strip().casefold() != "all" else ""
    )
    target_class = normalize_mhc_class_token(mhc_class) if mhc_class else ""

    # 1. Load & enrich samples.parquet with unified stage-isolation columns + lineage IDs
    samples_df = pd.read_parquet(samples_file)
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
        )
        for cls, ko, ctx, drg in zip(
            samples_df.get("mhc_class", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get(
                "condition_knockout_genes", pd.Series("", index=samples_df.index)
            ).tolist(),
            samples_df.get("condition_mhc_context", pd.Series("", index=samples_df.index)).tolist(),
            samples_df.get("condition_drugs", pd.Series("", index=samples_df.index)).tolist(),
            strict=False,
        )
    ]
    for idx_col, col_name in enumerate(UNIFIED_STAGE_COLUMNS):
        samples_df[col_name] = pd.Series(
            [t[idx_col] for t in stage_tuples], index=samples_df.index, dtype="string"
        )
    samples_df = lineage.attach_lineage(samples_df, copy=True)

    # 2. Load & qualify binding_affinity and pmhc_stability
    binding_raw = pd.read_parquet(binding_file)
    aff_sel = model_training.prepare_affinity_training_data(
        binding_raw,
        species=species,
        mhc_class=mhc_class,
        allow_unpaired_class_ii_chains=allow_unpaired_class_ii_chains,
        allow_modified_peptides=allow_modified_peptides,
    )
    stab_sel = model_training.prepare_stability_training_data(
        binding_raw,
        endpoints=model_training.KINETIC_STABILITY_ENDPOINTS,
        species=species,
        mhc_class=mhc_class,
        allow_unpaired_class_ii_chains=allow_unpaired_class_ii_chains,
        allow_modified_peptides=allow_modified_peptides,
    )
    aff_df = _harmonize_binding_like_frame(aff_sel.accepted, "purified_mhc_binding")
    stab_df = _harmonize_binding_like_frame(stab_sel.accepted, "purified_mhc_stability")

    # 3. Load optional processing_assays & quantitative_ms
    pa_path = (
        Path(processing_assays_file)
        if processing_assays_file is not None
        else processing_assays.processing_assays_path()
    )
    if include_processing_assays and pa_path.exists():
        pa_df = pd.read_parquet(pa_path)
        if target_species:
            mask = pa_df["mhc_species"].astype(str).eq(target_species) | pa_df[
                "organism_name"
            ].astype(str).eq(target_species)
            pa_df = pa_df[mask].copy()
        if target_class:
            pa_df = pa_df[pa_df["mhc_class"].astype(str).isin([target_class, ""])].copy()
        pa_df["processing_species"] = (
            pa_df["organism_name"].astype("string").fillna("").str.strip()
            if "organism_name" in pa_df.columns
            else pd.Series("", index=pa_df.index, dtype="string")
        )
        pa_df = _harmonize_processing_assays_frame(pa_df)
    else:
        pa_df = pd.DataFrame()

    qms_path = (
        Path(quantitative_ms_file)
        if quantitative_ms_file is not None
        else quantitative_ms.quantitative_ms_path()
    )
    if include_quantitative_ms and qms_path.exists():
        qms_df = pd.read_parquet(qms_path)
        if target_species:
            mask = qms_df["mhc_species"].astype(str).eq(target_species) | qms_df[
                "organism_name"
            ].astype(str).str.contains(target_species, na=False)
            qms_df = qms_df[mask].copy()
        if target_class:
            qms_df = qms_df[qms_df["mhc_class"].astype(str).isin([target_class, ""])].copy()
        qms_df = _enrich_quantitative_ms_expression_anchors(qms_df)
        qms_df = _harmonize_quantitative_ms_frame(qms_df, samples_df=samples_df)
    else:
        qms_df = pd.DataFrame()

    # 4. Joint cross-modality lineage-grouped holdout split assignment
    extra_pmids: set[int] = set()
    extra_groups: set[str] = set()
    for frame, fb_col in (
        (aff_df, "study_id"),
        (stab_df, "study_id"),
        (pa_df, "dataset_id"),
        (qms_df, "dataset_id"),
    ):
        if frame.empty:
            continue
        if "pmid" in frame.columns:
            p_ser = pd.to_numeric(frame["pmid"], errors="coerce")
            extra_pmids.update(int(x) for x in p_ser.dropna().unique())
            if fb_col in frame.columns:
                extra_groups.update(
                    str(x).strip()
                    for x in frame.loc[p_ser.isna(), fb_col].dropna().unique()
                    if str(x).strip()
                )
        elif fb_col in frame.columns:
            extra_groups.update(
                str(x).strip() for x in frame[fb_col].dropna().unique() if str(x).strip()
            )

    fractions = {
        "train": float(split_fractions[0]),
        "val": float(split_fractions[1]),
        "test": float(split_fractions[2]),
    }
    pair_map, pmid_map, group_map, split_audit_payload = _assign_joint_splits(
        samples_df,
        extra_pmids,
        extra_groups,
        fractions=fractions,
        seed=seed,
    )

    samples_df["split_partition"] = _map_split_for_frame(
        samples_df, pair_map=pair_map, pmid_map=pmid_map, group_map=group_map
    )
    aff_df["split_partition"] = _map_split_for_frame(
        aff_df,
        pair_map=pair_map,
        pmid_map=pmid_map,
        group_map=group_map,
        fallback_group_col="study_id",
    )
    stab_df["split_partition"] = _map_split_for_frame(
        stab_df,
        pair_map=pair_map,
        pmid_map=pmid_map,
        group_map=group_map,
        fallback_group_col="study_id",
    )
    if not pa_df.empty:
        pa_df["split_partition"] = _map_split_for_frame(
            pa_df,
            pair_map=pair_map,
            pmid_map=pmid_map,
            group_map=group_map,
            fallback_group_col="dataset_id",
        )
    if not qms_df.empty:
        qms_df["split_partition"] = _map_split_for_frame(
            qms_df,
            pair_map=pair_map,
            pmid_map=pmid_map,
            group_map=group_map,
            fallback_group_col="dataset_id",
        )

    # 5. Build lean, complete ms_presentation.parquet from canonical MS observations + samples FK
    ms_keep_cols = [
        "provenance_id",
        "sample_id",
        "pmid",
        "source",
        "assay_iri",
        "reference_iri",
        "peptide",
        "peptide_modifications",
        "has_ptm",
        "ptm_category",
        "mhc_restriction",
        "mhc_allele_set",
        "mhc_allele_provenance",
        "mhc_allele_set_size",
        "mhc_typing_resolution",
        "mhc_allele_set_completeness",
        "allele_pairing_status",
        "mhc_class",
        "mhc_species",
        "source_organism",
        "is_monoallelic",
        "is_predicted_restriction",
        "restriction_evidence",
        "ms_confidence_tier",
        "ms_id_evidence",
        "is_potential_contaminant",
        "contaminant_basis",
        "is_non_peptide_ligand",
    ]
    obs_avail = set(pq.read_schema(obs_file).names)
    obs_df = pd.read_parquet(obs_file, columns=[c for c in ms_keep_cols if c in obs_avail])
    n_ms_input = len(obs_df)
    ms_exclusion_counts: Counter[str] = Counter()

    keep_mask = pd.Series(True, index=obs_df.index)
    if "is_non_peptide_ligand" in obs_df.columns:
        bad = obs_df["is_non_peptide_ligand"].fillna(False).astype(bool)
        ms_exclusion_counts["non_peptide_ligand"] += int((keep_mask & bad).sum())
        keep_mask &= ~bad
    if exclude_potential_contaminants and "is_potential_contaminant" in obs_df.columns:
        bad = obs_df["is_potential_contaminant"].fillna(False).astype(bool)
        ms_exclusion_counts["potential_contaminant"] += int((keep_mask & bad).sum())
        keep_mask &= ~bad
    if not allow_modified_peptides and "has_ptm" in obs_df.columns:
        bad = obs_df["has_ptm"].fillna(False).astype(bool)
        ms_exclusion_counts["modified_peptide_excluded"] += int((keep_mask & bad).sum())
        keep_mask &= ~bad
    if target_species and "mhc_species" in obs_df.columns:
        bad = ~obs_df["mhc_species"].astype(str).eq(target_species)
        ms_exclusion_counts["species_filtered"] += int((keep_mask & bad).sum())
        keep_mask &= ~bad
    if target_class and "mhc_class" in obs_df.columns:
        bad = ~obs_df["mhc_class"].astype(str).eq(target_class)
        ms_exclusion_counts["mhc_class_filtered"] += int((keep_mask & bad).sum())
        keep_mask &= ~bad

    ms_df = (
        obs_df.loc[keep_mask]
        .drop(columns=[c for c in ("is_non_peptide_ligand",) if c in obs_df.columns])
        .copy()
    )
    del obs_df

    # Join tiny sample-level metadata (condition_id, sample_attribution, host_species,
    # is_chimeric_mhc_host, proteome_id, stage columns, split_partition) via sample_id FK.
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
    sid_series = ms_df["sample_id"].astype("string")
    for col in sample_lookup.columns:
        mapped = sid_series.map(sample_lookup[col])
        if col == "split_partition":
            mapped = mapped.fillna("train")
        elif col == "is_chimeric_mhc_host":
            mapped = mapped.fillna(False).astype(bool)
        else:
            mapped = mapped.astype("string").fillna("")
        ms_df[col] = mapped

    # Attach primary flank/gene summary from peptide_mappings.parquet if available
    if mappings_file.exists():
        flank_summary = _primary_flank_summary(mappings_file)
        ms_df["peptide"] = ms_df["peptide"].astype("string")
        ms_df["proteome_id"] = ms_df["proteome_id"].astype("string").fillna("")
        ms_df = ms_df.merge(flank_summary, on=["peptide", "proteome_id"], how="left")
        for col in ("protein_id", "gene_id", "gene_name", "transcript_id", "n_flank", "c_flank"):
            ms_df[col] = ms_df[col].astype("string").fillna("")
        ms_df["n_protein_mappings"] = ms_df["n_protein_mappings"].fillna(0).astype("int32")
        ms_df["flank_status"] = ms_df["flank_status"].astype("string").fillna("unmapped")

    ms_df["study_id"] = _canonical_fact_study_id(ms_df)
    if "mhc_allele_set" not in ms_df.columns:
        ms_df["mhc_allele_set"] = (
            ms_df["mhc_restriction"].astype("string").fillna("")
            if "mhc_restriction" in ms_df.columns
            else pd.Series("", index=ms_df.index, dtype="string")
        )

    # 6. Write all Parquet tables & copy/harmonize dimension sidecars
    files_manifest: dict[str, dict[str, Any]] = {}

    def _write_table(filename: str, frame: pd.DataFrame, role: str) -> None:
        dest = out_path / filename
        atomic_write_parquet(frame, dest)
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
            pq.write_table(tbl, partial)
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

    _write_table("ms_presentation.parquet", ms_df, "fact:ms_elution_presentation")
    _write_table("binding_affinity.parquet", aff_df, "fact:molar_binding_affinity_nm")
    _write_table("pmhc_stability.parquet", stab_df, "fact:pmhc_stability_and_kinetics")
    if not pa_df.empty:
        _write_table("processing_assays.parquet", pa_df, "fact:partial_pathway_processing_assays")
    if not qms_df.empty:
        _write_table("quantitative_ms.parquet", qms_df, "fact:quantitative_perturbation_ms")
    _write_table("samples.parquet", samples_df, "dimension:ms_samples_and_conditions")

    if alleles_file.exists():
        _copy_parquet("alleles.parquet", alleles_file, "dimension:reference_alleles_mhcseqs_key")
    if include_mappings and mappings_file.exists():
        _copy_parquet(
            "peptide_mappings.parquet",
            mappings_file,
            "dimension:peptide_protein_flank_mappings",
            column_renames={"proteome": "proteome_id"},
        )
    if include_expression and expr_file.exists():
        _copy_parquet("line_expression.parquet", expr_file, "dimension:baseline_rna_expression_tpm")
    if include_bulk_proteomics and bulk_file.exists():
        _copy_parquet(
            "bulk_proteomics.parquet",
            bulk_file,
            "dimension:baseline_bulk_proteomics",
            column_renames={"gene_symbol": "gene_name"},
        )

    # 7. Write split_audit.json, exclusion_summary.json, manifest.json, README.md
    split_audit_payload["n_rows_by_modality_and_partition"] = {
        "ms_presentation": {p: int(ms_df["split_partition"].eq(p).sum()) for p in fractions},
        "binding_affinity": {p: int(aff_df["split_partition"].eq(p).sum()) for p in fractions},
        "pmhc_stability": {p: int(stab_df["split_partition"].eq(p).sum()) for p in fractions},
        "processing_assays": (
            {p: int(pa_df["split_partition"].eq(p).sum()) for p in fractions}
            if not pa_df.empty
            else {}
        ),
        "quantitative_ms": (
            {p: int(qms_df["split_partition"].eq(p).sum()) for p in fractions}
            if not qms_df.empty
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
            "n_accepted_rows": len(ms_df),
            "n_excluded_rows": n_ms_input - len(ms_df),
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

    # Verify unified fact columns, quantitative columns, non-empty study_id, and stage vocabulary
    for fact in FACT_TABLES:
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
        fact_check = pd.read_parquet(root / fact, columns=["study_id", "processing_pathway"])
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

    # Verify alleles.parquet remains reference-only (no duplicated sequence columns)
    if "alleles.parquet" in manifest["files"]:
        allele_cols = set(manifest["files"]["alleles.parquet"]["columns"])
        seq_cols = allele_cols & {"sequence", "mature_sequence", "groove1", "groove2", "groove_seq"}
        if seq_cols:
            raise ValueError(
                f"alleles.parquet should defer sequences to mhcseqs, found: {sorted(seq_cols)}"
            )

    # Verify zero cross-partition reuse in split_audit.json
    split_audit_data = json.loads((root / "split_audit.json").read_text())
    reuse = split_audit_data.get("cross_partition_reuse", [])
    if reuse:
        raise ValueError(f"Training corpus split audit reported cross-partition reuse: {reuse[:5]}")

    return {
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
        "n_samples": manifest["files"]["samples.parquet"]["n_rows"],
        "n_cross_partition_reuse": len(reuse),
    }
