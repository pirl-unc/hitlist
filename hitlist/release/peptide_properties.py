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

"""Chemical monomer vocabulary and PTM-aware peptide physical property loaders (#1790).

Provides:
- :func:`load_monomer_chemistry_entries` / :func:`build_monomer_chemistry_table`:
  loads the packaged, RDKit-verified chemical vocabulary (``hitlist/data/monomer_chemistry.yaml``)
  into ``monomer_chemistry.parquet`` with zero runtime RDKit dependency.
- :func:`normalize_prospect_proforma`: normalizes PROSPECT PTMs modified sequences
  (stripping empty ``[]-`` / ``-[]`` terminal brackets while preserving exact ``[UNIMOD:*]``
  annotations and multi-modification sites such as ``K[UNIMOD:737][UNIMOD:121]``).
- :func:`build_peptide_properties_from_prospect`: streams CC-BY 4.0
  ``Wilhelmlab/prospect-ptms-irt`` Parquet splits into ``peptide_properties.parquet``
  with strict within-split, same-labeling-chemistry ``matched_unmodified_obs_id`` and
  ``delta_vs_unmodified`` (``ΔiRT``) linkage and zero-shot rare-PTM holdout tagging.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..curation_yaml import load_curation_yaml
from .schema import (
    MONOMER_CHEMISTRY_SCHEMA,
    PEPTIDE_PROPERTIES_SCHEMA,
    align_table_to_schema,
)

_EMPTY_TERM_RE = re.compile(r"^\[\]-|-\[\]$")
_BRACKET_RE = re.compile(r"\[[^\]]+\]-?")
_UNIMOD_CODE_RE = re.compile(r"UNIMOD:\d+")
_CANONICAL_AA_SET: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: Fixed / sample-prep chemical labels that do not represent endogenous biological PTMs
#: when identifying matched unmodified peptide backbones for ``±PTM`` ``ΔiRT`` pairing.
_NON_BIOLOGICAL_PREP_UNIMODS: frozenset[str] = frozenset(
    {
        "UNIMOD:4",  # Fixed Cys carbamidomethylation
        "UNIMOD:737",  # TMT6plex isobaric tag
        "UNIMOD:2016",  # TMTpro isobaric tag
    }
)
_TMT_UNIMODS: frozenset[str] = frozenset({"UNIMOD:737", "UNIMOD:2016"})

#: Split layout expected inside a fetched PROSPECT PTMs iRT directory.
_PROSPECT_SPLIT_SPECS: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    (
        "train",
        ("train.parquet", "data/train-00000-of-00001.parquet", "prospect-ptms-irt-train.parquet"),
        "train",
        "in_distribution",
    ),
    (
        "val",
        ("val.parquet", "data/val-00000-of-00001.parquet", "prospect-ptms-irt-val.parquet"),
        "validation",
        "in_distribution",
    ),
    (
        "test",
        ("test.parquet", "data/test-00000-of-00001.parquet", "prospect-ptms-irt-test.parquet"),
        "test",
        "in_distribution",
    ),
    (
        "holdout",
        (
            "holdout.parquet",
            "holdout/test-00000-of-00001.parquet",
            "prospect-ptms-irt-holdout.parquet",
        ),
        "test",
        "zero_shot_ptm_holdout",
    ),
)


def load_monomer_chemistry_entries() -> list[dict[str, Any]]:
    """Load canonical chemical monomer & UniMod PTM definitions from YAML (#1790)."""
    path = files("hitlist.data") / "monomer_chemistry.yaml"
    data = load_curation_yaml(path)
    return [dict(item) for item in (data.get("monomers") or [])]


def build_monomer_chemistry_table() -> pa.Table:
    """Build the compact ``monomer_chemistry.parquet`` dimension table (<20 KB, #1790)."""
    entries = load_monomer_chemistry_entries()
    if not entries:
        return pa.Table.from_arrays(
            [pa.array([], type=f.type) for f in MONOMER_CHEMISTRY_SCHEMA],
            schema=MONOMER_CHEMISTRY_SCHEMA,
        )
    cols: dict[str, list[Any]] = {f.name: [] for f in MONOMER_CHEMISTRY_SCHEMA}
    for entry in entries:
        for field in MONOMER_CHEMISTRY_SCHEMA:
            cols[field.name].append(entry[field.name])
    tbl = pa.Table.from_arrays(
        [pa.array(cols[f.name], type=f.type) for f in MONOMER_CHEMISTRY_SCHEMA],
        schema=MONOMER_CHEMISTRY_SCHEMA,
    )
    return align_table_to_schema(tbl, "monomer_chemistry.parquet")


def normalize_prospect_proforma(
    raw_seq: str,
) -> tuple[str, str, list[str], bool, bool]:
    """Normalize a PROSPECT ``modified_sequence`` string to canonical ProForma 2.0 (#1790).

    Returns ``(peptide_base, peptide_proforma, sorted_unimod_ids, is_tmt_labeled, has_bio_ptm)``.
    Strips PROSPECT's empty terminal markers (``[]-...-[]``) while keeping every
    ``[UNIMOD:*]`` annotation verbatim. Returns ``("", "", [], False, False)`` if the
    stripped backbone contains non-canonical amino acid characters or is empty.
    """
    s = str(raw_seq or "").strip()
    if not s:
        return "", "", [], False, False
    # Strip empty terminal markers repeatedly in case both ends carry []- / -[].
    cleaned = _EMPTY_TERM_RE.sub("", s)
    cleaned = _EMPTY_TERM_RE.sub("", cleaned).strip()
    if not cleaned:
        return "", "", [], False, False
    base = _BRACKET_RE.sub("", cleaned).replace("-", "").strip().upper()
    if not base or bool(set(base) - _CANONICAL_AA_SET):
        return "", "", [], False, False
    unimods = sorted(set(_UNIMOD_CODE_RE.findall(cleaned)))
    is_tmt = any(code in _TMT_UNIMODS for code in unimods)
    has_bio_ptm = any(code not in _NON_BIOLOGICAL_PREP_UNIMODS for code in unimods)
    return base, cleaned, unimods, is_tmt, has_bio_ptm


def _resolve_prospect_split_files(
    prospect_dir: Path,
    *,
    include_holdout: bool = True,
) -> list[tuple[str, Path, str, str]]:
    """Locate available PROSPECT PTMs iRT Parquet split files under ``prospect_dir``."""
    found: list[tuple[str, Path, str, str]] = []
    for split_key, candidates, target_split, eval_regime in _PROSPECT_SPLIT_SPECS:
        if split_key == "holdout" and not include_holdout:
            continue
        for rel in candidates:
            cand = prospect_dir / rel
            if cand.is_file():
                found.append((split_key, cand, target_split, eval_regime))
                break
    return found


def build_peptide_properties_from_prospect(
    prospect_dir: Path | str,
    out_path: Path | str,
    *,
    include_holdout: bool = True,
    obs_id_start: int = 1,
    batch_size: int = 200_000,
    max_rows_per_split: int | None = None,
    monomer_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Stream PROSPECT PTMs iRT Parquet splits into ``peptide_properties.parquet`` (#1790).

    Links biological-PTM observations to an exact unmodified backbone counterpart
    (``matched_unmodified_obs_id`` + ``delta_vs_unmodified = iRT_mod - iRT_unmod``)
    strictly within the same ``(split, eval_regime, is_tmt_labeled, peptide)`` so
    TMT labeling offsets are never confounded with biological PTM shifts and no
    cross-split foreign keys are introduced.
    """
    src_root = Path(prospect_dir)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    split_files = _resolve_prospect_split_files(src_root, include_holdout=include_holdout)
    if not split_files:
        raise FileNotFoundError(
            f"No PROSPECT PTMs iRT Parquet files found under {src_root} "
            "(expected train/val/test/holdout.parquet or prospect-ptms-irt-*.parquet)"
        )

    known_monomers = (
        monomer_ids
        if monomer_ids is not None
        else frozenset(e["monomer_id"] for e in load_monomer_chemistry_entries())
    )

    next_obs_id = int(obs_id_start)
    total_rows = 0
    paired_rows = 0
    counts_by_split: dict[str, int] = {}
    counts_by_regime: dict[str, int] = {}
    unimod_counts: dict[str, int] = {}

    writer = pq.ParquetWriter(target, PEPTIDE_PROPERTIES_SCHEMA, compression="zstd")
    try:
        for split_key, src_path, target_split, eval_regime in split_files:
            pf = pq.ParquetFile(src_path)
            avail_cols = set(pf.schema_arrow.names)
            read_cols = [
                c
                for c in (
                    "raw_file",
                    "scan_number",
                    "modified_sequence",
                    "retention_time",
                    "indexed_retention_time",
                    "package",
                )
                if c in avail_cols
            ]

            # Pass 1 (lightweight): assign deterministic obs_ids to valid rows and pick
            # one median-closest unmodified reference per (is_tmt_labeled, peptide) in this split.
            unmod_candidates: dict[tuple[bool, str], list[tuple[int, float]]] = {}
            split_obs_start = next_obs_id
            split_valid_count = 0
            raw_seen = 0

            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                b_n = batch.num_rows
                if max_rows_per_split is not None and raw_seen >= max_rows_per_split:
                    break
                if max_rows_per_split is not None and raw_seen + b_n > max_rows_per_split:
                    batch = batch.slice(0, max_rows_per_split - raw_seen)
                    b_n = batch.num_rows
                raw_seen += b_n

                seqs = batch.column("modified_sequence").to_pylist()
                irts = batch.column("indexed_retention_time").to_pylist()
                for seq_raw, irt_raw in zip(seqs, irts, strict=True):
                    if irt_raw is None:
                        continue
                    irt_v = float(irt_raw)
                    if not math.isfinite(irt_v):
                        continue
                    base, _pf, unimods, is_tmt, has_bio = normalize_prospect_proforma(seq_raw)
                    if not base:
                        continue
                    if any(u not in known_monomers for u in unimods):
                        continue
                    oid = next_obs_id
                    next_obs_id += 1
                    split_valid_count += 1
                    if not has_bio:
                        unmod_candidates.setdefault((is_tmt, base), []).append((oid, irt_v))

            # Select deterministic median-closest unmodified representative per (is_tmt, peptide).
            unmod_ref: dict[tuple[bool, str], tuple[int, float]] = {}
            for key, cand_list in unmod_candidates.items():
                if len(cand_list) == 1:
                    unmod_ref[key] = cand_list[0]
                else:
                    med = float(np.median([v for _, v in cand_list]))
                    unmod_ref[key] = min(cand_list, key=lambda pair: (abs(pair[1] - med), pair[0]))
            unmod_candidates.clear()

            # Pass 2: stream exact aligned Arrow batches to disk with matched ±PTM linkage.
            cur_oid = split_obs_start
            raw_seen = 0
            row_idx = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                b_n = batch.num_rows
                if max_rows_per_split is not None and raw_seen >= max_rows_per_split:
                    break
                if max_rows_per_split is not None and raw_seen + b_n > max_rows_per_split:
                    batch = batch.slice(0, max_rows_per_split - raw_seen)
                    b_n = batch.num_rows
                raw_seen += b_n

                seqs = batch.column("modified_sequence").to_pylist()
                irts = batch.column("indexed_retention_time").to_pylist()
                rts = (
                    batch.column("retention_time").to_pylist()
                    if "retention_time" in read_cols
                    else [None] * b_n
                )
                rfiles = (
                    batch.column("raw_file").to_pylist() if "raw_file" in read_cols else [""] * b_n
                )
                scans = (
                    batch.column("scan_number").to_pylist()
                    if "scan_number" in read_cols
                    else [None] * b_n
                )
                pkgs = batch.column("package").to_pylist() if "package" in read_cols else [""] * b_n

                cols: dict[str, list[Any]] = {f.name: [] for f in PEPTIDE_PROPERTIES_SCHEMA}
                for seq_raw, irt_raw, rt_raw, rf_raw, sc_raw, pkg_raw in zip(
                    seqs, irts, rts, rfiles, scans, pkgs, strict=True
                ):
                    row_idx += 1
                    if irt_raw is None:
                        continue
                    irt_v = float(irt_raw)
                    if not math.isfinite(irt_v):
                        continue
                    base, pf_str, unimods, is_tmt, has_bio = normalize_prospect_proforma(seq_raw)
                    if not base or any(u not in known_monomers for u in unimods):
                        continue
                    oid = cur_oid
                    cur_oid += 1

                    matched_oid: int | None = None
                    delta_v: float | None = None
                    if has_bio:
                        ref = unmod_ref.get((is_tmt, base))
                        if ref is not None:
                            matched_oid = ref[0]
                            delta_v = irt_v - ref[1]
                            paired_rows += 1

                    for u in unimods:
                        unimod_counts[u] = unimod_counts.get(u, 0) + 1

                    rt_val = (
                        float(rt_raw)
                        if rt_raw is not None and math.isfinite(float(rt_raw))
                        else None
                    )
                    scan_val = int(sc_raw) if sc_raw is not None else None
                    rf_str = str(rf_raw or "").strip()
                    pkg_str = str(pkg_raw or "").strip()
                    if not pkg_str and split_key == "holdout":
                        pkg_str = "prospect_ptms_holdout"

                    cols["obs_id"].append(oid)
                    cols["dataset_id"].append("prospect_ptms_irt")
                    cols["source_record_id"].append(f"prospect_ptms_irt:{split_key}:{row_idx}")
                    cols["raw_file"].append(rf_str)
                    cols["scan_number"].append(scan_val)
                    cols["package_name"].append(pkg_str)
                    cols["split"].append(target_split)
                    cols["eval_regime"].append(eval_regime)
                    cols["peptide"].append(base)
                    cols["peptide_proforma"].append(pf_str)
                    cols["chem_notation"].append("")
                    cols["topology"].append("linear")
                    cols["is_tmt_labeled"].append(is_tmt)
                    cols["has_biological_ptm"].append(has_bio)
                    cols["ptm_unimod_ids"].append(unimods)
                    cols["precursor_charge"].append(None)
                    cols["property_name"].append("irt")
                    cols["value"].append(irt_v)
                    cols["retention_time_min"].append(rt_val)
                    cols["qualifier"].append("=")
                    cols["unit"].append("irt")
                    cols["solvent_or_ph"].append("rp_lc_0.1pct_fa")
                    cols["matched_unmodified_obs_id"].append(matched_oid)
                    cols["delta_vs_unmodified"].append(delta_v)

                if cols["obs_id"]:
                    out_tbl = pa.Table.from_arrays(
                        [pa.array(cols[f.name], type=f.type) for f in PEPTIDE_PROPERTIES_SCHEMA],
                        schema=PEPTIDE_PROPERTIES_SCHEMA,
                    )
                    writer.write_table(out_tbl)

            assert cur_oid == split_obs_start + split_valid_count
            total_rows += split_valid_count
            counts_by_split[target_split] = counts_by_split.get(target_split, 0) + split_valid_count
            counts_by_regime[eval_regime] = counts_by_regime.get(eval_regime, 0) + split_valid_count
    finally:
        writer.close()

    return {
        "n_rows": total_rows,
        "n_paired_ptm_rows": paired_rows,
        "n_unimod_types": len(unimod_counts),
        "counts_by_split": counts_by_split,
        "counts_by_eval_regime": counts_by_regime,
        "unimod_counts": dict(sorted(unimod_counts.items())),
        "out_path": str(target),
    }


def resolve_prospect_ptms_dir(explicit: Path | str | None = None) -> Path | None:
    """Resolve a local PROSPECT PTMs iRT directory if present on disk (#1790)."""
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_dir() else None
    from ..downloads import data_dir

    cand = data_dir() / "peptide_properties" / "prospect_ptms_irt"
    if cand.is_dir() and _resolve_prospect_split_files(cand):
        return cand
    return None


def summarize_monomer_chemistry_manifest(
    table: pa.Table | None,
) -> Mapping[str, Any]:
    """Return compact manifest metadata describing ``monomer_chemistry.parquet``."""
    if table is None or table.num_rows == 0:
        return {"n_monomers": 0, "n_amino_acids": 0, "n_ptms": 0}
    kinds = table.column("kind").to_pylist()
    return {
        "n_monomers": int(table.num_rows),
        "n_amino_acids": sum(1 for k in kinds if k == "amino_acid"),
        "n_ptms": sum(1 for k in kinds if k == "ptm"),
    }
