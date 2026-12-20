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

"""Host-proteome registry (``proteomes.parquet``) and deterministic 1:1 host flanks (#991).

Eliminates unsafe peptide-only joins against multi-species ``peptide_mappings.parquet``
and surfaces silent empty-vs-real flank artifacts per cohort.

Tables written into each bundle alongside ``peptide_mappings.parquet``:

- ``proteomes.parquet`` — host reference proteome registry mapping
  ``proteome_id`` -> ``(species, taxon_id, source, fasta_path, sha256,
  n_proteins, n_peptides_mapped)``.
- ``primary_flanks.parquet`` — deterministic 1:1
  ``(peptide, proteome_id) -> (n_flank, c_flank, protein_id, gene_name,
  gene_id, transcript_id, is_canonical_transcript, position, n_mappings)``
  selected via canonical-transcript tie-breaking and sorted by
  ``(proteome_id, peptide)`` for millisecond predicate pushdown.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .bundle_tables import (
    _resolve_row_proteome_species,
    _str_series,
)
from .dataset import bundle_path, dataset_path, dataset_snapshot
from .downloads import data_dir, list_proteomes, lookup_proteome
from .ligand_types import single_chain_exclusion_mask
from .parquet_io import atomic_write_parquet

_PROTEOME_REGISTRY_COLUMNS: tuple[str, ...] = (
    "proteome_id",
    "species",
    "taxon_id",
    "source",
    "fasta_path",
    "sha256",
    "n_proteins",
    "n_peptides_mapped",
)

_PRIMARY_FLANK_COLUMNS: tuple[str, ...] = (
    "peptide",
    "proteome_id",
    "n_flank",
    "c_flank",
    "protein_id",
    "gene_name",
    "gene_id",
    "transcript_id",
    "is_canonical_transcript",
    "position",
    "n_mappings",
)

_CANONICAL_PEPTIDE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

_HOST_TAXON_IDS: dict[str, int] = {
    "Homo sapiens": 9606,
    "Mus musculus": 10090,
    "Rattus norvegicus": 10116,
    "Gallus gallus": 9031,
    "Macaca mulatta": 9544,
    "Sus scrofa": 9823,
    "Equus caballus": 9796,
    "Sarcophilus harrisii": 9305,
    "Pan troglodytes": 9598,
    "Felis catus": 9685,
    "Pteropus alecto": 9402,
    "Myotis lucifugus": 59463,
    "Ovis aries": 9940,
    "Capra hircus": 9925,
    "Anas platyrhynchos": 8840,
    "Xenopus laevis": 8355,
    "Ailuropoda melanoleuca": 9646,
    "Oryctolagus cuniculus": 9986,
    "Callithrix jacchus": 9483,
    "Bos taurus": 9913,
    "Canis lupus": 9615,
    "Canis lupus familiaris": 9615,
}


HOST_PROTEIN_FILE = "host_protein_sequences.parquet"
HOST_PROTEIN_COLUMNS = ("proteome_id", "protein_id", "sequence", "sequence_sha256")

#: Explicit flank/mapping resolution categories surfaced by ``attach_host_flanks``
#: and ``load_host_protein_context`` so downstream consumers (e.g. Presto) can
#: distinguish true protein-terminus empty flanks from missing-proteome or
#: unmapped peptides.
FLANK_STATUS_VALUES: tuple[str, ...] = (
    "mapped_internal",
    "mapped_n_terminus",
    "mapped_c_terminus",
    "mapped_both_termini",
    "unmapped_proteome_available",
    "unmapped_proteome_unavailable",
    "reference_unavailable",
    "coordinate_mismatch",
)


def mapped_host_sequences(proteome_id, mappings, index, *, include_non_host: bool = True):
    """Capture mapped source-protein sequences and SHA-256 digests for this mapping pass.

    By default (``include_non_host=True``), captures sequences for both vertebrate
    host proteomes and non-host / pathogen proteomes (e.g. SARS-CoV-2, Influenza A,
    M. tuberculosis, EBV, CMV, HIV) so every mapped peptide can verify its source
    protein coordinates and termini without needing local FASTA files. Set
    ``include_non_host=False`` to restrict capture to :data:`_HOST_TAXON_IDS`.
    """
    if not proteome_id or mappings.empty:
        return []
    if not include_non_host and proteome_id not in _HOST_TAXON_IDS:
        return []
    records = []
    for protein_id in sorted(mappings["protein_id"].dropna().unique()):
        sequence = index.proteins[protein_id]
        digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        records.append((proteome_id, protein_id, sequence, digest))
    return records


def _file_sha256_and_proteins(path: Path) -> tuple[str, int]:
    """Compute SHA-256 and FASTA header count (``>`` lines) in one streaming pass."""
    digest = hashlib.sha256()
    n_proteins = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            n_proteins += chunk.count(b"\n>")
        # Handle first line starting with ">"
    with path.open("rb") as fh:
        if fh.read(1) == b">":
            n_proteins += 1
    return digest.hexdigest(), n_proteins


def _relative_or_str(path_str: str, root: Path | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if root is not None:
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            pass
    return str(p)


def build_proteomes_registry(
    mappings_df: pd.DataFrame | None = None,
    *,
    mappings_meta: dict | None = None,
    manifest_proteomes: dict | None = None,
    root: Path | None = None,
    hash_fastas: bool = True,
) -> pd.DataFrame:
    """Build ``proteomes.parquet`` indexing every proteome present in mappings/metadata (#991)."""
    if manifest_proteomes is None:
        try:
            manifest_proteomes = list_proteomes()
        except Exception:
            manifest_proteomes = {}
    resolved_root = Path(root) if root is not None else data_dir()

    # Map normalized species/label -> manifest entry
    manifest_by_key: dict[str, dict] = {}
    for key, entry in (manifest_proteomes or {}).items():
        if isinstance(entry, dict):
            manifest_by_key[str(key)] = entry
            manifest_by_key[str(key).lower()] = entry
            if entry.get("upid"):
                manifest_by_key[str(entry["upid"])] = entry

    mapped_stats: dict[str, dict[str, Any]] = {}
    if mappings_df is not None and not mappings_df.empty:
        prot_col = "proteome" if "proteome" in mappings_df.columns else "proteome_id"
        if prot_col in mappings_df.columns and "peptide" in mappings_df.columns:
            prot_s = mappings_df[prot_col].astype("string").fillna("").str.strip()
            pep_s = mappings_df["peptide"].astype("string").fillna("").str.strip()
            src_s = (
                mappings_df["proteome_source"].astype("string").fillna("").str.strip()
                if "proteome_source" in mappings_df.columns
                else pd.Series("", index=mappings_df.index, dtype="string")
            )
            protein_s = (
                mappings_df["protein_id"].astype("string").fillna("").str.strip()
                if "protein_id" in mappings_df.columns
                else pd.Series("", index=mappings_df.index, dtype="string")
            )
            work = pd.DataFrame(
                {
                    "proteome_id": prot_s,
                    "peptide": pep_s,
                    "source": src_s,
                    "protein_id": protein_s,
                }
            )
            work = work[work["proteome_id"].ne("")]
            if not work.empty:
                work["source"] = work["source"].mask(work["source"].eq(""), pd.NA)
                work["protein_id"] = work["protein_id"].mask(work["protein_id"].eq(""), pd.NA)
                work["peptide"] = work["peptide"].mask(work["peptide"].eq(""), pd.NA)
                agg = work.groupby("proteome_id", sort=False, observed=True).agg(
                    source=("source", "first"),
                    n_proteins_observed=("protein_id", "nunique"),
                    n_peptides_mapped=("peptide", "nunique"),
                )
                for pid, src_val, n_prot, n_pep in zip(
                    agg.index.tolist(),
                    agg["source"].tolist(),
                    agg["n_proteins_observed"].tolist(),
                    agg["n_peptides_mapped"].tolist(),
                    strict=True,
                ):
                    first_src = "" if pd.isna(src_val) else str(src_val)
                    mapped_stats[str(pid)] = {
                        "source": first_src,
                        "n_proteins_observed": int(n_prot),
                        "n_peptides_mapped": int(n_pep),
                    }

    # Include proteomes searched with 0 matches from peptide_mappings_meta.json
    per_proteome = (mappings_meta or {}).get("per_proteome") or {}
    all_ids = sorted(set(mapped_stats) | {str(k) for k in per_proteome})
    if not all_ids:
        return pd.DataFrame(columns=list(_PROTEOME_REGISTRY_COLUMNS))

    rows = []
    for pid in all_ids:
        stat = mapped_stats.get(pid, {})
        meta_entry = per_proteome.get(pid, {}) if isinstance(per_proteome, dict) else {}
        man_entry = manifest_by_key.get(pid) or manifest_by_key.get(pid.lower()) or {}

        reg_entry = None
        try:
            reg_entry = lookup_proteome(pid)
        except Exception:
            reg_entry = None

        species_name = pid
        if isinstance(reg_entry, dict) and reg_entry.get("canonical_species"):
            species_name = str(reg_entry["canonical_species"])
        elif man_entry.get("species"):
            species_name = str(man_entry["species"])

        taxon_id = pd.NA
        raw_tax = man_entry.get("taxon_id") or man_entry.get("expected_taxon_id")
        if raw_tax is None and isinstance(reg_entry, dict):
            raw_tax = reg_entry.get("expected_taxon_id") or reg_entry.get("taxon_id")
        if raw_tax is None:
            raw_tax = _HOST_TAXON_IDS.get(species_name) or _HOST_TAXON_IDS.get(pid)
        if raw_tax is not None:
            try:
                taxon_id = int(raw_tax)
            except (TypeError, ValueError):
                taxon_id = pd.NA

        source = str(stat.get("source") or "")
        if not source:
            if man_entry.get("source"):
                source = str(man_entry["source"])
            elif isinstance(reg_entry, dict):
                if reg_entry.get("kind") == "ensembl":
                    rel = reg_entry.get("release", "")
                    source = f"ensembl:{rel}" if rel else "ensembl"
                elif reg_entry.get("proteome_id"):
                    source = f"uniprot:{reg_entry['proteome_id']}"

        fasta_raw = str(man_entry.get("path") or man_entry.get("url") or "")
        sha256 = str(man_entry.get("sha256") or "")
        n_proteins = int(man_entry.get("n_proteins") or 0)

        if fasta_raw:
            fasta_p = Path(fasta_raw)
            if fasta_p.is_file() and hash_fastas and (not sha256 or n_proteins == 0):
                try:
                    computed_sha, computed_n = _file_sha256_and_proteins(fasta_p)
                    if not sha256:
                        sha256 = computed_sha
                    if n_proteins == 0:
                        n_proteins = computed_n
                except OSError:
                    pass
            fasta_rel = _relative_or_str(fasta_raw, resolved_root)
        else:
            fasta_rel = ""

        if n_proteins == 0:
            n_proteins = int(stat.get("n_proteins_observed") or 0)

        n_peptides_mapped = int(
            stat["n_peptides_mapped"]
            if "n_peptides_mapped" in stat
            else (meta_entry.get("peptides_matched") or 0)
        )
        rows.append(
            {
                "proteome_id": pid,
                "species": species_name,
                "taxon_id": taxon_id,
                "source": source,
                "fasta_path": fasta_rel,
                "sha256": sha256,
                "n_proteins": n_proteins,
                "n_peptides_mapped": n_peptides_mapped,
            }
        )

    df = pd.DataFrame(rows, columns=list(_PROTEOME_REGISTRY_COLUMNS))
    df["taxon_id"] = pd.to_numeric(df["taxon_id"], errors="coerce").astype("Int64")
    df["n_proteins"] = df["n_proteins"].astype("int64")
    df["n_peptides_mapped"] = df["n_peptides_mapped"].astype("int64")
    return df.sort_values("proteome_id", kind="mergesort").reset_index(drop=True)


def build_primary_flanks_table(mappings_df: pd.DataFrame) -> pd.DataFrame:
    """Select one deterministic canonical-isoform flank row per ``(peptide, proteome_id)`` (#991).

    Tie-breaking order (highest priority first):
    1. ``is_canonical_transcript == True``
    2. ``gene_biotype == "protein_coding"``
    3. Non-empty ``gene_name``
    4. Longer total flank context ``len(n_flank) + len(c_flank)``
    5. Lexicographic ``(protein_id, position, n_flank, c_flank)``
    """
    if mappings_df is None or mappings_df.empty:
        return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))

    prot_col = "proteome" if "proteome" in mappings_df.columns else "proteome_id"
    if "peptide" not in mappings_df.columns or prot_col not in mappings_df.columns:
        return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))

    work = pd.DataFrame(index=mappings_df.index)
    work["peptide"] = _str_series(mappings_df, "peptide")
    work["proteome_id"] = _str_series(mappings_df, prot_col)
    work["n_flank"] = _str_series(mappings_df, "n_flank")
    work["c_flank"] = _str_series(mappings_df, "c_flank")
    work["protein_id"] = _str_series(mappings_df, "protein_id")
    work["gene_name"] = _str_series(mappings_df, "gene_name")
    work["gene_id"] = _str_series(mappings_df, "gene_id")
    work["transcript_id"] = _str_series(mappings_df, "transcript_id")
    work["is_canonical_transcript"] = (
        mappings_df["is_canonical_transcript"].fillna(False).astype(bool)
        if "is_canonical_transcript" in mappings_df.columns
        else False
    )
    work["position"] = (
        pd.to_numeric(mappings_df["position"], errors="coerce").fillna(-1).astype("int64")
        if "position" in mappings_df.columns
        else np.int64(-1)
    )
    biotype = _str_series(mappings_df, "gene_biotype")

    valid = work["peptide"].ne("") & work["proteome_id"].ne("")
    work = work[valid].copy()
    if work.empty:
        return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))
    biotype = biotype[valid]

    # Sort descending on preference booleans/lengths, ascending on deterministic tie-breakers.
    work["_rank_canon"] = (~work["is_canonical_transcript"]).astype(np.int8)
    work["_rank_coding"] = (biotype != "protein_coding").astype(np.int8)
    work["_rank_gene"] = work["gene_name"].eq("").astype(np.int8)
    work["_rank_flank_len"] = -(
        work["n_flank"].str.len().to_numpy(dtype=np.int16)
        + work["c_flank"].str.len().to_numpy(dtype=np.int16)
    )

    work = work.sort_values(
        [
            "proteome_id",
            "peptide",
            "_rank_canon",
            "_rank_coding",
            "_rank_gene",
            "_rank_flank_len",
            "protein_id",
            "position",
            "n_flank",
            "c_flank",
        ],
        kind="mergesort",
        na_position="last",
    )
    # Compute n_mappings directly from sorted (proteome_id, peptide) run-lengths (#63),
    # eliminating both a second groupby()/merge() and a hash-based duplicated() pass.
    prot_arr = work["proteome_id"].to_numpy()
    pep_arr = work["peptide"].to_numpy()
    if len(work) == 1:
        first_positions = np.array([0], dtype=np.intp)
    else:
        changed = (pep_arr[1:] != pep_arr[:-1]) | (prot_arr[1:] != prot_arr[:-1])
        first_positions = np.concatenate(([0], np.flatnonzero(changed) + 1))
    run_lengths = np.diff(np.append(first_positions, len(work))).astype(np.int64)
    primary = (
        work.iloc[first_positions]
        .drop(columns=["_rank_canon", "_rank_coding", "_rank_gene", "_rank_flank_len"])
        .reset_index(drop=True)
    )
    primary["n_mappings"] = run_lengths
    return primary[list(_PRIMARY_FLANK_COLUMNS)]


def proteomes_path(*, root=None, bundle: str | Path | None = None) -> Path:
    """Path to ``proteomes.parquet`` in the active or specified bundle."""
    if bundle is not None:
        return bundle_path("proteomes", bundle=bundle)
    return dataset_path("proteomes.parquet", root=data_dir() if root is None else root)


def primary_flanks_path(*, root=None, bundle: str | Path | None = None) -> Path:
    """Path to ``primary_flanks.parquet`` in the active or specified bundle."""
    if bundle is not None:
        return bundle_path("primary_flanks", bundle=bundle)
    return dataset_path("primary_flanks.parquet", root=data_dir() if root is None else root)


@dataset_snapshot()
def load_proteomes(
    *,
    bundle: str | Path | None = None,
    root=None,
    species: str | None = None,
    compute_if_missing: bool = False,
) -> pd.DataFrame:
    """Load the host-proteome registry table (``proteomes.parquet``) (#991)."""
    path = proteomes_path(root=root, bundle=bundle)
    if path.exists():
        df = pd.read_parquet(path)
    elif compute_if_missing:
        base = path.parent
        mp = base / "peptide_mappings.parquet"
        mm = base / "peptide_mappings_meta.json"
        mappings_df = pd.read_parquet(mp) if mp.exists() else pd.DataFrame()
        meta = json.loads(mm.read_text(encoding="utf-8")) if mm.exists() else {}
        df = build_proteomes_registry(
            mappings_df,
            mappings_meta=meta,
            root=data_dir() if root is None else Path(root),
        )
    else:
        raise FileNotFoundError(
            f"{path} does not exist. Rebuild with `hitlist build` or pass compute_if_missing=True."
        )
    if species is not None and not df.empty:
        df = df[(df["species"] == species) | (df["proteome_id"] == species)]
    return df.reset_index(drop=True)


@dataset_snapshot()
def load_primary_flanks(
    *,
    bundle: str | Path | None = None,
    root=None,
    proteome_id: str | Iterable[str] | None = None,
    peptides: Iterable[str] | None = None,
    compute_if_missing: bool = False,
) -> pd.DataFrame:
    """Load deterministic 1:1 ``primary_flanks.parquet`` with optional PyArrow pushdown (#991)."""
    path = primary_flanks_path(root=root, bundle=bundle)
    prot_list: list[str] | None = None
    if proteome_id is not None:
        if isinstance(proteome_id, str):
            prot_list = [proteome_id]
        else:
            prot_list = sorted({str(p).strip() for p in proteome_id if p and str(p).strip()})

    peptide_list = None
    if peptides is not None:
        peptide_list = (
            [peptides]
            if isinstance(peptides, str)
            else sorted({str(p).strip() for p in peptides if p})
        )
        if not peptide_list:
            return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))

    if path.exists():
        filters = [("peptide", "in", peptide_list)] if peptide_list is not None else []
        if prot_list is not None:
            if not prot_list:
                return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))
            filters.append(("proteome_id", "in", prot_list))
        df = pd.read_parquet(path, filters=filters or None)
    elif compute_if_missing:
        mp = path.parent / "peptide_mappings.parquet"
        if not mp.exists():
            return pd.DataFrame(columns=list(_PRIMARY_FLANK_COLUMNS))
        filters = [("proteome", "in", prot_list)] if prot_list is not None else []
        if peptide_list is not None:
            filters.append(("peptide", "in", peptide_list))
        df = build_primary_flanks_table(pd.read_parquet(mp, filters=filters or None))
    else:
        raise FileNotFoundError(
            f"{path} does not exist. Rebuild with `hitlist build` or pass compute_if_missing=True."
        )

    return df.reset_index(drop=True)


def _available_proteome_ids(
    *,
    primary_flanks: pd.DataFrame | None = None,
    bundle: str | Path | None = None,
    root=None,
    available_proteomes: Iterable[str] | None = None,
) -> frozenset[str]:
    """Return proteome_ids known to be searched/available in the active bundle."""
    if available_proteomes is not None:
        return frozenset(str(p).strip() for p in available_proteomes if p and str(p).strip())
    avail: set[str] = set()
    if primary_flanks is not None and not primary_flanks.empty:
        pcol = "proteome_id" if "proteome_id" in primary_flanks.columns else "proteome"
        if pcol in primary_flanks.columns:
            avail.update(
                p for p in primary_flanks[pcol].astype("string").dropna().str.strip().unique() if p
            )
    if bundle is not None or root is not None:
        try:
            reg_path = proteomes_path(root=root, bundle=bundle)
        except Exception:
            reg_path = None
        if reg_path is not None and reg_path.is_file():
            reg = pd.read_parquet(reg_path, columns=["proteome_id"])
            avail.update(
                p for p in reg["proteome_id"].astype("string").dropna().str.strip().unique() if p
            )
    return frozenset(avail)


@dataset_snapshot()
def load_host_protein_context(peptides, *, proteome_id="Homo sapiens", bundle=None, root=None):
    """Resolve a primary source-protein mapping from one bundle. Positions are zero-based.

    Supports both vertebrate host proteomes and non-host / pathogen proteomes
    present in the bundle. Returns one row per distinct requested peptide. The
    reference is the sequence captured when mapping that bundle. Unmapped
    peptides and historical bundles without sequences retain unknown terminal
    flags. Mapping multiplicity stays independent of sequence verification.
    """
    proteome_id = str(proteome_id or "").strip()
    if not proteome_id:
        raise ValueError("proteome_id must be a non-empty string")
    if isinstance(peptides, str):
        peptides = [peptides]
    requested = pd.DataFrame({"peptide": pd.Series(list(dict.fromkeys(peptides)), dtype="string")})
    directory = bundle_path(None, bundle=bundle, root=root, allow_legacy=True)
    primary = load_primary_flanks(
        bundle=directory, proteome_id=proteome_id, peptides=requested.peptide
    )
    frame = requested.merge(primary, on="peptide", how="left", validate="one_to_one")
    protein_path = directory / HOST_PROTEIN_FILE
    ids = frame["protein_id"].dropna().unique().tolist()
    proteins: dict[str, str] = {}
    if protein_path.is_file() and ids:
        selected = pd.read_parquet(
            protein_path, filters=[("proteome_id", "==", proteome_id), ("protein_id", "in", ids)]
        )
        for pid, seq_val, sha_val in zip(
            selected["protein_id"].tolist(),
            selected["sequence"].tolist(),
            selected["sequence_sha256"].tolist(),
            strict=True,
        ):
            seq_str = str(seq_val)
            if pid in proteins or hashlib.sha256(seq_str.encode("ascii")).hexdigest() != sha_val:
                raise ValueError(f"Conflicting or corrupt host reference {pid}")
            proteins[pid] = seq_str

    avail_prots = _available_proteome_ids(primary_flanks=primary, bundle=directory)
    proteome_available = proteome_id in avail_prots

    statuses, flank_statuses, starts, ends = [], [], [], []
    for peptide_val, pid, pos_val in zip(
        frame["peptide"].tolist(),
        frame["protein_id"].tolist(),
        frame["position"].tolist(),
        strict=True,
    ):
        seq = proteins.get(pid)
        start = end = pd.NA
        if pd.isna(pid):
            status = "unmapped"
            fstatus = (
                "unmapped_proteome_available"
                if proteome_available
                else "unmapped_proteome_unavailable"
            )
        elif seq is None:
            status = "reference_unavailable"
            fstatus = "reference_unavailable"
        elif (
            pd.isna(pos_val)
            or int(pos_val) < 0
            or not seq.startswith(str(peptide_val), int(pos_val))
        ):
            status = "coordinate_mismatch"
            fstatus = "coordinate_mismatch"
        else:
            pos_int = int(pos_val)
            pep_str = str(peptide_val)
            status = "verified"
            start = pos_int == 0
            end = pos_int + len(pep_str) == len(seq)
            if start and end:
                fstatus = "mapped_both_termini"
            elif start:
                fstatus = "mapped_n_terminus"
            elif end:
                fstatus = "mapped_c_terminus"
            else:
                fstatus = "mapped_internal"
        statuses.append(status)
        flank_statuses.append(fstatus)
        starts.append(start)
        ends.append(end)
    frame["proteome_id"] = proteome_id
    frame["reference_status"] = pd.array(statuses, dtype="string")
    frame["flank_status"] = pd.array(flank_statuses, dtype="string")
    frame["protein_sequence"] = (
        frame["protein_id"]
        .map(proteins)
        .astype("string")
        .where(frame.reference_status.eq("verified"))
    )
    frame["at_protein_n_terminus"] = pd.array(starts, dtype="boolean")
    frame["at_protein_c_terminus"] = pd.array(ends, dtype="boolean")
    frame["n_mappings"] = frame["n_mappings"].fillna(0).astype("int64")
    return frame


def attach_host_flanks(
    df: pd.DataFrame,
    *,
    primary_flanks: pd.DataFrame | None = None,
    bundle: str | Path | None = None,
    root=None,
    host_proteome: str | None = None,
    compute_if_missing: bool = True,
    available_proteomes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Attach host-proteome-matched primary ``(n_flank, c_flank)`` columns to ``df`` (#991).

    Never joins on ``peptide`` alone: every row's host proteome is resolved from
    ``host_proteome`` or ``(source_species, source_organism, species, mhc_species)``
    and matched strictly on ``(peptide, proteome_id)``. Emits explicit
    ``flank_status`` distinguishing internal mappings, protein N/C termini,
    unmapped peptides in an available proteome, and missing-proteome rows.
    """
    out = df.copy()
    if out.empty:
        for col in (
            "primary_proteome_id",
            "primary_protein_id",
            "primary_gene_name",
            "n_flank",
            "c_flank",
            "flank_status",
        ):
            out[col] = pd.Series(dtype="string")
        out["flank_mapped"] = pd.Series(dtype=bool)
        out["has_flank"] = pd.Series(dtype=bool)
        out["n_host_mappings"] = pd.Series(dtype="int64")
        return out

    if host_proteome is not None:
        out["primary_proteome_id"] = pd.Series(str(host_proteome), index=out.index, dtype="string")
    else:
        out["primary_proteome_id"] = _resolve_row_proteome_species(out)

    needed_proteomes = sorted({p for p in out["primary_proteome_id"].unique() if p})
    if primary_flanks is None:
        pf = load_primary_flanks(
            bundle=bundle,
            root=root,
            proteome_id=needed_proteomes,
            compute_if_missing=compute_if_missing,
        )
    else:
        pf = primary_flanks.copy()
        if "proteome" in pf.columns and "proteome_id" not in pf.columns:
            pf = pf.rename(columns={"proteome": "proteome_id"})

    avail_prots = _available_proteome_ids(
        primary_flanks=pf,
        bundle=bundle if primary_flanks is None else None,
        root=root if primary_flanks is None else None,
        available_proteomes=available_proteomes,
    )

    if pf.empty:
        out["primary_protein_id"] = ""
        out["primary_gene_name"] = ""
        out["n_flank"] = ""
        out["c_flank"] = ""
        out["flank_mapped"] = False
        out["has_flank"] = False
        out["flank_status"] = pd.Series(
            np.where(
                out["primary_proteome_id"].isin(avail_prots),
                "unmapped_proteome_available",
                "unmapped_proteome_unavailable",
            ),
            index=out.index,
            dtype="string",
        )
        out["n_host_mappings"] = np.int64(0)
        return out

    pf_small = (
        pf[
            [
                "peptide",
                "proteome_id",
                "protein_id",
                "gene_name",
                "n_flank",
                "c_flank",
                "n_mappings",
            ]
        ]
        .drop_duplicates(subset=["peptide", "proteome_id"], keep="first")
        .rename(
            columns={
                "proteome_id": "primary_proteome_id",
                "protein_id": "primary_protein_id",
                "gene_name": "primary_gene_name",
                "n_mappings": "n_host_mappings",
            }
        )
    )
    pf_small["_flank_mapped"] = True

    # Drop any pre-existing target columns cleanly before merging.
    drop_existing = [
        c
        for c in (
            "primary_protein_id",
            "primary_gene_name",
            "n_flank",
            "c_flank",
            "flank_mapped",
            "has_flank",
            "flank_status",
            "n_host_mappings",
        )
        if c in out.columns
    ]
    if drop_existing:
        out = out.drop(columns=drop_existing)

    # Preserve original index cleanly through merge.
    orig_index = out.index
    merged = out.merge(pf_small, on=["peptide", "primary_proteome_id"], how="left")
    merged.index = orig_index
    for col in ("primary_protein_id", "primary_gene_name", "n_flank", "c_flank"):
        merged[col] = merged[col].astype("string").fillna("")
    mapped = merged.pop("_flank_mapped").fillna(False).astype(bool)
    merged["flank_mapped"] = mapped
    has_n = merged["n_flank"].ne("")
    has_c = merged["c_flank"].ne("")
    merged["has_flank"] = has_n | has_c
    prot_avail = merged["primary_proteome_id"].isin(avail_prots)
    merged["flank_status"] = pd.Series(
        np.select(
            [
                mapped & has_n & has_c,
                mapped & (~has_n) & has_c,
                mapped & has_n & (~has_c),
                mapped & (~has_n) & (~has_c),
                (~mapped) & prot_avail,
            ],
            [
                "mapped_internal",
                "mapped_n_terminus",
                "mapped_c_terminus",
                "mapped_both_termini",
                "unmapped_proteome_available",
            ],
            default="unmapped_proteome_unavailable",
        ),
        index=merged.index,
        dtype="string",
    )
    merged["n_host_mappings"] = merged["n_host_mappings"].fillna(0).astype("int64")
    return merged


@dataset_snapshot()
def load_flanked_ligands(
    *,
    species: str | None = None,
    mhc_class: str | None = "I",
    bundle: str | Path | None = None,
    root=None,
    host_proteome: str | None = None,
    clean: bool = True,
    require_flanks: bool = False,
    min_flank_coverage: float | None = None,
) -> pd.DataFrame:
    """Load MS ligands with host-proteome-matched flanks and cohort flank coverage (#991)."""
    from .curation import normalize_species

    obs_path = (
        bundle_path("observations", bundle=bundle)
        if bundle is not None
        else dataset_path("observations.parquet", root=data_dir() if root is None else root)
    )
    filters = []
    if mhc_class is not None:
        filters.append(("mhc_class", "==", mhc_class))
    if species is not None:
        filters.append(("mhc_species", "==", normalize_species(species)))

    df = pd.read_parquet(obs_path, filters=filters or None)
    if clean and not df.empty:
        pep = _str_series(df, "peptide")
        mask = pep.str.match(_CANONICAL_PEPTIDE_RE, na=False)
        mask &= ~single_chain_exclusion_mask(df)
        for flag in ("has_ptm", "is_potential_contaminant"):
            if flag in df.columns:
                mask &= ~df[flag].fillna(False).astype(bool)
        df = df[mask].copy()

    df = attach_host_flanks(
        df,
        bundle=bundle,
        root=root,
        host_proteome=host_proteome,
        compute_if_missing=True,
    )
    if df.empty:
        df["sample_id"] = pd.Series(dtype="string")
        df["cohort_flank_coverage"] = pd.Series(dtype="float64")
        return df

    # Attach deterministic cohort sample_id and per-cohort flank_coverage.
    if "sample_id" in df.columns and _str_series(df, "sample_id").ne("").all():
        df["sample_id"] = _str_series(df, "sample_id").astype("string")
    else:
        from .bundle_tables import compute_sample_ids

        df["sample_id"] = compute_sample_ids(df, include_curated_conditions=True)

    def _group_flank_cov(group: pd.DataFrame) -> float:
        n_total = group["peptide"].nunique()
        if n_total <= 0:
            return 0.0
        return float(group.loc[group["has_flank"], "peptide"].nunique() / n_total)

    cov = (
        df.groupby("sample_id", sort=False)
        .apply(_group_flank_cov, include_groups=False)
        .rename("cohort_flank_coverage")
    )
    df["cohort_flank_coverage"] = df["sample_id"].map(cov).astype("float64")

    if min_flank_coverage is not None:
        df = df[df["cohort_flank_coverage"] >= float(min_flank_coverage)]
    if require_flanks:
        df = df[df["has_flank"]]
    return df.reset_index(drop=True)


def write_host_flank_tables(
    mappings_df: pd.DataFrame,
    *,
    proteomes_out: Path,
    primary_flanks_out: Path,
    mappings_meta: dict | None = None,
    root: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and atomically write ``proteomes.parquet`` and ``primary_flanks.parquet`` (#991)."""
    proteomes_df = build_proteomes_registry(
        mappings_df,
        mappings_meta=mappings_meta,
        root=root,
    )
    primary_flanks_df = build_primary_flanks_table(mappings_df)
    atomic_write_parquet(proteomes_df, proteomes_out)
    # build_primary_flanks_table already emits rows sorted by ("proteome_id", "peptide").
    atomic_write_parquet(
        primary_flanks_df,
        primary_flanks_out,
        row_group_size=250_000,
    )
    return proteomes_df, primary_flanks_df
