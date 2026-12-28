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

"""Content-deduplicated multi-release proteome pool and fast ``ahocorasick-rs`` mapper (#1740).

Key properties:
- **Content-deduplicated across releases:** Multiple Ensembl releases (e.g., 112 + 75),
  UniProt Swiss-Prot/isoforms, and RefSeq FASTAs collapse onto one row per unique
  ``(species, sequence_sha256)`` in ``proteins.parquet`` with ``source_releases: list<string>``
  and ``is_default_background: bool`` (so negative sampling stays on one coherent canonical
  background while positive flank lookup covers the full union of releases + isoforms).
- **Inverted peptide-side matching via ``ahocorasick-rs``:** Builds a compact Rust
  ``ContiguousNFA`` over the unique peptides and streams unique protein sequences across
  worker threads (GIL released in Rust). Maps 1.57M human peptides against 75k human
  proteins (34.5M AA) in ~8 seconds with 0 bytes of disk index cache.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import ahocorasick_rs
import numpy as np
import pyarrow as pa

from ..proteome import DEFAULT_FLANK, ENSEMBL_CODING_GENE_BIOTYPES
from ..subcellular_localization import (
    HpaSubcellularLookup,
    UniProtSubcellularLookup,
    _merge_annotations,
    _strip_ensembl_version,
    extract_uniprot_accession,
    load_hpa_subcellular_lookup,
    load_uniprot_subcellular_lookup,
)
from .schema import PEPTIDE_MAPPINGS_SCHEMA, PROTEINS_SCHEMA, empty_table

_UNIPROT_PIPE_RE = re.compile(r"^(?:sp|tr)\|([^|\s]+)\|")
_GN_RE = re.compile(r"\bGN=([^\s]+)")
_GENE_RE = re.compile(r"\bgene:([^\s]+)")
_TRANSCRIPT_RE = re.compile(r"\btranscript:([^\s]+)")
_GENE_SYMBOL_RE = re.compile(r"\bgene_symbol:([^\s]+)")
_GENE_BIOTYPE_RE = re.compile(r"\bgene_biotype:([^\s]+)")


@dataclass(frozen=True)
class ProteinRecord:
    """Single protein sequence record prior to cross-release deduplication."""

    accession: str
    sequence: str
    gene_id: str = ""
    gene_name: str = ""
    gene_biotype: str = ""
    transcript_id: str = ""
    is_canonical_transcript: bool = False


@dataclass(frozen=True)
class ProteomeSourceSpec:
    """Declarative source entry for building a content-deduplicated ``proteins.parquet``."""

    release_tag: str
    species: str
    kind: str  # "fasta" | "ensembl" | "records"
    path: Path | None = None
    ensembl_release: int | None = None
    ensembl_species: str | None = None
    records: tuple[ProteinRecord, ...] = ()
    is_default_background: bool = True
    priority: int = 0
    include_all_translated: bool = False


def _parse_fasta_header(header: str) -> tuple[str, str, str, str, str]:
    """Extract ``(accession, gene_id, gene_name, gene_biotype, transcript_id)`` from a FASTA header."""
    first_token = header.split()[0] if header else ""
    m_up = _UNIPROT_PIPE_RE.match(first_token)
    accession = m_up.group(1) if m_up else first_token

    m_gn = _GN_RE.search(header)
    m_sym = _GENE_SYMBOL_RE.search(header)
    gene_name = m_gn.group(1) if m_gn else (m_sym.group(1) if m_sym else "")

    m_gid = _GENE_RE.search(header)
    gene_id = _strip_ensembl_version(m_gid.group(1)) if m_gid else ""

    m_tid = _TRANSCRIPT_RE.search(header)
    transcript_id = _strip_ensembl_version(m_tid.group(1)) if m_tid else ""

    m_bio = _GENE_BIOTYPE_RE.search(header)
    gene_biotype = m_bio.group(1) if m_bio else ""
    return accession, gene_id, gene_name, gene_biotype, transcript_id


def _iter_fasta_records(path: Path) -> Iterable[ProteinRecord]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:  # type: ignore[call-overload]
        header: str | None = None
        chunks: list[str] = []
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None and chunks:
                    acc, gid, gname, bio, tid = _parse_fasta_header(header)
                    seq = "".join(chunks).upper().rstrip("*")
                    if seq:
                        yield ProteinRecord(
                            accession=acc,
                            sequence=seq,
                            gene_id=gid,
                            gene_name=gname,
                            gene_biotype=bio,
                            transcript_id=tid,
                            is_canonical_transcript=True,
                        )
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if header is not None and chunks:
            acc, gid, gname, bio, tid = _parse_fasta_header(header)
            seq = "".join(chunks).upper().rstrip("*")
            if seq:
                yield ProteinRecord(
                    accession=acc,
                    sequence=seq,
                    gene_id=gid,
                    gene_name=gname,
                    gene_biotype=bio,
                    transcript_id=tid,
                    is_canonical_transcript=True,
                )


def _iter_ensembl_records(
    release: int,
    ensembl_species: str,
    *,
    biotypes: Collection[str] | None = ENSEMBL_CODING_GENE_BIOTYPES,
) -> Iterable[ProteinRecord]:
    from pyensembl import EnsemblRelease

    biotype_set = frozenset(biotypes) if biotypes is not None else None
    data = EnsemblRelease(release=release, species=ensembl_species)
    if not data.required_local_files_exist():
        raise FileNotFoundError(
            f"pyensembl data for release={release} species={ensembl_species!r} is not installed"
        )
    # Fast path for all-translated supplementary scans: stream local Ensembl .pep.all.fa.gz
    # directly (~100x faster than iterating 250k pyensembl SQLite transcript ORM objects).
    if biotype_set is None:
        raw_pep_paths = getattr(data, "protein_fasta_paths", None)
        if not raw_pep_paths and callable(getattr(data, "_get_protein_fasta_paths", None)):
            raw_pep_paths = data._get_protein_fasta_paths()
        pep_paths = [Path(p) for p in (raw_pep_paths or ()) if Path(p).is_file()]
        if pep_paths:
            for pep_path in pep_paths:
                yield from _iter_fasta_records(pep_path)
            return

    by_gene: dict[str, list[tuple[int, ProteinRecord]]] = {}
    for transcript in data.transcripts():
        if biotype_set is not None:
            if not transcript.is_protein_coding:
                continue
            gene = transcript.gene
            if gene.biotype not in biotype_set:
                continue
        else:
            if not transcript.protein_id:
                continue
            gene = transcript.gene
        seq = (transcript.protein_sequence or "").upper().rstrip("*")
        if not seq:
            continue
        rec = ProteinRecord(
            accession=str(transcript.protein_id or transcript.transcript_id),
            sequence=seq,
            gene_id=_strip_ensembl_version(str(gene.gene_id or "")),
            gene_name=str(gene.gene_name or ""),
            gene_biotype=str(gene.biotype or ""),
            transcript_id=_strip_ensembl_version(str(transcript.transcript_id or "")),
            is_canonical_transcript=False,
        )
        by_gene.setdefault(rec.gene_id or rec.accession, []).append((len(seq), rec))

    for recs in by_gene.values():
        # Longest translated transcript per gene is marked canonical proxy (matches #141).
        recs.sort(key=lambda item: (-item[0], item[1].transcript_id, item[1].accession))
        canonical_acc = recs[0][1].accession
        for _, rec in recs:
            yield ProteinRecord(
                accession=rec.accession,
                sequence=rec.sequence,
                gene_id=rec.gene_id,
                gene_name=rec.gene_name,
                gene_biotype=rec.gene_biotype,
                transcript_id=rec.transcript_id,
                is_canonical_transcript=(rec.accession == canonical_acc),
            )


def _iter_spec_records(spec: ProteomeSourceSpec) -> Iterable[ProteinRecord]:
    if spec.kind == "records":
        return spec.records
    if spec.kind == "fasta":
        if spec.path is None:
            raise ValueError(f"{spec.release_tag}: fasta spec requires path")
        return _iter_fasta_records(Path(spec.path))
    if spec.kind == "ensembl":
        if spec.ensembl_release is None or not spec.ensembl_species:
            raise ValueError(f"{spec.release_tag}: ensembl spec requires release and species")
        return _iter_ensembl_records(
            spec.ensembl_release,
            spec.ensembl_species,
            biotypes=None if spec.include_all_translated else ENSEMBL_CODING_GENE_BIOTYPES,
        )
    raise ValueError(f"Unsupported ProteomeSourceSpec.kind: {spec.kind!r}")


@dataclass
class _ProteinGroup:
    """Release membership, background status, and coding transcript IDs are sequence-level unions."""

    representative: ProteinRecord
    priority: int
    releases: set[str]
    background: bool
    transcript_ids: set[str]

    @staticmethod
    def rank(priority: int, record: ProteinRecord) -> tuple:
        # Break ties by source fields, never by input order.
        return (
            priority,
            not record.is_canonical_transcript,
            record.accession,
            record.gene_id,
            record.transcript_id,
            record.gene_name,
            record.gene_biotype,
        )

    def include(self, spec: ProteomeSourceSpec, record: ProteinRecord) -> None:
        self.releases.add(spec.release_tag)
        self.background |= spec.is_default_background
        if record.transcript_id:
            self.transcript_ids.add(record.transcript_id)
        if self.rank(spec.priority, record) < self.rank(self.priority, self.representative):
            self.representative = record
            self.priority = spec.priority


def build_deduplicated_proteins(
    sources: Sequence[ProteomeSourceSpec],
    *,
    hpa_path: Path | None = None,
    uniprot_subcell_path: Path | None = None,
    hpa_lookup: HpaSubcellularLookup | None = None,
    uniprot_lookup: UniProtSubcellularLookup | None = None,
) -> pa.Table:
    """Deduplicate (species, sequence) without combining identities across records.

    The lowest priority number wins, then canonical transcripts, accession and
    stable metadata tie breakers. Blank fields remain blank on the chosen record.
    """
    entries: dict[tuple[str, str], _ProteinGroup] = {}
    for spec in sources:
        for rec in _iter_spec_records(spec):
            seq = rec.sequence.strip().upper()
            if not seq:
                continue
            key = (spec.species.strip(), seq)
            if key in entries:
                entries[key].include(spec, rec)
            else:
                entries[key] = _ProteinGroup(
                    rec,
                    spec.priority,
                    {spec.release_tag},
                    spec.is_default_background,
                    {rec.transcript_id} if rec.transcript_id else set(),
                )

    if not entries:
        return empty_table("proteins.parquet")

    resolved_hpa = hpa_lookup
    if resolved_hpa is None and hpa_path is not None and Path(hpa_path).is_file():
        resolved_hpa = load_hpa_subcellular_lookup(hpa_path)
    resolved_up = uniprot_lookup
    if (
        resolved_up is None
        and uniprot_subcell_path is not None
        and Path(uniprot_subcell_path).is_file()
    ):
        resolved_up = load_uniprot_subcellular_lookup(uniprot_subcell_path)

    # Deterministic ordering -> stable int32 protein_id assignment (0 .. N-1).
    ordered = sorted(
        (
            (sp, seq, hashlib.sha256(seq.encode("ascii")).hexdigest(), group)
            for (sp, seq), group in entries.items()
        ),
        key=lambda item: (item[0], item[3].representative.accession, item[2]),
    )

    protein_ids: list[int] = []
    species_col: list[str] = []
    seq_col: list[str] = []
    sha_col: list[str] = []
    len_col: list[int] = []
    acc_col: list[str] = []
    gid_col: list[str] = []
    gname_col: list[str] = []
    bio_col: list[str] = []
    tid_col: list[str] = []
    tids_col: list[list[str]] = []
    canon_col: list[bool] = []
    rel_col: list[list[str]] = []
    bg_col: list[bool] = []
    loc_col: list[str] = []
    prim_loc_col: list[str] = []

    for pid, (sp, seq, sha, group) in enumerate(ordered):
        selected = group.representative
        acc, gid, gname, tid = (
            selected.accession,
            selected.gene_id,
            selected.gene_name,
            selected.transcript_id,
        )

        is_human = sp.casefold() in {"homo sapiens", "human"}
        up_ann = None
        if resolved_up is not None:
            up_acc = extract_uniprot_accession(acc)
            if up_acc:
                up_ann = resolved_up.by_accession.get(up_acc)
            if up_ann is None and is_human:
                if tid:
                    up_ann = resolved_up.by_transcript_id.get(tid)
                if up_ann is None and gid:
                    up_ann = resolved_up.by_gene_id.get(gid)
                if up_ann is None and gname:
                    up_ann = resolved_up.by_gene_name.get(gname.upper())
        hpa_ann = None
        if resolved_hpa is not None and is_human:
            if gid:
                hpa_ann = resolved_hpa.by_gene_id.get(gid)
            if hpa_ann is None and gname:
                hpa_ann = resolved_hpa.by_gene_name.get(gname.upper())
        loc, primary_loc, _, _ = _merge_annotations(up_ann, hpa_ann)

        protein_ids.append(pid)
        species_col.append(sp)
        seq_col.append(seq)
        sha_col.append(sha)
        len_col.append(len(seq))
        acc_col.append(acc)
        gid_col.append(gid)
        gname_col.append(gname)
        bio_col.append(selected.gene_biotype)
        tid_col.append(tid)
        tids_col.append(sorted(group.transcript_ids))
        canon_col.append(selected.is_canonical_transcript)
        rel_col.append(sorted(group.releases))
        bg_col.append(group.background)
        loc_col.append(loc)
        prim_loc_col.append(primary_loc)

    return pa.Table.from_arrays(
        [
            pa.array(protein_ids, type=pa.int32()),
            pa.array(species_col, type=pa.string()),
            pa.array(seq_col, type=pa.string()),
            pa.array(sha_col, type=pa.string()),
            pa.array(len_col, type=pa.int32()),
            pa.array(acc_col, type=pa.string()),
            pa.array(gid_col, type=pa.string()),
            pa.array(gname_col, type=pa.string()),
            pa.array(bio_col, type=pa.string()),
            pa.array(tid_col, type=pa.string()),
            pa.array(tids_col, type=pa.list_(pa.string())),
            pa.array(canon_col, type=pa.bool_()),
            pa.array(rel_col, type=pa.list_(pa.string())),
            pa.array(bg_col, type=pa.bool_()),
            pa.array(loc_col, type=pa.string()),
            pa.array(prim_loc_col, type=pa.string()),
        ],
        schema=PROTEINS_SCHEMA,
    )


def map_peptides_fast(
    peptides_by_species: Mapping[str, Iterable[str]],
    proteins_table: pa.Table,
    *,
    flank: int = DEFAULT_FLANK,
    min_length: int = 7,
    max_workers: int = 8,
    supplementary_fallback_only: bool = True,
    cross_species_fallbacks: Mapping[str, Sequence[str]] | None = None,
) -> pa.Table:
    """Map peptides against content-deduplicated ``proteins.parquet`` via ``ahocorasick-rs`` (#1740).

    Uses staged scanning by default so large supplementary/TrEMBL pools
    (``is_default_background=False``) are never scanned against peptides that already
    mapped to canonical ``is_default_background=True`` proteomes:

    1. **Stage 1 (canonical background):** Map all peptides for each species against
       ``is_default_background=True`` proteins via Rust ``ContiguousNFA`` across
       ``max_workers`` threads (GIL released in Rust).
    2. **Stage 2 (supplementary rescue):** When ``supplementary_fallback_only=True``
       (default), scan ``is_default_background=False`` proteins ONLY for peptides
       that remained unmapped after Stage 1 (pass ``supplementary_fallback_only=False``
       to collect all secondary isoform hits across supplementary proteins as well).
    3. **Stage 3 (optional cross-species fallback):** When ``cross_species_fallbacks``
       is supplied (e.g. ``{"Homo sapiens": ("Bos taurus",)}``), map any remaining
       unmapped peptides against the fallback species' proteins while preserving their
       true ``protein_id`` / ``species``.

    Computes deterministic ``is_primary`` per peptide preferring ``is_default_background``,
    ``is_canonical_transcript``, longer protein, then lower ``(protein_id, start_pos)``.
    """
    if proteins_table.num_rows == 0 or not peptides_by_species:
        return empty_table("peptide_mappings.parquet")

    # Group protein metadata by species once, partitioning canonical vs supplementary pools.
    pids_all = proteins_table.column("protein_id").to_pylist()
    species_all = proteins_table.column("species").to_pylist()
    seqs_all = proteins_table.column("sequence").to_pylist()
    lens_all = proteins_table.column("sequence_length").to_pylist()
    bg_all = proteins_table.column("is_default_background").to_pylist()
    canon_all = proteins_table.column("is_canonical_transcript").to_pylist()

    bg_proteins_by_species: dict[str, list[tuple[int, str]]] = {}
    supp_proteins_by_species: dict[str, list[tuple[int, str]]] = {}
    prot_rank_info: dict[int, tuple[int, int, int]] = {}
    for pid, sp, seq, length, is_bg, is_canon in zip(
        pids_all, species_all, seqs_all, lens_all, bg_all, canon_all, strict=True
    ):
        if is_bg:
            bg_proteins_by_species.setdefault(sp, []).append((pid, seq))
        else:
            supp_proteins_by_species.setdefault(sp, []).append((pid, seq))
        prot_rank_info[pid] = (0 if is_bg else 1, 0 if is_canon else 1, -length)

    out_peps: list[str] = []
    out_pids: list[int] = []
    out_pos: list[int] = []
    out_nflank: list[str] = []
    out_cflank: list[str] = []
    out_nterm: list[bool] = []
    out_cterm: list[bool] = []

    def _scan_pool(peps: list[str], prot_list: list[tuple[int, str]]) -> set[str]:
        if not peps or not prot_list:
            return set()
        automaton = ahocorasick_rs.AhoCorasick(
            peps,
            implementation=ahocorasick_rs.Implementation.ContiguousNFA,
            store_patterns=False,
        )

        def _scan_slice(
            slice_items: list[tuple[int, str]],
            *,
            _ac: ahocorasick_rs.AhoCorasick = automaton,
            _peps: list[str] = peps,
            _flank: int = flank,
        ) -> list[tuple[str, int, int, str, str, bool, bool]]:
            hits: list[tuple[str, int, int, str, str, bool, bool]] = []
            for pid, seq in slice_items:
                seq_len = len(seq)
                matches = _ac.find_matches_as_indexes(seq, overlapping=True)
                for pat_idx, start, end in matches:
                    n_fl = seq[max(0, start - _flank) : start] if _flank > 0 else ""
                    c_fl = seq[end : min(seq_len, end + _flank)] if _flank > 0 else ""
                    hits.append(
                        (
                            _peps[pat_idx],
                            pid,
                            start,
                            n_fl,
                            c_fl,
                            start == 0,
                            end == seq_len,
                        )
                    )
            return hits

        n_threads = min(max(1, max_workers), len(prot_list))
        if n_threads > 1 and len(prot_list) >= 64:
            slices = [prot_list[i::n_threads] for i in range(n_threads)]
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                batches = list(pool.map(_scan_slice, slices))
        else:
            batches = [_scan_slice(prot_list)]

        matched: set[str] = set()
        for batch in batches:
            for pep, pid, start, n_fl, c_fl, n_term, c_term in batch:
                matched.add(pep)
                out_peps.append(pep)
                out_pids.append(pid)
                out_pos.append(start)
                out_nflank.append(n_fl)
                out_cflank.append(c_fl)
                out_nterm.append(n_term)
                out_cterm.append(c_term)
        batches.clear()
        return matched

    normalized_peps_by_species: dict[str, list[str]] = {}
    for sp, raw_peptides in sorted(peptides_by_species.items()):
        peps = sorted(
            {
                p.strip().upper()
                for p in raw_peptides
                if isinstance(p, str) and len(p.strip()) >= min_length
            }
        )
        if not peps:
            continue
        normalized_peps_by_species[sp] = peps
        bg_list = bg_proteins_by_species.get(sp, [])
        supp_list = supp_proteins_by_species.get(sp, [])
        if not bg_list and not supp_list:
            continue
        if supplementary_fallback_only and bg_list and supp_list:
            matched_bg = _scan_pool(peps, bg_list)
            still_unmapped = [p for p in peps if p not in matched_bg]
            if still_unmapped:
                _scan_pool(still_unmapped, supp_list)
        else:
            _scan_pool(peps, bg_list + supp_list)

    # Optional Stage 3: cross-species fallback (e.g. Bos taurus FBS for still-unmapped human).
    if cross_species_fallbacks:
        globally_mapped = set(out_peps)
        for src_sp, fb_species_list in sorted(cross_species_fallbacks.items()):
            src_peps = normalized_peps_by_species.get(src_sp)
            if not src_peps:
                continue
            rem = [p for p in src_peps if p not in globally_mapped]
            for fb_sp in fb_species_list:
                if not rem:
                    break
                fb_bg = bg_proteins_by_species.get(fb_sp, [])
                fb_supp = supp_proteins_by_species.get(fb_sp, [])
                if not fb_bg and not fb_supp:
                    continue
                if supplementary_fallback_only and fb_bg and fb_supp:
                    m1 = _scan_pool(rem, fb_bg)
                    globally_mapped |= m1
                    rem = [p for p in rem if p not in m1]
                    if rem:
                        m2 = _scan_pool(rem, fb_supp)
                        globally_mapped |= m2
                        rem = [p for p in rem if p not in m2]
                else:
                    m = _scan_pool(rem, fb_bg + fb_supp)
                    globally_mapped |= m
                    rem = [p for p in rem if p not in m]

    if not out_peps:
        return empty_table("peptide_mappings.parquet")

    # Pick deterministic primary mapping per peptide.
    best_by_pep: dict[str, tuple[tuple[int, int, int, int, int], int]] = {}
    for idx, (pep, pid, start) in enumerate(zip(out_peps, out_pids, out_pos, strict=True)):
        bg_r, canon_r, neg_len = prot_rank_info[pid]
        cand = (bg_r, canon_r, neg_len, pid, start)
        prev = best_by_pep.get(pep)
        if prev is None or cand < prev[0]:
            best_by_pep[pep] = (cand, idx)

    is_primary = np.zeros(len(out_peps), dtype=bool)
    for _, best_idx in best_by_pep.values():
        is_primary[best_idx] = True

    table = pa.Table.from_arrays(
        [
            pa.array(out_peps, type=pa.string()),
            pa.array(out_pids, type=pa.int32()),
            pa.array(out_pos, type=pa.int32()),
            pa.array(out_nflank, type=pa.string()),
            pa.array(out_cflank, type=pa.string()),
            pa.array(out_nterm, type=pa.bool_()),
            pa.array(out_cterm, type=pa.bool_()),
            pa.array(is_primary, type=pa.bool_()),
        ],
        schema=PEPTIDE_MAPPINGS_SCHEMA,
    )
    return table.sort_by(
        [
            ("peptide", "ascending"),
            ("is_primary", "descending"),
            ("protein_id", "ascending"),
            ("start_pos", "ascending"),
        ]
    )


def rescue_unmapped_peptides_from_supplementary(
    unmapped_by_species: Mapping[str, Iterable[str]],
    supplementary_sources: Sequence[ProteomeSourceSpec],
    *,
    existing_species_sha256: Collection[tuple[str, str]] = (),
    id_offset: int = 0,
    flank: int = DEFAULT_FLANK,
    min_length: int = 7,
    max_workers: int = 8,
    hpa_path: Path | None = None,
    uniprot_subcell_path: Path | None = None,
) -> tuple[pa.Table, pa.Table]:
    """Stream supplementary (``is_default_background=False``) proteomes for still-unmapped peptides.

    Retains ONLY supplementary proteins that match at least one unmapped peptide (avoiding
    bloating ``proteins.parquet`` and ``peptide_mappings.parquet`` with hundreds of thousands of
    unmatched TrEMBL fragments), deduplicates the rescued proteins with ``protein_id`` starting
    at ``id_offset``, and returns ``(rescued_proteins_table, rescued_mappings_table)`` (#1778).
    """
    if not unmapped_by_species or not supplementary_sources:
        return empty_table("proteins.parquet"), empty_table("peptide_mappings.parquet")

    specs_by_species: dict[str, list[ProteomeSourceSpec]] = {}
    for spec in supplementary_sources:
        sp = spec.species.strip()
        if sp:
            specs_by_species.setdefault(sp, []).append(spec)

    existing_set = frozenset(existing_species_sha256)
    matched_specs: list[ProteomeSourceSpec] = []
    active_unmapped: dict[str, list[str]] = {}

    for sp, raw_peps in sorted(unmapped_by_species.items()):
        sp_specs = specs_by_species.get(sp)
        if not sp_specs:
            continue
        peps = sorted(
            {
                p.strip().upper()
                for p in raw_peps
                if isinstance(p, str) and len(p.strip()) >= min_length
            }
        )
        if not peps:
            continue
        ac = ahocorasick_rs.AhoCorasick(
            peps,
            implementation=ahocorasick_rs.Implementation.ContiguousNFA,
            store_patterns=False,
        )
        sp_matched_any = False
        for spec in sp_specs:
            matched_recs: list[ProteinRecord] = []
            for rec in _iter_spec_records(spec):
                seq = rec.sequence.strip().upper()
                if not seq:
                    continue
                if ac.find_matches_as_indexes(seq, overlapping=False):
                    if existing_set:
                        sha = hashlib.sha256(seq.encode("ascii")).hexdigest()
                        if (sp, sha) in existing_set:
                            continue
                    matched_recs.append(rec)
            if matched_recs:
                sp_matched_any = True
                matched_specs.append(
                    ProteomeSourceSpec(
                        release_tag=spec.release_tag,
                        species=sp,
                        kind="records",
                        records=tuple(matched_recs),
                        is_default_background=False,
                        priority=spec.priority,
                    )
                )
        if sp_matched_any:
            active_unmapped[sp] = peps

    if not matched_specs:
        return empty_table("proteins.parquet"), empty_table("peptide_mappings.parquet")

    supp_proteins = build_deduplicated_proteins(
        matched_specs,
        hpa_path=hpa_path,
        uniprot_subcell_path=uniprot_subcell_path,
    )
    if supp_proteins.num_rows == 0:
        return empty_table("proteins.parquet"), empty_table("peptide_mappings.parquet")

    if id_offset != 0:
        new_pids = pa.array(
            np.arange(id_offset, id_offset + supp_proteins.num_rows, dtype=np.int32),
            type=pa.int32(),
        )
        pid_idx = supp_proteins.schema.get_field_index("protein_id")
        supp_proteins = supp_proteins.set_column(
            pid_idx, supp_proteins.schema.field(pid_idx), new_pids
        )

    supp_mappings = map_peptides_fast(
        active_unmapped,
        supp_proteins,
        flank=flank,
        min_length=min_length,
        max_workers=max_workers,
    )
    return supp_proteins, supp_mappings
