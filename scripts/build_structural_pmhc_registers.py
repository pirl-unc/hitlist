#!/usr/bin/env python3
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

"""Build curated experimental PDB Class I & Class II pMHC binding registers (#1795).

Queries RCSB PDB (CC0 1.0 Public Domain) for experimental X-ray / cryo-EM MHC-I and
MHC-II peptide complexes (<= 3.5 A), extracts IMGT-anchored 3D pocket geometry directly
from mmCIF C-alpha coordinates via :mod:`mhcseqs`, validates Class II registers against
conserved P1/P4/P6/P9 pockets and Class I registers (including bulged 10-15-mers and
N/C-terminally protruding ligands) against conserved Pocket A/B/F geometry, deduplicates
identical (groove, peptide, register) complexes keeping highest resolution, and assigns
I/L-collapsed peptide-disjoint stratified ``train`` / ``validation`` / ``test`` splits
independently for Class I and Class II.

Output: ``hitlist/data/structural_pmhc_registers.csv.gz``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gzip
import hashlib
import json
import re
import shlex
import ssl
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import mhcseqs
import numpy as np
import pandas as pd

_THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Common modified residues mapped back to parent AA for MHC chain continuity
    "MSE": "M",
    "CSO": "C",
    "CME": "C",
    "CSD": "C",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "PCA": "E",
    "MLY": "K",
    "M3L": "K",
    "ALY": "K",
}
_CANON20 = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Exact IMGT pocket landmarks (domain, imgt_pos)
_C1_POCKET_A = (
    ("G-ALPHA1", "7"),
    ("G-ALPHA1", "59"),
    ("G-ALPHA2", "70"),
    ("G-ALPHA2", "81"),
)
_C1_POCKET_B = (
    ("G-ALPHA1", "7"),
    ("G-ALPHA1", "9"),
    ("G-ALPHA1", "45"),
    ("G-ALPHA1", "63"),
    ("G-ALPHA1", "66"),
    ("G-ALPHA1", "67"),
)
_C1_POCKET_F = (
    ("G-ALPHA1", "84"),
    ("G-ALPHA2", "33"),
    ("G-ALPHA2", "55"),
    ("G-ALPHA2", "58"),
    ("G-ALPHA2", "59"),
)

_C2_POCKET_P1 = (
    ("G-ALPHA", "26"),
    ("G-ALPHA", "33"),
    ("G-ALPHA", "34"),
    ("G-ALPHA", "56"),
    ("G-BETA", "80"),
    ("G-BETA", "81"),
    ("G-BETA", "84"),
)
_C2_POCKET_P4 = (
    ("G-BETA", "9"),
    ("G-BETA", "24"),
    ("G-BETA", "66"),
    ("G-BETA", "67"),
    ("G-BETA", "70"),
)
_C2_POCKET_P6 = (
    ("G-ALPHA", "70"),
    ("G-ALPHA", "73"),
    ("G-ALPHA", "74"),
    ("G-BETA", "7"),
)
_C2_POCKET_P9 = (
    ("G-ALPHA", "76"),
    ("G-ALPHA", "77"),
    ("G-ALPHA", "80"),
    ("G-BETA", "5"),
    ("G-BETA", "55"),
)


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _rcsb_search(query_dict: dict[str, Any], ctx: ssl.SSLContext) -> list[str]:
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query_dict).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "hitlist-structural/2.223"},
    )
    with urllib.request.urlopen(req, context=ctx, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(r["identifier"]).upper() for r in data.get("result_set", [])]


def query_rcsb_pmhc_pdbs(max_resolution: float = 3.5) -> tuple[list[str], list[str]]:
    """Return sorted lists of (class_i_pdbs, class_ii_pdbs) from RCSB Search API."""
    ctx = _ssl_context()
    q_c1 = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                        "operator": "exact_match",
                        "value": "PF00129",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {
                            "from": 8,
                            "to": 30,
                            "include_lower": True,
                            "include_upper": True,
                        },
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    q_c2 = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "group",
                    "logical_operator": "or",
                    "nodes": [
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                                "operator": "exact_match",
                                "value": "PF00993",
                            },
                        },
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                                "operator": "exact_match",
                                "value": "PF00969",
                            },
                        },
                    ],
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    return sorted(set(_rcsb_search(q_c1, ctx))), sorted(set(_rcsb_search(q_c2, ctx)))


def fetch_mmcif_cached(pdb_id: str, cache_dir: Path, ctx: ssl.SSLContext) -> Path | None:
    """Download ``{pdb_id}.cif.gz`` from RCSB into ``cache_dir`` if absent."""
    pid = pdb_id.upper()
    out = cache_dir / f"{pid}.cif.gz"
    if out.is_file() and out.stat().st_size > 200:
        return out
    url = f"https://files.rcsb.org/download/{pid}.cif.gz"
    tmp = out.with_suffix(".gz.tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hitlist-structural/2.223"})
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            data = resp.read()
        if len(data) < 200:
            return None
        tmp.write_bytes(data)
        tmp.replace(out)
        return out
    except Exception:
        tmp.unlink(missing_ok=True)
        return None


def _tokenize_cif_line(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def parse_mmcif_ca_chains(cif_gz: Path) -> dict[str, Any]:
    """Fast pure-Python mmCIF parser extracting resolution, release date, and per-chain C-alpha."""
    resolution: float | None = None
    release_date = ""
    exp_method = ""
    chains: dict[str, list[tuple[int, str, np.ndarray, bool]]] = defaultdict(list)
    seen_res: set[tuple[str, str, str]] = set()

    with gzip.open(cif_gz, "rt", encoding="utf-8", errors="replace") as fh:
        in_atom_loop = False
        atom_cols: list[str] = []
        col_idx: dict[str, int] = {}
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_atom_loop:
                if line.startswith("_refine.ls_d_res_high ") or line.startswith(
                    "_em_3d_reconstruction.resolution "
                ):
                    parts = line.split()
                    if len(parts) >= 2 and resolution is None:
                        with contextlib.suppress(ValueError):
                            resolution = float(parts[1])
                elif line.startswith("_pdbx_database_status.recvd_initial_deposition_date ") or (
                    line.startswith("_rcsb_accession_info.initial_release_date ")
                ):
                    parts = line.split()
                    if len(parts) >= 2 and not release_date:
                        release_date = parts[1].strip("'\"")[:10]
                elif line.startswith("_exptl.method "):
                    parts = _tokenize_cif_line(line)
                    if len(parts) >= 2 and not exp_method:
                        exp_method = parts[1]
                elif line.startswith("_atom_site."):
                    in_atom_loop = True
                    atom_cols = [line.split()[0]]
                continue

            # Inside _atom_site loop
            if line.startswith("_atom_site."):
                atom_cols.append(line.split()[0])
                continue
            if line.startswith("loop_") or line.startswith("_") or line.startswith("data_"):
                if col_idx:
                    break
                in_atom_loop = False
                atom_cols = []
                continue
            if not col_idx:
                col_idx = {c: i for i, c in enumerate(atom_cols)}
                need = {
                    "_atom_site.group_PDB",
                    "_atom_site.label_atom_id",
                    "_atom_site.label_comp_id",
                    "_atom_site.auth_asym_id",
                    "_atom_site.Cartn_x",
                    "_atom_site.Cartn_y",
                    "_atom_site.Cartn_z",
                }
                if not (need <= set(col_idx)):
                    break
                i_grp = col_idx["_atom_site.group_PDB"]
                i_atom = col_idx["_atom_site.label_atom_id"]
                i_alt = col_idx.get("_atom_site.label_alt_id", -1)
                i_comp = col_idx["_atom_site.label_comp_id"]
                i_auth_chain = col_idx["_atom_site.auth_asym_id"]
                i_seq = col_idx.get(
                    "_atom_site.label_seq_id", col_idx.get("_atom_site.auth_seq_id", -1)
                )
                i_auth_seq = col_idx.get("_atom_site.auth_seq_id", i_seq)
                i_ins = col_idx.get("_atom_site.pdbx_PDB_ins_code", -1)
                i_x = col_idx["_atom_site.Cartn_x"]
                i_y = col_idx["_atom_site.Cartn_y"]
                i_z = col_idx["_atom_site.Cartn_z"]
                i_mod = col_idx.get("_atom_site.pdbx_PDB_model_num", -1)

            toks = _tokenize_cif_line(line)
            if len(toks) < len(atom_cols):
                continue
            if i_mod >= 0 and toks[i_mod] not in {"1", "."}:
                continue
            grp = toks[i_grp]
            if grp not in {"ATOM", "HETATM"}:
                continue
            atom = toks[i_atom].strip("'\"")
            if atom != "CA":
                continue
            if i_alt >= 0 and toks[i_alt] not in {".", "?", "A"}:
                continue
            comp = toks[i_comp].upper()
            aa = _THREE_TO_ONE.get(comp)
            if aa is None:
                continue
            is_mod = comp not in {
                "ALA",
                "ARG",
                "ASN",
                "ASP",
                "CYS",
                "GLN",
                "GLU",
                "GLY",
                "HIS",
                "ILE",
                "LEU",
                "LYS",
                "MET",
                "PHE",
                "PRO",
                "SER",
                "THR",
                "TRP",
                "TYR",
                "VAL",
            }
            ch = toks[i_auth_chain]
            seq_tok = toks[i_auth_seq] if i_auth_seq >= 0 else toks[i_seq]
            ins_tok = toks[i_ins] if i_ins >= 0 else ""
            rkey = (ch, seq_tok, ins_tok)
            if rkey in seen_res:
                continue
            seen_res.add(rkey)
            try:
                xyz = np.array(
                    [float(toks[i_x]), float(toks[i_y]), float(toks[i_z])], dtype=np.float64
                )
                seq_num = int(seq_tok) if seq_tok.lstrip("-").isdigit() else len(chains[ch]) + 1
            except ValueError:
                continue
            chains[ch].append((seq_num, aa, xyz, is_mod))

    return {
        "resolution_a": resolution,
        "release_date": release_date,
        "exp_method": exp_method,
        "chains": dict(chains),
    }


def _pocket_centroid(
    imgt_to_xyz: dict[tuple[str, str], np.ndarray],
    landmarks: tuple[tuple[str, str], ...],
) -> np.ndarray | None:
    pts = [imgt_to_xyz[k] for k in landmarks if k in imgt_to_xyz]
    if len(pts) < 2:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _allele_sort_rank(allele: str) -> int:
    """Rank canonical alleles so human (HLA-) and mouse (H2-) win identical-groove ties."""
    if "uniprot:" in allele:
        return 3
    if allele.startswith("HLA-"):
        return 0
    if allele.startswith(("H2-", "H-2")):
        return 1
    return 2


def _match_mhc_catalog(
    groove1: str,
    groove2: str,
    mhc_class: str,
    cat_by_groove: dict[tuple[str, str, str], tuple[str, str]],
    cat_g1: dict[tuple[str, str], list[tuple[str, str]]],
    cat_g2: dict[tuple[str, str], list[tuple[str, str]]],
) -> tuple[str, str]:
    """Match extracted groove sequence(s) to canonical (allele_label, species) from mhcseqs."""
    exact = cat_by_groove.get((mhc_class, groove1, groove2))
    if exact is not None:
        return exact
    if mhc_class == "I":
        # 1. Substring match (handles 1-4 disordered N/C-terminal crystal residues)
        for (cls, g1, g2), hit in cat_by_groove.items():
            if cls != "I":
                continue
            if (groove1 in g1 or g1 in groove1) and (groove2 in g2 or g2 in groove2):
                return hit
        # 2. High-identity same-length match (handles engineered point mutants)
        target = groove1 + groove2
        best_score = 0.0
        best_hit: tuple[str, str] = ("", "")
        for (cls, g1, g2), hit in cat_by_groove.items():
            if cls != "I":
                continue
            cand = g1 + g2
            if len(cand) != len(target):
                continue
            matches = sum(a == b for a, b in zip(target, cand, strict=True))
            frac = matches / max(len(target), 1)
            if frac > best_score:
                best_score = frac
                best_hit = hit
        if best_score >= 0.92:
            return best_hit
        return ("", "")

    def _pick_hit(hits: list[tuple[str, str]], prefer_species: str = "") -> tuple[str, str]:
        if prefer_species:
            for h in hits:
                if h[1] == prefer_species:
                    return h
        return hits[0]

    def _match_chain(
        seq: str,
        lookup: dict[tuple[str, str], list[tuple[str, str]]],
        *,
        prefer_species: str = "",
    ) -> tuple[str, str] | None:
        hits = lookup.get(("II", seq))
        if hits:
            return _pick_hit(hits, prefer_species)
        # Substring match handles 1-5 disordered N/C-terminal residues in crystal structures
        for (cls, cand), c_hits in lookup.items():
            if cls == "II" and (seq in cand or cand in seq):
                return _pick_hit(c_hits, prefer_species)
        # Anchored core overlap (middle 60 residues) handles disordered ends + 1-3 point mutations
        core = seq[4:-4] if len(seq) > 20 else seq
        best_f = 0.0
        best_h: tuple[str, str] | None = None
        for (cls, cand), c_hits in lookup.items():
            if cls != "II" or len(cand) < len(core):
                continue
            if len(cand) == len(seq):
                f = sum(a == b for a, b in zip(seq, cand, strict=True)) / max(len(seq), 1)
            else:
                best_off = 0.0
                for off in range(-5, 6):
                    s0 = max(0, -off)
                    c0 = max(0, off)
                    ln = min(len(seq) - s0, len(cand) - c0)
                    if ln < 60:
                        continue
                    f_off = sum(seq[s0 + k] == cand[c0 + k] for k in range(ln)) / float(ln)
                    if f_off > best_off:
                        best_off = f_off
                f = best_off
            if f > best_f:
                best_f = f
                best_h = _pick_hit(c_hits, prefer_species)
        return best_h if best_f >= 0.92 else None

    # Match the polymorphic beta chain first, then prefer same-species alpha (e.g., HLA-DRA*01:01
    # over identical-groove Gogo-DRA*01:01 for human HLA-DRB1* complexes).
    b_hit = _match_chain(groove2, cat_g2)
    prefer_sp = b_hit[1] if b_hit and b_hit[1] else ""
    a_hit = _match_chain(groove1, cat_g1, prefer_species=prefer_sp)
    if a_hit and b_hit and a_hit[0] and b_hit[0]:
        return (f"{a_hit[0]}/{b_hit[0]}", b_hit[1] or a_hit[1])
    if b_hit and b_hit[0]:
        return b_hit
    if a_hit and a_hit[0]:
        return a_hit
    return ("", "")


def extract_registers_from_pdb(
    pdb_id: str,
    cif_gz: Path,
    *,
    expect_class: str,
    cat_by_groove: dict[tuple[str, str, str], tuple[str, str]],
    cat_g1: dict[tuple[str, str], list[tuple[str, str]]],
    cat_g2: dict[tuple[str, str], list[tuple[str, str]]],
) -> list[dict[str, Any]]:
    """Extract verified Class I and/or Class II pMHC registers from one mmCIF file."""
    parsed = parse_mmcif_ca_chains(cif_gz)
    chains = parsed["chains"]
    if not chains:
        return []
    res_a = parsed["resolution_a"]
    if res_a is not None and res_a > 3.55:
        return []

    chain_seqs = {ch: "".join(r[1] for r in recs) for ch, recs in chains.items()}
    chain_xyz = {ch: np.stack([r[2] for r in recs], axis=0) for ch, recs in chains.items()}
    chain_has_mod = {ch: any(r[3] for r in recs) for ch, recs in chains.items()}

    # Classify chains via mhcseqs
    c1_chains: list[tuple[str, Any]] = []
    c2a_chains: list[tuple[str, Any]] = []
    c2b_chains: list[tuple[str, Any]] = []
    pep_chains: list[str] = []

    for ch, seq in chain_seqs.items():
        L = len(seq)
        if 8 <= L <= 30:
            pep_chains.append(ch)
            continue
        if L < 75:
            continue
        if expect_class in {"I", "both"}:
            d1 = mhcseqs.decompose_class_i(seq)
            if d1.status == "ok" and d1.groove1 and d1.groove2 and d1.groove_subscore >= 12.0:
                c1_chains.append((ch, d1))
                continue
        if expect_class in {"II", "both"}:
            da = mhcseqs.decompose_class_ii_alpha(seq)
            db = mhcseqs.decompose_class_ii_beta(seq)
            a_ok = (
                da.status == "ok"
                and bool(da.groove1)
                and len(da.groove1) >= 70
                and da.groove_subscore >= 5.0
            )
            b_ok = (
                db.status == "ok"
                and bool(db.groove2)
                and len(db.groove2) >= 75
                and "C" in db.groove2[:25]
                and "C" in db.groove2[60:]
            )
            if a_ok and (not b_ok or da.groove_subscore >= db.groove_subscore):
                c2a_chains.append((ch, da))
                continue
            if b_ok:
                c2b_chains.append((ch, db))
                continue

    out_rows: list[dict[str, Any]] = []

    # ── Class I extraction (including bulged 10-15-mers and overhangs!) ──
    for m_ch, d1 in c1_chains:
        m_seq = chain_seqs[m_ch]
        m_xyz = chain_xyz[m_ch]
        g1_idx = m_seq.find(d1.groove1)
        g2_idx = m_seq.find(d1.groove2, max(0, g1_idx))
        if g1_idx < 0 or g2_idx < 0:
            continue
        aln = mhcseqs.align_groove_to_imgt(d1.groove1, d1.groove2, mhc_class="I")
        imgt_xyz: dict[tuple[str, str], np.ndarray] = {}
        g1_pos = 0
        g2_pos = 0
        for r in aln.residues:
            if r.domain == "G-ALPHA1":
                if g1_idx + g1_pos < len(m_xyz):
                    imgt_xyz[(r.domain, r.imgt_pos)] = m_xyz[g1_idx + g1_pos]
                g1_pos += 1
            elif r.domain == "G-ALPHA2":
                if g2_idx + g2_pos < len(m_xyz):
                    imgt_xyz[(r.domain, r.imgt_pos)] = m_xyz[g2_idx + g2_pos]
                g2_pos += 1
        pA = _pocket_centroid(imgt_xyz, _C1_POCKET_A)
        pB = _pocket_centroid(imgt_xyz, _C1_POCKET_B)
        pF = _pocket_centroid(imgt_xyz, _C1_POCKET_F)
        if pB is None or pF is None:
            continue

        # Find nearest peptide chain sitting in this Class I groove
        best_pep_rec = None
        for p_ch in pep_chains:
            p_seq = chain_seqs[p_ch]
            if chain_has_mod[p_ch] or not (set(p_seq) <= _CANON20) or len(p_seq) < 8:
                continue
            p_xyz = chain_xyz[p_ch]
            # Evaluate every (p2, p_omega) pair with p_omega - p2 >= 6
            dB = np.linalg.norm(p_xyz - pB, axis=1)
            dF = np.linalg.norm(p_xyz - pF, axis=1)
            dA = np.linalg.norm(p_xyz - pA, axis=1) if pA is not None else None
            cands: list[tuple[float, int, int, float, float]] = []
            L = len(p_seq)
            for i2 in range(0, min(L - 6, 4)):
                for i_om in range(i2 + 6, L):
                    if i_om - i2 > 14:
                        continue
                    score = float(dB[i2] + dF[i_om])
                    if dA is not None and i2 >= 1:
                        score += 0.5 * float(dA[i2 - 1])
                    cands.append((score, i2, i_om, float(dB[i2]), float(dF[i_om])))
            if not cands:
                continue
            cands.sort(key=lambda t: t[0])
            best_sc, i2, i_om, db_val, df_val = cands[0]
            if db_val > 9.5 or df_val > 9.5:
                continue
            margin = (cands[1][0] - best_sc) if len(cands) > 1 else 10.0
            if margin < 1.5:
                continue
            if best_pep_rec is None or best_sc < best_pep_rec[0]:
                best_pep_rec = (best_sc, p_ch, p_seq, i2, i_om, db_val, df_val, margin)

        if best_pep_rec is None:
            continue
        _, p_ch, p_seq, i2, i_om, db_val, df_val, margin = best_pep_rec
        L = len(p_seq)
        core_start = max(0, i2 - 1)
        bulge_len = (i_om - i2) - 7
        span_seq = p_seq[core_start : i_om + 1]
        core_9 = span_seq if len(span_seq) == 9 else ""
        allele_lbl, sp = _match_mhc_catalog(
            d1.groove1, d1.groove2, "I", cat_by_groove, cat_g1, cat_g2
        )
        out_rows.append(
            {
                "pdb_id": pdb_id,
                "mhc_class": "I",
                "species": sp,
                "mhc_allele": allele_lbl,
                "groove1": d1.groove1,
                "groove2": d1.groove2,
                "alpha_chain": m_ch,
                "beta_chain": "",
                "peptide_chain": p_ch,
                "peptide": p_seq,
                "core_start": core_start,
                "core_9mer": core_9,
                "binding_span": span_seq,
                "p2_pos": i2,
                "p_omega_pos": i_om,
                "bulge_len": bulge_len,
                "n_pfr_len": core_start,
                "c_pfr_len": (L - 1) - i_om,
                "d_p1_a": None,
                "d_p4_a": None,
                "d_p6_a": None,
                "d_p9_a": None,
                "d_p2_a": round(db_val, 2),
                "d_p_omega_a": round(df_val, 2),
                "margin_a": round(margin, 2),
                "is_tethered": False,
                "resolution_a": round(res_a, 2) if res_a is not None else None,
                "release_date": parsed["release_date"],
            }
        )

    # ── Class II extraction (free peptides AND beta-chain N-terminally tethered peptides!) ──
    for a_ch, da in c2a_chains:
        a_seq = chain_seqs[a_ch]
        a_xyz = chain_xyz[a_ch]
        g1_idx = a_seq.find(da.groove1)
        if g1_idx < 0:
            continue
        a_center = np.mean(a_xyz[g1_idx : g1_idx + len(da.groove1)], axis=0)

        # Pair with closest Class II beta chain in 3D (< 25 A centroid distance)
        best_b = None
        for b_ch, db in c2b_chains:
            b_seq = chain_seqs[b_ch]
            b_xyz = chain_xyz[b_ch]
            g2_idx = b_seq.find(db.groove2)
            if g2_idx < 0:
                continue
            b_center = np.mean(b_xyz[g2_idx : g2_idx + len(db.groove2)], axis=0)
            dist_ab = float(np.linalg.norm(a_center - b_center))
            if dist_ab < 25.0 and (best_b is None or dist_ab < best_b[0]):
                best_b = (dist_ab, b_ch, db, g2_idx)
        if best_b is None:
            continue
        _, b_ch, db, g2_idx = best_b
        b_seq = chain_seqs[b_ch]
        b_xyz = chain_xyz[b_ch]

        aln = mhcseqs.align_groove_to_imgt(da.groove1, db.groove2, mhc_class="II")
        imgt_xyz_ii: dict[tuple[str, str], np.ndarray] = {}
        g1_pos = 0
        g2_pos = 0
        for r in aln.residues:
            if r.domain == "G-ALPHA":
                if g1_idx + g1_pos < len(a_xyz):
                    imgt_xyz_ii[(r.domain, r.imgt_pos)] = a_xyz[g1_idx + g1_pos]
                g1_pos += 1
            elif r.domain == "G-BETA":
                if g2_idx + g2_pos < len(b_xyz):
                    imgt_xyz_ii[(r.domain, r.imgt_pos)] = b_xyz[g2_idx + g2_pos]
                g2_pos += 1
        p1 = _pocket_centroid(imgt_xyz_ii, _C2_POCKET_P1)
        p4 = _pocket_centroid(imgt_xyz_ii, _C2_POCKET_P4)
        p6 = _pocket_centroid(imgt_xyz_ii, _C2_POCKET_P6)
        p9 = _pocket_centroid(imgt_xyz_ii, _C2_POCKET_P9)
        if p1 is None or p4 is None or p6 is None or p9 is None:
            continue

        # Candidate peptides: (a) free peptide chains, (b) N-terminal tethered leader on beta chain
        cand_peps: list[tuple[str, str, np.ndarray, bool]] = []
        for p_ch in pep_chains:
            p_seq = chain_seqs[p_ch]
            if not chain_has_mod[p_ch] and (set(p_seq) <= _CANON20) and len(p_seq) >= 9:
                cand_peps.append((p_ch, p_seq, chain_xyz[p_ch], False))
        # Tethered peptide N-terminal to beta groove (before Gly-Ser / thrombin linker)
        if g2_idx >= 12:
            prefix = b_seq[:g2_idx]
            prefix_xyz = b_xyz[:g2_idx]
            # Strip common covalent tether linkers (GGGGSLVPRGS, GGGGSLV, GGGGS, GSGSG)
            trimmed = re.sub(r"(?:G{2,}S(?:LV(?:PR(?:GS)?)?)?|G{3,}S?|[GS]{4,})+$", "", prefix)
            end_trim = len(trimmed)
            t_seq = prefix[:end_trim]
            if len(t_seq) >= 9 and (set(t_seq) <= _CANON20):
                cand_peps.append((b_ch, t_seq, prefix_xyz[:end_trim], True))

        best_c2 = None
        for p_ch, p_seq, p_xyz, is_teth in cand_peps:
            L = len(p_seq)
            d1_arr = np.linalg.norm(p_xyz - p1, axis=1)
            d4_arr = np.linalg.norm(p_xyz - p4, axis=1)
            d6_arr = np.linalg.norm(p_xyz - p6, axis=1)
            d9_arr = np.linalg.norm(p_xyz - p9, axis=1)
            wins: list[tuple[float, int, float, float, float, float]] = []
            for k in range(0, L - 8):
                v1, v4, v6, v9 = (
                    float(d1_arr[k]),
                    float(d4_arr[k + 3]),
                    float(d6_arr[k + 5]),
                    float(d9_arr[k + 8]),
                )
                wins.append((v1 + v4 + v6 + v9, k, v1, v4, v6, v9))
            if not wins:
                continue
            wins.sort(key=lambda t: t[0])
            sc0, k0, v1, v4, v6, v9 = wins[0]
            if max(v1, v4, v6, v9) > 10.0:
                continue
            margin = (wins[1][0] - sc0) if len(wins) > 1 else 10.0
            if margin < 3.0:
                continue
            if best_c2 is None or sc0 < best_c2[0]:
                best_c2 = (sc0, p_ch, p_seq, is_teth, k0, v1, v4, v6, v9, margin)

        if best_c2 is None:
            continue
        _, p_ch, p_seq, is_teth, k0, v1, v4, v6, v9, margin = best_c2
        L = len(p_seq)
        core_9 = p_seq[k0 : k0 + 9]
        allele_lbl, sp = _match_mhc_catalog(
            da.groove1, db.groove2, "II", cat_by_groove, cat_g1, cat_g2
        )
        out_rows.append(
            {
                "pdb_id": pdb_id,
                "mhc_class": "II",
                "species": sp,
                "mhc_allele": allele_lbl,
                "groove1": da.groove1,
                "groove2": db.groove2,
                "alpha_chain": a_ch,
                "beta_chain": b_ch,
                "peptide_chain": p_ch,
                "peptide": p_seq,
                "core_start": k0,
                "core_9mer": core_9,
                "binding_span": core_9,
                "p2_pos": None,
                "p_omega_pos": None,
                "bulge_len": None,
                "n_pfr_len": k0,
                "c_pfr_len": L - (k0 + 9),
                "d_p1_a": round(v1, 2),
                "d_p4_a": round(v4, 2),
                "d_p6_a": round(v6, 2),
                "d_p9_a": round(v9, 2),
                "d_p2_a": None,
                "d_p_omega_a": None,
                "margin_a": round(margin, 2),
                "is_tethered": is_teth,
                "resolution_a": round(res_a, 2) if res_a is not None else None,
                "release_date": parsed["release_date"],
            }
        )

    return out_rows


def assign_il_disjoint_splits(
    rows: list[dict[str, Any]],
    *,
    seed: str = "hitlist-structural-registers-v1",
) -> list[dict[str, Any]]:
    """Assign I/L-collapsed peptide-disjoint train/validation/test splits per MHC class (#1795)."""
    if not rows:
        return rows

    def _il(seq: str) -> str:
        return str(seq or "").upper().replace("I", "L")

    # Build global I/L-collapsed connected components across ALL rows so no I/L-equivalent
    # peptide or core_9mer ever leaks across splits (even across Class I/II or alleles).
    n = len(rows)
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

    first_by_tok: dict[str, int] = {}
    for idx, r in enumerate(rows):
        toks = [f"pep:{_il(r['peptide'])}"]
        if r.get("core_9mer"):
            toks.append(f"core:{_il(r['core_9mer'])}")
        if r.get("binding_span"):
            toks.append(f"span:{_il(r['binding_span'])}")
        for tok in toks:
            prev = first_by_tok.get(tok)
            if prev is None:
                first_by_tok[tok] = idx
            else:
                union(prev, idx)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)

    # Stratify components by (mhc_class, is_bulged_or_nontethered) to ensure both Class I
    # (including bulged 10-14-mers) and Class II (non-tethered & tethered) have clean ~70/15/15
    # held-out validation and test splits.
    strata: dict[tuple[str, str], list[tuple[str, int, list[int]]]] = defaultdict(list)
    for root_id, idxs in comps.items():
        classes = {rows[i]["mhc_class"] for i in idxs}
        cls_key = "II" if "II" in classes else "I"
        if cls_key == "I":
            has_bulge = any((rows[i].get("bulge_len") or 0) > 0 for i in idxs)
            sub_key = "bulged" if has_bulge else "canonical"
        else:
            has_free = any(not bool(rows[i].get("is_tethered")) for i in idxs)
            sub_key = "free" if has_free else "tethered"
        min_pep = min(_il(rows[i]["peptide"]) for i in idxs)
        h = hashlib.sha256(f"{seed}:{cls_key}:{min_pep}".encode()).hexdigest()
        strata[(cls_key, sub_key)].append((h, root_id, idxs))

    comp_split: dict[int, str] = {}
    for _stratum, items in sorted(strata.items()):
        # Sort deterministically by hash; allocate ~15% validation, ~15% test, ~70% train
        items.sort(key=lambda t: t[0])
        total_rows = sum(len(it[2]) for it in items)
        val_target = max(1, round(total_rows * 0.15))
        test_target = max(1, round(total_rows * 0.15))
        val_n = 0
        test_n = 0
        for idx_pos, (_h, root_id, idxs) in enumerate(items):
            # Never starve train if a stratum has < 3 components
            if len(items) < 3:
                comp_split[root_id] = "train"
            elif val_n < val_target and idx_pos % 2 == 0 and (total_rows - val_n - len(idxs)) >= 2:
                comp_split[root_id] = "validation"
                val_n += len(idxs)
            elif test_n < test_target and (total_rows - val_n - test_n - len(idxs)) >= 2:
                comp_split[root_id] = "test"
                test_n += len(idxs)
            else:
                comp_split[root_id] = "train"

    for idx, r in enumerate(rows):
        r["split"] = comp_split[find(idx)]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("hitlist/data/structural_pmhc_registers.csv.gz"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".hitlist" / "pdb_mmcif",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-resolution", type=float, default=3.5)
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ctx = _ssl_context()

    print("Building mhcseqs groove lookup catalog...")
    from hitlist.curation import canonical_binomial_species

    cat_df = mhcseqs.load_sequences_dataframe()
    # Sort so human (HLA-) and mouse (H2-) canonical IMGT/IPD alleles win identical-groove ties
    # ahead of non-human primates (e.g. Gogo-DRA*01:01) and '*uniprot:' fallback entries.
    cat_df["_pref"] = cat_df["two_field_allele"].astype(str).map(_allele_sort_rank)
    cat_df = cat_df.sort_values(["_pref", "two_field_allele"], kind="mergesort")
    cat_by_groove: dict[tuple[str, str, str], tuple[str, str]] = {}
    cat_g1: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    cat_g2: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for row in cat_df.itertuples(index=False):
        cls = str(getattr(row, "mhc_class", "") or "")
        al = str(
            getattr(row, "two_field_allele", "") or getattr(row, "representative_allele", "") or ""
        )
        sp_raw = str(getattr(row, "species", "") or "")
        sp = (
            canonical_binomial_species(sp_raw.split("(")[0].strip())
            if sp_raw and sp_raw != "nan"
            else ""
        )
        g1 = str(getattr(row, "groove1", "") or "")
        g2 = str(getattr(row, "groove2", "") or "")
        if g1 == "nan":
            g1 = ""
        if g2 == "nan":
            g2 = ""
        if not al or al == "nan":
            continue
        if cls == "I" and g1 and g2:
            cat_by_groove.setdefault(("I", g1, g2), (al, sp))
        elif cls == "II":
            if g1 and (al, sp) not in cat_g1[("II", g1)]:
                cat_g1[("II", g1)].append((al, sp))
            if g2 and (al, sp) not in cat_g2[("II", g2)]:
                cat_g2[("II", g2)].append((al, sp))

    c1_pdbs, c2_pdbs = query_rcsb_pmhc_pdbs(max_resolution=args.max_resolution)
    all_pdbs = sorted(set(c1_pdbs) | set(c2_pdbs))
    c1_set = set(c1_pdbs)
    c2_set = set(c2_pdbs)
    print(
        f"RCSB <= {args.max_resolution}A: {len(c1_pdbs)} Class I, {len(c2_pdbs)} Class II ({len(all_pdbs)} unique PDBs)"
    )

    # Download concurrently
    cif_paths: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_mmcif_cached, pid, args.cache_dir, ctx): pid for pid in all_pdbs}
        for fut in concurrent.futures.as_completed(futs):
            pid = futs[fut]
            p = fut.result()
            if p is not None:
                cif_paths[pid] = p
    print(f"Downloaded/cached {len(cif_paths)}/{len(all_pdbs)} mmCIF files")

    raw_rows: list[dict[str, Any]] = []
    for i, pid in enumerate(all_pdbs, 1):
        p = cif_paths.get(pid)
        if p is None:
            continue
        expect = "both" if (pid in c1_set and pid in c2_set) else ("I" if pid in c1_set else "II")
        try:
            recs = extract_registers_from_pdb(
                pid,
                p,
                expect_class=expect,
                cat_by_groove=cat_by_groove,
                cat_g1=cat_g1,
                cat_g2=cat_g2,
            )
            raw_rows.extend(recs)
        except Exception as exc:
            print(f"  WARN {pid}: {exc}")
        if i % 200 == 0:
            print(f"  processed {i}/{len(all_pdbs)} PDBs -> {len(raw_rows)} raw complexes")

    # Deduplicate identical (mhc_class, groove1, groove2, peptide, core_start, p2_pos, p_omega_pos)
    # keeping highest resolution (lowest resolution_a), then earliest release_date, then lowest pdb_id.
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in raw_rows:
        key = (
            r["mhc_class"],
            r["groove1"],
            r["groove2"],
            r["peptide"],
            r["core_start"],
            r["p2_pos"],
            r["p_omega_pos"],
        )
        prev = by_key.get(key)
        rank = (
            r["resolution_a"] if r["resolution_a"] is not None else 99.0,
            r["release_date"] or "9999-99-99",
            r["pdb_id"],
        )
        if prev is None:
            by_key[key] = r
        else:
            prev_rank = (
                prev["resolution_a"] if prev["resolution_a"] is not None else 99.0,
                prev["release_date"] or "9999-99-99",
                prev["pdb_id"],
            )
            if rank < prev_rank:
                by_key[key] = r

    deduped = sorted(by_key.values(), key=lambda r: (r["mhc_class"], r["pdb_id"], r["peptide"]))
    deduped = assign_il_disjoint_splits(deduped)

    df = pd.DataFrame(deduped)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, compression="gzip")
    print(
        f"\nWrote {len(df):,} deduplicated structural pMHC registers -> {args.out} ({args.out.stat().st_size / 1e3:.1f} KB)"
    )
    print(
        df.groupby(["mhc_class", "split"]).agg(
            n_rows=("pdb_id", "size"),
            n_pdbs=("pdb_id", "nunique"),
            n_peps=("peptide", "nunique"),
        )
    )
    c1_bulge = df[(df["mhc_class"] == "I") & (df["bulge_len"].fillna(0) > 0)]
    print("\nClass I bulged (>=10-mer span) by split:", c1_bulge["split"].value_counts().to_dict())
    c2_free = df[(df["mhc_class"] == "II") & (~df["is_tethered"])]
    print("Class II non-tethered by split:", c2_free["split"].value_counts().to_dict())
    # Verify ZERO I/L-collapsed peptide or core overlap across splits
    for col in ("peptide", "core_9mer"):
        by_sp = {
            sp: {str(v).replace("I", "L") for v in grp[col].dropna() if str(v)}
            for sp, grp in df.groupby("split")
        }
        splits = sorted(by_sp)
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                ov = by_sp[splits[i]] & by_sp[splits[j]]
                assert not ov, (
                    f"I/L overlap on {col} between {splits[i]} and {splits[j]}: {list(ov)[:5]}"
                )
    print("Verified ZERO I/L-collapsed peptide/core_9mer overlap across train/validation/test!")


if __name__ == "__main__":
    main()
